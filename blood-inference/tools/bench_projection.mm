// Exercise the same two-buffer quantized ABI used by DecodeOp.bind_fragment.
// Build via bench_projection.py. Compare every row of every sampled matrix
// (including padded final tiles) before reporting a candidate. Timings are
// repetitions through distinct matrices in a single serial command encoder.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

static void check(bool value, const char *reason) {
    if (!value) throw std::runtime_error(reason ?: "unknown Metal error");
}

using Buffer = id<MTLBuffer>;
using U = uint32_t;
struct Sample { Buffer codes, factors, out; };
struct Variant {
    std::string name;
    U threads, columns, height, parts;
    id<MTLComputePipelineState> pso;
    std::vector<double> times;
};

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            const bool activate=argc==4 && std::string(argv[3])=="--swiglu";
            check(argc==3 || activate,"usage: bench_projection library.metallib packed.safetensors [--swiglu] < config");
            auto dev=MTLCreateSystemDefaultDevice();
            auto queue=[dev newCommandQueue];
            check(queue,"no local Metal queue");
            NSError *err=nil;
            auto url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[1]]];
            auto lib=[dev newLibraryWithURL:url error:&err];
            check(lib,err.localizedDescription.UTF8String);
            U K,N,M,G,B,samples,repeat;
            check(bool(std::cin>>K>>N>>M>>G>>B>>samples>>repeat),"missing configuration");
            check(M>=1 && M<=1024 && N && N<=202048 && K && K<=19968 && N%32==0 &&
                  (G==64||G==128||G==256) && K%G==0 && (B==3||B==4) &&
                  samples>=1 && samples<=32 && repeat>=3 && repeat<=256,"bad fixture shape");
            const U params[]={K,N,M,G,B};
            auto alloc=[&](NSUInteger n){
                auto buf=[dev newBufferWithLength:n options:MTLResourceStorageModeShared];
                check(buf,"cannot allocate benchmark buffer");return buf;
            };
            const NSUInteger codes=size_t(K)*N*B/8, factors=size_t(N)*(K/G)*4, out=M*N*2;
            // Profile a machine prior to conversion using the real projection
            // dimensions and seeded example values. Never zero-fill the code
            // plane: it must exercise the same full memory traffic as a pack.
            const bool generated=std::string(argv[2])=="--fixture";
            auto fp=generated?nullptr:fopen(argv[2],"rb");
            check(generated||fp,"cannot open local packed matrices");
            U seed=392311;
            auto word=[&](){
                seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;
                return seed;
            };
            std::vector<Sample> weights;
            for (U i=0;i<samples;i++) {
                Sample f{alloc(codes),alloc(factors),alloc(out)};
                if (generated) {
                    auto w=static_cast<U*>(f.codes.contents);
                    for (size_t j=0;j<codes/4;j++)w[j]=word();
                    auto affine=static_cast<U*>(f.factors.contents);
                    for (size_t j=0;j<factors/4;j++) {
                        // Small finite BF16 scales and negative offsets, in
                        // native pair order. These are never used to fit codes.
                        affine[j]=(B==3?0xbd003c00u:0xbd003b80u)+(word()&0x003f003fu);
                    }
                } else for (Buffer b:{f.codes,f.factors}) {
                    long long offset=-1;
                    check(bool(std::cin>>offset) && offset>=0 && fseeko(fp,offset,SEEK_SET)==0 &&
                          fread(b.contents,1,b.length,fp)==b.length,"bad packed tensor offset");
                }
                weights.push_back(f);
            }
            if (fp) fclose(fp);
            auto x=alloc(2*M*K);
            std::mt19937 prng(11571);
            for (U j=0;j<M*K;j++) {
                float a=(int(prng()%513)-256)*.007f;
                U bits;
                memcpy(&bits,&a,4);
                static_cast<uint16_t*>(x.contents)[j]=bits>>16;
            }
            std::vector<Variant> options;
            Variant item{};
            while (std::cin>>item.name>>item.threads>>item.columns>>item.height>>item.parts) {
                auto fn=[lib newFunctionWithName:[NSString stringWithUTF8String:item.name.c_str()]];
                check(fn,item.name.c_str());
                item.pso=[dev newComputePipelineStateWithFunction:fn error:&err];
                check(item.pso,err.localizedDescription.UTF8String);
                check(item.threads>=32 && item.threads<=item.pso.maxTotalThreadsPerThreadgroup &&
                      item.pso.threadExecutionWidth==32 && item.threads%32==0 &&
                      (item.parts==1 || item.parts==item.threads/32) && item.height && item.columns,
                      "bad SIMD, split or tile");
                options.push_back(item);
            }
            check(!options.empty(),"expected a reference projection");
            const size_t result=activate?out/2:out;
            Buffer scratch=nil;
            id<MTLComputePipelineState> activation=nil;
            if (activate) {
                check(N==39936 && K==6656,"SwiGLU requires Glimmer gate and up");
                scratch=alloc(out);
                auto fn=[lib newFunctionWithName:@"glimmer_swiglu"];
                check(fn,"missing separate SwiGLU");
                activation=[dev newComputePipelineStateWithFunction:fn error:&err];
                check(activation,err.localizedDescription.UTF8String);
            }
            std::vector<uint8_t> reference(samples*result);
            // Check and warm at the start, then rotate the order of each pass.
            for (U round=0;round<repeat+2;round++) {
                for (size_t pos=0;pos<options.size();pos++) {
                    @autoreleasepool {
                        size_t at=(pos+round)%options.size();
                        auto &v=options[at];
                        if (!round) for (auto f:weights) memset(f.out.contents,at?0xdd:0xbb,out);
                        auto cmd=[queue commandBuffer];
                        auto encoder=[cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                        const bool fused=v.name.rfind("blood_swiglu",0)==0;
                        check(!fused||activate,"fused projections require --swiglu");
                        const bool pair=activate && !fused;
                        if (!pair) [encoder setComputePipelineState:v.pso];
                        [encoder setBuffer:x offset:0 atIndex:2];
                        [encoder setBytes:params length:sizeof(params) atIndex:4];
                        U width=v.columns*(v.threads/32)/v.parts;
                        for (auto f:weights) {
                            if (pair) [encoder setComputePipelineState:v.pso];
                            [encoder setBuffer:f.codes offset:0 atIndex:0];
                            [encoder setBuffer:f.factors offset:0 atIndex:1];
                            [encoder setBuffer:(pair?scratch:f.out) offset:0 atIndex:3];
                            [encoder dispatchThreadgroups:MTLSizeMake((N+width-1)/width,(M+v.height-1)/v.height,1)
                                     threadsPerThreadgroup:MTLSizeMake(v.threads,1,1)];
                            if (pair) {
                                [encoder setComputePipelineState:activation];
                                [encoder setBuffer:scratch offset:0 atIndex:0];
                                [encoder setBuffer:f.out offset:0 atIndex:1];
                                [encoder dispatchThreadgroups:MTLSizeMake(N/(2*512),M,1)
                                         threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                            }
                        }
                        [encoder endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        check(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.localizedDescription.UTF8String);
                        if (!round) {
                            for (U i=0;i<samples;i++) {
                                auto golden=reference.data()+i*result;
                                if (!at) memcpy(golden,weights[i].out.contents,result);
                                else if (memcmp(golden,weights[i].out.contents,result)!=0) {
                                    fprintf(stderr,"%s differs in matrix %u\n",v.name.c_str(),i);
                                    throw std::runtime_error("projection is not BF16-exact");
                                }
                            }
                        } else if (round>1) {
                            v.times.push_back(1e9*(cmd.GPUEndTime-cmd.GPUStartTime)/samples);
                        }
                    }
                }
            }
            for (auto &v:options) {
                auto &t=v.times;
                std::sort(t.begin(),t.end());
                double med=(t[(repeat-1)/2]+t[repeat/2])*.5;
                printf("%s threads=%u rows=%u tile=%ux%u parts=%u ns=%.0f min_ns=%.0f GB/s=%.2f matched=%lu\n",
                       v.name.c_str(),v.threads,M,v.height,v.columns,v.parts,med,t.front(),
                       (codes+factors)/med,(unsigned long)samples*result/2);
            }
            return 0;
        } catch (const std::exception &e) {
            fprintf(stderr,"%s\n",e.what());return 1;
        }
    }
}
