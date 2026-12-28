#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// Exercise the attention entry points from a real compiled Blood graph on
// deterministic, finite BF16 data. No model weights or third-party runtime.
// Usage: bench_attention library.metallib [kernel:heads:threads:rows ...]
// Example: glimmer_attention_prompt:4:128:256 glimmer_attention_ingest:16:64:256
// The first variant for each shape is the reference for the other variants.

using Buffer = id<MTLBuffer>;
using Device = id<MTLDevice>;
using Queue = id<MTLCommandQueue>;
using Pipeline = id<MTLComputePipelineState>;

static float fp32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static uint16_t bf16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}
static Buffer sample(Device dev, size_t n, int seed) {
    auto buf = [dev newBufferWithLength:n*2 options:MTLResourceStorageModeShared];
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    auto p = static_cast<uint16_t *>(buf.contents);
    for (size_t i = 0; i < n; ++i) p[i] = bf16(normal(rng));
    return buf;
}
static void check(bool ok, const char *msg) {
    if (!ok) throw std::runtime_error(msg ?: "Unknown Metal error");
}

struct Variant {
    std::string name;
    unsigned heads, threads, rows;
    Pipeline pipe;
    Buffer out;
    double run(Queue queue, Buffer q, Buffer kv, unsigned capacity, unsigned previous,
               bool window, bool draft, int reps) const {
        @autoreleasepool {
            auto cb = [queue commandBuffer];
            auto en = [cb computeCommandEncoder];
            [en setComputePipelineState:pipe];
            [en setBuffer:q offset:0 atIndex:0];
            [en setBuffer:kv offset:0 atIndex:1];
            [en setBuffer:out offset:0 atIndex:2];
            uint32_t args[] = {capacity, draft?rows:unsigned(window), rows, 0, 0, 0, 0, 0};
            uint32_t control[] = {previous, 0, 0, 0, 0, 0, 0, 0};
            [en setBytes:args length:sizeof(args) atIndex:3];
            [en setBytes:control length:sizeof(control) atIndex:7];
            for (int i = 0; i < reps; ++i) {
                [en dispatchThreadgroups:MTLSizeMake(32/heads, draft && heads==4 ? (rows+3)/4 : rows, 1)
                   threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
            }
            [en endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            check(cb.status == MTLCommandBufferStatusCompleted, cb.error.localizedDescription.UTF8String);
            return (cb.GPUEndTime - cb.GPUStartTime)*1e6/reps;
        }
    }
};

// A double precision reference for a sampled row/head. Each query sees the
// exact causal interval (or all the live draft positions), even after wrap.
static double oracle(const Variant &v, Buffer q, Buffer cache, unsigned cap, unsigned prev,
                     bool window, bool draft, unsigned row, unsigned head) {
    unsigned first = draft ? (prev > 2048 ? prev - 2048 : 0)
                           : (window && prev + row + 1 > 2048 ? prev + row + 1 - 2048 : 0);
    unsigned end = prev + (draft ? v.rows : row + 1);
    unsigned half = draft ? 1024 : 256;
    auto query = static_cast<uint16_t *>(q.contents) + row*(draft ? 6144 : 8704) + 128*head;
    auto kv = static_cast<uint16_t *>(cache.contents) + (head/(draft?4:16))*128;
    auto result = static_cast<uint16_t *>(v.out.contents) + row*4096 + head*128;
    double sum=0, peak=-INFINITY;
    std::array<double,128> vec{};
    for (unsigned j=first; j<end; ++j) {
        auto key = kv+(j%cap)*2*half;
        double score=0;
        for (int k=0;k<128;k++) score+=fp32(query[k])*double(fp32(key[k]));
        score *= 0.08838834764831845;
        double next=std::max(score,peak), a=exp(peak-next), b=exp(score-next);
        for (int k=0;k<128;k++) vec[k]=a*vec[k]+b*fp32(key[half+k]);
        peak=next;
        sum=a*sum+b;
    }
    double err=0;
    for (int k=0;k<128;++k) {
        double reference=fp32(bf16(vec[k]/sum));
        if (!draft) reference=fp32(bf16(reference*fp32(bf16(1./(1+exp(-fp32(query[4608+k])))))));
        err=std::max(err, std::abs(reference-fp32(result[k])));
    }
    return err;
}

static void batch(Queue queue, Device device, std::vector<Variant> &variants,
                  bool draft, unsigned prev, bool window, unsigned repeats) {
    unsigned rows=variants.front().rows;
    unsigned capacity = draft ? 2064 : window ? 2048+std::max(128u,rows) : prev+rows+128;
    if ((window || draft) && getenv("BLOOD_BENCH_RING")) {
        auto ring=std::stoul(getenv("BLOOD_BENCH_RING"));
        check(ring>=2048+rows && ring<=3072, "Ring must fit the active attention window and every new row");
        capacity=unsigned(ring);
    }
    auto q=sample(device,rows*(draft ? 6144 : 8704),1234+prev);
    auto kv=sample(device,capacity*(draft ? 2048 : 512),1025+rows);
    std::vector<std::vector<double>> times(variants.size());
    unsigned reps=std::max(1u, std::min(120u, 1900000u/((std::min(window?2048u:1000000u,prev)+rows)*rows)));
    for (int i=-1;i<int(repeats);++i) {
        for (int j=0;j<int(variants.size());j++) {
            unsigned k=(j+i+int(variants.size()))%int(variants.size());
            double us=variants[k].run(queue,q,kv,capacity,prev,window,draft,i==-1?1:reps);
            if (i>=0) times[k].push_back(us);
        }
    }
    for (unsigned i=0;i<variants.size();++i) {
        auto &v=variants[i];
        auto &x=times[i];
        std::sort(x.begin(),x.end());
        double err=0, square=0, den=0;
        unsigned changed=0;
        auto a=static_cast<uint16_t *>(variants[0].out.contents);
        auto b=static_cast<uint16_t *>(v.out.contents);
        for (unsigned k=0;k<4096*rows;k++) {
            double d=fp32(a[k])-fp32(b[k]);
            check(std::isfinite(d), "Nonfinite attention output");
            changed+=a[k]!=b[k];
            square+=d*d;
            den+=double(fp32(a[k]))*fp32(a[k]);
            err=std::max(err,std::abs(d));
        }
        double expected=0;
        for (auto pos:std::array<std::pair<unsigned,unsigned>,4>{{{0,0},{rows/2,15},{rows-1,16},{rows-1,31}}}) {
            expected=std::max(expected,oracle(v,q,kv,capacity,prev,window,draft,pos.first,pos.second));
        }
        printf("%s\t%s\t%u\t%u\t%u\t%u\t%.4f\t%.4f\t%u\t%.8g\t%.8g\t%.8g\n",
               draft?"draft":window?"window":"global",v.name.c_str(),v.threads,rows,prev,reps,
               x[x.size()/2],x.front(),changed,err,sqrt(square/den),expected);
        fflush(stdout);
        check(expected<.02,"Attention failed the sampled FP64 reference");
        if (getenv("BLOOD_BENCH_EXACT")) check(changed==0,"BF16 reference drifted");
    }
}

int main(int argc, char **argv) {
    @autoreleasepool {
        try {
            check(argc>=3,"Use bench_attention program.metallib glimmer_attention_pair:2:128:16 [...]");
            Device device=MTLCreateSystemDefaultDevice();
            check(device && device.hasUnifiedMemory, "Requires Apple silicon with Metal");
            Queue queue=[device newCommandQueue];
            NSError *error=nil;
            auto path = [NSString stringWithUTF8String:argv[1]];
            auto lib=[device newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
            check(lib!=nil,error.localizedDescription.UTF8String);
            std::vector<Variant> variants;
            bool draft=false;
            for (int i=2;i<argc;i++) {
                Variant v;
                char name[160]={0};
                check(sscanf(argv[i],"%159[a-zA-Z0-9_]:%u:%u:%u",name,&v.heads,&v.threads,&v.rows)==4,
                      "Expected kernel_name:query_heads:threads:rows");
                v.name=name;
                check(v.rows>0 && v.rows<=1024 && v.threads>=32 && v.threads<=256 && v.threads%32==0 &&
                      (v.heads==1 || v.heads==2 || v.heads==4 || v.heads==8 || v.heads==16),"Invalid launch size");
                // The production kernels exchange partial results through
                // fixed-size scratch. Reject the wrong geometry before launch.
                if (v.name=="glimmer_attention_tile" || v.name=="dflash_attention_tile")
                    check(v.threads==128 && v.heads==(v.name=="dflash_attention_tile"?4u:16u),
                          "Expected a four-stripe tile");
                if (v.name=="glimmer_attention_ingest")
                    check(v.threads==64 && v.heads==16,"Expected a two-stripe tile");
                if (v.name=="glimmer_attention_prompt")
                    check(v.threads==128 && v.heads==4,"Expected four query heads per stream");
                auto fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]];
                check(fn!=nil,name);
                v.pipe=[device newComputePipelineStateWithFunction:fn error:&error];
                check(v.pipe!=nil,error.localizedDescription.UTF8String);
                check(v.threads<=v.pipe.maxTotalThreadsPerThreadgroup,"Too many threads for the pipeline");
                v.out=[device newBufferWithLength:v.rows*4096*2 options:MTLResourceStorageModeShared];
                bool isDraft=v.name.find("dflash_")==0;
                if (variants.empty()) draft=isDraft;
                check(v.rows<=16 || !isDraft, "Draft width is <=16");
                check(isDraft==draft && (variants.empty()||v.rows==variants[0].rows),
                      "A batch requires matching rows and role");
                variants.push_back(v);
            }
            fprintf(stderr,"%s\n",device.name.UTF8String);
            printf("scope\tkernel\tthreads\trows\tprior\trepeats\tmedian_us\tmin_us\tchanged\tmax_error\trel_rms\tmax_vs_cpu\n");
            std::vector<unsigned> positions={47,512,1997,4096};
            if (const char *x=getenv("BLOOD_BENCH_PRIOR")) {
                positions.clear();
                for(std::string rest=x;!rest.empty();) {
                    size_t used;
                    unsigned long item=std::stoul(rest,&used);
                    check(item<=1048576-variants.front().rows,"Prior length is too large");
                    positions.push_back(item);
                    if(used==rest.size())break;
                    check(rest[used]==',',"Expected a comma");
                    rest.erase(0,used+1);
                }
            }
            for (unsigned prev:positions) {
                unsigned count=getenv("BLOOD_BENCH_SHORT")?1:7;
                batch(queue,device,variants,draft,prev,draft,count);
                if (!draft && prev>=2048) batch(queue,device,variants,false,prev,true,count);
            }
        } catch (const std::exception &e) {
            fprintf(stderr,"%s\n",e.what());
            return 1;
        }
    }
}
