// Standalone Metal check for the fork verifier. No checkpoint, prompt, model
// download or Python dependency. Run after compiling glimmer.metallib.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;
using Words=std::array<uint32_t,4>;

static void ensure(bool value, const char *why) {
    if (!value) throw std::runtime_error(why?why:"unknown Metal failure");
}

struct GPU {
    id<MTLDevice> device=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[device newCommandQueue];
    id<MTLLibrary> library;
    std::unordered_map<std::string,Pipeline> pipeline;
    explicit GPU(const char *path) {
        ensure(device && queue,"no Metal device or command queue");
        NSError *err=nil;
        NSURL *url=[NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
        library=[device newLibraryWithURL:url error:&err];
        ensure(library,err.localizedDescription.UTF8String);
        for (const char *key:{"dflash_branch","glimmer_verify_branch","glimmer_move_branch","glimmer_qk_branch","glimmer_qk",
                              "glimmer_attention_pair","glimmer_attention_branch"}) {
            auto fn=[library newFunctionWithName:[NSString stringWithUTF8String:key]];
            ensure(fn,key);
            auto p=[device newComputePipelineStateWithFunction:fn error:&err];
            ensure(p,err.localizedDescription.UTF8String);
            ensure(p.threadExecutionWidth==32,"requires 32 lanes");
            pipeline.emplace(key,p);
        }
    }
    Buffer memory(size_t n) {
        auto b=[device newBufferWithLength:n options:MTLResourceStorageModeShared];
        ensure(b,"out of shared storage");
        return b;
    }
    void invoke(const char *key,std::initializer_list<Buffer> buffers, Words args, uint32_t prior,
                uint32_t x, uint32_t y, uint32_t threads, bool parameters=true) {
        @autoreleasepool {
            auto cb=[queue commandBuffer];
            auto en=[cb computeCommandEncoder];
            [en setComputePipelineState:pipeline.at(key)];
            int slot=0;
            for (Buffer b:buffers) [en setBuffer:b offset:0 atIndex:slot++];
            if (parameters) [en setBytes:args.data() length:sizeof(args) atIndex:slot];
            Words ctrl{prior,0,0,0};
            [en setBytes:ctrl.data() length:sizeof(ctrl) atIndex:7];
            [en dispatchThreadgroups:MTLSizeMake(x,y,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
            [en endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ensure(cb.status==MTLCommandBufferStatusCompleted,cb.error.localizedDescription.UTF8String);
        }
    }
};

template<class T> T *ptr(Buffer b) {return static_cast<T *>(b.contents);}

static uint16_t bf(float x) {
    uint32_t bits;
    memcpy(&bits,&x,4);
    return (bits+0x7fff+((bits>>16)&1))>>16;
}

static void fill(Buffer b,int seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.f,2.f);
    for (size_t i=0;i<b.length/2;i++) ptr<uint16_t>(b)[i]=bf(dist(rng));
}

// Compare both paths to independent, conventional target executions. Include
// the local KV wrap, a full global layer and a short, unmasked history.
static void attention(GPU &gpu) {
    constexpr uint32_t inputs=8704*2,heads=4096*2,cell=1024;
    int runs=0;
    for (uint32_t prior:{0,37,2047,2059,2171,4090,7601}) {
        for (uint32_t local:{0,1}) {
            @autoreleasepool {
                const uint32_t capacity=local?2176:8192;
                const Words params{capacity,local};
                auto kv=gpu.memory(capacity*cell);
                auto keys=gpu.memory(kv.length);
                auto query=gpu.memory(16*inputs);
                auto rotated=gpu.memory(query.length);
                auto answer=gpu.memory(16*heads);
                auto ref=gpu.memory(16*heads);
                auto base=gpu.memory(kv.length);
                auto raw=gpu.memory(query.length);
                auto info=gpu.memory(256);
                auto meta=ptr<uint32_t>(info);
                fill(base,8+prior);
                fill(raw,571+prior);
                // Vary both the number and depth of sibling continuations.
                for (Words layout:{Words{16,0,16,0},{15,1,16,0},{12,4,16,0},{9,8,16,0},
                                   {8,7,16,0},{11,2,16,0},{9,2,14,2},{9,3,14,8},
                                   {10,4,14,6},{12,10,14,10},{8,1,14,2}}) {
                    const auto [main,fork,start2,fork2]=layout;
                    meta[0]=main;
                    meta[1]=fork;
                    meta[3]=start2|(fork2<<8)|((fork2?(fork==fork2?3u:2u):0u)<<16);
                    memcpy(kv.contents,base.contents,kv.length);
                    memcpy(query.contents,raw.contents,query.length);
                    gpu.invoke("glimmer_qk_branch",{query,kv,info},params,prior,17,16,64);
                    gpu.invoke("glimmer_attention_branch",{query,kv,answer,info},params,prior,16,16,128);
                    for (unsigned route=0;route<=unsigned(bool(fork))+unsigned(bool(fork2));++route) {
                        const unsigned first=route==2?start2:main,split=route==2?fork2:fork;
                        const uint32_t count=route==2?fork2+16-start2:route?fork+start2-main:main;
                        auto physical=[&](unsigned row){return route && row>=split?first+row-split:row;};
                        memcpy(keys.contents,base.contents,keys.length);
                        for (unsigned i=0;i<count;i++)
                            memcpy(ptr<uint8_t>(rotated)+i*inputs,ptr<uint8_t>(raw)+physical(i)*inputs,inputs);
                        gpu.invoke("glimmer_qk",{rotated,keys},params,prior,17,count,64);
                        gpu.invoke("glimmer_attention_pair",{rotated,keys,ref},params,prior,16,count,128);
                        for (uint32_t row=0;row<count;row++) {
                            auto p=physical(row);
                            ensure(!memcmp(ptr<uint8_t>(keys)+((prior+row)%capacity)*cell,
                                           ptr<uint8_t>(kv)+((prior+p)%capacity)*cell,cell),"KV placement or rotary mismatch");
                            ensure(!memcmp(ptr<uint8_t>(rotated)+row*inputs,ptr<uint8_t>(query)+p*inputs,inputs),
                                   "logical query position differs");
                            ensure(!memcmp(ptr<uint8_t>(ref)+row*heads,ptr<uint8_t>(answer)+p*heads,heads),
                                   "attention crossed a sibling or lost context");
                        }
                        runs++;
                    }
                }
            }
        }
    }
    printf("Bitwise QK, rotary, KV and attention parity on %d independent paths.\n",runs);
}

// Independently evaluate the shortlist chains, including tie order, the
// rounded BF16 rank adjustment, and competing second/third choices. The
// sparse factors exercise the anchor-dependent correction on both siblings.
static void choose(GPU &gpu) {
    constexpr unsigned stride=256, v=16*16+1, prior=23, padding=0x9afecade;
    auto previous=gpu.memory(2*stride*v);
    auto proposed=gpu.memory(previous.length);
    auto rank=gpu.memory(2*stride*16);
    auto top=gpu.memory(2*16*16*4);
    auto tokens=gpu.memory(512);
    auto layout=gpu.memory(256);
    auto meta=ptr<unsigned>(layout), seq=ptr<unsigned>(tokens);
    std::mt19937 rng(211);
    unsigned linear=0, single=0, twin=0, triple=0;
    for (unsigned j=0;j<v;j++) {
        ptr<uint16_t>(previous)[stride*j+173]=bf(int(j%3)-1);
        ptr<uint16_t>(proposed)[stride*j+173]=bf((int(j%5)-2)*0.125f);
    }
    for (unsigned width=1;width<=8;width++) for (unsigned trial=0;trial<24;trial++) {
        // Scores are exact multiples of 1/8 within the BF16 range.
        const unsigned main=16-width, cut=trial%3==0?0:trial%3==1?1500:1250;
        const unsigned event=1+trial%(main-1);
        std::fill_n(seq,tokens.length/4,padding);
        std::fill_n(meta,layout.length/4,padding);
        auto entries=ptr<uint32_t>(top);
        for (unsigned slot=1;slot<16;slot++) {
            ptr<uint16_t>(rank)[(slot-1)*stride+173]=bf(trial%2?1.f:0.f);
            unsigned base=(slot-1)*16+1;
            const float delta=slot<event || !trial?4.f:slot==event?0.f:trial%4==1?2.f:
                              trial%4==2?1.5f:trial%4==0?.5f:1.f;
            unsigned rot=(rng()&15);
            for (unsigned s=0;s<16;s++) {
                unsigned at=2*((slot-1)*16+(s+rot)%16);
                entries[at]=base+(s*7+3)%16;
                float score=s==0?8.f:s==1?8.f-delta:s==2?8.f-delta-(trial%5==3?2.f:1.f):0.f;
                memcpy(entries+at+1,&score,4);
            }
        }
        seq[prior]=trial;
        uint32_t gold[16]{trial}, gap[16]{}, runner[16]{}, third[16]{};
        unsigned root=0, first=0, event2=0, second=0, tier=0;
        for (unsigned row=1;row<16;row++) {
            const bool other=root && row>=main;
            unsigned slot=event2 && row>=14?event2+row-14:other?root+row-main:row;
            std::array<std::pair<float,unsigned>,16> candidates;
            for (unsigned s=0;s<16;s++) {
                auto at=2*((slot-1)*16+s), id=entries[at];
                float score;
                memcpy(&score,entries+at+1,4);
                if (trial%2) score+=(int(gold[row-1]%3)-1)*(int(id%5)-2)*.125f;
                candidates[s]={-score,id};
            }
            std::sort(candidates.begin(),candidates.end());
            auto [a,top1]=candidates[0];
            auto [b,top2]=candidates[1];
            auto [c,top3]=candidates[2];
            if (!other) {
                gap[row]=unsigned((b-a)*1000);
                runner[row]=top2;
                third[row]=top3;
                if (row<main && gap[row]<=cut) {
                    if (!root) {
                        root=row;
                        first=top2;
                        if (width>=4 && c-b<=1.25f) {event2=row;second=top3;tier=3;}
                    } else if (width>=4 && (!tier || (tier==3 && gap[row]<1000))) {
                        event2=row;second=top2;tier=2;
                    }
                }
            }
            gold[row]=other && row==main?first:event2 && row==14?second:top1;
        }
        gpu.invoke("dflash_branch",{previous,proposed,rank,top,tokens,layout},{15,width,cut},prior,1,1,512);
        for (unsigned j=0;j<16;j++) ensure(seq[prior+j]==gold[j],"assistant chain diverged from CPU");
        ensure(seq[prior-1]==padding && seq[prior+16]==padding,"assistant modified adjacent sequence");
        ensure(meta[0]==(root?main:16) && meta[1]==root && meta[2]==gap[root] &&
               meta[3]==((event2?14u:16u)|(event2<<8)|(tier<<16)),"wrong branch allocation");
        for (unsigned j=1;j<meta[0];j++) {
            ensure(meta[4+j]==runner[j] && meta[20+j]==third[j] && meta[36+j]==gap[j],
                   "shortlist evidence differs");
        }
        if (!root) linear++;
        else if (!tier) single++;
        else if (tier==2) twin++;
        else triple++;
    }
    ensure(linear && single && twin && triple,"missing selection coverage");
    printf("Assistant oracle matched %u linear, %u single, %u twin, %u third-rank plans.\n",
           linear,single,twin,triple);
}

static unsigned row_of(unsigned layer,unsigned pos,unsigned cap,unsigned ring) {
    unsigned global=layer/4;
    return global*cap+(layer-global)*ring+pos%((layer+1)%4?ring:cap);
}
static uint64_t fingerprint(unsigned layer,unsigned pos,unsigned stripe) {
    return (uint64_t(layer+1)<<48)|(uint64_t(pos+1)<<32)|uint64_t(stripe+13);
}

// Each case has a deterministic correction or a stop, in addition to
// varying the selected path. Changing rejected rows on every trial makes
// stale reads visible. Cache and tap identities are checked independently.
static void verify(GPU &gpu) {
    constexpr unsigned cap=4096,ring=2176,cell=128,tap=8320;
    auto kv=gpu.memory(size_t(13*cap+39*ring)*1024);
    auto taps=gpu.memory(16*tap*8);
    auto reply=gpu.memory(4096);
    auto tokens=gpu.memory((cap+16)*4);
    auto layout=gpu.memory(256);
    auto response=ptr<uint32_t>(reply);
    auto seq=ptr<uint32_t>(tokens);
    auto meta=ptr<uint32_t>(layout);
    unsigned trials=0,directions=0,overlap=0,wrapped=0,twins=0,thirds=0;
    auto exercise=[&](unsigned prior,unsigned main,unsigned root,unsigned route,unsigned accept,unsigned split=0) {
        // 0 normal, 1 match first sibling, 2 neither, 3/4 stop before fork,
        // 5 match second sibling, 6/7 stop in the accepted sibling, 8/9 predict
        // the stop at an alternate fork. A matching stop must not be consumed.
        unsigned fork=route==5 || route==7 || route==9?split:root;
        unsigned start=route==5 || route==7 || route==9?14:main;
        unsigned finish=route==5 || route==7 || route==9?16:split?14:16;
        bool alt=route==1 || (route>=5 && route<=7);
        unsigned extra=split==0?0:split==root?3:2;
        std::fill_n(meta,64,0u);
        std::fill_n(response,64,0xdeaddeadu);
        for (unsigned i=0;i<16;i++) {
            seq[prior+i]=5000+i;
            response[i]=5001+i;
        }
        if (alt) {
            response[fork-1]=seq[prior+start];
            if (accept<finish-start) {
                unsigned next=route==6?200008u:route==7?200001u:761u;
                response[start+accept-1]=next;
                if (route>=6) seq[prior+start+accept]=next;
            }
        } else if (route>=8) {
            seq[prior+start]=response[fork-1]=200008;
            accept=fork;
            fork=root;
            start=main;
            finish=split?14:16;
        } else if (route==2) {
            response[accept-1]=761;
        } else if (route>=3) {
            auto stop=route==3?200008u:200001u;
            seq[prior+accept]=stop;
            response[accept-1]=stop;
        }
        meta[0]=main;
        meta[1]=root;
        meta[2]=root?773:0;
        meta[3]=(split?14u:16u)|(split<<8)|(extra<<16);
        for (unsigned i=1;i<main;i++) {
            meta[36+i]=i==root?773:15*i;
            meta[4+i]=i==root?seq[prior+main]:i==split?seq[prior+14]:0;
            meta[20+i]=i==root && extra==3?seq[prior+14]:0;
        }
        unsigned expected=alt?fork+accept:accept;
        unsigned end=alt?fork+finish-start:main;
        unsigned rank=0;
        if (alt || accept<main) {
            unsigned at=alt?fork:accept;
            auto t=response[at-1];
            rank=t==meta[4+at]?2:t==meta[20+at]?3:4;
        }
        auto physical=[&](unsigned i){return alt && i>=fork?start+i-fork:i;};
        uint32_t chosen[16],next[16];
        for (unsigned i=0;i<end;++i) {
            chosen[i]=seq[prior+physical(i)];
            next[i]=response[physical(i)];
        }
        gpu.invoke("glimmer_verify_branch",{tokens,reply,layout},{},prior,1,1,32,false);
        ensure(response[48]==expected && response[49]==next[expected-1] && response[50]==end,
               "invalid correction or commit count");
        ensure(response[51]==main && response[52]==fork && response[53]==unsigned(alt) && response[54]==(root?meta[36+fork]:0),
               "path metadata differs");
        ensure(response[16]==start && response[17]==finish && response[18]==meta[3] &&
               response[19]==root && response[20]==(alt?(start==14 && split?2u:1u):0u) &&
               response[55]==(alt?fork:expected) && (response[63]>>16)==rank,"verifier trace differs");
        for (unsigned i=1;i<16;i++) {
            unsigned actual=(response[56+(i-1)/2]>>(16*((i-1)%2)))&65535;
            ensure(actual==(i<main?meta[36+i]:65535),"primary gap trace differs");
        }
        for (unsigned j=0;j<end;j++) {
            ensure(chosen[j]==response[32+j] && next[j]==response[j],"token compaction failed");
        }
        auto check=[&](bool read) {
            for (unsigned j=0;j<16;j++) {
                unsigned expectedFrom=j<expected?physical(j):j;
                for (unsigned layer=0;layer<53;++layer) {
                    auto ptr64=layer==52?ptr<uint64_t>(taps)+j*tap:
                        ptr<uint64_t>(kv)+size_t(row_of(layer,prior+j,cap,ring))*cell;
                    for (unsigned z=0;z<(layer==52?tap:cell);z++) {
                        if (read) ensure(ptr64[z]==fingerprint(layer,expectedFrom,z),"KV or feature compaction mismatch");
                        else ptr64[z]=fingerprint(layer,j,z);
                    }
                }
            }
        };
        if (alt || !fork || (fork==1 && accept==1) || route>=8) {
            check(false);
            gpu.invoke("glimmer_move_branch",{reply,kv,taps},{cap,ring},prior,117,1,128);
            check(true);
        }
        trials++;
        directions+=alt;
        overlap+=alt && expected>start;
        wrapped+=alt && prior<ring && prior+16>ring;
        twins+=alt && start==14 && extra==2;
        thirds+=alt && start==14 && extra==3;
    };
    for (unsigned m=8;m<=15;m++) {
        for (unsigned f=1;f<m;f++) {
            for (unsigned n=1;n<=16-m;n++)
                exercise((m+f+n)%2?ring-4:cap-16,m,f,1,n);
            for (unsigned n:{1u,f,m-1}) {
                exercise(13,m,f,2,n);
                exercise(13,m,f,3,n);
                exercise(13,m,f,4,n);
            }
            exercise(13,m,f,0,m);
        }
    }
    for (unsigned m=8;m<=12;m++) {
        for (unsigned f=1;f<m;f++) {
            for (unsigned second:{f,m-1}) {
                for (unsigned n=1;n<=14-m;n++)
                    exercise(ring-3,m,f,1,n,second);
                for (unsigned n=1;n<=2;n++)
                    exercise(cap-16,m,f,5,n,second);
                for (unsigned route:{6u,7u,8u,9u}) exercise(2088,m,f,route,1,second);
            }
        }
    }
    exercise(0,16,0,0,16);
    printf("Second fork recovery on %u distinct splits and %u same-split third choices.\n",twins,thirds);
    printf("%u verification cases, %u alternate prefixes, %u overlapping copies, %u ring crossings.\n",
           trials,directions,overlap,wrapped);
}

int main(int argc,char **argv) {
    @autoreleasepool {
        try {
            ensure(argc==2,"usage: verify_branch path/to/glimmer.metallib");
            GPU gpu(argv[1]);
            choose(gpu);
            attention(gpu);
            verify(gpu);
            return 0;
        } catch (const std::exception &err) {
            fprintf(stderr,"%s\n",err.what());
            return 1;
        }
    }
}
