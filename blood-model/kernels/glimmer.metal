#include <metal_stdlib>
using namespace metal;

// Blood affine-pair checkpoint. W has little-endian nibbles (or bytes),
// A holds [scale, offset] as two adjacent BF16 values. x/y are row-major.
// [input width, output width, rows, group, bits, ...] are in buffer 4.
inline float2 sb_pair(uint pair) {
    return float2(as_type<bfloat2>(pair));
}

// The thread reads one naturally aligned 32-bit word. A SIMD group therefore
// fetches a complete set of 256 weights before moving to the next column.
template<int BITS, int OUT, int ROWS>
inline void affine_mv(device const uint *w, device const uint *sb,
                      device const bfloat *x, device bfloat *out, constant uint *p,
                      uint3 tg, ushort lane, ushort sg, ushort sgcount) {
    constexpr int pack = 32/BITS;
    const uint K = p[0], N = p[1], group = p[3];
    uint row = (tg.x*sgcount+sg)*OUT;
    uint m = tg.y*ROWS;
    if (row >= N || m >= p[2]) return;
    float acc[ROWS][OUT] = {};
    for (uint k=uint(lane)*pack; k<K; k+=32*pack) {
        float vx[ROWS][pack];
        #pragma clang loop unroll(full)
        for (int i=0; i<ROWS; ++i) {
            device const bfloat *in = x + min(m+i,p[2]-1)*K+k;
            #pragma clang loop unroll(full)
            for (int j=0; j<pack; ++j) vx[i][j] = float(in[j]);
        }
        #pragma clang loop unroll(full)
        for (int t=0; t<OUT; ++t) {
            uint a = (row+t)*K+k;
            uint bits = w[a/pack];
            float2 ab = sb_pair(sb[a/group]);
            #pragma clang loop unroll(full)
            for (int j=0; j<pack; ++j) {
                float deq = float(bfloat(fma(float((bits>>(BITS*j)) & ((1u<<BITS)-1)),ab.x,ab.y)));
                #pragma clang loop unroll(full)
                for (int i=0; i<ROWS; ++i) acc[i][t] = fma(vx[i][j],deq,acc[i][t]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (int i=0; i<ROWS; ++i) {
        #pragma clang loop unroll(full)
        for (int t=0; t<OUT; ++t) {
            float v = simd_sum(acc[i][t]);
            if (lane==0 && m+i<p[2]) out[(m+i)*N+row+t]=bfloat(v);
        }
    }
}

#define BLOOD_MV(name, bits, out, bm) \
kernel void name(device const uint *w [[buffer(0)]], device const uint *sb [[buffer(1)]], \
                 device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], \
                 constant uint *p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
                 ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], \
                 ushort sgcount [[simdgroups_per_threadgroup]]) { \
    affine_mv<bits,out,bm>(w,sb,x,y,p,tg,lane,sg,sgcount); \
}
BLOOD_MV(blood_mv4_1, 4, 1, 1)
BLOOD_MV(blood_mv4_2, 4, 2, 1)
BLOOD_MV(blood_mv4_4, 4, 4, 1)
BLOOD_MV(blood_mv4_8, 4, 8, 1)
BLOOD_MV(blood_mv4_m4, 4, 2, 4)
BLOOD_MV(blood_mv4_m8, 4, 2, 8)
BLOOD_MV(blood_mv4_m16, 4, 1, 16)
BLOOD_MV(blood_mv8_2, 8, 2, 1)
BLOOD_MV(blood_mv8_m4, 8, 2, 4)
BLOOD_MV(blood_mv8_m16, 8, 1, 16)
BLOOD_MV(blood_mv8_4, 8, 4, 1)
BLOOD_MV(blood_mv8_m8, 8, 2, 8)

// M5 Metal 4 tensor path. Each SIMD group consumes a 16-row target block
// while streaming transposed projection tiles directly from the packed file.
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

template<int BITS, int NT>
inline void affine_tensor(device const uint *w, device const uint *sb,
                           device const bfloat *x, device bfloat *y, constant uint *p,
                           uint3 tg, ushort lane, ushort sg, ushort sgcount) {
    constexpr int pack = 32 / BITS;
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        16, NT, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    auto left = multiply.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto right = multiply.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto accum = multiply.template get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    const uint K=p[0], N=p[1], M=p[2], group=p[3];
    uint n0 = (tg.x * sgcount + sg)*NT;
    if (n0 >= N) return;
    // 16x16 M5 SIMD fragment. One lane owns 4 adjacent values in each
    // of two rows separated by 8. Only use on verified Apple10+ devices.
    const uint col = (lane&1u)*4 + (lane&8u);
    const uint row = ((lane>>1)&3u) + ((lane>>2)&4u);
    const uint m0 = 16*tg.y;
    #pragma clang loop unroll(full)
    for (int i=0; i<NT/2; ++i) accum[i] = 0.0f;
    for (uint k=0; k<K; k+=16) {
        #pragma clang loop unroll(full)
        for (int r=0; r<2; ++r) {
            const uint m=m0+row+8*r;
            bfloat4 v = m<M ? *(device const bfloat4 *)(x+m*K+k+col) : bfloat4(0);
            #pragma clang loop unroll(full)
            for (int j=0; j<4; ++j) left[4*r+j]=v[j];
        }
        #pragma clang loop unroll(full)
        for (int i=0; i<NT/8; ++i) {
            uint b=(n0+row+8*i)*K+k+col;
            uint q = w[b/pack] >> ((b%pack)*BITS);
            float2 ab = sb_pair(sb[b/group]);
            float4 codes = float4((uint4(q) >> uint4(0,BITS,2*BITS,3*BITS)) & ((1u<<BITS)-1));
            bfloat4 v = bfloat4(fma(codes,ab.x,ab.y));
            #pragma clang loop unroll(full)
            for (int j=0; j<4; ++j) right[4*i+j]=v[j];
        }
        multiply.run(left,right,accum);
    }
    #pragma clang loop unroll(full)
    for (int t=0; t<NT/16; ++t) {
        #pragma clang loop unroll(full)
        for (int r=0; r<2; ++r) {
            uint m=m0+row+8*r;
            bfloat4 v;
            #pragma clang loop unroll(full)
            for (int j=0; j<4; ++j) v[j]=bfloat(accum[t*8+4*r+j]);
            if (m<M) *(device bfloat4 *)(y+m*N+n0+t*16+col) = v;
        }
    }
}
#define BLOOD_TENSOR(name, bits, nt) \
kernel void name(device const uint *w [[buffer(0)]], device const uint *sb [[buffer(1)]], \
                 device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], \
                 constant uint *p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
                 ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], \
                 ushort sgcount [[simdgroups_per_threadgroup]]) { \
    affine_tensor<bits,nt>(w,sb,x,y,p,tg,lane,sg,sgcount); \
}
BLOOD_TENSOR(blood_tensor4_32,4,32)
BLOOD_TENSOR(blood_tensor8_32,8,32)

// Mac4 Q4 fragment layout. Each lane fetches an aligned 32-bit
// word holding two sets of four weights at [r, c] and [r+8, c].
// Bits, group size and layout are resolved before recording the graph.
// The scale and offset remain in BF16. Convert the exact nibble to an
// integer via FP16 mantissa bits and round the fused affine result to BF16.
// Each M5 lane consumes 24 bits of Q3 from one 16×64 strip. The low
// 16 and upper 8 bits are two fully coalesced streams. Strips start at
// 128-byte boundaries. There is no overlapping or padded 32-bit load.
// Checkpoint v4 stores 128 lane codes in 96 adjacent words. The low
// 24 bits of each word describe one lane at steps 0..2. Its high byte
// carries a third of step 3. Partial K schedules keep the same address map
// as an entire 16x64 strip. Q3 never reads padding or an adjacent strip.
inline uint4 lane_codes(device const uint *w, uint n, uint K, uint k, ushort lane) {
    device const uint *p = w+n*(K>>5)*3+(k>>6)*96+lane;
    const uint a=p[0],b=p[32],c=p[64];
    return uint4(a,b,c,(a>>24)|((b>>16)&65280u)|((c>>8)&16711680u));
}

template<int BITS, bool LANES=false>
inline uint fragment_codes(device const uint *w, uint n, uint K, uint k, ushort lane) {
    if constexpr (BITS==3 && LANES) return lane_codes(w,n,K,k,lane)[(k>>4)&3];
    if constexpr (BITS==3) {
        uint start=n*(K>>5)*3+(k>>6)*96;
        uint offset=((k>>4)&3)*32+lane;
        uint a=*(device const ushort *)((device const ushort *)(w+start)+offset);
        uint b=*((device const uchar *)(w+start+64)+offset);
        return a | (b<<16);
    }
    return w[n*(K/8)+k*2+lane];
}

template<int NT, int VEC, int UNROLL, int PARTS, int MT, int BITS, bool GATE, int REUSE, bool LANES=false>
inline void affine_fragment(device const uint *w, device const uint *sb,
                         device const bfloat *x, device bfloat *y, constant uint *p,
                         uint3 tg, ushort lane, ushort sg, ushort sgcount, threadgroup float4 *partials) {
    constexpr auto shape = mpp::tensor_ops::matmul2d_descriptor(
        MT, NT, 16, false, true, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape, execution_simdgroup> multiply;
    auto left = multiply.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto right = multiply.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto accum = multiply.template get_destination_cooperative_tensor<decltype(left),decltype(right),float>();
    const uint K=p[0], N=p[1], M=p[2], group=p[3];
    uint n0 = PARTS==1 ? (tg.x*sgcount+sg)*NT : tg.x*NT;
    // For SwiGLU map the two halves of the 32-column fragment to
    // corresponding 16-row slices of the separate gate and up matrices.
    // This keeps the on-disk format identical across the two schedules.
    if constexpr (GATE) {
        static_assert(PARTS==1 && NT==32, "SwiGLU requires two intact fragments");
        n0>>=1;
    }
    if (n0 >= (GATE ? N/2 : N)) return;
    // The loader accepts only power-of-two groups from 32 through 256.
    // Recover the exponent once, outside the streaming loop.
    const uint shift=ctz(group);
    const uint col = (lane&1u)*4 + (lane&8u);
    const uint row = ((lane>>1)&3u) + ((lane>>2)&4u);
    const uint m0 = MT*tg.y;
    #pragma clang loop unroll(full)
    for (int i=0; i<MT*NT/32; ++i) accum[i]=0.0f;
    // Low-row projections are bandwidth bound. A lane sees the same
    // BF16 scale/bias for several successive 16-wide K slices. Load one
    // pair per group of REUSE tensor operations. Only dispatch this shape
    // when both the stored group and K are multiples of 16*PARTS*REUSE.
    // The generic one-step and streamed projections keep the same K order.
    #pragma clang loop unroll_count(UNROLL)
    for (uint base=(PARTS==1 ? 0 : 16*sg); base<K; base+=16*PARTS*REUSE) {
        uint2 factors[NT/16];
        #pragma clang loop unroll(full)
        for (int i=0; i<NT/16; ++i) {
            const uint block=n0+i*(GATE ? N/2 : 16);
            factors[i]=*(device const uint2*)(sb+block*(K>>shift)+16*(base>>shift)+2*row);
        }
        // The wide MLP pass reuses one affine pair for four K slices.
        // Fetch three cache lines once per strip, before unrolling the MMA.
        uint4 stripe[NT/16];
        if constexpr (LANES && BITS==3 && PARTS==1 && REUSE==4) {
            #pragma clang loop unroll(full)
            for(int i=0; i<NT/16; ++i)
                stripe[i]=lane_codes(w,n0+i*(GATE ? N/2 : 16),K,base,lane);
        }
        #pragma clang loop unroll(full)
        for (int step=0; step<REUSE; ++step) {
            const uint k=base+step*16*PARTS;
            #pragma clang loop unroll(full)
            for (int i=0; i<NT/16; ++i) {
                const uint block=n0+i*(GATE ? N/2 : 16);
                uint q;
                if constexpr (LANES && BITS==3 && PARTS==1 && REUSE==4) q=stripe[i][step];
                else q=fragment_codes<BITS,LANES>(w,block,K,k,lane);
                uint2 sb2 = factors[i];
                #pragma clang loop unroll(full)
                for (int r=0;r<2;++r) {
                    const uint code=q>>(4*BITS*r);
                    float2 ab=sb_pair(sb2[r]);
                    float4 v;
                    if constexpr (VEC==4) {
                        static_assert(BITS==3, "paired unpack needs three-bit codes");
                        uint2 u=(uint2(code)>>uint2(0,6))&63u;
                        uint2 m=((u|(u<<13))&0x00070007u)|0x64006400u;
                        v=float4(as_type<half4>(m)-half4(1024.0h));
                    } else if constexpr (VEC==8) {
                        // Down projection on M5. Each 0..15 mantissa is
                        // exact in FP32. Retain the same FMA and BF16 cast.
                        static_assert(BITS==4, "four-bit FP32 unpack");
                        uint4 u=(uint4(code)>>uint4(0,4,8,12))&15u;
                        v=as_type<float4>(u|0x4b000000u)-float4(8388608.0f);
                    } else if (VEC==1) {
                        // Map exact 4-bit codes to FP16's integer mantissa.
                        ushort4 m = ((ushort4(ushort(code)) >> ushort4(0,BITS,2*BITS,3*BITS)) & ushort4((1<<BITS)-1)) | ushort4(0x6400u);
                        v=float4(as_type<half4>(m)-half4(1024.0h));
                    } else {
                        v=float4((uint4(code) >> uint4(0,BITS,2*BITS,3*BITS)) & uint4((1<<BITS)-1));
                    }
                    bfloat4 tile = bfloat4(fma(v,ab.x,ab.y));
                    #pragma clang loop unroll(full)
                    for (int j=0; j<4; ++j) right[8*i+4*r+j]=tile[j];
                }
            }
            #pragma clang loop unroll(full)
            for (int r=0; r<MT/8; ++r) {
                const uint m=m0+row+8*r;
                bfloat4 v=m<M ? *(device const bfloat4 *)(x+m*K+k+col):bfloat4(0);
                #pragma clang loop unroll(full)
                for (int j=0; j<4; ++j) left[4*r+j]=v[j];
            }
            multiply.run(left,right,accum);
        }
    }
    // Small output dimensions leave too few independent SIMD groups to
    // stream the entire inner dimension. Partition K inside the threadgroup,
    // reduce in FP32 and only then round the final result to BF16.
    if constexpr (PARTS>1) {
        static_assert(MT==16 && NT==32, "split-K uses 16 by 32 accumulators");
        #pragma clang loop unroll(full)
        for (int z=0;z<4;++z) {
            float4 v;
            #pragma clang loop unroll(full)
            for (int j=0;j<4;++j) v[j]=accum[4*z+j];
            partials[sg*128+z*32+lane]=v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=sg*32+lane; i<128; i+=32*PARTS) {
            const uint z=i>>5;
            uint c=(i&1u)*4+(i&8u);
            uint r=((i>>1)&3u)+((i>>2)&4u);
            uint m=m0+r+8*(z&1);
            float4 v=partials[i];
            #pragma clang loop unroll(full)
            for (int j=1;j<PARTS;++j) v+=partials[128*j+i];
            if (m<M) *(device bfloat4*)(y+m*N+n0+16*(z>>1)+c)=bfloat4(v);
        }
        return;
    }
    if constexpr (GATE) {
        #pragma clang loop unroll(full)
        for (int r=0; r<MT/8; ++r) {
            const uint m=m0+row+8*r;
            if (m<M) {
                bfloat4 gate,up;
                const uint index=(r/2)*16+(r%2)*4;
                #pragma clang loop unroll(full)
                for (int j=0;j<4;++j) {
                    gate[j]=bfloat(accum[index+j]);
                    up[j]=bfloat(accum[index+8+j]);
                }
                // Same two BF16 boundaries as the separate projection and
                // activation maps, without the intermediate device traffic.
                float4 g=float4(gate);
                *(device bfloat4*)(y+m*(N/2)+n0+col)=bfloat4(g/(1.0f+exp(-g)))*up;
            }
        }
        return;
    }
    #pragma clang loop unroll(full)
    for (int t=0; t<NT/16; ++t) {
        #pragma clang loop unroll(full)
        for (int r=0; r<MT/8; ++r) {
            uint m=m0+row+8*r;
            bfloat4 v;
            #pragma clang loop unroll(full)
            for (int j=0; j<4; ++j) v[j]=bfloat(accum[(r/2)*NT/2+t*8+4*(r%2)+j]);
            if (m<M) *(device bfloat4*)(y+m*N+n0+t*16+col) = v;
        }
    }
}

#define BLOOD_AFFINE_LAYOUT(name, nt, bitcast, unroll, parts, mt, bits, gate, reuse, lanes) \
kernel void name(device const uint *w [[buffer(0)]], device const uint *sb [[buffer(1)]], \
                 device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], \
                 constant uint *p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
                 ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], \
                 ushort sgcount [[simdgroups_per_threadgroup]]) { \
    threadgroup float4 partials[parts==1 ? 1 : parts*128]; \
    affine_fragment<nt,bitcast,unroll,parts,mt,bits,gate,reuse,lanes>(w,sb,x,y,p,tg,lane,sg,sgcount,partials); \
}

#define BLOOD_AFFINE(name, nt, bitcast, unroll, parts, mt, bits, gate, reuse) \
    BLOOD_AFFINE_LAYOUT(name, nt, bitcast, unroll, parts, mt, bits, gate, reuse, false)

#define BLOOD_FRAGMENT(name, nt, bitcast, unroll, parts, mt, bits, gate) \
    BLOOD_AFFINE(name, nt, bitcast, unroll, parts, mt, bits, gate, 1)

BLOOD_AFFINE(blood_fragment4_stream,32,1,4,1,16,4,false,4)
BLOOD_AFFINE(blood_fragment3_stream,32,1,1,1,16,3,false,4)
BLOOD_AFFINE(blood_fragment4_quad256,32,8,1,4,16,4,false,4)
BLOOD_AFFINE(blood_fragment4_out256,32,1,1,8,16,4,false,2)

BLOOD_FRAGMENT(blood_swiglu4_16,32,1,4,1,16,4,true)
BLOOD_FRAGMENT(blood_swiglu3_16,32,1,4,1,16,3,true)
BLOOD_FRAGMENT(blood_swiglu4_32,32,1,2,1,32,4,true)
BLOOD_FRAGMENT(blood_swiglu3_32,32,1,2,1,32,3,true)
BLOOD_FRAGMENT(blood_fragment4_32,32,1,4,1,16,4,false)
BLOOD_FRAGMENT(blood_fragment3_32,32,1,4,1,16,3,false)
BLOOD_FRAGMENT(blood_fragment4_k4,32,1,2,4,16,4,false)
BLOOD_FRAGMENT(blood_fragment3_k4,32,1,2,4,16,3,false)
BLOOD_FRAGMENT(blood_fragment4_k8,32,1,2,8,16,4,false)
BLOOD_FRAGMENT(blood_fragment3_k8,32,1,2,8,16,3,false)
// Reuse each decompressed K fragment over 32 prompt rows. Cooperative
// output fragments are ordered by 16-row submatrix and then by column.
// The 16-wide output keeps more SIMD groups busy for the QKV projection.
// Keep the decoded cooperative RHS live for both 16-row query fragments
// and reuse a BF16 affine pair across four MMA steps. K and any physical
// group must be a multiple of 64. Preserve the ordinary 32x32 store order.
BLOOD_AFFINE(blood_prefill4_stream_32,32,1,1,1,32,4,false,4)
BLOOD_AFFINE(blood_prefill3_stream_32,32,4,1,1,32,3,false,4)
BLOOD_AFFINE_LAYOUT(blood_prefill3_lanes_stream_32,32,4,1,1,32,3,false,4,true)

BLOOD_FRAGMENT(blood_prefill4_32,32,1,2,1,32,4,false)
BLOOD_FRAGMENT(blood_prefill3_32,32,1,2,1,32,3,false)
BLOOD_FRAGMENT(blood_prefill4_16,16,1,2,1,32,4,false)
BLOOD_FRAGMENT(blood_prefill3_16,16,1,2,1,32,3,false)

// Same physical binding ABI as v1, separate entry points make the
// different code layouts visible to the graph, audit and profiler.
BLOOD_AFFINE_LAYOUT(blood_fragment3_lanes_stream,32,4,1,1,16,3,false,4,true)
BLOOD_AFFINE_LAYOUT(blood_fragment3_lanes_32,32,4,4,1,16,3,false,1,true)
BLOOD_AFFINE_LAYOUT(blood_fragment3_lanes_k4,32,4,1,4,16,3,false,1,true)
BLOOD_AFFINE_LAYOUT(blood_fragment3_lanes_k8,32,4,1,8,16,3,false,1,true)
BLOOD_AFFINE_LAYOUT(blood_prefill3_lanes_16,16,4,2,1,32,3,false,1,true)
BLOOD_AFFINE_LAYOUT(blood_prefill3_lanes_32,32,4,2,1,32,3,false,1,true)
BLOOD_AFFINE_LAYOUT(blood_swiglu3_lanes_16,32,4,1,1,16,3,true,1,true)
BLOOD_AFFINE_LAYOUT(blood_swiglu3_lanes_32,32,4,1,1,32,3,true,1,true)

// Tensor SwiGLU with scale and bias reuse. Each sequence consumes four
// consecutive 16-channel panels. Shape validation guarantees aligned
// affine groups of at least 64 channels. The input and output BF16
// conversions match the two-dispatch path, even on partial rows.
BLOOD_AFFINE(blood_swiglu4_stream_16,32,1,2,1,16,4,true,4)
BLOOD_AFFINE(blood_swiglu3_stream_16,32,1,1,1,16,3,true,4)
BLOOD_AFFINE(blood_swiglu4_stream_32,32,1,1,1,32,4,true,4)
BLOOD_AFFINE(blood_swiglu3_stream_32,32,4,2,1,32,3,true,4)
BLOOD_AFFINE_LAYOUT(blood_swiglu3_lanes_stream_16,32,4,1,1,16,3,true,4,true)
BLOOD_AFFINE_LAYOUT(blood_swiglu3_lanes_stream_32,32,4,2,1,32,3,true,4,true)

// Fragment layout, SIMD-vector specializations for low row counts. In a
// 16x16 tile, each lane holds four neighboring columns from two rows.
template<int NR, int OUT, int UNROLL, int MODE, int BITS, bool LANES=false>
inline void frag_apply(device const uint *w,device const uint *sb,
    device const bfloat *x,device bfloat *y,constant uint *p,
    uint3 tg,ushort lane,ushort sg,ushort nsg) {
    uint K=p[0],N=p[1],M=p[2],G=p[3];
    uint n0=(tg.x*nsg+sg)*(16*OUT);
    uint m0=tg.y*NR;
    if(n0>=N || m0>=M) return;
    uint r=((lane>>1)&3)+((lane>>2)&4);
    uint col=(lane&1)*4+(lane&8);
    float2 accum[OUT][NR] = {};
    #pragma clang loop unroll_count(UNROLL)
    for(uint k=0;k<K;k+=16) {
        float4 u[NR];
        #pragma clang loop unroll(full)
        for (int m=0;m<NR;++m) {
            u[m]=float4(*(device const bfloat4*)(x+min(m0+m,M-1)*K+k+col));
        }
        #pragma clang loop unroll(full)
        for(int o=0;o<OUT;++o) {
            uint n=n0+o*16;
            if(n>=N) continue;
            uint code=fragment_codes<BITS,LANES>(w,n,K,k,lane);
            uint2 ab=*(device const uint2*)(sb+n*(K/G)+16*(k/G)+r*2);
            #pragma clang loop unroll(full)
            for(int z=0;z<2;++z) {
                uint q=code>>(z*4*BITS);
                float2 coef=sb_pair(ab[z]);
                float4 v;
                if(MODE==0) v=float4((uint4(q)>>uint4(0,BITS,2*BITS,3*BITS))&uint4((1<<BITS)-1));
                else {
                    ushort4 bits=((ushort4(ushort(q))>>ushort4(0,BITS,2*BITS,3*BITS))&ushort4((1<<BITS)-1))|ushort4(0x6400);
                    v=float4(as_type<half4>(bits)-half4(1024.0h));
                }
                float4 w4=float4(bfloat4(fma(v,coef.x,coef.y)));
                #pragma clang loop unroll(full)
                for(int m=0;m<NR;++m) {
                    if (MODE==2) {
                        float a=accum[o][m][z];
                        #pragma clang loop unroll(full)
                        for(int d=0;d<4;++d) a=fma(u[m][d],w4[d],a);
                        accum[o][m][z]=a;
                    } else {
                        accum[o][m][z] += dot(u[m],w4);
                    }
                }
            }
        }
    }
    #pragma clang loop unroll(full)
    for(int o=0;o<OUT;++o) {
        uint n=n0+o*16;
        #pragma clang loop unroll(full)
        for(int m=0;m<NR;++m) {
            float2 v=accum[o][m];
            v+=simd_shuffle_xor(v,1);
            v+=simd_shuffle_xor(v,8);
            if (col==0 && n<N && m0+m<M) {
                y[(m0+m)*N+n+r]=bfloat(v.x);
                y[(m0+m)*N+n+r+8]=bfloat(v.y);
            }
        }
    }
}

#define BLOOD_SIMD16_LAYOUT(name, nr, out, unroll, mode, bits, lanes) \
kernel void name(device const uint *w [[buffer(0)]],device const uint *sb [[buffer(1)]], \
    device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]], \
    constant uint *p [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]], \
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort nsg [[simdgroups_per_threadgroup]]) { \
    frag_apply<nr,out,unroll,mode,bits,lanes>(w,sb,x,y,p,tg,lane,sg,nsg); \
}

#define BLOOD_SIMD16(name, nr, out, unroll, mode, bits) \
    BLOOD_SIMD16_LAYOUT(name, nr, out, unroll, mode, bits, false)

BLOOD_SIMD16_LAYOUT(blood_fragment3_lanes_vec,1,1,8,2,3,true)
BLOOD_SIMD16(blood_fragment4_vec,1,1,8,2,4)
BLOOD_SIMD16(blood_fragment3_vec,1,1,8,2,3)

// Portable reduction for older GPUs or forced SIMD mode. Each lane owns
// exactly one output. Decode a 16x16 tile using the same lane permutation
// as the checkpoint. This path makes no assumptions about tensor fragments.
kernel void blood_fragment4_mv(
    device const uint *w [[buffer(0)]], device const uint *sb [[buffer(1)]],
    device const bfloat *x [[buffer(2)]], device bfloat *y [[buffer(3)]],
    constant uint *p [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort nsg [[simdgroups_per_threadgroup]]) {
    uint k=p[0], n=p[1], m=group.y;
    uint row=(group.x*nsg+sg)*32+lane;
    if (row>=n || m>=p[2]) return;
    uint plane=(row/16)*16;
    uint own=((row&4)*4)+((row&3)*2);
    float acc=0;
    for (uint i=0;i<k;i+=16) {
        uint ab=sb[plane*(k/p[3])+16*(i/p[3])+(row&7)*2+((row&8)>>3)];
        float2 coeff=sb_pair(ab);
        #pragma clang loop unroll(full)
        for (int j=0;j<4;++j) {
            uint q=w[plane*(k/8)+i*2+own+((j&2)*4)+(j&1)]>>((row&8)*2);
            float4 num=float4((uint4(q)>>uint4(0,4,8,12))&15u);
            float4 wt=float4(bfloat4(fma(num,coeff.x,coeff.y)));
            float4 input=float4(*(device const bfloat4 *)(x+m*k+i+4*j));
            acc+=dot(wt,input);
        }
    }
    y[m*n+row]=bfloat(acc);
}

// Text graph. The position is the committed prefix at submission. A rejected
// speculative suffix is overwritten on the next call and is never attended to.
constant constexpr uint HIDDEN = 6656;
constant constexpr uint ATTN = 4096;
constant constexpr uint HEAD_DIM = 128;
constant constexpr uint MLP = 19968;
constant constexpr uint VOCAB = 202048;
constant constexpr uint WINDOW = 2048;
constant constexpr uint MASK_ID = 201818;
constant constexpr uint CROSS_SECTION = 5*HIDDEN;
constant constexpr uint QKV_GATE = 8704;
constant constexpr uint DRAFT_QKV = 6144;
constant constexpr uint NORM_THREADS = 256;

inline float norm_factor(float partial, float eps, uint count, ushort tid, threadgroup float *tmp) {
    float sum = simd_sum(partial);
    if ((tid&31)==0) tmp[tid/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float square_sum = simd_sum((tid&31)<8 ? tmp[tid&31] : 0.0f);
    // Use a separate scratch area for each distinct reduction.
    return rsqrt(square_sum/float(count)+eps);
}

kernel void glimmer_embed(
    device const uint *w [[buffer(0)]], device const uint *sb [[buffer(1)]],
    device const uint *ids [[buffer(2)]], device bfloat *x [[buffer(3)]],
    constant uint *p [[buffer(4)]], constant uint *ctrl [[buffer(7)]],
    uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    // p[0] = affine group, p[1] = bits, p[2] = 0 target, 1 DFlash-2.
    const int g=p[0], bits=p[1];
    const uint id = p[2] && row>0 ? MASK_ID : min(ids[ctrl[0]+row], VOCAB-1);
    threadgroup float tmp[8];
    float values[26];
    float sum=0;
    #pragma clang loop unroll(full)
    for (int i=0; i<26; ++i) {
        uint index=id*HIDDEN+tid+i*NORM_THREADS;
        // The table has 1.345 billion entries. Divide before multiplying
        // to keep high-numbered vocabulary and mask IDs in range at Q4/Q8.
        uint packed=w[index/(32u/bits)];
        float2 affine=sb_pair(sb[index/g]);
        uint code = (packed >> ((index*bits)&31)) & ((1u<<bits)-1);
        float v = float(bfloat(fma(float(code),affine.x,affine.y)));
        values[i]=v;
        sum=fma(v,v,sum);
    }
    float scale = p[2] ? 1.0f : norm_factor(sum,1e-5f,HIDDEN,tid,tmp);
    #pragma clang loop unroll(full)
    for (int i=0; i<26; ++i) x[row*HIDDEN+tid+i*NORM_THREADS]=bfloat(values[i]*scale);
}

// Target has zero-centred RMS weights. Pre-norm eps is 1e-5, post-norm
// eps is 1e-8. The residual add is BF16 before the next RMS reduction.
// mode = 0 first input, 1 sandwich, 2 final sandwich, 3 plain RMS.
// Reference scalar load order. Keep this route for strict verification
// and for measuring the optimized RMS kernel independently of graph changes.
kernel void glimmer_norm_reference(
    device bfloat *x [[buffer(0)]], device const bfloat *branch [[buffer(1)]],
    device const bfloat *post [[buffer(2)]], device const bfloat *pre [[buffer(3)]],
    device bfloat *y [[buffer(4)]], device bfloat *tap [[buffer(5)]],
    constant uint *p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float temp[16];
    float v[26], sum=0;
    uint base=row*HIDDEN+tid;
    bool add_residual = p[0]==1 || p[0]==2;
    #pragma clang loop unroll(full)
    for (int i=0; i<26; ++i) {
        int idx=base+i*NORM_THREADS;
        float a = add_residual ? float(branch[idx]) : float(x[idx]);
        v[i]=a;
        sum=fma(a,a,sum);
    }
    if (add_residual) {
        float inv = norm_factor(sum,1e-8f,HIDDEN,tid,temp);
        sum=0;
        #pragma clang loop unroll(full)
        for (int i=0; i<26; ++i) {
            int j=tid+i*NORM_THREADS;
            float scaled = v[i]*inv*(1.0f+float(post[j]));
            bfloat next = x[row*HIDDEN+j]+bfloat(scaled);
            x[row*HIDDEN+j] = next;
            if (p[1]<5) tap[row*CROSS_SECTION+p[1]*HIDDEN+j]=next;
            v[i] = float(next);
            sum = fma(v[i],v[i],sum);
        }
    }
    float inv = norm_factor(sum,1e-5f,HIDDEN,tid,temp+8);
    #pragma clang loop unroll(full)
    for (int i=0; i<26; ++i) {
        int j=tid+i*NORM_THREADS;
        float gain=float(pre[j])+(p[0]<2 ? 1.0f : 0.0f);
        y[row*HIDDEN+j]=bfloat(v[i]*inv*gain);
    }
}

// The two independent reductions use disjoint scratch so the first SIMD
// group can start squaring the preloaded residual while the last is finishing
// the branch reduction. Reading both BF16 gains before the first barrier
// overlaps all three device reads for a single-row decode.

kernel void glimmer_norm(
    device bfloat *x [[buffer(0)]], device const bfloat *branch [[buffer(1)]],
    device const bfloat *post [[buffer(2)]], device const bfloat *pre [[buffer(3)]],
    device bfloat *y [[buffer(4)]], device bfloat *tap [[buffer(5)]],
    constant uint *p [[buffer(6)]], uint row [[threadgroup_position_in_grid]],
    ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[16];
    float v[26];
    bfloat saved[26], post_weight[26], pre_weight[26];
    float sum=0.0f;
    const bool residual=p[0]!=0;
    device bfloat *base=x+row*HIDDEN;
    #pragma clang loop unroll(full)
    for (int i=0;i<26;++i) {
        uint j=tid+i*NORM_THREADS;
        pre_weight[i]=pre[j];
        if (residual) {
            saved[i]=base[j];
            post_weight[i]=post[j];
        }
        float a=residual ? float(branch[row*HIDDEN+j]) : float(base[j]);
        v[i]=a;
        sum=fma(a,a,sum);
    }
    if (residual) {
        const float factor=norm_factor(sum,1e-8f,HIDDEN,tid,tmp);
        sum=0;
        #pragma clang loop unroll(full)
        for (int i=0;i<26;++i) {
            uint j=tid+i*NORM_THREADS;
            bfloat increment=bfloat(v[i]*factor*(1.0f+float(post_weight[i])));
            bfloat next=saved[i]+increment;
            base[j]=next;
            if (p[1]<5) tap[row*CROSS_SECTION+p[1]*HIDDEN+j]=next;
            float a=float(next);
            v[i]=a;
            sum=fma(a,a,sum);
        }
    }
    const float factor=norm_factor(sum,1e-5f,HIDDEN,tid,tmp+8);
    #pragma clang loop unroll(full)
    for (int i=0;i<26;++i) {
        uint j=tid+i*NORM_THREADS;
        float gain=float(pre_weight[i])+(p[0]<2 ? 1.0f : 0.0f);
        y[row*HIDDEN+j]=bfloat(v[i]*factor*gain);
    }
}

// QK unit RMS and split-half RoPE. The 13 global layers do not rotate.
// Every sliding cache has an extra verification tile to preserve live
// context even if a block straddles the end of the 2048-token window.
// RoPE follows the logical token index. The physical cache position is
// distinct for every candidate, including the two children of one prefix.
inline void glimmer_qk_core(device bfloat *qkvg,device bfloat *cache,constant uint *p,
                           constant uint *ctrl,uint2 tg,ushort lane,ushort simd,uint skip) {
    uint head=tg.x*2+simd;
    uint row=tg.y;
    uint physical=ctrl[0]+row;
    uint pos=physical-skip;
    uint d=lane*2;
    uint base=row*QKV_GATE+head*HEAD_DIM+d;
    float2 a=float2(*(device const bfloat2*)(qkvg+base));
    float2 b=float2(*(device const bfloat2*)(qkvg+base+64));
    float r=rsqrt(simd_sum(dot(a,a)+dot(b,b))*(1.0f/128.0f)+1e-5f);
    a=float2(bfloat2(a*r));
    b=float2(bfloat2(b*r));
    if (head<32) {
        a=float2(bfloat2(a*3.87f));
        b=float2(bfloat2(b*3.87f));
    }
    if (p[1]) {
        float2 angles=float(pos)*exp2(float2(d,d+1)*(-log2(500000.0f)/64.f));
        float2 c=cos(angles), s=sin(angles);
        float2 tmp=a*c-b*s;
        b=b*c+a*s;
        a=tmp;
    }
    if (head<32) {
        *(device bfloat2 *)(qkvg+base)=bfloat2(a);
        *(device bfloat2 *)(qkvg+base+64)=bfloat2(b);
    } else {
        uint slot=(physical%p[0])*512+(head-32)*128+d;
        *(device bfloat2 *)(cache+slot)=bfloat2(a);
        *(device bfloat2 *)(cache+slot+64)=bfloat2(b);
        *(device bfloat2 *)(cache+slot+256)=*(device const bfloat2 *)(qkvg+base+256);
        *(device bfloat2 *)(cache+slot+320)=*(device const bfloat2 *)(qkvg+base+320);
    }
}

kernel void glimmer_qk(
    device bfloat *qkvg [[buffer(0)]], device bfloat *cache [[buffer(1)]],
    constant uint *p [[buffer(2)]], constant uint *ctrl [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    glimmer_qk_core(qkvg,cache,p,ctrl,tg,lane,simd,0);
}

// Each path occupies a contiguous physical row range. Return (first physical
// row, logical position of that row). QK and attention MUST use the same map.
// The second alternative, if present, can diverge at a different position.
inline uint2 glimmer_route(device const uint *layout,uint row) {
    const uint meta=layout[3];
    if (row>=(meta&255u)) return uint2(meta&255u,(meta>>8)&255u);
    return uint2(layout[0],layout[1]);
}

kernel void glimmer_qk_branch(
    device bfloat *qkvg [[buffer(0)]], device bfloat *cache [[buffer(1)]],
    device const uint *layout [[buffer(2)]], constant uint *p [[buffer(3)]], constant uint *ctrl [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort simd [[simdgroup_index_in_threadgroup]]) {
    const uint2 route=glimmer_route(layout,tg.y);
    glimmer_qk_core(qkvg,cache,p,ctrl,tg,lane,simd,tg.y>=route.x?route.x-route.y:0);
}

inline float4 read4(device const bfloat *ptr) {
    return float4(*(device const bfloat4 *)ptr);
}

// Streaming, online softmax with no materialized score matrix. Each subgroup
// covers a contiguous stripe of the context. Merge stripes in FP32 before
// rounding the attention result and applying the separate sigmoid gate.
// DFlash-2 has four query heads per KV group and a bidirectional block.
// All three variants keep the same per-stripe online softmax accumulation.
template<int HEADS, int U, bool DRAFT, bool BRANCH=false, int SLOTS=8>
inline void grouped_attention(
    device const bfloat *qkvg, device const bfloat *cache,
    device bfloat *out, constant uint *p,
    constant uint *ctrl, uint2 tg,
    ushort lane, ushort sg,
    ushort sgs, threadgroup float4 *partial, threadgroup float2 *stats,
    device const uint *layout=nullptr) {
    // The prompt variant has exactly four online-softmax stripes and the
    // same score and FP32 update order per head as glimmer_attention_pair.
    if constexpr (SLOTS==4) { if (sgs!=4) return; }
    const uint r=tg.x*HEADS,row=tg.y;
    uint jump=0,first=UINT_MAX;
    if constexpr (BRANCH) {
        if (row>=layout[0]) {
            const uint2 route=glimmer_route(layout,row);
            jump=route.x-route.y;
            first=ctrl[0]+route.y;
        }
    }
    const uint t=ctrl[0]+row-jump;
    constexpr uint Q_STRIDE=DRAFT ? DRAFT_QKV : QKV_GATE;
    constexpr uint PER_KV=DRAFT ? 4 : 16;
    constexpr uint HALF_WIDTH=DRAFT ? 1024 : 256;
    uint begin=DRAFT ? (ctrl[0]>WINDOW ? ctrl[0]-WINDOW : 0)
                     : (p[1] && t+1>WINDOW ? t+1-WINDOW : 0);
    uint end=DRAFT ? ctrl[0]+p[1] : t+1;
    uint qb=row*Q_STRIDE+r*128+4*lane;
    float4 q[HEADS],numerator[HEADS];
    float sum[HEADS],maxscore[HEADS];
    #pragma clang loop unroll(full)
    for (int h=0;h<HEADS;++h) {
        q[h]=read4(qkvg+qb+128*h)*(1.4426950408889634f*0.08838834764831845f);
        maxscore[h]=-INFINITY;
        sum[h]=0;
        numerator[h]=0;
    }
    // A pair never crosses the boundary between KV heads. Each
    // consumed row is read only once, including during verification.
    static_assert(PER_KV%HEADS==0, "Query groups must fit a KV head");
    const uint stride=p[0], base=(r/PER_KV)*128+4*lane;
    uint j=begin+sg;
    // Computing a single remainder here avoids a dynamic divide in
    // every iteration. The full-chunk loop can wrap at most once.
    uint head=j%stride;
    for (;j+(U-1)*sgs<end;j+=U*sgs) {
        // Launch independent loads before their dependent reductions.
        // Keep the original stripe assignment, score order and FP32 FMAs.
        float4 keys[U],values[U];
        #pragma clang loop unroll(full)
        for (int i=0;i<U;++i) {
            uint idx=head+i*sgs;
            // Preserve the logical softmax stripe order. Only redirect
            // reads at or past the alternate path's first differing ID.
            if constexpr (BRANCH) idx+=j+i*sgs>=first?jump:0;
            uint k=(idx>=stride?idx-stride:idx)*(2*HALF_WIDTH)+base;
            keys[i]=read4(cache+k);
            values[i]=read4(cache+k+HALF_WIDTH);
        }
        head+=U*sgs;
        if (head>=stride) head-=stride;
        #pragma clang loop unroll(full)
        for (int h=0;h<HEADS;++h) {
            float scores[U];
            #pragma clang loop unroll(full)
            for (int i=0;i<U;++i) scores[i]=simd_sum(dot(q[h],keys[i]));
            #pragma clang loop unroll(full)
            for (int i=0;i<U;++i) {
                float next=max(scores[i],maxscore[h]);
                float a,b;
                if constexpr (SLOTS==4) {
                    // One of a,b is exp2(0) at each update. Evaluate only
                    // the other exponent without rearranging the FMAs.
                    float diff=maxscore[h]-scores[i];
                    float inv=exp2(-abs(diff));
                    a=diff<0.f?inv:1.f;
                    b=diff<0.f?1.f:inv;
                } else {
                    a=exp2(maxscore[h]-next); b=exp2(scores[i]-next);
                }
                numerator[h]=fma(numerator[h],a,values[i]*b);
                sum[h]=fma(sum[h],a,b);
                maxscore[h]=next;
            }
        }
    }
    // A residual stripe may cross the physical end of the local ring.
    for (;j<end;j+=sgs) {
        uint source=j;
        if constexpr (BRANCH) source+=j>=first?jump:0;
        uint k=(source%stride)*(2*HALF_WIDTH)+base;
        float4 key=read4(cache+k), value=read4(cache+k+HALF_WIDTH);
        #pragma clang loop unroll(full)
        for (int h=0;h<HEADS;++h) {
            float score=simd_sum(dot(q[h],key));
            float next=max(score,maxscore[h]);
            float a=exp2(maxscore[h]-next), b=exp2(score-next);
            numerator[h]=fma(numerator[h],a,value*b);
            sum[h]=fma(sum[h],a,b);
            maxscore[h]=next;
        }
    }

    #pragma clang loop unroll(full)
    for (int h=0;h<HEADS;++h) {
        partial[(h*SLOTS+sg)*32+lane]=numerator[h];
        if (lane==0) stats[h*SLOTS+sg]=float2(maxscore[h],sum[h]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort h=sg;h<HEADS;h+=sgs) {
        float top=stats[h*SLOTS].x;
        for (ushort i=1;i<sgs;++i) top=max(top,stats[h*SLOTS+i].x);
        float4 v=0;
        float denom=0;
        for (ushort i=0;i<sgs;++i) {
            float mult=exp2(stats[h*SLOTS+i].x-top);
            denom+=mult*stats[h*SLOTS+i].y;
            v=fma(partial[(h*SLOTS+i)*32+lane],mult,v);
        }
        bfloat4 act=bfloat4(v/denom);
        if (!DRAFT) {
            bfloat4 gate=bfloat4(1.0f/(1.0f+exp(-read4(qkvg+qb+h*128+4608))));
            act*=gate;
        }
        *(device bfloat4*)(out+row*ATTN+(r+h)*128+4*lane)=act;
    }
}

#define BLOOD_ATTENTION(name, heads, u, draft, slots) \
kernel void name( \
    device const bfloat *qkvg [[buffer(0)]], device const bfloat *cache [[buffer(1)]], \
    device bfloat *out [[buffer(2)]], constant uint *p [[buffer(3)]], \
    constant uint *ctrl [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]], \
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]], \
    ushort sgs [[simdgroups_per_threadgroup]])  \
{ threadgroup float4 partial[heads*32*slots]; \
  threadgroup float2 stats[heads*slots]; \
  grouped_attention<heads,u,draft,false,slots>(qkvg,cache,out,p,ctrl,tg,lane,sg,sgs,partial,stats); }

BLOOD_ATTENTION(glimmer_attention_vec,1,8,false,8)
BLOOD_ATTENTION(glimmer_attention_pair,2,4,false,8)
BLOOD_ATTENTION(dflash_attention_pair,2,4,true,8)
// Four adjacent query heads share a KV stream. The full loop reads
// six positions per stripe and never crosses a group of sixteen heads.
BLOOD_ATTENTION(glimmer_attention_prompt,4,6,false,4)
#undef BLOOD_ATTENTION

kernel void glimmer_attention_branch(
    device const bfloat *qkvg [[buffer(0)]], device const bfloat *cache [[buffer(1)]],
    device bfloat *out [[buffer(2)]],device const uint *layout [[buffer(3)]],
    constant uint *p [[buffer(4)]],constant uint *ctrl [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]], ushort sgs [[simdgroups_per_threadgroup]]) {
    threadgroup float4 partial[2*32*8];
    threadgroup float2 stats[2*8];
    grouped_attention<2,4,false,true>(qkvg,cache,out,p,ctrl,tg,lane,sg,sgs,partial,stats,layout);
}

// Keep all query heads of one target KV group in a 16 by 128 cooperative
// tensor. Each SIMD group streams a stripe of complete 32-position tiles.
template<bool DRAFT, uint GROUPS>
inline void grouped_attention_tile(
    device const bfloat *qkvg, device const bfloat *cache, device bfloat *out,
    constant uint *p, constant uint *ctrl, uint2 tg, ushort lane, ushort sg,
    threadgroup float4 *scratch, threadgroup float2 *stats) {
    constexpr int W=32;
    constexpr uint STEP=8;
    static_assert(GROUPS==2 || GROUPS==4, "Expected two or four attention stripes");
    constexpr uint sgs=GROUPS;
    constexpr auto qk_desc=mpp::tensor_ops::matmul2d_descriptor(
        16,32,16,false,true,true,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv_desc=mpp::tensor_ops::matmul2d_descriptor(
        16,W,16,false,false,true,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<qk_desc,execution_simdgroup> qk;
    mpp::tensor_ops::matmul2d<pv_desc,execution_simdgroup> pv;
    auto q=qk.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto key=qk.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto score=qk.template get_destination_cooperative_tensor<decltype(q),decltype(key),float>();
    auto prob=pv.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto val=pv.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto probval=pv.template get_destination_cooperative_tensor<decltype(prob),decltype(val),float>();
    const uint col=(lane&1u)*4+(lane&8u);
    const uint row=((lane>>1)&3u)+((lane>>2)&4u);
    // Draft rows form a single bidirectional block. Four positions with
    // four query heads each see exactly the same keys and values.
    const uint pos0=DRAFT ? 4*tg.y : tg.y;
    const uint prev=ctrl[0];
    const uint t=prev+pos0;
    const uint begin=DRAFT ? (prev>WINDOW?prev-WINDOW:0) : (p[1] && t+1>WINDOW?t+1-WINDOW:0);
    const uint end=DRAFT ? prev+p[1] : t+1;
    const uint cap=p[0];
    const uint base=tg.x*128;
    constexpr uint HALF_WIDTH=DRAFT?1024:256;
    constexpr uint STRIDE=DRAFT?DRAFT_QKV:QKV_GATE;
    constexpr uint HEADS=DRAFT?4:16;
    uint qoffset[2],offset[2];
    bool active[2];
    #pragma clang loop unroll(full)
    for (int z=0;z<2;++z) {
        const uint r=row+8*z, n=pos0+(DRAFT?r/HEADS:0);
        const uint h=tg.x*HEADS+(r%HEADS);
        active[z]=!DRAFT || n<p[1];
        qoffset[z]=n*STRIDE+h*128;
        offset[z]=n*4096+h*128;
    }
    bfloat4 qq[8][2];
    #pragma clang loop unroll(full)
    for(int d=0;d<8;d++) {
        #pragma clang loop unroll(full)
        for(int z=0;z<2;z++) qq[d][z]=active[z]?*(device const bfloat4*)(qkvg+qoffset[z]+16*d+col):bfloat4(0);
    }
    float4 values[8][2];
    float2 high=-INFINITY,denom=0;
    #pragma clang loop unroll(full)
    for(int d=0;d<8;d++) {
        values[d][0]=0; values[d][1]=0;
    }
    uint start=begin+32*sg;
    // Mask the partial tile before reading cache memory. A newly
    // allocated tail may contain non-finite values and speculative rows
    // outside [begin,end) must never influence attention, even via 0*NaN.
    uint first=start%cap;
    for(uint j=start; j<end; j+=32*sgs) {
        uint slot[4];
        #pragma clang loop unroll(full)
        for(int z=0;z<4;z++) {
            uint s=(j+row+8*z<end) ? first+row+8*z : first;
            slot[z]=(s>=cap?s-cap:s)*(2*HALF_WIDTH)+base;
        }
        #pragma clang loop unroll(full)
        for(int i=0;i<16;++i) score[i]=0.0f;
        #pragma clang loop unroll_count(STEP)
        for(int d=0;d<8;++d) {
            #pragma clang loop unroll(full)
            for(int z=0;z<4;++z) {
                bfloat4 k=*(device const bfloat4*)(cache+slot[z]+16*d+col);
                #pragma clang loop unroll(full)
                for(int i=0;i<4;++i) {
                    if(z<2) q[4*z+i]=qq[d][z][i];
                    key[4*z+i]=k[i];
                }
            }
            qk.run(q,key,score);
        }
        float2 local=high;
        #pragma clang loop unroll(full)
        for(int z=0;z<4;++z) {
            #pragma clang loop unroll(full)
            for(int i=0;i<4;++i) {
                float logit=j+col+i+(z/2)*16<end ? score[4*z+i]*0.12751743082459868f : -INFINITY;
                score[4*z+i]=logit;
                local[z%2]=max(local[z%2],logit);
            }
        }
        local=max(local,simd_shuffle_xor(local,1));
        local=max(local,simd_shuffle_xor(local,8));
        float2 update=exp2(high-local);
        high=local;
        denom*=update;
        // The score tile covers 32 positions. Reuse the 16x32x16
        // multiply for the two 16-position slices of P times V.
        #pragma clang loop unroll(full)
        for(int strip=0;strip<2;++strip) {
            float2 mass=0;
            bfloat rem[8],upper[8];
            #pragma clang loop unroll(full)
            for (int z=0;z<2;++z) {
                #pragma clang loop unroll(full)
                for(int i=0;i<4;++i) {
                    float f=exp2(score[strip*8+z*4+i]-high[z]);
                    upper[4*z+i]=bfloat(f);
                    rem[4*z+i]=bfloat(f-float(upper[4*z+i]));
                    mass[z]+=f;
                }
            }
            mass+=simd_shuffle_xor(mass,1);
            mass+=simd_shuffle_xor(mass,8);
            denom+=mass;
            // Load each 16 by 32 value panel once. The two products add
            // the BF16 probability and its BF16 remainder to the same FP32
            // numerator. Keep the online rescale outside both matrix products.
            // Two panels at a time avoid spilling the full register tile.
            #pragma clang loop unroll_count(2)
            for(int block=0;block<128/W;++block) {
                #pragma clang loop unroll(full)
                for(int i=0;i<W/16;++i) {
                    #pragma clang loop unroll(full)
                    for(int z=0;z<2;++z) {
                        bfloat4 b=*(device const bfloat4 *)(cache+slot[2*strip+z]+HALF_WIDTH+W*block+16*i+col);
                        #pragma clang loop unroll(full)
                        for(int c=0;c<4;c++) {
                            val[8*i+4*z+c]=b[c];
                            probval[8*i+4*z+c]=values[block*W/16+i][z][c]*update[z];
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for(int i=0;i<8;++i) prob[i]=upper[i];
                pv.run(prob,val,probval);
                #pragma clang loop unroll(full)
                for(int i=0;i<8;++i) prob[i]=rem[i];
                pv.run(prob,val,probval);
                #pragma clang loop unroll(full)
                for (int i=0;i<W/16;++i) {
                    #pragma clang loop unroll(full)
                    for (int z=0;z<2;++z) {
                        #pragma clang loop unroll(full)
                        for(int c=0;c<4;++c) values[block*W/16+i][z][c]=probval[8*i+4*z+c];
                    }
                }
            }
            // The second 16-position strip uses the same high watermark.
            // Rescale the old numerator exactly once, even at a ring wrap.
            update=float2(1.f);
        }
        first+=32*sgs; if(first>=cap) first-=cap;
    }
    // Each SIMD group keeps its own output columns in registers. For
    // every other stripe, exchange 16 rows x 128 FP32 values. A wide
    // prompt can use two stripes per row and fit the exchange in 8 KiB.
    {
        if (col==0) {
            stats[sg*16+row]=float2(high.x,denom.x);
            stats[sg*16+row+8]=float2(high.y,denom.y);
        }
        #pragma clang loop unroll(full)
        for (uint d=0;d<8;++d) {
            uint receiver=d%sgs;
            if (sg!=receiver) {
                uint slice=(uint(sg)+uint(sgs)-1-receiver)%uint(sgs);
                #pragma clang loop unroll(full)
                for (uint z=0;z<2;++z) scratch[slice*512+d*64+z*32+lane]=values[d][z];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float2 top=high;
        for(uint i=0;i<sgs;++i) {
            top=max(top,float2(stats[i*16+row].x,stats[i*16+row+8].x));
        }
        float2 a=exp2(high-top);
        denom*=a;
        #pragma clang loop unroll(full)
        for (uint z=0;z<2;++z) {
            for(uint d=sg;d<8;d+=sgs) values[d][z]*=a[z];
        }
        for(uint i=0;i<sgs-1;++i) {
            uint src=(sg+i+1)%sgs;
            float2 b=exp2(float2(stats[src*16+row].x,stats[src*16+row+8].x)-top);
            denom+=b*float2(stats[src*16+row].y,stats[src*16+row+8].y);
            #pragma clang loop unroll(full)
            for(uint z=0;z<2;++z) {
                for(uint d=sg;d<8;d+=sgs) {
                    values[d][z]=fma(scratch[i*512+d*64+z*32+lane],b[z],values[d][z]);
                }
            }
        }
    }
    for(uint z=0;z<2;++z) {
        if(active[z]) {
            for (uint d=sg;d<8;d+=sgs) {
                bfloat4 act=bfloat4(values[d][z]/denom[z]);
                if (!DRAFT) {
                    bfloat4 gate=bfloat4(1.f/(1.f+exp(-read4(qkvg+qoffset[z]+d*16+col+4608))));
                    act*=gate;
                }
                *(device bfloat4*)(out+offset[z]+d*16+col)=act;
            }
        }
    }
}

#define BLOOD_ATTENTION_TILE(name, draft, groups) \
kernel void name( \
    device const bfloat *qkvg [[buffer(0)]], device const bfloat *cache [[buffer(1)]], \
    device bfloat *out [[buffer(2)]], constant uint *p [[buffer(3)]], \
    constant uint *ctrl [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]], \
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) \
{ threadgroup float4 partial[(groups-1)*512]; threadgroup float2 stats[groups*16]; \
  grouped_attention_tile<draft,groups>(qkvg,cache,out,p,ctrl,tg,lane,sg,partial,stats); }
BLOOD_ATTENTION_TILE(glimmer_attention_tile,false,4)
BLOOD_ATTENTION_TILE(glimmer_attention_ingest,false,2)
BLOOD_ATTENTION_TILE(dflash_attention_tile,true,4)
#undef BLOOD_ATTENTION_TILE


kernel void glimmer_attention(
    device const bfloat *qkvg [[buffer(0)]], device const bfloat *cache [[buffer(1)]],
    device bfloat *out [[buffer(2)]], constant uint *p [[buffer(3)]],
    constant uint *ctrl [[buffer(7)]], uint2 tg [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
    ushort sgs [[simdgroups_per_threadgroup]]) {
    const uint h=tg.x, row=tg.y, t=ctrl[0]+row;
    uint begin = p[1] && t+1>WINDOW ? t+1-WINDOW : 0;
    uint end=t+1;
    uint qbase=row*QKV_GATE+h*128+4*lane;
    float4 q=read4(qkvg+qbase)*(1.4426950408889634f*0.08838834764831845f);
    float maxscore=-INFINITY;
    float sum=0;
    float4 numerator=0;
    for (uint j=begin+sg;j<end;j+=sgs) {
        uint k=(j%p[0])*512+(h/16)*128+4*lane;
        float score=simd_sum(dot(q,read4(cache+k)));
        float next=max(score,maxscore);
        float a=exp2(maxscore-next), b=exp2(score-next);
        numerator = fma(numerator,a,read4(cache+k+256)*b);
        sum=fma(sum,a,b);
        maxscore=next;
    }
    threadgroup float4 partial[32*8];
    threadgroup float2 stats[8];
    partial[sg*32+lane]=numerator;
    if (lane==0) stats[sg]=float2(maxscore,sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg==0) {
        float top=stats[0].x;
        for (ushort i=1; i<sgs; ++i) top=max(top,stats[i].x);
        float4 v=0;
        float denom=0;
        for (ushort i=0;i<sgs;++i) {
            float mult=exp2(stats[i].x-top);
            denom+=mult*stats[i].y;
            v=fma(partial[i*32+lane],mult,v);
        }
        bfloat4 act=bfloat4(v/denom);
        bfloat4 gate=bfloat4(1.0f/(1.0f+exp(-read4(qkvg+qbase+4608))));
        *(device bfloat4*)(out+row*ATTN+h*128+4*lane)=act*gate;
    }
}

kernel void glimmer_swiglu(device const bfloat *gu [[buffer(0)]],device bfloat *out [[buffer(1)]],
                            uint2 gid [[thread_position_in_grid]]) {
    uint k=gid.y*(2*MLP)+gid.x*4;
    float4 g=read4(gu+k);
    bfloat4 up=*(device const bfloat4 *)(gu+k+MLP);
    *(device bfloat4 *)(out+gid.y*MLP+gid.x*4)=bfloat4(g/(1.0f+exp(-g)))*up;
}

// The text head is a positive multiplier and monotone soft cap. Greedy
// selection uses pre-cap BF16 logits. Return lower IDs for equal scores.
inline uint2 glimmer_reduce_argmax(float mx, uint id, ushort tid, threadgroup uint2 *temp) {
    float best = simd_max(mx);
    uint winner = simd_min(mx==best?id:UINT_MAX);
    if (!(tid&31)) temp[tid>>5]=uint2(winner,as_type<uint>(best));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The DFlash merge advances a private cursor in EACH SIMD group.
    // Comparing the threadgroup-wide index to 8 broadcasts a valid winner
    // only to group zero. A winner owned by groups 1..7 is then returned
    // repeatedly. Let every group independently reduce the same eight pairs.
    ushort lane=tid&31;
    uint2 pair=lane<8 ? temp[lane] : uint2(UINT_MAX,as_type<uint>(-INFINITY));
    float val=as_type<float>(pair.y);
    best=simd_max(val);
    winner=simd_min(val==best?pair.x:UINT_MAX);
    return uint2(winner,as_type<uint>(best));
}

kernel void glimmer_partial_max(device const bfloat *x [[buffer(0)]], device uint2 *partial [[buffer(1)]],
                                constant uint *p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint2 temp[8];
    uint base=tg.x*1024+tid;
    float val=-INFINITY;
    uint id=UINT_MAX;
    for (uint i=base;i<min((tg.x+1)*1024,p[0]);i+=256) {
        float v=float(x[tg.y*p[0]+i]);
        if (v>val) { id=i; val=v; }
    }
    uint2 pair=glimmer_reduce_argmax(val,id,tid,temp);
    if (tid==0) partial[tg.y*((p[0]+1023)/1024)+tg.x]=pair;
}

kernel void glimmer_token(device const uint2 *partial [[buffer(0)]], device uint *result [[buffer(1)]],
                           constant uint *p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint2 temp[8];
    uint count = (p[0]+1023)/1024;
    uint2 in = tid<count ? partial[row*count+tid] : uint2(UINT_MAX,as_type<uint>(-INFINITY));
    uint2 pair = glimmer_reduce_argmax(as_type<float>(in.y),in.x,tid,temp);
    if (tid==0) {
        result[row]=pair.x;
        result[16+row]=pair.y;
    }
}

// DFlash-2. Project only accepted target features into the assistant's five
// context caches. The temporary bidirectional proposal follows the prefix in
// the ring but never advances it. The next round overwrites those entries.
constant constexpr uint DRAFT_KERNEL = 1664;
constant constexpr uint DRAFT_GROUPS = 416;
constant constexpr uint SELECT_RANK = 256;

kernel void dflash_rms(device const bfloat *x [[buffer(0)]],device const bfloat *w [[buffer(1)]],
                       device bfloat *y [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float temp[8];
    float sum=0;
    float v[26];
    #pragma clang loop unroll(full)
    for (int i=0; i<26; ++i) {
        float value=float(x[row*HIDDEN+tid+256*i]);
        v[i]=value;
        sum=fma(value,value,sum);
    }
    float scale=norm_factor(sum,1e-5f,HIDDEN,tid,temp);
    #pragma clang loop unroll(full)
    for (int i=0; i<26; ++i) {
        uint k=tid+256*i;
        y[row*HIDDEN+k]=bfloat(v[i]*scale*float(w[k]));
    }
}

// DFlash-2's learned input-conditioned causal convolutions. The checkpoint
// has two channels of coefficients, two taps, and a 16-wide group. Input and
// output must be distinct so a previous-row read cannot race with a store.
kernel void dflash_conv(device const bfloat *x [[buffer(0)]], device const bfloat *dyn [[buffer(1)]],
                        device const bfloat *base [[buffer(2)]],device bfloat *y [[buffer(3)]],
                        constant uint *p [[buffer(4)]],uint2 gid [[thread_position_in_grid]]) {
    uint d=gid.x*4, pos=gid.y, idx=pos*HIDDEN+d;
    uint branch=p[0]*2;
    uint coeff=pos*DRAFT_KERNEL+branch*DRAFT_GROUPS+d/16;
    bfloat4 value=(*(device const bfloat4*)(base+branch*HIDDEN+d)+dyn[coeff]) *
                   *(device const bfloat4*)(x+idx);
    if (pos>0) {
        value+=(*(device const bfloat4*)(base+(branch+1)*HIDDEN+d)+dyn[coeff+DRAFT_GROUPS]) *
                *(device const bfloat4*)(x+idx-HIDDEN);
    }
    if (p[0]) value+=*(device const bfloat4*)(y+idx);
    *(device bfloat4*)(y+idx)=value;
}

kernel void dflash_swiglu(device const bfloat *gu [[buffer(0)]],device bfloat *out [[buffer(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    uint k=gid.y*(2*MLP)+gid.x*4;
    float4 g=read4(gu+k);
    bfloat4 u=*(device const bfloat4 *)(gu+k+MLP);
    *(device bfloat4 *)(out+gid.y*MLP+gid.x*4)=bfloat4(g/(1.0f+exp(-g)))*u;
}

// Context inputs carry [k|v] from the last committed target rows. Proposal
// inputs carry [q|k|v]. q_norm/k_norm are learned, uncentred head weights.
kernel void dflash_qk(device bfloat *raw [[buffer(0)]], device const bfloat *qw [[buffer(1)]],
                      device const bfloat *kw [[buffer(2)]], device bfloat *cache [[buffer(3)]],
                      constant uint *p [[buffer(4)]], constant uint *ctrl [[buffer(7)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                      ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint row=tg.y, d=2*lane;
    bool is_ctx=p[1]!=0;
    uint h=tg.x*2+sg;
    bool query=!is_ctx && h<32;
    uint pos=(is_ctx?ctrl[0]-p[2]:ctrl[0])+row;
    uint stride=is_ctx?2048:DRAFT_QKV;
    uint first=row*stride+h*128+d;
    device const bfloat *gain=query?qw:kw;
    float2 a=float2(*(device const bfloat2 *)(raw+first));
    float2 b=float2(*(device const bfloat2 *)(raw+first+64));
    float inv=rsqrt(simd_sum(dot(a,a)+dot(b,b))*(1.0f/128.0f)+1e-5f);
    a=float2(bfloat2(a*inv*float2(*(device const bfloat2 *)(gain+d))));
    b=float2(bfloat2(b*inv*float2(*(device const bfloat2 *)(gain+d+64))));
    float2 theta=float(pos)*exp2(float2(d,d+1)*(-log2(500000.0f)/64.0f));
    float2 c=cos(theta), s=sin(theta);
    bfloat2 low=bfloat2(a*c-b*s), high=bfloat2(a*s+b*c);
    if (query) {
        *(device bfloat2 *)(raw+first)=low;
        *(device bfloat2 *)(raw+first+64)=high;
    } else {
        uint kv_head=is_ctx?h:h-32;
        uint k=(pos%p[0])*2048+kv_head*128+d;
        *(device bfloat2 *)(cache+k)=low;
        *(device bfloat2 *)(cache+k+64)=high;
        *(device bfloat2 *)(cache+k+1024)=*(device const bfloat2 *)(raw+first+1024);
        *(device bfloat2 *)(cache+k+1088)=*(device const bfloat2 *)(raw+first+1088);
    }
}

kernel void dflash_attention(device const bfloat *qkv [[buffer(0)]],device const bfloat *cache [[buffer(1)]],
                             device bfloat *out [[buffer(2)]], constant uint *p [[buffer(3)]],
                             constant uint *ctrl [[buffer(7)]],uint2 tg [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]],
                             ushort sgs [[simdgroups_per_threadgroup]]) {
    const uint h=tg.x,row=tg.y;
    uint begin=ctrl[0]>WINDOW?ctrl[0]-WINDOW:0, end=ctrl[0]+p[1];
    float4 q=read4(qkv+row*DRAFT_QKV+h*128+lane*4)*(1.4426950408889634f*0.08838834764831845f);
    float maxscore=-INFINITY,sum=0;
    float4 accum=0;
    for (uint j=begin+sg; j<end; j+=sgs) {
        uint at=(j%p[0])*2048+(h/4)*128+lane*4;
        float score=simd_sum(dot(q,read4(cache+at)));
        float next=max(maxscore,score);
        float a=exp2(maxscore-next),b=exp2(score-next);
        accum=fma(accum,a,read4(cache+at+1024)*b);
        sum=fma(sum,a,b);
        maxscore=next;
    }
    threadgroup float4 block[8*32];
    threadgroup float2 stats[8];
    block[sg*32+lane]=accum;
    if (!lane) stats[sg]=float2(maxscore,sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        float global=stats[0].x;
        for (int j=1;j<sgs;++j) global=max(global,stats[j].x);
        float4 o=0;
        float z=0;
        for (int i=0;i<sgs;++i) {
            float t=exp2(stats[i].x-global);
            o=fma(block[i*32+lane],t,o);
            z+=t*stats[i].y;
        }
        *(device bfloat4 *)(out+row*ATTN+h*128+lane*4)=bfloat4(o/z);
    }
}

// Selector features for proposal positions 1..B-1 only. The first row is the
// committed anchor. One simdgroup computes a rank dimension for all positions.
kernel void dflash_rank(device const bfloat *w [[buffer(0)]],device const bfloat *x [[buffer(1)]],
                        device bfloat *rank [[buffer(2)]],constant uint *p [[buffer(3)]],
                        uint r [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    float sum[16]={};
    for (uint j=4*lane;j<HIDDEN;j+=128) {
        float4 weight=read4(w+r*HIDDEN+j);
        for (uint m=1;m<p[0];++m) sum[m]+=dot(read4(x+m*HIDDEN+j),weight);
    }
    for (uint m=1;m<p[0];++m) {
        float a=simd_sum(sum[m]);
        if (!lane) rank[(m-1)*SELECT_RANK+r]=bfloat(a);
    }
}

// Each SIMD group sorts only the first 16 of its 512 entries. Repeated SIMD
// maxima avoid a large vocabulary sort and preserve identical logits.
kernel void dflash_shortlist(device const bfloat *logits [[buffer(0)]], device uint2 *lists [[buffer(1)]],
                             uint2 tg [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]]) {
    const uint first=tg.x*512+lane;
    float scores[16];
    #pragma clang loop unroll(full)
    for (int i=0;i<16;++i) {
        uint id=first+i*32;
        scores[i]=id<VOCAB ? float(logits[tg.y*VOCAB+id]):-INFINITY;
    }
    for (int top=0;top<16;++top) {
        float a=-INFINITY;
        uint id=UINT_MAX;
        #pragma clang loop unroll(full)
        for (int i=0;i<16;++i) {
            if (scores[i]>a) { a=scores[i];id=first+32*i; }
        }
        float best=simd_max(a);
        uint selected=simd_min(best==a?id:UINT_MAX);
        if (lane==0) lists[(tg.y*395+tg.x)*16+top]=uint2(selected,as_type<uint>(best));
        if (selected==id) scores[(selected-first)/32]=-INFINITY;
    }
}

kernel void dflash_merge(device const uint2 *lists [[buffer(0)]],device uint2 *best [[buffer(1)]],
                         uint row [[threadgroup_position_in_grid]],ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup uint2 scratch[8];
    uint i=0, j=0;
    device const uint2 *one=lists+(row*395+tid)*16;
    device const uint2 *two=one+256*16;
    for (int k=0;k<16;++k) {
        uint2 p=one[i];
        uint2 q=tid+256<395 ? two[j] : uint2(UINT_MAX,as_type<uint>(-INFINITY));
        float v=as_type<float>(p.y),u=as_type<float>(q.y);
        bool second=u>v||(u==v && q.x<p.x);
        uint2 curr=second?q:p;
        uint2 win=glimmer_reduce_argmax(as_type<float>(curr.y),curr.x,tid,scratch);
        if (tid==0) best[row*16+k]=win;
        if (curr.x==win.x) { if (second) j+=1; else i+=1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash_choose(device const bfloat *prev [[buffer(0)]],device const bfloat *next [[buffer(1)]],
                          device const bfloat *rank [[buffer(2)]],device const uint2 *options [[buffer(3)]],
                          device uint *ids [[buffer(4)]],constant uint *p [[buffer(5)]],
                          constant uint *ctrl [[buffer(7)]],ushort lane [[thread_index_in_simdgroup]],
                          ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[16];
    threadgroup uint anchor;
    if (!lane && !sg) anchor=ids[ctrl[0]];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint m=0;m<p[0];++m) {
        uint2 candidate=options[m*16+sg];
        candidate.x=min(candidate.x,VOCAB-1);
        float edge=0;
        for (uint i=4*lane;i<SELECT_RANK;i+=128) {
            bfloat4 a=*(device const bfloat4 *)(prev+anchor*SELECT_RANK+i);
            bfloat4 h=*(device const bfloat4 *)(rank+m*SELECT_RANK+i);
            bfloat4 b=*(device const bfloat4 *)(next+candidate.x*SELECT_RANK+i);
            edge+=dot(float4(a*h*b),float4(1.0f));
        }
        float adjustment=simd_sum(edge);
        if (!lane) scores[sg]=float(bfloat(bfloat(adjustment)+bfloat(as_type<float>(candidate.y))));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg==0) {
            float v=lane<16?scores[lane]:-INFINITY;
            float best=simd_max(v);
            uint id=simd_min(v==best?options[m*16+lane].x:UINT_MAX);
            if (!lane) {
                anchor=min(id,VOCAB-1);
                ids[ctrl[0]+m+1]=anchor;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Exactly one target token is always committed. Continue until the first draft
// mismatch. The correction (or bonus after a full match) is the next anchor.
kernel void glimmer_commit(device const uint *ids [[buffer(0)]], device uint *result [[buffer(1)]],
                            constant uint *p [[buffer(2)]], constant uint *ctrl [[buffer(7)]],
                            ushort lane [[thread_index_in_simdgroup]]) {
    uint count=p[0];
    uint candidate=lane<count?ids[ctrl[0]+lane]:0;
    bool reject=lane>0 && lane<count && (result[lane-1]!=candidate ||
                result[lane-1]==200008u || result[lane-1]==200001u);
    uint committed=simd_min(reject?uint(lane):count);
    if (lane<count) result[32+lane]=candidate;
    if (lane==0) {
        result[48]=committed;
        result[49]=result[committed-1];
    }
}

// Keep one 16-row target tile. With enough spare rows, reserve the last two
// for another hypothesis. The alternative chains always descend from the
// main chain, never one another, so all positions use one assistant call.
// Layout words 0..2 carry the main length, first fork and margin. Word 3 packs
// the second path start, logical fork, and chosen draft rank in three bytes.
// A physical start of 16 means that continuation was not instantiated.
kernel void dflash_branch(device const bfloat *prev [[buffer(0)]],device const bfloat *next [[buffer(1)]],
                          device const bfloat *rank [[buffer(2)]],device const uint2 *options [[buffer(3)]],
                          device uint *ids [[buffer(4)]],device uint *layout [[buffer(5)]],
                          constant uint *p [[buffer(6)]],constant uint *ctrl [[buffer(7)]],
                          ushort lane [[thread_index_in_simdgroup]],ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float scores[16];
    threadgroup uint anchor,fork,alternative,margin,secondary,alt2,event2,kind2;
    if (!lane && !sg) {
        anchor=ids[ctrl[0]];
        fork=0; alternative=0; margin=0; secondary=16;alt2=0;event2=0;kind2=0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint primary=16-p[1];
    for (uint slot=1;slot<=p[0];++slot) {
        const bool other=slot>=primary && fork!=0;
        const bool extra=slot>=secondary;
        const uint m=(extra?event2+slot-secondary:other?fork+slot-primary:slot)-1;
        uint2 candidate=options[m*16+sg];
        candidate.x=min(candidate.x,VOCAB-1);
        float edge=0;
        for (uint i=4*lane;i<SELECT_RANK;i+=128) {
            bfloat4 a=*(device const bfloat4 *)(prev+anchor*SELECT_RANK+i);
            bfloat4 h=*(device const bfloat4 *)(rank+m*SELECT_RANK+i);
            bfloat4 b=*(device const bfloat4 *)(next+candidate.x*SELECT_RANK+i);
            edge+=dot(float4(a*h*b),float4(1.0f));
        }
        float adjustment=simd_sum(edge);
        if (!lane) scores[sg]=float(bfloat(bfloat(adjustment)+bfloat(as_type<float>(candidate.y))));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg==0) {
            float v=lane<16?scores[lane]:-INFINITY;
            uint token=lane<16?options[m*16+lane].x:UINT_MAX;
            float best=simd_max(v);
            uint id=simd_min(v==best?token:UINT_MAX);
            float second=simd_max(token!=id?v:-INFINITY);
            uint alternate=simd_min(token!=id && v==second?token:UINT_MAX);
            // Preserve the runner-up evidence before the target consumes
            // the shortlist scratch. Store no text and no full score table.
            float gap=best-second;
            float third=simd_max(token!=id && token!=alternate?v:-INFINITY);
            uint third_id=simd_min(token!=id && token!=alternate && v==third?token:UINT_MAX);
            if (!lane && !other) {
                layout[4+slot]=alternate;
                layout[20+slot]=third_id;
                layout[36+slot]=isfinite(gap)?uint(clamp(gap*1000.f,0.f,64000.f)):65535u;
            }
            if (!lane) {
                if (!other && slot<primary) {
                    uint cost=isfinite(gap)?uint(clamp(gap*1000.f,0.f,64000.f)):65535u;
                    bool good=alternate<VOCAB && gap*1000.0f<=float(p[2]);
                    if (!fork && good) {
                        fork=slot;
                        alternative=alternate;
                        margin=cost;
                    }
                    if (fork && p[1]>=4) {
                        // A third choice at the first split is useful if close.
                        // Prefer a second low-gap event on the main chain when
                        // it offers a better opportunity to rescue two IDs.
                        const uint reserved=14;
                        if (slot==fork && third_id<VOCAB && (second-third)<=1.25f) {
                            secondary=reserved;
                            event2=slot;
                            alt2=third_id;
                            kind2=3;
                        } else if (slot!=fork && good && (!event2 || (kind2==3 && cost<1000))) {
                            secondary=reserved;
                            event2=slot;
                            alt2=alternate;
                            kind2=2;
                        }
                    }
                }
                if (other && slot==primary) anchor=alternative;
                else if (extra && slot==secondary) anchor=alt2;
                else anchor=min(id,VOCAB-1);
                ids[ctrl[0]+slot]=anchor;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!lane && !sg) {
        layout[3]=secondary|(event2<<8)|(kind2<<16);
        layout[0]=fork?primary:16;
        layout[1]=fork;
        layout[2]=margin;
    }
}

inline bool glimmer_can_follow(uint prediction,uint proposed) {
    return prediction==proposed && prediction!=200008u && prediction!=200001u;
}

// Greedy verification is always decided by the target. Take the alternate
// only if its first ID equals the main path's verified correction AT the
// split. Compact predictions in registers before overwriting any logits.
kernel void glimmer_verify_branch(device const uint *ids [[buffer(0)]],device uint *result [[buffer(1)]],
                                   device const uint *layout [[buffer(2)]],
                                   constant uint *ctrl [[buffer(7)]],ushort lane [[thread_index_in_simdgroup]]) {
    const uint main=layout[0],split=layout[1],altstart=layout[3]&255,split2=(layout[3]>>8)&255;
    uint bad=main;
    if (lane && lane<main && !glimmer_can_follow(result[lane-1],ids[ctrl[0]+lane])) bad=lane;
    const uint primary_count=simd_min(bad);
    const bool first=split>0 && primary_count==split && glimmer_can_follow(result[split-1],ids[ctrl[0]+main]);
    const bool second=split2>0 && primary_count==split2 && glimmer_can_follow(result[split2-1],ids[ctrl[0]+altstart]);
    const bool take=first||second;
    const uint fork=second?split2:split;
    const uint start=second?altstart:main;
    const uint finish=second?16:altstart;
    // An upper bound on the extra tokens from another choice at this
    // exact split. Rank 0 means the main chain was fully verified. Rank 4
    // includes anything below third and tokens outside the shortlist.
    if (lane<8) {
        uint j=lane*2+1;
        uint low=j<main?layout[36+j]:65535u;
        uint high=65535u;
        if (j==15) {
            high=0;
            if (primary_count<main) {
                uint gold=result[primary_count-1];
                high=gold==layout[4+primary_count]?2u:gold==layout[20+primary_count]?3u:4u;
            }
        } else if (j+1<main) high=layout[36+j+1];
        result[56+lane]=low|(high<<16);
    }
    const uint limit=take?fork+finish-start:main;
    const uint src=take && lane>=fork?start+lane-fork:lane;
    uint pred=lane<limit?result[src]:0;
    uint token=lane<limit?ids[ctrl[0]+src]:0;
    uint prior=simd_shuffle_up(pred,1);
    bool reject=lane && lane<limit && !glimmer_can_follow(prior,token);
    uint committed=simd_min(reject?uint(lane):limit);
    uint correction=simd_shuffle(pred,ushort(committed-1));
    simdgroup_barrier(mem_flags::mem_device);
    if (lane<limit) {
        result[lane]=pred;
        result[32+lane]=token;
    }
    if (!lane) {
        result[48]=committed;
        result[49]=correction;
        result[50]=limit;
        result[51]=main;
        result[52]=fork;
        result[53]=take?1:0;
        result[54]=second?layout[36+split2]:layout[2];
        // Words 16..20 are outside the target logits and travel with
        // the decision. The compactor uses the physical source, while
        // the host independently checks the chosen path and prefix.
        result[16]=start;
        result[17]=finish;
        result[18]=layout[3];
        result[19]=split;
        result[20]=second?2:take?1:0;
        result[55]=primary_count;
    }
}

// Only the chosen prefix becomes live. Each thread owns one eight-byte
// stripe of one KV layer or feature block. Ascending copies are safe even
// with overlapping rows or a ring wrap. Unchosen rows are never read by
// the next round. No extra CPU wait or second model invocation is needed.
kernel void glimmer_move_branch(device const uint *result [[buffer(0)]],
                                 device ulong *cache [[buffer(1)]], device ulong *taps [[buffer(2)]],
                                 constant uint *p [[buffer(3)]], constant uint *ctrl [[buffer(7)]],
                                 uint group [[threadgroup_position_in_grid]],
                                 ushort tid [[thread_index_in_threadgroup]]) {
    if (!result[53]) return;
    const uint main=result[16],fork=result[52];
    const uint n=result[48]-fork;
    if (group<52) {
        const uint global_layers=group/4;
        const uint offset=global_layers*p[0]+(group-global_layers)*p[1];
        const uint capacity=((group+1)&3)?p[1]:p[0];
        const uint origin=ctrl[0]%capacity;
        for (uint i=0;i<n;++i) {
            uint src=offset+(origin+main+i)%capacity;
            uint dst=offset+(origin+fork+i)%capacity;
            cache[dst*128+tid]=cache[src*128+tid];
        }
    } else {
        const uint section=(group-52)*128+tid;
        for (uint i=0;i<n;++i) taps[(fork+i)*8320+section]=taps[(main+i)*8320+section];
    }
}

// Narrow BF16 convolution projection. Reuse the weights across the full
// proposal instead of rounding these sensitivity-critical matrices to INT4.
kernel void dflash_coeff(device const bfloat *w [[buffer(0)]],device const bfloat *x [[buffer(1)]],
                         device bfloat *out [[buffer(2)]],constant uint *p [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]],ushort lane [[thread_index_in_simdgroup]],
                         ushort sg [[simdgroup_index_in_threadgroup]]) {
    uint n=4*tg+sg;
    float acc[16]={};
    for (uint i=4*lane;i<HIDDEN;i+=128) {
        float4 wt=read4(w+n*HIDDEN+i);
        for (uint j=0;j<p[0];++j) acc[j]+=dot(wt,read4(x+j*HIDDEN+i));
    }
    for (uint j=0;j<p[0];++j) {
        float v=simd_sum(acc[j]);
        if (lane==0) out[j*DRAFT_KERNEL+n]=bfloat(v);
    }
}

// Form every dynamic kernel for the entire draft in one BF16 matrix pass.
// N is much narrower than the target GEMMs. Split K across SIMD groups and
// reduce the partial products in FP32 before the sole BF16 rounding step.
template <int N_TILE, int PARTS>
inline void coeff_tile(device const bfloat *w, device const bfloat *x, device bfloat *out,
                       uint rows, uint tg, ushort lane, ushort sg, threadgroup float4 *partial) {
    static_assert(HIDDEN % (16*PARTS) == 0 && DRAFT_KERNEL % N_TILE==0, "unexpected DFlash-2 shape");
    constexpr auto shape=mpp::tensor_ops::matmul2d_descriptor(
        16,N_TILE,16,false,true,true,mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<shape,execution_simdgroup> mm;
    auto a=mm.template get_left_input_cooperative_tensor<bfloat,bfloat,float>();
    auto b=mm.template get_right_input_cooperative_tensor<bfloat,bfloat,float>();
    auto c=mm.template get_destination_cooperative_tensor<decltype(a),decltype(b),float>();
    const uint col=(lane&1u)*4+(lane&8u);
    const uint row=((lane>>1)&3u)+((lane>>2)&4u);
    const uint n0=tg*N_TILE;
    #pragma clang loop unroll(full)
    for (int j=0;j<N_TILE/2;++j) c[j]=0.0f;
    #pragma clang loop unroll_count(2)
    for (uint k=16*sg;k<HIDDEN;k+=16*PARTS) {
        #pragma clang loop unroll(full)
        for (int z=0;z<2;++z) {
            const uint m=row+8*z;
            bfloat4 av=m<rows ? *(device const bfloat4*)(x+m*HIDDEN+k+col) : bfloat4(0);
            #pragma clang loop unroll(full)
            for (int j=0;j<4;++j) a[4*z+j]=av[j];
            #pragma clang loop unroll(full)
            for (int n=0;n<N_TILE/16;++n) {
                bfloat4 bv=*(device const bfloat4*)(w+(n0+16*n+m)*HIDDEN+k+col);
                #pragma clang loop unroll(full)
                for (int j=0;j<4;++j) b[8*n+4*z+j]=bv[j];
            }
        }
        mm.run(a,b,c);
    }
    constexpr uint pitch=4*N_TILE;
    #pragma clang loop unroll(full)
    for (int z=0;z<N_TILE/8;++z) {
        float4 v;
        #pragma clang loop unroll(full)
        for (int j=0;j<4;++j) v[j]=c[4*z+j];
        partial[sg*pitch+32*z+lane]=v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint i=sg*32+lane;
    if (i<pitch) {
        const uint m=row+8*(sg&1);
        float4 v=partial[i];
        #pragma clang loop unroll(full)
        for (int z=1;z<PARTS;++z) v+=partial[i+pitch*z];
        if (m<rows) *(device bfloat4*)(out+m*DRAFT_KERNEL+n0+16*(sg>>1)+col)=bfloat4(v);
    }
}

kernel void dflash_coeff_mpp(device const bfloat *w [[buffer(0)]], device const bfloat *x [[buffer(1)]],
                             device bfloat *out [[buffer(2)]], constant uint *p [[buffer(3)]],
                             uint tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float4 temp[4*32*8];
    coeff_tile<32,8>(w,x,out,p[0],tg,lane,sg,temp);
}
