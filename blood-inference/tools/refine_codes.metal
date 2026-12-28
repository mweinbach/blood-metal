// Offline blockwise second-order rounding for Apple BF16 affine weights.
// One SIMD group owns one (output row, input block). The packed layout and
// bit budget do not change. Work in fixed-size register tiles, including the
// residual gradient, to avoid an O(rows * width * group) scratch allocation.
constexpr uint qmax=(1u << BITS)-1u;
constexpr uint pack=32/BITS;
constexpr uint slots=G/32;
const uint idx = thread_position_in_grid.x / 32;
const ushort lane = thread_index_in_simdgroup;
const uint offset = (idx % (WIDTH/G))*G*G;
const bfloat2 sb=as_type<bfloat2>(affine[idx]);
const float scale=float(sb.x), bias=float(sb.y);
auto value=[&](uint code) { return float(bfloat(fma(float(code),scale,bias))); };
uint q[slots];
float error[slots], grad[slots], diagonal[slots];
#pragma clang loop unroll(full)
for (int j=0;j<slots;++j) {
    const uint i=32*j+lane;
    const uint x=idx*G+i;
    if constexpr (BITS==3) {
        const uint start=(x>>5)*3, word=(lane*3)>>5, shift=(lane*3)&31;
        uint u=codes[start+word] >> shift;
        if (shift>=30) u |= codes[start+word+1] << (32-shift);
        q[j]=u & qmax;
    } else {
        q[j]=(codes[x/pack] >> ((i%pack)*BITS)) & qmax;
    }
    error[j]=value(q[j])-float(w[x]);
    grad[j]=0;
    diagonal[j]=h[offset+i*G+i];
}
// g = H * e. Consecutive lanes fetch consecutive input channels.
// H is symmetric, damped, and shared by every output row in the matrix.
#pragma clang loop unroll_count(2)
for (int j=0;j<G;++j) {
    const float e=simd_shuffle(error[j/32],ushort(j%32));
    #pragma clang loop unroll(full)
    for (int k=0;k<slots;++k)
        grad[k]=fma(e,h[offset+G*j+32*k+lane],grad[k]);
}
float initial=0;
#pragma clang loop unroll(full)
for (int j=0;j<slots;++j) initial=fma(error[j],grad[j],initial);
initial=simd_sum(initial);
float loss=initial;
for (int step=0;step<LIMIT;++step) {
    // Exact quadratic change for a one-level move in the current block.
    // Test both directions because the BF16 code spacing can be uneven.
    float gain=0, diff=0;
    uint which=G, code=0;
    #pragma clang loop unroll(full)
    for (int j=0;j<slots;++j) {
        const uint old=q[j];
        const float before=value(old);
        #pragma clang loop unroll(full)
        for (int t=0;t<2;++t) {
            uint cand=t==0 ? (old>0?old-1:old) : min(old+1,qmax);
            float d=value(cand)-before;
            float cost=d*fma(diagonal[j],d,2*grad[j]);
            // Multiplying the diagonal into g may turn an exact tie into
            // a tiny negative FP32 number. Preserve ties deterministically.
            if (cost<gain && cost< -1.0e-6f*diagonal[j]*d*d) {
                gain=cost;
                diff=d;
                which=32*j+lane;
                code=cand;
            }
        }
    }
    const float best=simd_min(gain);
    if (best>=-1.0e-12f) break;
    const uint col=simd_min(gain==best?which:uint(G));
    const float delta=simd_shuffle(diff,ushort(col&31));
    if (lane==(col&31)) q[col/32]=code;
    loss+=best;
    #pragma clang loop unroll(full)
    for (int j=0;j<slots;++j) grad[j]=fma(delta,h[offset+col*G+32*j+lane],grad[j]);
}
// Joint polish on the actual BF16 coefficient lattice. A scale or offset
// change moves the whole block. Score the 8 nearest pairs using the measured
// gradient and the diagonal term. Check the predicted best move against the
// complete Hessian before accepting it. This also accounts for the second
// BF16 rounding inside the on-device projection. Preserve the byte format.
uint best_pair=affine[idx];
if constexpr (PAIR_STEPS>0) {
    for (int iter=0;iter<PAIR_STEPS;++iter) {
        const ushort2 center=as_type<ushort2>(best_pair);
        const float2 current=float2(as_type<bfloat2>(best_pair));
        float best_score=0;
        uint proposed=best_pair;
        #pragma clang loop unroll(disable)
        for (int option=0;option<9;++option) {
            if (option==4) continue;
            const int2 directions=int2(option%3-1,option/3-1);
            const ushort2 packed=ushort2(int2(center)+directions);
            const float2 other=float2(as_type<bfloat2>(packed));
            if (!(other.x>0 && isfinite(other.x) && isfinite(other.y))) continue;
            float predicted=0;
            #pragma clang loop unroll(full)
            for (int j=0;j<slots;++j) {
                float code=float(q[j]);
                float d=float(bfloat(fma(code,other.x,other.y)))
                       -float(bfloat(fma(code,current.x,current.y)));
                predicted+=d*fma(diagonal[j],d,2*grad[j]);
            }
            predicted=simd_sum(predicted);
            if (predicted<best_score) {
                best_score=predicted;
                proposed=as_type<uint>(packed);
            }
        }
        if (proposed==best_pair) break;
        const float2 next=float2(as_type<bfloat2>(proposed));
        float d[slots], step_grad[slots];
        #pragma clang loop unroll(full)
        for (int j=0;j<slots;++j) {
            float x=float(q[j]);
            d[j]=float(bfloat(fma(x,next.x,next.y)))-float(bfloat(fma(x,current.x,current.y)));
            step_grad[j]=0;
        }
        for (int j=0;j<G;++j) {
            float move=simd_shuffle(d[j/32],ushort(j&31));
            #pragma clang loop unroll(full)
            for (int k=0;k<slots;++k)
                step_grad[k]=fma(move,h[offset+G*j+32*k+lane],step_grad[k]);
        }
        float change=0;
        #pragma clang loop unroll(full)
        for (int j=0;j<slots;++j)
            change+=d[j]*(step_grad[j]+2*grad[j]);
        change=simd_sum(change);
        if (!(change < -max(1.0e-15f,loss*1.0e-8f))) break;
        best_pair=proposed;
        loss+=change;
        #pragma clang loop unroll(full)
        for (int j=0;j<slots;++j) grad[j]+=step_grad[j];
    }
}
if (lane==0) pairs[idx]=best_pair;
if (lane==0) {
    scores[2*idx]=initial;
    scores[2*idx+1]=loss;
}
#pragma clang loop unroll(full)
for (int j=0;j<slots;++j) {
    if constexpr (BITS==3) {
        // Three-bit codes are a continuous 96-bit little-endian stream.
        // Lanes 10 and 21 span word boundaries. Use the same striped
        // sequence for every group so there are no partial writes.
        const uint base=(idx*G+32*j+lane)/32*3;
        #pragma clang loop unroll(full)
        for (int wi=0;wi<3;++wi) {
            int b=int(lane)*3-32*wi;
            uint portion=b>=0 ? (q[j] << (uint(b)&31)) : (q[j] >> (uint(-b)&31));
            uint word=simd_or(b>=-2 && b<32 ? portion : 0u);
            if (lane==wi) result[base+wi]=word;
        }
    } else {
        uint word=0;
        #pragma clang loop unroll(full)
        for (int k=0;k<pack;++k)
            word |= simd_shuffle(q[j],ushort(lane/pack*pack+k)) << (k*BITS);
        if (lane%pack==0) result[(idx*G+32*j+lane)/pack]=word;
    }
}
