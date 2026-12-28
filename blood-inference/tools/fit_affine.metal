// MLX Metal kernel body used offline by quantize_mac.py. One SIMD group owns
// a single input-channel group of one output row. Evaluate affine candidates
// using the exact BF16 grid that will be stored in the checkpoint.
constexpr int lanes = 32;
constexpr int items = G / lanes;
constexpr int qmax = (1 << BITS) - 1;
const uint group = thread_position_in_grid.x / lanes;
const ushort lane = thread_index_in_simdgroup;
const uint first = group * G + lane;
float w[items], importance[items];
float minimum = INFINITY, maximum = -INFINITY;
float total_weight = 0, weighted_x = 0;
#pragma clang loop unroll(full)
for (int i = 0; i < items; ++i) {
    uint index = first + i * lanes;
    float v = float(weights[index]);
    float a = importance_vec[index % WIDTH];
    w[i] = v;
    importance[i] = a;
    minimum = min(minimum, v);
    maximum = max(maximum, v);
    total_weight += a;
    weighted_x += v * a;
}
minimum = simd_min(minimum);
maximum = simd_max(maximum);
total_weight = simd_sum(total_weight);
weighted_x = simd_sum(weighted_x);
float best_loss = INFINITY;
float best_scale = 0, best_bias = 0, baseline = 0;
float delta = (maximum - minimum) / float(qmax);
// Nearest representable coefficient pair alone is insufficient for the
// M5 tensor path: dequantization rounds the affine result once more before
// it multiplies any activation. Around a midpoint this may change a code.
// Keep that choice consistent between scoring and the final bit packing.
auto nearest = [](float x, float s, float b, float reciprocal) {
    float q = clamp(rint((x-b)*reciprocal),0.0f,float((1 << BITS) - 1));
    if constexpr (ROUND_WEIGHTS) {
        float y = float(bfloat(fma(q,s,b)));
        float other = clamp(q+(y<x ? 1.0f : -1.0f),0.0f,float((1 << BITS)-1));
        float z = float(bfloat(fma(other,s,b)));
        if (abs(z-x) < abs(y-x)) q=other;
    }
    return q;
};
for (int trial = 0; trial < TRIALS; ++trial) {
    // Start with extrema, then test narrower symmetric and one-sided grids.
    // Solving for a new slope and intercept leaves group layout unchanged.
    float shrink = trial == 0 ? 0.0f : trial == 1 ? .25f : trial == 2 ? .5f :
                   trial == 3 ? .75f : trial == 4 ? 1.0f : trial < 7 ? .6f : 1.5f;
    float s = delta * (1.0f - shrink / float(qmax));
    float b = minimum + delta * (trial == 5 ? 0.0f : trial == 6 ? shrink : shrink * .5f);
    for (int it = 0; it <= STEPS; ++it) {
        s = float(bfloat(s));
        b = float(bfloat(b));
        float inv = s > 0 ? 1.0f / s : 0;
        float eq = 0, eqq = 0, eqx = 0, loss = 0;
        #pragma clang loop unroll(full)
        for (int i = 0; i < items; ++i) {
            float q = nearest(w[i],s,b,inv);
            float estimate = fma(q,s,b);
            float d = (ROUND_WEIGHTS ? float(bfloat(estimate)) : estimate)-w[i];
            float aq = importance[i]*q;
            eq += aq;
            eqq += aq*q;
            eqx += aq*w[i];
            loss += importance[i]*d*d;
        }
        loss = simd_sum(loss);
        if (trial == 0 && it == 0) baseline = loss;
        if (loss < best_loss) {
            best_loss = loss;
            best_scale = s;
            best_bias = b;
        }
        if (it < STEPS) {
            eq = simd_sum(eq);
            eqq = simd_sum(eqq);
            eqx = simd_sum(eqx);
            float det = fma(total_weight, eqq, -eq*eq);
            if (det <= 1e-12f) break;
            s = max(0.0f, (total_weight * eqx - weighted_x*eq)/det);
            b = (weighted_x - s*eq) / total_weight;
        }
    }
}
if (lane == 0) {
    coeff[group] = uint(as_type<ushort>(bfloat(best_scale))) |
        (uint(as_type<ushort>(bfloat(best_bias))) << 16);
    errors[2*group] = baseline; errors[2*group+1] = best_loss;
}
// Pack the row-major little-endian stream before the 16×64 Metal permutation.
// All SIMD lanes execute the same shuffle sequence, even for short groups.
constexpr int pack = 32 / BITS;
float inv = best_scale > 0 ? 1.0f / best_scale : 0.0f;
#pragma clang loop unroll(full)
for (int i = 0; i < items; ++i) {
    uint q = uint(nearest(w[i],best_scale,best_bias,inv));
    if constexpr (BITS==3) {
        // Three-bit codes are a continuous 96-bit little-endian stream.
        // Lanes 10 and 21 span word boundaries. Use the same striped
        // sequence for every group so there are no partial writes.
        const uint base=(first+i*lanes)/32*3;
        #pragma clang loop unroll(full)
        for (int wi=0;wi<3;++wi) {
            int b=int(lane)*3-32*wi;
            uint portion=b>=0 ? (q << (uint(b)&31)) : (q >> (uint(-b)&31));
            uint word=simd_or(b>=-2 && b<32 ? portion : 0u);
            if (lane==wi) packed[base+wi]=word;
        }
    } else {
        uint value = 0;
        #pragma clang loop unroll(full)
        for (int k = 0; k < pack; ++k) {
            value |= simd_shuffle(q, ushort((lane / pack) * pack + k)) << (k * BITS);
        }
        if ((lane % pack) == 0) packed[(first+i*lanes)/pack] = value;
    }
}
