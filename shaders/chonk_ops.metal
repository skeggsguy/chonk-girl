// chonk_ops.metal — chonky-girl Step 2 Chunk 1: basic NemoChonk kernels.
//
// Compiled at RUNTIME by src/chonk_ops.c via chonk_metal_lib_open with
// languageVersion = (MTLLanguageVersion)(4u << 16). No offline xcrun metal.
//
// FP-contraction policy: ONE file-scope `#pragma clang fp contract(off)`
// covers every kernel (same policy as chonk_smoke.metal); dot products use
// explicit fma(). Reductions use DEDICATED threadgroup broadcast scalars —
// a broadcast slot / partial array is never reused across barriers (see
// references/determinism-and-races.md). All dispatches use TG (128, 1, 1),
// i.e. exactly 4 simdgroups.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#pragma clang fp contract(off)

// ---------------------------------------------------------------------------
// Host-mirrored argument structs (lock-step with src/chonk_ops.h).
// ---------------------------------------------------------------------------

struct chonk_args_td {
    uint32_t T, D;
    uint32_t _pad0, _pad1;
};

struct chonk_args_norm {
    uint32_t T, D;
    float    eps;
    uint32_t _pad;
};

struct chonk_args_linear {
    uint32_t T, N, K;
    float    relu_clamp; // 0.0f = none; >0 = fused relu_sqr_clamp(y, limit)
};

struct chonk_args_act {
    uint32_t n;
    uint32_t _pad0;
    float    limit;
    uint32_t _pad1;
};

struct chonk_args_n {
    uint32_t n;
    uint32_t _pad0, _pad1, _pad2;
};

struct chonk_args_moe_route {
    uint32_t n_expert, k;
    float    w_scale;
    uint32_t _pad;
};

struct chonk_args_moe_up {
    uint32_t k, D_lat, D_ff;
    float    relu_clamp;
};

struct chonk_args_moe_down {
    uint32_t k, D_lat, D_ff, up_bytes;
};

struct chonk_args_gdp {
    uint32_t T, H, D, V, R;
    float    rms_eps;
};

struct chonk_args_kv_store {
    uint32_t pos0, T, D_kv, D_idx;
};

struct chonk_args_indexer {
    uint32_t pos0, T, n_kv, H_idx;
    uint32_t D_idx, topk;
    float    w_scale;
    uint32_t _pad;
};

struct chonk_args_mqa {
    uint32_t pos0, T, n_kv, H_q;
    uint32_t D_kv, topk, use_topk;
    float    scale;
};

static_assert(sizeof(chonk_args_kv_store) == 16, "chonk_args_kv_store 16B");
static_assert(sizeof(chonk_args_indexer) == 32, "chonk_args_indexer 32B");
static_assert(sizeof(chonk_args_mqa) == 32, "chonk_args_mqa 32B");

static_assert(sizeof(chonk_args_td) == 16,
              "chonk_args_td must be 16 bytes (host/MSL layout lock)");
static_assert(sizeof(chonk_args_norm) == 16,
              "chonk_args_norm must be 16 bytes (host/MSL layout lock)");
static_assert(sizeof(chonk_args_linear) == 16,
              "chonk_args_linear must be 16 bytes (host/MSL layout lock)");
static_assert(sizeof(chonk_args_act) == 16,
              "chonk_args_act must be 16 bytes (host/MSL layout lock)");
static_assert(sizeof(chonk_args_n) == 16,
              "chonk_args_n must be 16 bytes (host/MSL layout lock)");
static_assert(sizeof(chonk_args_gdp) == 24,
              "chonk_args_gdp must be 24 bytes (host/MSL layout lock)");

// Q8_0 block (mirror chonk_types.h byte-for-byte).
typedef struct {
    uint16_t d;      // float16 scale
    int8_t   qs[32]; // 32 int8 quants
} chonk_block_q8_0;

static_assert(sizeof(chonk_block_q8_0) == 34,
              "chonk_block_q8_0 must be 34 bytes");

// MXFP4 block (mirror chonk_types.h byte-for-byte): 32 elements per 17 B.
typedef struct {
    uint8_t e;      // E8M0 shared exponent
    uint8_t qs[16]; // 32 FP4 (E2M1) nibbles, 2 per byte
} chonk_block_mxfp4;

static_assert(sizeof(chonk_block_mxfp4) == 17,
              "chonk_block_mxfp4 must be 17 bytes");

// E2M1 values, doubled (ggml kvalues_fp4 / kvalues_mxfp4).
constant int8_t kvalues_fp4[16] = {
     0,  1,  2,  3,  4,  6,  8, 12,
     0, -1, -2, -3, -4, -6, -8,-12,
};

// Bit-exact port of ggml_e8m0_to_fp32_half: 0.5 * 2^(x - 127).
static inline float chonk_e8m0_to_f32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;        // 2^-128, 2^-127
    } else {
        bits = (uint32_t)(x - 1) << 23; // 2^(x-128)
    }
    return as_type<float>(bits);
}

// Exact router sigmoid (spec formula; deliberately NOT metal's sigmoid()).
static inline float chonk_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// softplus (ggml_compute_softplus_f32): z > 20 ? z : log(1 + exp(z)).
static inline float chonk_softplus(float z) {
    return (z > 20.0f) ? z : log(1.0f + exp(z));
}

// silu (spec form x / (1 + exp(-x)); == x * sigmoid(x)).
static inline float chonk_silu(float x) {
    return x / (1.0f + exp(-x));
}

// Soft-tanh squared ReLU: relu(limit * tanh(x / limit))^2.
// Clamp x/limit <= 20 before tanh() because Apple GPU tanh(z) overflows to NaN
// for |z| > ~44 (tanh(20) == 1.0f in FP32 to < 1e-17).
static inline float chonk_relu_sqr_clamp_val(float x, float limit) {
    if (x <= 0.0f) return 0.0f;
    const float z = min(x / limit, 20.0f);
    const float r = limit * tanh(z);
    return r * r;
}

// L2-norm scale. Nemochonk's build_gdn_l2_norm(x, eps) ==
// ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n)) == x * rsqrt(ss + eps)
// (the n cancels); ss = sum(x^2). NOT ggml_l2_norm's rsqrt(max(ss,eps^2)).
static inline float chonk_l2_scale(float ss, float eps) {
    return rsqrt(ss + eps);
}

// sum_s w_read[s] * s[s], fixed fma-chain order (matches CPU references).
static inline float chonk_hc_sum(float s0, float s1, float s2,
                                 float w0, float w1, float w2) {
    float sum = w0 * s0;
    sum = fma(w1, s1, sum);
    sum = fma(w2, s2, sum);
    return sum;
}

// ---------------------------------------------------------------------------
// 1) chonk_ops_embed_q8_0 — out[t, :] = dequant(tok_embd_q8 row tok_ids[t]).
//    Grid (ceil(D/128), T, 1). One thread per output element.
// ---------------------------------------------------------------------------

kernel void chonk_ops_embed_q8_0(
        device const int     *tok_ids [[buffer(0)]], // int32[T]
        device const uint8_t *embd    [[buffer(1)]], // T' rows of (D/32) blocks
        device float         *out     [[buffer(2)]], // [T, D] fp32
        constant chonk_args_td &args  [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.y;
    const uint d = gid.x;
    if (t >= args.T || d >= args.D) return;

    const uint nblk = args.D / 32u;
    device const chonk_block_q8_0 *row =
        (device const chonk_block_q8_0 *)
            (embd + uint64_t(tok_ids[t]) * nblk * 34u);
    const uint b = d / 32u;
    const uint j = d % 32u;
    const float scale = float(as_type<half>(row[b].d));
    out[uint64_t(t) * args.D + d] = (float)row[b].qs[j] * scale;
}

// ---------------------------------------------------------------------------
// 2) chonk_ops_rmsnorm — out[t, :] = x[t, :] * rsqrt(mean(x^2) + eps) * w.
//    Grid (T, 1, 1). Deterministic: fixed strided order + explicit fma,
//    fixed simd_sum tree, single-writer dedicated broadcast slot.
// ---------------------------------------------------------------------------

kernel void chonk_ops_rmsnorm(
        device const float       *x    [[buffer(0)]], // [T, D] fp32
        device const float       *w    [[buffer(1)]], // [D] fp32
        device float             *out  [[buffer(2)]], // [T, D] fp32
        constant chonk_args_norm &args [[buffer(3)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= args.T) return; // uniform across the threadgroup: safe
    device const float *xr   = x + uint64_t(tgid) * args.D;
    device float       *orow = out + uint64_t(tgid) * args.D;

    float acc = 0.0f;
    for (uint i = tid; i < args.D; i += 128u) {
        acc = fma(xr[i], xr[i], acc);
    }
    acc = simd_sum(acc);

    threadgroup float partial[4];
    if ((tid & 31u) == 0u) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float bcast_inv; // dedicated broadcast scalar (never reused)
    if (tid == 0u) {
        const float tot = partial[0] + partial[1] + partial[2] + partial[3];
        bcast_inv = 1.0f / sqrt(tot / float(args.D) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = bcast_inv;
    for (uint i = tid; i < args.D; i += 128u) {
        orow[i] = xr[i] * inv * w[i]; // ((x * inv) * w), no contraction
    }
}

// ---------------------------------------------------------------------------
// 3) chonk_ops_layernorm — out[t, :] = (x - mean) * rsqrt(var + eps) * w + b.
//    Grid (T, 1, 1). TWO reductions, each with its OWN partial array and
//    its own dedicated broadcast scalar (bcast_mean / bcast_inv) — no slot
//    is ever written while other threads may still be reading it.
// ---------------------------------------------------------------------------

kernel void chonk_ops_layernorm(
        device const float       *x    [[buffer(0)]], // [T, D] fp32
        device const float       *w    [[buffer(1)]], // [D] fp32
        device const float       *b    [[buffer(2)]], // [D] fp32 bias
        device float             *out  [[buffer(3)]], // [T, D] fp32
        constant chonk_args_norm &args [[buffer(4)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= args.T) return;
    device const float *xr   = x + uint64_t(tgid) * args.D;
    device float       *orow = out + uint64_t(tgid) * args.D;
    const float Df = float(args.D);

    // -- mean reduction (dedicated partial_mean / bcast_mean) --
    float s = 0.0f;
    for (uint i = tid; i < args.D; i += 128u) s += xr[i];
    s = simd_sum(s);
    threadgroup float partial_mean[4];
    if ((tid & 31u) == 0u) partial_mean[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float bcast_mean; // dedicated broadcast scalar (never reused)
    if (tid == 0u) {
        bcast_mean = (partial_mean[0] + partial_mean[1] +
                      partial_mean[2] + partial_mean[3]) / Df;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // -- variance reduction (dedicated partial_var / bcast_inv) --
    const float mean = bcast_mean;
    float acc = 0.0f;
    for (uint i = tid; i < args.D; i += 128u) {
        const float v = xr[i] - mean;
        acc = fma(v, v, acc);
    }
    acc = simd_sum(acc);
    threadgroup float partial_var[4];
    if ((tid & 31u) == 0u) partial_var[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float bcast_inv; // dedicated broadcast scalar (never reused)
    if (tid == 0u) {
        const float tot = partial_var[0] + partial_var[1] +
                          partial_var[2] + partial_var[3];
        bcast_inv = 1.0f / sqrt(tot / Df + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = bcast_inv;
    for (uint i = tid; i < args.D; i += 128u) {
        orow[i] = (xr[i] - mean) * inv * w[i] + b[i];
    }
}

// ---------------------------------------------------------------------------
// 4) chonk_ops_hc_init — streams[t, s, d] = x[t, d] for s = 0..2.
//    streams is [T, 3, D]. Grid (ceil(T*D/128), 1, 1).
// ---------------------------------------------------------------------------

kernel void chonk_ops_hc_init(
        device const float   *x       [[buffer(0)]], // [T, D] fp32
        device float         *streams [[buffer(1)]], // [T, 3, D] fp32
        constant chonk_args_td &args  [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.T * args.D) return;
    const uint t    = gid / args.D;
    const uint d    = gid % args.D;
    const uint base = t * 3u * args.D + d;
    const float v   = x[gid];
    streams[base]               = v;
    streams[base + args.D]      = v;
    streams[base + 2u * args.D] = v;
}

// ---------------------------------------------------------------------------
// 5) chonk_ops_hc_read_rmsnorm — sum[t, d] = sum_s w_read[s]*streams[t,s,d];
//    out[t, :] = RMSNorm(sum[t, :]) * norm_w. Grid (T, 1, 1).
//    The weighted sum is recomputed after the barrier (no scratch buffer),
//    keeping the kernel race-free and deterministic. One dedicated partial
//    array + broadcast scalar for the single reduction.
// ---------------------------------------------------------------------------

kernel void chonk_ops_hc_read_rmsnorm(
        device const float       *streams [[buffer(0)]], // [T, 3, D] fp32
        device const float       *w_read  [[buffer(1)]], // [3] fp32
        device const float       *norm_w  [[buffer(2)]], // [D] fp32
        device float             *out     [[buffer(3)]], // [T, D] fp32
        constant chonk_args_norm &args    [[buffer(4)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= args.T) return;
    device const float *st   = streams + uint64_t(tgid) * 3u * args.D;
    device float       *orow = out + uint64_t(tgid) * args.D;
    const float w0 = w_read[0], w1 = w_read[1], w2 = w_read[2];

    float acc = 0.0f;
    for (uint d = tid; d < args.D; d += 128u) {
        const float sum = chonk_hc_sum(st[d], st[args.D + d],
                                       st[2u * args.D + d], w0, w1, w2);
        acc = fma(sum, sum, acc);
    }
    acc = simd_sum(acc);

    threadgroup float partial[4];
    if ((tid & 31u) == 0u) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float bcast_inv; // dedicated broadcast scalar (never reused)
    if (tid == 0u) {
        const float tot = partial[0] + partial[1] + partial[2] + partial[3];
        bcast_inv = 1.0f / sqrt(tot / float(args.D) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv = bcast_inv;
    for (uint d = tid; d < args.D; d += 128u) {
        const float sum = chonk_hc_sum(st[d], st[args.D + d],
                                       st[2u * args.D + d], w0, w1, w2);
        orow[d] = sum * inv * norm_w[d]; // ((sum * inv) * w), no contraction
    }
}

// ---------------------------------------------------------------------------
// 6) chonk_ops_hc_write_mix — in-place per (t, d):
//    new[i] = sum_j mix[i*3+j]*s[j] + w_write[i]*upd[t, d].
//    All three old stream values are read into registers before any is
//    written, so the in-place update is race-free. Grid (ceil(T*D/128), 1, 1).
// ---------------------------------------------------------------------------

kernel void chonk_ops_hc_write_mix(
        device float         *streams [[buffer(0)]], // [T, 3, D] in/out
        device const float   *mix     [[buffer(1)]], // [3, 3] row-major
        device const float   *w_write [[buffer(2)]], // [3]
        device const float   *upd     [[buffer(3)]], // [T, D]
        constant chonk_args_td &args  [[buffer(4)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.T * args.D) return;
    const uint t    = gid / args.D;
    const uint d    = gid % args.D;
    const uint base = t * 3u * args.D + d;

    const float s0 = streams[base];
    const float s1 = streams[base + args.D];
    const float s2 = streams[base + 2u * args.D];
    const float u  = upd[gid];

    float n0 = mix[0] * s0;
    n0 = fma(mix[1], s1, n0);
    n0 = fma(mix[2], s2, n0);
    n0 = fma(w_write[0], u, n0);

    float n1 = mix[3] * s0;
    n1 = fma(mix[4], s1, n1);
    n1 = fma(mix[5], s2, n1);
    n1 = fma(w_write[1], u, n1);

    float n2 = mix[6] * s0;
    n2 = fma(mix[7], s1, n2);
    n2 = fma(mix[8], s2, n2);
    n2 = fma(w_write[2], u, n2);

    streams[base]               = n0;
    streams[base + args.D]      = n1;
    streams[base + 2u * args.D] = n2;
}

// ---------------------------------------------------------------------------
// 6b) chonk_ops_add_hc_write_mix — fused upd = a + b + hc_write_mix.
//     Eliminates separate add kernel & DRAM round-trip on all 28 MoE layers.
// ---------------------------------------------------------------------------

kernel void chonk_ops_add_hc_write_mix(
        device float        *streams [[buffer(0)]], // [T, 3, D]
        device const float  *mix     [[buffer(1)]], // [3, 3]
        device const float  *w_write [[buffer(2)]], // [3]
        device const float  *a       [[buffer(3)]], // [T, D]
        device const float  *b       [[buffer(4)]], // [T, D]
        constant chonk_args_td &args [[buffer(5)]],
        uint gid [[thread_position_in_grid]]) {
    const uint total = args.T * args.D;
    if (gid >= total) return;
    const uint t = gid / args.D;
    const uint d = gid % args.D;
    const uint base = t * 3u * args.D + d;

    const float s0 = streams[base];
    const float s1 = streams[base + args.D];
    const float s2 = streams[base + 2u * args.D];
    const float u  = a[gid] + b[gid];

    float n0 = mix[0] * s0;
    n0 = fma(mix[1], s1, n0);
    n0 = fma(mix[2], s2, n0);
    n0 = fma(w_write[0], u, n0);

    float n1 = mix[3] * s0;
    n1 = fma(mix[4], s1, n1);
    n1 = fma(mix[5], s2, n1);
    n1 = fma(w_write[1], u, n1);

    float n2 = mix[6] * s0;
    n2 = fma(mix[7], s1, n2);
    n2 = fma(mix[8], s2, n2);
    n2 = fma(w_write[2], u, n2);

    streams[base]               = n0;
    streams[base + args.D]      = n1;
    streams[base + 2u * args.D] = n2;
}

// ---------------------------------------------------------------------------
// 7) chonk_ops_linear_q8_0 — SIMD-cooperative Q8_0 GEMV for T == 1 decode.
//    4 simdgroups/TG (128 threads), 1 output row per simdgroup, vectorized
//    packed_char4 + float4 loads, optional fused relu_sqr_clamp.
//    Grid (ceil(N/4), 1, 1). Exact same fma + simd_sum sequence as
//    linear_q8_0_batch => Tier-A M=1 vs M=4 bit-identical.
// ---------------------------------------------------------------------------

kernel void chonk_ops_linear_q8_0(
        device const float         *x    [[buffer(0)]], // [1, K] fp32
        device const uint8_t       *W    [[buffer(1)]], // N rows of Q8_0 blocks
        device float               *y    [[buffer(2)]], // [1, N] fp32
        constant chonk_args_linear &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = (tgid.x * 4u + sg) * 2u;
    if (n0 >= args.N) return;
    const uint n1 = n0 + 1u;
    const bool has_n1 = (n1 < args.N);

    const uint lane = tid & 31u;
    const uint nblk = args.K / 32u;
    const uint64_t row_bytes = uint64_t(nblk) * 34u;
    device const chonk_block_q8_0 *wrow0 =
        (device const chonk_block_q8_0 *)(W + uint64_t(n0) * row_bytes);
    device const chonk_block_q8_0 *wrow1 =
        has_n1 ? (device const chonk_block_q8_0 *)(W + uint64_t(n1) * row_bytes) : wrow0;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = lane; b < nblk; b += 32u) {
        device const float4       *xb4 = (device const float4 *)(x + b * 32u);
        const float d0 = float(as_type<half>(wrow0[b].d));
        const float d1 = has_n1 ? float(as_type<half>(wrow1[b].d)) : 0.0f;
        device const packed_char4 *q4_0 = (device const packed_char4 *)wrow0[b].qs;
        device const packed_char4 *q4_1 = (device const packed_char4 *)wrow1[b].qs;
        float bsum0 = 0.0f;
        float bsum1 = 0.0f;
        for (uint g = 0u; g < 8u; g++) {
            const float4 xv = xb4[g];
            const packed_char4 qv0 = q4_0[g];
            bsum0 = fma(xv.x, (float)qv0.x, bsum0);
            bsum0 = fma(xv.y, (float)qv0.y, bsum0);
            bsum0 = fma(xv.z, (float)qv0.z, bsum0);
            bsum0 = fma(xv.w, (float)qv0.w, bsum0);
            if (has_n1) {
                const packed_char4 qv1 = q4_1[g];
                bsum1 = fma(xv.x, (float)qv1.x, bsum1);
                bsum1 = fma(xv.y, (float)qv1.y, bsum1);
                bsum1 = fma(xv.z, (float)qv1.z, bsum1);
                bsum1 = fma(xv.w, (float)qv1.w, bsum1);
            }
        }
        acc0 = fma(bsum0, d0, acc0);
        if (has_n1) acc1 = fma(bsum1, d1, acc1);
    }
    acc0 = simd_sum(acc0);
    if (has_n1) acc1 = simd_sum(acc1);
    if (lane == 0u) {
        y[n0] = (args.relu_clamp > 0.0f)
                    ? chonk_relu_sqr_clamp_val(acc0, args.relu_clamp)
                    : acc0;
        if (has_n1) {
            y[n1] = (args.relu_clamp > 0.0f)
                        ? chonk_relu_sqr_clamp_val(acc1, args.relu_clamp)
                        : acc1;
        }
    }
}

// ---------------------------------------------------------------------------
// 7a) chonk_ops_linear_q8_0_batch — Weight-reuse Q8_0 GEMV for 2 <= T <= 8
//     (MTP verification & B=2..4 multi-session decode). Reads W[n] ONCE from
//     DRAM (via packed_char4) and dots against all T tokens in registers!
//     Grid (ceil(N/4), 1, 1). Exact same fma + simd_sum sequence => memcmp==0.
// ---------------------------------------------------------------------------

template <uint NT>
static inline void linear_q8_0_batch_impl(
        device const float         *x,
        device const uint8_t       *W,
        device float               *y,
        constant chonk_args_linear &args,
        uint n, uint lane) {
    const uint nblk = args.K / 32u;
    device const chonk_block_q8_0 *wrow =
        (device const chonk_block_q8_0 *)(W + uint64_t(n) * nblk * 34u);

    float acc[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; t++) acc[t] = 0.0f;

    for (uint b = lane; b < nblk; b += 32u) {
        const float d = float(as_type<half>(wrow[b].d));
        device const packed_char4 *q4 = (device const packed_char4 *)wrow[b].qs;
        float bsum[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; t++) bsum[t] = 0.0f;
        for (uint g = 0u; g < 8u; g++) {
            const packed_char4 qv = q4[g];
            const float w0 = (float)qv.x;
            const float w1 = (float)qv.y;
            const float w2 = (float)qv.z;
            const float w3 = (float)qv.w;
            #pragma unroll
            for (uint t = 0u; t < NT; t++) {
                const float4 xv = ((device const float4 *)(x + uint64_t(t) * args.K + b * 32u))[g];
                bsum[t] = fma(xv.x, w0, bsum[t]);
                bsum[t] = fma(xv.y, w1, bsum[t]);
                bsum[t] = fma(xv.z, w2, bsum[t]);
                bsum[t] = fma(xv.w, w3, bsum[t]);
            }
        }
        #pragma unroll
        for (uint t = 0u; t < NT; t++) {
            acc[t] = fma(bsum[t], d, acc[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; t++) {
        float s = simd_sum(acc[t]);
        if (lane == 0u) {
            y[uint64_t(t) * args.N + n] =
                (args.relu_clamp > 0.0f)
                    ? chonk_relu_sqr_clamp_val(s, args.relu_clamp)
                    : s;
        }
    }
}

template <uint NT>
static inline void linear_q8_0_batch_nr2_impl(
        device const float         *x,
        device const uint8_t       *W,
        device float               *y,
        constant chonk_args_linear &args,
        uint n0, uint lane) {
    const uint n1 = n0 + 1u;
    const bool has_n1 = (n1 < args.N);
    const uint nblk = args.K / 32u;
    const uint64_t row_bytes = uint64_t(nblk) * 34u;
    device const chonk_block_q8_0 *wrow0 =
        (device const chonk_block_q8_0 *)(W + uint64_t(n0) * row_bytes);
    device const chonk_block_q8_0 *wrow1 =
        has_n1 ? (device const chonk_block_q8_0 *)(W + uint64_t(n1) * row_bytes) : wrow0;

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (uint t = 0u; t < NT; t++) { acc0[t] = 0.0f; acc1[t] = 0.0f; }

    for (uint b = lane; b < nblk; b += 32u) {
        const float d0 = float(as_type<half>(wrow0[b].d));
        const float d1 = has_n1 ? float(as_type<half>(wrow1[b].d)) : 0.0f;
        device const packed_char4 *q4_0 = (device const packed_char4 *)wrow0[b].qs;
        device const packed_char4 *q4_1 = (device const packed_char4 *)wrow1[b].qs;
        float bsum0[NT];
        float bsum1[NT];
        #pragma unroll
        for (uint t = 0u; t < NT; t++) { bsum0[t] = 0.0f; bsum1[t] = 0.0f; }
        for (uint g = 0u; g < 8u; g++) {
            const packed_char4 qv0 = q4_0[g];
            const float w00 = (float)qv0.x, w01 = (float)qv0.y, w02 = (float)qv0.z, w03 = (float)qv0.w;
            const packed_char4 qv1 = has_n1 ? q4_1[g] : qv0;
            const float w10 = (float)qv1.x, w11 = (float)qv1.y, w12 = (float)qv1.z, w13 = (float)qv1.w;
            #pragma unroll
            for (uint t = 0u; t < NT; t++) {
                const float4 xv = ((device const float4 *)(x + uint64_t(t) * args.K + b * 32u))[g];
                bsum0[t] = fma(xv.x, w00, bsum0[t]);
                bsum0[t] = fma(xv.y, w01, bsum0[t]);
                bsum0[t] = fma(xv.z, w02, bsum0[t]);
                bsum0[t] = fma(xv.w, w03, bsum0[t]);
                if (has_n1) {
                    bsum1[t] = fma(xv.x, w10, bsum1[t]);
                    bsum1[t] = fma(xv.y, w11, bsum1[t]);
                    bsum1[t] = fma(xv.z, w12, bsum1[t]);
                    bsum1[t] = fma(xv.w, w13, bsum1[t]);
                }
            }
        }
        #pragma unroll
        for (uint t = 0u; t < NT; t++) {
            acc0[t] = fma(bsum0[t], d0, acc0[t]);
            if (has_n1) acc1[t] = fma(bsum1[t], d1, acc1[t]);
        }
    }
    #pragma unroll
    for (uint t = 0u; t < NT; t++) {
        float s0 = simd_sum(acc0[t]);
        float s1 = has_n1 ? simd_sum(acc1[t]) : 0.0f;
        if (lane == 0u) {
            y[uint64_t(t) * args.N + n0] =
                (args.relu_clamp > 0.0f) ? chonk_relu_sqr_clamp_val(s0, args.relu_clamp) : s0;
            if (has_n1) {
                y[uint64_t(t) * args.N + n1] =
                    (args.relu_clamp > 0.0f) ? chonk_relu_sqr_clamp_val(s1, args.relu_clamp) : s1;
            }
        }
    }
}

kernel void chonk_ops_linear_q8_0_batch(
        device const float         *x    [[buffer(0)]], // [T, K] fp32 (2 <= T <= 8)
        device const uint8_t       *W    [[buffer(1)]], // N rows of Q8_0 blocks
        device float               *y    [[buffer(2)]], // [T, N] fp32
        constant chonk_args_linear &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint lane = tid & 31u;
    if (args.T >= 2u && args.T <= 8u) {
        const uint n0 = (tgid.x * 4u + sg) * 2u;
        if (n0 >= args.N) return;
        switch (args.T) {
            case 2u: linear_q8_0_batch_nr2_impl<2u>(x, W, y, args, n0, lane); return;
            case 3u: linear_q8_0_batch_nr2_impl<3u>(x, W, y, args, n0, lane); return;
            case 4u: linear_q8_0_batch_nr2_impl<4u>(x, W, y, args, n0, lane); return;
            case 5u: linear_q8_0_batch_nr2_impl<5u>(x, W, y, args, n0, lane); return;
            case 6u: linear_q8_0_batch_nr2_impl<6u>(x, W, y, args, n0, lane); return;
            case 7u: linear_q8_0_batch_nr2_impl<7u>(x, W, y, args, n0, lane); return;
            default: linear_q8_0_batch_nr2_impl<8u>(x, W, y, args, n0, lane); return;
        }
    }
    const uint n = tgid.x * 4u + sg;
    if (n >= args.N) return;
    linear_q8_0_batch_impl<1u>(x, W, y, args, n, lane);
}

// ---------------------------------------------------------------------------
// 7b) chonk_ops_linear_q8_0_gemm — Double-buffered Metal 4 matmul2d Q8_0 GEMM
//     for prefill. Tile BM=64, BN=64, BK=32, execution_simdgroups<4> (TG 128).
//     Double-buffered sA[2] + sB[2] (16 KiB SRAM, 1 barrier/K-step, ZERO sC).
//     Grid (ceil(N/64), ceil(T/64), 1). Zero caller padding required.
// ---------------------------------------------------------------------------

kernel void chonk_ops_linear_q8_0_gemm(
        device const float         *x    [[buffer(0)]], // [T, K] fp32
        device const uint8_t       *W    [[buffer(1)]], // N rows of Q8_0 blocks
        device float               *y    [[buffer(2)]], // [T, N] fp32
        constant chonk_args_linear &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN;
    if (m0 >= args.T || n0 >= args.N) return;

    threadgroup half sA[2][BM * BK]; // 2 x [64, 32] = 8 KiB
    threadgroup half sB[2][BK * BN]; // 2 x [32, 64] = 8 KiB (total 16 KiB < 24 KiB cliff!)

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, BK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, BK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mm;

    auto tA0 = tensor(sA[0], dextents<int32_t, 2>(int(BK), int(BM)),
                      array<int, 2>({1, int(BK)}));
    auto tB0 = tensor(sB[0], dextents<int32_t, 2>(int(BN), int(BK)),
                      array<int, 2>({1, int(BN)}));
    auto tA1 = tensor(sA[1], dextents<int32_t, 2>(int(BK), int(BM)),
                      array<int, 2>({1, int(BK)}));
    auto tB1 = tensor(sB[1], dextents<int32_t, 2>(int(BN), int(BK)),
                      array<int, 2>({1, int(BN)}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0),
                                                     float>();

    const uint nblk = args.K / 32u;
    const uint rn = tid >> 1;            // 0..63
    const uint hhalf = (tid & 1u) * 16u; // 0 or 16
    const uint gn = n0 + rn;
    const bool valid_n = (gn < args.N);
    const uint64_t w_row_off = valid_n ? (uint64_t(gn) * nblk * 34u) : 0u;

    // Lambda-style inline tile load into ping/pong buffer `buf` for block `b`
    // (128 threads: sA = 16 elems/thread as 4 float4s; sB = 16 elems/thread)
    const uint a_r0 = tid >> 1;          // 0..63
    const uint a_c0 = (tid & 1u) * 16u;  // 0 or 16
    const uint gm_a = m0 + a_r0;
    const bool valid_m = (gm_a < args.T);
    const uint64_t x_row_off = valid_m ? (uint64_t(gm_a) * args.K) : 0u;

    // Load block 0 into stage 0
    {
        if (valid_m) {
            device const float4 *x4 = (device const float4 *)(x + x_row_off + a_c0);
            threadgroup half *dst = sA[0] + a_r0 * BK + a_c0;
            for (uint g = 0u; g < 4u; g++) {
                float4 v = x4[g];
                dst[g * 4u + 0u] = half(v.x);
                dst[g * 4u + 1u] = half(v.y);
                dst[g * 4u + 2u] = half(v.z);
                dst[g * 4u + 3u] = half(v.w);
            }
        } else {
            threadgroup half *dst = sA[0] + a_r0 * BK + a_c0;
            for (uint j = 0u; j < 16u; j++) dst[j] = half(0.0h);
        }
        if (valid_n) {
            device const chonk_block_q8_0 *blk =
                (device const chonk_block_q8_0 *)(W + w_row_off);
            const float df = float(as_type<half>(blk->d));
            device const packed_char4 *q4 = (device const packed_char4 *)(blk->qs + hhalf);
            for (uint g = 0u; g < 4u; g++) {
                const packed_char4 qv = q4[g];
                const uint base_k = hhalf + g * 4u;
                sB[0][(base_k + 0u) * BN + rn] = half((float)qv.x * df);
                sB[0][(base_k + 1u) * BN + rn] = half((float)qv.y * df);
                sB[0][(base_k + 2u) * BN + rn] = half((float)qv.z * df);
                sB[0][(base_k + 3u) * BN + rn] = half((float)qv.w * df);
            }
        } else {
            for (uint j = 0u; j < 16u; j++) sB[0][(hhalf + j) * BN + rn] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = 0u; b < nblk; b++) {
        const uint cur = b & 1u;
        const uint nxt = cur ^ 1u;
        // Prefetch next block into `nxt` while current block sits in `cur`
        if (b + 1u < nblk) {
            const uint k0 = (b + 1u) * 32u;
            if (valid_m) {
                device const float4 *x4 = (device const float4 *)(x + x_row_off + k0 + a_c0);
                threadgroup half *dst = sA[nxt] + a_r0 * BK + a_c0;
                for (uint g = 0u; g < 4u; g++) {
                    float4 v = x4[g];
                    dst[g * 4u + 0u] = half(v.x);
                    dst[g * 4u + 1u] = half(v.y);
                    dst[g * 4u + 2u] = half(v.z);
                    dst[g * 4u + 3u] = half(v.w);
                }
            } else {
                threadgroup half *dst = sA[nxt] + a_r0 * BK + a_c0;
                for (uint j = 0u; j < 16u; j++) dst[j] = half(0.0h);
            }
            if (valid_n) {
                device const chonk_block_q8_0 *blk =
                    (device const chonk_block_q8_0 *)(W + w_row_off + uint64_t(b + 1u) * 34u);
                const float df = float(as_type<half>(blk->d));
                device const packed_char4 *q4 = (device const packed_char4 *)(blk->qs + hhalf);
                for (uint g = 0u; g < 4u; g++) {
                    const packed_char4 qv = q4[g];
                    const uint base_k = hhalf + g * 4u;
                    sB[nxt][(base_k + 0u) * BN + rn] = half((float)qv.x * df);
                    sB[nxt][(base_k + 1u) * BN + rn] = half((float)qv.y * df);
                    sB[nxt][(base_k + 2u) * BN + rn] = half((float)qv.z * df);
                    sB[nxt][(base_k + 3u) * BN + rn] = half((float)qv.w * df);
                }
            } else {
                for (uint j = 0u; j < 16u; j++) sB[nxt][(hhalf + j) * BN + rn] = half(0.0h);
            }
        }
        // Compute current tile from `cur`
        if (b == 0u) {
            mm0.run(tA0, tB0, cT);
        } else if (cur == 0u) {
            mm.run(tA0, tB0, cT);
        } else {
            mm.run(tA1, tB1, cT);
        }
        // Single barrier per K-step!
        if (b + 1u < nblk) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (args.relu_clamp > 0.0f) {
        const float lim = args.relu_clamp;
        for (uint16_t i = 0; i < cT.get_capacity(); i++) {
            if (cT.is_valid_element(i)) {
                cT[i] = chonk_relu_sqr_clamp_val(cT[i], lim);
            }
        }
    }

    const int rem_n = int(min(BN, args.N - n0));
    const int rem_m = int(min(BM, args.T - m0));
    auto tY = tensor(y + uint64_t(m0) * args.N + n0,
                     dextents<int32_t, 2>(rem_n, rem_m),
                     array<int, 2>({1, int(args.N)}));
    cT.store(tY);
}

// ---------------------------------------------------------------------------
// 8) chonk_ops_linear_f32 — SIMD-cooperative FP32 GEMV (T==1 or T>8).
//    4 simdgroups per TG, 1 output row per simdgroup. Grid (ceil(N/4), T, 1).
// ---------------------------------------------------------------------------

template <uint NT>
static inline void linear_f32_nr2_impl(
        device const float         *x,
        device const float         *W,
        device float               *y,
        constant chonk_args_linear &args,
        uint n0, uint t0, uint lane) {
    #pragma clang fp contract(off)
    const uint n1 = n0 + 1u;
    const bool has_n1 = (n1 < args.N);
    device const float *wrow0 = W + uint64_t(n0) * args.K;
    device const float *wrow1 = has_n1 ? (W + uint64_t(n1) * args.K) : wrow0;

    float acc0[NT];
    float acc1[NT];
    #pragma unroll
    for (uint dt = 0u; dt < NT; dt++) { acc0[dt] = 0.0f; acc1[dt] = 0.0f; }

    if ((args.K & 3u) == 0u) {
        const uint n4 = args.K >> 2;
        device const float4 *w4_0 = (device const float4 *)wrow0;
        device const float4 *w4_1 = (device const float4 *)wrow1;
        for (uint k4 = lane; k4 < n4; k4 += 32u) {
            const float4 wv0 = w4_0[k4];
            const float4 wv1 = has_n1 ? w4_1[k4] : wv0;
            #pragma unroll
            for (uint dt = 0u; dt < NT; dt++) {
                const float4 xv = ((device const float4 *)(x + uint64_t(t0 + dt) * args.K))[k4];
                acc0[dt] = fma(xv.x, wv0.x, acc0[dt]);
                acc0[dt] = fma(xv.y, wv0.y, acc0[dt]);
                acc0[dt] = fma(xv.z, wv0.z, acc0[dt]);
                acc0[dt] = fma(xv.w, wv0.w, acc0[dt]);
                if (has_n1) {
                    acc1[dt] = fma(xv.x, wv1.x, acc1[dt]);
                    acc1[dt] = fma(xv.y, wv1.y, acc1[dt]);
                    acc1[dt] = fma(xv.z, wv1.z, acc1[dt]);
                    acc1[dt] = fma(xv.w, wv1.w, acc1[dt]);
                }
            }
        }
    } else {
        for (uint k = lane; k < args.K; k += 32u) {
            const float wv0 = wrow0[k];
            const float wv1 = has_n1 ? wrow1[k] : wv0;
            #pragma unroll
            for (uint dt = 0u; dt < NT; dt++) {
                const float xv = x[uint64_t(t0 + dt) * args.K + k];
                acc0[dt] = fma(xv, wv0, acc0[dt]);
                if (has_n1) acc1[dt] = fma(xv, wv1, acc1[dt]);
            }
        }
    }

    #pragma unroll
    for (uint dt = 0u; dt < NT; dt++) {
        float s0 = simd_sum(acc0[dt]);
        float s1 = has_n1 ? simd_sum(acc1[dt]) : 0.0f;
        if (lane == 0u) {
            y[uint64_t(t0 + dt) * args.N + n0] = s0;
            if (has_n1) y[uint64_t(t0 + dt) * args.N + n1] = s1;
        }
    }
}

template <uint NT>
static inline void linear_f32_nr1_impl(
        device const float         *x,
        device const float         *W,
        device float               *y,
        constant chonk_args_linear &args,
        uint n, uint t0, uint lane) {
    #pragma clang fp contract(off)
    device const float *wrow = W + uint64_t(n) * args.K;
    float acc[NT];
    #pragma unroll
    for (uint dt = 0u; dt < NT; dt++) acc[dt] = 0.0f;

    if ((args.K & 3u) == 0u) {
        const uint n4 = args.K >> 2;
        device const float4 *w4 = (device const float4 *)wrow;
        for (uint k4 = lane; k4 < n4; k4 += 32u) {
            const float4 wv = w4[k4];
            #pragma unroll
            for (uint dt = 0u; dt < NT; dt++) {
                const float4 xv = ((device const float4 *)(x + uint64_t(t0 + dt) * args.K))[k4];
                acc[dt] = fma(xv.x, wv.x, acc[dt]);
                acc[dt] = fma(xv.y, wv.y, acc[dt]);
                acc[dt] = fma(xv.z, wv.z, acc[dt]);
                acc[dt] = fma(xv.w, wv.w, acc[dt]);
            }
        }
    } else {
        for (uint k = lane; k < args.K; k += 32u) {
            const float wv = wrow[k];
            #pragma unroll
            for (uint dt = 0u; dt < NT; dt++) {
                acc[dt] = fma(x[uint64_t(t0 + dt) * args.K + k], wv, acc[dt]);
            }
        }
    }

    #pragma unroll
    for (uint dt = 0u; dt < NT; dt++) {
        float s = simd_sum(acc[dt]);
        if (lane == 0u) y[uint64_t(t0 + dt) * args.N + n] = s;
    }
}

kernel void chonk_ops_linear_f32(
        device const float         *x    [[buffer(0)]], // [T, K] fp32
        device const float         *W    [[buffer(1)]], // [N, K] fp32
        device float               *y    [[buffer(2)]], // [T, N] fp32
        constant chonk_args_linear &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint n = tgid.x * 4u + sg;
    const uint t = tgid.y;
    if (n >= args.N || t >= args.T) return;

    const uint lane = tid & 31u;
    device const float *xrow = x + uint64_t(t) * args.K;
    device const float *wrow = W + uint64_t(n) * args.K;

    float acc = 0.0f;
    for (uint k = lane; k < args.K; k += 32u) {
        acc = fma(xrow[k], wrow[k], acc);
    }
    acc = simd_sum(acc);
    if (lane == 0u) {
        y[uint64_t(t) * args.N + n] = acc;
    }
}

// ---------------------------------------------------------------------------
// 8b) chonk_ops_linear_f32_batch — Zero-spill float4 weight-reusing FP32 GEMV
//     (NR=2 for T=1..4; NR=1 strips of 8 for T>=5). Bit-identical across all T!
// ---------------------------------------------------------------------------

kernel void chonk_ops_linear_f32_batch(
        device const float         *x    [[buffer(0)]], // [T, K] fp32
        device const float         *W    [[buffer(1)]], // [N, K] fp32
        device float               *y    [[buffer(2)]], // [T, N] fp32
        constant chonk_args_linear &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint lane = tid & 31u;
    if (args.T <= 4u) {
        const uint n0 = (tgid.x * 4u + sg) * 2u;
        if (n0 >= args.N) return;
        switch (args.T) {
            case 1u: linear_f32_nr2_impl<1u>(x, W, y, args, n0, 0u, lane); return;
            case 2u: linear_f32_nr2_impl<2u>(x, W, y, args, n0, 0u, lane); return;
            case 3u: linear_f32_nr2_impl<3u>(x, W, y, args, n0, 0u, lane); return;
            default: linear_f32_nr2_impl<4u>(x, W, y, args, n0, 0u, lane); return;
        }
    }
    const uint n  = tgid.x * 4u + sg;
    const uint t0 = tgid.y * 8u;
    if (n >= args.N || t0 >= args.T) return;
    const uint nt = min(8u, args.T - t0);
    switch (nt) {
        case 1u: linear_f32_nr1_impl<1u>(x, W, y, args, n, t0, lane); return;
        case 2u: linear_f32_nr1_impl<2u>(x, W, y, args, n, t0, lane); return;
        case 3u: linear_f32_nr1_impl<3u>(x, W, y, args, n, t0, lane); return;
        case 4u: linear_f32_nr1_impl<4u>(x, W, y, args, n, t0, lane); return;
        case 5u: linear_f32_nr1_impl<5u>(x, W, y, args, n, t0, lane); return;
        case 6u: linear_f32_nr1_impl<6u>(x, W, y, args, n, t0, lane); return;
        case 7u: linear_f32_nr1_impl<7u>(x, W, y, args, n, t0, lane); return;
        default: linear_f32_nr1_impl<8u>(x, W, y, args, n, t0, lane); return;
    }
}

// ---------------------------------------------------------------------------
// 9) chonk_ops_relu_sqr_clamp — r = max(0, limit * tanh(x / limit)); out = r*r.
//    Grid (ceil(n/128), 1, 1).
// ---------------------------------------------------------------------------

kernel void chonk_ops_relu_sqr_clamp(
        device const float   *x    [[buffer(0)]],
        device float         *out  [[buffer(1)]],
        constant chonk_args_act &args [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    out[gid] = chonk_relu_sqr_clamp_val(x[gid], args.limit);
}

// ---------------------------------------------------------------------------
// 10) chonk_ops_add — out[i] = a[i] + b[i]. Grid (ceil(n/128), 1, 1).
// ---------------------------------------------------------------------------

kernel void chonk_ops_add(
        device const float *a   [[buffer(0)]],
        device const float *b   [[buffer(1)]],
        device float       *out [[buffer(2)]],
        constant chonk_args_n &args [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.n) return;
    out[gid] = a[gid] + b[gid];
}

// ---------------------------------------------------------------------------
// 11) chonk_ops_concat2 — out[t, 0:D] = a[t, :], out[t, D:2D] = b[t, :].
//     a/b are [T, D], out is [T, 2D]. Grid (ceil(T*D/128), 1, 1).
// ---------------------------------------------------------------------------

kernel void chonk_ops_concat2(
        device const float   *a   [[buffer(0)]], // [T, D] fp32
        device const float   *b   [[buffer(1)]], // [T, D] fp32
        device float         *out [[buffer(2)]], // [T, 2D] fp32
        constant chonk_args_td &args [[buffer(3)]],
        uint gid [[thread_position_in_grid]]) {
    if (gid >= args.T * args.D) return;
    const uint t = gid / args.D;
    const uint d = gid % args.D;
    const uint o = t * 2u * args.D + d;
    out[o]          = a[gid];
    out[o + args.D] = b[gid];
}

// ---------------------------------------------------------------------------
// 12) chonk_ops_moe_route — exact deterministic 128-thread SIMD top-k routing.
//     p[e] = 1/(1+exp(-logits[e])); sel[e] = p[e] + exp_probs_b[e];
//     top-k over sel (ties: lowest e wins via simd_max + simd_min(e));
//     w[j] = p[ids[j]] normalized by max(sum, 6.103515625e-5f) * w_scale.
//     Grid (T, 1, 1), TG (128, 1, 1). Supports n_expert <= 512.
// ---------------------------------------------------------------------------

kernel void chonk_ops_moe_route(
        device const float            *logits [[buffer(0)]], // [T, n_expert]
        device const float            *bias   [[buffer(1)]], // [n_expert]
        device int                    *ids    [[buffer(2)]], // [T, k]
        device float                  *w_out  [[buffer(3)]], // [T, k]
        constant chonk_args_moe_route &args   [[buffer(4)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    device const float *lrow  = logits + uint64_t(tgid) * args.n_expert;
    device int         *idrow = ids    + uint64_t(tgid) * args.k;
    device float       *wrow  = w_out  + uint64_t(tgid) * args.k;

    threadgroup float p_tg[512];
    threadgroup float sel_tg[512];
    threadgroup float sg_val[4];
    threadgroup uint  sg_idx[4];

    for (uint e = tid; e < args.n_expert; e += 128u) {
        const float p = chonk_sigmoid(lrow[e]);
        p_tg[e]   = p;
        sel_tg[e] = p + bias[e];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < args.k; j++) {
        float best_v = -INFINITY;
        uint  best_e = 0xFFFFFFFFu;
        for (uint e = tid; e < args.n_expert; e += 128u) {
            const float v = sel_tg[e];
            if (v > best_v || (v == best_v && e < best_e)) {
                best_v = v;
                best_e = e;
            }
        }
        const float smax = simd_max(best_v);
        const uint  se   = simd_min((best_v == smax) ? best_e : 0xFFFFFFFFu);
        if ((tid & 31u) == 0u) {
            sg_val[sg] = smax;
            sg_idx[sg] = se;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gv = sg_val[0];
            uint  ge = sg_idx[0];
            for (uint s = 1u; s < 4u; s++) {
                if (sg_val[s] > gv || (sg_val[s] == gv && sg_idx[s] < ge)) {
                    gv = sg_val[s];
                    ge = sg_idx[s];
                }
            }
            idrow[j] = (int)ge;
            sel_tg[ge] = -INFINITY;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float sum = 0.0f; // fixed j = 0..k-1 order
        for (uint j = 0u; j < args.k; j++) {
            sum += p_tg[idrow[j]];
        }
        const float s = max(sum, 6.103515625e-5f);
        for (uint j = 0u; j < args.k; j++) {
            wrow[j] = (p_tg[idrow[j]] / s) * args.w_scale;
        }
    }
}

// ---------------------------------------------------------------------------
// 13) chonk_ops_moe_mxfp4_up — SIMD-cooperative MXFP4 up projection +
//     relu_sqr_clamp. 4 simdgroups/TG, 1 row f per simdgroup.
//     Supports desk-first overlap: if offs[id] == ~uint64_t(0), skip.
//     Grid (ceil(D_ff/4), T * k, 1), TG (128, 1, 1).
// ---------------------------------------------------------------------------

kernel void chonk_ops_moe_mxfp4_up(
        device const float         *x_lat [[buffer(0)]], // [T, D_lat] fp32
        device const uint8_t       *pool  [[buffer(1)]], // expert weight pool
        device const uint64_t      *offs  [[buffer(2)]], // [n_expert] byte offsets (~0 = skip)
        device const int           *ids   [[buffer(3)]], // [T, k]
        device float               *out   [[buffer(4)]], // [T, k, D_ff]
        constant chonk_args_moe_up &args  [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint f0 = (tgid.x * 4u + sg) * 2u;
    if (f0 >= args.D_ff) return;
    const uint f1 = f0 + 1u;
    const bool has_f1 = (f1 < args.D_ff);
    const uint tj = tgid.y;
    const uint t  = tj / args.k;

    const uint64_t base = offs[ids[tj]];
    if (base == ~uint64_t(0)) return; // desk-first skip

    const uint lane = tid & 31u;
    const uint nblk = args.D_lat / 32u;
    const uint64_t row_bytes = uint64_t(nblk) * 17u;
    device const chonk_block_mxfp4 *wrow0 =
        (device const chonk_block_mxfp4 *)(pool + base + uint64_t(f0) * row_bytes);
    device const chonk_block_mxfp4 *wrow1 =
        has_f1 ? (device const chonk_block_mxfp4 *)(pool + base + uint64_t(f1) * row_bytes) : wrow0;
    device const float *xrow = x_lat + uint64_t(t) * args.D_lat;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = lane; b < nblk; b += 32u) {
        const float d0 = chonk_e8m0_to_f32_half(wrow0[b].e);
        const float d1 = has_f1 ? chonk_e8m0_to_f32_half(wrow1[b].e) : 0.0f;
        device const float4        *xb4  = (device const float4 *)(xrow + b * 32u);
        device const packed_uchar4 *q4_0 = (device const packed_uchar4 *)wrow0[b].qs;
        device const packed_uchar4 *q4_1 = (device const packed_uchar4 *)wrow1[b].qs;
        float bsum0 = 0.0f;
        float bsum1 = 0.0f;
        for (uint g = 0u; g < 4u; g++) {
            const float4 xlo = xb4[g];
            const float4 xhi = xb4[g + 4u];
            const packed_uchar4 qv0 = q4_0[g];
            bsum0 = fma(xlo.x, (float)kvalues_fp4[qv0.x & 0x0Fu], bsum0);
            bsum0 = fma(xhi.x, (float)kvalues_fp4[qv0.x >> 4],    bsum0);
            bsum0 = fma(xlo.y, (float)kvalues_fp4[qv0.y & 0x0Fu], bsum0);
            bsum0 = fma(xhi.y, (float)kvalues_fp4[qv0.y >> 4],    bsum0);
            bsum0 = fma(xlo.z, (float)kvalues_fp4[qv0.z & 0x0Fu], bsum0);
            bsum0 = fma(xhi.z, (float)kvalues_fp4[qv0.z >> 4],    bsum0);
            bsum0 = fma(xlo.w, (float)kvalues_fp4[qv0.w & 0x0Fu], bsum0);
            bsum0 = fma(xhi.w, (float)kvalues_fp4[qv0.w >> 4],    bsum0);
            if (has_f1) {
                const packed_uchar4 qv1 = q4_1[g];
                bsum1 = fma(xlo.x, (float)kvalues_fp4[qv1.x & 0x0Fu], bsum1);
                bsum1 = fma(xhi.x, (float)kvalues_fp4[qv1.x >> 4],    bsum1);
                bsum1 = fma(xlo.y, (float)kvalues_fp4[qv1.y & 0x0Fu], bsum1);
                bsum1 = fma(xhi.y, (float)kvalues_fp4[qv1.y >> 4],    bsum1);
                bsum1 = fma(xlo.z, (float)kvalues_fp4[qv1.z & 0x0Fu], bsum1);
                bsum1 = fma(xhi.z, (float)kvalues_fp4[qv1.z >> 4],    bsum1);
                bsum1 = fma(xlo.w, (float)kvalues_fp4[qv1.w & 0x0Fu], bsum1);
                bsum1 = fma(xhi.w, (float)kvalues_fp4[qv1.w >> 4],    bsum1);
            }
        }
        acc0 = fma(bsum0, d0, acc0);
        if (has_f1) acc1 = fma(bsum1, d1, acc1);
    }
    acc0 = simd_sum(acc0);
    if (has_f1) acc1 = simd_sum(acc1);
    if (lane == 0u) {
        out[uint64_t(tj) * args.D_ff + f0] =
            chonk_relu_sqr_clamp_val(acc0, args.relu_clamp);
        if (has_f1) {
            out[uint64_t(tj) * args.D_ff + f1] =
                chonk_relu_sqr_clamp_val(acc1, args.relu_clamp);
        }
    }
}

// ---------------------------------------------------------------------------
// 14) chonk_ops_moe_mxfp4_down_acc — 2-row-per-simdgroup MXFP4 down projection
//     + weighted accumulation in FIXED j = 0..k-1 order.
//     4 simdgroups/TG, 2 output dims (d0, d1) per simdgroup (halves mrow DRAM!).
//     Grid (ceil(D_lat/8), T, 1), TG (128, 1, 1).
// ---------------------------------------------------------------------------

kernel void chonk_ops_moe_mxfp4_down_acc(
        device const float           *mid  [[buffer(0)]], // [T, k, D_ff]
        device const uint8_t         *pool [[buffer(1)]], // expert weight pool
        device const uint64_t        *offs [[buffer(2)]], // [n_expert] byte offsets
        device const int             *ids  [[buffer(3)]], // [T, k]
        device const float           *wk   [[buffer(4)]], // [T, k]
        device float                 *out  [[buffer(5)]], // [T, D_lat]
        constant chonk_args_moe_down &args [[buffer(6)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint d0 = (tgid.x * 4u + sg) * 2u;
    const uint t = tgid.y;
    if (d0 >= args.D_lat) return;
    const uint d1 = d0 + 1u;
    const bool has_d1 = (d1 < args.D_lat);

    const uint lane = tid & 31u;
    const uint nblk = args.D_ff / 32u;
    const uint64_t row_bytes = uint64_t(nblk) * 17u;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint j = 0u; j < args.k; j++) { // fixed deterministic order
        const uint64_t base = offs[ids[uint64_t(t) * args.k + j]] +
                              uint64_t(args.up_bytes);
        device const chonk_block_mxfp4 *wrow0 =
            (device const chonk_block_mxfp4 *)(pool + base + uint64_t(d0) * row_bytes);
        device const chonk_block_mxfp4 *wrow1 =
            has_d1 ? (device const chonk_block_mxfp4 *)(pool + base + uint64_t(d1) * row_bytes) : wrow0;
        device const float *mrow = mid + (uint64_t(t) * args.k + j) * args.D_ff;

        float dot0 = 0.0f;
        float dot1 = 0.0f;
        for (uint b = lane; b < nblk; b += 32u) {
            const float sc0 = chonk_e8m0_to_f32_half(wrow0[b].e);
            const float sc1 = has_d1 ? chonk_e8m0_to_f32_half(wrow1[b].e) : 0.0f;
            device const float4        *mb4  = (device const float4 *)(mrow + b * 32u);
            device const packed_uchar4 *q4_0 = (device const packed_uchar4 *)wrow0[b].qs;
            device const packed_uchar4 *q4_1 = (device const packed_uchar4 *)wrow1[b].qs;
            float bsum0 = 0.0f;
            float bsum1 = 0.0f;
            for (uint g = 0u; g < 4u; g++) {
                const float4 mlo = mb4[g];
                const float4 mhi = mb4[g + 4u];
                const packed_uchar4 qv0 = q4_0[g];
                bsum0 = fma(mlo.x, (float)kvalues_fp4[qv0.x & 0x0Fu], bsum0);
                bsum0 = fma(mhi.x, (float)kvalues_fp4[qv0.x >> 4],    bsum0);
                bsum0 = fma(mlo.y, (float)kvalues_fp4[qv0.y & 0x0Fu], bsum0);
                bsum0 = fma(mhi.y, (float)kvalues_fp4[qv0.y >> 4],    bsum0);
                bsum0 = fma(mlo.z, (float)kvalues_fp4[qv0.z & 0x0Fu], bsum0);
                bsum0 = fma(mhi.z, (float)kvalues_fp4[qv0.z >> 4],    bsum0);
                bsum0 = fma(mlo.w, (float)kvalues_fp4[qv0.w & 0x0Fu], bsum0);
                bsum0 = fma(mhi.w, (float)kvalues_fp4[qv0.w >> 4],    bsum0);
                if (has_d1) {
                    const packed_uchar4 qv1 = q4_1[g];
                    bsum1 = fma(mlo.x, (float)kvalues_fp4[qv1.x & 0x0Fu], bsum1);
                    bsum1 = fma(mhi.x, (float)kvalues_fp4[qv1.x >> 4],    bsum1);
                    bsum1 = fma(mlo.y, (float)kvalues_fp4[qv1.y & 0x0Fu], bsum1);
                    bsum1 = fma(mhi.y, (float)kvalues_fp4[qv1.y >> 4],    bsum1);
                    bsum1 = fma(mlo.z, (float)kvalues_fp4[qv1.z & 0x0Fu], bsum1);
                    bsum1 = fma(mhi.z, (float)kvalues_fp4[qv1.z >> 4],    bsum1);
                    bsum1 = fma(mlo.w, (float)kvalues_fp4[qv1.w & 0x0Fu], bsum1);
                    bsum1 = fma(mhi.w, (float)kvalues_fp4[qv1.w >> 4],    bsum1);
                }
            }
            dot0 = fma(bsum0, sc0, dot0);
            if (has_d1) dot1 = fma(bsum1, sc1, dot1);
        }
        dot0 = simd_sum(dot0);
        if (has_d1) dot1 = simd_sum(dot1);
        if (lane == 0u) {
            const float w = wk[uint64_t(t) * args.k + j];
            acc0 = fma(w, dot0, acc0);
            if (has_d1) acc1 = fma(w, dot1, acc1);
        }
    }
    if (lane == 0u) {
        out[uint64_t(t) * args.D_lat + d0] = acc0;
        if (has_d1) out[uint64_t(t) * args.D_lat + d1] = acc1;
    }
}

// ---------------------------------------------------------------------------
// 15) chonk_ops_gdp_conv1d_silu — causal depthwise conv1d (k=4) + silu over
//     the per-token concatenation [q | k | v] => out_mixed[T, C], where
//     C = H*(D + R*(D+V)). Channel c maps to q (c < H*D), k (c < H*D+H*D*R),
//     or v (else). conv_w[c*4+0..3] (0=oldest..3=current); conv_state[3, C]
//     holds each channel's last 3 raw inputs (row 0 = oldest), updated
//     IN PLACE. One thread per channel steps t sequentially, keeping the
//     3-tap window in registers and writing it back at the end. Grid
//     (ceil(C/128), 1, 1). Explicit fma chain; silu = x/(1+exp(-x)).
// ---------------------------------------------------------------------------

kernel void chonk_ops_gdp_conv1d_silu(
        device const float   *q          [[buffer(0)]], // [T, H*D]
        device const float   *k          [[buffer(1)]], // [T, H*D*R]
        device const float   *v          [[buffer(2)]], // [T, H*V*R]
        device float         *conv_state [[buffer(3)]], // [3, C] in/out
        device const float   *conv_w     [[buffer(4)]], // [C, 4]
        device float         *out_mixed  [[buffer(5)]], // [T, C]
        constant chonk_args_gdp &args    [[buffer(6)]],
        uint gid [[thread_position_in_grid]]) {
    const uint T = args.T, H = args.H, D = args.D, V = args.V, R = args.R;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint vsize = H * V * R;
    const uint C     = qsize + ksize + vsize;
    const uint c = gid;
    if (c >= C) return;

    // This channel's 3-tap history (oldest..newest) held in registers.
    float w0 = conv_state[0u * C + c];
    float w1 = conv_state[1u * C + c];
    float w2 = conv_state[2u * C + c];
    const float cw0 = conv_w[c * 4u + 0u];
    const float cw1 = conv_w[c * 4u + 1u];
    const float cw2 = conv_w[c * 4u + 2u];
    const float cw3 = conv_w[c * 4u + 3u];

    for (uint t = 0; t < T; t++) {
        // Concatenated raw input for channel c at token t.
        float xt;
        if (c < qsize)              xt = q[uint64_t(t) * qsize + c];
        else if (c < qsize + ksize) xt = k[uint64_t(t) * ksize + (c - qsize)];
        else                        xt = v[uint64_t(t) * vsize + (c - qsize - ksize)];

        // Causal depthwise conv (0=oldest .. 3=current), fixed fma chain.
        float acc = cw0 * w0;
        acc = fma(cw1, w1, acc);
        acc = fma(cw2, w2, acc);
        acc = fma(cw3, xt, acc);

        out_mixed[uint64_t(t) * C + c] = chonk_silu(acc);

        // Slide the window; the current input becomes the newest tap.
        w0 = w1; w1 = w2; w2 = xt;
    }

    conv_state[0u * C + c] = w0; // write the updated state back in place
    conv_state[1u * C + c] = w1;
    conv_state[2u * C + c] = w2;
}

// 15b) chonk_ops_gdp_conv1d_silu_snap — identical to gdp_conv1d_silu, plus
//      saves post-step conv_state after each t = 0..T-2 into snaps[t, 3, C]
//      for zero-replay MTP verification rollback.
kernel void chonk_ops_gdp_conv1d_silu_snap(
        device const float   *q          [[buffer(0)]],
        device const float   *k          [[buffer(1)]],
        device const float   *v          [[buffer(2)]],
        device float         *conv_state [[buffer(3)]],
        device const float   *conv_w     [[buffer(4)]],
        device float         *out_mixed  [[buffer(5)]],
        device float         *snaps      [[buffer(6)]], // [T-1, 3, C]
        constant chonk_args_gdp &args    [[buffer(7)]],
        uint gid [[thread_position_in_grid]]) {
    const uint T = args.T, H = args.H, D = args.D, V = args.V, R = args.R;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint vsize = H * V * R;
    const uint C     = qsize + ksize + vsize;
    const uint c = gid;
    if (c >= C) return;

    float w0 = conv_state[0u * C + c];
    float w1 = conv_state[1u * C + c];
    float w2 = conv_state[2u * C + c];
    const float cw0 = conv_w[c * 4u + 0u];
    const float cw1 = conv_w[c * 4u + 1u];
    const float cw2 = conv_w[c * 4u + 2u];
    const float cw3 = conv_w[c * 4u + 3u];

    for (uint t = 0; t < T; t++) {
        float xt;
        if (c < qsize)              xt = q[uint64_t(t) * qsize + c];
        else if (c < qsize + ksize) xt = k[uint64_t(t) * ksize + (c - qsize)];
        else                        xt = v[uint64_t(t) * vsize + (c - qsize - ksize)];

        float acc = cw0 * w0;
        acc = fma(cw1, w1, acc);
        acc = fma(cw2, w2, acc);
        acc = fma(cw3, xt, acc);

        out_mixed[uint64_t(t) * C + c] = chonk_silu(acc);

        w0 = w1; w1 = w2; w2 = xt;
        if (t + 1u < T) {
            device float *dst = snaps + uint64_t(t) * 3u * C;
            dst[0u * C + c] = w0;
            dst[1u * C + c] = w1;
            dst[2u * C + c] = w2;
        }
    }

    conv_state[0u * C + c] = w0;
    conv_state[1u * C + c] = w1;
    conv_state[2u * C + c] = w2;
}

// ---------------------------------------------------------------------------
// 16) chonk_ops_gdp_step — one threadgroup per head h, stepping t = 0..T-1
//     over FP32 state [H, V, D] (updated in place). Per token:
//       q   = L2_norm(mixed[t, h*D .. +D], 1e-6)
//       g   = softplus(alpha_raw[t,h] + ssm_dt_b[h]) * ssm_a[h]
//       for r = 0..R-1:
//         k    = L2_norm(mixed[t, H*D+(r*H+h)*D .. +D], 1e-6)
//         v    = mixed[t, H*D*(1+R)+(r*H+h)*V .. +V]
//         beta = sigmoid(beta_raw[t, r*H+h])
//         r==0:   S *= exp(g)
//         pred[j] = sum_i S[j,i]*k[i];  delta[j] = (v[j]-pred[j])*beta
//         S[j,i] += delta[j]*k[i]
//         r==R-1: y[j] = (sum_i S[j,i]*q[i]) * (1/sqrt(D))
//       y[j] *= silu(gate_raw[t, h*V+j]); per-head RMSNorm(rms_eps) over j;
//       out[t, h*V+j] = y_norm[j] * ssm_norm[h*V+j].
//     Row j of S is owned exclusively by thread j (V <= 128), so the state
//     updates need no barriers; only the L2/RMS reductions do. Each reduction
//     broadcasts through a dedicated slot: qscale_tg persists across the
//     r-loop, bcast_kscale is re-read into a register right after its barrier
//     before the next r overwrites it, bcast_rms is final. partial[4] is
//     shared: only tid 0 reads it and only lane-0s write it, separated by the
//     B2 barrier of the prior reduction. Grid (H, 1, 1), TG (128, 1, 1).
// ---------------------------------------------------------------------------

// 16) chonk_ops_gdp_step — register-resident 1-simdgroup-per-row GDP recurrence!
//     Grid (ceil(V/4), H, 1), TG (128, 1, 1): 4 rows per TG, 256 TGs saturating
//     M5 Pro GPU. Holds S[h, j, 0..127] in 1 float4 register/lane across ALL T
//     tokens (ZERO per-token DRAM reads/writes of S, ZERO TG barriers!).
//     Followed immediately by chonk_ops_gdp_post_norm for per-head RMSNorm.
kernel void chonk_ops_gdp_step(
        device const float   *mixed     [[buffer(0)]], // [T, C]
        device const float   *alpha_raw [[buffer(1)]], // [T, H]
        device const float   *beta_raw  [[buffer(2)]], // [T, R*H]
        device const float   *gate_raw  [[buffer(3)]], // [T, H*V]
        device const float   *ssm_a     [[buffer(4)]], // [H]
        device const float   *ssm_dt_b  [[buffer(5)]], // [H]
        device const float   *ssm_norm  [[buffer(6)]], // [H*V] (unused here; used in post_norm)
        device float         *state     [[buffer(7)]], // [H, V, D] in/out
        device float         *out       [[buffer(8)]], // [T, H*V]
        constant chonk_args_gdp &args   [[buffer(9)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    (void)ssm_norm;
    const uint T = args.T, H = args.H, D = args.D, V = args.V, R = args.R;
    const uint j = tgid.x * 4u + sg;
    const uint h = tgid.y;
    if (j >= V || h >= H) return;

    const uint lane  = tid & 31u;
    const uint d0    = lane * 4u;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint voff  = qsize + ksize;
    const uint C     = voff + H * V * R;
    const float inv_sqrt_D = 1.0f / sqrt((float)D);
    const float a_h  = ssm_a[h];
    const float dt_h = ssm_dt_b[h];

    device float *Sj = state + (uint64_t(h) * V + j) * D;
    float4 s = (d0 < D) ? *(device float4 *)(Sj + d0) : float4(0.0f);

    for (uint t = 0u; t < T; t++) {
        device const float *qr = mixed + uint64_t(t) * C + h * D;
        float4 qv = (d0 < D) ? *(device const float4 *)(qr + d0) : float4(0.0f);
        const float qsc = chonk_l2_scale(simd_sum(dot(qv, qv)), 1e-6f);
        qv *= qsc;

        const float g = chonk_softplus(alpha_raw[uint64_t(t) * H + h] + dt_h) * a_h;
        s *= exp(g);

        for (uint r = 0u; r < R; r++) {
            device const float *kr = mixed + uint64_t(t) * C + qsize + (r * H + h) * D;
            device const float *vr = mixed + uint64_t(t) * C + voff  + (r * H + h) * V;
            float4 kv = (d0 < D) ? *(device const float4 *)(kr + d0) : float4(0.0f);
            const float ksc = chonk_l2_scale(simd_sum(dot(kv, kv)), 1e-6f);
            kv *= ksc;
            const float beta  = chonk_sigmoid(beta_raw[uint64_t(t) * (H * R) + r * H + h]);
            const float pred  = simd_sum(dot(s, kv));
            const float delta = (vr[j] - pred) * beta;
            s = fma(float4(delta), kv, s);
        }

        const float y_val = simd_sum(dot(s, qv)) * inv_sqrt_D;
        if (lane == 0u) {
            const uint64_t oidx = uint64_t(t) * (H * V) + h * V + j;
            out[oidx] = y_val * chonk_silu(gate_raw[oidx]);
        }
    }

    if (d0 < D) *(device float4 *)(Sj + d0) = s;
}

// 16a-quad) chonk_ops_gdp_step_quad — Prefill 4-row-per-simdgroup GDP recurrence
//           (T >= 16, V%4==0, D%4==0). Holds 4 state rows (s0..s3, 16 FP32 regs/lane)
//           cutting q/k DRAM reads and exp/rsqrt/sigmoid compute by 4x!
//           Grid (ceil(V/16), H, 1), TG (128, 1, 1).
kernel void chonk_ops_gdp_step_quad(
        device const float   *mixed     [[buffer(0)]],
        device const float   *alpha_raw [[buffer(1)]],
        device const float   *beta_raw  [[buffer(2)]],
        device const float   *gate_raw  [[buffer(3)]],
        device const float   *ssm_a     [[buffer(4)]],
        device const float   *ssm_dt_b  [[buffer(5)]],
        device const float   *ssm_norm  [[buffer(6)]],
        device float         *state     [[buffer(7)]],
        device float         *out       [[buffer(8)]],
        constant chonk_args_gdp &args   [[buffer(9)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    (void)ssm_norm;
    const uint T = args.T, H = args.H, D = args.D, V = args.V, R = args.R;
    const uint j = (tgid.x * 4u + sg) * 4u;
    const uint h = tgid.y;
    if (j >= V || h >= H) return;

    const uint lane  = tid & 31u;
    const uint d0    = lane * 4u;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint voff  = qsize + ksize;
    const uint C     = voff + H * V * R;
    const float inv_sqrt_D = 1.0f / sqrt((float)D);
    const float a_h  = ssm_a[h];
    const float dt_h = ssm_dt_b[h];

    device float *Sj0 = state + (uint64_t(h) * V + j) * D;
    device float *Sj1 = Sj0 + D;
    device float *Sj2 = Sj0 + 2u * D;
    device float *Sj3 = Sj0 + 3u * D;
    float4 s0 = (d0 < D) ? *(device float4 *)(Sj0 + d0) : float4(0.0f);
    float4 s1 = (d0 < D) ? *(device float4 *)(Sj1 + d0) : float4(0.0f);
    float4 s2 = (d0 < D) ? *(device float4 *)(Sj2 + d0) : float4(0.0f);
    float4 s3 = (d0 < D) ? *(device float4 *)(Sj3 + d0) : float4(0.0f);

    for (uint t = 0u; t < T; t++) {
        device const float *qr = mixed + uint64_t(t) * C + h * D;
        float4 qv = (d0 < D) ? *(device const float4 *)(qr + d0) : float4(0.0f);
        const float qsc = chonk_l2_scale(simd_sum(dot(qv, qv)), 1e-6f);
        qv *= qsc;

        const float eg = exp(chonk_softplus(alpha_raw[uint64_t(t) * H + h] + dt_h) * a_h);
        s0 *= eg; s1 *= eg; s2 *= eg; s3 *= eg;

        for (uint r = 0u; r < R; r++) {
            device const float *kr = mixed + uint64_t(t) * C + qsize + (r * H + h) * D;
            device const float *vr = mixed + uint64_t(t) * C + voff  + (r * H + h) * V;
            float4 kv = (d0 < D) ? *(device const float4 *)(kr + d0) : float4(0.0f);
            const float ksc = chonk_l2_scale(simd_sum(dot(kv, kv)), 1e-6f);
            kv *= ksc;
            const float beta = chonk_sigmoid(beta_raw[uint64_t(t) * (H * R) + r * H + h]);
            const float dlt0 = (vr[j + 0u] - simd_sum(dot(s0, kv))) * beta;
            const float dlt1 = (vr[j + 1u] - simd_sum(dot(s1, kv))) * beta;
            const float dlt2 = (vr[j + 2u] - simd_sum(dot(s2, kv))) * beta;
            const float dlt3 = (vr[j + 3u] - simd_sum(dot(s3, kv))) * beta;
            s0 = fma(float4(dlt0), kv, s0);
            s1 = fma(float4(dlt1), kv, s1);
            s2 = fma(float4(dlt2), kv, s2);
            s3 = fma(float4(dlt3), kv, s3);
        }

        const float y0 = simd_sum(dot(s0, qv)) * inv_sqrt_D;
        const float y1 = simd_sum(dot(s1, qv)) * inv_sqrt_D;
        const float y2 = simd_sum(dot(s2, qv)) * inv_sqrt_D;
        const float y3 = simd_sum(dot(s3, qv)) * inv_sqrt_D;
        if (lane == 0u) {
            const uint64_t oidx = uint64_t(t) * (H * V) + h * V + j;
            out[oidx + 0u] = y0 * chonk_silu(gate_raw[oidx + 0u]);
            out[oidx + 1u] = y1 * chonk_silu(gate_raw[oidx + 1u]);
            out[oidx + 2u] = y2 * chonk_silu(gate_raw[oidx + 2u]);
            out[oidx + 3u] = y3 * chonk_silu(gate_raw[oidx + 3u]);
        }
    }
    if (d0 < D) {
        *(device float4 *)(Sj0 + d0) = s0;
        *(device float4 *)(Sj1 + d0) = s1;
        *(device float4 *)(Sj2 + d0) = s2;
        *(device float4 *)(Sj3 + d0) = s3;
    }
}

// 16b) chonk_ops_gdp_step_snap — identical register-resident recurrence + saves
//      post-step FP32 state S[H, V, D] after each t = 0..T-2 into snaps[t].
kernel void chonk_ops_gdp_step_snap(
        device const float   *mixed     [[buffer(0)]],
        device const float   *alpha_raw [[buffer(1)]],
        device const float   *beta_raw  [[buffer(2)]],
        device const float   *gate_raw  [[buffer(3)]],
        device const float   *ssm_a     [[buffer(4)]],
        device const float   *ssm_dt_b  [[buffer(5)]],
        device const float   *ssm_norm  [[buffer(6)]],
        device float         *state     [[buffer(7)]],
        device float         *out       [[buffer(8)]],
        device float         *snaps     [[buffer(9)]], // [T-1, H, V, D]
        constant chonk_args_gdp &args   [[buffer(10)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    (void)ssm_norm;
    const uint T = args.T, H = args.H, D = args.D, V = args.V, R = args.R;
    const uint j = tgid.x * 4u + sg;
    const uint h = tgid.y;
    if (j >= V || h >= H) return;

    const uint lane  = tid & 31u;
    const uint d0    = lane * 4u;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint voff  = qsize + ksize;
    const uint C     = voff + H * V * R;
    const float inv_sqrt_D = 1.0f / sqrt((float)D);
    const float a_h  = ssm_a[h];
    const float dt_h = ssm_dt_b[h];

    device float *Sj = state + (uint64_t(h) * V + j) * D;
    float4 s = (d0 < D) ? *(device float4 *)(Sj + d0) : float4(0.0f);

    for (uint t = 0u; t < T; t++) {
        device const float *qr = mixed + uint64_t(t) * C + h * D;
        float4 qv = (d0 < D) ? *(device const float4 *)(qr + d0) : float4(0.0f);
        const float qsc = chonk_l2_scale(simd_sum(dot(qv, qv)), 1e-6f);
        qv *= qsc;

        const float g = chonk_softplus(alpha_raw[uint64_t(t) * H + h] + dt_h) * a_h;
        s *= exp(g);

        for (uint r = 0u; r < R; r++) {
            device const float *kr = mixed + uint64_t(t) * C + qsize + (r * H + h) * D;
            device const float *vr = mixed + uint64_t(t) * C + voff  + (r * H + h) * V;
            float4 kv = (d0 < D) ? *(device const float4 *)(kr + d0) : float4(0.0f);
            const float ksc = chonk_l2_scale(simd_sum(dot(kv, kv)), 1e-6f);
            kv *= ksc;
            const float beta  = chonk_sigmoid(beta_raw[uint64_t(t) * (H * R) + r * H + h]);
            const float pred  = simd_sum(dot(s, kv));
            const float delta = (vr[j] - pred) * beta;
            s = fma(float4(delta), kv, s);
        }

        const float y_val = simd_sum(dot(s, qv)) * inv_sqrt_D;
        if (lane == 0u) {
            const uint64_t oidx = uint64_t(t) * (H * V) + h * V + j;
            out[oidx] = y_val * chonk_silu(gate_raw[oidx]);
        }
        if (t + 1u < T && d0 < D) {
            device float *dst = snaps + ((uint64_t(t) * H + h) * V + j) * D;
            *(device float4 *)(dst + d0) = s;
        }
    }

    if (d0 < D) *(device float4 *)(Sj + d0) = s;
}

// 16c) chonk_ops_gdp_post_norm — per-head RMSNorm over V on out[T, H*V].
//      Grid (H, T, 1), TG (128, 1, 1).
kernel void chonk_ops_gdp_post_norm(
        device float            *out      [[buffer(0)]], // [T, H*V] in-place
        device const float      *ssm_norm [[buffer(1)]], // [H*V]
        constant chonk_args_gdp &args     [[buffer(2)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    const uint H = args.H, V = args.V;
    if (h >= H || t >= args.T) return;

    const uint64_t oidx = uint64_t(t) * (H * V) + h * V + tid;
    const float yval = (tid < V) ? out[oidx] : 0.0f;
    float val = simd_sum(yval * yval);

    threadgroup float partial[4];
    threadgroup float bcast_rms;
    if ((tid & 31u) == 0u) partial[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = partial[0] + partial[1] + partial[2] + partial[3];
        bcast_rms = rsqrt(tot / (float)V + args.rms_eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < V) {
        out[oidx] = (yval * bcast_rms) * ssm_norm[h * V + tid];
    }
}

// ---------------------------------------------------------------------------
// 17) chonk_ops_kv_store_q8 — quantize k[T, D_kv], v[T, D_kv], k_idx[T, D_idx]
//     into Q8_0 blocks at cache rows pos0..pos0+T-1.
// ---------------------------------------------------------------------------

static inline void quant_block_q8_0(device const float *src,
                                    device chonk_block_q8_0 *dst) {
    float amax = 0.0f;
    for (uint i = 0; i < 32u; i++) amax = max(amax, fabs(src[i]));
    const half d_h = half(amax / 127.0f);
    const float d  = float(d_h);
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    dst->d = as_type<uint16_t>(d_h);
    for (uint i = 0; i < 32u; i++) {
        int q = (int)rint(src[i] * id);
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        dst->qs[i] = (int8_t)q;
    }
}

kernel void chonk_ops_kv_store_q8(
        device const float            *k         [[buffer(0)]],
        device const float            *v         [[buffer(1)]],
        device const float            *k_idx     [[buffer(2)]],
        device chonk_block_q8_0       *kv_k_q8   [[buffer(3)]],
        device chonk_block_q8_0       *kv_v_q8   [[buffer(4)]],
        device chonk_block_q8_0       *kv_idx_q8 [[buffer(5)]],
        constant chonk_args_kv_store  &args      [[buffer(6)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.y;
    const uint b = gid.x;
    const uint nb_kv  = args.D_kv / 32u;
    const uint nb_idx = args.D_idx / 32u;
    const uint pos = args.pos0 + t;
    if (b < nb_kv) {
        quant_block_q8_0(k + uint64_t(t) * args.D_kv + b * 32u,
                         kv_k_q8 + uint64_t(pos) * nb_kv + b);
    } else if (b < 2u * nb_kv) {
        const uint bi = b - nb_kv;
        quant_block_q8_0(v + uint64_t(t) * args.D_kv + bi * 32u,
                         kv_v_q8 + uint64_t(pos) * nb_kv + bi);
    } else if (b < 2u * nb_kv + nb_idx) {
        const uint bi = b - 2u * nb_kv;
        quant_block_q8_0(k_idx + uint64_t(t) * args.D_idx + bi * 32u,
                         kv_idx_q8 + uint64_t(pos) * nb_idx + bi);
    }
}

// ---------------------------------------------------------------------------
// 18) chonk_ops_indexer_score + chonk_ops_indexer_topk
//     score(t, ik) = sum_h max(dot(q[t,h], k_idx[ik]), 0) * (w[t,h] * w_scale)
//     for ik <= pos0+t, else -INFINITY. Top-k uses exact order-preserving
//     uint32 bitwise threshold search + deterministic ordered compaction
//     (lowest ik wins ties, zero atomics).
// ---------------------------------------------------------------------------

kernel void chonk_ops_indexer_score(
        device const float            *q_idx    [[buffer(0)]], // [T, H_idx, D_idx]
        device const chonk_block_q8_0 *k_idx_q8 [[buffer(1)]], // [n_kv, D_idx/32]
        device const float            *w_idx    [[buffer(2)]], // [T, H_idx]
        device float                  *scores   [[buffer(3)]], // [T, n_kv]
        constant chonk_args_indexer   &args     [[buffer(4)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint t  = gid.y;
    const uint ik = gid.x;
    if (ik >= args.n_kv) return;
    if (ik > args.pos0 + t) {
        scores[uint64_t(t) * args.n_kv + ik] = -INFINITY;
        return;
    }
    const uint nb = args.D_idx / 32u;
    device const chonk_block_q8_0 *krow = k_idx_q8 + uint64_t(ik) * nb;
    float total = 0.0f;
    for (uint h = 0; h < args.H_idx; h++) {
        device const float *qrow =
            q_idx + (uint64_t(t) * args.H_idx + h) * args.D_idx;
        float dot = 0.0f;
        for (uint b = 0; b < nb; b++) {
            const float d = float(as_type<half>(krow[b].d));
            float bsum = 0.0f;
            for (uint j = 0; j < 32u; j++) {
                bsum = fma(qrow[b * 32u + j], (float)krow[b].qs[j], bsum);
            }
            dot = fma(bsum, d, dot);
        }
        const float w = w_idx[uint64_t(t) * args.H_idx + h] * args.w_scale;
        total = fma(max(dot, 0.0f), w, total);
    }
    scores[uint64_t(t) * args.n_kv + ik] = total;
}

static inline uint32_t float_to_ord_u32(float x) {
    uint32_t u = as_type<uint32_t>(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void chonk_ops_indexer_topk(
        device const float          *scores   [[buffer(0)]], // [T, n_kv]
        device int                  *out_topk [[buffer(1)]], // [T, topk]
        constant chonk_args_indexer &args     [[buffer(2)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    const uint t = tgid;
    const uint valid_n = min(args.pos0 + t + 1u, args.n_kv);
    const uint K = args.topk;
    device const float *srow = scores + uint64_t(t) * args.n_kv;
    device int *orow = out_topk + uint64_t(t) * K;

    if (valid_n <= K) {
        for (uint i = tid; i < K; i += 128u) {
            orow[i] = (i < valid_n) ? (int)i : -1;
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint32_t partial[4];
    threadgroup uint32_t bcast_cnt;
    threadgroup uint32_t bcast_thresh;
    threadgroup uint32_t bcast_rem;
    threadgroup uint32_t sg_base[4];
    threadgroup uint32_t bcast_write_off;

    // 4-pass 8-bit radix histogram search (8.25x fewer DRAM passes than 32-bit,
    // 100% bit-exact threshold & tie count!).
    uint32_t thresh = 0u;
    uint32_t prefix_mask = 0u;
    uint32_t rem = K;

    for (uint pass = 0u; pass < 4u; pass++) {
        const uint shift = 24u - pass * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&hist[tid + 128u], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ik = tid; ik < valid_n; ik += 128u) {
            uint32_t ord = float_to_ord_u32(srow[ik]);
            if ((ord & prefix_mask) == thresh) {
                uint32_t bkt = (ord >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bkt], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            uint32_t above = 0u;
            for (int b = 255; b >= 0; b--) {
                uint32_t c = atomic_load_explicit(&hist[b], memory_order_relaxed);
                if (acc + c >= rem) {
                    chosen = (uint32_t)b;
                    above = acc;
                    break;
                }
                acc += c;
            }
            bcast_thresh = thresh | (chosen << shift);
            bcast_rem = rem - above;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        thresh = bcast_thresh;
        rem = bcast_rem;
        prefix_mask |= (0xFFu << shift);
    }

    // After all 4 bytes, `rem` is the EXACT number of equal-to-thresh elements
    // needed (K - gt_cnt), saving an entire extra pass over srow!
    const uint32_t eq_budget = rem;

    // Deterministic ordered compaction (chunked across valid_n by 128)
    uint32_t out_pos = 0u;
    uint32_t eq_used = 0u;
    for (uint base = 0u; base < valid_n; base += 128u) {
        const uint ik = base + tid;
        bool take_gt = false;
        bool take_eq = false;
        if (ik < valid_n) {
            uint32_t kord = float_to_ord_u32(srow[ik]);
            take_gt = (kord > thresh);
            take_eq = (kord == thresh);
        }
        // Prefix sum for eq first so lowest ik wins ties deterministically
        uint32_t eq_u = take_eq ? 1u : 0u;
        uint32_t eq_ex = simd_prefix_exclusive_sum(eq_u);
        uint32_t eq_tot = simd_sum(eq_u);
        if ((tid & 31u) == 0u) partial[sg] = eq_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            sg_base[0] = 0u;
            sg_base[1] = partial[0];
            sg_base[2] = partial[0] + partial[1];
            sg_base[3] = partial[0] + partial[1] + partial[2];
            bcast_cnt  = sg_base[3] + partial[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint32_t eq_rank = eq_used + sg_base[sg] + eq_ex;
        bool take = take_gt || (take_eq && (eq_rank < eq_budget));
        eq_used += bcast_cnt;

        // Prefix sum for all taken indices in this 128-wide tile
        uint32_t tk_u = take ? 1u : 0u;
        uint32_t tk_ex = simd_prefix_exclusive_sum(tk_u);
        uint32_t tk_tot = simd_sum(tk_u);
        if ((tid & 31u) == 0u) partial[sg] = tk_tot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            sg_base[0] = 0u;
            sg_base[1] = partial[0];
            sg_base[2] = partial[0] + partial[1];
            sg_base[3] = partial[0] + partial[1] + partial[2];
            bcast_write_off = sg_base[3] + partial[3];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (take) {
            uint32_t dst_i = out_pos + sg_base[sg] + tk_ex;
            if (dst_i < K) orow[dst_i] = (int)ik;
        }
        out_pos += bcast_write_off;
    }
}

// ---------------------------------------------------------------------------
// 19) chonk_ops_mqa_attn — exact NoPE MQA (16 Q heads, 1 KV head, Q8_0 KV).
//     Grid (H_q, T, 1), TG (128, 1, 1). Supports D_kv <= 512 (4 dims/thread).
// ---------------------------------------------------------------------------

kernel void chonk_ops_mqa_attn(
        device const float            *q        [[buffer(0)]], // [T, H_q, D_kv]
        device const chonk_block_q8_0 *k_q8     [[buffer(1)]], // [n_kv, D_kv/32]
        device const chonk_block_q8_0 *v_q8     [[buffer(2)]], // [n_kv, D_kv/32]
        device const int              *topk_ids [[buffer(3)]], // [T, topk] (ignored if use_topk==0)
        device float                  *out      [[buffer(4)]], // [T, H_q, D_kv]
        constant chonk_args_mqa       &args     [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= args.H_q || t >= args.T) return;

    const uint lane = tid & 31u;
    const uint D = args.D_kv;
    const uint nb = D / 32u;
    const uint max_pos = min(args.pos0 + t, args.n_kv - 1u);
    const uint n_steps = args.use_topk ? args.topk : (max_pos + 1u);
    device const int *trow = topk_ids + uint64_t(t) * args.topk;
    device const float *qrow = q + (uint64_t(t) * args.H_q + h) * D;
    device float *orow = out + (uint64_t(t) * args.H_q + h) * D;

    if (D == 256u) {
        threadgroup float  s_m[4];
        threadgroup float  s_l[4];
        threadgroup float4 s_o0[4][32];
        threadgroup float4 s_o1[4][32];

        const uint b0 = lane >> 3;
        const uint b1 = b0 + 4u;
        const uint g  = lane & 7u;
        const uint off0 = lane * 4u;
        const uint off1 = off0 + 128u;
        const float4 q0 = *(device const float4 *)(qrow + off0);
        const float4 q1 = *(device const float4 *)(qrow + off1);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        for (uint step = sg; step < n_steps; step += 4u) {
            int ik_i = args.use_topk ? trow[step] : (int)step;
            if (ik_i < 0 || (uint)ik_i > max_pos) continue;
            const uint ik = (uint)ik_i;

            device const chonk_block_q8_0 *krow = k_q8 + uint64_t(ik) * nb;
            device const chonk_block_q8_0 *vrow = v_q8 + uint64_t(ik) * nb;

            const float kd0 = float(as_type<half>(krow[b0].d));
            const float kd1 = float(as_type<half>(krow[b1].d));
            const packed_char4 kq0 = ((device const packed_char4 *)krow[b0].qs)[g];
            const packed_char4 kq1 = ((device const packed_char4 *)krow[b1].qs)[g];
            const float p = dot(q0, float4((float)kq0.x, (float)kq0.y, (float)kq0.z, (float)kq0.w)) * kd0
                          + dot(q1, float4((float)kq1.x, (float)kq1.y, (float)kq1.z, (float)kq1.w)) * kd1;
            const float score = simd_sum(p) * args.scale;

            const float m_new = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            const float beta  = exp(score - m_new);
            l = fma(l, alpha, beta);
            m = m_new;

            const float vd0 = float(as_type<half>(vrow[b0].d)) * beta;
            const float vd1 = float(as_type<half>(vrow[b1].d)) * beta;
            const packed_char4 vq0 = ((device const packed_char4 *)vrow[b0].qs)[g];
            const packed_char4 vq1 = ((device const packed_char4 *)vrow[b1].qs)[g];
            o0 = fma(o0, alpha, float4((float)vq0.x, (float)vq0.y, (float)vq0.z, (float)vq0.w) * vd0);
            o1 = fma(o1, alpha, float4((float)vq1.x, (float)vq1.y, (float)vq1.z, (float)vq1.w) * vd1);
        }

        if (lane == 0u) { s_m[sg] = m; s_l[sg] = l; }
        s_o0[sg][lane] = o0;
        s_o1[sg][lane] = o1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float m_all = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
            const float w0 = (s_m[0] == -INFINITY) ? 0.0f : exp(s_m[0] - m_all);
            const float w1 = (s_m[1] == -INFINITY) ? 0.0f : exp(s_m[1] - m_all);
            const float w2 = (s_m[2] == -INFINITY) ? 0.0f : exp(s_m[2] - m_all);
            const float w3 = (s_m[3] == -INFINITY) ? 0.0f : exp(s_m[3] - m_all);
            const float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            float4 out0 = s_o0[0][lane] * w0 + s_o0[1][lane] * w1 + s_o0[2][lane] * w2 + s_o0[3][lane] * w3;
            float4 out1 = s_o1[0][lane] * w0 + s_o1[1][lane] * w1 + s_o1[2][lane] * w2 + s_o1[3][lane] * w3;
            *(device float4 *)(orow + off0) = out0 * inv_l;
            *(device float4 *)(orow + off1) = out1 * inv_l;
        }
        return;
    }

    if (sg != 0u) return;

    float m = -INFINITY;
    float l = 0.0f;
    float oreg[16];
    const uint nreg = (D + 31u) / 32u;
    for (uint ri = 0u; ri < nreg; ri++) oreg[ri] = 0.0f;
    for (uint step = 0u; step < n_steps; step++) {
        int ik_i = args.use_topk ? trow[step] : (int)step;
        if (ik_i < 0 || (uint)ik_i > max_pos) continue;
        const uint ik = (uint)ik_i;
        device const chonk_block_q8_0 *krow = k_q8 + uint64_t(ik) * nb;
        device const chonk_block_q8_0 *vrow = v_q8 + uint64_t(ik) * nb;
        float p = 0.0f;
        for (uint ri = 0u; ri < nreg; ri++) {
            uint d = ri * 32u + lane;
            if (d < D) {
                const uint b = d >> 5;
                p = fma(qrow[d], (float)krow[b].qs[d & 31u] * float(as_type<half>(krow[b].d)), p);
            }
        }
        const float score = simd_sum(p) * args.scale;
        const float m_new = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        const float beta  = exp(score - m_new);
        l = fma(l, alpha, beta);
        m = m_new;
        for (uint ri = 0u; ri < nreg; ri++) {
            uint d = ri * 32u + lane;
            if (d < D) {
                const uint b = d >> 5;
                float vv = (float)vrow[b].qs[d & 31u] * float(as_type<half>(vrow[b].d));
                oreg[ri] = fma(oreg[ri], alpha, beta * vv);
            }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint ri = 0u; ri < nreg; ri++) {
        uint d = ri * 32u + lane;
        if (d < D) orow[d] = oreg[ri] * inv_l;
    }
}

// ===========================================================================
// Step 3 Wave 3B: Grouped Prefill MXFP4 MoE + Paged Lazy-Slab KV Kernels
// ===========================================================================

struct chonk_args_moe_grp {
    uint32_t k, D_lat, D_ff;
    float    relu_clamp;
};
static_assert(sizeof(chonk_args_moe_grp) == 16, "chonk_args_moe_grp == 16 B");

struct chonk_args_moe_red {
    uint32_t T, k, D_lat, _pad;
};
static_assert(sizeof(chonk_args_moe_red) == 16, "chonk_args_moe_red == 16 B");

struct chonk_args_kv_paged {
    uint64_t k_layer_off;
    uint64_t v_layer_off;
    uint64_t idx_layer_off;
    uint32_t pos0, T, D_kv, D_idx;
};
static_assert(sizeof(chonk_args_kv_paged) == 40, "chonk_args_kv_paged == 40 B");

struct chonk_args_idx_paged {
    uint64_t idx_layer_off;
    uint32_t pos0, T, n_kv, H_idx, D_idx, topk;
    float    w_scale;
    uint32_t _pad;
};
static_assert(sizeof(chonk_args_idx_paged) == 40, "chonk_args_idx_paged == 40 B");

struct chonk_args_mqa_paged {
    uint64_t k_layer_off;
    uint64_t v_layer_off;
    uint32_t pos0, T, n_kv, H_q, D_kv, topk, use_topk;
    float    scale;
};
static_assert(sizeof(chonk_args_mqa_paged) == 48, "chonk_args_mqa_paged == 48 B");

template <uint NB>
static inline void moe_up_grp_chunk(
        device const float             *x_lat,
        device const chonk_block_mxfp4 *wrow,
        device const uint32_t          *grp_pairs,
        device float                   *out_mid,
        constant chonk_args_moe_grp    &args,
        uint start, uint off, uint f, uint lane) {
    const uint nblk = args.D_lat / 32u;
    uint32_t ts[NB], js[NB];
    float acc[NB];
    #pragma unroll
    for (uint c = 0u; c < NB; c++) {
        uint32_t p = grp_pairs[start + off + c];
        ts[c] = p >> 4;
        js[c] = p & 15u;
        acc[c] = 0.0f;
    }
    for (uint b = lane; b < nblk; b += 32u) {
        const float d = chonk_e8m0_to_f32_half(wrow[b].e);
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)wrow[b].qs;
        float bsum[NB];
        #pragma unroll
        for (uint c = 0u; c < NB; c++) bsum[c] = 0.0f;
        for (uint g = 0u; g < 4u; g++) {
            const packed_uchar4 qv = q4[g];
            const float l0 = (float)kvalues_fp4[qv.x & 0x0Fu];
            const float h0 = (float)kvalues_fp4[qv.x >> 4];
            const float l1 = (float)kvalues_fp4[qv.y & 0x0Fu];
            const float h1 = (float)kvalues_fp4[qv.y >> 4];
            const float l2 = (float)kvalues_fp4[qv.z & 0x0Fu];
            const float h2 = (float)kvalues_fp4[qv.z >> 4];
            const float l3 = (float)kvalues_fp4[qv.w & 0x0Fu];
            const float h3 = (float)kvalues_fp4[qv.w >> 4];
            #pragma unroll
            for (uint c = 0u; c < NB; c++) {
                device const float4 *xb4 = (device const float4 *)(x_lat + uint64_t(ts[c]) * args.D_lat + b * 32u);
                const float4 xlo = xb4[g];
                const float4 xhi = xb4[g + 4u];
                bsum[c] = fma(xlo.x, l0, bsum[c]);
                bsum[c] = fma(xhi.x, h0, bsum[c]);
                bsum[c] = fma(xlo.y, l1, bsum[c]);
                bsum[c] = fma(xhi.y, h1, bsum[c]);
                bsum[c] = fma(xlo.z, l2, bsum[c]);
                bsum[c] = fma(xhi.z, h2, bsum[c]);
                bsum[c] = fma(xlo.w, l3, bsum[c]);
                bsum[c] = fma(xhi.w, h3, bsum[c]);
            }
        }
        #pragma unroll
        for (uint c = 0u; c < NB; c++) {
            acc[c] = fma(bsum[c], d, acc[c]);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < NB; c++) {
        float s = simd_sum(acc[c]);
        if (lane == 0u) {
            out_mid[(uint64_t(ts[c]) * args.k + js[c]) * args.D_ff + f] =
                chonk_relu_sqr_clamp_val(s, args.relu_clamp);
        }
    }
}

template <uint NB>
static inline void moe_up_grp_nr2_chunk(
        device const float             *x_lat,
        device const chonk_block_mxfp4 *wrow0,
        device const chonk_block_mxfp4 *wrow1,
        bool has_f1,
        device const uint32_t          *grp_pairs,
        device float                   *out_mid,
        constant chonk_args_moe_grp    &args,
        uint start, uint off, uint f0, uint lane) {
    #pragma clang fp contract(off)
    const uint nblk = args.D_lat / 32u;
    uint32_t ts[NB], js[NB];
    float acc0[NB], acc1[NB];
    #pragma unroll
    for (uint c = 0u; c < NB; c++) {
        uint32_t p = grp_pairs[start + off + c];
        ts[c] = p >> 4;
        js[c] = p & 15u;
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }
    for (uint b = lane; b < nblk; b += 32u) {
        const float d0 = chonk_e8m0_to_f32_half(wrow0[b].e);
        const float d1 = has_f1 ? chonk_e8m0_to_f32_half(wrow1[b].e) : 0.0f;
        device const packed_uchar4 *q4_0 = (device const packed_uchar4 *)wrow0[b].qs;
        device const packed_uchar4 *q4_1 = (device const packed_uchar4 *)wrow1[b].qs;
        float bsum0[NB], bsum1[NB];
        #pragma unroll
        for (uint c = 0u; c < NB; c++) { bsum0[c] = 0.0f; bsum1[c] = 0.0f; }
        for (uint g = 0u; g < 4u; g++) {
            const packed_uchar4 qv0 = q4_0[g];
            const float l00 = (float)kvalues_fp4[qv0.x & 0x0Fu];
            const float h00 = (float)kvalues_fp4[qv0.x >> 4];
            const float l01 = (float)kvalues_fp4[qv0.y & 0x0Fu];
            const float h01 = (float)kvalues_fp4[qv0.y >> 4];
            const float l02 = (float)kvalues_fp4[qv0.z & 0x0Fu];
            const float h02 = (float)kvalues_fp4[qv0.z >> 4];
            const float l03 = (float)kvalues_fp4[qv0.w & 0x0Fu];
            const float h03 = (float)kvalues_fp4[qv0.w >> 4];
            const packed_uchar4 qv1 = has_f1 ? q4_1[g] : qv0;
            const float l10 = (float)kvalues_fp4[qv1.x & 0x0Fu];
            const float h10 = (float)kvalues_fp4[qv1.x >> 4];
            const float l11 = (float)kvalues_fp4[qv1.y & 0x0Fu];
            const float h11 = (float)kvalues_fp4[qv1.y >> 4];
            const float l12 = (float)kvalues_fp4[qv1.z & 0x0Fu];
            const float h12 = (float)kvalues_fp4[qv1.z >> 4];
            const float l13 = (float)kvalues_fp4[qv1.w & 0x0Fu];
            const float h13 = (float)kvalues_fp4[qv1.w >> 4];
            #pragma unroll
            for (uint c = 0u; c < NB; c++) {
                device const float4 *xb4 = (device const float4 *)(x_lat + uint64_t(ts[c]) * args.D_lat + b * 32u);
                const float4 xlo = xb4[g];
                const float4 xhi = xb4[g + 4u];
                bsum0[c] = fma(xlo.x, l00, bsum0[c]);
                bsum0[c] = fma(xhi.x, h00, bsum0[c]);
                bsum0[c] = fma(xlo.y, l01, bsum0[c]);
                bsum0[c] = fma(xhi.y, h01, bsum0[c]);
                bsum0[c] = fma(xlo.z, l02, bsum0[c]);
                bsum0[c] = fma(xhi.z, h02, bsum0[c]);
                bsum0[c] = fma(xlo.w, l03, bsum0[c]);
                bsum0[c] = fma(xhi.w, h03, bsum0[c]);
                if (has_f1) {
                    bsum1[c] = fma(xlo.x, l10, bsum1[c]);
                    bsum1[c] = fma(xhi.x, h10, bsum1[c]);
                    bsum1[c] = fma(xlo.y, l11, bsum1[c]);
                    bsum1[c] = fma(xhi.y, h11, bsum1[c]);
                    bsum1[c] = fma(xlo.z, l12, bsum1[c]);
                    bsum1[c] = fma(xhi.z, h12, bsum1[c]);
                    bsum1[c] = fma(xlo.w, l13, bsum1[c]);
                    bsum1[c] = fma(xhi.w, h13, bsum1[c]);
                }
            }
        }
        #pragma unroll
        for (uint c = 0u; c < NB; c++) {
            acc0[c] = fma(bsum0[c], d0, acc0[c]);
            if (has_f1) acc1[c] = fma(bsum1[c], d1, acc1[c]);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < NB; c++) {
        float s0 = simd_sum(acc0[c]);
        float s1 = has_f1 ? simd_sum(acc1[c]) : 0.0f;
        if (lane == 0u) {
            const uint64_t base_out = (uint64_t(ts[c]) * args.k + js[c]) * args.D_ff;
            out_mid[base_out + f0] = chonk_relu_sqr_clamp_val(s0, args.relu_clamp);
            if (has_f1) {
                out_mid[base_out + f0 + 1u] = chonk_relu_sqr_clamp_val(s1, args.relu_clamp);
            }
        }
    }
}

// 20) chonk_ops_moe_mxfp4_up_grouped — NR=2 (2 rows/simdgroup, 8 rows/TG)
//     grouped MXFP4 up-projection (NB=1..2 per pass => 0 spills, 2x less x_lat!).
//     Grid (ceil(D_ff/8), n_active, 1), TG (128, 1, 1).
kernel void chonk_ops_moe_mxfp4_up_grouped(
        device const float          *x_lat     [[buffer(0)]],
        device const uint8_t        *pool      [[buffer(1)]],
        device const uint64_t       *offs      [[buffer(2)]],
        device const uint32_t       *grp_exp   [[buffer(3)]],
        device const uint32_t       *grp_start [[buffer(4)]],
        device const uint32_t       *grp_count [[buffer(5)]],
        device const uint32_t       *grp_pairs [[buffer(6)]], // (t << 4) | j
        device float                *out_mid   [[buffer(7)]], // [T, k, D_ff]
        constant chonk_args_moe_grp &args      [[buffer(8)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint f0 = (tgid.x * 4u + sg) * 2u;
    if (f0 >= args.D_ff) return;
    const uint f1 = f0 + 1u;
    const bool has_f1 = (f1 < args.D_ff);
    const uint a = tgid.y;
    const uint e = grp_exp[a];
    const uint64_t base = offs[e];
    if (base == ~uint64_t(0)) return;

    const uint start = grp_start[a];
    const uint count = grp_count[a];
    const uint lane  = tid & 31u;
    const uint nblk  = args.D_lat / 32u;
    const uint64_t row_bytes = uint64_t(nblk) * 17u;
    device const chonk_block_mxfp4 *wrow0 =
        (device const chonk_block_mxfp4 *)(pool + base + uint64_t(f0) * row_bytes);
    device const chonk_block_mxfp4 *wrow1 =
        has_f1 ? (device const chonk_block_mxfp4 *)(pool + base + uint64_t(f1) * row_bytes) : wrow0;

    for (uint off = 0u; off < count; off += 2u) {
        const uint nb = min(2u, count - off);
        if (nb == 1u) moe_up_grp_nr2_chunk<1u>(x_lat, wrow0, wrow1, has_f1, grp_pairs, out_mid, args, start, off, f0, lane);
        else          moe_up_grp_nr2_chunk<2u>(x_lat, wrow0, wrow1, has_f1, grp_pairs, out_mid, args, start, off, f0, lane);
    }
}

template <uint NB>
static inline void moe_down_grp_nr2_chunk(
        device const float             *mid,
        device const chonk_block_mxfp4 *wrow0,
        device const chonk_block_mxfp4 *wrow1,
        bool has_d1,
        device const uint32_t          *grp_pairs,
        device float                   *pair_lat,
        constant chonk_args_moe_grp    &args,
        uint start, uint off, uint d0, uint lane) {
    #pragma clang fp contract(off)
    const uint nblk = args.D_ff / 32u;
    uint32_t tjs[NB];
    float acc0[NB], acc1[NB];
    #pragma unroll
    for (uint c = 0u; c < NB; c++) {
        uint32_t p = grp_pairs[start + off + c];
        tjs[c] = (p >> 4) * args.k + (p & 15u);
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }
    for (uint b = lane; b < nblk; b += 32u) {
        const float sc0 = chonk_e8m0_to_f32_half(wrow0[b].e);
        const float sc1 = has_d1 ? chonk_e8m0_to_f32_half(wrow1[b].e) : 0.0f;
        device const packed_uchar4 *q4_0 = (device const packed_uchar4 *)wrow0[b].qs;
        device const packed_uchar4 *q4_1 = (device const packed_uchar4 *)wrow1[b].qs;
        float bsum0[NB], bsum1[NB];
        #pragma unroll
        for (uint c = 0u; c < NB; c++) { bsum0[c] = 0.0f; bsum1[c] = 0.0f; }
        for (uint g = 0u; g < 4u; g++) {
            const packed_uchar4 qv0 = q4_0[g];
            const float l00 = (float)kvalues_fp4[qv0.x & 0x0Fu];
            const float h00 = (float)kvalues_fp4[qv0.x >> 4];
            const float l01 = (float)kvalues_fp4[qv0.y & 0x0Fu];
            const float h01 = (float)kvalues_fp4[qv0.y >> 4];
            const float l02 = (float)kvalues_fp4[qv0.z & 0x0Fu];
            const float h02 = (float)kvalues_fp4[qv0.z >> 4];
            const float l03 = (float)kvalues_fp4[qv0.w & 0x0Fu];
            const float h03 = (float)kvalues_fp4[qv0.w >> 4];
            const packed_uchar4 qv1 = has_d1 ? q4_1[g] : qv0;
            const float l10 = (float)kvalues_fp4[qv1.x & 0x0Fu];
            const float h10 = (float)kvalues_fp4[qv1.x >> 4];
            const float l11 = (float)kvalues_fp4[qv1.y & 0x0Fu];
            const float h11 = (float)kvalues_fp4[qv1.y >> 4];
            const float l12 = (float)kvalues_fp4[qv1.z & 0x0Fu];
            const float h12 = (float)kvalues_fp4[qv1.z >> 4];
            const float l13 = (float)kvalues_fp4[qv1.w & 0x0Fu];
            const float h13 = (float)kvalues_fp4[qv1.w >> 4];
            #pragma unroll
            for (uint c = 0u; c < NB; c++) {
                device const float4 *mb4 = (device const float4 *)(mid + uint64_t(tjs[c]) * args.D_ff + b * 32u);
                const float4 mlo = mb4[g];
                const float4 mhi = mb4[g + 4u];
                bsum0[c] = fma(mlo.x, l00, bsum0[c]);
                bsum0[c] = fma(mhi.x, h00, bsum0[c]);
                bsum0[c] = fma(mlo.y, l01, bsum0[c]);
                bsum0[c] = fma(mhi.y, h01, bsum0[c]);
                bsum0[c] = fma(mlo.z, l02, bsum0[c]);
                bsum0[c] = fma(mhi.z, h02, bsum0[c]);
                bsum0[c] = fma(mlo.w, l03, bsum0[c]);
                bsum0[c] = fma(mhi.w, h03, bsum0[c]);
                if (has_d1) {
                    bsum1[c] = fma(mlo.x, l10, bsum1[c]);
                    bsum1[c] = fma(mhi.x, h10, bsum1[c]);
                    bsum1[c] = fma(mlo.y, l11, bsum1[c]);
                    bsum1[c] = fma(mhi.y, h11, bsum1[c]);
                    bsum1[c] = fma(mlo.z, l12, bsum1[c]);
                    bsum1[c] = fma(mhi.z, h12, bsum1[c]);
                    bsum1[c] = fma(mlo.w, l13, bsum1[c]);
                    bsum1[c] = fma(mhi.w, h13, bsum1[c]);
                }
            }
        }
        #pragma unroll
        for (uint c = 0u; c < NB; c++) {
            acc0[c] = fma(bsum0[c], sc0, acc0[c]);
            if (has_d1) acc1[c] = fma(bsum1[c], sc1, acc1[c]);
        }
    }
    #pragma unroll
    for (uint c = 0u; c < NB; c++) {
        float s0 = simd_sum(acc0[c]);
        float s1 = has_d1 ? simd_sum(acc1[c]) : 0.0f;
        if (lane == 0u) {
            pair_lat[uint64_t(tjs[c]) * args.D_lat + d0] = s0;
            if (has_d1) pair_lat[uint64_t(tjs[c]) * args.D_lat + d0 + 1u] = s1;
        }
    }
}

// 21) chonk_ops_moe_mxfp4_down_grouped — NR=2 (2 rows/simdgroup, 8 rows/TG)
//     grouped MXFP4 down-projection (NB=1..2 per pass => 0 spills, 2x less mid!).
//     Grid (ceil(D_lat/8), n_active, 1), TG (128, 1, 1).
kernel void chonk_ops_moe_mxfp4_down_grouped(
        device const float          *mid       [[buffer(0)]], // [T, k, D_ff]
        device const uint8_t        *pool      [[buffer(1)]],
        device const uint64_t       *offs      [[buffer(2)]],
        device const uint32_t       *grp_exp   [[buffer(3)]],
        device const uint32_t       *grp_start [[buffer(4)]],
        device const uint32_t       *grp_count [[buffer(5)]],
        device const uint32_t       *grp_pairs [[buffer(6)]], // (t << 4) | j
        device float                *pair_lat  [[buffer(7)]], // [T, k, D_lat]
        constant chonk_args_moe_grp &args      [[buffer(8)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint d0 = (tgid.x * 4u + sg) * 2u;
    if (d0 >= args.D_lat) return;
    const uint d1 = d0 + 1u;
    const bool has_d1 = (d1 < args.D_lat);
    const uint a = tgid.y;
    const uint e = grp_exp[a];
    const uint64_t base0 = offs[e];
    if (base0 == ~uint64_t(0)) return;
    const uint32_t up_bytes = as_type<uint32_t>(args.relu_clamp);
    const uint64_t base = base0 + uint64_t(up_bytes);

    const uint start = grp_start[a];
    const uint count = grp_count[a];
    const uint lane  = tid & 31u;
    const uint nblk  = args.D_ff / 32u;
    const uint64_t row_bytes = uint64_t(nblk) * 17u;
    device const chonk_block_mxfp4 *wrow0 =
        (device const chonk_block_mxfp4 *)(pool + base + uint64_t(d0) * row_bytes);
    device const chonk_block_mxfp4 *wrow1 =
        has_d1 ? (device const chonk_block_mxfp4 *)(pool + base + uint64_t(d1) * row_bytes) : wrow0;

    for (uint off = 0u; off < count; off += 2u) {
        const uint nb = min(2u, count - off);
        if (nb == 1u) moe_down_grp_nr2_chunk<1u>(mid, wrow0, wrow1, has_d1, grp_pairs, pair_lat, args, start, off, d0, lane);
        else          moe_down_grp_nr2_chunk<2u>(mid, wrow0, wrow1, has_d1, grp_pairs, pair_lat, args, start, off, d0, lane);
    }
}

// 21b) chonk_ops_moe_mxfp4_up_gemm — Double-buffered Metal 4 matmul2d Tensor Core
//      grouped MoE up-projection for prefill (T >= 16).
//      Tile BM=64, BN=64, BK=32 (4 SGs), 16 KiB union SRAM (sA[2]+sB[2] | sC),
//      1 barrier per K-step! Callers may split hot experts into BM=64 work-tiles.
//      Grid (ceil(D_ff/64), n_tiles, 1), TG (128, 1, 1).
kernel void chonk_ops_moe_mxfp4_up_gemm(
        device const float          *x_lat     [[buffer(0)]],
        device const uint8_t        *pool      [[buffer(1)]],
        device const uint64_t       *offs      [[buffer(2)]],
        device const uint32_t       *grp_exp   [[buffer(3)]],
        device const uint32_t       *grp_start [[buffer(4)]],
        device const uint32_t       *grp_count [[buffer(5)]],
        device const uint32_t       *grp_pairs [[buffer(6)]], // (t << 4) | j
        device float                *out_mid   [[buffer(7)]], // [T, k, D_ff]
        constant chonk_args_moe_grp &args      [[buffer(8)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint n0 = tgid.x * BN;
    const uint a  = tgid.y;
    if (n0 >= args.D_ff) return;

    const uint e = grp_exp[a];
    const uint64_t base = offs[e];
    if (base == ~uint64_t(0)) return;

    const uint start = grp_start[a];
    const uint count = grp_count[a];
    const uint nblk  = args.D_lat / 32u;
    device const uint8_t *wbase = pool + base;

    // 16 KiB aliased SRAM (< 24 KiB Apple10 cliff): sA[2]+sB[2] during K-loop, sC at epilogue
    union MoeTileSmem {
        struct {
            half sA[2][BM * BK]; // 2 x [64, 32] = 8 KiB
            half sB[2][BK * BN]; // 2 x [32, 64] = 8 KiB
        } ab;
        float sC[BM * BN];       // [64, 64] = 16 KiB
    };
    threadgroup MoeTileSmem smem;
    threadgroup uint32_t s_t[BM];
    threadgroup uint32_t s_tj[BM];

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, BK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, BK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mm;

    auto tA0 = tensor(smem.ab.sA[0], dextents<int32_t, 2>(int(BK), int(BM)), array<int, 2>({1, int(BK)}));
    auto tB0 = tensor(smem.ab.sB[0], dextents<int32_t, 2>(int(BN), int(BK)), array<int, 2>({1, int(BN)}));
    auto tA1 = tensor(smem.ab.sA[1], dextents<int32_t, 2>(int(BK), int(BM)), array<int, 2>({1, int(BK)}));
    auto tB1 = tensor(smem.ab.sB[1], dextents<int32_t, 2>(int(BN), int(BK)), array<int, 2>({1, int(BN)}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();

    const uint rn = tid >> 1;            // 0..63
    const uint g0 = (tid & 1u) * 2u;     // 0 or 2
    const uint gn = n0 + rn;
    const bool valid_n = (gn < args.D_ff);
    const uint64_t w_row_off = valid_n ? (uint64_t(gn) * nblk * 17u) : 0u;
    const uint a_r0 = tid >> 1;          // 0..63
    const uint a_c0 = (tid & 1u) * 16u;  // 0 or 16

    for (uint m0 = 0u; m0 < count; m0 += BM) {
        const uint m_rem = min(BM, count - m0);
        if (tid < BM) {
            if (tid < m_rem) {
                uint32_t p = grp_pairs[start + m0 + tid];
                s_t[tid]  = p >> 4;
                s_tj[tid] = (p >> 4) * args.k + (p & 15u);
            } else {
                s_t[tid]  = 0u;
                s_tj[tid] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool valid_m = (a_r0 < m_rem);
        const uint64_t x_row_off = valid_m ? (uint64_t(s_t[a_r0]) * args.D_lat) : 0u;

        // Preload block 0 into stage 0
        {
            threadgroup half *dst = smem.ab.sA[0] + a_r0 * BK + a_c0;
            if (valid_m) {
                device const float4 *x4 = (device const float4 *)(x_lat + x_row_off + a_c0);
                for (uint g = 0u; g < 4u; g++) {
                    float4 v = x4[g];
                    dst[g * 4u + 0u] = half(v.x);
                    dst[g * 4u + 1u] = half(v.y);
                    dst[g * 4u + 2u] = half(v.z);
                    dst[g * 4u + 3u] = half(v.w);
                }
            } else {
                for (uint j = 0u; j < 16u; j++) dst[j] = half(0.0h);
            }
            if (valid_n) {
                device const chonk_block_mxfp4 *blk =
                    (device const chonk_block_mxfp4 *)(wbase + w_row_off);
                const float sc = chonk_e8m0_to_f32_half(blk->e);
                device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;
                for (uint dg = 0u; dg < 2u; dg++) {
                    const packed_uchar4 qv = q4[g0 + dg];
                    const uint bk = (g0 + dg) * 4u;
                    smem.ab.sB[0][(bk +  0u) * BN + rn] = half((float)kvalues_fp4[qv.x & 0x0Fu] * sc);
                    smem.ab.sB[0][(bk + 16u) * BN + rn] = half((float)kvalues_fp4[qv.x >> 4]    * sc);
                    smem.ab.sB[0][(bk +  1u) * BN + rn] = half((float)kvalues_fp4[qv.y & 0x0Fu] * sc);
                    smem.ab.sB[0][(bk + 17u) * BN + rn] = half((float)kvalues_fp4[qv.y >> 4]    * sc);
                    smem.ab.sB[0][(bk +  2u) * BN + rn] = half((float)kvalues_fp4[qv.z & 0x0Fu] * sc);
                    smem.ab.sB[0][(bk + 18u) * BN + rn] = half((float)kvalues_fp4[qv.z >> 4]    * sc);
                    smem.ab.sB[0][(bk +  3u) * BN + rn] = half((float)kvalues_fp4[qv.w & 0x0Fu] * sc);
                    smem.ab.sB[0][(bk + 19u) * BN + rn] = half((float)kvalues_fp4[qv.w >> 4]    * sc);
                }
            } else {
                for (uint dg = 0u; dg < 2u; dg++) {
                    const uint bk = (g0 + dg) * 4u;
                    for (uint u = 0u; u < 4u; u++) {
                        smem.ab.sB[0][(bk + u)       * BN + rn] = half(0.0h);
                        smem.ab.sB[0][(bk + u + 16u) * BN + rn] = half(0.0h);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < nblk; b++) {
            const uint cur = b & 1u;
            const uint nxt = cur ^ 1u;
            if (b + 1u < nblk) {
                const uint k0 = (b + 1u) * 32u;
                threadgroup half *dst = smem.ab.sA[nxt] + a_r0 * BK + a_c0;
                if (valid_m) {
                    device const float4 *x4 = (device const float4 *)(x_lat + x_row_off + k0 + a_c0);
                    for (uint g = 0u; g < 4u; g++) {
                        float4 v = x4[g];
                        dst[g * 4u + 0u] = half(v.x);
                        dst[g * 4u + 1u] = half(v.y);
                        dst[g * 4u + 2u] = half(v.z);
                        dst[g * 4u + 3u] = half(v.w);
                    }
                } else {
                    for (uint j = 0u; j < 16u; j++) dst[j] = half(0.0h);
                }
                if (valid_n) {
                    device const chonk_block_mxfp4 *blk =
                        (device const chonk_block_mxfp4 *)(wbase + w_row_off + uint64_t(b + 1u) * 17u);
                    const float sc = chonk_e8m0_to_f32_half(blk->e);
                    device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;
                    for (uint dg = 0u; dg < 2u; dg++) {
                        const packed_uchar4 qv = q4[g0 + dg];
                        const uint bk = (g0 + dg) * 4u;
                        smem.ab.sB[nxt][(bk +  0u) * BN + rn] = half((float)kvalues_fp4[qv.x & 0x0Fu] * sc);
                        smem.ab.sB[nxt][(bk + 16u) * BN + rn] = half((float)kvalues_fp4[qv.x >> 4]    * sc);
                        smem.ab.sB[nxt][(bk +  1u) * BN + rn] = half((float)kvalues_fp4[qv.y & 0x0Fu] * sc);
                        smem.ab.sB[nxt][(bk + 17u) * BN + rn] = half((float)kvalues_fp4[qv.y >> 4]    * sc);
                        smem.ab.sB[nxt][(bk +  2u) * BN + rn] = half((float)kvalues_fp4[qv.z & 0x0Fu] * sc);
                        smem.ab.sB[nxt][(bk + 18u) * BN + rn] = half((float)kvalues_fp4[qv.z >> 4]    * sc);
                        smem.ab.sB[nxt][(bk +  3u) * BN + rn] = half((float)kvalues_fp4[qv.w & 0x0Fu] * sc);
                        smem.ab.sB[nxt][(bk + 19u) * BN + rn] = half((float)kvalues_fp4[qv.w >> 4]    * sc);
                    }
                } else {
                    for (uint dg = 0u; dg < 2u; dg++) {
                        const uint bk = (g0 + dg) * 4u;
                        for (uint u = 0u; u < 4u; u++) {
                            smem.ab.sB[nxt][(bk + u)       * BN + rn] = half(0.0h);
                            smem.ab.sB[nxt][(bk + u + 16u) * BN + rn] = half(0.0h);
                        }
                    }
                }
            }
            if (b == 0u)          mm0.run(tA0, tB0, cT);
            else if (cur == 0u)   mm.run(tA0, tB0, cT);
            else                  mm.run(tA1, tB1, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tC = tensor(smem.sC, dextents<int32_t, 2>(int(BN), int(BM)), array<int, 2>({1, int(BN)}));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < BM * BN; i += 128u) {
            const uint r = i >> 6;
            const uint c = i & 63u;
            if (r < m_rem && n0 + c < args.D_ff) {
                float v = chonk_relu_sqr_clamp_val(smem.sC[i], args.relu_clamp);
                out_mid[uint64_t(s_tj[r]) * args.D_ff + n0 + c] = v;
            }
        }
        if (m0 + BM < count) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 21c) chonk_ops_moe_mxfp4_down_gemm — Double-buffered Metal 4 matmul2d Tensor Core
//      grouped MoE down-projection for prefill (T >= 16).
//      Tile BM=64, BN=64, BK=32 (4 SGs), 16 KiB union SRAM, 1 barrier/K-step.
//      Grid (ceil(D_lat/64), n_tiles, 1), TG (128, 1, 1).
kernel void chonk_ops_moe_mxfp4_down_gemm(
        device const float          *mid       [[buffer(0)]], // [T, k, D_ff]
        device const uint8_t        *pool      [[buffer(1)]],
        device const uint64_t       *offs      [[buffer(2)]],
        device const uint32_t       *grp_exp   [[buffer(3)]],
        device const uint32_t       *grp_start [[buffer(4)]],
        device const uint32_t       *grp_count [[buffer(5)]],
        device const uint32_t       *grp_pairs [[buffer(6)]], // (t << 4) | j
        device float                *pair_lat  [[buffer(7)]], // [T, k, D_lat]
        constant chonk_args_moe_grp &args      [[buffer(8)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint BK = 32u;

    const uint n0 = tgid.x * BN;
    const uint a  = tgid.y;
    if (n0 >= args.D_lat) return;

    const uint e = grp_exp[a];
    const uint64_t base0 = offs[e];
    if (base0 == ~uint64_t(0)) return;
    const uint32_t up_bytes = as_type<uint32_t>(args.relu_clamp);
    device const uint8_t *wbase = pool + base0 + uint64_t(up_bytes);

    const uint start = grp_start[a];
    const uint count = grp_count[a];
    const uint nblk  = args.D_ff / 32u;

    union MoeTileSmem {
        struct {
            half sA[2][BM * BK]; // 8 KiB
            half sB[2][BK * BN]; // 8 KiB
        } ab;
        float sC[BM * BN];       // 16 KiB
    };
    threadgroup MoeTileSmem smem;
    threadgroup uint32_t s_tj[BM];

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, BK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, BK, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mm;

    auto tA0 = tensor(smem.ab.sA[0], dextents<int32_t, 2>(int(BK), int(BM)), array<int, 2>({1, int(BK)}));
    auto tB0 = tensor(smem.ab.sB[0], dextents<int32_t, 2>(int(BN), int(BK)), array<int, 2>({1, int(BN)}));
    auto tA1 = tensor(smem.ab.sA[1], dextents<int32_t, 2>(int(BK), int(BM)), array<int, 2>({1, int(BK)}));
    auto tB1 = tensor(smem.ab.sB[1], dextents<int32_t, 2>(int(BN), int(BK)), array<int, 2>({1, int(BN)}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>();

    const uint rn = tid >> 1;
    const uint g0 = (tid & 1u) * 2u;
    const uint gn = n0 + rn;
    const bool valid_n = (gn < args.D_lat);
    const uint64_t w_row_off = valid_n ? (uint64_t(gn) * nblk * 17u) : 0u;
    const uint a_r0 = tid >> 1;
    const uint a_c0 = (tid & 1u) * 16u;

    for (uint m0 = 0u; m0 < count; m0 += BM) {
        const uint m_rem = min(BM, count - m0);
        if (tid < BM) {
            if (tid < m_rem) {
                uint32_t p = grp_pairs[start + m0 + tid];
                s_tj[tid] = (p >> 4) * args.k + (p & 15u);
            } else {
                s_tj[tid] = 0u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool valid_m = (a_r0 < m_rem);
        const uint64_t m_row_off = valid_m ? (uint64_t(s_tj[a_r0]) * args.D_ff) : 0u;

        // Preload block 0 into stage 0
        {
            threadgroup half *dst = smem.ab.sA[0] + a_r0 * BK + a_c0;
            if (valid_m) {
                device const float4 *x4 = (device const float4 *)(mid + m_row_off + a_c0);
                for (uint g = 0u; g < 4u; g++) {
                    float4 v = x4[g];
                    dst[g * 4u + 0u] = half(v.x);
                    dst[g * 4u + 1u] = half(v.y);
                    dst[g * 4u + 2u] = half(v.z);
                    dst[g * 4u + 3u] = half(v.w);
                }
            } else {
                for (uint j = 0u; j < 16u; j++) dst[j] = half(0.0h);
            }
            if (valid_n) {
                device const chonk_block_mxfp4 *blk =
                    (device const chonk_block_mxfp4 *)(wbase + w_row_off);
                const float sc = chonk_e8m0_to_f32_half(blk->e);
                device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;
                for (uint dg = 0u; dg < 2u; dg++) {
                    const packed_uchar4 qv = q4[g0 + dg];
                    const uint bk = (g0 + dg) * 4u;
                    smem.ab.sB[0][(bk +  0u) * BN + rn] = half((float)kvalues_fp4[qv.x & 0x0Fu] * sc);
                    smem.ab.sB[0][(bk + 16u) * BN + rn] = half((float)kvalues_fp4[qv.x >> 4]    * sc);
                    smem.ab.sB[0][(bk +  1u) * BN + rn] = half((float)kvalues_fp4[qv.y & 0x0Fu] * sc);
                    smem.ab.sB[0][(bk + 17u) * BN + rn] = half((float)kvalues_fp4[qv.y >> 4]    * sc);
                    smem.ab.sB[0][(bk +  2u) * BN + rn] = half((float)kvalues_fp4[qv.z & 0x0Fu] * sc);
                    smem.ab.sB[0][(bk + 18u) * BN + rn] = half((float)kvalues_fp4[qv.z >> 4]    * sc);
                    smem.ab.sB[0][(bk +  3u) * BN + rn] = half((float)kvalues_fp4[qv.w & 0x0Fu] * sc);
                    smem.ab.sB[0][(bk + 19u) * BN + rn] = half((float)kvalues_fp4[qv.w >> 4]    * sc);
                }
            } else {
                for (uint dg = 0u; dg < 2u; dg++) {
                    const uint bk = (g0 + dg) * 4u;
                    for (uint u = 0u; u < 4u; u++) {
                        smem.ab.sB[0][(bk + u)       * BN + rn] = half(0.0h);
                        smem.ab.sB[0][(bk + u + 16u) * BN + rn] = half(0.0h);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < nblk; b++) {
            const uint cur = b & 1u;
            const uint nxt = cur ^ 1u;
            if (b + 1u < nblk) {
                const uint k0 = (b + 1u) * 32u;
                threadgroup half *dst = smem.ab.sA[nxt] + a_r0 * BK + a_c0;
                if (valid_m) {
                    device const float4 *x4 = (device const float4 *)(mid + m_row_off + k0 + a_c0);
                    for (uint g = 0u; g < 4u; g++) {
                        float4 v = x4[g];
                        dst[g * 4u + 0u] = half(v.x);
                        dst[g * 4u + 1u] = half(v.y);
                        dst[g * 4u + 2u] = half(v.z);
                        dst[g * 4u + 3u] = half(v.w);
                    }
                } else {
                    for (uint j = 0u; j < 16u; j++) dst[j] = half(0.0h);
                }
                if (valid_n) {
                    device const chonk_block_mxfp4 *blk =
                        (device const chonk_block_mxfp4 *)(wbase + w_row_off + uint64_t(b + 1u) * 17u);
                    const float sc = chonk_e8m0_to_f32_half(blk->e);
                    device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;
                    for (uint dg = 0u; dg < 2u; dg++) {
                        const packed_uchar4 qv = q4[g0 + dg];
                        const uint bk = (g0 + dg) * 4u;
                        smem.ab.sB[nxt][(bk +  0u) * BN + rn] = half((float)kvalues_fp4[qv.x & 0x0Fu] * sc);
                        smem.ab.sB[nxt][(bk + 16u) * BN + rn] = half((float)kvalues_fp4[qv.x >> 4]    * sc);
                        smem.ab.sB[nxt][(bk +  1u) * BN + rn] = half((float)kvalues_fp4[qv.y & 0x0Fu] * sc);
                        smem.ab.sB[nxt][(bk + 17u) * BN + rn] = half((float)kvalues_fp4[qv.y >> 4]    * sc);
                        smem.ab.sB[nxt][(bk +  2u) * BN + rn] = half((float)kvalues_fp4[qv.z & 0x0Fu] * sc);
                        smem.ab.sB[nxt][(bk + 18u) * BN + rn] = half((float)kvalues_fp4[qv.z >> 4]    * sc);
                        smem.ab.sB[nxt][(bk +  3u) * BN + rn] = half((float)kvalues_fp4[qv.w & 0x0Fu] * sc);
                        smem.ab.sB[nxt][(bk + 19u) * BN + rn] = half((float)kvalues_fp4[qv.w >> 4]    * sc);
                    }
                } else {
                    for (uint dg = 0u; dg < 2u; dg++) {
                        const uint bk = (g0 + dg) * 4u;
                        for (uint u = 0u; u < 4u; u++) {
                            smem.ab.sB[nxt][(bk + u)       * BN + rn] = half(0.0h);
                            smem.ab.sB[nxt][(bk + u + 16u) * BN + rn] = half(0.0h);
                        }
                    }
                }
            }
            if (b == 0u)          mm0.run(tA0, tB0, cT);
            else if (cur == 0u)   mm.run(tA0, tB0, cT);
            else                  mm.run(tA1, tB1, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        auto tC = tensor(smem.sC, dextents<int32_t, 2>(int(BN), int(BM)), array<int, 2>({1, int(BN)}));
        cT.store(tC);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < BM * BN; i += 128u) {
            const uint r = i >> 6;
            const uint c = i & 63u;
            if (r < m_rem && n0 + c < args.D_lat) {
                pair_lat[uint64_t(s_tj[r]) * args.D_lat + n0 + c] = smem.sC[i];
            }
        }
        if (m0 + BM < count) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 22) chonk_ops_moe_weighted_reduce — fixed j=0..k-1 deterministic sum.
//     Grid (ceil(D_lat/128), T, 1).
kernel void chonk_ops_moe_weighted_reduce(
        device const float          *pair_lat [[buffer(0)]], // [T, k, D_lat]
        device const float          *wk       [[buffer(1)]], // [T, k]
        device float                *out_lat  [[buffer(2)]], // [T, D_lat]
        constant chonk_args_moe_red &args     [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= args.D_lat || t >= args.T) return;
    float acc = 0.0f;
    for (uint j = 0u; j < args.k; j++) {
        acc = fma(wk[uint64_t(t) * args.k + j],
                  pair_lat[(uint64_t(t) * args.k + j) * args.D_lat + d], acc);
    }
    out_lat[uint64_t(t) * args.D_lat + d] = acc;
}

// Helper: resolve logical token position -> Q8_0 row pointer inside lazy slab.
// CHONK_KV_PAGE_TOKENS = 64 (shift 6), CHONK_KV_SLAB_PAGES = 1024 (shift 10).
static inline device chonk_block_q8_0 *kv_paged_row(
        device const uint64_t *slab_ptrs,
        device const uint32_t *page_table,
        uint64_t layer_off, uint32_t pos, uint32_t row_bytes) {
    const uint32_t ppage = page_table[pos >> 6];
    const uint32_t slab  = ppage >> 10;
    const uint32_t row   = ((ppage & 1023u) << 6) | (pos & 63u);
    const uint64_t addr  = slab_ptrs[slab] + layer_off + uint64_t(row) * row_bytes;
    return (device chonk_block_q8_0 *)addr;
}

// 23) chonk_ops_kv_store_q8_paged — lazy-slab paged Q8_0 K/V/Indexer store.
kernel void chonk_ops_kv_store_q8_paged(
        device const float           *k          [[buffer(0)]],
        device const float           *v          [[buffer(1)]],
        device const float           *k_idx      [[buffer(2)]],
        device const uint64_t        *slab_ptrs  [[buffer(3)]],
        device const uint32_t        *page_table [[buffer(4)]],
        constant chonk_args_kv_paged &args       [[buffer(5)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.y;
    const uint b = gid.x;
    const uint nb_kv  = args.D_kv / 32u;
    const uint nb_idx = args.D_idx / 32u;
    const uint pos = args.pos0 + t;
    if (b < nb_kv) {
        device chonk_block_q8_0 *dst =
            kv_paged_row(slab_ptrs, page_table, args.k_layer_off, pos, nb_kv * 34u);
        quant_block_q8_0(k + uint64_t(t) * args.D_kv + b * 32u, dst + b);
    } else if (b < 2u * nb_kv) {
        const uint bi = b - nb_kv;
        device chonk_block_q8_0 *dst =
            kv_paged_row(slab_ptrs, page_table, args.v_layer_off, pos, nb_kv * 34u);
        quant_block_q8_0(v + uint64_t(t) * args.D_kv + bi * 32u, dst + bi);
    } else if (b < 2u * nb_kv + nb_idx) {
        const uint bi = b - 2u * nb_kv;
        device chonk_block_q8_0 *dst =
            kv_paged_row(slab_ptrs, page_table, args.idx_layer_off, pos, nb_idx * 34u);
        quant_block_q8_0(k_idx + uint64_t(t) * args.D_idx + bi * 32u, dst + bi);
    }
}

// 24) chonk_ops_indexer_score_paged — simd-vectorized single-read Q8_0 indexer.
//     Grid (ceil(n_kv/4), ceil(T/4), 1), TG (128, 1, 1): 4 simdgroups, 1 ik per
//     simdgroup, 32 lanes x 4 dims = 128 dims held in ONE float4 register and
//     reused across all H_idx=32 heads x up to 4 query tokens (128x less KV I/O!).
kernel void chonk_ops_indexer_score_paged(
        device const float            *q_idx      [[buffer(0)]],
        device const uint64_t         *slab_ptrs  [[buffer(1)]],
        device const uint32_t         *page_table [[buffer(2)]],
        device const float            *w_idx      [[buffer(3)]],
        device float                  *scores     [[buffer(4)]],
        constant chonk_args_idx_paged &args       [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint ik = tgid.x * 4u + sg;
    const uint t0 = tgid.y * 4u;
    if (ik >= args.n_kv || t0 >= args.T) return;

    const uint lane = tid & 31u;
    const uint t_rem = min(4u, args.T - t0);
    // If ik is strictly beyond the last query token in this 4-token tile, all are -INF
    if (ik > args.pos0 + t0 + t_rem - 1u) {
        if (lane == 0u) {
            for (uint dt = 0u; dt < t_rem; dt++) {
                scores[uint64_t(t0 + dt) * args.n_kv + ik] = -INFINITY;
            }
        }
        return;
    }

    const uint nb = args.D_idx / 32u;
    device const chonk_block_q8_0 *krow =
        kv_paged_row(slab_ptrs, page_table, args.idx_layer_off, ik, nb * 34u);

    // Load krow[ik] ONCE into 1 float4 register per lane (covers D_idx <= 128)
    const uint d0 = lane * 4u;
    float4 kv = float4(0.0f);
    if (d0 < args.D_idx) {
        const uint b = d0 >> 5;
        const uint g = (d0 >> 2) & 7u;
        const float sc = float(as_type<half>(krow[b].d));
        const packed_char4 q4 = ((device const packed_char4 *)krow[b].qs)[g];
        kv = float4((float)q4.x, (float)q4.y, (float)q4.z, (float)q4.w) * sc;
    }

    for (uint dt = 0u; dt < t_rem; dt++) {
        const uint t = t0 + dt;
        if (ik > args.pos0 + t) {
            if (lane == 0u) scores[uint64_t(t) * args.n_kv + ik] = -INFINITY;
            continue;
        }
        float total = 0.0f;
        device const float *qbase = q_idx + uint64_t(t) * args.H_idx * args.D_idx;
        device const float *wbase = w_idx + uint64_t(t) * args.H_idx;
        for (uint h = 0u; h < args.H_idx; h++) {
            float p = 0.0f;
            if (d0 < args.D_idx) {
                const float4 qv = *(device const float4 *)(qbase + uint64_t(h) * args.D_idx + d0);
                p = dot(qv, kv);
            }
            const float s = simd_sum(p);
            if (lane == 0u) {
                total = fma(max(s, 0.0f), wbase[h] * args.w_scale, total);
            }
        }
        if (lane == 0u) scores[uint64_t(t) * args.n_kv + ik] = total;
    }
}

// 24b) chonk_ops_indexer_score_paged_gemm — Metal 4 matmul2d Tensor Core
//      Chunked Lightning Indexer for prefill (T >= 16, D_idx == 128).
//      Tile BQ=32 queries x BK=32 keys, 18 KiB SRAM (< 24 KiB Apple10 cliff):
//        sK[128 * 32] (8 KiB) dequantized ONCE per TG for all H_idx heads!
//        sQ[32 * 32]  (2 KiB) per 32-dim slice
//        sAcc[32 * 32] (4 KiB) + sTmp[32 * 32] (4 KiB)
//      Grid (ceil(n_kv/32), ceil(T/32), 1), TG (128, 1, 1).
kernel void chonk_ops_indexer_score_paged_gemm(
        device const float            *q_idx      [[buffer(0)]], // [T, H_idx, 128]
        device const uint64_t         *slab_ptrs  [[buffer(1)]],
        device const uint32_t         *page_table [[buffer(2)]],
        device const float            *w_idx      [[buffer(3)]], // [T, H_idx]
        device float                  *scores     [[buffer(4)]], // [T, n_kv]
        constant chonk_args_idx_paged &args       [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    constexpr uint BQ = 32u;
    constexpr uint BK = 32u;
    constexpr uint BD = 32u;

    const uint ik0 = tgid.x * BK;
    const uint t0  = tgid.y * BQ;
    if (ik0 >= args.n_kv || t0 >= args.T) return;

    const uint t_rem = min(BQ, args.T - t0);
    const uint k_rem = min(BK, args.n_kv - ik0);

    // Causal early-out: entire 32x32 tile is strictly future keys
    if (ik0 > args.pos0 + t0 + t_rem - 1u) {
        for (uint i = tid; i < t_rem * k_rem; i += 128u) {
            const uint dt = i / k_rem;
            const uint dk = i % k_rem;
            scores[uint64_t(t0 + dt) * args.n_kv + (ik0 + dk)] = -INFINITY;
        }
        return;
    }

    threadgroup half  sK[128u * BK];  // [128, 32] = 8 KiB (loaded ONCE!)
    threadgroup half  sQ[BQ * BD];    // [32, 32]  = 2 KiB
    threadgroup float sAcc[BQ * BK];  // [32, 32]  = 4 KiB
    threadgroup float sTmp[BQ * BK];  // [32, 32]  = 4 KiB (total 18 KiB < 24 KiB!)

    // 1) Zero sAcc and dequantize 32 Q8_0 key rows ONCE into sK[128, 32]
    //    128 threads = 32 keys x 4 Q8_0 blocks (each thread loads 1 block = 32 dims!)
    for (uint i = tid; i < BQ * BK; i += 128u) sAcc[i] = 0.0f;

    const uint dk_load = tid >> 2;  // 0..31 key within tile
    const uint blk_k   = tid & 3u;  // 0..3 block (d = blk_k * 32 .. +31)
    if (dk_load < k_rem) {
        const uint ik = ik0 + dk_load;
        device const chonk_block_q8_0 *krow =
            kv_paged_row(slab_ptrs, page_table, args.idx_layer_off, ik, 4u * 34u);
        const float sc = float(as_type<half>(krow[blk_k].d));
        device const packed_char4 *q4 = (device const packed_char4 *)krow[blk_k].qs;
        const uint d_base = blk_k * 32u;
        for (uint g = 0u; g < 8u; g++) {
            const packed_char4 qv = q4[g];
            sK[(d_base + g * 4u + 0u) * BK + dk_load] = half((float)qv.x * sc);
            sK[(d_base + g * 4u + 1u) * BK + dk_load] = half((float)qv.y * sc);
            sK[(d_base + g * 4u + 2u) * BK + dk_load] = half((float)qv.z * sc);
            sK[(d_base + g * 4u + 3u) * BK + dk_load] = half((float)qv.w * sc);
        }
    } else {
        const uint d_base = blk_k * 32u;
        for (uint d = 0u; d < 32u; d++) {
            sK[(d_base + d) * BK + dk_load] = half(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BQ, BK, BD, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BQ, BK, BD, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mm;

    auto tQ = tensor(sQ, dextents<int32_t, 2>(int(BD), int(BQ)), array<int, 2>({1, int(BD)}));
    auto tTmp = tensor(sTmp, dextents<int32_t, 2>(int(BK), int(BQ)), array<int, 2>({1, int(BK)}));

    const uint qr = tid >> 2;          // 0..31 query row
    const uint qc = (tid & 3u) * 8u;   // 0, 8, 16, 24 within 32-dim slice
    const bool valid_q = (qr < t_rem);

    // 2) Loop over all H_idx heads: Tensor Core MMA [32, 128] x [128, 32]
    for (uint h = 0u; h < args.H_idx; h++) {
        auto cT = mm.get_destination_cooperative_tensor<decltype(tQ), decltype(tQ), float>();
        const uint64_t q_off = valid_q
            ? ((uint64_t(t0 + qr) * args.H_idx + h) * 128u)
            : 0u;
        for (uint db = 0u; db < 4u; db++) {
            threadgroup half *qdst = sQ + qr * BD + qc;
            if (valid_q) {
                device const float4 *q4 = (device const float4 *)(q_idx + q_off + db * 32u + qc);
                float4 v0 = q4[0];
                float4 v1 = q4[1];
                qdst[0] = half(v0.x); qdst[1] = half(v0.y);
                qdst[2] = half(v0.z); qdst[3] = half(v0.w);
                qdst[4] = half(v1.x); qdst[5] = half(v1.y);
                qdst[6] = half(v1.z); qdst[7] = half(v1.w);
            } else {
                for (uint j = 0u; j < 8u; j++) qdst[j] = half(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tK = tensor(sK + db * 32u * BK, dextents<int32_t, 2>(int(BK), int(BD)),
                             array<int, 2>({1, int(BK)}));
            if (db == 0u) mm0.run(tQ, tK, cT);
            else          mm.run(tQ, tK, cT);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cT.store(tTmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ReLU + weight accumulation: 128 threads x 8 elems
        for (uint i = tid; i < BQ * BK; i += 128u) {
            const uint dt = i >> 5;
            if (dt < t_rem) {
                const float ws = w_idx[uint64_t(t0 + dt) * args.H_idx + h] * args.w_scale;
                sAcc[i] = fma(max(sTmp[i], 0.0f), ws, sAcc[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3) Store final scores with causal mask
    for (uint i = tid; i < BQ * BK; i += 128u) {
        const uint dt = i >> 5;
        const uint dk = i & 31u;
        if (dt < t_rem && dk < k_rem) {
            const uint t  = t0 + dt;
            const uint ik = ik0 + dk;
            scores[uint64_t(t) * args.n_kv + ik] =
                (ik <= args.pos0 + t) ? sAcc[i] : -INFINITY;
        }
    }
}

// 25) chonk_ops_mqa_attn_paged — 4-simdgroup parallel Split-KV NoPE Sparse MQA.
//     Grid (H_q, T, 1), TG (128, 1, 1): 1 head per TG, 4 simdgroups split the
//     KV step loop 4 ways with 0 barriers inside the loop + 1 online-softmax
//     merge barrier (4.1 KiB SRAM) at the end! 4x GPU occupancy at T=1!
kernel void chonk_ops_mqa_attn_paged(
        device const float            *q          [[buffer(0)]],
        device const uint64_t         *slab_ptrs  [[buffer(1)]],
        device const uint32_t         *page_table [[buffer(2)]],
        device const int              *topk_ids   [[buffer(3)]],
        device float                  *out        [[buffer(4)]],
        constant chonk_args_mqa_paged &args       [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= args.H_q || t >= args.T) return;

    const uint lane = tid & 31u;
    const uint D = args.D_kv;
    const uint nb = D / 32u;
    const uint row_bytes = nb * 34u;
    const uint max_pos = min(args.pos0 + t, args.n_kv - 1u);
    const uint n_steps = args.use_topk ? args.topk : (max_pos + 1u);
    device const int *trow = topk_ids + uint64_t(t) * args.topk;
    device const float *qrow = q + (uint64_t(t) * args.H_q + h) * D;
    device float *orow = out + (uint64_t(t) * args.H_q + h) * D;

    if (D == 256u) {
        threadgroup float  s_m[4];
        threadgroup float  s_l[4];
        threadgroup float4 s_o0[4][32];
        threadgroup float4 s_o1[4][32];

        const uint b0 = lane >> 3;
        const uint b1 = b0 + 4u;
        const uint g  = lane & 7u;
        const uint off0 = lane * 4u;
        const uint off1 = off0 + 128u;
        const float4 q0 = *(device const float4 *)(qrow + off0);
        const float4 q1 = *(device const float4 *)(qrow + off1);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        for (uint step = sg; step < n_steps; step += 4u) {
            int ik_i = args.use_topk ? trow[step] : (int)step;
            if (ik_i < 0 || (uint)ik_i > max_pos) continue;
            const uint ik = (uint)ik_i;

            device const chonk_block_q8_0 *krow =
                kv_paged_row(slab_ptrs, page_table, args.k_layer_off, ik, row_bytes);
            device const chonk_block_q8_0 *vrow =
                kv_paged_row(slab_ptrs, page_table, args.v_layer_off, ik, row_bytes);

            const float kd0 = float(as_type<half>(krow[b0].d));
            const float kd1 = float(as_type<half>(krow[b1].d));
            const packed_char4 kq0 = ((device const packed_char4 *)krow[b0].qs)[g];
            const packed_char4 kq1 = ((device const packed_char4 *)krow[b1].qs)[g];
            const float p = dot(q0, float4((float)kq0.x, (float)kq0.y, (float)kq0.z, (float)kq0.w)) * kd0
                          + dot(q1, float4((float)kq1.x, (float)kq1.y, (float)kq1.z, (float)kq1.w)) * kd1;
            const float score = simd_sum(p) * args.scale;

            const float m_new = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            const float beta  = exp(score - m_new);
            l = fma(l, alpha, beta);
            m = m_new;

            const float vd0 = float(as_type<half>(vrow[b0].d)) * beta;
            const float vd1 = float(as_type<half>(vrow[b1].d)) * beta;
            const packed_char4 vq0 = ((device const packed_char4 *)vrow[b0].qs)[g];
            const packed_char4 vq1 = ((device const packed_char4 *)vrow[b1].qs)[g];
            o0 = fma(o0, alpha, float4((float)vq0.x, (float)vq0.y, (float)vq0.z, (float)vq0.w) * vd0);
            o1 = fma(o1, alpha, float4((float)vq1.x, (float)vq1.y, (float)vq1.z, (float)vq1.w) * vd1);
        }

        if (lane == 0u) { s_m[sg] = m; s_l[sg] = l; }
        s_o0[sg][lane] = o0;
        s_o1[sg][lane] = o1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float m_all = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
            const float w0 = (s_m[0] == -INFINITY) ? 0.0f : exp(s_m[0] - m_all);
            const float w1 = (s_m[1] == -INFINITY) ? 0.0f : exp(s_m[1] - m_all);
            const float w2 = (s_m[2] == -INFINITY) ? 0.0f : exp(s_m[2] - m_all);
            const float w3 = (s_m[3] == -INFINITY) ? 0.0f : exp(s_m[3] - m_all);
            const float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            float4 out0 = s_o0[0][lane] * w0 + s_o0[1][lane] * w1 + s_o0[2][lane] * w2 + s_o0[3][lane] * w3;
            float4 out1 = s_o1[0][lane] * w0 + s_o1[1][lane] * w1 + s_o1[2][lane] * w2 + s_o1[3][lane] * w3;
            *(device float4 *)(orow + off0) = out0 * inv_l;
            *(device float4 *)(orow + off1) = out1 * inv_l;
        }
        return;
    }

    if (sg != 0u) return;

    // Generic fallback for non-256 D_kv (e.g. D_kv=64 unit tests)
    float m = -INFINITY;
    float l = 0.0f;
    float oreg[16];
    const uint nreg = (D + 31u) / 32u;
    for (uint ri = 0u; ri < nreg; ri++) oreg[ri] = 0.0f;
    for (uint step = 0u; step < n_steps; step++) {
        int ik_i = args.use_topk ? trow[step] : (int)step;
        if (ik_i < 0 || (uint)ik_i > max_pos) continue;
        const uint ik = (uint)ik_i;
        device const chonk_block_q8_0 *krow =
            kv_paged_row(slab_ptrs, page_table, args.k_layer_off, ik, row_bytes);
        device const chonk_block_q8_0 *vrow =
            kv_paged_row(slab_ptrs, page_table, args.v_layer_off, ik, row_bytes);
        float p = 0.0f;
        for (uint ri = 0u; ri < nreg; ri++) {
            uint d = ri * 32u + lane;
            if (d < D) {
                const uint b = d >> 5;
                p = fma(qrow[d], (float)krow[b].qs[d & 31u] * float(as_type<half>(krow[b].d)), p);
            }
        }
        const float score = simd_sum(p) * args.scale;
        const float m_new = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        const float beta  = exp(score - m_new);
        l = fma(l, alpha, beta);
        m = m_new;
        for (uint ri = 0u; ri < nreg; ri++) {
            uint d = ri * 32u + lane;
            if (d < D) {
                const uint b = d >> 5;
                float vv = (float)vrow[b].qs[d & 31u] * float(as_type<half>(vrow[b].d));
                oreg[ri] = fma(oreg[ri], alpha, beta * vv);
            }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint ri = 0u; ri < nreg; ri++) {
        uint d = ri * 32u + lane;
        if (d < D) orow[d] = oreg[ri] * inv_l;
    }
}

// 25b) chonk_ops_mqa_attn_paged_prefill — Shared-KV Cooperative MQA for prefill
//      (T >= 16, D_kv == 256, H_q % 8 == 0).
//      8 query heads per TG (2 heads per simdgroup in registers), all 128 threads
//      cooperatively dequantize BKV=8 K & V rows ONCE into 8 KiB SRAM (sK + sV),
//      cutting Q8_0 KV DRAM reads and dequantization by 8x!
//      Grid (H_q/8, T, 1), TG (128, 1, 1).
kernel void chonk_ops_mqa_attn_paged_prefill(
        device const float            *q          [[buffer(0)]],
        device const uint64_t         *slab_ptrs  [[buffer(1)]],
        device const uint32_t         *page_table [[buffer(2)]],
        device const int              *topk_ids   [[buffer(3)]],
        device float                  *out        [[buffer(4)]],
        constant chonk_args_mqa_paged &args       [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BKV = 8u;
    const uint h0 = tgid.x * 8u + sg * 2u;
    const uint h1 = h0 + 1u;
    const uint t  = tgid.y;
    if (h1 >= args.H_q || t >= args.T) return;

    const uint lane = tid & 31u;
    const uint row_bytes = 8u * 34u; // D_kv == 256 => 8 Q8_0 blocks
    const uint max_pos = min(args.pos0 + t, args.n_kv - 1u);
    const uint n_steps = args.use_topk ? args.topk : (max_pos + 1u);
    device const int *trow = topk_ids + uint64_t(t) * args.topk;

    const uint off0 = lane * 4u;      // 0..124
    const uint off1 = off0 + 128u;    // 128..252
    device const float *qrow0 = q + (uint64_t(t) * args.H_q + h0) * 256u;
    device const float *qrow1 = q + (uint64_t(t) * args.H_q + h1) * 256u;
    const float4 qa0 = *(device const float4 *)(qrow0 + off0);
    const float4 qa1 = *(device const float4 *)(qrow0 + off1);
    const float4 qb0 = *(device const float4 *)(qrow1 + off0);
    const float4 qb1 = *(device const float4 *)(qrow1 + off1);

    float4 oa0 = float4(0.0f), oa1 = float4(0.0f);
    float4 ob0 = float4(0.0f), ob1 = float4(0.0f);
    float ma = -INFINITY, la = 0.0f;
    float mb = -INFINITY, lb = 0.0f;

    // 8 KiB SRAM (half): BKV=8 K rows + BKV=8 V rows
    threadgroup half sK[BKV * 256u];
    threadgroup half sV[BKV * 256u];
    threadgroup int  s_valid[BKV];

    // Cooperative load indices: 128 threads = 8 rows x 16 threads/row (16 elems/thread)
    //Wait: 128 threads = 8 rows x 8 Q8_0 blocks x 2 threads/block (16 elems/thread)!
    const uint load_row = tid >> 4;          // 0..7
    const uint load_blk = (tid >> 1) & 7u;   // 0..7 Q8_0 block
    const uint load_hh  = (tid & 1u) * 16u;  // 0 or 16 within block

    for (uint s0 = 0u; s0 < n_steps; s0 += BKV) {
        const uint rem = min(BKV, n_steps - s0);
        if (tid < BKV) {
            if (tid < rem) {
                int ik_i = args.use_topk ? trow[s0 + tid] : (int)(s0 + tid);
                s_valid[tid] = (ik_i >= 0 && (uint)ik_i <= max_pos) ? ik_i : -1;
            } else {
                s_valid[tid] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int ik_load = s_valid[load_row];
        if (ik_load >= 0) {
            const uint ik = (uint)ik_load;
            device const chonk_block_q8_0 *krow =
                kv_paged_row(slab_ptrs, page_table, args.k_layer_off, ik, row_bytes);
            device const chonk_block_q8_0 *vrow =
                kv_paged_row(slab_ptrs, page_table, args.v_layer_off, ik, row_bytes);
            const float kd = float(as_type<half>(krow[load_blk].d));
            const float vd = float(as_type<half>(vrow[load_blk].d));
            device const packed_char4 *kq4 = (device const packed_char4 *)(krow[load_blk].qs + load_hh);
            device const packed_char4 *vq4 = (device const packed_char4 *)(vrow[load_blk].qs + load_hh);
            threadgroup half *kdst = sK + load_row * 256u + load_blk * 32u + load_hh;
            threadgroup half *vdst = sV + load_row * 256u + load_blk * 32u + load_hh;
            for (uint g = 0u; g < 4u; g++) {
                const packed_char4 kq = kq4[g];
                const packed_char4 vq = vq4[g];
                kdst[g * 4u + 0u] = half((float)kq.x * kd);
                kdst[g * 4u + 1u] = half((float)kq.y * kd);
                kdst[g * 4u + 2u] = half((float)kq.z * kd);
                kdst[g * 4u + 3u] = half((float)kq.w * kd);
                vdst[g * 4u + 0u] = half((float)vq.x * vd);
                vdst[g * 4u + 1u] = half((float)vq.y * vd);
                vdst[g * 4u + 2u] = half((float)vq.z * vd);
                vdst[g * 4u + 3u] = half((float)vq.w * vd);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = 0u; r < rem; r++) {
            if (s_valid[r] < 0) continue;
            threadgroup const half4 *kh0 = (threadgroup const half4 *)(sK + r * 256u + off0);
            threadgroup const half4 *kh1 = (threadgroup const half4 *)(sK + r * 256u + off1);
            const float4 k0 = float4(*kh0);
            const float4 k1 = float4(*kh1);

            const float sa = simd_sum(dot(qa0, k0) + dot(qa1, k1)) * args.scale;
            const float sb = simd_sum(dot(qb0, k0) + dot(qb1, k1)) * args.scale;

            const float ma_new = max(ma, sa);
            const float aa = (ma == -INFINITY) ? 0.0f : exp(ma - ma_new);
            const float ba = exp(sa - ma_new);
            la = fma(la, aa, ba);
            ma = ma_new;

            const float mb_new = max(mb, sb);
            const float ab = (mb == -INFINITY) ? 0.0f : exp(mb - mb_new);
            const float bb = exp(sb - mb_new);
            lb = fma(lb, ab, bb);
            mb = mb_new;

            threadgroup const half4 *vh0 = (threadgroup const half4 *)(sV + r * 256u + off0);
            threadgroup const half4 *vh1 = (threadgroup const half4 *)(sV + r * 256u + off1);
            const float4 v0 = float4(*vh0);
            const float4 v1 = float4(*vh1);

            oa0 = fma(oa0, aa, v0 * ba);
            oa1 = fma(oa1, aa, v1 * ba);
            ob0 = fma(ob0, ab, v0 * bb);
            ob1 = fma(ob1, ab, v1 * bb);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *orow0 = out + (uint64_t(t) * args.H_q + h0) * 256u;
    device float *orow1 = out + (uint64_t(t) * args.H_q + h1) * 256u;
    const float inv_la = (la > 0.0f) ? (1.0f / la) : 0.0f;
    const float inv_lb = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
    *(device float4 *)(orow0 + off0) = oa0 * inv_la;
    *(device float4 *)(orow0 + off1) = oa1 * inv_la;
    *(device float4 *)(orow1 + off0) = ob0 * inv_lb;
    *(device float4 *)(orow1 + off1) = ob1 * inv_lb;
}

// ===========================================================================
// Step 5 Wave 5A: Ragged Multi-Slot Batched Decode Kernels (B <= 8 slots)
// Exact same arithmetic & reduction order as B=1 => Tier-A memcmp == 0!
// ===========================================================================

struct chonk_args_gdp_slots {
    uint32_t B, H, D, V, R;
    float    rms_eps;
    uint64_t slot_stride_floats;
};
static_assert(sizeof(chonk_args_gdp_slots) == 32, "chonk_args_gdp_slots == 32 B");

struct chonk_args_kv_slots {
    uint64_t k_layer_off;
    uint64_t v_layer_off;
    uint64_t idx_layer_off;
    uint32_t B, max_pages, D_kv, D_idx;
};
static_assert(sizeof(chonk_args_kv_slots) == 40, "chonk_args_kv_slots == 40 B");

struct chonk_args_idx_slots {
    uint64_t idx_layer_off;
    uint32_t B, max_pages, max_n_kv, H_idx, D_idx, topk;
    float    w_scale;
    uint32_t _pad;
};
static_assert(sizeof(chonk_args_idx_slots) == 40, "chonk_args_idx_slots == 40 B");

struct chonk_args_mqa_slots {
    uint64_t k_layer_off;
    uint64_t v_layer_off;
    uint32_t B, max_pages, H_q, D_kv, topk, _pad;
    float    scale;
    uint32_t _pad2;
};
static_assert(sizeof(chonk_args_mqa_slots) == 48, "chonk_args_mqa_slots == 48 B");

// 26) chonk_ops_gdp_conv1d_silu_slots — 1 token per active slot b in 0..B-1.
//     Grid (ceil(C/128), B, 1), TG (128, 1, 1).
kernel void chonk_ops_gdp_conv1d_silu_slots(
        device const float           *q          [[buffer(0)]], // [B, H*D]
        device const float           *k          [[buffer(1)]], // [B, H*D*R]
        device const float           *v          [[buffer(2)]], // [B, H*V*R]
        device float                 *conv_base  [[buffer(3)]], // slot 0's [3, C]
        device const float           *conv_w     [[buffer(4)]], // [C, 4]
        device float                 *out_mixed  [[buffer(5)]], // [B, C]
        device const uint32_t        *slot_ids   [[buffer(6)]], // [B]
        constant chonk_args_gdp_slots &args      [[buffer(7)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint H = args.H, D = args.D, V = args.V, R = args.R;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint vsize = H * V * R;
    const uint C     = qsize + ksize + vsize;
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= C || b >= args.B) return;

    const uint slot = slot_ids[b];
    device float *cs = conv_base + uint64_t(slot) * args.slot_stride_floats;

    float w0 = cs[0u * C + c];
    float w1 = cs[1u * C + c];
    float w2 = cs[2u * C + c];
    const float cw0 = conv_w[c * 4u + 0u];
    const float cw1 = conv_w[c * 4u + 1u];
    const float cw2 = conv_w[c * 4u + 2u];
    const float cw3 = conv_w[c * 4u + 3u];

    float xt;
    if (c < qsize)              xt = q[uint64_t(b) * qsize + c];
    else if (c < qsize + ksize) xt = k[uint64_t(b) * ksize + (c - qsize)];
    else                        xt = v[uint64_t(b) * vsize + (c - qsize - ksize)];

    float acc = cw0 * w0;
    acc = fma(cw1, w1, acc);
    acc = fma(cw2, w2, acc);
    acc = fma(cw3, xt, acc);

    out_mixed[uint64_t(b) * C + c] = chonk_silu(acc);

    cs[0u * C + c] = w1;
    cs[1u * C + c] = w2;
    cs[2u * C + c] = xt;
}

// 27) chonk_ops_gdp_step_slots — register-resident 1-simdgroup-per-row ragged
//     GDP step (exact same float4+simd_sum arithmetic as gdp_step => memcmp==0!).
//     Grid (ceil(V/4), H * B, 1), TG (128, 1, 1).
kernel void chonk_ops_gdp_step_slots(
        device const float           *mixed      [[buffer(0)]], // [B, C]
        device const float           *alpha_raw  [[buffer(1)]], // [B, H]
        device const float           *beta_raw   [[buffer(2)]], // [B, R*H]
        device const float           *gate_raw   [[buffer(3)]], // [B, H*V]
        device const float           *ssm_a      [[buffer(4)]], // [H]
        device const float           *ssm_dt_b   [[buffer(5)]], // [H]
        device const float           *ssm_norm   [[buffer(6)]], // [H*V] (used in post_norm)
        device float                 *state_base [[buffer(7)]], // slot 0's [H, V, D]
        device float                 *out        [[buffer(8)]], // [B, H*V]
        device const uint32_t        *slot_ids   [[buffer(9)]], // [B]
        constant chonk_args_gdp_slots &args      [[buffer(10)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    (void)ssm_norm;
    const uint H = args.H, D = args.D, V = args.V, R = args.R;
    const uint j  = tgid.x * 4u + sg;
    const uint hb = tgid.y;
    const uint b  = hb / H;
    const uint h  = hb % H;
    if (j >= V || b >= args.B) return;

    const uint lane  = tid & 31u;
    const uint d0    = lane * 4u;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint voff  = qsize + ksize;
    const uint C     = voff + H * V * R;
    const float inv_sqrt_D = 1.0f / sqrt((float)D);

    const uint slot = slot_ids[b];
    device float *Sj = state_base + uint64_t(slot) * args.slot_stride_floats
                                  + (uint64_t(h) * V + j) * D;
    float4 s = (d0 < D) ? *(device float4 *)(Sj + d0) : float4(0.0f);

    device const float *qr = mixed + uint64_t(b) * C + h * D;
    float4 qv = (d0 < D) ? *(device float4 *)(qr + d0) : float4(0.0f);
    const float qsc = chonk_l2_scale(simd_sum(dot(qv, qv)), 1e-6f);
    qv *= qsc;

    const float g = chonk_softplus(alpha_raw[uint64_t(b) * H + h] + ssm_dt_b[h]) * ssm_a[h];
    s *= exp(g);

    for (uint r = 0u; r < R; r++) {
        device const float *kr = mixed + uint64_t(b) * C + qsize + (r * H + h) * D;
        device const float *vr = mixed + uint64_t(b) * C + voff  + (r * H + h) * V;
        float4 kv = (d0 < D) ? *(device float4 *)(kr + d0) : float4(0.0f);
        const float ksc = chonk_l2_scale(simd_sum(dot(kv, kv)), 1e-6f);
        kv *= ksc;
        const float beta  = chonk_sigmoid(beta_raw[uint64_t(b) * (H * R) + r * H + h]);
        const float pred  = simd_sum(dot(s, kv));
        const float delta = (vr[j] - pred) * beta;
        s = fma(float4(delta), kv, s);
    }

    const float y_val = simd_sum(dot(s, qv)) * inv_sqrt_D;
    if (lane == 0u) {
        const uint64_t oidx = uint64_t(b) * (H * V) + h * V + j;
        out[oidx] = y_val * chonk_silu(gate_raw[oidx]);
    }
    if (d0 < D) *(device float4 *)(Sj + d0) = s;
}

// 26b) chonk_ops_gdp_conv1d_silu_ragged_snap — ragged multi-slot MTP verify
//      conv1d + silu + zero-replay snapshot save. Slot b processes row_cnt[b]
//      contiguous rows starting at row_off[b] and saves row_cnt[b]-1 post-step
//      conv states at snaps[snap_off[b] + dt, 3, C] (exact memcmp==0 vs solo!).
//      Grid (ceil(C/128), B, 1), TG (128, 1, 1).
kernel void chonk_ops_gdp_conv1d_silu_ragged_snap(
        device const float           *q          [[buffer(0)]],
        device const float           *k          [[buffer(1)]],
        device const float           *v          [[buffer(2)]],
        device float                 *conv_base  [[buffer(3)]],
        device const float           *conv_w     [[buffer(4)]],
        device float                 *out_mixed  [[buffer(5)]],
        device float                 *snaps      [[buffer(6)]], // [S_total, 3, C]
        device const uint32_t        *slot_ids   [[buffer(7)]], // [B]
        device const uint32_t        *row_off    [[buffer(8)]], // [B]
        device const uint32_t        *row_cnt    [[buffer(9)]], // [B]
        device const uint32_t        *snap_off   [[buffer(10)]], // [B]
        constant chonk_args_gdp_slots &args      [[buffer(11)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint H = args.H, D = args.D, V = args.V, R = args.R;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint vsize = H * V * R;
    const uint C     = qsize + ksize + vsize;
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= C || b >= args.B) return;

    const uint slot = slot_ids[b];
    const uint r0   = row_off[b];
    const uint rc   = row_cnt[b];
    const uint s0   = snap_off[b];
    device float *cs = conv_base + uint64_t(slot) * args.slot_stride_floats;

    float w0 = cs[0u * C + c];
    float w1 = cs[1u * C + c];
    float w2 = cs[2u * C + c];
    const float cw0 = conv_w[c * 4u + 0u];
    const float cw1 = conv_w[c * 4u + 1u];
    const float cw2 = conv_w[c * 4u + 2u];
    const float cw3 = conv_w[c * 4u + 3u];

    for (uint dt = 0u; dt < rc; dt++) {
        const uint t = r0 + dt;
        float xt;
        if (c < qsize)              xt = q[uint64_t(t) * qsize + c];
        else if (c < qsize + ksize) xt = k[uint64_t(t) * ksize + (c - qsize)];
        else                        xt = v[uint64_t(t) * vsize + (c - qsize - ksize)];

        float acc = cw0 * w0;
        acc = fma(cw1, w1, acc);
        acc = fma(cw2, w2, acc);
        acc = fma(cw3, xt, acc);

        out_mixed[uint64_t(t) * C + c] = chonk_silu(acc);

        w0 = w1; w1 = w2; w2 = xt;
        if (dt + 1u < rc) {
            device float *dst = snaps + uint64_t(s0 + dt) * 3u * C;
            dst[0u * C + c] = w0;
            dst[1u * C + c] = w1;
            dst[2u * C + c] = w2;
        }
    }

    cs[0u * C + c] = w0;
    cs[1u * C + c] = w1;
    cs[2u * C + c] = w2;
}

// 27b) chonk_ops_gdp_step_ragged_snap — register-resident 1-simdgroup-per-row
//      ragged multi-slot MTP verify GDP recurrence + snapshot save.
//      Grid (ceil(V/4), H * B, 1), TG (128, 1, 1).
kernel void chonk_ops_gdp_step_ragged_snap(
        device const float           *mixed      [[buffer(0)]],
        device const float           *alpha_raw  [[buffer(1)]],
        device const float           *beta_raw   [[buffer(2)]],
        device const float           *gate_raw   [[buffer(3)]],
        device const float           *ssm_a      [[buffer(4)]],
        device const float           *ssm_dt_b   [[buffer(5)]],
        device const float           *ssm_norm   [[buffer(6)]],
        device float                 *state_base [[buffer(7)]],
        device float                 *out        [[buffer(8)]],
        device float                 *snaps      [[buffer(9)]],  // [S_total, H, V, D]
        device const uint32_t        *slot_ids   [[buffer(10)]], // [B]
        device const uint32_t        *row_off    [[buffer(11)]], // [B]
        device const uint32_t        *row_cnt    [[buffer(12)]], // [B]
        device const uint32_t        *snap_off   [[buffer(13)]], // [B]
        constant chonk_args_gdp_slots &args      [[buffer(14)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    (void)ssm_norm;
    const uint H = args.H, D = args.D, V = args.V, R = args.R;
    const uint j  = tgid.x * 4u + sg;
    const uint hb = tgid.y;
    const uint b  = hb / H;
    const uint h  = hb % H;
    if (j >= V || b >= args.B) return;

    const uint lane  = tid & 31u;
    const uint d0    = lane * 4u;
    const uint qsize = H * D;
    const uint ksize = H * D * R;
    const uint voff  = qsize + ksize;
    const uint C     = voff + H * V * R;
    const float inv_sqrt_D = 1.0f / sqrt((float)D);
    const float a_h  = ssm_a[h];
    const float dt_h = ssm_dt_b[h];

    const uint slot = slot_ids[b];
    const uint r0   = row_off[b];
    const uint rc   = row_cnt[b];
    const uint s0   = snap_off[b];
    device float *Sj = state_base + uint64_t(slot) * args.slot_stride_floats
                                  + (uint64_t(h) * V + j) * D;
    float4 s = (d0 < D) ? *(device float4 *)(Sj + d0) : float4(0.0f);

    for (uint dt = 0u; dt < rc; dt++) {
        const uint t = r0 + dt;
        device const float *qr = mixed + uint64_t(t) * C + h * D;
        float4 qv = (d0 < D) ? *(device const float4 *)(qr + d0) : float4(0.0f);
        const float qsc = chonk_l2_scale(simd_sum(dot(qv, qv)), 1e-6f);
        qv *= qsc;

        const float g = chonk_softplus(alpha_raw[uint64_t(t) * H + h] + dt_h) * a_h;
        s *= exp(g);

        for (uint r = 0u; r < R; r++) {
            device const float *kr = mixed + uint64_t(t) * C + qsize + (r * H + h) * D;
            device const float *vr = mixed + uint64_t(t) * C + voff  + (r * H + h) * V;
            float4 kv = (d0 < D) ? *(device const float4 *)(kr + d0) : float4(0.0f);
            const float ksc = chonk_l2_scale(simd_sum(dot(kv, kv)), 1e-6f);
            kv *= ksc;
            const float beta  = chonk_sigmoid(beta_raw[uint64_t(t) * (H * R) + r * H + h]);
            const float pred  = simd_sum(dot(s, kv));
            const float delta = (vr[j] - pred) * beta;
            s = fma(float4(delta), kv, s);
        }

        const float y_val = simd_sum(dot(s, qv)) * inv_sqrt_D;
        if (lane == 0u) {
            const uint64_t oidx = uint64_t(t) * (H * V) + h * V + j;
            out[oidx] = y_val * chonk_silu(gate_raw[oidx]);
        }
        if (dt + 1u < rc && d0 < D) {
            device float *dst = snaps + ((uint64_t(s0 + dt) * H + h) * V + j) * D;
            *(device float4 *)(dst + d0) = s;
        }
    }

    if (d0 < D) *(device float4 *)(Sj + d0) = s;
}

// 28) chonk_ops_kv_store_q8_slots — ragged multi-slot Q8_0 K/V/Indexer store.
kernel void chonk_ops_kv_store_q8_slots(
        device const float          *k           [[buffer(0)]],
        device const float          *v           [[buffer(1)]],
        device const float          *k_idx       [[buffer(2)]],
        device const uint64_t       *slab_ptrs   [[buffer(3)]],
        device const uint32_t       *page_tables [[buffer(4)]], // [n_slots, max_pages]
        device const uint32_t       *slot_ids    [[buffer(5)]], // [B]
        device const uint32_t       *slot_pos    [[buffer(6)]], // [B]
        constant chonk_args_kv_slots &args       [[buffer(7)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint t = gid.y;
    const uint b = gid.x;
    if (t >= args.B) return;
    const uint nb_kv  = args.D_kv / 32u;
    const uint nb_idx = args.D_idx / 32u;
    const uint pos = slot_pos[t];
    device const uint32_t *ptab = page_tables + uint64_t(slot_ids[t]) * args.max_pages;
    if (b < nb_kv) {
        device chonk_block_q8_0 *dst =
            kv_paged_row(slab_ptrs, ptab, args.k_layer_off, pos, nb_kv * 34u);
        quant_block_q8_0(k + uint64_t(t) * args.D_kv + b * 32u, dst + b);
    } else if (b < 2u * nb_kv) {
        const uint bi = b - nb_kv;
        device chonk_block_q8_0 *dst =
            kv_paged_row(slab_ptrs, ptab, args.v_layer_off, pos, nb_kv * 34u);
        quant_block_q8_0(v + uint64_t(t) * args.D_kv + bi * 32u, dst + bi);
    } else if (b < 2u * nb_kv + nb_idx) {
        const uint bi = b - 2u * nb_kv;
        device chonk_block_q8_0 *dst =
            kv_paged_row(slab_ptrs, ptab, args.idx_layer_off, pos, nb_idx * 34u);
        quant_block_q8_0(k_idx + uint64_t(t) * args.D_idx + bi * 32u, dst + bi);
    }
}

// 29) chonk_ops_indexer_score_slots — simd-vectorized ragged multi-slot indexer
//     (exact same dot+simd_sum arithmetic as _paged => Tier-A memcmp == 0!).
//     Grid (ceil(max_n_kv/4), B, 1), TG (128, 1, 1).
kernel void chonk_ops_indexer_score_slots(
        device const float           *q_idx       [[buffer(0)]],
        device const uint64_t        *slab_ptrs   [[buffer(1)]],
        device const uint32_t        *page_tables [[buffer(2)]],
        device const uint32_t        *slot_ids    [[buffer(3)]],
        device const uint32_t        *slot_pos    [[buffer(4)]],
        device const float           *w_idx       [[buffer(5)]],
        device float                 *scores      [[buffer(6)]], // [B, max_n_kv]
        constant chonk_args_idx_slots &args       [[buffer(7)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint ik = tgid.x * 4u + sg;
    const uint t  = tgid.y;
    if (t >= args.B || ik >= args.max_n_kv) return;

    const uint lane = tid & 31u;
    const uint pos = slot_pos[t];
    if (pos + 1u <= args.topk || ik > pos) {
        if (lane == 0u) scores[uint64_t(t) * args.max_n_kv + ik] = -INFINITY;
        return;
    }

    const uint nb = args.D_idx / 32u;
    device const uint32_t *ptab = page_tables + uint64_t(slot_ids[t]) * args.max_pages;
    device const chonk_block_q8_0 *krow =
        kv_paged_row(slab_ptrs, ptab, args.idx_layer_off, ik, nb * 34u);

    const uint d0 = lane * 4u;
    float4 kv = float4(0.0f);
    if (d0 < args.D_idx) {
        const uint b = d0 >> 5;
        const uint g = (d0 >> 2) & 7u;
        const float sc = float(as_type<half>(krow[b].d));
        const packed_char4 q4 = ((device const packed_char4 *)krow[b].qs)[g];
        kv = float4((float)q4.x, (float)q4.y, (float)q4.z, (float)q4.w) * sc;
    }

    float total = 0.0f;
    device const float *qbase = q_idx + uint64_t(t) * args.H_idx * args.D_idx;
    device const float *wbase = w_idx + uint64_t(t) * args.H_idx;
    for (uint h = 0u; h < args.H_idx; h++) {
        float p = 0.0f;
        if (d0 < args.D_idx) {
            const float4 qv = *(device const float4 *)(qbase + uint64_t(h) * args.D_idx + d0);
            p = dot(qv, kv);
        }
        const float s = simd_sum(p);
        if (lane == 0u) {
            total = fma(max(s, 0.0f), wbase[h] * args.w_scale, total);
        }
    }
    if (lane == 0u) scores[uint64_t(t) * args.max_n_kv + ik] = total;
}

// 30) chonk_ops_mqa_attn_slots — barrier-free 1-simdgroup-per-head ragged MQA
//     (exact same 4-simdgroup Split-KV arithmetic as _paged => Tier-A memcmp == 0!).
//     Grid (H_q, B, 1), TG (128, 1, 1).
kernel void chonk_ops_mqa_attn_slots(
        device const float           *q           [[buffer(0)]],
        device const uint64_t        *slab_ptrs   [[buffer(1)]],
        device const uint32_t        *page_tables [[buffer(2)]],
        device const uint32_t        *slot_ids    [[buffer(3)]],
        device const uint32_t        *slot_pos    [[buffer(4)]],
        device const int             *topk_ids    [[buffer(5)]],
        device float                 *out         [[buffer(6)]],
        constant chonk_args_mqa_slots &args       [[buffer(7)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= args.H_q || t >= args.B) return;

    const uint lane = tid & 31u;
    const uint D = args.D_kv;
    const uint nb = D / 32u;
    const uint row_bytes = nb * 34u;
    const uint max_pos = slot_pos[t];
    const uint n_kv = max_pos + 1u;
    const bool use_topk = (n_kv > args.topk);
    const uint n_steps = use_topk ? args.topk : n_kv;
    device const uint32_t *ptab = page_tables + uint64_t(slot_ids[t]) * args.max_pages;
    device const int *trow = topk_ids + uint64_t(t) * args.topk;
    device const float *qrow = q + (uint64_t(t) * args.H_q + h) * D;
    device float *orow = out + (uint64_t(t) * args.H_q + h) * D;

    if (D == 256u) {
        threadgroup float  s_m[4];
        threadgroup float  s_l[4];
        threadgroup float4 s_o0[4][32];
        threadgroup float4 s_o1[4][32];

        const uint b0 = lane >> 3;
        const uint b1 = b0 + 4u;
        const uint g  = lane & 7u;
        const uint off0 = lane * 4u;
        const uint off1 = off0 + 128u;
        const float4 q0 = *(device const float4 *)(qrow + off0);
        const float4 q1 = *(device const float4 *)(qrow + off1);
        float4 o0 = float4(0.0f);
        float4 o1 = float4(0.0f);
        float m = -INFINITY;
        float l = 0.0f;

        for (uint step = sg; step < n_steps; step += 4u) {
            int ik_i = use_topk ? trow[step] : (int)step;
            if (ik_i < 0 || (uint)ik_i > max_pos) continue;
            const uint ik = (uint)ik_i;

            device const chonk_block_q8_0 *krow =
                kv_paged_row(slab_ptrs, ptab, args.k_layer_off, ik, row_bytes);
            device const chonk_block_q8_0 *vrow =
                kv_paged_row(slab_ptrs, ptab, args.v_layer_off, ik, row_bytes);

            const float kd0 = float(as_type<half>(krow[b0].d));
            const float kd1 = float(as_type<half>(krow[b1].d));
            const packed_char4 kq0 = ((device const packed_char4 *)krow[b0].qs)[g];
            const packed_char4 kq1 = ((device const packed_char4 *)krow[b1].qs)[g];
            const float p = dot(q0, float4((float)kq0.x, (float)kq0.y, (float)kq0.z, (float)kq0.w)) * kd0
                          + dot(q1, float4((float)kq1.x, (float)kq1.y, (float)kq1.z, (float)kq1.w)) * kd1;
            const float score = simd_sum(p) * args.scale;

            const float m_new = max(m, score);
            const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
            const float beta  = exp(score - m_new);
            l = fma(l, alpha, beta);
            m = m_new;

            const float vd0 = float(as_type<half>(vrow[b0].d)) * beta;
            const float vd1 = float(as_type<half>(vrow[b1].d)) * beta;
            const packed_char4 vq0 = ((device const packed_char4 *)vrow[b0].qs)[g];
            const packed_char4 vq1 = ((device const packed_char4 *)vrow[b1].qs)[g];
            o0 = fma(o0, alpha, float4((float)vq0.x, (float)vq0.y, (float)vq0.z, (float)vq0.w) * vd0);
            o1 = fma(o1, alpha, float4((float)vq1.x, (float)vq1.y, (float)vq1.z, (float)vq1.w) * vd1);
        }

        if (lane == 0u) { s_m[sg] = m; s_l[sg] = l; }
        s_o0[sg][lane] = o0;
        s_o1[sg][lane] = o1;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float m_all = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
            const float w0 = (s_m[0] == -INFINITY) ? 0.0f : exp(s_m[0] - m_all);
            const float w1 = (s_m[1] == -INFINITY) ? 0.0f : exp(s_m[1] - m_all);
            const float w2 = (s_m[2] == -INFINITY) ? 0.0f : exp(s_m[2] - m_all);
            const float w3 = (s_m[3] == -INFINITY) ? 0.0f : exp(s_m[3] - m_all);
            const float l_all = s_l[0] * w0 + s_l[1] * w1 + s_l[2] * w2 + s_l[3] * w3;
            const float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
            float4 out0 = s_o0[0][lane] * w0 + s_o0[1][lane] * w1 + s_o0[2][lane] * w2 + s_o0[3][lane] * w3;
            float4 out1 = s_o1[0][lane] * w0 + s_o1[1][lane] * w1 + s_o1[2][lane] * w2 + s_o1[3][lane] * w3;
            *(device float4 *)(orow + off0) = out0 * inv_l;
            *(device float4 *)(orow + off1) = out1 * inv_l;
        }
        return;
    }

    if (sg != 0u) return;

    float m = -INFINITY;
    float l = 0.0f;
    float oreg[16];
    const uint nreg = (D + 31u) / 32u;
    for (uint ri = 0u; ri < nreg; ri++) oreg[ri] = 0.0f;
    for (uint step = 0u; step < n_steps; step++) {
        int ik_i = use_topk ? trow[step] : (int)step;
        if (ik_i < 0 || (uint)ik_i > max_pos) continue;
        const uint ik = (uint)ik_i;
        device const chonk_block_q8_0 *krow =
            kv_paged_row(slab_ptrs, ptab, args.k_layer_off, ik, row_bytes);
        device const chonk_block_q8_0 *vrow =
            kv_paged_row(slab_ptrs, ptab, args.v_layer_off, ik, row_bytes);
        float p = 0.0f;
        for (uint ri = 0u; ri < nreg; ri++) {
            uint d = ri * 32u + lane;
            if (d < D) {
                const uint b = d >> 5;
                p = fma(qrow[d], (float)krow[b].qs[d & 31u] * float(as_type<half>(krow[b].d)), p);
            }
        }
        const float score = simd_sum(p) * args.scale;
        const float m_new = max(m, score);
        const float alpha = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        const float beta  = exp(score - m_new);
        l = fma(l, alpha, beta);
        m = m_new;
        for (uint ri = 0u; ri < nreg; ri++) {
            uint d = ri * 32u + lane;
            if (d < D) {
                const uint b = d >> 5;
                float vv = (float)vrow[b].qs[d & 31u] * float(as_type<half>(vrow[b].d));
                oreg[ri] = fma(oreg[ri], alpha, beta * vv);
            }
        }
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    for (uint ri = 0u; ri < nreg; ri++) {
        uint d = ri * 32u + lane;
        if (d < D) orow[d] = oreg[ri] * inv_l;
    }
}


// ---------------------------------------------------------------------------
// 31) chonk_ops_logits_stats_p1 / p2 — Single-pass online-softmax GPU tail
//     computing exact (argmax [lowest index on tie], max_val, exp_sum,
//     has_nan_inf) over logits[R, V] straight out of SLC right after lm_head!
// ---------------------------------------------------------------------------

struct chonk_logit_stat {
    uint  argmax;
    float max_val;
    float exp_sum;
    uint  has_nan_inf;
};
static_assert(sizeof(chonk_logit_stat) == 16, "chonk_logit_stat == 16 B");

struct chonk_args_logits_stats {
    uint R;
    uint V;
    uint P;
    uint _pad;
};
static_assert(sizeof(chonk_args_logits_stats) == 16, "chonk_args_logits_stats == 16 B");

static inline bool chonk_f32_isfinite(float v) {
    return (as_type<uint>(v) & 0x7F800000u) != 0x7F800000u;
}

static inline void chonk_logit_merge(thread float &m, thread uint &idx,
                                     thread float &d, thread uint &nanf,
                                     float om, uint oi, float od, uint on) {
    nanf |= on;
    if (oi == 0xFFFFFFFFu) return;
    if (idx == 0xFFFFFFFFu) {
        m = om; idx = oi; d = od;
        return;
    }
    if (om > m) {
        float diff = m - om;
        d = (diff > -32.0f) ? fma(d, exp(diff), od) : od;
        m = om;
        idx = oi;
    } else if (om == m) {
        d += od;
        if (oi < idx) idx = oi;
    } else {
        float diff = om - m;
        if (diff > -32.0f) d = fma(od, exp(diff), d);
    }
}

kernel void chonk_ops_logits_stats_p1(
        device const float             *logits   [[buffer(0)]], // [R, V]
        device chonk_logit_stat        *partials [[buffer(1)]], // [R, P]
        constant chonk_args_logits_stats &args   [[buffer(2)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint p = tgid.x;
    const uint r = tgid.y;
    if (p >= args.P || r >= args.R) return;

    device const float *row = logits + uint64_t(r) * args.V;
    const uint stride = args.P * 256u;

    float m    = -3.402823466e+38f;
    uint  idx  = 0xFFFFFFFFu;
    float d    = 0.0f;
    uint  nanf = 0u;

    for (uint i = p * 256u + tid; i < args.V; i += stride) {
        const float v = row[i];
        if (!chonk_f32_isfinite(v)) {
            nanf = 1u;
        } else if (idx == 0xFFFFFFFFu) {
            m = v; idx = i; d = 1.0f;
        } else if (v > m) {
            const float diff = m - v;
            d = (diff > -32.0f) ? fma(d, exp(diff), 1.0f) : 1.0f;
            m = v;
            idx = i;
        } else if (v == m) {
            d += 1.0f;
            if (i < idx) idx = i;
        } else {
            const float diff = v - m;
            if (diff > -32.0f) d += exp(diff);
        }
    }

    for (uint off = 16u; off > 0u; off >>= 1u) {
        chonk_logit_merge(m, idx, d, nanf,
                          simd_shuffle_xor(m, off), simd_shuffle_xor(idx, off),
                          simd_shuffle_xor(d, off), simd_shuffle_xor(nanf, off));
    }

    threadgroup float sm[8];
    threadgroup uint  si[8];
    threadgroup float sd[8];
    threadgroup uint  sn[8];

    const uint lane = tid & 31u;
    if (lane == 0u) {
        sm[sg] = m; si[sg] = idx; sd[sg] = d; sn[sg] = nanf;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float fm = (lane < 8u) ? sm[lane] : -3.402823466e+38f;
        uint  fi = (lane < 8u) ? si[lane] : 0xFFFFFFFFu;
        float fd = (lane < 8u) ? sd[lane] : 0.0f;
        uint  fn = (lane < 8u) ? sn[lane] : 0u;
        for (uint off = 4u; off > 0u; off >>= 1u) {
            chonk_logit_merge(fm, fi, fd, fn,
                              simd_shuffle_xor(fm, off), simd_shuffle_xor(fi, off),
                              simd_shuffle_xor(fd, off), simd_shuffle_xor(fn, off));
        }
        if (lane == 0u) {
            partials[r * args.P + p] = { fi, fm, fd, fn };
        }
    }
}

kernel void chonk_ops_logits_stats_p2(
        device const chonk_logit_stat    *partials  [[buffer(0)]], // [R, P]
        device chonk_logit_stat          *out_stats [[buffer(1)]], // [R]
        constant chonk_args_logits_stats &args      [[buffer(2)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    const uint r = tgid.y;
    if (r >= args.R) return;

    float m    = -3.402823466e+38f;
    uint  idx  = 0xFFFFFFFFu;
    float d    = 0.0f;
    uint  nanf = 0u;
    if (tid < args.P) {
        chonk_logit_stat st = partials[r * args.P + tid];
        m = st.max_val; idx = st.argmax; d = st.exp_sum; nanf = st.has_nan_inf;
    }
    for (uint off = 16u; off > 0u; off >>= 1u) {
        chonk_logit_merge(m, idx, d, nanf,
                          simd_shuffle_xor(m, off), simd_shuffle_xor(idx, off),
                          simd_shuffle_xor(d, off), simd_shuffle_xor(nanf, off));
    }
    if (tid == 0u) {
        out_stats[r] = { (idx == 0xFFFFFFFFu) ? 0u : idx, m, d, nanf };
    }
}

// ---------------------------------------------------------------------------
// 32) chonk_ops_moe_pack_indirect — R3-11 Zero-sync GPU-direct desk check,
//     grouped MoE micro-bucket-sort (T<=8, N<=80), and indirect dispatch patch/abort.
//     Grid (1, 1, 1), TG (32, 1, 1).
// ---------------------------------------------------------------------------
struct chonk_args_moe_pack_ind {
    uint32_t layer;
    uint32_t T;
    uint32_t k;
    uint32_t n_exp;
    uint32_t up_ind_idx;
    uint32_t dn_ind_idx;
    uint32_t zero_from_idx;
    uint32_t _pad;
};
static_assert(sizeof(chonk_args_moe_pack_ind) == 32, "chonk_args_moe_pack_ind == 32 B");

kernel void chonk_ops_moe_pack_indirect(
        device const int                *topk_ids     [[buffer(0)]], // [T * k]
        device const uint64_t           *desk_offs    [[buffer(1)]], // [n_exp] for this layer
        device uint32_t                 *meta         [[buffer(2)]], // [0]=miss_layer, [1]=zero_to_idx
        device uint32_t                 *ind_args     [[buffer(3)]], // [cap * 3]
        device uint32_t                 *grp_exp      [[buffer(4)]], // [T * k]
        device uint32_t                 *grp_start    [[buffer(5)]], // [T * k]
        device uint32_t                 *grp_count    [[buffer(6)]], // [T * k]
        device uint32_t                 *grp_pairs    [[buffer(7)]], // [T * k]
        device int                      *all_topk_ids [[buffer(8)]], // [40 * T * k]
        constant chonk_args_moe_pack_ind &args        [[buffer(9)]],
        uint lane [[thread_index_in_threadgroup]]) {
    if (meta[0] != 0xFFFFFFFFu) return;

    const uint N = args.T * args.k;
    bool any_miss = false;
    for (uint i = lane; i < N; i += 32u) {
        const int e = topk_ids[i];
        all_topk_ids[uint64_t(args.layer) * N + i] = e;
        if (e < 0 || uint(e) >= args.n_exp || desk_offs[uint(e)] == ~uint64_t(0)) {
            any_miss = true;
        }
    }

    if (simd_any(any_miss)) {
        if (lane == 0u) meta[0] = args.layer;
        const uint end_idx = meta[1];
        for (uint idx = args.zero_from_idx + lane; idx < end_idx; idx += 32u) {
            ind_args[idx * 3u + 0u] = 0u;
            ind_args[idx * 3u + 1u] = 0u;
            ind_args[idx * 3u + 2u] = 0u;
        }
        return;
    }

    if (args.T > 1u) {
        threadgroup uint16_t exp_slot[512];
        threadgroup uint16_t s_cnt[128];
        threadgroup uint16_t s_cur[128];
        for (uint e = lane; e < args.n_exp; e += 32u) {
            exp_slot[e] = 0xFFFFu;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            uint n_uniq = 0u;
            for (uint i = 0u; i < N; i++) {
                const uint e = uint(topk_ids[i]);
                uint16_t u = exp_slot[e];
                if (u == 0xFFFFu) {
                    u = uint16_t(n_uniq++);
                    exp_slot[e] = u;
                    grp_exp[u] = e;
                    s_cnt[u] = 0u;
                }
                s_cnt[u]++;
            }
            uint run = 0u;
            for (uint u = 0u; u < n_uniq; u++) {
                grp_start[u] = run;
                grp_count[u] = uint(s_cnt[u]);
                s_cur[u] = uint16_t(run);
                run += uint(s_cnt[u]);
            }
            for (uint t = 0u; t < args.T; t++) {
                for (uint j = 0u; j < args.k; j++) {
                    const uint e = uint(topk_ids[t * args.k + j]);
                    const uint u = uint(exp_slot[e]);
                    const uint dst = uint(s_cur[u]++);
                    grp_pairs[dst] = (t << 4) | j;
                }
            }
            if (args.up_ind_idx != 0xFFFFFFFFu) ind_args[args.up_ind_idx * 3u + 1u] = n_uniq;
            if (args.dn_ind_idx != 0xFFFFFFFFu) ind_args[args.dn_ind_idx * 3u + 1u] = n_uniq;
        }
    }
}
