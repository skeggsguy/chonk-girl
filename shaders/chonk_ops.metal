// chonk_ops.metal — chonky-girl Step 2 Chunk 1: basic NemoChonk kernels.
//
// Compiled at RUNTIME by src/chonk_ops.c via chonk_metal_lib_open with
// languageVersion = (MTLLanguageVersion)(4u << 16). No offline xcrun metal.
//
// FP-contraction policy: ONE file-scope `#pragma clang fp contract(off)`
// covers every kernel (same policy as chonk_smoke.metal); dot products use
// explicit fma(). Reductions use DEDICATED threadgroup broadcast scalars —
// a broadcast slot / partial array is never reused across barriers. All
// dispatches use TG (128, 1, 1), i.e. exactly 4 simdgroups.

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

struct chonk_args_gdp_chunk {
    uint32_t T, H, D, V, R;
    uint32_t t_base, n_chunks, is_last_sb;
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
static_assert(sizeof(chonk_args_gdp_chunk) == 32,
              "chonk_args_gdp_chunk must be 32 bytes (host/MSL layout lock)");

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

constant half kvalues_fp4_h[16] = {
     0.0h,  1.0h,  2.0h,  3.0h,  4.0h,  6.0h,  8.0h, 12.0h,
     0.0h, -1.0h, -2.0h, -3.0h, -4.0h, -6.0h, -8.0h,-12.0h,
};

constant float kvalues_fp4_f[16] = {
     0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f, 12.0f,
     0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f,-12.0f,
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

static inline float4 chonk_hc_sum4(float4 s0, float4 s1, float4 s2,
                                   float w0, float w1, float w2) {
    float4 acc = float4(w0) * s0;
    acc = fma(float4(w1), s1, acc);
    return fma(float4(w2), s2, acc);
}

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

    if (args.D == 3072u) {
        // R6-4: Single-pass register-resident float4 (6 float4s/thread = 3072):
        // reads streams ONCE instead of twice (3.30x faster!).
        float4 vs[6];
        float acc = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 6u; i++) {
            const uint d = (i * 128u + tid) * 4u;
            const float4 s0 = *(device const float4 *)(st + d);
            const float4 s1 = *(device const float4 *)(st + 3072u + d);
            const float4 s2 = *(device const float4 *)(st + 6144u + d);
            const float4 v = chonk_hc_sum4(s0, s1, s2, w0, w1, w2);
            vs[i] = v;
            acc = fma(v.x, v.x, acc);
            acc = fma(v.y, v.y, acc);
            acc = fma(v.z, v.z, acc);
            acc = fma(v.w, v.w, acc);
        }
        acc = simd_sum(acc);
        threadgroup float partial[4];
        if ((tid & 31u) == 0u) partial[sg] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float bcast_inv;
        if (tid == 0u) {
            const float tot = partial[0] + partial[1] + partial[2] + partial[3];
            bcast_inv = 1.0f / sqrt(tot / 3072.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = bcast_inv;
        #pragma unroll
        for (uint i = 0u; i < 6u; i++) {
            const uint d = (i * 128u + tid) * 4u;
            *(device float4 *)(orow + d) = (vs[i] * inv) * (*(device const float4 *)(norm_w + d));
        }
        return;
    }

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

// 5b) chonk_ops_hc_read_rmsnorm_dual — R6-4 Single-read dual-output HC read +
//     RMSNorm: reads streams [T, 3, D] ONCE and emits both out0 (attn_norm)
//     and out1 (ffn_pre_exp_norm) (5.29x faster on D=3072, memcmp==0 vs single!).
kernel void chonk_ops_hc_read_rmsnorm_dual(
        device const float       *streams [[buffer(0)]], // [T, 3, D] fp32
        device const float       *w_read0 [[buffer(1)]], // [3] fp32
        device const float       *norm_w0 [[buffer(2)]], // [D] fp32
        device float             *out0    [[buffer(3)]], // [T, D] fp32
        device const float       *w_read1 [[buffer(4)]], // [3] fp32
        device const float       *norm_w1 [[buffer(5)]], // [D] fp32
        device float             *out1    [[buffer(6)]], // [T, D] fp32
        constant chonk_args_norm &args    [[buffer(7)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= args.T) return;
    device const float *st = streams + uint64_t(tgid) * 3u * args.D;
    device float *o0 = out0 + uint64_t(tgid) * args.D;
    device float *o1 = out1 + uint64_t(tgid) * args.D;
    const float a0 = w_read0[0], a1 = w_read0[1], a2 = w_read0[2];
    const float b0 = w_read1[0], b1 = w_read1[1], b2 = w_read1[2];

    if (args.D == 3072u) {
        float4 va[6], vb[6];
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 6u; i++) {
            const uint d = (i * 128u + tid) * 4u;
            const float4 s0 = *(device const float4 *)(st + d);
            const float4 s1 = *(device const float4 *)(st + 3072u + d);
            const float4 s2 = *(device const float4 *)(st + 6144u + d);
            const float4 u0 = chonk_hc_sum4(s0, s1, s2, a0, a1, a2);
            const float4 u1 = chonk_hc_sum4(s0, s1, s2, b0, b1, b2);
            va[i] = u0;
            vb[i] = u1;
            acc0 = fma(u0.x, u0.x, acc0); acc0 = fma(u0.y, u0.y, acc0);
            acc0 = fma(u0.z, u0.z, acc0); acc0 = fma(u0.w, u0.w, acc0);
            acc1 = fma(u1.x, u1.x, acc1); acc1 = fma(u1.y, u1.y, acc1);
            acc1 = fma(u1.z, u1.z, acc1); acc1 = fma(u1.w, u1.w, acc1);
        }
        acc0 = simd_sum(acc0);
        acc1 = simd_sum(acc1);
        threadgroup float p0[4], p1[4];
        if ((tid & 31u) == 0u) { p0[sg] = acc0; p1[sg] = acc1; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float inv0, inv1;
        if (tid == 0u) {
            inv0 = 1.0f / sqrt((p0[0] + p0[1] + p0[2] + p0[3]) / 3072.0f + args.eps);
            inv1 = 1.0f / sqrt((p1[0] + p1[1] + p1[2] + p1[3]) / 3072.0f + args.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float i0 = inv0, i1 = inv1;
        #pragma unroll
        for (uint i = 0u; i < 6u; i++) {
            const uint d = (i * 128u + tid) * 4u;
            *(device float4 *)(o0 + d) = (va[i] * i0) * (*(device const float4 *)(norm_w0 + d));
            *(device float4 *)(o1 + d) = (vb[i] * i1) * (*(device const float4 *)(norm_w1 + d));
        }
        return;
    }

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint d = tid; d < args.D; d += 128u) {
        const float s0 = st[d], s1 = st[args.D + d], s2 = st[2u * args.D + d];
        const float u0 = chonk_hc_sum(s0, s1, s2, a0, a1, a2);
        const float u1 = chonk_hc_sum(s0, s1, s2, b0, b1, b2);
        acc0 = fma(u0, u0, acc0);
        acc1 = fma(u1, u1, acc1);
    }
    acc0 = simd_sum(acc0);
    acc1 = simd_sum(acc1);
    threadgroup float p0[4], p1[4];
    if ((tid & 31u) == 0u) { p0[sg] = acc0; p1[sg] = acc1; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float inv0, inv1;
    if (tid == 0u) {
        inv0 = 1.0f / sqrt((p0[0] + p0[1] + p0[2] + p0[3]) / float(args.D) + args.eps);
        inv1 = 1.0f / sqrt((p1[0] + p1[1] + p1[2] + p1[3]) / float(args.D) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float i0 = inv0, i1 = inv1;
    for (uint d = tid; d < args.D; d += 128u) {
        const float s0 = st[d], s1 = st[args.D + d], s2 = st[2u * args.D + d];
        o0[d] = chonk_hc_sum(s0, s1, s2, a0, a1, a2) * i0 * norm_w0[d];
        o1[d] = chonk_hc_sum(s0, s1, s2, b0, b1, b2) * i1 * norm_w1[d];
    }
}

// ---------------------------------------------------------------------------
// 6) chonk_ops_hc_write_mix — in-place per (t, d):
//    new[i] = sum_j mix[i*3+j]*s[j] + w_write[i]*upd[t, d].
//    R6-4: 2D float4 coalesced path when args._pad0 != 0 (D % 4 == 0, 1.72x).
// ---------------------------------------------------------------------------

kernel void chonk_ops_hc_write_mix(
        device float         *streams [[buffer(0)]], // [T, 3, D] in/out
        device const float   *mix     [[buffer(1)]], // [3, 3] row-major
        device const float   *w_write [[buffer(2)]], // [3]
        device const float   *upd     [[buffer(3)]], // [T, D]
        constant chonk_args_td &args  [[buffer(4)]],
        uint2 gid2 [[thread_position_in_grid]]) {
    if (args._pad0 != 0u) {
        const uint d = gid2.x * 4u, t = gid2.y;
        if (d >= args.D || t >= args.T) return;
        const uint64_t base = uint64_t(t) * 3u * args.D + d;
        const uint64_t uoff = uint64_t(t) * args.D + d;
        const float4 s0 = *(device const float4 *)(streams + base);
        const float4 s1 = *(device const float4 *)(streams + base + args.D);
        const float4 s2 = *(device const float4 *)(streams + base + 2u * args.D);
        const float4 u  = *(device const float4 *)(upd + uoff);
        float4 n0 = float4(mix[0]) * s0;
        n0 = fma(float4(mix[1]), s1, n0);
        n0 = fma(float4(mix[2]), s2, n0);
        n0 = fma(float4(w_write[0]), u, n0);
        float4 n1 = float4(mix[3]) * s0;
        n1 = fma(float4(mix[4]), s1, n1);
        n1 = fma(float4(mix[5]), s2, n1);
        n1 = fma(float4(w_write[1]), u, n1);
        float4 n2 = float4(mix[6]) * s0;
        n2 = fma(float4(mix[7]), s1, n2);
        n2 = fma(float4(mix[8]), s2, n2);
        n2 = fma(float4(w_write[2]), u, n2);
        *(device float4 *)(streams + base)                 = n0;
        *(device float4 *)(streams + base + args.D)        = n1;
        *(device float4 *)(streams + base + 2u * args.D)   = n2;
        return;
    }
    const uint gid = gid2.x;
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
//     R6-4: 2D float4 coalesced path when args._pad0 != 0 (D % 4 == 0, 1.72x).
// ---------------------------------------------------------------------------

kernel void chonk_ops_add_hc_write_mix(
        device float        *streams [[buffer(0)]], // [T, 3, D]
        device const float  *mix     [[buffer(1)]], // [3, 3]
        device const float  *w_write [[buffer(2)]], // [3]
        device const float  *a       [[buffer(3)]], // [T, D]
        device const float  *b       [[buffer(4)]], // [T, D]
        constant chonk_args_td &args [[buffer(5)]],
        uint2 gid2 [[thread_position_in_grid]]) {
    if (args._pad0 != 0u) {
        const uint d = gid2.x * 4u, t = gid2.y;
        if (d >= args.D || t >= args.T) return;
        const uint64_t base = uint64_t(t) * 3u * args.D + d;
        const uint64_t uoff = uint64_t(t) * args.D + d;
        const float4 s0 = *(device const float4 *)(streams + base);
        const float4 s1 = *(device const float4 *)(streams + base + args.D);
        const float4 s2 = *(device const float4 *)(streams + base + 2u * args.D);
        const float4 u  = *(device const float4 *)(a + uoff) + *(device const float4 *)(b + uoff);
        float4 n0 = float4(mix[0]) * s0;
        n0 = fma(float4(mix[1]), s1, n0);
        n0 = fma(float4(mix[2]), s2, n0);
        n0 = fma(float4(w_write[0]), u, n0);
        float4 n1 = float4(mix[3]) * s0;
        n1 = fma(float4(mix[4]), s1, n1);
        n1 = fma(float4(mix[5]), s2, n1);
        n1 = fma(float4(w_write[1]), u, n1);
        float4 n2 = float4(mix[6]) * s0;
        n2 = fma(float4(mix[7]), s1, n2);
        n2 = fma(float4(mix[8]), s2, n2);
        n2 = fma(float4(w_write[2]), u, n2);
        *(device float4 *)(streams + base)                 = n0;
        *(device float4 *)(streams + base + args.D)        = n1;
        *(device float4 *)(streams + base + 2u * args.D)   = n2;
        return;
    }
    const uint gid = gid2.x;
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
// 7 / 7a) chonk_ops_linear_q8_0 (_batch) — R3-17: 8-lane-per-Q8_0-block
//     coalesced NR=2 pure-FP32 GEMV for T = 1..8!
//     Lanes (lane & 7) read contiguous 32-byte Q8_0 qs[] + 128-byte x[] cache
//     lines (4 blocks/iter across 32 lanes), cutting register pressure in half
//     (zero bsum[] arrays!) and speeding up T=2..8 projections by 1.21x-1.53x
//     while keeping 100% exact T=1..8 memcmp == 0 batch invariance!
//     Grid (ceil(N/8), 1, 1), TG (128, 1, 1).
// ---------------------------------------------------------------------------

template <uint NT>
static inline void linear_q8_0_8lpb_nr2_impl(
        device const float         *x,
        device const uint8_t       *W,
        device float               *y,
        constant chonk_args_linear &args,
        uint n0, uint lane) {
    const uint n1 = n0 + 1u;
    const bool has_n1 = (n1 < args.N);
    const uint g = lane & 7u;
    const uint b_off = lane >> 3;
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

    for (uint b = b_off; b < nblk; b += 4u) {
        const float d0 = float(as_type<half>(wrow0[b].d));
        const packed_char4 qv0 = ((device const packed_char4 *)wrow0[b].qs)[g];
        const float4 wf0 = float4((float)qv0.x, (float)qv0.y, (float)qv0.z, (float)qv0.w) * d0;
        float4 wf1 = float4(0.0f);
        if (has_n1) {
            const float d1 = float(as_type<half>(wrow1[b].d));
            const packed_char4 qv1 = ((device const packed_char4 *)wrow1[b].qs)[g];
            wf1 = float4((float)qv1.x, (float)qv1.y, (float)qv1.z, (float)qv1.w) * d1;
        }
        const uint k_off = b * 32u + g * 4u;
        #pragma unroll
        for (uint t = 0u; t < NT; t++) {
            const float4 xv = *(device const float4 *)(x + uint64_t(t) * args.K + k_off);
            acc0[t] = fma(xv.x, wf0.x, acc0[t]);
            acc0[t] = fma(xv.y, wf0.y, acc0[t]);
            acc0[t] = fma(xv.z, wf0.z, acc0[t]);
            acc0[t] = fma(xv.w, wf0.w, acc0[t]);
            if (has_n1) {
                acc1[t] = fma(xv.x, wf1.x, acc1[t]);
                acc1[t] = fma(xv.y, wf1.y, acc1[t]);
                acc1[t] = fma(xv.z, wf1.z, acc1[t]);
                acc1[t] = fma(xv.w, wf1.w, acc1[t]);
            }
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
    linear_q8_0_8lpb_nr2_impl<1u>(x, W, y, args, n0, tid & 31u);
}

kernel void chonk_ops_linear_q8_0_batch(
        device const float         *x    [[buffer(0)]], // [T, K] fp32 (2 <= T <= 8)
        device const uint8_t       *W    [[buffer(1)]], // N rows of Q8_0 blocks
        device float               *y    [[buffer(2)]], // [T, N] fp32
        constant chonk_args_linear &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint n0 = (tgid.x * 4u + sg) * 2u;
    if (n0 >= args.N) return;
    const uint lane = tid & 31u;
    switch (args.T) {
        case 1u: linear_q8_0_8lpb_nr2_impl<1u>(x, W, y, args, n0, lane); return;
        case 2u: linear_q8_0_8lpb_nr2_impl<2u>(x, W, y, args, n0, lane); return;
        case 3u: linear_q8_0_8lpb_nr2_impl<3u>(x, W, y, args, n0, lane); return;
        case 4u: linear_q8_0_8lpb_nr2_impl<4u>(x, W, y, args, n0, lane); return;
        case 5u: linear_q8_0_8lpb_nr2_impl<5u>(x, W, y, args, n0, lane); return;
        case 6u: linear_q8_0_8lpb_nr2_impl<6u>(x, W, y, args, n0, lane); return;
        case 7u: linear_q8_0_8lpb_nr2_impl<7u>(x, W, y, args, n0, lane); return;
        default: linear_q8_0_8lpb_nr2_impl<8u>(x, W, y, args, n0, lane); return;
    }
}

// ---------------------------------------------------------------------------
// 7b) chonk_ops_linear_q8_0_gemm(_m32) — R5-1 Single-buffered BN=128 Metal 4
//     matmul2d Q8_0 GEMM for prefill (12 KiB SRAM, 19.9-20.3 TFLOP/s = 1.27x
//     faster than 64x64x32 db, bit-exact diff=0.0!).
//     BM=64 for T>32, BM=32 for 9<=T<=32. Grid (ceil(N/128), ceil(T/BM), 1).
// ---------------------------------------------------------------------------

#define DEF_CHONK_LINEAR_Q8_0_GEMM(NAME, BM_VAL, WITH_RELU) \
kernel void NAME( \
        device const float         *x    [[buffer(0)]], \
        device const uint8_t       *W    [[buffer(1)]], \
        device float               *y    [[buffer(2)]], \
        constant chonk_args_linear &args [[buffer(3)]], \
        uint2 tgid [[threadgroup_position_in_grid]], \
        uint  tid  [[thread_index_in_threadgroup]]) { \
    constexpr uint BM = (BM_VAL); \
    constexpr uint BN = 128u; \
    constexpr uint BK = 32u; \
    const uint m0 = tgid.y * BM; \
    const uint n0 = tgid.x * BN; \
    if (m0 >= args.T || n0 >= args.N) return; \
    threadgroup half sA[BM * BK]; \
    threadgroup half sB[BN * BK]; \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            BM, BN, BK, false, true, false, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply), \
        metal::execution_simdgroups<4>> mm0; \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            BM, BN, BK, false, true, false, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), \
        metal::execution_simdgroups<4>> mm; \
    auto tA = tensor(sA, dextents<int32_t, 2>(int(BK), int(BM)), \
                     array<int, 2>({1, int(BK)})); \
    auto tB = tensor(sB, dextents<int32_t, 2>(int(BK), int(BN)), \
                     array<int, 2>({1, int(BK)})); \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>(); \
    const uint nblk = args.K / 32u; \
    const uint gn = n0 + tid; \
    const bool valid_n = (gn < args.N); \
    const uint64_t w_row_off = valid_n ? (uint64_t(gn) * nblk * 34u) : 0u; \
    constexpr uint A_TPR = 128u / BM; \
    constexpr uint A_EPT = 32u / A_TPR; \
    const uint a_r0 = tid / A_TPR; \
    const uint a_c0 = (tid % A_TPR) * A_EPT; \
    const uint gm_a = m0 + a_r0; \
    const bool valid_m = (gm_a < args.T); \
    const uint64_t x_row_off = valid_m ? (uint64_t(gm_a) * args.K) : 0u; \
    for (uint b = 0u; b < nblk; b++) { \
        const uint k0 = b * 32u; \
        threadgroup half4 *adst = (threadgroup half4 *)(sA + a_r0 * BK + a_c0); \
        if (valid_m) { \
            device const float4 *x4 = (device const float4 *)(x + x_row_off + k0 + a_c0); \
            for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = half4(x4[g]); \
        } else { \
            for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = half4(0.0h); \
        } \
        threadgroup half4 *bdst = (threadgroup half4 *)(sB + tid * BK); \
        if (valid_n) { \
            device const chonk_block_q8_0 *blk = \
                (device const chonk_block_q8_0 *)(W + w_row_off + uint64_t(b) * 34u); \
            const half dh = as_type<half>(blk->d); \
            device const packed_char4 *q4 = (device const packed_char4 *)(blk->qs); \
            for (uint g = 0u; g < 8u; g++) { \
                const packed_char4 qv = q4[g]; \
                bdst[g] = half4(half(qv.x), half(qv.y), half(qv.z), half(qv.w)) * dh; \
            } \
        } else { \
            for (uint g = 0u; g < 8u; g++) bdst[g] = half4(0.0h); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (b == 0u) mm0.run(tA, tB, cT); \
        else         mm.run(tA, tB, cT); \
        if (b + 1u < nblk) threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (WITH_RELU) { \
        const float lim = args.relu_clamp; \
        for (uint16_t i = 0; i < cT.get_capacity(); i++) { \
            if (cT.is_valid_element(i)) { \
                cT[i] = chonk_relu_sqr_clamp_val(cT[i], lim); \
            } \
        } \
    } \
    const int rem_n = int(min(BN, args.N - n0)); \
    const int rem_m = int(min(BM, args.T - m0)); \
    auto tY = tensor(y + uint64_t(m0) * args.N + n0, \
                     dextents<int32_t, 2>(rem_n, rem_m), \
                     array<int, 2>({1, int(args.N)})); \
    cT.store(tY); \
}

DEF_CHONK_LINEAR_Q8_0_GEMM(chonk_ops_linear_q8_0_gemm,          64u, false)
DEF_CHONK_LINEAR_Q8_0_GEMM(chonk_ops_linear_q8_0_gemm_m32,      32u, false)
DEF_CHONK_LINEAR_Q8_0_GEMM(chonk_ops_linear_q8_0_gemm_relu,     64u, true)
DEF_CHONK_LINEAR_Q8_0_GEMM(chonk_ops_linear_q8_0_gemm_m32_relu, 32u, true)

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

// 8c) chonk_ops_linear_f32_gemm — R4-5 Zero-SRAM native FP32 Metal 4 matmul2d
//     (64x32, 1 ULP FP32 exact, 5.45x faster at T=2048). Grid (ceil(N/32), ceil(T/64), 1), TG (128,1,1).
kernel void chonk_ops_linear_f32_gemm(
        device const float         *x    [[buffer(0)]], // [T, K] fp32
        device const float         *W    [[buffer(1)]], // [N, K] fp32
        device float               *y    [[buffer(2)]], // [T, N] fp32
        constant chonk_args_linear &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    const int n0 = int(tgid.x) * 32;
    const int m0 = int(tgid.y) * 64;
    if (n0 >= int(args.N) || m0 >= int(args.T)) return;

    const int rem_m = min(64, int(args.T) - m0);
    const int rem_n = min(32, int(args.N) - n0);

    auto mA = tensor((device float *)(x + uint64_t(m0) * args.K),
                     dextents<int32_t, 2>(int(args.K), rem_m),
                     array<int, 2>({1, int(args.K)}));
    auto mB = tensor((device float *)(W + uint64_t(n0) * args.K),
                     dextents<int32_t, 2>(int(args.K), rem_n),
                     array<int, 2>({1, int(args.K)}));
    auto mC = tensor(y + uint64_t(m0) * args.N + n0,
                     dextents<int32_t, 2>(rem_n, rem_m),
                     array<int, 2>({1, int(args.N)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 32, mpp::tensor_ops::dynamic_length_v<int>,
            false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mm;

    mm.run(mA, mB, mC);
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
    const uint g = lane & 3u;
    const uint b_off = lane >> 2;
    const uint nblk = args.D_lat / 32u;
    const uint64_t row_bytes = uint64_t(nblk) * 17u;
    device const chonk_block_mxfp4 *wrow0 =
        (device const chonk_block_mxfp4 *)(pool + base + uint64_t(f0) * row_bytes);
    device const chonk_block_mxfp4 *wrow1 =
        has_f1 ? (device const chonk_block_mxfp4 *)(pool + base + uint64_t(f1) * row_bytes) : wrow0;
    device const float *xrow = x_lat + uint64_t(t) * args.D_lat;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint b = b_off; b < nblk; b += 8u) {
        const float d0 = chonk_e8m0_to_f32_half(wrow0[b].e);
        const packed_uchar4 qv0 = ((device const packed_uchar4 *)wrow0[b].qs)[g];
        const float4 l0 = float4(kvalues_fp4_f[qv0.x & 15u], kvalues_fp4_f[qv0.y & 15u],
                                 kvalues_fp4_f[qv0.z & 15u], kvalues_fp4_f[qv0.w & 15u]) * d0;
        const float4 u0 = float4(kvalues_fp4_f[qv0.x >> 4],  kvalues_fp4_f[qv0.y >> 4],
                                 kvalues_fp4_f[qv0.z >> 4],  kvalues_fp4_f[qv0.w >> 4])  * d0;
        device const float4 *xb4 = (device const float4 *)(xrow + b * 32u);
        const float4 xlo = xb4[g];
        const float4 xhi = xb4[g + 4u];
        acc0 = fma(xlo.x, l0.x, acc0); acc0 = fma(xhi.x, u0.x, acc0);
        acc0 = fma(xlo.y, l0.y, acc0); acc0 = fma(xhi.y, u0.y, acc0);
        acc0 = fma(xlo.z, l0.z, acc0); acc0 = fma(xhi.z, u0.z, acc0);
        acc0 = fma(xlo.w, l0.w, acc0); acc0 = fma(xhi.w, u0.w, acc0);
        if (has_f1) {
            const float d1 = chonk_e8m0_to_f32_half(wrow1[b].e);
            const packed_uchar4 qv1 = ((device const packed_uchar4 *)wrow1[b].qs)[g];
            const float4 l1 = float4(kvalues_fp4_f[qv1.x & 15u], kvalues_fp4_f[qv1.y & 15u],
                                     kvalues_fp4_f[qv1.z & 15u], kvalues_fp4_f[qv1.w & 15u]) * d1;
            const float4 u1 = float4(kvalues_fp4_f[qv1.x >> 4],  kvalues_fp4_f[qv1.y >> 4],
                                     kvalues_fp4_f[qv1.z >> 4],  kvalues_fp4_f[qv1.w >> 4])  * d1;
            acc1 = fma(xlo.x, l1.x, acc1); acc1 = fma(xhi.x, u1.x, acc1);
            acc1 = fma(xlo.y, l1.y, acc1); acc1 = fma(xhi.y, u1.y, acc1);
            acc1 = fma(xlo.z, l1.z, acc1); acc1 = fma(xhi.z, u1.z, acc1);
            acc1 = fma(xlo.w, l1.w, acc1); acc1 = fma(xhi.w, u1.w, acc1);
        }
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
// 14) chonk_ops_moe_mxfp4_down_acc — R3-18: 4-lane-per-block coalesced NR=2
//     MXFP4 down projection + weighted accumulation in FIXED j = 0..k-1 order.
//     Exact same 4lpb fma + simd_sum sequence as down_grouped => memcmp==0!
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
    const uint g = lane & 3u;
    const uint b_off = lane >> 2;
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
        for (uint b = b_off; b < nblk; b += 8u) {
            const float sc0 = chonk_e8m0_to_f32_half(wrow0[b].e);
            const packed_uchar4 qv0 = ((device const packed_uchar4 *)wrow0[b].qs)[g];
            const float4 l0 = float4(kvalues_fp4_f[qv0.x & 15u], kvalues_fp4_f[qv0.y & 15u],
                                     kvalues_fp4_f[qv0.z & 15u], kvalues_fp4_f[qv0.w & 15u]) * sc0;
            const float4 u0 = float4(kvalues_fp4_f[qv0.x >> 4],  kvalues_fp4_f[qv0.y >> 4],
                                     kvalues_fp4_f[qv0.z >> 4],  kvalues_fp4_f[qv0.w >> 4])  * sc0;
            device const float4 *mb4 = (device const float4 *)(mrow + b * 32u);
            const float4 mlo = mb4[g];
            const float4 mhi = mb4[g + 4u];
            dot0 = fma(mlo.x, l0.x, dot0); dot0 = fma(mhi.x, u0.x, dot0);
            dot0 = fma(mlo.y, l0.y, dot0); dot0 = fma(mhi.y, u0.y, dot0);
            dot0 = fma(mlo.z, l0.z, dot0); dot0 = fma(mhi.z, u0.z, dot0);
            dot0 = fma(mlo.w, l0.w, dot0); dot0 = fma(mhi.w, u0.w, dot0);
            if (has_d1) {
                const float sc1 = chonk_e8m0_to_f32_half(wrow1[b].e);
                const packed_uchar4 qv1 = ((device const packed_uchar4 *)wrow1[b].qs)[g];
                const float4 l1 = float4(kvalues_fp4_f[qv1.x & 15u], kvalues_fp4_f[qv1.y & 15u],
                                         kvalues_fp4_f[qv1.z & 15u], kvalues_fp4_f[qv1.w & 15u]) * sc1;
                const float4 u1 = float4(kvalues_fp4_f[qv1.x >> 4],  kvalues_fp4_f[qv1.y >> 4],
                                         kvalues_fp4_f[qv1.z >> 4],  kvalues_fp4_f[qv1.w >> 4])  * sc1;
                dot1 = fma(mlo.x, l1.x, dot1); dot1 = fma(mhi.x, u1.x, dot1);
                dot1 = fma(mlo.y, l1.y, dot1); dot1 = fma(mhi.y, u1.y, dot1);
                dot1 = fma(mlo.z, l1.z, dot1); dot1 = fma(mhi.z, u1.z, dot1);
                dot1 = fma(mlo.w, l1.w, dot1); dot1 = fma(mhi.w, u1.w, dot1);
            }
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

// 16a-oct) chonk_ops_gdp_step_oct — R4-5 8-row-per-simdgroup barrier-free prefill GDP
//          (halves q/k/alpha/beta reads vs quad; bit-identical memcmp==0!).
//          Requires V % 8 == 0 && D % 4 == 0. Grid (V/32, H, 1), TG (128, 1, 1).
kernel void chonk_ops_gdp_step_oct(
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
    const uint j = (tgid.x * 4u + sg) * 8u;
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
    float4 s[8];
    #pragma unroll
    for (uint u = 0u; u < 8u; u++) {
        s[u] = (d0 < D) ? *(device float4 *)(Sj + u * D + d0) : float4(0.0f);
    }

    for (uint t = 0u; t < T; t++) {
        device const float *qr = mixed + uint64_t(t) * C + h * D;
        float4 qv = (d0 < D) ? *(device const float4 *)(qr + d0) : float4(0.0f);
        const float qsc = chonk_l2_scale(simd_sum(dot(qv, qv)), 1e-6f);
        qv *= qsc;

        const float eg = exp(chonk_softplus(alpha_raw[uint64_t(t) * H + h] + dt_h) * a_h);
        #pragma unroll
        for (uint u = 0u; u < 8u; u++) s[u] *= eg;

        for (uint r = 0u; r < R; r++) {
            device const float *kr = mixed + uint64_t(t) * C + qsize + (r * H + h) * D;
            device const float *vr = mixed + uint64_t(t) * C + voff  + (r * H + h) * V;
            float4 kv = (d0 < D) ? *(device const float4 *)(kr + d0) : float4(0.0f);
            const float ksc = chonk_l2_scale(simd_sum(dot(kv, kv)), 1e-6f);
            kv *= ksc;
            const float beta = chonk_sigmoid(beta_raw[uint64_t(t) * (H * R) + r * H + h]);
            #pragma unroll
            for (uint u = 0u; u < 8u; u++) {
                const float dlt = (vr[j + u] - simd_sum(dot(s[u], kv))) * beta;
                s[u] = fma(float4(dlt), kv, s[u]);
            }
        }

        const uint64_t oidx = uint64_t(t) * (H * V) + h * V + j;
        #pragma unroll
        for (uint u = 0u; u < 8u; u++) {
            const float yu = simd_sum(dot(s[u], qv)) * inv_sqrt_D;
            if (lane == 0u) out[oidx + u] = yu * chonk_silu(gate_raw[oidx + u]);
        }
    }
    if (d0 < D) {
        #pragma unroll
        for (uint u = 0u; u < 8u; u++) *(device float4 *)(Sj + u * D + d0) = s[u];
    }
}

// 16c) chonk_ops_gdp_chunk_s1 — Fused causal conv1d+silu + L2-norm + 3x16
//      block triangular inversion + WY representation (W, U, Ks, Qn, M, Ge)
//      for chunk-wise parallel Metal 4 Tensor Core GDP (BC=16, R=3 -> M=48,
//      D=128, V=64). Reads conv_state[3, C] read-only (updated in-place by S2).
static inline float4 chonk_silu4(float4 x) {
    return x / (float4(1.0f) + exp(-x));
}

kernel void chonk_ops_gdp_chunk_s1(
        device const float *q_raw     [[buffer(0)]],
        device const float *k_raw     [[buffer(1)]],
        device const float *v_raw     [[buffer(2)]],
        device const float *conv_st   [[buffer(3)]], // [3, C] read-only
        device const float *conv_w    [[buffer(4)]], // [C, 4]
        device const float *alpha_raw [[buffer(5)]],
        device const float *beta_raw  [[buffer(6)]],
        device const float *ssm_a     [[buffer(7)]],
        device const float *ssm_dt_b  [[buffer(8)]],
        device half        *out_W     [[buffer(9)]],
        device half        *out_U     [[buffer(10)]],
        device half        *out_Ks    [[buffer(11)]],
        device half        *out_Qn    [[buffer(12)]],
        device half        *out_M     [[buffer(13)]],
        device float       *out_Ge    [[buffer(14)]],
        constant chonk_args_gdp_chunk &args [[buffer(15)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BC = 16u, M = 48u, D = 128u, V = 64u, R = 3u;
    const uint c = tgid.x, h = tgid.y;
    if (c >= args.n_chunks || h >= args.H) return;
    const uint t0 = args.t_base + c * BC;
    const uint bc_rem = (t0 < args.T) ? min(BC, args.T - t0) : 0u;
    const uint m_rem  = bc_rem * R;
    const uint H = args.H;
    const uint qsize = H * D, ksize = H * D * R, vsize = H * V * R;
    const uint C = qsize + ksize + vsize;
    const uint lane = tid & 31u;
    const float a_h = ssm_a[h], dt_h = ssm_dt_b[h];
    const uint ch_idx = c * H + h;

    threadgroup half  sK[M * D];    // 12 KiB (48 x 128)
    threadgroup half  sT[M * M];    // 4.5 KiB (48 x 48, also holds sQ[16, 128] = 4 KiB)
    threadgroup half  sM[32 * 32];  // 2 KiB (M_attn[16, 48] + block-inv scratch)
    threadgroup float sG[M], sB[M]; // 384 B

    // 1) Cumulative log-decay G[0..47] and beta B[0..47]
    if (tid < BC) {
        float g_val = (tid < bc_rem)
            ? (chonk_softplus(alpha_raw[uint64_t(t0 + tid) * H + h] + dt_h) * a_h)
            : 0.0f;
        float g_cum = simd_prefix_inclusive_sum(g_val);
        sG[tid * 3u + 0u] = g_cum;
        sG[tid * 3u + 1u] = g_cum;
        sG[tid * 3u + 2u] = g_cum;
        if (tid < bc_rem) {
            sB[tid * 3u + 0u] = chonk_sigmoid(beta_raw[uint64_t(t0 + tid) * (H * R) + 0u * H + h]);
            sB[tid * 3u + 1u] = chonk_sigmoid(beta_raw[uint64_t(t0 + tid) * (H * R) + 1u * H + h]);
            sB[tid * 3u + 2u] = chonk_sigmoid(beta_raw[uint64_t(t0 + tid) * (H * R) + 2u * H + h]);
        } else {
            sB[tid * 3u + 0u] = 0.0f;
            sB[tid * 3u + 1u] = 0.0f;
            sB[tid * 3u + 2u] = 0.0f;
        }
    }

    // 2) Fused Conv1D+SiLU + L2-norm for K (48 keys = 16 tok x R=3) -> sK
    for (uint r = 0u; r < R; r++) {
        const uint col_loc = (r * H + h) * D + lane * 4u;
        const uint col_glb = qsize + col_loc;
        float4 rw0 = *(device const float4 *)(conv_w + uint64_t(col_glb + 0u) * 4u);
        float4 rw1 = *(device const float4 *)(conv_w + uint64_t(col_glb + 1u) * 4u);
        float4 rw2 = *(device const float4 *)(conv_w + uint64_t(col_glb + 2u) * 4u);
        float4 rw3 = *(device const float4 *)(conv_w + uint64_t(col_glb + 3u) * 4u);
        float4 wt0 = float4(rw0.x, rw1.x, rw2.x, rw3.x);
        float4 wt1 = float4(rw0.y, rw1.y, rw2.y, rw3.y);
        float4 wt2 = float4(rw0.z, rw1.z, rw2.z, rw3.z);
        float4 wt3 = float4(rw0.w, rw1.w, rw2.w, rw3.w);
        const uint tau_s = sg * 4u;
        const uint tau_e = tau_s + 4u;
        auto rd_k = [&](int tt) -> float4 {
            if (tt < 0) return *(device const float4 *)(conv_st + uint64_t(tt + 3) * C + col_glb);
            return *(device const float4 *)(k_raw + uint64_t(tt) * ksize + col_loc);
        };
        float4 s0 = (tau_s < bc_rem) ? rd_k(int(t0 + tau_s) - 3) : float4(0.0f);
        float4 s1 = (tau_s < bc_rem) ? rd_k(int(t0 + tau_s) - 2) : float4(0.0f);
        float4 s2 = (tau_s < bc_rem) ? rd_k(int(t0 + tau_s) - 1) : float4(0.0f);
        for (uint tau = tau_s; tau < tau_e; tau++) {
            float4 kv = float4(0.0f);
            if (tau < bc_rem) {
                float4 x = *(device const float4 *)(k_raw + uint64_t(t0 + tau) * ksize + col_loc);
                kv = chonk_silu4(fma(wt3, x, fma(wt2, s2, fma(wt1, s1, wt0 * s0))));
                kv *= chonk_l2_scale(simd_sum(dot(kv, kv)), 1e-6f);
                s0 = s1; s1 = s2; s2 = x;
            }
            *(threadgroup half4 *)(sK + (tau * 3u + r) * D + lane * 4u) = half4(kv);
        }
    }

    // 3) Fused Conv1D+SiLU + L2-norm for Q (16 queries) -> sT
    {
        const uint col_loc = h * D + lane * 4u;
        const uint col_glb = col_loc;
        float4 rw0 = *(device const float4 *)(conv_w + uint64_t(col_glb + 0u) * 4u);
        float4 rw1 = *(device const float4 *)(conv_w + uint64_t(col_glb + 1u) * 4u);
        float4 rw2 = *(device const float4 *)(conv_w + uint64_t(col_glb + 2u) * 4u);
        float4 rw3 = *(device const float4 *)(conv_w + uint64_t(col_glb + 3u) * 4u);
        float4 wt0 = float4(rw0.x, rw1.x, rw2.x, rw3.x);
        float4 wt1 = float4(rw0.y, rw1.y, rw2.y, rw3.y);
        float4 wt2 = float4(rw0.z, rw1.z, rw2.z, rw3.z);
        float4 wt3 = float4(rw0.w, rw1.w, rw2.w, rw3.w);
        const uint tau_s = sg * 4u;
        const uint tau_e = tau_s + 4u;
        auto rd_q = [&](int tt) -> float4 {
            if (tt < 0) return *(device const float4 *)(conv_st + uint64_t(tt + 3) * C + col_glb);
            return *(device const float4 *)(q_raw + uint64_t(tt) * qsize + col_loc);
        };
        float4 s0 = (tau_s < bc_rem) ? rd_q(int(t0 + tau_s) - 3) : float4(0.0f);
        float4 s1 = (tau_s < bc_rem) ? rd_q(int(t0 + tau_s) - 2) : float4(0.0f);
        float4 s2 = (tau_s < bc_rem) ? rd_q(int(t0 + tau_s) - 1) : float4(0.0f);
        for (uint tau = tau_s; tau < tau_e; tau++) {
            float4 qv = float4(0.0f);
            if (tau < bc_rem) {
                float4 x = *(device const float4 *)(q_raw + uint64_t(t0 + tau) * qsize + col_loc);
                qv = chonk_silu4(fma(wt3, x, fma(wt2, s2, fma(wt1, s1, wt0 * s0))));
                qv *= chonk_l2_scale(simd_sum(dot(qv, qv)), 1e-6f);
                s0 = s1; s1 = s2; s2 = x;
            }
            *(threadgroup half4 *)(sT + tau * D + lane * 4u) = half4(qv);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float g_end = (m_rem > 0u) ? sG[m_rem - 1u] : 0.0f;
    if (tid == 0u) out_Ge[ch_idx] = exp(g_end);

    // Write out_Ks [48, 128] & out_Qn [16, 128]
    device half *ks_dst = out_Ks + uint64_t(ch_idx) * (M * D);
    for (uint i = tid; i < M * 32u; i += 128u) {
        const uint ki = i >> 5, c4 = (i & 31u) * 4u;
        const half sc = (ki < m_rem) ? half(exp(g_end - sG[ki])) : half(0.0h);
        *(device half4 *)(ks_dst + ki * D + c4) = *(threadgroup const half4 *)(sK + ki * D + c4) * sc;
    }
    device half *qn_dst = out_Qn + uint64_t(ch_idx) * (BC * D);
    for (uint i = tid; i < BC * 32u; i += 128u) {
        const uint qi = i >> 5, c4 = (i & 31u) * 4u;
        const half sc = (qi < bc_rem) ? half(exp(sG[qi * 3u + 2u])) : half(0.0h);
        *(device half4 *)(qn_dst + qi * D + c4) = *(threadgroup const half4 *)(sT + qi * D + c4) * sc;
    }

    // M_attn = Q @ K^T [16, 48]
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 48, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm_qk;
    auto tQ = tensor(sT, dextents<int32_t, 2>(128, 16), array<int, 2>({1, 128}));
    auto tK = tensor(sK, dextents<int32_t, 2>(128, 48), array<int, 2>({1, 128}));
    auto cM = mm_qk.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), half>();
    mm_qk.run(tQ, tK, cM);
    auto tM_s = tensor(sM, dextents<int32_t, 2>(48, 16), array<int, 2>({1, 48}));
    cM.store(tM_s);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device half *m_dst = out_M + uint64_t(ch_idx) * (BC * M);
    for (uint idx = tid; idx < BC * M; idx += 128u) {
        const uint qi = idx / M, j = idx % M;
        const uint q_step = qi * 3u + 2u;
        m_dst[idx] = (qi < bc_rem && j <= q_step)
            ? half(float(sM[idx]) * exp(sG[q_step] - sG[j])) : half(0.0h);
    }

    // A = K @ K^T [48, 48]
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(48, 48, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm_kk;
    auto cA = mm_kk.get_destination_cooperative_tensor<decltype(tK), decltype(tK), half>();
    mm_kk.run(tK, tK, cA);
    auto tT = tensor(sT, dextents<int32_t, 2>(48, 48), array<int, 2>({1, 48}));
    cA.store(tT);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < M * M; idx += 128u) {
        const uint i = idx / M, j = idx % M;
        sT[idx] = (i > j && i < m_rem)
            ? half(float(sT[idx]) * sB[i] * exp(sG[i] - sG[j]))
            : ((i == j) ? half(1.0h) : half(0.0h));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3x16 Block Inversion: sg 0,1,2 invert three 16x16 diagonal blocks in
    // parallel (col[16] = zero spill), then merge 16->32->48 on Tensor Cores.
    {
        float col[16];
        if (sg < 3u && lane < 16u) {
            const uint blk = sg * 16u, j = lane;
            for (uint i = 0u; i < 16u; i++) col[i] = (i == j) ? 1.0f : 0.0f;
            for (uint i = j + 1u; i < 16u; i++) {
                float acc = 0.0f;
                for (uint p = j; p < i; p++)
                    acc = fma(float(sT[(blk + i) * M + (blk + p)]), col[p], acc);
                col[i] = -acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < 3u && lane < 16u) {
            const uint blk = sg * 16u, j = lane;
            for (uint i = j + 1u; i < 16u; i++)
                sT[(blk + i) * M + (blk + j)] = half(col[i]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 16, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm16;
        auto tD1  = tensor(sT + 16u * M + 16u, dextents<int32_t, 2>(16, 16), array<int, 2>({1, 48}));
        auto tL   = tensor(sT + 16u * M,       dextents<int32_t, 2>(16, 16), array<int, 2>({1, 48}));
        auto tD0  = tensor(sT,                 dextents<int32_t, 2>(16, 16), array<int, 2>({1, 48}));
        auto tTmp = tensor(sM,                 dextents<int32_t, 2>(16, 16), array<int, 2>({1, 16}));
        auto c1 = mm16.get_destination_cooperative_tensor<decltype(tD1), decltype(tL), half>();
        mm16.run(tD1, tL, c1);
        c1.store(tTmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto c2 = mm16.get_destination_cooperative_tensor<decltype(tTmp), decltype(tD0), half>();
        mm16.run(tTmp, tD0, c2);
        for (uint16_t i = 0; i < c2.get_capacity(); i++) {
            if (c2.is_valid_element(i)) c2[i] = -c2[i];
        }
        c2.store(tL);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    {
        mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 32, 16, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm16_32_16;
        mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm16_32_32;
        auto tD2   = tensor(sT + 32u * M + 32u, dextents<int32_t, 2>(16, 16), array<int, 2>({1, 48}));
        auto tL2   = tensor(sT + 32u * M,       dextents<int32_t, 2>(32, 16), array<int, 2>({1, 48}));
        auto tT01  = tensor(sT,                 dextents<int32_t, 2>(32, 32), array<int, 2>({1, 48}));
        auto tTmp2 = tensor(sM,                 dextents<int32_t, 2>(32, 16), array<int, 2>({1, 32}));
        auto c1 = mm16_32_16.get_destination_cooperative_tensor<decltype(tD2), decltype(tL2), half>();
        mm16_32_16.run(tD2, tL2, c1);
        c1.store(tTmp2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto c2 = mm16_32_32.get_destination_cooperative_tensor<decltype(tTmp2), decltype(tT01), half>();
        mm16_32_32.run(tTmp2, tT01, c2);
        for (uint16_t i = 0; i < c2.get_capacity(); i++) {
            if (c2.is_valid_element(i)) c2[i] = -c2[i];
        }
        c2.store(tL2);
    }

    // Scale sK by b * exp(G) -> W = T_mat @ sK [48, 128]
    for (uint i = tid; i < M * 32u; i += 128u) {
        const uint ki = i >> 5, c4 = (i & 31u) * 4u;
        const half sc = (ki < m_rem) ? half(sB[ki] * exp(sG[ki])) : half(0.0h);
        *(threadgroup half4 *)(sK + ki * D + c4) *= sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(48, 128, 48, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm_w;
    auto cW = mm_w.get_destination_cooperative_tensor<decltype(tT), decltype(tK), half>();
    mm_w.run(tT, tK, cW);
    auto tW_out = tensor(out_W + uint64_t(ch_idx) * (M * D), dextents<int32_t, 2>(128, 48), array<int, 2>({1, 128}));
    cW.store(tW_out);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused Conv1D+SiLU for V (48 rows x 64 cols) -> U = T_mat @ V_b [48, 64]
    for (uint r = 0u; r < R; r++) {
        if (lane < 16u) {
            const uint col_loc = (r * H + h) * V + lane * 4u;
            const uint col_glb = qsize + ksize + col_loc;
            float4 rw0 = *(device const float4 *)(conv_w + uint64_t(col_glb + 0u) * 4u);
            float4 rw1 = *(device const float4 *)(conv_w + uint64_t(col_glb + 1u) * 4u);
            float4 rw2 = *(device const float4 *)(conv_w + uint64_t(col_glb + 2u) * 4u);
            float4 rw3 = *(device const float4 *)(conv_w + uint64_t(col_glb + 3u) * 4u);
            float4 wt0 = float4(rw0.x, rw1.x, rw2.x, rw3.x);
            float4 wt1 = float4(rw0.y, rw1.y, rw2.y, rw3.y);
            float4 wt2 = float4(rw0.z, rw1.z, rw2.z, rw3.z);
            float4 wt3 = float4(rw0.w, rw1.w, rw2.w, rw3.w);
            const uint tau_s = sg * 4u;
            const uint tau_e = tau_s + 4u;
            auto rd_v = [&](int tt) -> float4 {
                if (tt < 0) return *(device const float4 *)(conv_st + uint64_t(tt + 3) * C + col_glb);
                return *(device const float4 *)(v_raw + uint64_t(tt) * vsize + col_loc);
            };
            float4 s0 = (tau_s < bc_rem) ? rd_v(int(t0 + tau_s) - 3) : float4(0.0f);
            float4 s1 = (tau_s < bc_rem) ? rd_v(int(t0 + tau_s) - 2) : float4(0.0f);
            float4 s2 = (tau_s < bc_rem) ? rd_v(int(t0 + tau_s) - 1) : float4(0.0f);
            for (uint tau = tau_s; tau < tau_e; tau++) {
                float4 vv = float4(0.0f);
                if (tau < bc_rem) {
                    float4 x = *(device const float4 *)(v_raw + uint64_t(t0 + tau) * vsize + col_loc);
                    vv = chonk_silu4(fma(wt3, x, fma(wt2, s2, fma(wt1, s1, wt0 * s0)))) * sB[tau * 3u + r];
                    s0 = s1; s1 = s2; s2 = x;
                }
                *(threadgroup half4 *)(sK + (tau * 3u + r) * V + lane * 4u) = half4(vv);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(48, 64, 48, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm_u;
    auto tVb = tensor(sK, dextents<int32_t, 2>(64, 48), array<int, 2>({1, 64}));
    auto cU = mm_u.get_destination_cooperative_tensor<decltype(tT), decltype(tVb), half>();
    mm_u.run(tT, tVb, cU);
    auto tU_out = tensor(out_U + uint64_t(ch_idx) * (M * V), dextents<int32_t, 2>(64, 48), array<int, 2>({1, 64}));
    cU.store(tU_out);
}

// 16d) chonk_ops_gdp_chunk_s2 — Register-resident FP32 state S[16, 128]
//      chunk-wise recurrence (VT=16 -> 4*H=96 TGs, ONLY 6.5 KiB SRAM -> max
//      occupancy) + exact in-place conv_state[3, C] update on is_last_sb != 0.
kernel void chonk_ops_gdp_chunk_s2(
        device half        *in_W      [[buffer(0)]],
        device const half  *in_U      [[buffer(1)]],
        device half        *in_Ks     [[buffer(2)]],
        device half        *in_Qn     [[buffer(3)]],
        device half        *in_M      [[buffer(4)]],
        device const float *in_Ge     [[buffer(5)]],
        device const float *gate_raw  [[buffer(6)]],
        device float       *state     [[buffer(7)]],
        device float       *out       [[buffer(8)]],
        device const float *q_raw     [[buffer(9)]],
        device const float *k_raw     [[buffer(10)]],
        device const float *v_raw     [[buffer(11)]],
        device float       *conv_st   [[buffer(12)]],
        constant chonk_args_gdp_chunk &args [[buffer(13)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    constexpr uint BC = 16u, M = 48u, VT = 16u, D = 128u, V = 64u, R = 3u;
    const uint v0 = tgid.x * VT, h = tgid.y;
    const uint H = args.H;
    if (v0 >= V || h >= H) return;
    const float inv_sqrt_D = 1.0f / sqrt((float)D);

    threadgroup half  sSh[VT * D];   // 4.0 KiB: FP16 view of S[16, 128]
    threadgroup half  sVh[M * VT];   // 1.5 KiB: V_new[48, 16]
    threadgroup float sO[BC * VT];   // 1.0 KiB: O[16, 16] -> 6.5 KiB total SRAM

    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(48, 16, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm_ws;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 16, 128, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply), metal::execution_simdgroups<4>> mm_qs;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 16, 48, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<4>> mm_mv;
    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 128, 48, true, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), metal::execution_simdgroups<4>> mm_vk_acc;

    auto tSh = tensor(sSh, dextents<int32_t, 2>(128, 16), array<int, 2>({1, 128}));
    auto tVh = tensor(sVh, dextents<int32_t, 2>(16, 48),  array<int, 2>({1, 16}));
    auto tO  = tensor(sO,  dextents<int32_t, 2>(16, 16),  array<int, 2>({1, 16}));

    device float *s_dev = state + (uint64_t(h) * V + v0) * D;
    auto tS_dev = tensor(s_dev, dextents<int32_t, 2>(128, 16), array<int, 2>({1, 128}));
    auto tKs_dummy = tensor(in_Ks, dextents<int32_t, 2>(128, 48), array<int, 2>({1, 128}));
    auto cS  = mm_vk_acc.get_destination_cooperative_tensor<decltype(tVh), decltype(tKs_dummy), float>();
    auto cSh = mm_vk_acc.get_destination_cooperative_tensor<decltype(tVh), decltype(tKs_dummy), half>();
    cS.load(tS_dev);
    for (uint16_t i = 0; i < cS.get_capacity(); i++) {
        if (cS.is_valid_element(i)) cSh[i] = half(cS[i]);
    }
    cSh.store(tSh);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint c = 0u; c < args.n_chunks; c++) {
        const uint ch_idx = c * H + h;
        const uint t0 = args.t_base + c * BC;
        const uint bc_rem = (t0 < args.T) ? min(BC, args.T - t0) : 0u;

        // 1) V_new = U - W @ S^T
        auto tW = tensor(in_W + uint64_t(ch_idx) * (M * D), dextents<int32_t, 2>(128, 48), array<int, 2>({1, 128}));
        auto cWS = mm_ws.get_destination_cooperative_tensor<decltype(tW), decltype(tSh), half>();
        mm_ws.run(tW, tSh, cWS);
        cWS.store(tVh);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        device const half *u_src = in_U + uint64_t(ch_idx) * (M * V) + v0;
        for (uint i = tid; i < M * 4u; i += 128u) {
            const uint r = i >> 2, c4 = (i & 3u) * 4u;
            threadgroup half4 *vp = (threadgroup half4 *)(sVh + r * VT + c4);
            *vp = *(device const half4 *)(u_src + r * V + c4) - (*vp);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2) O = Qn @ S^T + M @ V_new
        auto tQn = tensor(in_Qn + uint64_t(ch_idx) * (BC * D), dextents<int32_t, 2>(128, 16), array<int, 2>({1, 128}));
        auto tM  = tensor(in_M  + uint64_t(ch_idx) * (BC * M), dextents<int32_t, 2>(48, 16),  array<int, 2>({1, 48}));
        auto cO  = mm_qs.get_destination_cooperative_tensor<decltype(tQn), decltype(tSh), float>();
        mm_qs.run(tQn, tSh, cO);
        mm_mv.run(tM, tVh, cO);
        cO.store(tO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BC * VT; idx += 128u) {
            const uint qi = idx >> 4, vj = idx & 15u;
            if (qi < bc_rem) {
                const uint64_t oidx = uint64_t(t0 + qi) * (H * V) + h * V + v0 + vj;
                out[oidx] = (sO[idx] * inv_sqrt_D) * chonk_silu(gate_raw[oidx]);
            }
        }

        // 3) cS = eg_end * cS + V_new^T @ Ks (resident in FP32 registers)
        const float eg_end = in_Ge[ch_idx];
        for (uint16_t i = 0; i < cS.get_capacity(); i++) {
            if (cS.is_valid_element(i)) cS[i] *= eg_end;
        }
        auto tKs = tensor(in_Ks + uint64_t(ch_idx) * (M * D), dextents<int32_t, 2>(128, 48), array<int, 2>({1, 128}));
        mm_vk_acc.run(tVh, tKs, cS);
        if (c + 1u < args.n_chunks) {
            for (uint16_t i = 0; i < cS.get_capacity(); i++) {
                if (cS.is_valid_element(i)) cSh[i] = half(cS[i]);
            }
            cSh.store(tSh);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    cS.store(tS_dev);

    // 4) On the final super-block (T >= 3), update conv_state[3, C] in place
    //    from raw q/k/v tokens T-3, T-2, T-1 (bit-exact vs gdp_conv1d_silu).
    if (args.is_last_sb != 0u && args.T >= 3u) {
        const uint qsize = H * D, ksize = H * D * R, vsize = H * V * R;
        const uint C = qsize + ksize + vsize;
        const uint t_tail = args.T - 3u;
        if (tgid.x == 0u) {
            if (tid < 32u) {
                const uint col_loc = h * D + tid * 4u;
                for (uint kk = 0u; kk < 3u; kk++) {
                    *(device float4 *)(conv_st + uint64_t(kk) * C + col_loc) =
                        *(device const float4 *)(q_raw + uint64_t(t_tail + kk) * qsize + col_loc);
                }
            } else {
                const uint u = tid - 32u; // 0..95 -> r=0..2, c4=0..124
                const uint r = u >> 5, c4 = (u & 31u) * 4u;
                const uint col_loc = (r * H + h) * D + c4;
                const uint col_glb = qsize + col_loc;
                for (uint kk = 0u; kk < 3u; kk++) {
                    *(device float4 *)(conv_st + uint64_t(kk) * C + col_glb) =
                        *(device const float4 *)(k_raw + uint64_t(t_tail + kk) * ksize + col_loc);
                }
            }
        } else if (tgid.x == 1u && tid < 48u) {
            const uint r = tid >> 4, c4 = (tid & 15u) * 4u;
            const uint col_loc = (r * H + h) * V + c4;
            const uint col_glb = qsize + ksize + col_loc;
            for (uint kk = 0u; kk < 3u; kk++) {
                *(device float4 *)(conv_st + uint64_t(kk) * C + col_glb) =
                    *(device const float4 *)(v_raw + uint64_t(t_tail + kk) * vsize + col_loc);
            }
        }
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

// 16d) chonk_ops_gdp_post_norm_v64 — R6-4 Zero-barrier 4-heads-per-TG RMSNorm
//      for V == 64 (1 simdgroup/head, float2/lane, 0 SRAM, 0 barriers, ~3.5x!).
//      Grid (ceil(H/4), T, 1), TG (128, 1, 1).
kernel void chonk_ops_gdp_post_norm_v64(
        device float            *out      [[buffer(0)]],
        device const float      *ssm_norm [[buffer(1)]],
        constant chonk_args_gdp &args     [[buffer(2)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint h = tgid.x * 4u + sg;
    const uint t = tgid.y;
    const uint H = args.H;
    if (h >= H || t >= args.T) return;
    const uint lane = tid & 31u;
    const uint64_t oidx = uint64_t(t) * (H * 64u) + h * 64u + lane * 2u;
    const float2 yv = *(device const float2 *)(out + oidx);
    const float ss = simd_sum(fma(yv.y, yv.y, yv.x * yv.x));
    const float inv = rsqrt(ss / 64.0f + args.rms_eps);
    const float2 nw = *(device const float2 *)(ssm_norm + h * 64u + lane * 2u);
    *(device float2 *)(out + oidx) = (yv * inv) * nw;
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
// 18b) Multi-TG Parallel Split-K Exact Top-K (11/11/10-bit radix + parallel
//      deterministic compaction; 100% memcmp == 0 vs single-TG indexer_topk).
//      Scratch stride per row t = 2368 uint32s (9,472 B):
//        [0..2047]    hist[2048]   (atomic global histogram, zeroed by reduce)
//        [2048..2051] state[4]     (thresh, rem, prefix_mask, eq_budget)
//        [2052..2115] tg_gt[64]    (per-TG strict > thresh count)
//        [2116..2179] tg_eq[64]    (per-TG == thresh count)
//        [2180..2243] tg_out[64]   (per-TG output start index in orow)
//        [2244..2307] tg_eb[64]    (per-TG exact == tie budget)
// ---------------------------------------------------------------------------
struct chonk_args_idx_topk_par {
    uint32_t pos0;
    uint32_t T;
    uint32_t n_kv;
    uint32_t topk;
    uint32_t P;
    uint32_t pass;
    uint32_t use_slot_pos;
    uint32_t _pad;
};
static_assert(sizeof(chonk_args_idx_topk_par) == 32, "chonk_args_idx_topk_par == 32 B");

constant uint32_t CHONK_TOPK_PAR_STRIDE = 2368u;
constant uint32_t CHONK_TOPK_OFF_STATE  = 2048u;
constant uint32_t CHONK_TOPK_OFF_GT     = 2052u;
constant uint32_t CHONK_TOPK_OFF_EQ     = 2116u;
constant uint32_t CHONK_TOPK_OFF_OUT    = 2180u;
constant uint32_t CHONK_TOPK_OFF_EB     = 2244u;

static inline uint32_t topk_par_valid_n(device const uint32_t *slot_pos,
                                        constant chonk_args_idx_topk_par &args,
                                        uint t) {
    uint32_t lim = (args.use_slot_pos != 0u) ? (slot_pos[t] + 1u) : (args.pos0 + t + 1u);
    return min(lim, args.n_kv);
}

// Kernel A: init scratch + fast-path fill when valid_n <= K. Grid (T, 1), TG (128, 1).
kernel void chonk_ops_idx_topk_init(
        device const uint32_t            *slot_pos [[buffer(0)]],
        device uint32_t                  *scratch  [[buffer(1)]],
        device int                       *out_topk [[buffer(2)]],
        constant chonk_args_idx_topk_par &args     [[buffer(3)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]]) {
    const uint t = tgid;
    if (t >= args.T) return;
    const uint valid_n = topk_par_valid_n(slot_pos, args, t);
    const uint K = args.topk;
    if (valid_n <= K) {
        device int *orow = out_topk + uint64_t(t) * K;
        for (uint i = tid; i < K; i += 128u) {
            orow[i] = (i < valid_n) ? (int)i : -1;
        }
        return;
    }
    device uint32_t *sc = scratch + uint64_t(t) * CHONK_TOPK_PAR_STRIDE;
    for (uint b = tid; b < 2048u; b += 128u) {
        sc[b] = 0u;
    }
    if (tid == 0u) {
        sc[CHONK_TOPK_OFF_STATE + 0u] = 0u; /* thresh */
        sc[CHONK_TOPK_OFF_STATE + 1u] = K;  /* rem */
        sc[CHONK_TOPK_OFF_STATE + 2u] = 0u; /* prefix_mask */
        sc[CHONK_TOPK_OFF_STATE + 3u] = 0u; /* eq_budget */
    }
}

// Kernel B: parallel per-TG 11/11/10-bit histogram. Grid (P, T), TG (128, 1).
kernel void chonk_ops_idx_topk_hist(
        device const float               *scores   [[buffer(0)]],
        device const uint32_t            *slot_pos [[buffer(1)]],
        device atomic_uint               *scratch  [[buffer(2)]],
        constant chonk_args_idx_topk_par &args     [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]) {
    const uint p = tgid.x;
    const uint t = tgid.y;
    if (t >= args.T || p >= args.P) return;
    const uint valid_n = topk_par_valid_n(slot_pos, args, t);
    if (valid_n <= args.topk) return;

    const uint chunk = (valid_n + args.P - 1u) / args.P;
    const uint ik0   = p * chunk;
    const uint ik1   = min(ik0 + chunk, valid_n);
    if (ik0 >= ik1) return;

    device atomic_uint *sc = scratch + uint64_t(t) * CHONK_TOPK_PAR_STRIDE;
    const uint32_t thresh = (args.pass == 0u) ? 0u
        : atomic_load_explicit(&sc[CHONK_TOPK_OFF_STATE + 0u], memory_order_relaxed);
    const uint32_t pmask  = (args.pass == 0u) ? 0u
        : atomic_load_explicit(&sc[CHONK_TOPK_OFF_STATE + 2u], memory_order_relaxed);

    const uint shift = (args.pass == 0u) ? 21u : ((args.pass == 1u) ? 10u : 0u);
    const uint nbkt  = (args.pass == 2u) ? 1024u : 2048u;
    const uint mask  = nbkt - 1u;

    threadgroup atomic_uint lhist[2048];
    for (uint b = tid; b < nbkt; b += 128u) {
        atomic_store_explicit(&lhist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const float *srow = scores + uint64_t(t) * args.n_kv;
    if (args.pass == 0u) {
        for (uint ik = ik0 + tid; ik < ik1; ik += 128u) {
            uint32_t ord = float_to_ord_u32(srow[ik]);
            uint32_t bkt = (ord >> 21u) & 0x7FFu;
            atomic_fetch_add_explicit(&lhist[bkt], 1u, memory_order_relaxed);
        }
    } else {
        for (uint ik = ik0 + tid; ik < ik1; ik += 128u) {
            uint32_t ord = float_to_ord_u32(srow[ik]);
            if ((ord & pmask) == thresh) {
                uint32_t bkt = (ord >> shift) & mask;
                atomic_fetch_add_explicit(&lhist[bkt], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint b = tid; b < nbkt; b += 128u) {
        uint32_t c = atomic_load_explicit(&lhist[b], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&sc[b], c, memory_order_relaxed);
        }
    }
}

// Kernel C: parallel load+zero of global histogram + exact threshold update. Grid (T, 1), TG (128, 1).
kernel void chonk_ops_idx_topk_reduce(
        device const uint32_t            *slot_pos [[buffer(0)]],
        device uint32_t                  *scratch  [[buffer(1)]],
        constant chonk_args_idx_topk_par &args     [[buffer(2)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]]) {
    const uint t = tgid;
    if (t >= args.T) return;
    const uint valid_n = topk_par_valid_n(slot_pos, args, t);
    if (valid_n <= args.topk) return;

    device uint32_t *sc = scratch + uint64_t(t) * CHONK_TOPK_PAR_STRIDE;
    const uint shift   = (args.pass == 0u) ? 21u : ((args.pass == 1u) ? 10u : 0u);
    const uint nbkt    = (args.pass == 2u) ? 1024u : 2048u;
    const uint mask    = nbkt - 1u;
    const uint per_thr = nbkt >> 7; /* 16 or 8 */

    threadgroup uint32_t shist[2048];
    threadgroup uint32_t tsum[128];

    uint32_t my_sum = 0u;
    const uint b0 = tid * per_thr;
    for (uint j = 0u; j < per_thr; j++) {
        uint32_t c = sc[b0 + j];
        shist[b0 + j] = c;
        sc[b0 + j] = 0u; /* pre-clear for next pass */
        my_sum += c;
    }
    tsum[tid] = my_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        const uint32_t thresh = sc[CHONK_TOPK_OFF_STATE + 0u];
        const uint32_t rem    = sc[CHONK_TOPK_OFF_STATE + 1u];
        const uint32_t pmask  = sc[CHONK_TOPK_OFF_STATE + 2u];
        uint32_t acc = 0u;
        uint32_t chosen = 0u;
        uint32_t above  = 0u;
        for (int g = 127; g >= 0; g--) {
            uint32_t gs = tsum[g];
            if (acc + gs >= rem) {
                uint gb = (uint)g * per_thr;
                for (int j = (int)per_thr - 1; j >= 0; j--) {
                    uint32_t c = shist[gb + (uint)j];
                    if (acc + c >= rem) {
                        chosen = gb + (uint)j;
                        above  = acc;
                        break;
                    }
                    acc += c;
                }
                break;
            }
            acc += gs;
        }
        sc[CHONK_TOPK_OFF_STATE + 0u] = thresh | (chosen << shift);
        sc[CHONK_TOPK_OFF_STATE + 1u] = rem - above;
        sc[CHONK_TOPK_OFF_STATE + 2u] = pmask | (mask << shift);
        if (args.pass == 2u) {
            sc[CHONK_TOPK_OFF_STATE + 3u] = rem - above; /* exact eq_budget */
        }
    }
}

// Kernel D: barrier-free per-TG count of (> thresh) and (== thresh). Grid (P, T), TG (128, 1).
kernel void chonk_ops_idx_topk_count(
        device const float               *scores   [[buffer(0)]],
        device const uint32_t            *slot_pos [[buffer(1)]],
        device uint32_t                  *scratch  [[buffer(2)]],
        constant chonk_args_idx_topk_par &args     [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint p = tgid.x;
    const uint t = tgid.y;
    if (t >= args.T || p >= args.P) return;
    const uint valid_n = topk_par_valid_n(slot_pos, args, t);
    if (valid_n <= args.topk) return;

    device uint32_t *sc = scratch + uint64_t(t) * CHONK_TOPK_PAR_STRIDE;
    const uint chunk = (valid_n + args.P - 1u) / args.P;
    const uint ik0   = p * chunk;
    const uint ik1   = min(ik0 + chunk, valid_n);
    if (ik0 >= ik1) {
        if (tid == 0u) {
            sc[CHONK_TOPK_OFF_GT + p] = 0u;
            sc[CHONK_TOPK_OFF_EQ + p] = 0u;
        }
        return;
    }

    const uint32_t thresh = sc[CHONK_TOPK_OFF_STATE + 0u];
    device const float *srow = scores + uint64_t(t) * args.n_kv;
    uint32_t my_gt = 0u;
    uint32_t my_eq = 0u;
    for (uint ik = ik0 + tid; ik < ik1; ik += 128u) {
        uint32_t ord = float_to_ord_u32(srow[ik]);
        if (ord > thresh)       my_gt++;
        else if (ord == thresh) my_eq++;
    }

    threadgroup uint32_t sg_gt[4];
    threadgroup uint32_t sg_eq[4];
    uint32_t sgt = simd_sum(my_gt);
    uint32_t seq = simd_sum(my_eq);
    if ((tid & 31u) == 0u) {
        sg_gt[sg] = sgt;
        sg_eq[sg] = seq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        sc[CHONK_TOPK_OFF_GT + p] = sg_gt[0] + sg_gt[1] + sg_gt[2] + sg_gt[3];
        sc[CHONK_TOPK_OFF_EQ + p] = sg_eq[0] + sg_eq[1] + sg_eq[2] + sg_eq[3];
    }
}

// Kernel E: deterministic prefix sum over P <= 64 TGs. Grid (T, 1), TG (128, 1).
kernel void chonk_ops_idx_topk_scan(
        device const uint32_t            *slot_pos [[buffer(0)]],
        device uint32_t                  *scratch  [[buffer(1)]],
        constant chonk_args_idx_topk_par &args     [[buffer(2)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]]) {
    const uint t = tgid;
    if (t >= args.T || tid != 0u) return;
    const uint valid_n = topk_par_valid_n(slot_pos, args, t);
    if (valid_n <= args.topk) return;

    device uint32_t *sc = scratch + uint64_t(t) * CHONK_TOPK_PAR_STRIDE;
    uint32_t out_pos = 0u;
    uint32_t eq_rem  = sc[CHONK_TOPK_OFF_STATE + 3u];
    for (uint p = 0u; p < args.P; p++) {
        uint32_t gt = sc[CHONK_TOPK_OFF_GT + p];
        uint32_t eq = sc[CHONK_TOPK_OFF_EQ + p];
        uint32_t take_eq = min(eq, eq_rem);
        sc[CHONK_TOPK_OFF_OUT + p] = out_pos;
        sc[CHONK_TOPK_OFF_EB  + p] = take_eq;
        out_pos += gt + take_eq;
        eq_rem  -= take_eq;
    }
}

// Kernel F: parallel ordered compaction (strictly ascending ik). Grid (P, T), TG (128, 1).
kernel void chonk_ops_idx_topk_compact(
        device const float               *scores   [[buffer(0)]],
        device const uint32_t            *slot_pos [[buffer(1)]],
        device const uint32_t            *scratch  [[buffer(2)]],
        device int                       *out_topk [[buffer(3)]],
        constant chonk_args_idx_topk_par &args     [[buffer(4)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint p = tgid.x;
    const uint t = tgid.y;
    if (t >= args.T || p >= args.P) return;
    const uint valid_n = topk_par_valid_n(slot_pos, args, t);
    const uint K = args.topk;
    if (valid_n <= K) return;

    device const uint32_t *sc = scratch + uint64_t(t) * CHONK_TOPK_PAR_STRIDE;
    const uint32_t gt_cnt    = sc[CHONK_TOPK_OFF_GT  + p];
    const uint32_t eq_budget = sc[CHONK_TOPK_OFF_EB  + p];
    if (gt_cnt == 0u && eq_budget == 0u) return;

    const uint chunk = (valid_n + args.P - 1u) / args.P;
    const uint ik0   = p * chunk;
    const uint ik1   = min(ik0 + chunk, valid_n);
    if (ik0 >= ik1) return;

    const uint32_t thresh     = sc[CHONK_TOPK_OFF_STATE + 0u];
    uint32_t       out_pos    = sc[CHONK_TOPK_OFF_OUT   + p];
    const uint32_t target_end = out_pos + gt_cnt + eq_budget;
    uint32_t       eq_used    = 0u;

    device const float *srow = scores + uint64_t(t) * args.n_kv;
    device int         *orow = out_topk + uint64_t(t) * K;

    threadgroup uint32_t partial[4];
    threadgroup uint32_t sg_base[4];
    threadgroup uint32_t bcast_cnt;
    threadgroup uint32_t bcast_write_off;

    for (uint base = ik0; base < ik1; base += 128u) {
        if (out_pos >= target_end) break;
        const uint ik = base + tid;
        bool take_gt = false;
        bool take_eq = false;
        if (ik < ik1) {
            uint32_t kord = float_to_ord_u32(srow[ik]);
            take_gt = (kord > thresh);
            take_eq = (kord == thresh);
        }

        bool take = take_gt;
        if (eq_budget > 0u && eq_used < eq_budget) {
            uint32_t eq_u   = take_eq ? 1u : 0u;
            uint32_t eq_ex  = simd_prefix_exclusive_sum(eq_u);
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
            take = take_gt || (take_eq && (eq_rank < eq_budget));
            eq_used += bcast_cnt;
        }

        uint32_t tk_u   = take ? 1u : 0u;
        uint32_t tk_ex  = simd_prefix_exclusive_sum(tk_u);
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
    const uint g = lane & 3u;
    const uint b_off = lane >> 2;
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
    for (uint b = b_off; b < nblk; b += 8u) {
        const float d0 = chonk_e8m0_to_f32_half(wrow0[b].e);
        const packed_uchar4 qv0 = ((device const packed_uchar4 *)wrow0[b].qs)[g];
        const float4 l0 = float4(kvalues_fp4_f[qv0.x & 15u], kvalues_fp4_f[qv0.y & 15u],
                                 kvalues_fp4_f[qv0.z & 15u], kvalues_fp4_f[qv0.w & 15u]) * d0;
        const float4 u0 = float4(kvalues_fp4_f[qv0.x >> 4],  kvalues_fp4_f[qv0.y >> 4],
                                 kvalues_fp4_f[qv0.z >> 4],  kvalues_fp4_f[qv0.w >> 4])  * d0;
        float4 l1 = float4(0.0f), u1 = float4(0.0f);
        if (has_f1) {
            const float d1 = chonk_e8m0_to_f32_half(wrow1[b].e);
            const packed_uchar4 qv1 = ((device const packed_uchar4 *)wrow1[b].qs)[g];
            l1 = float4(kvalues_fp4_f[qv1.x & 15u], kvalues_fp4_f[qv1.y & 15u],
                        kvalues_fp4_f[qv1.z & 15u], kvalues_fp4_f[qv1.w & 15u]) * d1;
            u1 = float4(kvalues_fp4_f[qv1.x >> 4],  kvalues_fp4_f[qv1.y >> 4],
                        kvalues_fp4_f[qv1.z >> 4],  kvalues_fp4_f[qv1.w >> 4])  * d1;
        }
        #pragma unroll
        for (uint c = 0u; c < NB; c++) {
            device const float4 *xb4 = (device const float4 *)(x_lat + uint64_t(ts[c]) * args.D_lat + b * 32u);
            const float4 xlo = xb4[g];
            const float4 xhi = xb4[g + 4u];
            acc0[c] = fma(xlo.x, l0.x, acc0[c]); acc0[c] = fma(xhi.x, u0.x, acc0[c]);
            acc0[c] = fma(xlo.y, l0.y, acc0[c]); acc0[c] = fma(xhi.y, u0.y, acc0[c]);
            acc0[c] = fma(xlo.z, l0.z, acc0[c]); acc0[c] = fma(xhi.z, u0.z, acc0[c]);
            acc0[c] = fma(xlo.w, l0.w, acc0[c]); acc0[c] = fma(xhi.w, u0.w, acc0[c]);
            if (has_f1) {
                acc1[c] = fma(xlo.x, l1.x, acc1[c]); acc1[c] = fma(xhi.x, u1.x, acc1[c]);
                acc1[c] = fma(xlo.y, l1.y, acc1[c]); acc1[c] = fma(xhi.y, u1.y, acc1[c]);
                acc1[c] = fma(xlo.z, l1.z, acc1[c]); acc1[c] = fma(xhi.z, u1.z, acc1[c]);
                acc1[c] = fma(xlo.w, l1.w, acc1[c]); acc1[c] = fma(xhi.w, u1.w, acc1[c]);
            }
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

// 20) chonk_ops_moe_mxfp4_up_grouped — R3-18: 4-lane-per-block coalesced NR=2
//     grouped MXFP4 up-projection (NB=1..4 per pass => 0 spills, 1.16x faster!).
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

    for (uint off = 0u; off < count; off += 4u) {
        const uint nb = min(4u, count - off);
        if (nb == 1u)      moe_up_grp_nr2_chunk<1u>(x_lat, wrow0, wrow1, has_f1, grp_pairs, out_mid, args, start, off, f0, lane);
        else if (nb == 2u) moe_up_grp_nr2_chunk<2u>(x_lat, wrow0, wrow1, has_f1, grp_pairs, out_mid, args, start, off, f0, lane);
        else if (nb == 3u) moe_up_grp_nr2_chunk<3u>(x_lat, wrow0, wrow1, has_f1, grp_pairs, out_mid, args, start, off, f0, lane);
        else               moe_up_grp_nr2_chunk<4u>(x_lat, wrow0, wrow1, has_f1, grp_pairs, out_mid, args, start, off, f0, lane);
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
    const uint g = lane & 3u;
    const uint b_off = lane >> 2;
    uint32_t tjs[NB];
    float acc0[NB], acc1[NB];
    #pragma unroll
    for (uint c = 0u; c < NB; c++) {
        uint32_t p = grp_pairs[start + off + c];
        tjs[c] = (p >> 4) * args.k + (p & 15u);
        acc0[c] = 0.0f;
        acc1[c] = 0.0f;
    }
    for (uint b = b_off; b < nblk; b += 8u) {
        const float sc0 = chonk_e8m0_to_f32_half(wrow0[b].e);
        const packed_uchar4 qv0 = ((device const packed_uchar4 *)wrow0[b].qs)[g];
        const float4 l0 = float4(kvalues_fp4_f[qv0.x & 15u], kvalues_fp4_f[qv0.y & 15u],
                                 kvalues_fp4_f[qv0.z & 15u], kvalues_fp4_f[qv0.w & 15u]) * sc0;
        const float4 u0 = float4(kvalues_fp4_f[qv0.x >> 4],  kvalues_fp4_f[qv0.y >> 4],
                                 kvalues_fp4_f[qv0.z >> 4],  kvalues_fp4_f[qv0.w >> 4])  * sc0;
        float4 l1 = float4(0.0f), u1 = float4(0.0f);
        if (has_d1) {
            const float sc1 = chonk_e8m0_to_f32_half(wrow1[b].e);
            const packed_uchar4 qv1 = ((device const packed_uchar4 *)wrow1[b].qs)[g];
            l1 = float4(kvalues_fp4_f[qv1.x & 15u], kvalues_fp4_f[qv1.y & 15u],
                        kvalues_fp4_f[qv1.z & 15u], kvalues_fp4_f[qv1.w & 15u]) * sc1;
            u1 = float4(kvalues_fp4_f[qv1.x >> 4],  kvalues_fp4_f[qv1.y >> 4],
                        kvalues_fp4_f[qv1.z >> 4],  kvalues_fp4_f[qv1.w >> 4])  * sc1;
        }
        #pragma unroll
        for (uint c = 0u; c < NB; c++) {
            device const float4 *mb4 = (device const float4 *)(mid + uint64_t(tjs[c]) * args.D_ff + b * 32u);
            const float4 mlo = mb4[g];
            const float4 mhi = mb4[g + 4u];
            acc0[c] = fma(mlo.x, l0.x, acc0[c]); acc0[c] = fma(mhi.x, u0.x, acc0[c]);
            acc0[c] = fma(mlo.y, l0.y, acc0[c]); acc0[c] = fma(mhi.y, u0.y, acc0[c]);
            acc0[c] = fma(mlo.z, l0.z, acc0[c]); acc0[c] = fma(mhi.z, u0.z, acc0[c]);
            acc0[c] = fma(mlo.w, l0.w, acc0[c]); acc0[c] = fma(mhi.w, u0.w, acc0[c]);
            if (has_d1) {
                acc1[c] = fma(mlo.x, l1.x, acc1[c]); acc1[c] = fma(mhi.x, u1.x, acc1[c]);
                acc1[c] = fma(mlo.y, l1.y, acc1[c]); acc1[c] = fma(mhi.y, u1.y, acc1[c]);
                acc1[c] = fma(mlo.z, l1.z, acc1[c]); acc1[c] = fma(mhi.z, u1.z, acc1[c]);
                acc1[c] = fma(mlo.w, l1.w, acc1[c]); acc1[c] = fma(mhi.w, u1.w, acc1[c]);
            }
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

// 21) chonk_ops_moe_mxfp4_down_grouped — R3-18: 4-lane-per-block coalesced NR=2
//     grouped MXFP4 down-projection (NB=1..4 per pass => 0 spills, 1.39x faster!).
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

    for (uint off = 0u; off < count; off += 4u) {
        const uint nb = min(4u, count - off);
        if (nb == 1u)      moe_down_grp_nr2_chunk<1u>(mid, wrow0, wrow1, has_d1, grp_pairs, pair_lat, args, start, off, d0, lane);
        else if (nb == 2u) moe_down_grp_nr2_chunk<2u>(mid, wrow0, wrow1, has_d1, grp_pairs, pair_lat, args, start, off, d0, lane);
        else if (nb == 3u) moe_down_grp_nr2_chunk<3u>(mid, wrow0, wrow1, has_d1, grp_pairs, pair_lat, args, start, off, d0, lane);
        else               moe_down_grp_nr2_chunk<4u>(mid, wrow0, wrow1, has_d1, grp_pairs, pair_lat, args, start, off, d0, lane);
    }
}

// 21b) chonk_ops_moe_mxfp4_up_gemm (_m32) — Double-buffered Metal 4 matmul2d
//      Tensor Core grouped MoE up-projection for prefill (T >= 16).
//      R3-15: transpose_right=true + half4 LUT dequant + float4 coalesced sC
//      epilogue + hybrid BM=64 (count > 32, 16 KiB SRAM) & BM=32 (count <= 32,
//      12 KiB SRAM, 1.45x faster on tail/medium tiles!).
//      Grid (ceil(D_ff/64), n_tiles, 1), TG (128, 1, 1).
#define DEF_CHONK_MOE_UP_GEMM(KERNEL_NAME, BM_VAL) \
kernel void KERNEL_NAME( \
        device const float          *x_lat     [[buffer(0)]], \
        device const uint8_t        *pool      [[buffer(1)]], \
        device const uint64_t       *offs      [[buffer(2)]], \
        device const uint32_t       *grp_exp   [[buffer(3)]], \
        device const uint32_t       *grp_start [[buffer(4)]], \
        device const uint32_t       *grp_count [[buffer(5)]], \
        device const uint32_t       *grp_pairs [[buffer(6)]], \
        device half                 *out_mid   [[buffer(7)]], \
        constant chonk_args_moe_grp &args      [[buffer(8)]], \
        uint2 tgid [[threadgroup_position_in_grid]], \
        uint  tid  [[thread_index_in_threadgroup]]) { \
    constexpr uint BM = (BM_VAL); \
    constexpr uint BN = 64u; \
    constexpr uint BK = 32u; \
    const uint n0 = tgid.x * BN; \
    const uint a  = tgid.y; \
    if (n0 >= args.D_ff) return; \
    const uint e = grp_exp[a]; \
    const uint64_t base = offs[e]; \
    if (base == ~uint64_t(0)) return; \
    const uint start = grp_start[a]; \
    const uint count = grp_count[a]; \
    const uint nblk  = args.D_lat / 32u; \
    device const uint8_t *wbase = pool + base; \
    union MoeTileSmem { \
        struct { \
            half sA[2][BM * BK]; \
            half sB[2][BN * BK]; \
        } ab; \
        float sC[BM * BN]; \
    }; \
    threadgroup MoeTileSmem smem; \
    threadgroup uint32_t s_t[BM]; \
    threadgroup uint32_t s_tj[BM]; \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            BM, BN, BK, false, true, false, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply), \
        metal::execution_simdgroups<4>> mm0; \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            BM, BN, BK, false, true, false, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), \
        metal::execution_simdgroups<4>> mm; \
    auto tA0 = tensor(smem.ab.sA[0], dextents<int32_t, 2>(int(BK), int(BM)), array<int, 2>({1, int(BK)})); \
    auto tB0 = tensor(smem.ab.sB[0], dextents<int32_t, 2>(int(BK), int(BN)), array<int, 2>({1, int(BK)})); \
    auto tA1 = tensor(smem.ab.sA[1], dextents<int32_t, 2>(int(BK), int(BM)), array<int, 2>({1, int(BK)})); \
    auto tB1 = tensor(smem.ab.sB[1], dextents<int32_t, 2>(int(BK), int(BN)), array<int, 2>({1, int(BK)})); \
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>(); \
    const uint rn = tid >> 1; \
    const uint g0 = (tid & 1u) * 2u; \
    const uint gn = n0 + rn; \
    const bool valid_n = (gn < args.D_ff); \
    const uint64_t w_row_off = valid_n ? (uint64_t(gn) * nblk * 17u) : 0u; \
    constexpr uint A_TPR = 128u / BM; \
    constexpr uint A_EPT = 32u / A_TPR; \
    const uint a_r0 = tid / A_TPR; \
    const uint a_c0 = (tid % A_TPR) * A_EPT; \
    for (uint m0 = 0u; m0 < count; m0 += BM) { \
        const uint m_rem = min(BM, count - m0); \
        if (tid < BM) { \
            if (tid < m_rem) { \
                uint32_t p = grp_pairs[start + m0 + tid]; \
                s_t[tid]  = p >> 4; \
                s_tj[tid] = (p >> 4) * args.k + (p & 15u); \
            } else { \
                s_t[tid]  = 0u; \
                s_tj[tid] = 0u; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        const bool valid_m = (a_r0 < m_rem); \
        const uint64_t x_row_off = valid_m ? (uint64_t(s_t[a_r0]) * args.D_lat) : 0u; \
        { \
            threadgroup half4 *adst = (threadgroup half4 *)(smem.ab.sA[0] + a_r0 * BK + a_c0); \
            if (valid_m) { \
                device const float4 *x4 = (device const float4 *)(x_lat + x_row_off + a_c0); \
                for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = half4(x4[g]); \
            } else { \
                for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = half4(0.0h); \
            } \
            threadgroup half *bbase = smem.ab.sB[0] + rn * BK; \
            if (valid_n) { \
                device const chonk_block_mxfp4 *blk = (device const chonk_block_mxfp4 *)(wbase + w_row_off); \
                const half sc = half(chonk_e8m0_to_f32_half(blk->e)); \
                device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs; \
                for (uint dg = 0u; dg < 2u; dg++) { \
                    const packed_uchar4 qv = q4[g0 + dg]; \
                    const uint bk = (g0 + dg) * 4u; \
                    *(threadgroup half4 *)(bbase + bk)       = half4(kvalues_fp4_h[qv.x & 15u], kvalues_fp4_h[qv.y & 15u], kvalues_fp4_h[qv.z & 15u], kvalues_fp4_h[qv.w & 15u]) * sc; \
                    *(threadgroup half4 *)(bbase + bk + 16u) = half4(kvalues_fp4_h[qv.x >> 4],  kvalues_fp4_h[qv.y >> 4],  kvalues_fp4_h[qv.z >> 4],  kvalues_fp4_h[qv.w >> 4])  * sc; \
                } \
            } else { \
                for (uint dg = 0u; dg < 2u; dg++) { \
                    const uint bk = (g0 + dg) * 4u; \
                    *(threadgroup half4 *)(bbase + bk)       = half4(0.0h); \
                    *(threadgroup half4 *)(bbase + bk + 16u) = half4(0.0h); \
                } \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint b = 0u; b < nblk; b++) { \
            const uint cur = b & 1u; \
            const uint nxt = cur ^ 1u; \
            if (b + 1u < nblk) { \
                const uint k0 = (b + 1u) * 32u; \
                threadgroup half4 *adst = (threadgroup half4 *)(smem.ab.sA[nxt] + a_r0 * BK + a_c0); \
                if (valid_m) { \
                    device const float4 *x4 = (device const float4 *)(x_lat + x_row_off + k0 + a_c0); \
                    for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = half4(x4[g]); \
                } else { \
                    for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = half4(0.0h); \
                } \
                threadgroup half *bbase = smem.ab.sB[nxt] + rn * BK; \
                if (valid_n) { \
                    device const chonk_block_mxfp4 *blk = (device const chonk_block_mxfp4 *)(wbase + w_row_off + uint64_t(b + 1u) * 17u); \
                    const half sc = half(chonk_e8m0_to_f32_half(blk->e)); \
                    device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs; \
                    for (uint dg = 0u; dg < 2u; dg++) { \
                        const packed_uchar4 qv = q4[g0 + dg]; \
                        const uint bk = (g0 + dg) * 4u; \
                        *(threadgroup half4 *)(bbase + bk)       = half4(kvalues_fp4_h[qv.x & 15u], kvalues_fp4_h[qv.y & 15u], kvalues_fp4_h[qv.z & 15u], kvalues_fp4_h[qv.w & 15u]) * sc; \
                        *(threadgroup half4 *)(bbase + bk + 16u) = half4(kvalues_fp4_h[qv.x >> 4],  kvalues_fp4_h[qv.y >> 4],  kvalues_fp4_h[qv.z >> 4],  kvalues_fp4_h[qv.w >> 4])  * sc; \
                    } \
                } else { \
                    for (uint dg = 0u; dg < 2u; dg++) { \
                        const uint bk = (g0 + dg) * 4u; \
                        *(threadgroup half4 *)(bbase + bk)       = half4(0.0h); \
                        *(threadgroup half4 *)(bbase + bk + 16u) = half4(0.0h); \
                    } \
                } \
            } \
            if (b == 0u)          mm0.run(tA0, tB0, cT); \
            else if (cur == 0u)   mm.run(tA0, tB0, cT); \
            else                  mm.run(tA1, tB1, cT); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        auto tC = tensor(smem.sC, dextents<int32_t, 2>(int(BN), int(BM)), array<int, 2>({1, int(BN)})); \
        cT.store(tC); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = tid; i < BM * 16u; i += 128u) { \
            const uint r  = i >> 4; \
            const uint c4 = (i & 15u) * 4u; \
            if (r < m_rem) { \
                if (n0 + c4 + 3u < args.D_ff) { \
                    float4 v = *(threadgroup const float4 *)(smem.sC + r * BN + c4); \
                    *(device half4 *)(out_mid + uint64_t(s_tj[r]) * args.D_ff + n0 + c4) = half4( \
                        half(chonk_relu_sqr_clamp_val(v.x, args.relu_clamp)), \
                        half(chonk_relu_sqr_clamp_val(v.y, args.relu_clamp)), \
                        half(chonk_relu_sqr_clamp_val(v.z, args.relu_clamp)), \
                        half(chonk_relu_sqr_clamp_val(v.w, args.relu_clamp))); \
                } else { \
                    for (uint u = 0u; u < 4u && n0 + c4 + u < args.D_ff; u++) { \
                        out_mid[uint64_t(s_tj[r]) * args.D_ff + n0 + c4 + u] = \
                            half(chonk_relu_sqr_clamp_val(smem.sC[r * BN + c4 + u], args.relu_clamp)); \
                    } \
                } \
            } \
        } \
        if (m0 + BM < count) { \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
}

DEF_CHONK_MOE_UP_GEMM(chonk_ops_moe_mxfp4_up_gemm,     64u)
DEF_CHONK_MOE_UP_GEMM(chonk_ops_moe_mxfp4_up_gemm_m32, 32u)
DEF_CHONK_MOE_UP_GEMM(chonk_ops_moe_mxfp4_up_gemm_m16, 16u)

// 21c) chonk_ops_moe_mxfp4_down_gemm (_m32/_m16) — R5-5 Double-buffered DB2
//      (2 x BN=64 = 128 cols) Metal 4 matmul2d Tensor Core grouped MoE down
//      projection: BM=64 (16 KiB, 1.27x vs R5-1 SB32), BM=32 (12 KiB, 1.05x),
//      BM=16 (10 KiB, 1.17x), bit-exact diff=0.0! Overlaps 100% of MXFP4
//      dequant with matmul2d while halving W_down & mid DRAM reads!
//      Grid (ceil(D_lat/128), n_tiles, 1), TG (128, 1, 1).
static inline void chonk_dequant_mxfp4_2t(
        device const uint8_t *wbase, uint64_t row_off, uint blk_idx,
        uint g0, bool valid_n, threadgroup half *bbase) {
    if (valid_n) {
        device const chonk_block_mxfp4 *blk =
            (device const chonk_block_mxfp4 *)(wbase + row_off + uint64_t(blk_idx) * 17u);
        const half sc = half(chonk_e8m0_to_f32_half(blk->e));
        device const packed_uchar4 *q4 = (device const packed_uchar4 *)blk->qs;
        for (uint dg = 0u; dg < 2u; dg++) {
            const packed_uchar4 qv = q4[g0 + dg];
            const uint bk = (g0 + dg) * 4u;
            *(threadgroup half4 *)(bbase + bk) =
                half4(kvalues_fp4_h[qv.x & 15u], kvalues_fp4_h[qv.y & 15u],
                      kvalues_fp4_h[qv.z & 15u], kvalues_fp4_h[qv.w & 15u]) * sc;
            *(threadgroup half4 *)(bbase + bk + 16u) =
                half4(kvalues_fp4_h[qv.x >> 4],  kvalues_fp4_h[qv.y >> 4],
                      kvalues_fp4_h[qv.z >> 4],  kvalues_fp4_h[qv.w >> 4]) * sc;
        }
    } else {
        for (uint dg = 0u; dg < 2u; dg++) {
            const uint bk = (g0 + dg) * 4u;
            *(threadgroup half4 *)(bbase + bk)       = half4(0.0h);
            *(threadgroup half4 *)(bbase + bk + 16u) = half4(0.0h);
        }
    }
}

#define DEF_CHONK_MOE_DOWN_GEMM(KERNEL_NAME, BM_VAL) \
kernel void KERNEL_NAME( \
        device const half           *mid       [[buffer(0)]], \
        device const uint8_t        *pool      [[buffer(1)]], \
        device const uint64_t       *offs      [[buffer(2)]], \
        device const uint32_t       *grp_exp   [[buffer(3)]], \
        device const uint32_t       *grp_start [[buffer(4)]], \
        device const uint32_t       *grp_count [[buffer(5)]], \
        device const uint32_t       *grp_pairs [[buffer(6)]], \
        device float                *pair_lat  [[buffer(7)]], \
        constant chonk_args_moe_grp &args      [[buffer(8)]], \
        uint2 tgid [[threadgroup_position_in_grid]], \
        uint  tid  [[thread_index_in_threadgroup]]) { \
    constexpr uint BM = (BM_VAL); \
    constexpr uint BN = 64u; \
    constexpr uint BK = 32u; \
    const uint n_base = tgid.x * 128u; \
    const uint a      = tgid.y; \
    if (n_base >= args.D_lat) return; \
    const uint e = grp_exp[a]; \
    const uint64_t base0 = offs[e]; \
    if (base0 == ~uint64_t(0)) return; \
    const uint32_t up_bytes = as_type<uint32_t>(args.relu_clamp); \
    device const uint8_t *wbase = pool + base0 + uint64_t(up_bytes); \
    const uint start = grp_start[a]; \
    const uint count = grp_count[a]; \
    const uint nblk  = args.D_ff / 32u; \
    union MoeTileSmem { \
        struct { \
            half sA[2][BM * BK]; \
            half sB[2][BN * BK]; \
        } ab; \
        float sC[BM * BN]; \
    }; \
    threadgroup MoeTileSmem smem; \
    threadgroup uint32_t s_tj[BM]; \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            BM, BN, BK, false, true, false, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply), \
        metal::execution_simdgroups<4>> mm0; \
    mpp::tensor_ops::matmul2d< \
        mpp::tensor_ops::matmul2d_descriptor( \
            BM, BN, BK, false, true, false, \
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate), \
        metal::execution_simdgroups<4>> mm; \
    auto tA0 = tensor(smem.ab.sA[0], dextents<int32_t, 2>(int(BK), int(BM)), array<int, 2>({1, int(BK)})); \
    auto tA1 = tensor(smem.ab.sA[1], dextents<int32_t, 2>(int(BK), int(BM)), array<int, 2>({1, int(BK)})); \
    auto tB0 = tensor(smem.ab.sB[0], dextents<int32_t, 2>(int(BK), int(BN)), array<int, 2>({1, int(BK)})); \
    auto tB1 = tensor(smem.ab.sB[1], dextents<int32_t, 2>(int(BK), int(BN)), array<int, 2>({1, int(BK)})); \
    constexpr uint A_TPR = 128u / BM; \
    constexpr uint A_EPT = 32u / A_TPR; \
    const uint a_r0 = tid / A_TPR; \
    const uint a_c0 = (tid % A_TPR) * A_EPT; \
    const uint rn   = tid >> 1; \
    const uint g0   = (tid & 1u) * 2u; \
    const bool vn0  = (n_base + rn < args.D_lat); \
    const bool vn1  = (n_base + 64u + rn < args.D_lat); \
    const uint64_t roff0 = vn0 ? (uint64_t(n_base + rn) * nblk * 17u) : 0u; \
    const uint64_t roff1 = vn1 ? (uint64_t(n_base + 64u + rn) * nblk * 17u) : 0u; \
    for (uint m0 = 0u; m0 < count; m0 += BM) { \
        const uint m_rem = min(BM, count - m0); \
        if (tid < BM) { \
            if (tid < m_rem) { \
                uint32_t p = grp_pairs[start + m0 + tid]; \
                s_tj[tid] = (p >> 4) * args.k + (p & 15u); \
            } else { \
                s_tj[tid] = 0u; \
            } \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        const bool valid_m = (a_r0 < m_rem); \
        const uint64_t m_row_off = valid_m ? (uint64_t(s_tj[a_r0]) * args.D_ff) : 0u; \
        auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>(); \
        auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0), float>(); \
        { \
            threadgroup half4 *adst = (threadgroup half4 *)(smem.ab.sA[0] + a_r0 * BK + a_c0); \
            if (valid_m) { \
                device const half4 *x4 = (device const half4 *)(mid + m_row_off + a_c0); \
                for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = x4[g]; \
            } else { \
                for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = half4(0.0h); \
            } \
            chonk_dequant_mxfp4_2t(wbase, roff0, 0u, g0, vn0, smem.ab.sB[0] + rn * BK); \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint b = 0u; b < nblk; b++) { \
            const uint ac = b & 1u; \
            const uint an = ac ^ 1u; \
            chonk_dequant_mxfp4_2t(wbase, roff1, b, g0, vn1, smem.ab.sB[1] + rn * BK); \
            if (b == 0u)        mm0.run(tA0, tB0, cT0); \
            else if (ac == 0u)  mm.run(tA0, tB0, cT0); \
            else                mm.run(tA1, tB0, cT0); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            if (b + 1u < nblk) { \
                const uint k1 = (b + 1u) * 32u; \
                threadgroup half4 *adst = (threadgroup half4 *)(smem.ab.sA[an] + a_r0 * BK + a_c0); \
                if (valid_m) { \
                    device const half4 *x4 = (device const half4 *)(mid + m_row_off + k1 + a_c0); \
                    for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = x4[g]; \
                } else { \
                    for (uint g = 0u; g < A_EPT / 4u; g++) adst[g] = half4(0.0h); \
                } \
                chonk_dequant_mxfp4_2t(wbase, roff0, b + 1u, g0, vn0, smem.ab.sB[0] + rn * BK); \
            } \
            if (b == 0u)        mm0.run(tA0, tB1, cT1); \
            else if (ac == 0u)  mm.run(tA0, tB1, cT1); \
            else                mm.run(tA1, tB1, cT1); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        auto tC = tensor(smem.sC, dextents<int32_t, 2>(int(BN), int(BM)), array<int, 2>({1, int(BN)})); \
        cT0.store(tC); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint i = tid; i < BM * 16u; i += 128u) { \
            const uint r  = i >> 4; \
            const uint c4 = (i & 15u) * 4u; \
            if (r < m_rem) { \
                if (n_base + c4 + 3u < args.D_lat) { \
                    *(device float4 *)(pair_lat + uint64_t(s_tj[r]) * args.D_lat + n_base + c4) = \
                        *(threadgroup const float4 *)(smem.sC + r * BN + c4); \
                } else { \
                    for (uint u = 0u; u < 4u && n_base + c4 + u < args.D_lat; u++) { \
                        pair_lat[uint64_t(s_tj[r]) * args.D_lat + n_base + c4 + u] = smem.sC[r * BN + c4 + u]; \
                    } \
                } \
            } \
        } \
        if (n_base + 64u < args.D_lat) { \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            cT1.store(tC); \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
            for (uint i = tid; i < BM * 16u; i += 128u) { \
                const uint r  = i >> 4; \
                const uint c4 = (i & 15u) * 4u; \
                if (r < m_rem) { \
                    const uint col = n_base + 64u + c4; \
                    if (col + 3u < args.D_lat) { \
                        *(device float4 *)(pair_lat + uint64_t(s_tj[r]) * args.D_lat + col) = \
                            *(threadgroup const float4 *)(smem.sC + r * BN + c4); \
                    } else { \
                        for (uint u = 0u; u < 4u && col + u < args.D_lat; u++) { \
                            pair_lat[uint64_t(s_tj[r]) * args.D_lat + col + u] = smem.sC[r * BN + c4 + u]; \
                        } \
                    } \
                } \
            } \
        } \
        if (m0 + BM < count) { \
            threadgroup_barrier(mem_flags::mem_threadgroup); \
        } \
    } \
}

DEF_CHONK_MOE_DOWN_GEMM(chonk_ops_moe_mxfp4_down_gemm,     64u)
DEF_CHONK_MOE_DOWN_GEMM(chonk_ops_moe_mxfp4_down_gemm_m32, 32u)
DEF_CHONK_MOE_DOWN_GEMM(chonk_ops_moe_mxfp4_down_gemm_m16, 16u)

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

struct chonk_args_moe_red_norm {
    uint32_t T, k, D_lat;
    float    eps;
};
static_assert(sizeof(chonk_args_moe_red_norm) == 16,
              "chonk_args_moe_red_norm must be 16 bytes (host/MSL layout lock)");

// 22b) chonk_ops_moe_weighted_reduce_rmsnorm — R6-4 Fused float4 deterministic
//      j=0..k-1 weighted reduce + RMSNorm for D_lat == 1024 (2 float4s/thread,
//      zero intermediate DRAM round-trip, 1 barrier instead of 2).
//      Grid (T, 1, 1), TG (128, 1, 1).
kernel void chonk_ops_moe_weighted_reduce_rmsnorm(
        device const float                *pair_lat [[buffer(0)]], // [T, k, 1024]
        device const float                *wk       [[buffer(1)]], // [T, k]
        device const float                *norm_w   [[buffer(2)]], // [1024]
        device float                      *out_lat  [[buffer(3)]], // [T, 1024]
        constant chonk_args_moe_red_norm  &args     [[buffer(4)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    const uint t = tgid;
    if (t >= args.T) return;
    const uint k = args.k;
    threadgroup float sw[16];
    if (tid < k) sw[tid] = wk[uint64_t(t) * k + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint d0 = tid * 4u;
    const uint d1 = (128u + tid) * 4u;
    float4 a0 = float4(0.0f);
    float4 a1 = float4(0.0f);
    device const float *pbase = pair_lat + uint64_t(t) * k * 1024u;
    for (uint j = 0u; j < k; j++) {
        const float4 wj = float4(sw[j]);
        device const float *pj = pbase + uint64_t(j) * 1024u;
        a0 = fma(wj, *(device const float4 *)(pj + d0), a0);
        a1 = fma(wj, *(device const float4 *)(pj + d1), a1);
    }
    float ss = fma(a0.x, a0.x, 0.0f);
    ss = fma(a0.y, a0.y, ss);
    ss = fma(a0.z, a0.z, ss);
    ss = fma(a0.w, a0.w, ss);
    ss = fma(a1.x, a1.x, ss);
    ss = fma(a1.y, a1.y, ss);
    ss = fma(a1.z, a1.z, ss);
    ss = fma(a1.w, a1.w, ss);
    ss = simd_sum(ss);

    threadgroup float partial[4];
    if ((tid & 31u) == 0u) partial[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float bcast_inv;
    if (tid == 0u) {
        const float tot = partial[0] + partial[1] + partial[2] + partial[3];
        bcast_inv = 1.0f / sqrt(tot / 1024.0f + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = bcast_inv;
    device float *orow = out_lat + uint64_t(t) * 1024u;
    *(device float4 *)(orow + d0) = (a0 * inv) * (*(device const float4 *)(norm_w + d0));
    *(device float4 *)(orow + d1) = (a1 * inv) * (*(device const float4 *)(norm_w + d1));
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

// 24) chonk_ops_indexer_score_paged — 64-token page-coalesced SIMD Q8_0 indexer.
//     Grid (ceil(n_kv/64), ceil(T/4), 1), TG (128, 1, 1): 1 KV page (64 keys) per TG.
//     Loads page_table ONCE per 64 keys, caches q_idx[4][H_idx][128] in SRAM ONCE per
//     page (16x fewer TGs & q_idx reads), and emits 100% coalesced score writes!
//     Preserves exact dot+simd_sum+fma order => memcmp == 0 vs legacy scalar.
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
    const uint page_idx = tgid.x;
    const uint ik_base  = page_idx * 64u;
    const uint t0       = tgid.y * 4u;
    if (ik_base >= args.n_kv || t0 >= args.T) return;

    const uint lane  = tid & 31u;
    const uint t_rem = min(4u, args.T - t0);
    const uint k_rem = min(64u, args.n_kv - ik_base);

    // Entire 64-token page is strictly beyond the last query token in this 4-token tile
    if (ik_base > args.pos0 + t0 + t_rem - 1u) {
        for (uint dt = 0u; dt < t_rem; dt++) {
            if (tid < k_rem) {
                scores[uint64_t(t0 + dt) * args.n_kv + (ik_base + tid)] = -INFINITY;
            }
        }
        return;
    }

    const uint nb = args.D_idx / 32u;
    const uint row_bytes = nb * 34u;
    const uint32_t pp = page_table[page_idx];
    const uint32_t slab_idx   = pp >> 10;
    const uint32_t local_row0 = (pp & 1023u) * 64u;
    device const uint8_t *page_base =
        (device const uint8_t *)slab_ptrs[slab_idx] + args.idx_layer_off +
        uint64_t(local_row0) * row_bytes;

    const uint d0 = lane * 4u;
    const bool use_sq = (args.D_idx <= 128u && args.H_idx <= 8u);
    threadgroup float4 sQ[4][8][32]; // 16 KiB max (when H_idx <= 8)
    threadgroup float  sW[4][8];     // 128 B
    threadgroup float  sOut[4][64];  // 1 KiB

    if (use_sq) {
        for (uint dt = 0u; dt < t_rem; dt++) {
            device const float *qbase = q_idx + uint64_t(t0 + dt) * args.H_idx * args.D_idx;
            device const float *wbase = w_idx + uint64_t(t0 + dt) * args.H_idx;
            for (uint h = sg; h < args.H_idx; h += 4u) {
                sQ[dt][h][lane] = (d0 < args.D_idx)
                    ? *(device const float4 *)(qbase + uint64_t(h) * args.D_idx + d0)
                    : float4(0.0f);
                if (lane == 0u) sW[dt][h] = wbase[h] * args.w_scale;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = sg; k < k_rem; k += 4u) {
        const uint ik = ik_base + k;
        if (ik > args.pos0 + t0 + t_rem - 1u) {
            if (lane == 0u) {
                for (uint dt = 0u; dt < t_rem; dt++) sOut[dt][k] = -INFINITY;
            }
            continue;
        }
        device const chonk_block_q8_0 *krow =
            (device const chonk_block_q8_0 *)(page_base + uint64_t(k) * row_bytes);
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
                if (lane == 0u) sOut[dt][k] = -INFINITY;
                continue;
            }
            float total = 0.0f;
            if (use_sq) {
                for (uint h = 0u; h < args.H_idx; h++) {
                    const float p = (d0 < args.D_idx) ? dot(sQ[dt][h][lane], kv) : 0.0f;
                    const float s = simd_sum(p);
                    if (lane == 0u) total = fma(max(s, 0.0f), sW[dt][h], total);
                }
            } else {
                device const float *qbase = q_idx + uint64_t(t) * args.H_idx * args.D_idx;
                device const float *wbase = w_idx + uint64_t(t) * args.H_idx;
                for (uint h = 0u; h < args.H_idx; h++) {
                    float p = 0.0f;
                    if (d0 < args.D_idx) {
                        const float4 qv = *(device const float4 *)(qbase + uint64_t(h) * args.D_idx + d0);
                        p = dot(qv, kv);
                    }
                    const float s = simd_sum(p);
                    if (lane == 0u) total = fma(max(s, 0.0f), wbase[h] * args.w_scale, total);
                }
            }
            if (lane == 0u) sOut[dt][k] = total;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 100% coalesced score writes across 64 contiguous keys per token
    for (uint dt = 0u; dt < t_rem; dt++) {
        if (tid < k_rem) {
            scores[uint64_t(t0 + dt) * args.n_kv + (ik_base + tid)] = sOut[dt][tid];
        }
    }
}

// 24b) chonk_ops_indexer_score_paged_gemm — Metal 4 matmul2d Tensor Core
//      Chunked Lightning Indexer for prefill (T >= 16, D_idx == 128).
//      R3-15: transpose_right=true + half4 vectorized dequant + double-buffered
//      sQ[2] + register acc[8] (16 KiB SRAM, 2x fewer barriers, 0 bank conflicts!).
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

    threadgroup half  sK[4u * BK * BD]; // [4, 32, 32] = 8 KiB (transposed K, loaded ONCE!)
    threadgroup half  sQ[2][BQ * BD];   // 2 x [32, 32] = 4 KiB (double-buffered!)
    threadgroup float sTmp[BQ * BK];    // [32, 32] = 4 KiB (total 16 KiB < 24 KiB!)

    // 1) Dequantize 32 Q8_0 key rows ONCE into sK[blk_k, dk, 0..31] (contiguous half4!)
    const uint dk_load = tid >> 2;  // 0..31 key within tile
    const uint blk_k   = tid & 3u;  // 0..3 block (d = blk_k * 32 .. +31)
    threadgroup half4 *kdst = (threadgroup half4 *)(sK + (blk_k * BK + dk_load) * BD);
    if (dk_load < k_rem) {
        const uint ik = ik0 + dk_load;
        device const chonk_block_q8_0 *krow =
            kv_paged_row(slab_ptrs, page_table, args.idx_layer_off, ik, 4u * 34u);
        const half sc = as_type<half>(krow[blk_k].d);
        device const packed_char4 *q4 = (device const packed_char4 *)krow[blk_k].qs;
        for (uint g = 0u; g < 8u; g++) {
            const packed_char4 qv = q4[g];
            kdst[g] = half4(half(qv.x), half(qv.y), half(qv.z), half(qv.w)) * sc;
        }
    } else {
        for (uint g = 0u; g < 8u; g++) kdst[g] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BQ, BK, BD, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mm0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BQ, BK, BD, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mm;

    auto tQ0  = tensor(sQ[0], dextents<int32_t, 2>(int(BD), int(BQ)), array<int, 2>({1, int(BD)}));
    auto tQ1  = tensor(sQ[1], dextents<int32_t, 2>(int(BD), int(BQ)), array<int, 2>({1, int(BD)}));
    auto tTmp = tensor(sTmp,  dextents<int32_t, 2>(int(BK), int(BQ)), array<int, 2>({1, int(BK)}));

    const uint qr = tid >> 2;          // 0..31 query row
    const uint qc = (tid & 3u) * 8u;   // 0, 8, 16, 24 within 32-dim slice
    const bool valid_q = (qr < t_rem);

    float acc[8];
    #pragma unroll
    for (uint u = 0u; u < 8u; u++) acc[u] = 0.0f;

    // 2) Loop over all H_idx heads: double-buffered Tensor Core MMA [32, 128] x [32, 128]^T
    for (uint h = 0u; h < args.H_idx; h++) {
        auto cT = mm.get_destination_cooperative_tensor<decltype(tQ0), decltype(tQ0), float>();
        const uint64_t q_off = valid_q
            ? ((uint64_t(t0 + qr) * args.H_idx + h) * 128u)
            : 0u;
        // Preload db=0 into sQ[0]
        {
            threadgroup half4 *qdst = (threadgroup half4 *)(sQ[0] + qr * BD + qc);
            if (valid_q) {
                device const float4 *q4 = (device const float4 *)(q_idx + q_off + qc);
                qdst[0] = half4(q4[0]);
                qdst[1] = half4(q4[1]);
            } else {
                qdst[0] = half4(0.0h);
                qdst[1] = half4(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint db = 0u; db < 4u; db++) {
            const uint cur = db & 1u;
            const uint nxt = cur ^ 1u;
            if (db + 1u < 4u) {
                threadgroup half4 *qdst = (threadgroup half4 *)(sQ[nxt] + qr * BD + qc);
                if (valid_q) {
                    device const float4 *q4 = (device const float4 *)(q_idx + q_off + (db + 1u) * 32u + qc);
                    qdst[0] = half4(q4[0]);
                    qdst[1] = half4(q4[1]);
                } else {
                    qdst[0] = half4(0.0h);
                    qdst[1] = half4(0.0h);
                }
            }
            auto tK = tensor(sK + db * (BK * BD), dextents<int32_t, 2>(int(BD), int(BK)),
                             array<int, 2>({1, int(BD)}));
            if (db == 0u)        mm0.run(tQ0, tK, cT);
            else if (cur == 0u)  mm.run(tQ0, tK, cT);
            else                 mm.run(tQ1, tK, cT);
            if (db + 1u < 4u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        cT.store(tTmp);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // ReLU + weight accumulation in registers (zero sAcc SRAM traffic!)
        #pragma unroll
        for (uint u = 0u; u < 8u; u++) {
            const uint idx = tid + u * 128u;
            const uint dt  = idx >> 5;
            if (dt < t_rem) {
                const float ws = w_idx[uint64_t(t0 + dt) * args.H_idx + h] * args.w_scale;
                acc[u] = fma(max(sTmp[idx], 0.0f), ws, acc[u]);
            }
        }
    }

    // 3) Store final scores with causal mask (coalesced across 32 lanes!)
    #pragma unroll
    for (uint u = 0u; u < 8u; u++) {
        const uint idx = tid + u * 128u;
        const uint dt  = idx >> 5;
        const uint dk  = idx & 31u;
        if (dt < t_rem && dk < k_rem) {
            const uint t  = t0 + dt;
            const uint ik = ik0 + dk;
            scores[uint64_t(t) * args.n_kv + ik] =
                (ik <= args.pos0 + t) ? acc[u] : -INFINITY;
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

// 25c) chonk_ops_mqa_attn_paged_prefill_tc — R5-5 Native-FP32 Metal 4 Flash
//      Tensor Core 16-Head Shared-KV BKV=64 MQA Prefill (T >= 16, H_q == 16,
//      D_kv == 256). Both Q*K^T (16x64x32) and P*V (16x32x32 DB) execute in
//      native FP32 on M5 Pro Tensor Core (zero FP16 softmax drift, exact
//      <5e-5 parity on sharp LLM attention + ~1.7-2.0x faster than scalar!).
//      Total SRAM = 16 KiB (sQ) + 12 KiB union = 28 KiB (< 32 KiB).
//      Grid (1, T, 1), TG (128, 1, 1).
kernel void chonk_ops_mqa_attn_paged_prefill_tc(
        device const float            *q          [[buffer(0)]],
        device const uint64_t         *slab_ptrs  [[buffer(1)]],
        device const uint32_t         *page_table [[buffer(2)]],
        device const int              *topk_ids   [[buffer(3)]],
        device float                  *out        [[buffer(4)]],
        constant chonk_args_mqa_paged &args       [[buffer(5)]],
        uint2 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]],
        uint  sg   [[simdgroup_index_in_threadgroup]]) {
    const uint t = tgid.y;
    if (t >= args.T) return;

    const uint lane = tid & 31u;
    const uint row_bytes = 8u * 34u;
    const uint max_pos = min(args.pos0 + t, args.n_kv - 1u);
    const uint n_steps = args.use_topk ? args.topk : (max_pos + 1u);
    device const int *trow = topk_ids + uint64_t(t) * args.topk;

    threadgroup float sQ[16u * 256u]; // 16 KiB exact FP32 Q
    threadgroup union {
        struct {
            float sK[64u * 32u];      // 8 KiB exact FP32 K[64, 32]
            float sS[16u * 64u];      // 4 KiB FP32 scores
        } qk;
        struct {
            float sV[2][32u * 32u];   // 8 KiB DB FP32 V[32, 32]
            float sP[16u * 64u];      // 4 KiB FP32 softmax weights (aliases sS!)
        } pv;
    } smem; // 28 KiB total
    threadgroup int   s_ik[64u];
    threadgroup float sAlpha[16u], sM[16u], sL[16u];

    device const float *qbase = q + uint64_t(t) * 16u * 256u;
    for (uint i = tid; i < 16u * 64u; i += 128u) {
        *(threadgroup float4 *)(sQ + i * 4u) = *(device const float4 *)(qbase + i * 4u);
    }
    if (tid < 16u) { sM[tid] = -INFINITY; sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mmQ0;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mmQ;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mmV;

    auto tK  = tensor(smem.qk.sK,      dextents<int32_t, 2>(32, 64), array<int, 2>({1, 32}));
    auto tS  = tensor(smem.qk.sS,      dextents<int32_t, 2>(64, 16), array<int, 2>({1, 64}));
    auto tP0 = tensor(smem.pv.sP,      dextents<int32_t, 2>(32, 16), array<int, 2>({1, 64}));
    auto tP1 = tensor(smem.pv.sP + 32, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 64}));
    auto tV0 = tensor(smem.pv.sV[0],   dextents<int32_t, 2>(32, 32), array<int, 2>({1, 32}));
    auto tV1 = tensor(smem.pv.sV[1],   dextents<int32_t, 2>(32, 32), array<int, 2>({1, 32}));

    auto cO0 = mmV.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto cO1 = mmV.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto cO2 = mmV.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto cO3 = mmV.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto cO4 = mmV.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto cO5 = mmV.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto cO6 = mmV.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    auto cO7 = mmV.get_destination_cooperative_tensor<decltype(tP0), decltype(tV0), float>();
    #pragma unroll
    for (uint i = 0u; i < cO0.get_capacity(); i++) {
        cO0[i] = 0.0f; cO1[i] = 0.0f; cO2[i] = 0.0f; cO3[i] = 0.0f;
        cO4[i] = 0.0f; cO5[i] = 0.0f; cO6[i] = 0.0f; cO7[i] = 0.0f;
    }

    const uint kr = tid >> 1;          // 0..63 key row
    const uint kh = (tid & 1u) * 16u;  // 0 or 16
    const uint vr = tid >> 2;          // 0..31 V row
    const uint vc = (tid & 3u) * 8u;   // 0, 8, 16, 24 within 32-dim Q8_0 block

    for (uint s0 = 0u; s0 < n_steps; s0 += 64u) {
        const uint rem = min(64u, n_steps - s0);
        if (tid < 64u) {
            if (tid < rem) {
                int ik_i = args.use_topk ? trow[s0 + tid] : (int)(s0 + tid);
                s_ik[tid] = (ik_i >= 0 && (uint)ik_i <= max_pos) ? ik_i : -1;
            } else {
                s_ik[tid] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const int ik_k = s_ik[kr];
        const bool vk  = (ik_k >= 0);
        device const chonk_block_q8_0 *krow = vk
            ? kv_paged_row(slab_ptrs, page_table, args.k_layer_off, (uint)ik_k, row_bytes)
            : nullptr;

        auto tQ0 = tensor(sQ, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256}));
        auto cS  = mmQ.get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
        for (uint b = 0u; b < 8u; b++) {
            threadgroup float4 *kdst = (threadgroup float4 *)(smem.qk.sK + kr * 32u + kh);
            if (vk) {
                const float sc = float(as_type<half>(krow[b].d));
                device const packed_char4 *q4 = (device const packed_char4 *)(krow[b].qs + kh);
                for (uint g = 0u; g < 4u; g++) {
                    const packed_char4 qv = q4[g];
                    kdst[g] = float4((float)qv.x, (float)qv.y, (float)qv.z, (float)qv.w) * sc;
                }
            } else {
                kdst[0] = float4(0.0f); kdst[1] = float4(0.0f);
                kdst[2] = float4(0.0f); kdst[3] = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto tQb = tensor(sQ + b * 32u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256}));
            if (b == 0u) mmQ0.run(tQb, tK, cS);
            else         mmQ.run(tQb, tK, cS);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        cS.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool ok0 = (s_ik[lane] >= 0);
        const bool ok1 = (s_ik[lane + 32u] >= 0);
        for (uint u = 0u; u < 4u; u++) {
            const uint h = sg * 4u + u;
            const float sc0 = ok0 ? (smem.qk.sS[h * 64u + lane]       * args.scale) : -INFINITY;
            const float sc1 = ok1 ? (smem.qk.sS[h * 64u + lane + 32u] * args.scale) : -INFINITY;
            const float row_max = simd_max(max(sc0, sc1));
            const float m_old = sM[h];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            const float p0 = ok0 ? exp(sc0 - m_new) : 0.0f;
            const float p1 = ok1 ? exp(sc1 - m_new) : 0.0f;
            const float p_sum = simd_sum(p0 + p1);
            smem.pv.sP[h * 64u + lane]       = p0;
            smem.pv.sP[h * 64u + lane + 32u] = p1;
            if (lane == 0u) {
                sAlpha[h] = alpha;
                sM[h] = m_new;
                sL[h] = fma(sL[h], alpha, p_sum);
            }
        }

        const int ik_v0 = s_ik[vr];
        const int ik_v1 = s_ik[vr + 32u];
        const bool vv0 = (ik_v0 >= 0);
        const bool vv1 = (ik_v1 >= 0);
        device const chonk_block_q8_0 *vr0 = vv0
            ? kv_paged_row(slab_ptrs, page_table, args.v_layer_off, (uint)ik_v0, row_bytes)
            : nullptr;
        device const chonk_block_q8_0 *vr1 = vv1
            ? kv_paged_row(slab_ptrs, page_table, args.v_layer_off, (uint)ik_v1, row_bytes)
            : nullptr;

        #define CHONK_MQA_LOAD_VF(BUF_I, VROW, VV, B_IDX) \
            { \
                threadgroup float4 *vdst = (threadgroup float4 *)(smem.pv.sV[BUF_I] + vr * 32u + vc); \
                if (VV) { \
                    const float sc = float(as_type<half>((VROW)[B_IDX].d)); \
                    device const packed_char4 *q4 = (device const packed_char4 *)((VROW)[B_IDX].qs + vc); \
                    const packed_char4 a0 = q4[0], a1 = q4[1]; \
                    vdst[0] = float4((float)a0.x, (float)a0.y, (float)a0.z, (float)a0.w) * sc; \
                    vdst[1] = float4((float)a1.x, (float)a1.y, (float)a1.z, (float)a1.w) * sc; \
                } else { \
                    vdst[0] = float4(0.0f); vdst[1] = float4(0.0f); \
                } \
            }

        CHONK_MQA_LOAD_VF(0, vr0, vv0, 0);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint i = 0u; i < cO0.get_capacity(); i++) {
            if (cO0.is_valid_element(i)) {
                const float a = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                cO0[i] *= a; cO1[i] *= a; cO2[i] *= a; cO3[i] *= a;
                cO4[i] *= a; cO5[i] *= a; cO6[i] *= a; cO7[i] *= a;
            }
        }

        CHONK_MQA_LOAD_VF(1, vr0, vv0, 1); mmV.run(tP0, tV0, cO0); threadgroup_barrier(mem_flags::mem_threadgroup);
        CHONK_MQA_LOAD_VF(0, vr0, vv0, 2); mmV.run(tP0, tV1, cO1); threadgroup_barrier(mem_flags::mem_threadgroup);
        CHONK_MQA_LOAD_VF(1, vr0, vv0, 3); mmV.run(tP0, tV0, cO2); threadgroup_barrier(mem_flags::mem_threadgroup);
        CHONK_MQA_LOAD_VF(0, vr0, vv0, 4); mmV.run(tP0, tV1, cO3); threadgroup_barrier(mem_flags::mem_threadgroup);
        CHONK_MQA_LOAD_VF(1, vr0, vv0, 5); mmV.run(tP0, tV0, cO4); threadgroup_barrier(mem_flags::mem_threadgroup);
        CHONK_MQA_LOAD_VF(0, vr0, vv0, 6); mmV.run(tP0, tV1, cO5); threadgroup_barrier(mem_flags::mem_threadgroup);
        CHONK_MQA_LOAD_VF(1, vr0, vv0, 7); mmV.run(tP0, tV0, cO6); threadgroup_barrier(mem_flags::mem_threadgroup);
        if (rem > 32u) {
            CHONK_MQA_LOAD_VF(0, vr1, vv1, 0); mmV.run(tP0, tV1, cO7); threadgroup_barrier(mem_flags::mem_threadgroup);
            CHONK_MQA_LOAD_VF(1, vr1, vv1, 1); mmV.run(tP1, tV0, cO0); threadgroup_barrier(mem_flags::mem_threadgroup);
            CHONK_MQA_LOAD_VF(0, vr1, vv1, 2); mmV.run(tP1, tV1, cO1); threadgroup_barrier(mem_flags::mem_threadgroup);
            CHONK_MQA_LOAD_VF(1, vr1, vv1, 3); mmV.run(tP1, tV0, cO2); threadgroup_barrier(mem_flags::mem_threadgroup);
            CHONK_MQA_LOAD_VF(0, vr1, vv1, 4); mmV.run(tP1, tV1, cO3); threadgroup_barrier(mem_flags::mem_threadgroup);
            CHONK_MQA_LOAD_VF(1, vr1, vv1, 5); mmV.run(tP1, tV0, cO4); threadgroup_barrier(mem_flags::mem_threadgroup);
            CHONK_MQA_LOAD_VF(0, vr1, vv1, 6); mmV.run(tP1, tV1, cO5); threadgroup_barrier(mem_flags::mem_threadgroup);
            CHONK_MQA_LOAD_VF(1, vr1, vv1, 7); mmV.run(tP1, tV0, cO6); threadgroup_barrier(mem_flags::mem_threadgroup);
            mmV.run(tP1, tV1, cO7);
        } else {
            mmV.run(tP0, tV1, cO7);
        }
        #undef CHONK_MQA_LOAD_VF
        if (s0 + 64u < n_steps) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < cO0.get_capacity(); i++) {
        if (cO0.is_valid_element(i)) {
            const float lg  = sL[uint(cO0.get_multidimensional_index(i)[1])];
            const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            cO0[i] *= inv; cO1[i] *= inv; cO2[i] *= inv; cO3[i] *= inv;
            cO4[i] *= inv; cO5[i] *= inv; cO6[i] *= inv; cO7[i] *= inv;
        }
    }
    device float *obase = out + uint64_t(t) * 16u * 256u;
    cO0.store(tensor(obase +   0u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256})));
    cO1.store(tensor(obase +  32u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256})));
    cO2.store(tensor(obase +  64u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256})));
    cO3.store(tensor(obase +  96u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256})));
    cO4.store(tensor(obase + 128u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256})));
    cO5.store(tensor(obase + 160u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256})));
    cO6.store(tensor(obase + 192u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256})));
    cO7.store(tensor(obase + 224u, dextents<int32_t, 2>(32, 16), array<int, 2>({1, 256})));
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

// 29) chonk_ops_indexer_score_slots — 64-token page-coalesced ragged multi-slot indexer
//     (exact same dot+simd_sum+fma order as _paged => Tier-A memcmp == 0!).
//     Grid (ceil(max_n_kv/64), B, 1), TG (128, 1, 1): 1 KV page (64 keys) per TG.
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
    const uint page_idx = tgid.x;
    const uint ik_base  = page_idx * 64u;
    const uint t        = tgid.y;
    if (t >= args.B || ik_base >= args.max_n_kv) return;

    const uint pos = slot_pos[t];
    if (pos + 1u <= args.topk || ik_base > pos) return;

    const uint lane  = tid & 31u;
    const uint k_rem = min(64u, min(pos + 1u, args.max_n_kv) - ik_base);
    const uint nb    = args.D_idx / 32u;
    const uint row_bytes = nb * 34u;

    device const uint32_t *ptab = page_tables + uint64_t(slot_ids[t]) * args.max_pages;
    const uint32_t pp = ptab[page_idx];
    const uint32_t slab_idx   = pp >> 10;
    const uint32_t local_row0 = (pp & 1023u) * 64u;
    device const uint8_t *page_base =
        (device const uint8_t *)slab_ptrs[slab_idx] + args.idx_layer_off +
        uint64_t(local_row0) * row_bytes;

    const uint d0 = lane * 4u;
    const bool use_sq = (args.D_idx <= 128u && args.H_idx <= 8u);
    threadgroup float4 sQ[8][32]; // 4 KiB
    threadgroup float  sW[8];     // 32 B
    threadgroup float  sOut[64];  // 256 B

    device const float *qbase = q_idx + uint64_t(t) * args.H_idx * args.D_idx;
    device const float *wbase = w_idx + uint64_t(t) * args.H_idx;
    if (use_sq) {
        for (uint h = sg; h < args.H_idx; h += 4u) {
            sQ[h][lane] = (d0 < args.D_idx)
                ? *(device const float4 *)(qbase + uint64_t(h) * args.D_idx + d0)
                : float4(0.0f);
            if (lane == 0u) sW[h] = wbase[h] * args.w_scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = sg; k < k_rem; k += 4u) {
        device const chonk_block_q8_0 *krow =
            (device const chonk_block_q8_0 *)(page_base + uint64_t(k) * row_bytes);
        float4 kv = float4(0.0f);
        if (d0 < args.D_idx) {
            const uint b = d0 >> 5;
            const uint g = (d0 >> 2) & 7u;
            const float sc = float(as_type<half>(krow[b].d));
            const packed_char4 q4 = ((device const packed_char4 *)krow[b].qs)[g];
            kv = float4((float)q4.x, (float)q4.y, (float)q4.z, (float)q4.w) * sc;
        }
        float total = 0.0f;
        if (use_sq) {
            for (uint h = 0u; h < args.H_idx; h++) {
                const float p = (d0 < args.D_idx) ? dot(sQ[h][lane], kv) : 0.0f;
                const float s = simd_sum(p);
                if (lane == 0u) total = fma(max(s, 0.0f), sW[h], total);
            }
        } else {
            for (uint h = 0u; h < args.H_idx; h++) {
                float p = 0.0f;
                if (d0 < args.D_idx) {
                    const float4 qv = *(device const float4 *)(qbase + uint64_t(h) * args.D_idx + d0);
                    p = dot(qv, kv);
                }
                const float s = simd_sum(p);
                if (lane == 0u) total = fma(max(s, 0.0f), wbase[h] * args.w_scale, total);
            }
        }
        if (lane == 0u) sOut[k] = total;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < k_rem) {
        scores[uint64_t(t) * args.max_n_kv + (ik_base + tid)] = sOut[tid];
    }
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
