/*
 * chonk_vision.metal — Metal 4 compute kernels for Pixtral 30-layer ViT
 * (NemoChonk-Nano mmproj-BF16.gguf).
 */
#include <metal_stdlib>
using namespace metal;

struct vis_args_norm {
    uint32_t N;
    uint32_t D;
    float    eps;
    uint32_t _pad;
};
static_assert(sizeof(vis_args_norm) == 16, "vis_args_norm size");

struct vis_args_linear {
    uint32_t N;
    uint32_t I;
    uint32_t O;
    uint32_t _pad;
};
static_assert(sizeof(vis_args_linear) == 16, "vis_args_linear size");

struct vis_args_rope {
    uint32_t N;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t nx;
    float    freq_base;
    float    freq_scale_odd;
    uint32_t _pad0;
    uint32_t _pad1;
};
static_assert(sizeof(vis_args_rope) == 32, "vis_args_rope size");

struct vis_args_mha {
    uint32_t N;
    uint32_t n_heads;
    uint32_t head_dim;
    float    scale;
};
static_assert(sizeof(vis_args_mha) == 16, "vis_args_mha size");

struct vis_args_elem {
    uint32_t count;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};
static_assert(sizeof(vis_args_elem) == 16, "vis_args_elem size");

struct vis_args_unfold {
    uint32_t nx;
    uint32_t ny;
    uint32_t D;
    uint32_t _pad;
};
static_assert(sizeof(vis_args_unfold) == 16, "vis_args_unfold size");

/* --- 1. RMSNorm [N, D] with F32 weight --- */
kernel void vis_rms_norm_f32(device const float *x      [[buffer(0)]],
                             device const float *w      [[buffer(1)]],
                             device float       *y      [[buffer(2)]],
                             constant vis_args_norm &a  [[buffer(3)]],
                             uint row                   [[threadgroup_position_in_grid]],
                             uint tid                   [[thread_index_in_threadgroup]],
                             uint tg_size               [[threads_per_threadgroup]]) {
    if (row >= a.N) return;
    device const float *xr = x + (size_t)row * a.D;
    device float       *yr = y + (size_t)row * a.D;

    float sum = 0.0f;
    for (uint i = tid; i < a.D; i += tg_size) {
        float v = xr[i];
        sum += v * v;
    }
    sum = simd_sum(sum);
    threadgroup float sbuf[8];
    uint sg = tid >> 5;
    if ((tid & 31u) == 0u) sbuf[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    if (sg == 0u) {
        uint n_sg = (tg_size + 31u) >> 5;
        float v = (tid < n_sg) ? sbuf[tid] : 0.0f;
        total = simd_sum(v);
        if (tid == 0u) sbuf[0] = rsqrt(total / (float)a.D + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sbuf[0];
    for (uint i = tid; i < a.D; i += tg_size) {
        yr[i] = xr[i] * inv * w[i];
    }
}

/* --- 2. Linear BF16: Y[N, O] = X[N, I] * W_bf16[O, I]^T --- */
/* Each simdgroup (32 threads) computes 4 rows of N x 1 output column O,
 * or 1 row x 4 cols? Computing 4 rows (n0..n3) for 1 output col `o` amortizes
 * reading W_bf16[o, :] 4x across registers with zero shared-memory overhead! */
kernel void vis_linear_bf16(device const float  *x      [[buffer(0)]],
                            device const ushort *w      [[buffer(1)]],
                            device float        *y      [[buffer(2)]],
                            constant vis_args_linear &a [[buffer(3)]],
                            uint2 gid                   [[threadgroup_position_in_grid]],
                            uint  tid                   [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint o = gid.x * 4u + sg;
    uint n0 = gid.y * 4u;
    if (o >= a.O || n0 >= a.N) return;

    uint n_rem = min(4u, a.N - n0);
    device const ushort *wr = w + (size_t)o * a.I;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const float *x0 = x + (size_t)(n0 + 0u) * a.I;
    device const float *x1 = x + (size_t)(n0 + (n_rem > 1u ? 1u : 0u)) * a.I;
    device const float *x2 = x + (size_t)(n0 + (n_rem > 2u ? 2u : 0u)) * a.I;
    device const float *x3 = x + (size_t)(n0 + (n_rem > 3u ? 3u : 0u)) * a.I;

    for (uint k = lane * 4u; k < a.I; k += 128u) {
        ushort4 bw = *(device const ushort4 *)(wr + k);
        float4 wf = float4(as_type<float>((uint)bw.x << 16),
                           as_type<float>((uint)bw.y << 16),
                           as_type<float>((uint)bw.z << 16),
                           as_type<float>((uint)bw.w << 16));
        acc0 += dot(*(device const float4 *)(x0 + k), wf);
        if (n_rem > 1u) acc1 += dot(*(device const float4 *)(x1 + k), wf);
        if (n_rem > 2u) acc2 += dot(*(device const float4 *)(x2 + k), wf);
        if (n_rem > 3u) acc3 += dot(*(device const float4 *)(x3 + k), wf);
    }

    acc0 = simd_sum(acc0);
    if (n_rem > 1u) acc1 = simd_sum(acc1);
    if (n_rem > 2u) acc2 = simd_sum(acc2);
    if (n_rem > 3u) acc3 = simd_sum(acc3);

    if (lane == 0u) {
        y[(size_t)(n0 + 0u) * a.O + o] = acc0;
        if (n_rem > 1u) y[(size_t)(n0 + 1u) * a.O + o] = acc1;
        if (n_rem > 2u) y[(size_t)(n0 + 2u) * a.O + o] = acc2;
        if (n_rem > 3u) y[(size_t)(n0 + 3u) * a.O + o] = acc3;
    }
}

/* --- 3. Linear F32: Y[N, O] = X[N, I] * W_f32[O, I]^T --- */
kernel void vis_linear_f32(device const float *x        [[buffer(0)]],
                           device const float *w        [[buffer(1)]],
                           device float       *y        [[buffer(2)]],
                           constant vis_args_linear &a  [[buffer(3)]],
                           uint2 gid                    [[threadgroup_position_in_grid]],
                           uint  tid                    [[thread_index_in_threadgroup]]) {
    uint sg = tid >> 5;
    uint lane = tid & 31u;
    uint o = gid.x * 4u + sg;
    uint n0 = gid.y * 4u;
    if (o >= a.O || n0 >= a.N) return;

    uint n_rem = min(4u, a.N - n0);
    device const float *wr = w + (size_t)o * a.I;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    device const float *x0 = x + (size_t)(n0 + 0u) * a.I;
    device const float *x1 = x + (size_t)(n0 + (n_rem > 1u ? 1u : 0u)) * a.I;
    device const float *x2 = x + (size_t)(n0 + (n_rem > 2u ? 2u : 0u)) * a.I;
    device const float *x3 = x + (size_t)(n0 + (n_rem > 3u ? 3u : 0u)) * a.I;

    for (uint k = lane * 4u; k < a.I; k += 128u) {
        float4 wf = *(device const float4 *)(wr + k);
        acc0 += dot(*(device const float4 *)(x0 + k), wf);
        if (n_rem > 1u) acc1 += dot(*(device const float4 *)(x1 + k), wf);
        if (n_rem > 2u) acc2 += dot(*(device const float4 *)(x2 + k), wf);
        if (n_rem > 3u) acc3 += dot(*(device const float4 *)(x3 + k), wf);
    }

    acc0 = simd_sum(acc0);
    if (n_rem > 1u) acc1 = simd_sum(acc1);
    if (n_rem > 2u) acc2 = simd_sum(acc2);
    if (n_rem > 3u) acc3 = simd_sum(acc3);

    if (lane == 0u) {
        y[(size_t)(n0 + 0u) * a.O + o] = acc0;
        if (n_rem > 1u) y[(size_t)(n0 + 1u) * a.O + o] = acc1;
        if (n_rem > 2u) y[(size_t)(n0 + 2u) * a.O + o] = acc2;
        if (n_rem > 3u) y[(size_t)(n0 + 3u) * a.O + o] = acc3;
    }
}

/* --- 4. 2D RoPE (Pixtral interleaved-freq standard adjacent-pair) ---
 * Matches llama.cpp mtmd_graph::build_rope_2d(..., interleave_freq=true).
 * dims [0, head_dim/2): pos_h, inv_freq = freq_base^(-2*i / (head_dim/2))
 * dims [head_dim/2, head_dim): pos_w, inv_freq = freq_scale_odd * freq_base^(-2*i / (head_dim/2))
 */
kernel void vis_rope_2d_f32(device float *qk           [[buffer(0)]],
                            constant vis_args_rope &a  [[buffer(1)]],
                            uint2 gid                  [[thread_position_in_grid]]) {
    uint half_pairs = a.head_dim >> 2; /* head_dim / 4 = 32 pairs per half */
    uint total_pairs = a.n_heads * (a.head_dim >> 1);
    uint idx = gid.x;
    uint p = gid.y;
    if (p >= a.N || idx >= total_pairs) return;

    uint h = idx / (a.head_dim >> 1);
    uint pair = idx % (a.head_dim >> 1);
    uint pos_h = p / a.nx;
    uint pos_w = p % a.nx;

    float pos;
    uint i;
    float scale;
    if (pair < half_pairs) {
        pos = (float)pos_h;
        i = pair;
        scale = 1.0f;
    } else {
        pos = (float)pos_w;
        i = pair - half_pairs;
        scale = a.freq_scale_odd;
    }

    float freq = scale * pow(a.freq_base, -2.0f * (float)i / (float)(a.head_dim >> 1));
    float angle = pos * freq;
    float c = cos(angle);
    float s = sin(angle);

    size_t base = ((size_t)p * a.n_heads + h) * a.head_dim + (pair << 1);
    float x0 = qk[base];
    float x1 = qk[base + 1];
    qk[base]     = x0 * c - x1 * s;
    qk[base + 1] = x0 * s + x1 * c;
}

/* --- 5. Online-softmax Bidirectional Multi-Head Attention ---
 * Q, K, V, Out are [N, n_heads * head_dim] (head_dim = 128).
 * One simdgroup (32 threads) per (query_pos, head); each lane holds 4 dims of head_dim=128.
 */
kernel void vis_mha_f32(device const float *Q          [[buffer(0)]],
                        device const float *K          [[buffer(1)]],
                        device const float *V          [[buffer(2)]],
                        device float       *O          [[buffer(3)]],
                        constant vis_args_mha &a       [[buffer(4)]],
                        uint2 gid                      [[threadgroup_position_in_grid]],
                        uint  lane                     [[thread_index_in_threadgroup]]) {
    uint h = gid.x;
    uint iq = gid.y;
    if (h >= a.n_heads || iq >= a.N) return;

    uint stride = a.n_heads * a.head_dim;
    device const float *q_ptr = Q + (size_t)iq * stride + h * a.head_dim + lane * 4u;
    float4 qv = *(device const float4 *)q_ptr;

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float4 acc = float4(0.0f);

    size_t head_off = (size_t)h * a.head_dim + lane * 4u;
    for (uint ik = 0; ik < a.N; ik++) {
        size_t off = (size_t)ik * stride + head_off;
        float4 kv = *(device const float4 *)(K + off);
        float s = simd_sum(dot(qv, kv)) * a.scale;

        float m_new = max(m_val, s);
        float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
        float p = exp(s - m_new);
        l_val = l_val * alpha + p;
        float4 vv = *(device const float4 *)(V + off);
        acc = acc * alpha + p * vv;
        m_val = m_new;
    }

    float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
    *(device float4 *)(O + (size_t)iq * stride + head_off) = acc * inv_l;
}

/* --- 6. Elementwise residual add, SwiGLU, GELU --- */
kernel void vis_add_f32(device float       *dst        [[buffer(0)]],
                        device const float *src        [[buffer(1)]],
                        constant vis_args_elem &a      [[buffer(2)]],
                        uint gid                       [[thread_position_in_grid]]) {
    if (gid < a.count) dst[gid] += src[gid];
}

kernel void vis_silu_mul_f32(device const float *gate  [[buffer(0)]],
                             device const float *up    [[buffer(1)]],
                             device float       *out   [[buffer(2)]],
                             constant vis_args_elem &a [[buffer(3)]],
                             uint gid                  [[thread_position_in_grid]]) {
    if (gid < a.count) {
        float g = gate[gid];
        float s = g / (1.0f + exp(-g));
        out[gid] = s * up[gid];
    }
}

kernel void vis_gelu_f32(device float *x               [[buffer(0)]],
                         constant vis_args_elem &a     [[buffer(1)]],
                         uint gid                      [[thread_position_in_grid]]) {
    if (gid < a.count) {
        float v = x[gid];
        const float k = 0.7978845608028654f; /* sqrt(2/pi) */
        float inner = k * (v + 0.044715f * v * v * v);
        x[gid] = 0.5f * v * (1.0f + tanh(inner));
    }
}

/* --- 7. 2x2 Spatial Patch Merger Unfold ---
 * Input:  in[ny * nx, D]
 * Output: out[(ny/2) * (nx/2), D * 4]
 * Matches llama.cpp pixtral.cpp: permute(2,0,1,3) -> im2col(2,2,stride=2)
 * => out_idx = c * 4 + dy * 2 + dx.
 */
kernel void vis_patch_merge_unfold(device const float   *in   [[buffer(0)]],
                                   device float         *out  [[buffer(1)]],
                                   constant vis_args_unfold &a [[buffer(2)]],
                                   uint2 gid                  [[thread_position_in_grid]]) {
    uint px = a.nx >> 1;
    uint py = a.ny >> 1;
    uint n_out = px * py;
    uint c = gid.x;
    uint op = gid.y;
    if (c >= a.D || op >= n_out) return;

    uint oy = op / px;
    uint ox = op % px;
    uint y0 = oy * 2u;
    uint x0 = ox * 2u;

    size_t dst_base = (size_t)op * (a.D * 4u) + (size_t)c * 4u;
    out[dst_base + 0u] = in[((size_t)(y0 + 0u) * a.nx + (x0 + 0u)) * a.D + c];
    out[dst_base + 1u] = in[((size_t)(y0 + 0u) * a.nx + (x0 + 1u)) * a.D + c];
    out[dst_base + 2u] = in[((size_t)(y0 + 1u) * a.nx + (x0 + 0u)) * a.D + c];
    out[dst_base + 3u] = in[((size_t)(y0 + 1u) * a.nx + (x0 + 1u)) * a.D + c];
}
