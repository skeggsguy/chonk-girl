/*
 * chonk_vision.metal — Metal 4 compute kernels for Pixtral 30-layer ViT
 * (NemoChonk-Nano mmproj-BF16.gguf).
 *
 * Uses native bfloat (BF16, full FP32 exponent range ±3.4e38) for all matmul2d
 * operands and FP32 accumulation so large ViT SwiGLU/attention activations
 * (> 65504, which overflow FP16 half to Inf -> NaN) can never overflow.
 */
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#pragma clang fp contract(off)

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
        sum = fma(v, v, sum);
    }
    sum = simd_sum(sum);
    threadgroup float sbuf[8];
    threadgroup float s_inv[1];
    uint sg = tid >> 5;
    if ((tid & 31u) == 0u) sbuf[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint n_sg = (tg_size + 31u) >> 5;
        float v = (tid < n_sg) ? sbuf[tid] : 0.0f;
        float total = simd_sum(v);
        if (tid == 0u) s_inv[0] = rsqrt(total / (float)a.D + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = s_inv[0];
    for (uint i = tid; i < a.D; i += tg_size) {
        yr[i] = xr[i] * inv * w[i];
    }
}

/* --- 2. Linear BF16: Y[N, O] = X[N, I] * W_bf16[O, I]^T ---
 * Metal 4 matmul2d Tensor Core GEMM (BM=64, BN=128, BK=32, 12 KiB SRAM).
 * Stages X[BM, BK] (FP32 -> bfloat) and W[BN, BK] (lossless native bfloat)
 * into threadgroup memory and accumulates in FP32 cooperative tensors.
 * Grid: (ceil(O/128), ceil(N/64), 1), TG: (128, 1, 1).
 */
#define DEF_VIS_LINEAR_BF16(NAME, OUT_T, IS_BF16_OUT) \
kernel void NAME(device const float  *x       [[buffer(0)]], \
                 device const bfloat *w       [[buffer(1)]], \
                 device OUT_T        *y       [[buffer(2)]], \
                 constant vis_args_linear &a  [[buffer(3)]], \
                 uint2 tgid                   [[threadgroup_position_in_grid]], \
                 uint  tid                    [[thread_index_in_threadgroup]]) { \
    constexpr uint BM = 64u; \
    constexpr uint BN = 128u; \
    constexpr uint BK = 32u; \
    const uint m0 = tgid.y * BM; \
    const uint n0 = tgid.x * BN; \
    if (m0 >= a.N || n0 >= a.O) return; \
    threadgroup bfloat sA[BM * BK]; \
    threadgroup bfloat sB[BN * BK]; \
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
    const uint a_r = tid >> 1; \
    const uint a_c = (tid & 1u) * 16u; \
    const uint gm  = m0 + a_r; \
    const bool valid_m = (gm < a.N); \
    const size_t x_row_off = valid_m ? ((size_t)gm * a.I) : 0u; \
    const uint gn = n0 + tid; \
    const bool valid_n = (gn < a.O); \
    const size_t w_row_off = valid_n ? ((size_t)gn * a.I) : 0u; \
    const uint nblk = (a.I + BK - 1u) / BK; \
    const bfloat4 z4 = bfloat4(bfloat(0.0f)); \
    for (uint b = 0u; b < nblk; b++) { \
        const uint k0 = b * BK; \
        const bool full_k = (k0 + BK <= a.I); \
        threadgroup bfloat4 *adst = (threadgroup bfloat4 *)(sA + a_r * BK + a_c); \
        if (valid_m && full_k) { \
            device const float4 *x4 = (device const float4 *)(x + x_row_off + k0 + a_c); \
            adst[0] = bfloat4(x4[0]); adst[1] = bfloat4(x4[1]); \
            adst[2] = bfloat4(x4[2]); adst[3] = bfloat4(x4[3]); \
        } else if (valid_m) { \
            for (uint g = 0u; g < 4u; g++) { \
                uint c = k0 + a_c + g * 4u; \
                adst[g] = (c + 4u <= a.I) \
                    ? bfloat4(*(device const float4 *)(x + x_row_off + c)) \
                    : z4; \
            } \
        } else { \
            adst[0] = z4; adst[1] = z4; adst[2] = z4; adst[3] = z4; \
        } \
        threadgroup bfloat4 *bdst = (threadgroup bfloat4 *)(sB + tid * BK); \
        if (valid_n && full_k) { \
            device const bfloat4 *w4 = (device const bfloat4 *)(w + w_row_off + k0); \
            bdst[0] = w4[0]; bdst[1] = w4[1]; bdst[2] = w4[2]; bdst[3] = w4[3]; \
            bdst[4] = w4[4]; bdst[5] = w4[5]; bdst[6] = w4[6]; bdst[7] = w4[7]; \
        } else if (valid_n) { \
            for (uint g = 0u; g < 8u; g++) { \
                uint c = k0 + g * 4u; \
                bdst[g] = (c + 4u <= a.I) \
                    ? *(device const bfloat4 *)(w + w_row_off + c) \
                    : z4; \
            } \
        } else { \
            bdst[0] = z4; bdst[1] = z4; bdst[2] = z4; bdst[3] = z4; \
            bdst[4] = z4; bdst[5] = z4; bdst[6] = z4; bdst[7] = z4; \
        } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        if (b == 0u) mm0.run(tA, tB, cT); \
        else         mm.run(tA, tB, cT); \
        if (b + 1u < nblk) threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    if (IS_BF16_OUT) { \
        for (uint16_t i = 0u; i < cT.get_capacity(); i++) { \
            if (cT.is_valid_element(i)) { \
                auto idx = cT.get_multidimensional_index(i); \
                const uint r = m0 + uint(idx[1]); \
                const uint c = n0 + uint(idx[0]); \
                if (r < a.N && c < a.O) y[(size_t)r * a.O + c] = OUT_T(cT[i]); \
            } \
        } \
    } else { \
        const int rem_n = int(min(BN, a.O - n0)); \
        const int rem_m = int(min(BM, a.N - m0)); \
        auto tY = tensor((device float *)(y) + (size_t)m0 * a.O + n0, \
                         dextents<int32_t, 2>(rem_n, rem_m), \
                         array<int, 2>({1, int(a.O)})); \
        cT.store(tY); \
    } \
}

DEF_VIS_LINEAR_BF16(vis_linear_bf16,      float,  false)
DEF_VIS_LINEAR_BF16(vis_linear_bf16_bf16, bfloat, true)

/* --- 3. Linear F32: Y[N, O] = X[N, I] * W_f32[O, I]^T ---
 * Zero-SRAM native FP32 Metal 4 matmul2d (BM=64, BN=32, dynamic K).
 * Handles arbitrary I (including patch_embd I=588 and patch_merger I=8192).
 * Grid: (ceil(O/32), ceil(N/64), 1), TG: (128, 1, 1).
 */
kernel void vis_linear_f32(device const float *x        [[buffer(0)]],
                           device const float *w        [[buffer(1)]],
                           device float       *y        [[buffer(2)]],
                           constant vis_args_linear &a  [[buffer(3)]],
                           uint2 tgid                   [[threadgroup_position_in_grid]]) {
    const int n0 = int(tgid.x) * 32;
    const int m0 = int(tgid.y) * 64;
    if (n0 >= int(a.O) || m0 >= int(a.N)) return;

    const int rem_m = min(64, int(a.N) - m0);
    const int rem_n = min(32, int(a.O) - n0);

    auto mA = tensor((device float *)(x + (size_t)m0 * a.I),
                     dextents<int32_t, 2>(int(a.I), rem_m),
                     array<int, 2>({1, int(a.I)}));
    auto mB = tensor((device float *)(w + (size_t)n0 * a.I),
                     dextents<int32_t, 2>(int(a.I), rem_n),
                     array<int, 2>({1, int(a.I)}));
    auto mC = tensor(y + (size_t)m0 * a.O + n0,
                     dextents<int32_t, 2>(rem_n, rem_m),
                     array<int, 2>({1, int(a.O)}));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            64, 32, mpp::tensor_ops::dynamic_length_v<int>,
            false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mm;

    mm.run(mA, mB, mC);
}

/* --- 4. 2D RoPE (Pixtral interleaved-freq standard adjacent-pair) ---
 * Operates in-place on BF16 Q/K buffers using FP32 trig math.
 */
kernel void vis_rope_2d_bf16(device bfloat *qk          [[buffer(0)]],
                             constant vis_args_rope &a  [[buffer(1)]],
                             uint2 gid                  [[thread_position_in_grid]]) {
    uint half_pairs = a.head_dim >> 2;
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
    float x0 = float(qk[base]);
    float x1 = float(qk[base + 1]);
    qk[base]     = bfloat(fma(x0, c, -(x1 * s)));
    qk[base + 1] = bfloat(fma(x0, s,   x1 * c));
}

/* --- 5. FlashAttention Bidirectional Multi-Head Attention (Metal 4 matmul2d) ---
 * Q, K, V are [N, n_heads * head_dim] BF16; Out is [N, n_heads * head_dim] FP32.
 * Direct device-tensor Q, K, V feeds Metal 4 matmul2d across all 128 head dims
 * with zero K/V SRAM staging: BM=64, BN=64 (24.75 KiB SRAM, 2 barriers per 64
 * keys), full FP32 exponent range on Q/K/V/P, and FP32 softmax/output accumulators.
 * Grid: (ceil(N/64), n_heads, 1), TG: (128, 1, 1).
 */
kernel void vis_mha_bf16(device const bfloat *Q         [[buffer(0)]],
                         device const bfloat *K         [[buffer(1)]],
                         device const bfloat *V         [[buffer(2)]],
                         device float        *O         [[buffer(3)]],
                         constant vis_args_mha &a       [[buffer(4)]],
                         uint2 tgid                     [[threadgroup_position_in_grid]],
                         uint  tid                      [[thread_index_in_threadgroup]],
                         uint  sg                       [[simdgroup_index_in_threadgroup]]) {
    constexpr uint BM = 64u;
    constexpr uint BN = 64u;
    constexpr uint HD = 128u;

    const uint q0 = tgid.x * BM;
    const uint h  = tgid.y;
    if (h >= a.n_heads || q0 >= a.N) return;

    const uint rem_q  = min(BM, a.N - q0);
    const uint stride = a.n_heads * a.head_dim;
    const uint lane   = tid & 31u;

    threadgroup float  sS[BM * BN];      /* 16 KiB FP32 QK scores */
    threadgroup bfloat sP[BM * BN];      /*  8 KiB BF16 softmax probs */
    threadgroup float  sM[BM];
    threadgroup float  sL[BM];
    threadgroup float  sAlpha[BM];

    if (tid < BM) {
        sM[tid] = -INFINITY;
        sL[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, HD, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        metal::execution_simdgroups<4>> mmQK;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, 64, BN, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mmPV;
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, 64, mpp::tensor_ops::dynamic_length_v<int>, false, false, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mmPV_tail;

    auto mQ = tensor((device bfloat *)(Q + (size_t)q0 * stride + (size_t)h * HD),
                     dextents<int32_t, 2>(int(HD), int(rem_q)),
                     array<int, 2>({1, int(stride)}));
    auto tS = tensor(sS, dextents<int32_t, 2>(int(BN), int(BM)), array<int, 2>({1, int(BN)}));
    auto tP = tensor(sP, dextents<int32_t, 2>(int(BN), int(BM)), array<int, 2>({1, int(BN)}));

    auto mV_proto = tensor((device bfloat *)(V + (size_t)h * HD),
                           dextents<int32_t, 2>(64, int(BN)),
                           array<int, 2>({1, int(stride)}));
    auto cO0 = mmPV.get_destination_cooperative_tensor<decltype(tP), decltype(mV_proto), float>();
    auto cO1 = mmPV.get_destination_cooperative_tensor<decltype(tP), decltype(mV_proto), float>();
    #pragma unroll
    for (uint i = 0u; i < cO0.get_capacity(); i++) {
        cO0[i] = 0.0f;
        cO1[i] = 0.0f;
    }

    for (uint k0 = 0u; k0 < a.N; k0 += BN) {
        const uint rem_k = min(BN, a.N - k0);
        const size_t kv_off = (size_t)k0 * stride + (size_t)h * HD;

        /* 1. S = Q[rem_q, 128] @ K[rem_k, 128]^T -> sS[64, 64] */
        auto mK = tensor((device bfloat *)(K + kv_off),
                         dextents<int32_t, 2>(int(HD), int(rem_k)),
                         array<int, 2>({1, int(stride)}));
        mmQK.run(mQ, mK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 2. Online softmax: 4 simdgroups x 16 rows = 64 query rows */
        const bool ok0 = (lane < rem_k);
        const bool ok1 = (lane + 32u < rem_k);
        for (uint u = 0u; u < 16u; u++) {
            const uint r = sg * 16u + u;
            const float sc0 = ok0 ? (sS[r * BN + lane]       * a.scale) : -INFINITY;
            const float sc1 = ok1 ? (sS[r * BN + lane + 32u] * a.scale) : -INFINITY;
            const float row_max = simd_max(max(sc0, sc1));
            const float m_old = sM[r];
            const float m_new = max(m_old, row_max);
            const float alpha = (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
            const float p0 = ok0 ? exp(sc0 - m_new) : 0.0f;
            const float p1 = ok1 ? exp(sc1 - m_new) : 0.0f;
            const float p_sum = simd_sum(p0 + p1);
            sP[r * BN + lane]       = bfloat(p0);
            sP[r * BN + lane + 32u] = bfloat(p1);
            if (lane == 0u) {
                sAlpha[r] = alpha;
                sM[r]     = m_new;
                sL[r]     = fma(sL[r], alpha, p_sum);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        /* 3. Rescale running FP32 accumulators + accumulate P @ V */
        #pragma unroll
        for (uint i = 0u; i < cO0.get_capacity(); i++) {
            if (cO0.is_valid_element(i)) {
                const float a_val = sAlpha[uint(cO0.get_multidimensional_index(i)[1])];
                cO0[i] *= a_val;
                cO1[i] *= a_val;
            }
        }

        auto mV0 = tensor((device bfloat *)(V + kv_off),
                          dextents<int32_t, 2>(64, int(rem_k)),
                          array<int, 2>({1, int(stride)}));
        auto mV1 = tensor((device bfloat *)(V + kv_off + 64u),
                          dextents<int32_t, 2>(64, int(rem_k)),
                          array<int, 2>({1, int(stride)}));
        if (rem_k == BN) {
            mmPV.run(tP, mV0, cO0);
            mmPV.run(tP, mV1, cO1);
        } else {
            auto tP_tail = tensor(sP, dextents<int32_t, 2>(int(rem_k), int(BM)),
                                  array<int, 2>({1, int(BN)}));
            mmPV_tail.run(tP_tail, mV0, cO0);
            mmPV_tail.run(tP_tail, mV1, cO1);
        }
        if (k0 + BN < a.N) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0u; i < cO0.get_capacity(); i++) {
        if (cO0.is_valid_element(i)) {
            const float lg  = sL[uint(cO0.get_multidimensional_index(i)[1])];
            const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
            cO0[i] *= inv;
            cO1[i] *= inv;
        }
    }
    device float *obase = O + (size_t)q0 * stride + (size_t)h * HD;
    cO0.store(tensor(obase,       dextents<int32_t, 2>(64, int(rem_q)),
                     array<int, 2>({1, int(stride)})));
    cO1.store(tensor(obase + 64u, dextents<int32_t, 2>(64, int(rem_q)),
                     array<int, 2>({1, int(stride)})));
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
        float inner = k * fma(0.044715f * v * v, v, v);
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
