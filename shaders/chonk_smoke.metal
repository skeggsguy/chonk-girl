// chonk_smoke.metal — chonky-girl Metal 4 Tier-1 smoke kernels (Chunk 2).
//
// Compiled at RUNTIME by src/chonk_metal.m via
// [MTLDevice newLibraryWithSource:options:error:] with
// languageVersion = (MTLLanguageVersion)(4u << 16). No offline xcrun metal.
//
// FP-contraction policy: ONE file-scope `#pragma clang fp contract(off)`
// covers every kernel here. Asymmetric contraction pragmas across kernels
// are a known Tier-A memcmp determinism breaker (see
// references/determinism-and-races.md), so the GEMV kernels additionally use
// explicit fma() for their dot products.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#pragma clang fp contract(off)

// ---------------------------------------------------------------------------
// Host-mirrored argument structs (lock-step with src/chonk_metal.h).
// ---------------------------------------------------------------------------

struct chonk_args_mm {
    uint32_t M, N, K;
    uint32_t _pad;
};

struct chonk_args_gemv {
    uint32_t M, N, K;
    uint32_t _pad;
};

struct chonk_args_reduce {
    uint32_t rows, cols;
    float    eps;
    uint32_t _pad;
};

static_assert(sizeof(chonk_args_mm) == 16,
              "chonk_args_mm must be 16 bytes (host/MSL layout lock)");
static_assert(sizeof(chonk_args_gemv) == 16,
              "chonk_args_gemv must be 16 bytes (host/MSL layout lock)");
static_assert(sizeof(chonk_args_reduce) == 16,
              "chonk_args_reduce must be 16 bytes (host/MSL layout lock)");

// ---------------------------------------------------------------------------
// Quantization blocks (mirror chonk_types.h byte-for-byte).
// ---------------------------------------------------------------------------

typedef struct {
    uint8_t e;      // E8M0 shared exponent
    uint8_t qs[16]; // 32 FP4 (E2M1) nibbles, 2 per byte
} chonk_block_mxfp4;

static_assert(sizeof(chonk_block_mxfp4) == 17,
              "chonk_block_mxfp4 must be 17 bytes");

typedef struct {
    uint16_t d;     // float16 scale
    int8_t   qs[32]; // 32 int8 quants
} chonk_block_q8_0;

static_assert(sizeof(chonk_block_q8_0) == 34,
              "chonk_block_q8_0 must be 34 bytes");

// E2M1 values, doubled (ggml kvalues_fp4 / kvalues_mxfp4).
constant int8_t kvalues_fp4[16] = {
     0,  1,  2,  3,  4,  6,  8, 12,
     0, -1, -2, -3, -4, -6, -8,-12,
};

// Bit-exact port of ggml_e8m0_to_fp32_half: 0.5 * 2^(x - 127).
static inline float chonk_e8m0_to_f32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) {
        bits = 0x00200000u << x;      // 2^-128, 2^-127
    } else {
        bits = (uint32_t)(x - 1) << 23; // 2^(x-128)
    }
    return as_type<float>(bits);
}

// ---------------------------------------------------------------------------
// 1) smoke_matmul2d_f16 — Metal 4 mpp::tensor_ops::matmul2d, FP16 inputs,
//    FP32 output: C[M, N] = A[M, K] * B[K, N].
//
// Tile BM = BN = BK = 32, metal::execution_simdgroups<4> (dispatch 128
// threads). Grid: ((N + 31) / 32, (M + 31) / 32, 1).
//
// NN operand convention (K = left.extent(0) = right.extent(1)):
//   dextents<2>(cols, rows): dim 0 is the stride-1 dimension.
//     left  = (K, M) strides {1, K}   — A tile, row-major
//     right = (N, K) strides {1, N}   — B tile, row-major
//     out   = (N, M) strides {1, N}   — C tile, row-major
//   The tensor(ptr, extents, strides) deduction form yields
//   tensor<device half, dextents<int32_t, 2>, tensor_inline> over device
//   memory (hardware DMA streams the operands; no SRAM staging).
//
// Non-multiple tails: partial tiles pass clamped extents on the operands and
// cT.store() clips against the output tile's extents, so rows/cols past
// (M, N) are never written. Callers should keep operand buffers padded to
// whole tiles (the Tier-1 test does) so any clamped over-read stays in
// bounds.
// ---------------------------------------------------------------------------

kernel void smoke_matmul2d_f16(
        device half             *A    [[buffer(0)]], // [M, K] row-major fp16
        device half             *B    [[buffer(1)]], // [K, N] row-major fp16
        device float            *C    [[buffer(2)]], // [M, N] row-major fp32
        constant chonk_args_mm  &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    const uint m0 = tgid.y * BM;
    const uint n0 = tgid.x * BN;
    if (m0 >= args.M || n0 >= args.N) return;

    const int tileM = int(min(args.M - m0, BM));
    const int tileN = int(min(args.N - n0, BN));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            BM, BN, BK,
            false, // transpose_left  = false for NN
            false, // transpose_right = false for NN
            false, // relaxed_precision
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        metal::execution_simdgroups<4>> mm;

    // Type carriers for the cooperative accumulator (device pointers are
    // re-created per K step; only the static types matter here).
    auto tA0 = tensor(A + uint64_t(m0) * args.K,
                      dextents<int32_t, 2>(int(args.K), tileM),
                      array<int, 2>({1, int(args.K)}));
    auto tB0 = tensor(B + n0,
                      dextents<int32_t, 2>(tileN, int(args.K)),
                      array<int, 2>({1, int(args.N)}));
    auto cT = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB0),
                                                     float>();

    for (uint k0 = 0; k0 < args.K; k0 += BK) {
        const int kExt = int(min(args.K - k0, BK));
        auto tA = tensor(A + uint64_t(m0) * args.K + k0,
                         dextents<int32_t, 2>(kExt, tileM),
                         array<int, 2>({1, int(args.K)}));
        auto tB = tensor(B + uint64_t(k0) * args.N + n0,
                         dextents<int32_t, 2>(tileN, kExt),
                         array<int, 2>({1, int(args.N)}));
        mm.run(tA, tB, cT);
    }

    // Store with bounds clipping via tC's (tileN, tileM) extents.
    auto tC = tensor(C + uint64_t(m0) * args.N + n0,
                     dextents<int32_t, 2>(tileN, tileM),
                     array<int, 2>({1, int(args.N)}));
    cT.store(tC);
}

// ---------------------------------------------------------------------------
// 2) smoke_gemv_mxfp4 — Y[M, N] = X[M, K] * W_mxfp4[N, K]^T for M = 1..4.
//
// W is a packed row of (K / 32) consecutive 17-byte MXFP4 blocks per output
// row n. Exact E8M0 scale + kvalues_fp4 LUT dequantization. One thread owns
// one output element (gid.x = n, gid.y = m); the instruction sequence does
// not depend on M, so row 0 of an M=4 dispatch is BIT-IDENTICAL (memcmp == 0)
// to the M=1 dispatch. Dispatch: grid (ceil(N/128), M, 1), TG (128, 1, 1).
// ---------------------------------------------------------------------------

kernel void smoke_gemv_mxfp4(
        device const float   *X    [[buffer(0)]], // [M, K] fp32 activations
        device const uint8_t *W    [[buffer(1)]], // N rows of (K/32) blocks
        device float         *Y    [[buffer(2)]], // [M, N] fp32 output
        constant chonk_args_gemv &args [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x; // weight row / output column
    const uint m = gid.y; // activation row
    if (n >= args.N || m >= args.M) return;

    const uint nblk = args.K / 32u;
    device const chonk_block_mxfp4 *wrow =
        (device const chonk_block_mxfp4 *)
            (W + uint64_t(n) * nblk * 17u);
    device const float *xrow = X + uint64_t(m) * args.K;

    float acc = 0.0f;
    for (uint b = 0; b < nblk; b++) {
        const float d = chonk_e8m0_to_f32_half(wrow[b].e);
        for (uint j = 0; j < 16u; j++) {
            const uint8_t q = wrow[b].qs[j];
            // Low nibble feeds element j, high nibble element j + 16
            // (matches chonk_dequant_mxfp4 layout exactly).
            const float w0 = (float)kvalues_fp4[q & 0x0Fu] * d;
            const float w1 = (float)kvalues_fp4[q >> 4] * d;
            acc = fma(xrow[b * 32u + j],       w0, acc);
            acc = fma(xrow[b * 32u + j + 16u], w1, acc);
        }
    }
    Y[uint64_t(m) * args.N + n] = acc;
}

// ---------------------------------------------------------------------------
// 3) smoke_gemv_q8_0 — Y[M, N] = X[M, K] * W_q8_0[N, K]^T for M = 1..4.
//
// W is a packed row of (K / 32) consecutive 34-byte Q8_0 blocks per output
// row n. Same one-thread-per-output-element, M-independent instruction
// sequence as smoke_gemv_mxfp4 => bit-identical across M. Dispatch:
// grid (ceil(N/128), M, 1), TG (128, 1, 1).
// ---------------------------------------------------------------------------

kernel void smoke_gemv_q8_0(
        device const float   *X    [[buffer(0)]], // [M, K] fp32 activations
        device const uint8_t *W    [[buffer(1)]], // N rows of (K/32) blocks
        device float         *Y    [[buffer(2)]], // [M, N] fp32 output
        constant chonk_args_gemv &args [[buffer(3)]],
        uint2 gid [[thread_position_in_grid]]) {
    const uint n = gid.x;
    const uint m = gid.y;
    if (n >= args.N || m >= args.M) return;

    const uint nblk = args.K / 32u;
    device const chonk_block_q8_0 *wrow =
        (device const chonk_block_q8_0 *)
            (W + uint64_t(n) * nblk * 34u);
    device const float *xrow = X + uint64_t(m) * args.K;

    float acc = 0.0f;
    for (uint b = 0; b < nblk; b++) {
        // Hardware half->float is exact for every finite fp16 pattern,
        // matching chonk_fp16_to_f32 bit-for-bit.
        const float d = float(as_type<half>(wrow[b].d));
        for (uint j = 0; j < 32u; j++) {
            acc = fma(xrow[b * 32u + j], (float)wrow[b].qs[j] * d, acc);
        }
    }
    Y[uint64_t(m) * args.N + n] = acc;
}

// ---------------------------------------------------------------------------
// 4) smoke_reduce_rms — multi-row RMS reduction, race-free under concurrent
//    load: Y[row] = 1 / sqrt(mean(X[row, :]^2) + eps).
//
// Dispatch: grid (rows, 1, 1), TG (128, 1, 1) — exactly 4 simdgroups.
//
// Race-freedom audit (references/determinism-and-races.md):
//   - `partial[4]` is written exactly once (lane 0 of each simdgroup) and
//     read exactly once (thread 0) after a barrier. It is never reused for a
//     second reduction, so the broadcast-slot-overwrite race cannot occur.
//   - `bcast_rms` is a DEDICATED threadgroup scalar written once by thread 0
//     and read by every thread after the barrier — no slot is ever written
//     while other threads may still be reading it.
//   - Per-thread partial sums use a fixed strided order and explicit fma(),
//     simd_sum has a fixed hardware tree, and thread 0 folds partial[0..3]
//     in fixed order => bitwise deterministic across runs.
// ---------------------------------------------------------------------------

kernel void smoke_reduce_rms(
        device const float       *X    [[buffer(0)]], // [rows, cols] fp32
        device float             *Y    [[buffer(1)]], // [rows] fp32 output
        constant chonk_args_reduce &args [[buffer(2)]],
        uint tgid [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]) {
    if (tgid >= args.rows) return; // uniform across the threadgroup: safe
    device const float *x = X + uint64_t(tgid) * args.cols;

    float s = 0.0f;
    for (uint i = tid; i < args.cols; i += 128u) {
        s = fma(x[i], x[i], s);
    }
    s = simd_sum(s);

    threadgroup float partial[4];
    if ((tid & 31u) == 0u) {
        partial[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float bcast_rms; // dedicated broadcast scalar (never reused)
    if (tid == 0u) {
        const float tot = partial[0] + partial[1] + partial[2] + partial[3];
        bcast_rms = 1.0f / sqrt(tot / float(args.cols) + args.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float rms = bcast_rms; // every thread reads the broadcast slot
    if (tid == 0u) {
        Y[tgid] = rms;
    }
}