// chonk_bench.metal — chonky-girl hardware microbenchmark kernels (Chunk 3).
//
// Compiled at RUNTIME by src/chonk_metal.m (Metal 4 language version).
// Consumed by tools/hw_bench.c. One file-scope FP-contraction pragma keeps
// every kernel here consistent (determinism-and-races.md).

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;

#pragma clang fp contract(off)

// ---------------------------------------------------------------------------
// Host-mirrored argument structs (lock-step with tools/hw_bench.c; the
// matmul args reuse chonk_args_matmul_t from src/chonk_metal.h).
// ---------------------------------------------------------------------------

struct chonk_args_stream {
    uint32_t n4;      // float4 count in the streamed buffer
    uint32_t stride4; // grid stride in float4 units (n_threadgroups * 256)
    uint32_t _pad0;
    uint32_t _pad1;
};

static_assert(sizeof(chonk_args_stream) == 16,
              "chonk_args_stream must be 16 bytes (host/MSL layout lock)");

struct chonk_args_mm {
    uint32_t M, N, K;
    uint32_t _pad;
};

static_assert(sizeof(chonk_args_mm) == 16,
              "chonk_args_mm must be 16 bytes (host/MSL layout lock)");

// ---------------------------------------------------------------------------
// 1) bench_dram_stream — vectorized float4 streaming read reduction across
//    the FULL 256 MiB buffer (grid-stride, each element read exactly once,
//    two independent accumulators per thread for memory-level parallelism).
//    Rotating through 256 MiB guarantees the GPU L2 is bypassed: this
//    measures cold DRAM bandwidth. Dispatch: grid (1024, 1, 1), TG (256,1,1).
// ---------------------------------------------------------------------------

kernel void bench_dram_stream(
        device const float4      *buf  [[buffer(0)]],
        device float             *out  [[buffer(1)]],
        constant chonk_args_stream &args [[buffer(2)]],
        uint tg  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]],
        uint sg  [[simdgroup_index_in_threadgroup]]) {
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    const uint base = tg * 256u + tid;
    // Pairwise consumption: i and i + stride cover every residue class
    // exactly once (no double reads, no gaps).
    for (uint i = base; i < args.n4; i += 2u * args.stride4) {
        acc0 += buf[i];
        const uint i1 = i + args.stride4;
        if (i1 < args.n4) {
            acc1 += buf[i1];
        }
    }

    float s = ((acc0.x + acc0.y) + (acc0.z + acc0.w)) +
              ((acc1.x + acc1.y) + (acc1.z + acc1.w));
    s = simd_sum(s);

    threadgroup float part[8]; // 8 simdgroups x 32 lanes = 256 threads
    if ((tid & 31u) == 0u) {
        part[sg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float t = 0.0f;
        for (uint j = 0; j < 8u; j++) t += part[j];
        out[tg] = t; // one write per threadgroup: no atomics, no contention
    }
}

// ---------------------------------------------------------------------------
// 2) bench_gemm_f16 — FP16 Metal 4 matmul2d peak: C[M, N] = A[M, K] * B[K, N]
//    with mpp::tensor_ops::matmul2d<64, 64, 32> (transpose flags false/false,
//    multiply_accumulate), metal::execution_simdgroups<4>, tensor_inline
//    device-half operands (hardware DMA streaming, no SRAM staging).
//    Bench shape 2048x2048x2048 divides evenly by 64/32 (no tails); the
//    clamped-extent + store-clip tail logic is kept from the smoke kernel so
//    the bench kernel is shape-generic.
//    Dispatch: grid (N/64, M/64, 1), TG (128, 1, 1).
// ---------------------------------------------------------------------------

kernel void bench_gemm_f16(
        device half          *A    [[buffer(0)]], // [M, K] row-major fp16
        device half          *B    [[buffer(1)]], // [K, N] row-major fp16
        device float         *C    [[buffer(2)]], // [M, N] row-major fp32
        constant chonk_args_mm &args [[buffer(3)]],
        uint2 tgid [[threadgroup_position_in_grid]]) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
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

    auto tC = tensor(C + uint64_t(m0) * args.N + n0,
                     dextents<int32_t, 2>(tileN, tileM),
                     array<int, 2>({1, int(args.N)}));
    cT.store(tC);
}

// ---------------------------------------------------------------------------
// 3) bench_noop — launch-overhead probe: the smallest legal kernel (one
//    threadgroup, 32 threads, one dependent store). Dispatch: grid (1,1,1),
//    TG (32, 1, 1).
// ---------------------------------------------------------------------------

kernel void bench_noop(
        device float *out [[buffer(0)]],
        uint tid [[thread_index_in_threadgroup]]) {
    if (tid == 0u) {
        out[0] += 1.0f;
    }
}