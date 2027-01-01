/*
 * test_metal_smoke.c — chonky-girl Tier-1 GPU smoke test (Chunk 2).
 *
 * Checks (per spec):
 *   1. chonk_metal_init succeeds and logs device name + max working set.
 *   2. Asymmetric FP16 matmul2d M=37, N=53, K=64 vs CPU FP32 reference
 *      (cos_sim > 0.999999, max_abs_diff < 5e-3, zero NaN/Inf).
 *   3. Asymmetric MXFP4 GEMV M=1 and M=4, N=67, K=128 vs CPU reference
 *      (max_abs_diff < 1e-4); row 0 of M=4 matches M=1 with memcmp == 0.
 *   4. Asymmetric Q8_0 GEMV, same shapes/tolerances/bit-identity.
 *   5. smoke_reduce_rms on 1,000 rows x 20 iterations: memcmp == 0 across
 *      all runs and max_abs_diff < 1e-5 vs CPU reference.
 *   Plus: residency set add/remove/commit lifecycle and chonk_buf_new_nocopy
 *   page rounding.
 *
 * The test is pure C11; the Metal runtime lives in src/chonk_metal.m.
 */

#define _DARWIN_C_SOURCE

#include <mach/mach.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include "chonk_metal.h"
#include "chonk_types.h"

#ifndef CHONK_SMOKE_SHADER
#define CHONK_SMOKE_SHADER "shaders/chonk_smoke.metal"
#endif

static int g_failures;

#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            printf("[FAIL] " __VA_ARGS__);                                   \
            printf("\n");                                                    \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

static void section(const char *name) { printf("[test] %s\n", name); }

/* ------------------------------------------------------------------ */
/* Deterministic test data helpers                                     */
/* ------------------------------------------------------------------ */

static uint32_t g_rng = 0x12345678u;

static uint32_t rnd(void) {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 17;
    g_rng ^= g_rng << 5;
    return g_rng;
}

/* float -> IEEE half (round-to-nearest-even), for input generation. */
static uint16_t f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    uint32_t sign = (bits >> 16) & 0x8000u;
    int      exp  = (int)((bits >> 23) & 0xFFu) - 127;
    uint32_t mant = bits & 0x7FFFFFu;
    if (exp > 15)  return (uint16_t)(sign | 0x7C00u); /* inf */
    if (exp < -14) {
        if (exp < -24) return (uint16_t)sign;         /* underflow to 0 */
        mant |= 0x800000u;                            /* subnormal */
        int shift = -14 - exp + 13;
        uint32_t m = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1);
        if (rem > (1u << (shift - 1)) ||
            (rem == (1u << (shift - 1)) && (m & 1))) m++;
        return (uint16_t)(sign | m);
    }
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (m & 1))) m++; /* rne */
    if (m == 0x400u) { m = 0; exp++; }
    return (uint16_t)(sign | ((uint32_t)(exp + 15) << 10) | m);
}

/* ------------------------------------------------------------------ */
/* Test 1: init + capability probe + logging                           */
/* ------------------------------------------------------------------ */

static chonk_metal_ctx *g_ctx;
static chonk_metal_caps_t g_caps;

static void test_init(void) {
    section("chonk_metal_init: probe + device log");

    /* Capture stdout to verify init logs device name + max working set.
     * PID-unique path: concurrent test runs must not stomp each other. */
    char log_path[64];
    snprintf(log_path, sizeof(log_path),
             "/tmp/chonk_test_metal_init_%d.log", (int)getpid());
    fflush(stdout);
    int saved = dup(STDOUT_FILENO);
    FILE *logf = freopen(log_path, "w", stdout);
    CHECK(logf != NULL, "freopen init log failed");

    chonk_metal_ctx *ctx = chonk_metal_init();

    fflush(stdout);
    dup2(saved, STDOUT_FILENO);
    close(saved);

    CHECK(ctx != NULL, "chonk_metal_init returned NULL");
    if (!ctx) return;
    g_ctx = ctx;

    chonk_metal_get_caps(ctx, &g_caps);
    CHECK(g_caps.device_name[0] != '\0', "empty device name");
    CHECK(g_caps.max_working_set_bytes > 0, "zero max working set");
    CHECK(g_caps.supports_apple10, "Apple10 family not reported");
    CHECK(g_caps.supports_metal4, "Metal 4 family not reported");
    CHECK(g_caps.has_tensor_api, "tensor API probe failed");
    CHECK(g_caps.has_unified_memory, "expected unified memory on Apple Silicon");

    /* Verify the init log line mentions the device and working set. */
    char log[512];
    size_t n = 0;
    FILE *lf = fopen(log_path, "r");
    CHECK(lf != NULL, "cannot read init log");
    if (lf) {
        n = fread(log, 1, sizeof(log) - 1, lf);
        log[n] = '\0';
        fclose(lf);
    }
    CHECK(strstr(log, g_caps.device_name) != NULL,
          "init log missing device name '%s' (log: %s)", g_caps.device_name, log);
    CHECK(strstr(log, "working set") != NULL,
          "init log missing working set (log: %s)", log);
    unlink(log_path);

    printf("  device: %s, max working set %.2f GiB, tensor API: %s\n",
           g_caps.device_name,
           (double)g_caps.max_working_set_bytes / (1024.0 * 1024.0 * 1024.0),
           g_caps.has_tensor_api ? "yes" : "no");
}

/* ------------------------------------------------------------------ */
/* Shared: open the smoke shader library + one kernel                  */
/* ------------------------------------------------------------------ */

static chonk_metal_lib *g_lib;

static chonk_metal_kernel *load_kernel(const char *fn) {
    if (!g_lib) {
        g_lib = chonk_metal_lib_open(g_ctx, CHONK_SMOKE_SHADER);
        CHECK(g_lib != NULL, "failed to compile %s", CHONK_SMOKE_SHADER);
        if (!g_lib) return NULL;
    }
    chonk_metal_kernel *k = chonk_metal_kernel_new(g_ctx, g_lib, fn);
    CHECK(k != NULL, "failed to create PSO for '%s'", fn);
    return k;
}

/* ------------------------------------------------------------------ */
/* Test 2: asymmetric FP16 matmul2d (M=37, N=53, K=64)                 */
/* ------------------------------------------------------------------ */

static void test_matmul2d(void) {
    section("smoke_matmul2d_f16: M=37 N=53 K=64 vs CPU FP32 reference");
    enum { M = 37, N = 53, K = 64 };

    /* Deterministic asymmetric patterns; all values exact in fp16. */
    static uint16_t Ah[M * K], Bh[K * N];
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < K; j++) {
            Ah[i * K + j] = f32_to_f16((float)(((i * 13 + j * 7) % 17) - 8) * 0.25f);
        }
    }
    for (int i = 0; i < K; i++) {
        for (int j = 0; j < N; j++) {
            Bh[i * N + j] = f32_to_f16((float)(((i * 5 + j * 29) % 19) - 9) * 0.5f);
        }
    }

    /* Slack-padded operand buffers: any clamped tail over-read stays in
     * bounds and reads zeros. C is pre-filled with NaN to catch unwritten
     * elements. */
    size_t a_slack = 64, b_slack = 64;
    chonk_metal_buffer *ab = chonk_buf_new(g_ctx, (size_t)(M * K + (int)a_slack) * 2);
    chonk_metal_buffer *bb = chonk_buf_new(g_ctx, (size_t)(K * N + (int)b_slack) * 2);
    chonk_metal_buffer *cb = chonk_buf_new(g_ctx, (size_t)M * N * 4);
    chonk_metal_kernel *kern = load_kernel("smoke_matmul2d_f16");
    if (!ab || !bb || !cb || !kern) goto cleanup;

    uint16_t *pa = (uint16_t *)chonk_buf_ptr(ab);
    uint16_t *pb = (uint16_t *)chonk_buf_ptr(bb);
    float    *pc = (float *)chonk_buf_ptr(cb);
    memcpy(pa, Ah, sizeof(Ah));
    memset(pa + M * K, 0, a_slack * 2);
    memcpy(pb, Bh, sizeof(Bh));
    memset(pb + K * N, 0, b_slack * 2);
    for (int i = 0; i < M * N; i++) {
        uint32_t nan_bits = 0x7FC00000u;
        memcpy(pc + i, &nan_bits, 4);
    }

    chonk_args_matmul_t args = { M, N, K, 0 };
    chonk_metal_buf_arg_t bufs[3] = { { ab, 0 }, { bb, 0 }, { cb, 0 } };
    double gpu_ms = 0.0;
    bool ok = chonk_metal_dispatch_sync(g_ctx, kern, bufs, 3, &args, sizeof(args),
                                        (N + 31) / 32, (M + 31) / 32, 1,
                                        128, 1, 1, &gpu_ms);
    CHECK(ok, "matmul2d dispatch failed");
    if (!ok) goto cleanup;

    /* CPU reference: exact fp16 -> fp32 inputs, double accumulation. */
    double ref[M * N];
    double dot = 0.0, nr2 = 0.0, ng2 = 0.0;
    double max_abs = 0.0;
    int bad = 0;
    for (int i = 0; i < M; i++) {
        for (int j = 0; j < N; j++) {
            double r = 0.0;
            for (int k = 0; k < K; k++) {
                r += (double)chonk_fp16_to_f32(Ah[i * K + k]) *
                     (double)chonk_fp16_to_f32(Bh[k * N + j]);
            }
            ref[i * N + j] = r;
            double g = (double)pc[i * N + j];
            if (!isfinite(g)) { bad++; continue; }
            dot += r * g;
            nr2 += r * r;
            ng2 += g * g;
            double d = fabs(r - g);
            if (d > max_abs) max_abs = d;
        }
    }
    CHECK(bad == 0, "matmul2d produced %d NaN/Inf outputs", bad);
    double cos_sim = dot / (sqrt(nr2) * sqrt(ng2));
    CHECK(cos_sim > 0.999999, "cos_sim %.9f <= 0.999999", cos_sim);
    CHECK(max_abs < 5e-3, "max_abs_diff %.3e >= 5e-3", max_abs);
    printf("  ok: cos_sim=%.9f max_abs_diff=%.3e gpu=%.3f ms\n",
           cos_sim, max_abs, gpu_ms);

cleanup:
    chonk_metal_kernel_close(kern);
    chonk_buf_free(ab);
    chonk_buf_free(bb);
    chonk_buf_free(cb);
}

/* ------------------------------------------------------------------ */
/* Tests 3+4: quantized GEMV (MXFP4 / Q8_0), M=1 and M=4               */
/* ------------------------------------------------------------------ */

enum { GEMV_N = 67, GEMV_K = 128, GEMV_M = 4 };

/* CPU reference mirroring the MXFP4 kernel's exact operation order. */
static void ref_gemv_mxfp4(const uint8_t *W, const float *X, float *Y,
                           int M, int N, int K) {
    int nblk = K / 32;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            const chonk_block_mxfp4 *wrow =
                (const chonk_block_mxfp4 *)(W + (size_t)n * nblk * 17);
            const float *xrow = X + (size_t)m * K;
            float acc = 0.0f;
            for (int b = 0; b < nblk; b++) {
                float d = chonk_e8m0_to_f32_half(wrow[b].e);
                for (int j = 0; j < 16; j++) {
                    uint8_t q = wrow[b].qs[j];
                    float w0 = (float)chonk_kvalues_mxfp4[q & 0x0F] * d;
                    float w1 = (float)chonk_kvalues_mxfp4[q >> 4] * d;
                    acc = fma(xrow[b * 32 + j], w0, acc);
                    acc = fma(xrow[b * 32 + j + 16], w1, acc);
                }
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
}

/* CPU reference mirroring the Q8_0 kernel's exact operation order. */
static void ref_gemv_q8_0(const uint8_t *W, const float *X, float *Y,
                          int M, int N, int K) {
    int nblk = K / 32;
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            const chonk_block_q8_0 *wrow =
                (const chonk_block_q8_0 *)(W + (size_t)n * nblk * 34);
            const float *xrow = X + (size_t)m * K;
            float acc = 0.0f;
            for (int b = 0; b < nblk; b++) {
                float d = chonk_fp16_to_f32(wrow[b].d);
                for (int j = 0; j < 32; j++) {
                    acc = fma(xrow[b * 32 + j], (float)wrow[b].qs[j] * d, acc);
                }
            }
            Y[(size_t)m * N + n] = acc;
        }
    }
}

static double gemv_max_abs_diff(const float *gpu, const float *ref, int count) {
    double max_abs = 0.0;
    for (int i = 0; i < count; i++) {
        double d = fabs((double)gpu[i] - (double)ref[i]);
        if (d > max_abs) max_abs = d;
    }
    return max_abs;
}

static void test_gemv_mxfp4(void) {
    section("smoke_gemv_mxfp4: M=1/M=4, N=67 K=128 vs CPU reference");
    enum { NB = GEMV_K / 32 }; /* 4 blocks per row */
    size_t w_bytes = (size_t)GEMV_N * NB * 17;

    /* Deterministic weights: sane E8M0 exponents (2^-6 .. 2^2 scales),
     * random nibbles. Activations in [-1, 1]. */
    uint8_t *W = (uint8_t *)malloc(w_bytes);
    float X[GEMV_M][GEMV_K];
    float Y1[GEMV_N], Y4[GEMV_M * GEMV_N], ref1[GEMV_N];
    if (!W) { CHECK(!"oom", "out of memory"); return; }
    g_rng = 0xDEADBEEFu;
    for (size_t i = 0; i < w_bytes; i++) W[i] = (uint8_t)rnd();
    /* Overwrite the E8M0 byte of every block with a sane exponent. */
    for (int n = 0; n < GEMV_N; n++) {
        for (int b = 0; b < NB; b++) {
            size_t off = (size_t)n * NB * 17 + (size_t)b * 17;
            W[off] = (uint8_t)(122 + (rnd() % 9)); /* 2^-6 .. 2^2 */
        }
    }
    for (int m = 0; m < GEMV_M; m++) {
        for (int k = 0; k < GEMV_K; k++) {
            X[m][k] = ((float)(rnd() % 2001) - 1000.0f) / 1000.0f;
        }
    }

    chonk_metal_buffer *xb = chonk_buf_new(g_ctx, sizeof(X));
    chonk_metal_buffer *wb = chonk_buf_new(g_ctx, w_bytes);
    chonk_metal_buffer *y1 = chonk_buf_new(g_ctx, sizeof(Y1));
    chonk_metal_buffer *y4 = chonk_buf_new(g_ctx, sizeof(Y4));
    chonk_metal_kernel *kern = load_kernel("smoke_gemv_mxfp4");
    if (!xb || !wb || !y1 || !y4 || !kern) goto cleanup;

    memcpy(chonk_buf_ptr(xb), X, sizeof(X));
    memcpy(chonk_buf_ptr(wb), W, w_bytes);
    memset(chonk_buf_ptr(y1), 0, sizeof(Y1));
    memset(chonk_buf_ptr(y4), 0, sizeof(Y4));

    chonk_args_gemv_t a1 = { 1, GEMV_N, GEMV_K, 0 };
    chonk_args_gemv_t a4 = { GEMV_M, GEMV_N, GEMV_K, 0 };
    chonk_metal_buf_arg_t bufs1[3] = { { xb, 0 }, { wb, 0 }, { y1, 0 } };
    chonk_metal_buf_arg_t bufs4[3] = { { xb, 0 }, { wb, 0 }, { y4, 0 } };

    /* Exercise the residency set on the weight buffer while we're here:
     * add -> commit -> (dispatch stays resident) -> remove -> commit. */
    CHECK(chonk_metal_residency_add(g_ctx, wb), "residency_add failed");
    CHECK(chonk_metal_residency_commit(g_ctx), "residency_commit failed");
    CHECK(chonk_metal_residency_count(g_ctx) >= 1, "residency count >= 1 failed");

    bool ok1 = chonk_metal_dispatch_sync(g_ctx, kern, bufs1, 3, &a1, sizeof(a1),
                                         1, 1, 1, 128, 1, 1, NULL);
    bool ok4 = chonk_metal_dispatch_sync(g_ctx, kern, bufs4, 3, &a4, sizeof(a4),
                                         1, GEMV_M, 1, 128, 1, 1, NULL);
    CHECK(ok1 && ok4, "mxfp4 gemv dispatch failed");
    if (!ok1 || !ok4) goto cleanup;

    ref_gemv_mxfp4(W, X[0], ref1, 1, GEMV_N, GEMV_K);
    double d1 = gemv_max_abs_diff((float *)chonk_buf_ptr(y1), ref1, GEMV_N);
    CHECK(d1 < 1e-4, "M=1 max_abs_diff %.3e >= 1e-4", d1);

    /* Row 0 of the M=4 run must be BIT-IDENTICAL to the M=1 run. */
    CHECK(memcmp(chonk_buf_ptr(y4), chonk_buf_ptr(y1),
                 (size_t)GEMV_N * sizeof(float)) == 0,
          "M=4 row 0 != M=1 (memcmp)");

    /* Rows 1..3 vs the mirrored CPU reference. */
    float ref4[GEMV_M * GEMV_N];
    ref_gemv_mxfp4(W, &X[0][0], ref4, GEMV_M, GEMV_N, GEMV_K);
    double d4 = gemv_max_abs_diff((float *)chonk_buf_ptr(y4), ref4,
                                  GEMV_M * GEMV_N);
    CHECK(d4 < 1e-4, "M=4 max_abs_diff %.3e >= 1e-4", d4);
    printf("  ok: M=1 diff=%.3e, M=4 diff=%.3e, row0 memcmp==0\n", d1, d4);

    chonk_metal_residency_remove(g_ctx, wb);
    CHECK(chonk_metal_residency_commit(g_ctx), "residency re-commit failed");
    CHECK(chonk_metal_residency_count(g_ctx) == 0, "residency count back to 0");

cleanup:
    chonk_metal_kernel_close(kern);
    chonk_buf_free(y1);
    chonk_buf_free(y4);
    chonk_buf_free(wb);
    chonk_buf_free(xb);
    free(W);
}

static void test_gemv_q8_0(void) {
    section("smoke_gemv_q8_0: M=1/M=4, N=67 K=128 vs CPU reference");
    enum { NB = GEMV_K / 32 };
    size_t w_bytes = (size_t)GEMV_N * NB * 34;

    uint8_t *W = (uint8_t *)malloc(w_bytes);
    float X[GEMV_M][GEMV_K];
    float Y1[GEMV_N], Y4[GEMV_M * GEMV_N], ref4[GEMV_M * GEMV_N];
    if (!W) { CHECK(!"oom", "out of memory"); return; }
    g_rng = 0xFEEDFACEu;
    for (size_t i = 0; i < w_bytes; i++) W[i] = (uint8_t)rnd();
    /* Give every block a small exact-in-fp16 scale: k/64, k in 1..32. */
    for (int n = 0; n < GEMV_N; n++) {
        for (int b = 0; b < NB; b++) {
            size_t off = (size_t)n * NB * 34 + (size_t)b * 34;
            float dv = (float)(1 + (rnd() % 32)) / 64.0f;
            uint16_t db = f32_to_f16(dv);
            W[off] = (uint8_t)(db & 0xFF);
            W[off + 1] = (uint8_t)(db >> 8);
        }
    }
    for (int m = 0; m < GEMV_M; m++) {
        for (int k = 0; k < GEMV_K; k++) {
            X[m][k] = ((float)(rnd() % 2001) - 1000.0f) / 1000.0f;
        }
    }

    chonk_metal_buffer *xb = chonk_buf_new(g_ctx, sizeof(X));
    chonk_metal_buffer *wb = chonk_buf_new(g_ctx, w_bytes);
    chonk_metal_buffer *y1 = chonk_buf_new(g_ctx, sizeof(Y1));
    chonk_metal_buffer *y4 = chonk_buf_new(g_ctx, sizeof(Y4));
    chonk_metal_kernel *kern = load_kernel("smoke_gemv_q8_0");
    if (!xb || !wb || !y1 || !y4 || !kern) goto cleanup;

    memcpy(chonk_buf_ptr(xb), X, sizeof(X));
    memcpy(chonk_buf_ptr(wb), W, w_bytes);
    memset(chonk_buf_ptr(y1), 0, sizeof(Y1));
    memset(chonk_buf_ptr(y4), 0, sizeof(Y4));

    chonk_args_gemv_t a1 = { 1, GEMV_N, GEMV_K, 0 };
    chonk_args_gemv_t a4 = { GEMV_M, GEMV_N, GEMV_K, 0 };
    chonk_metal_buf_arg_t bufs1[3] = { { xb, 0 }, { wb, 0 }, { y1, 0 } };
    chonk_metal_buf_arg_t bufs4[3] = { { xb, 0 }, { wb, 0 }, { y4, 0 } };

    bool ok1 = chonk_metal_dispatch_sync(g_ctx, kern, bufs1, 3, &a1, sizeof(a1),
                                         1, 1, 1, 128, 1, 1, NULL);
    bool ok4 = chonk_metal_dispatch_sync(g_ctx, kern, bufs4, 3, &a4, sizeof(a4),
                                         1, GEMV_M, 1, 128, 1, 1, NULL);
    CHECK(ok1 && ok4, "q8_0 gemv dispatch failed");
    if (!ok1 || !ok4) goto cleanup;

    ref_gemv_q8_0(W, &X[0][0], ref4, GEMV_M, GEMV_N, GEMV_K);
    double d1 = gemv_max_abs_diff((float *)chonk_buf_ptr(y1), ref4, GEMV_N);
    CHECK(d1 < 1e-4, "M=1 max_abs_diff %.3e >= 1e-4", d1);
    CHECK(memcmp(chonk_buf_ptr(y4), chonk_buf_ptr(y1),
                 (size_t)GEMV_N * sizeof(float)) == 0,
          "M=4 row 0 != M=1 (memcmp)");
    double d4 = gemv_max_abs_diff((float *)chonk_buf_ptr(y4), ref4,
                                  GEMV_M * GEMV_N);
    CHECK(d4 < 1e-4, "M=4 max_abs_diff %.3e >= 1e-4", d4);
    printf("  ok: M=1 diff=%.3e, M=4 diff=%.3e, row0 memcmp==0\n", d1, d4);

cleanup:
    chonk_metal_kernel_close(kern);
    chonk_buf_free(y1);
    chonk_buf_free(y4);
    chonk_buf_free(wb);
    chonk_buf_free(xb);
    free(W);
}

/* ------------------------------------------------------------------ */
/* Test 5: reduction determinism under repeated concurrent-style load  */
/* ------------------------------------------------------------------ */

enum { RED_ROWS = 1000, RED_COLS = 256, RED_ITERS = 20 };

static void test_reduce_rms(void) {
    section("smoke_reduce_rms: 1000 rows x 20 iterations determinism");

    float *X = (float *)malloc((size_t)RED_ROWS * RED_COLS * sizeof(float));
    if (!X) { CHECK(!"oom", "out of memory"); return; }
    g_rng = 0xCAFEBABEu;
    for (int i = 0; i < RED_ROWS * RED_COLS; i++) {
        X[i] = ((float)(rnd() % 2001) - 1000.0f) / 2000.0f; /* [-0.5, 0.5] */
    }

    chonk_metal_buffer *xb = chonk_buf_new(g_ctx,
        (size_t)RED_ROWS * RED_COLS * sizeof(float));
    chonk_metal_buffer *yb = chonk_buf_new(g_ctx,
        (size_t)RED_ROWS * sizeof(float));
    chonk_metal_kernel *kern = load_kernel("smoke_reduce_rms");
    if (!xb || !yb || !kern) goto cleanup;

    memcpy(chonk_buf_ptr(xb), X, (size_t)RED_ROWS * RED_COLS * sizeof(float));

    chonk_args_reduce_t args = { RED_ROWS, RED_COLS, 1e-5f, 0 };
    chonk_metal_buf_arg_t bufs[2] = { { xb, 0 }, { yb, 0 } };

    static float snap_prev[RED_ROWS];
    static float snap_cur[RED_ROWS];
    int det_fails = 0;
    for (int it = 0; it < RED_ITERS; it++) {
        bool ok = chonk_metal_dispatch_sync(g_ctx, kern, bufs, 2, &args,
                                            sizeof(args),
                                            RED_ROWS, 1, 1, 128, 1, 1, NULL);
        if (!ok) { CHECK(!"reduce dispatch failed", "reduce dispatch failed"); goto cleanup; }
        memcpy(snap_cur, chonk_buf_ptr(yb), sizeof(snap_cur));
        if (it > 0 && memcmp(snap_cur, snap_prev, sizeof(snap_cur)) != 0) {
            det_fails++;
        }
        memcpy(snap_prev, snap_cur, sizeof(snap_prev));
    }
    CHECK(det_fails == 0, "reduce output differed across %d iterations (%d bad)",
          RED_ITERS, det_fails);

    /* CPU reference (double accumulation): 1 / sqrt(mean(x^2) + eps). */
    double max_abs = 0.0;
    for (int r = 0; r < RED_ROWS; r++) {
        double s = 0.0;
        for (int c = 0; c < RED_COLS; c++) {
            double v = (double)X[r * RED_COLS + c];
            s += v * v;
        }
        double ref = 1.0 / sqrt(s / (double)RED_COLS + (double)1e-5f);
        double d = fabs((double)snap_cur[r] - ref);
        if (d > max_abs) max_abs = d;
    }
    CHECK(max_abs < 1e-5, "reduce max_abs_diff %.3e >= 1e-5 vs CPU ref", max_abs);
    printf("  ok: %d iterations bit-identical, max_abs_diff=%.3e vs CPU ref\n",
           RED_ITERS, max_abs);

cleanup:
    chonk_metal_kernel_close(kern);
    chonk_buf_free(yb);
    chonk_buf_free(xb);
    free(X);
}

/* ------------------------------------------------------------------ */
/* Test 6: nocopy wrapper + enforced residency teardown                */
/* ------------------------------------------------------------------ */

static void test_nocopy_residency(void) {
    section("chonk_buf_new_nocopy + residency teardown enforcement");

    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    size_t alloc_len = page * 4;
    void *mem = NULL;
    if (posix_memalign(&mem, page, alloc_len) != 0 || !mem) {
        CHECK(!"posix_memalign failed", "posix_memalign failed");
        return;
    }
    memset(mem, 0xAB, alloc_len);

    /* len 1000 must round UP to a whole number of pages. */
    chonk_metal_buffer *b = chonk_buf_new_nocopy(g_ctx, mem, 1000);
    CHECK(b != NULL, "nocopy wrap failed");
    if (b) {
        size_t expect_len = ((size_t)1000 + page - 1) / page * page;
        CHECK(expect_len >= 1000 && expect_len % page == 0,
              "page rounding math broken (%zu)", expect_len);
        CHECK(chonk_buf_len(b) == expect_len,
              "nocopy len %zu != rounded %zu", chonk_buf_len(b), expect_len);
        CHECK(chonk_buf_ptr(b) == mem, "nocopy contents pointer mismatch");
        CHECK(chonk_buf_gpu_addr(b) != 0, "nocopy gpuAddress is 0");

        /* Resident free WITHOUT explicit remove: chonk_buf_free must
         * enforce removeAllocation -> commit -> free itself (no crash). */
        CHECK(chonk_metal_residency_add(g_ctx, b), "residency_add failed");
        CHECK(chonk_metal_residency_commit(g_ctx), "residency_commit failed");
        CHECK(chonk_metal_residency_count(g_ctx) == 1, "expected 1 resident");
        chonk_buf_free(b); /* must not crash; auto remove+commit inside */
        CHECK(chonk_metal_residency_count(g_ctx) == 0,
              "residency not empty after resident free");
    }
    free(mem);
}

/* ------------------------------------------------------------------ */
/* Test 7: 500 ms residency heartbeat + lazy mmap + MADV_FREE_REUSABLE */
/* ------------------------------------------------------------------ */

static uint64_t current_phys_footprint(void) {
    task_vm_info_data_t vm = {0};
    mach_msg_type_number_t cnt = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &cnt) != KERN_SUCCESS) {
        return 0;
    }
    return (uint64_t)vm.phys_footprint;
}

static bool wait_for_beats(chonk_metal_ctx *ctx, uint64_t target, int timeout_ms) {
    struct timespec req = { 0, 20000000L }; /* 20 ms */
    for (int elapsed = 0; elapsed < timeout_ms; elapsed += 20) {
        if (chonk_metal_residency_beats(ctx) >= target) return true;
        nanosleep(&req, NULL);
    }
    return chonk_metal_residency_beats(ctx) >= target;
}

static void test_residency_heartbeat(void) {
    section("residency 500 ms heartbeat + lazy mmap + MADV_FREE_REUSABLE");

    const size_t pool_len = 32u * 1024u * 1024u;
    const size_t half_len = pool_len / 2u;
    uint8_t *pool = (uint8_t *)mmap(NULL, pool_len, PROT_READ | PROT_WRITE,
                                    MAP_PRIVATE | MAP_ANON, -1, 0);
    CHECK(pool != MAP_FAILED, "mmap 32 MiB failed");
    if (pool == MAP_FAILED) return;

    uint64_t fp_base = current_phys_footprint();
    chonk_metal_buffer *b = chonk_buf_new_nocopy(g_ctx, pool, pool_len);
    CHECK(b != NULL, "nocopy wrap 32 MiB failed");
    if (!b) {
        munmap(pool, pool_len);
        return;
    }
    CHECK(chonk_metal_residency_add(g_ctx, b), "residency_add 32 MiB failed");
    CHECK(chonk_metal_residency_commit(g_ctx), "residency_commit 32 MiB failed");

    /* Wait for at least 2 heartbeat ticks (500 ms each) while pool is unfaulted. */
    uint64_t b0 = chonk_metal_residency_beats(g_ctx);
    CHECK(wait_for_beats(g_ctx, b0 + 2u, 2500),
          "residency heartbeat did not advance >= 2 beats (start=%llu now=%llu)",
          (unsigned long long)b0,
          (unsigned long long)chonk_metal_residency_beats(g_ctx));
    uint64_t fp_unfaulted = current_phys_footprint();

    /* Fault all 32 MiB with non-zero incompressible data and let another beat fire. */
    uint32_t *w = (uint32_t *)pool;
    uint32_t x = 0x9E3779B9u;
    for (size_t i = 0; i < pool_len / sizeof(uint32_t); i++) {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        w[i] = x;
    }
    uint64_t fp_just_faulted = current_phys_footprint();
    uint64_t b1 = chonk_metal_residency_beats(g_ctx);
    CHECK(wait_for_beats(g_ctx, b1 + 1u, 1500),
          "residency heartbeat stalled after faulting");
    uint64_t fp_faulted = current_phys_footprint();

    /* Advise tail 16 MiB reusable and verify footprint drops AND stays dropped
     * across another heartbeat tick. */
    CHECK(madvise(pool + half_len, half_len, MADV_FREE_REUSABLE) == 0,
          "madvise MADV_FREE_REUSABLE failed");
    uint64_t b2 = chonk_metal_residency_beats(g_ctx);
    CHECK(wait_for_beats(g_ctx, b2 + 1u, 1500),
          "residency heartbeat stalled after MADV_FREE_REUSABLE");
    uint64_t fp_shrunk = current_phys_footprint();

    const double mib = 1024.0 * 1024.0;
    double d_unfault_mib = ((double)fp_unfaulted    - (double)fp_base)      / mib;
    double d_fault_mib   = ((double)fp_just_faulted - (double)fp_unfaulted) / mib;
    double d_reclaim_mib = ((double)fp_faulted      - (double)fp_shrunk)    / mib;
    printf("  ok: beats=%llu | base=%.1f unfault=%.1f (%+.1f) just_fault=%.1f (%+.1f) fault+beat=%.1f shrunk=%.1f (reclaimed=%.1f) MiB\n",
           (unsigned long long)chonk_metal_residency_beats(g_ctx),
           (double)fp_base / mib,
           (double)fp_unfaulted / mib, d_unfault_mib,
           (double)fp_just_faulted / mib, d_fault_mib,
           (double)fp_faulted / mib,
           (double)fp_shrunk / mib, d_reclaim_mib);

    bool is_san = false;
#if defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    is_san = true;
#endif
#endif
    if (!is_san) {
        /* Unfaulted 32 MiB nocopy mmap must not be prematurely faulted by heartbeat. */
        CHECK(d_unfault_mib < 8.0,
              "heartbeat prematurely faulted lazy mmap (%+.1f MiB)", d_unfault_mib);
        /* Faulting 32 MiB must increase footprint by ~32 MiB. */
        CHECK(d_fault_mib >= 24.0,
              "faulted 32 MiB did not raise footprint as expected (%+.1f MiB)", d_fault_mib);
        /* Tail 16 MiB MADV_FREE_REUSABLE must stay reclaimed across heartbeat ticks. */
        CHECK(d_reclaim_mib >= 12.0,
              "MADV_FREE_REUSABLE reclaim did not hold across heartbeat (%.1f MiB)",
              d_reclaim_mib);
    }

    chonk_buf_free(b);
    munmap(pool, pool_len);
}

/* ------------------------------------------------------------------ */

int main(void) {
    test_init();
    if (!g_ctx) {
        printf("\n%d failures (no Metal context — aborting)\n", g_failures);
        return 1;
    }

    test_matmul2d();
    test_gemv_mxfp4();
    test_gemv_q8_0();
    test_reduce_rms();
    test_nocopy_residency();
    test_residency_heartbeat();

    chonk_metal_lib_close(g_lib);
    chonk_metal_free(g_ctx);

    printf("\n%s (%d failures)\n",
           g_failures == 0 ? "ALL METAL SMOKE TESTS PASSED" : "METAL SMOKE FAILURES",
           g_failures);
    return g_failures == 0 ? 0 : 1;
}