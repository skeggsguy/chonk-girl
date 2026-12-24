/*
 * hw_bench.c — chonky-girl cold hardware-limit microbenchmark (Chunk 3).
 *
 * Builds to $(BUILD)/bin/hw-bench. Measures, on the target machine only:
 *   - cold DRAM bandwidth: one 256 MiB GPU buffer rotated across its full
 *     extent (GPU L2 bypassed) by a vectorized float4 streaming read
 *     reduction; warmup phase + 5 timed trials, median.
 *   - FP16 Metal 4 matmul2d peak: 2048x2048x2048 with
 *     matmul2d<64, 64, 32> + execution_simdgroups<4> + tensor_inline;
 *     warmup phase + 5 timed trials, median.
 *   - kernel launch overhead: median wall microseconds per tiny-kernel
 *     dispatch (commit + wait included).
 *   - optional SSD random read (--ssd-file): read-only F_NOCACHE direct I/O,
 *     128 x 3,342,336 B (3.1875 MiB, 16 KiB-aligned) slabs at pseudo-random
 *     expert offsets across 8 pthreads via pread.
 *
 * Derived ridges (references/benchmarking.md):
 *   ai_ridge      = gemm_peak_tflops * 1e12 / (dram_bw_gbps * 1e9)
 *   m_ridge_q8    = ai_ridge * 1.0625 / 2.0     (Q8_0: 34/32 B per weight)
 *   m_ridge_mxfp4 = ai_ridge * 0.53125 / 2.0    (MXFP4: 17/32 B per weight)
 *
 * DVFS note (references/benchmarking.md gotchas): an idle Apple GPU clocks
 * down aggressively and the first ~20 ms of a standalone microbenchmark
 * underreports badly, so each GPU phase runs a warmup dispatch loop burning
 * >= 25 ms of GPU time before its 5 timed trials.
 *
 * Usage:
 *   hw-bench [--json] [--ssd-file <path>]
 * --json prints a single clean JSON object to stdout (all diagnostics go to
 * stderr). Exit 0 on success, 1 on GPU failure, 2 on SSD failure.
 */

#define _POSIX_C_SOURCE 200809L
#define _DARWIN_C_SOURCE /* expose BSD fcntl commands (F_NOCACHE) */

#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "chonk_metal.h"

#ifndef CHONK_BENCH_SHADER
#define CHONK_BENCH_SHADER "shaders/chonk_bench.metal"
#endif

/* ------------------------------------------------------------------ */
/* Constants                                                           */
/* ------------------------------------------------------------------ */

#define DRAM_BUF_BYTES   268435456u /* exactly 256 MiB (spec) */
#define DRAM_TG_COUNT    1024u
#define DRAM_TG_THREADS  256u       /* 8 simdgroups */
#define GEMM_DIM         2048u
#define GEMM_TILE        64u
#define GEMM_TG_THREADS  128u       /* execution_simdgroups<4> */
#define WARMUP_TARGET_MS 25.0       /* burn >= 25 ms of GPU time per phase */
#define TRIALS           5
#define LAUNCH_WARMUP    10
#define LAUNCH_TRIALS    50
#define SSD_SLABS        128
#define SSD_THREADS      8
#define SSD_SLAB_BYTES   3342336u   /* 3.1875 MiB = 204 x 16 KiB (exact) */
#define SSD_PAGE         16384u

/* Mirrors chonk_args_stream in shaders/chonk_bench.metal. */
typedef struct chonk_args_stream {
    uint32_t n4;      /* float4 count in the streamed buffer */
    uint32_t stride4; /* grid stride in float4 units */
    uint32_t _pad0;
    uint32_t _pad1;
} chonk_args_stream_t;

_Static_assert(sizeof(chonk_args_stream_t) == 16,
               "chonk_args_stream_t must be 16 bytes (host/MSL layout lock)");

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_of(double *v, size_t n) {
    qsort(v, n, sizeof(v[0]), cmp_double);
    return v[n / 2];
}

static void json_escape(const char *s, char *out, size_t cap) {
    size_t o = 0;
    for (; *s && o + 8 < cap; s++) {
        if (*s == '"' || *s == '\\') {
            out[o++] = '\\';
            out[o++] = *s;
        } else if ((unsigned char)*s < 0x20) {
            o += (size_t)snprintf(out + o, cap - o, "\\u%04x", (unsigned char)*s);
        } else {
            out[o++] = *s;
        }
    }
    out[o] = '\0';
}

/* ------------------------------------------------------------------ */
/* GPU phases                                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    double trials[TRIALS];
    int    warmup_dispatches;
    double warmup_ms;
} gpu_phase_t;

/* Warmup loop (>= WARMUP_TARGET_MS of GPU time) + 5 timed trials.
 * Returns the median trial time in ms, or -1.0 on dispatch failure. */
static double run_gpu_phase(chonk_metal_ctx *ctx, chonk_metal_kernel *kern,
                            const chonk_metal_buf_arg_t *bufs, size_t n_bufs,
                            const void *bytes_arg, size_t bytes_len,
                            uint32_t gx, uint32_t gy, uint32_t tg,
                            gpu_phase_t *phase) {
    double cum_ms = 0.0;
    int warm = 0;
    while (cum_ms < WARMUP_TARGET_MS && warm < 512) {
        double ms = 0.0;
        if (!chonk_metal_dispatch_sync(ctx, kern, bufs, n_bufs, bytes_arg,
                                       bytes_len, gx, gy, 1, tg, 1, 1, &ms)) {
            return -1.0;
        }
        cum_ms += ms;
        warm++;
    }
    phase->warmup_dispatches = warm;
    phase->warmup_ms = cum_ms;

    for (int i = 0; i < TRIALS; i++) {
        double ms = 0.0;
        if (!chonk_metal_dispatch_sync(ctx, kern, bufs, n_bufs, bytes_arg,
                                       bytes_len, gx, gy, 1, tg, 1, 1, &ms)) {
            return -1.0;
        }
        phase->trials[i] = ms;
    }
    return median_of(phase->trials, TRIALS);
}

static double bench_dram(chonk_metal_ctx *ctx, chonk_metal_kernel *kern,
                         gpu_phase_t *phase) {
    chonk_metal_buffer *buf = chonk_buf_new(ctx, DRAM_BUF_BYTES);
    chonk_metal_buffer *out = chonk_buf_new(ctx, DRAM_TG_COUNT * sizeof(float));
    if (!buf || !out) {
        fprintf(stderr, "hw-bench: DRAM buffer allocation failed\n");
        chonk_buf_free(buf);
        chonk_buf_free(out);
        return -1.0;
    }

    chonk_args_stream_t a;
    a.n4 = DRAM_BUF_BYTES / 16u;                 /* float4 count */
    a.stride4 = DRAM_TG_COUNT * DRAM_TG_THREADS; /* grid stride */
    a._pad0 = 0;
    a._pad1 = 0;

    chonk_metal_buf_arg_t bufs[2] = { { buf, 0 }, { out, 0 } };
    double med = run_gpu_phase(ctx, kern, bufs, 2, &a, sizeof(a),
                               DRAM_TG_COUNT, 1, DRAM_TG_THREADS, phase);
    chonk_buf_free(out);
    chonk_buf_free(buf);
    return med;
}

static double bench_gemm(chonk_metal_ctx *ctx, chonk_metal_kernel *kern,
                         gpu_phase_t *phase) {
    size_t elems = (size_t)GEMM_DIM * GEMM_DIM;
    chonk_metal_buffer *ab = chonk_buf_new(ctx, elems * 2);
    chonk_metal_buffer *bb = chonk_buf_new(ctx, elems * 2);
    chonk_metal_buffer *cb = chonk_buf_new(ctx, elems * 4);
    if (!ab || !bb || !cb) {
        fprintf(stderr, "hw-bench: GEMM buffer allocation failed\n");
        chonk_buf_free(ab);
        chonk_buf_free(bb);
        chonk_buf_free(cb);
        return -1.0;
    }

    /* Fill both fp16 operand buffers with 0.5 (bits 0x3800): finite,
     * normal, no denormal/NaN weirdness — timing is value-independent. */
    uint16_t *pa = (uint16_t *)chonk_buf_ptr(ab);
    uint16_t *pb = (uint16_t *)chonk_buf_ptr(bb);
    for (size_t i = 0; i < elems; i++) {
        pa[i] = 0x3800u;
        pb[i] = 0x3800u;
    }

    chonk_args_matmul_t a = { GEMM_DIM, GEMM_DIM, GEMM_DIM, 0 };
    chonk_metal_buf_arg_t bufs[3] = { { ab, 0 }, { bb, 0 }, { cb, 0 } };
    double med = run_gpu_phase(ctx, kern, bufs, 3, &a, sizeof(a),
                               GEMM_DIM / GEMM_TILE, GEMM_DIM / GEMM_TILE,
                               GEMM_TG_THREADS, phase);
    chonk_buf_free(cb);
    chonk_buf_free(bb);
    chonk_buf_free(ab);
    return med;
}

static double bench_launch(chonk_metal_ctx *ctx, chonk_metal_kernel *kern,
                           double out_us[LAUNCH_TRIALS]) {
    chonk_metal_buffer *ob = chonk_buf_new(ctx, sizeof(float));
    if (!ob) {
        fprintf(stderr, "hw-bench: launch buffer allocation failed\n");
        return -1.0;
    }
    chonk_metal_buf_arg_t bufs[1] = { { ob, 0 } };

    for (int i = 0; i < LAUNCH_WARMUP; i++) {
        chonk_metal_dispatch_sync(ctx, kern, bufs, 1, NULL, 0, 1, 1, 1,
                                  32, 1, 1, NULL);
    }
    for (int i = 0; i < LAUNCH_TRIALS; i++) {
        double t0 = now_s();
        chonk_metal_dispatch_sync(ctx, kern, bufs, 1, NULL, 0, 1, 1, 1,
                                  32, 1, 1, NULL);
        out_us[i] = (now_s() - t0) * 1e6;
    }
    chonk_buf_free(ob);

    double sorted[LAUNCH_TRIALS];
    memcpy(sorted, out_us, sizeof(sorted));
    return median_of(sorted, LAUNCH_TRIALS);
}

/* ------------------------------------------------------------------ */
/* SSD random read (F_NOCACHE direct I/O across 8 pthreads)            */
/* ------------------------------------------------------------------ */

#define SSD_PER_THREAD (SSD_SLABS / SSD_THREADS)

typedef struct {
    int      fd;
    uint64_t offsets[SSD_PER_THREAD];
    uint8_t *buf;   /* one slab buffer, reused across this thread's slabs */
    double   lat_us[SSD_PER_THREAD];
    int      failed;
} ssd_task_t;

static void *ssd_worker(void *arg) {
    ssd_task_t *t = (ssd_task_t *)arg;
    for (int i = 0; i < SSD_PER_THREAD; i++) {
        double t0 = now_s();
        ssize_t r = pread(t->fd, t->buf, SSD_SLAB_BYTES,
                          (off_t)t->offsets[i]);
        t->lat_us[i] = (now_s() - t0) * 1e6;
        if (r != (ssize_t)SSD_SLAB_BYTES) {
            t->failed = 1;
            return NULL;
        }
    }
    return NULL;
}

/* Returns 0 on success; fills *bw_gbps and p50/p99 slab latency in ms. */
static int bench_ssd(const char *path, double *bw_gbps,
                     double *p50_ms, double *p99_ms) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "hw-bench: cannot open %s\n", path);
        return -1;
    }
    if (fcntl(fd, F_NOCACHE, 1) != 0) {
        fprintf(stderr, "hw-bench: F_NOCACHE failed on %s\n", path);
        close(fd);
        return -1;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        fprintf(stderr, "hw-bench: fstat failed on %s\n", path);
        close(fd);
        return -1;
    }
    off_t fsize = (off_t)st.st_size;
    if (fsize < (off_t)(SSD_SLAB_BYTES + SSD_PAGE)) {
        fprintf(stderr, "hw-bench: %s smaller than one slab\n", path);
        close(fd);
        return -1;
    }

    /* Deterministic pseudo-random 16 KiB-aligned slab offsets spread across
     * the whole file (expert-slot style). */
    uint64_t max_slot = (uint64_t)((fsize - SSD_SLAB_BYTES) / SSD_PAGE) + 1;
    uint64_t rng = 0x9E3779B97F4A7C15ull;
    uint64_t offsets[SSD_SLABS];
    for (int i = 0; i < SSD_SLABS; i++) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        offsets[i] = (rng % max_slot) * SSD_PAGE;
    }

    ssd_task_t tasks[SSD_THREADS];
    pthread_t th[SSD_THREADS];
    memset(tasks, 0, sizeof(tasks));
    for (int t = 0; t < SSD_THREADS; t++) {
        tasks[t].fd = fd; /* shared: pread is position-independent */
        for (int i = 0; i < SSD_PER_THREAD; i++) {
            tasks[t].offsets[i] = offsets[t * SSD_PER_THREAD + i];
        }
        tasks[t].buf = (uint8_t *)malloc(SSD_SLAB_BYTES);
        if (!tasks[t].buf) {
            fprintf(stderr, "hw-bench: slab buffer OOM\n");
            close(fd);
            return -1;
        }
    }

    double t0 = now_s();
    int spawned = 0;
    for (; spawned < SSD_THREADS; spawned++) {
        if (pthread_create(&th[spawned], NULL, ssd_worker, &tasks[spawned]) != 0) {
            break;
        }
    }
    /* Run the remainder inline if spawning failed partway. */
    if (spawned < SSD_THREADS) {
        for (int t = spawned; t < SSD_THREADS; t++) {
            ssd_worker(&tasks[t]);
        }
    }
    for (int t = 0; t < spawned; t++) {
        pthread_join(th[t], NULL);
    }
    double wall_s = now_s() - t0;

    int failed = 0;
    double lats[SSD_SLABS];
    int li = 0;
    for (int t = 0; t < SSD_THREADS; t++) {
        if (tasks[t].failed) failed = 1;
        for (int i = 0; i < SSD_PER_THREAD; i++) lats[li++] = tasks[t].lat_us[i];
        free(tasks[t].buf);
    }
    close(fd);

    if (failed) {
        fprintf(stderr, "hw-bench: short pread on %s\n", path);
        return -1;
    }

    qsort(lats, SSD_SLABS, sizeof(lats[0]), cmp_double);
    /* Nearest-rank percentiles over the 128 slab latencies:
     * p50 -> ceil(0.50*128)-1 = 63, p99 -> ceil(0.99*128)-1 = 126. */
    *p50_ms = lats[63] / 1000.0;
    *p99_ms = lats[126] / 1000.0;
    *bw_gbps = (double)SSD_SLABS * (double)SSD_SLAB_BYTES / wall_s / 1e9;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

int main(int argc, char **argv) {
    int json_mode = 0;
    const char *ssd_path = NULL;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--json") == 0) {
            json_mode = 1;
        } else if (strcmp(argv[i], "--ssd-file") == 0 && i + 1 < argc) {
            ssd_path = argv[++i];
        } else {
            fprintf(stderr, "hw-bench: unknown argument '%s'\n", argv[i]);
            fprintf(stderr, "usage: hw-bench [--json] [--ssd-file <path>]\n");
            return 1;
        }
    }

    /* Keep stdout pristine for --json: route chonk_metal_init's device log
     * (which prints to stdout) to stderr while it runs. */
    int saved_stdout = -1;
    if (json_mode) {
        fflush(stdout);
        saved_stdout = dup(STDOUT_FILENO);
        if (saved_stdout < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
            fprintf(stderr, "hw-bench: stdout redirect failed\n");
            return 1;
        }
    }

    chonk_metal_ctx *ctx = chonk_metal_init();
    if (saved_stdout >= 0) {
        dup2(saved_stdout, STDOUT_FILENO);
        close(saved_stdout);
    }
    if (!ctx) {
        fprintf(stderr, "hw-bench: Metal init failed\n");
        return 1;
    }
    chonk_metal_caps_t caps;
    chonk_metal_get_caps(ctx, &caps);

    chonk_metal_lib *lib = chonk_metal_lib_open(ctx, CHONK_BENCH_SHADER);
    if (!lib) {
        fprintf(stderr, "hw-bench: failed to compile %s\n", CHONK_BENCH_SHADER);
        chonk_metal_free(ctx);
        return 1;
    }
    chonk_metal_kernel *k_dram = chonk_metal_kernel_new(ctx, lib, "bench_dram_stream");
    chonk_metal_kernel *k_gemm = chonk_metal_kernel_new(ctx, lib, "bench_gemm_f16");
    chonk_metal_kernel *k_noop = chonk_metal_kernel_new(ctx, lib, "bench_noop");
    if (!k_dram || !k_gemm || !k_noop) {
        fprintf(stderr, "hw-bench: kernel creation failed\n");
        chonk_metal_kernel_close(k_noop);
        chonk_metal_kernel_close(k_gemm);
        chonk_metal_kernel_close(k_dram);
        chonk_metal_lib_close(lib);
        chonk_metal_free(ctx);
        return 1;
    }

    /* Phase 1: cold DRAM bandwidth (256 MiB rotating float4 read). */
    gpu_phase_t ph_dram = {0};
    double dram_med_ms = bench_dram(ctx, k_dram, &ph_dram);
    /* Phase 2: FP16 matmul2d peak (2048^3). */
    gpu_phase_t ph_gemm = {0};
    double gemm_med_ms = bench_gemm(ctx, k_gemm, &ph_gemm);
    /* Phase 3: launch overhead (tiny kernel, wall clock). */
    double launch_us[LAUNCH_TRIALS];
    double launch_med_us = bench_launch(ctx, k_noop, launch_us);

    chonk_metal_kernel_close(k_noop);
    chonk_metal_kernel_close(k_gemm);
    chonk_metal_kernel_close(k_dram);
    chonk_metal_lib_close(lib);

    if (dram_med_ms <= 0.0 || gemm_med_ms <= 0.0 || launch_med_us <= 0.0) {
        fprintf(stderr, "hw-bench: GPU phase failed\n");
        chonk_metal_free(ctx);
        return 1;
    }

    const double dram_gbps =
        (double)DRAM_BUF_BYTES / (dram_med_ms / 1000.0) / 1e9;
    const double gemm_flops = 2.0 * (double)GEMM_DIM * (double)GEMM_DIM *
                              (double)GEMM_DIM;
    const double gemm_tflops = gemm_flops / (gemm_med_ms / 1000.0) / 1e12;
    const double ai_ridge = (gemm_tflops * 1e12) / (dram_gbps * 1e9);
    const double m_ridge_q8 = ai_ridge * 1.0625 / 2.0;
    const double m_ridge_mxfp4 = ai_ridge * 0.53125 / 2.0;

    /* Phase 4 (optional): SSD random read. */
    double ssd_bw = 0.0, ssd_p50 = 0.0, ssd_p99 = 0.0;
    int ssd_ok = 0;
    if (ssd_path) {
        if (bench_ssd(ssd_path, &ssd_bw, &ssd_p50, &ssd_p99) != 0) {
            chonk_metal_free(ctx);
            return 2;
        }
        ssd_ok = 1;
    }

    chonk_metal_free(ctx);

    char dev_esc[160];
    json_escape(caps.device_name, dev_esc, sizeof(dev_esc));

    if (json_mode) {
        printf("{\n");
        printf("  \"device\": \"%s\",\n", dev_esc);
        printf("  \"max_working_set_gib\": %.2f,\n",
               (double)caps.max_working_set_bytes / (1024.0 * 1024.0 * 1024.0));
        printf("  \"dram_bw_gbps\": %.2f,\n", dram_gbps);
        printf("  \"gemm_peak_tflops\": %.2f,\n", gemm_tflops);
        printf("  \"ai_ridge\": %.2f,\n", ai_ridge);
        printf("  \"m_ridge_q8\": %.2f,\n", m_ridge_q8);
        printf("  \"m_ridge_mxfp4\": %.2f,\n", m_ridge_mxfp4);
        printf("  \"launch_us\": %.3f,\n", launch_med_us);
        if (ssd_ok) {
            printf("  \"ssd_file\": \"%s\",\n", ssd_path);
            printf("  \"ssd_rand_bw_gbps\": %.3f,\n", ssd_bw);
            printf("  \"ssd_slab_p50_ms\": %.3f,\n", ssd_p50);
            printf("  \"ssd_slab_p99_ms\": %.3f,\n", ssd_p99);
        } else {
            printf("  \"ssd_file\": null,\n");
            printf("  \"ssd_rand_bw_gbps\": null,\n");
            printf("  \"ssd_slab_p50_ms\": null,\n");
            printf("  \"ssd_slab_p99_ms\": null,\n");
        }
        printf("  \"trials\": {\n");
        printf("    \"dram_ms\": [%.3f, %.3f, %.3f, %.3f, %.3f],\n",
               ph_dram.trials[0], ph_dram.trials[1], ph_dram.trials[2],
               ph_dram.trials[3], ph_dram.trials[4]);
        printf("    \"gemm_ms\": [%.3f, %.3f, %.3f, %.3f, %.3f],\n",
               ph_gemm.trials[0], ph_gemm.trials[1], ph_gemm.trials[2],
               ph_gemm.trials[3], ph_gemm.trials[4]);
        printf("    \"launch_us\": [%.1f, %.1f, %.1f, %.1f, %.1f]\n",
               launch_us[0], launch_us[1], launch_us[2], launch_us[3],
               launch_us[4]);
        printf("  },\n");
        printf("  \"warmup\": {\n");
        printf("    \"target_ms\": %.1f,\n", WARMUP_TARGET_MS);
        printf("    \"dram_dispatches\": %d,\n", ph_dram.warmup_dispatches);
        printf("    \"gemm_dispatches\": %d\n", ph_gemm.warmup_dispatches);
        printf("  }\n");
        printf("}\n");
    } else {
        printf("chonk hw-bench — %s\n", caps.device_name);
        printf("  cold DRAM bandwidth : %.2f GB/s (median of %d, %u MiB rotating float4 read)\n",
               dram_gbps, TRIALS, DRAM_BUF_BYTES / (1024u * 1024u));
        printf("  FP16 matmul2d peak  : %.2f TFLOP/s (%ux%ux%u, median of %d)\n",
               gemm_tflops, GEMM_DIM, GEMM_DIM, GEMM_DIM, TRIALS);
        printf("  AI ridge            : %.2f FLOP/B  (M_ridge Q8_0: %.2f, MXFP4: %.2f)\n",
               ai_ridge, m_ridge_q8, m_ridge_mxfp4);
        printf("  launch overhead     : %.3f us/dispatch (median of %d)\n",
               launch_med_us, LAUNCH_TRIALS);
        if (ssd_ok) {
            printf("  SSD random read     : %.3f GB/s over %d x %.4f MiB slabs, "
                   "p50 %.3f ms, p99 %.3f ms\n",
                   ssd_bw, SSD_SLABS, (double)SSD_SLAB_BYTES / 1048576.0,
                   ssd_p50, ssd_p99);
        } else {
            printf("  SSD random read     : skipped (pass --ssd-file <path>)\n");
        }
    }
    return 0;
}