/*
 * chonk_metal.h — chonky-girl Metal 4 runtime bridge (Chunk 2).
 *
 * Pure C11 API over an Objective-C ARC implementation (src/chonk_metal.m).
 * Shaders are compiled AT RUNTIME from .metal source via
 * [MTLDevice newLibraryWithSource:options:error:] with
 * languageVersion = (MTLLanguageVersion)(4u << 16); no offline xcrun metal.
 *
 * ARC & teardown rule: every id<...> field inside the C structs is cleared to
 * nil inside an @autoreleasepool before free() (see chonk_metal.m).
 *
 * Residency teardown order is ENFORCED: removeAllocation -> commit -> free.
 * chonk_buf_free() on a buffer still resident in the ctx residency set
 * performs the remove+commit itself before releasing the MTLBuffer.
 */

#ifndef CHONK_METAL_H
#define CHONK_METAL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* C-to-GPU argument structs.                                          */
/* Mirrored byte-for-byte in shaders/chonk_smoke.metal (which carries  */
/* matching static_asserts); every size is locked on both sides.       */
/* ------------------------------------------------------------------ */

/* smoke_matmul2d_f16: C[M, N] = A[M, K] * B[K, N], A/B half, C float. */
typedef struct chonk_args_matmul {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t _pad;
} chonk_args_matmul_t;

_Static_assert(sizeof(chonk_args_matmul_t) == 16,
               "chonk_args_matmul_t must be 16 bytes (host/MSL layout lock)");

/* smoke_gemv_mxfp4 / smoke_gemv_q8_0: Y[M, N] = X[M, K] * W[N, K]^T.
 * W is a packed array of quantization blocks (17 B MXFP4 / 34 B Q8_0),
 * row n occupies (K / 32) consecutive blocks. */
typedef struct chonk_args_gemv {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t _pad;
} chonk_args_gemv_t;

_Static_assert(sizeof(chonk_args_gemv_t) == 16,
               "chonk_args_gemv_t must be 16 bytes (host/MSL layout lock)");

/* smoke_reduce_rms: Y[row] = rsqrt(mean(X[row, :]^2) + eps). */
typedef struct chonk_args_reduce {
    uint32_t rows;
    uint32_t cols;
    float    eps;
    uint32_t _pad;
} chonk_args_reduce_t;

_Static_assert(sizeof(chonk_args_reduce_t) == 16,
               "chonk_args_reduce_t must be 16 bytes (host/MSL layout lock)");

/* ------------------------------------------------------------------ */
/* Device capabilities (filled by the chonk_metal_init probe).         */
/* ------------------------------------------------------------------ */

typedef struct chonk_metal_caps {
    char     device_name[128];
    uint64_t max_working_set_bytes;  /* recommendedMaxWorkingSetSize */
    bool     has_unified_memory;
    bool     supports_apple10;       /* MTLGPUFamilyApple10 (1010) */
    bool     supports_metal4;        /* MTLGPUFamilyMetal4  (5002) */
    bool     has_tensor_api;         /* matmul2d probe: compile + PSO OK */
} chonk_metal_caps_t;

/* ------------------------------------------------------------------ */
/* Opaque handles.                                                     */
/* ------------------------------------------------------------------ */

typedef struct chonk_metal_ctx    chonk_metal_ctx;
typedef struct chonk_metal_buffer chonk_metal_buffer;
typedef struct chonk_metal_lib    chonk_metal_lib;
typedef struct chonk_metal_kernel chonk_metal_kernel;
typedef struct chonk_metal_cmd    chonk_metal_cmd;

/* ------------------------------------------------------------------ */
/* Context lifecycle + startup capability probe.                       */
/* ------------------------------------------------------------------ */

/*
 * Creates the device/queue/residency set, verifies Apple10 + Metal 4 family
 * support, compiles a minimal matmul2d smoke shader AND builds its compute
 * pipeline state, then logs device name + max working set to stdout.
 * Returns NULL (with a clean one-line error on stderr) on any failure.
 */
chonk_metal_ctx *chonk_metal_init(void);

/* Frees the context. Call AFTER all buffers/kernels/libraries are closed. */
void chonk_metal_free(chonk_metal_ctx *ctx);

void chonk_metal_get_caps(const chonk_metal_ctx *ctx, chonk_metal_caps_t *out);

/* ------------------------------------------------------------------ */
/* Buffers.                                                            */
/* ------------------------------------------------------------------ */

/* Managed shared-memory buffer (MTLResourceStorageModeShared). */
chonk_metal_buffer *chonk_buf_new(chonk_metal_ctx *ctx, size_t len);

/*
 * Zero-copy wrapper around caller-owned memory (newBufferWithBytesNoCopy).
 * `len` is rounded UP to getpagesize() (16 KiB on Apple Silicon) because
 * Metal rejects unaligned no-copy lengths; `ptr` must be page-aligned
 * (e.g. the base of a POSIX mmap). Ownership stays with the caller, and the
 * wrapper never frees `ptr`.
 */
chonk_metal_buffer *chonk_buf_new_nocopy(chonk_metal_ctx *ctx, void *ptr,
                                         size_t len);

/*
 * Enforces removeAllocation -> commit -> free: if the buffer is still in the
 * ctx residency set, it is removed and the set committed before the
 * MTLBuffer is released. NULL-safe.
 */
void chonk_buf_free(chonk_metal_buffer *buf);

void   *chonk_buf_ptr(chonk_metal_buffer *buf);          /* contents (shared) */
size_t  chonk_buf_len(const chonk_metal_buffer *buf);    /* length as created */
uint64_t chonk_buf_gpu_addr(const chonk_metal_buffer *buf);

/* ------------------------------------------------------------------ */
/* Residency set (queue-attached; created by chonk_metal_init).        */
/* ------------------------------------------------------------------ */

/* Adds buf to the set (pending until commit). NULL-safe; false on error. */
bool chonk_metal_residency_add(chonk_metal_ctx *ctx, chonk_metal_buffer *buf);

/* Marks buf for removal (applied on the next commit). Call BEFORE
 * chonk_buf_free. NULL-safe. */
void chonk_metal_residency_remove(chonk_metal_ctx *ctx, chonk_metal_buffer *buf);

/* Commits pending adds/removes and requests residency. NULL-safe. */
bool chonk_metal_residency_commit(chonk_metal_ctx *ctx);

/* Allocations currently in the set (committed + pending). NULL-safe. */
uint32_t chonk_metal_residency_count(const chonk_metal_ctx *ctx);

/* Heartbeat ticks completed by the 500 ms requestResidency timer. NULL-safe. */
uint64_t chonk_metal_residency_beats(const chonk_metal_ctx *ctx);

/* ------------------------------------------------------------------ */
/* Libraries, kernels, dispatch.                                       */
/* ------------------------------------------------------------------ */

/* Compile a .metal source file at runtime with Metal 4 language version. */
chonk_metal_lib *chonk_metal_lib_open(chonk_metal_ctx *ctx, const char *path);
void             chonk_metal_lib_close(chonk_metal_lib *lib);

/* Build a compute pipeline state for a named kernel function. */
chonk_metal_kernel *chonk_metal_kernel_new(chonk_metal_ctx    *ctx,
                                           const chonk_metal_lib *lib,
                                           const char *fn_name);
void                chonk_metal_kernel_close(chonk_metal_kernel *kern);

typedef struct chonk_metal_buf_arg {
    chonk_metal_buffer *buf;
    size_t              offset;
} chonk_metal_buf_arg_t;

/*
 * Synchronous single-kernel dispatch: binds bufs at buffer indices
 * 0..n_bufs-1 and (when bytes_arg != NULL) the constant struct at index
 * n_bufs, dispatches one threadgroup grid, commits, and waits for
 * completion. GPU elapsed ms (when available) goes to *out_gpu_ms.
 */
bool chonk_metal_dispatch_sync(chonk_metal_ctx           *ctx,
                               chonk_metal_kernel        *kern,
                               const chonk_metal_buf_arg_t *bufs,
                               size_t                     n_bufs,
                               const void                *bytes_arg,
                               size_t                     bytes_len,
                               uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                               uint32_t tg_x,   uint32_t tg_y,   uint32_t tg_z,
                               double *out_gpu_ms);

/*
 * Batched command-buffer encoding (concurrent compute encoder + explicit
 * buffer barriers + async/sync commit). Zero per-dispatch host sync overhead.
 */
chonk_metal_cmd *chonk_metal_cmd_begin(chonk_metal_ctx *ctx, bool concurrent);
bool chonk_metal_cmd_dispatch(chonk_metal_cmd           *cmd,
                              chonk_metal_kernel        *kern,
                              const chonk_metal_buf_arg_t *bufs,
                              size_t                     n_bufs,
                              const void                *bytes_arg,
                              size_t                     bytes_len,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t tg_x,   uint32_t tg_y,   uint32_t tg_z);
void chonk_metal_cmd_barrier(chonk_metal_cmd *cmd);
/* R3-11: Route subsequent dispatches through an MTLDispatchThreadgroupsIndirectArguments
 * table (12 B/entry) so GPU kernels can dynamically patch grid sizes or zero-abort
 * remaining layers with zero CPU<->GPU syncs! Pass ind_buf=NULL to restore direct mode. */
void chonk_metal_cmd_set_indirect(chonk_metal_cmd    *cmd,
                                  chonk_metal_buffer *ind_buf,
                                  uint32_t           *cursor,
                                  uint32_t            max_entries);
bool chonk_metal_cmd_commit_async(chonk_metal_cmd *cmd);
bool chonk_metal_cmd_wait(chonk_metal_cmd *cmd, double *out_gpu_ms);
bool chonk_metal_cmd_commit_sync(chonk_metal_cmd *cmd, double *out_gpu_ms);
void chonk_metal_cmd_free(chonk_metal_cmd *cmd);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_METAL_H */