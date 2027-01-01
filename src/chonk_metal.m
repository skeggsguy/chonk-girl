/*
 * chonk_metal.m — Objective-C ARC bridge to Metal 4 for chonky-girl.
 *
 * Shaders compile at RUNTIME via [MTLDevice newLibraryWithSource:options:
 * error:] with languageVersion = (MTLLanguageVersion)(4u << 16); macOS caches
 * compiled results, so no xcrun metal / offline metallib step is ever used.
 *
 * ARC RULE: free() on a calloc'd C struct does NOT release its id<...> fields
 * under -fobjc-arc. Every id field is therefore nilled out inside an
 * @autoreleasepool before free().
 */

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>

#include "chonk_metal.h"

#include <limits.h>
#include <mach-o/dyld.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h> /* getpagesize(), access() */

/* Metal 4.0 language version encoding: major << 16. */
static const MTLLanguageVersion kChonkMetal4 = (MTLLanguageVersion)(4u << 16);

/* Metal drops requestResidency wiring ~2 s after the last command buffer; a
 * 500 ms heartbeat keeps the residency set wired across long idle lulls. */
static const uint64_t kChonkResidencyBeatNs = 500ULL * NSEC_PER_MSEC;

struct chonk_metal_ctx {
    id<MTLDevice>       device;
    id<MTLCommandQueue> queue;
    id<MTLResidencySet> residency;       /* permanent queue-attached residency set */
    dispatch_queue_t    residency_queue; /* serializes residency ops + heartbeat   */
    dispatch_source_t   residency_timer; /* 500 ms requestResidency heartbeat      */
    _Atomic uint64_t    residency_beats; /* completed heartbeat ticks              */
    chonk_metal_caps_t  caps;
};

struct chonk_metal_buffer {
    id<MTLBuffer>          buf;
    struct chonk_metal_ctx *ctx;   /* back-pointer: enforces residency teardown */
    int                    resident; /* 1 while tracked in ctx->residency */
};

struct chonk_metal_lib {
    id<MTLLibrary> lib;
};

struct chonk_metal_kernel {
    id<MTLComputePipelineState> pso;
};

/* ------------------------------------------------------------------ */
/* Startup capability probe: minimal Metal 4 matmul2d smoke shader.    */
/* Compilation success AND PSO creation => device + runtime really     */
/* support the tensor API (Apple10 / Metal 4).                         */
/* ------------------------------------------------------------------ */

static const char *kChonkTensorProbeSource =
    "#include <metal_stdlib>\n"
    "#include <metal_tensor>\n"
    "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
    "using namespace metal;\n"
    "kernel void chonk_tensor_probe(device half *A [[buffer(0)]],\n"
    "                              device half *B [[buffer(1)]],\n"
    "                              device float *C [[buffer(2)]]) {\n"
    "    auto tA = tensor<device half, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(16, 16));\n"
    "    auto tB = tensor<device half, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(16, 16));\n"
    "    auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(C, dextents<int32_t, 2>(16, 16));\n"
    "    mpp::tensor_ops::matmul2d<mpp::tensor_ops::matmul2d_descriptor(16, 16, 16),\n"
    "                              metal::execution_simdgroups<4>> mm;\n"
    "    auto cT = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();\n"
    "    mm.run(tA, tB, cT);\n"
    "    cT.store(tC);\n"
    "}\n";

static id<MTLLibrary> chonk_compile_source(id<MTLDevice> device,
                                           const char *source_text) {
    NSString *source = [NSString stringWithUTF8String:source_text];
    if (!source) return nil;
    MTLCompileOptions *options = [MTLCompileOptions new];
    options.languageVersion = kChonkMetal4;
    NSError *err = nil;
    id<MTLLibrary> lib = [device newLibraryWithSource:source
                                              options:options
                                                error:&err];
    if (!lib) {
        fprintf(stderr, "chonk: shader compile failed: %s\n",
                err.localizedDescription.UTF8String ?: "unknown");
        return nil;
    }
    return lib;
}

chonk_metal_ctx *chonk_metal_init(void) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            fprintf(stderr, "chonk: no Metal device\n");
            return NULL;
        }

        /* Apple10 (1010) + Metal 4 (5002) family gate: fail cleanly on
         * unsupported hardware or older macOS before compiling Metal 4 shaders. */
        if (![device supportsFamily:(MTLGPUFamily)1010] ||
            ![device supportsFamily:(MTLGPUFamily)5002]) {
            NSOperatingSystemVersion os =
                [[NSProcessInfo processInfo] operatingSystemVersion];
            fprintf(stderr,
                    "chonk: unsupported hardware/OS — detected GPU '%s' on macOS %ld.%ld.%ld.\n"
                    "chonk: requires an Apple Silicon M5-family Mac (Apple10 GPU) running macOS 26.0+ (Metal 4).\n",
                    device.name.UTF8String ?: "unknown",
                    (long)os.majorVersion, (long)os.minorVersion, (long)os.patchVersion);
            return NULL;
        }

        chonk_metal_ctx *ctx = (chonk_metal_ctx *)calloc(1, sizeof(*ctx));
        if (!ctx) {
            fprintf(stderr, "chonk: out of memory\n");
            return NULL;
        }
        ctx->device = device;
        ctx->queue  = [device newCommandQueue];
        if (!ctx->queue) {
            fprintf(stderr, "chonk: command queue creation failed\n");
            ctx->device = nil;
            free(ctx);
            return NULL;
        }

        /* Permanent queue-attached residency set: buffers added to it stay
         * resident for every command buffer dispatched on ctx->queue, and the
         * 500 ms heartbeat keeps them wired while the server is idle. */
        MTLResidencySetDescriptor *res_desc = [MTLResidencySetDescriptor new];
        res_desc.initialCapacity = 1024;
        res_desc.label = @"chonk.residency";
        ctx->residency = [device newResidencySetWithDescriptor:res_desc
                                                         error:NULL];
        if (ctx->residency) {
            [ctx->queue addResidencySet:ctx->residency];
            [ctx->residency commit];
            [ctx->residency requestResidency];

            dispatch_queue_attr_t attr =
                dispatch_queue_attr_make_with_autorelease_frequency(
                    DISPATCH_QUEUE_SERIAL, DISPATCH_AUTORELEASE_FREQUENCY_WORK_ITEM);
            ctx->residency_queue =
                dispatch_queue_create("chonk.metal.residency", attr);
            if (ctx->residency_queue) {
                id<MTLResidencySet> rset = ctx->residency;
                _Atomic uint64_t *beats = &ctx->residency_beats;
                ctx->residency_timer = dispatch_source_create(
                    DISPATCH_SOURCE_TYPE_TIMER, 0, 0, ctx->residency_queue);
                if (ctx->residency_timer) {
                    dispatch_source_set_timer(
                        ctx->residency_timer,
                        dispatch_time(DISPATCH_TIME_NOW,
                                      (int64_t)kChonkResidencyBeatNs),
                        kChonkResidencyBeatNs,
                        kChonkResidencyBeatNs / 10u);
                    dispatch_source_set_event_handler(ctx->residency_timer, ^{
                        [rset requestResidency];
                        atomic_fetch_add_explicit(beats, 1u, memory_order_relaxed);
                    });
                    dispatch_activate(ctx->residency_timer);
                }
            }
        }

        chonk_metal_caps_t *c = &ctx->caps;
        const char *dev_name = device.name.UTF8String;
        strncpy(c->device_name, dev_name ? dev_name : "unknown",
                sizeof(c->device_name) - 1);
        c->max_working_set_bytes = (uint64_t)device.recommendedMaxWorkingSetSize;
        c->has_unified_memory    = device.hasUnifiedMemory;
        c->supports_apple10      = YES;
        c->supports_metal4       = YES;

        /* Probe: compile the minimal matmul2d smoke shader AND build its
         * compute pipeline state. */
        c->has_tensor_api = false;
        id<MTLLibrary> probe_lib = chonk_compile_source(device,
                                                        kChonkTensorProbeSource);
        if (probe_lib) {
            id<MTLFunction> probe_fn =
                [probe_lib newFunctionWithName:@"chonk_tensor_probe"];
            if (probe_fn) {
                id<MTLComputePipelineState> probe_pso =
                    [device newComputePipelineStateWithFunction:probe_fn
                                                          error:NULL];
                c->has_tensor_api = (probe_pso != nil);
            }
            probe_lib = nil; /* ARC release before leaving the pool */
        }
        if (!c->has_tensor_api) {
            fprintf(stderr, "chonk: Metal 4 tensor API probe failed\n");
            chonk_metal_free(ctx);
            return NULL;
        }

        printf("chonk: Metal device '%s', max working set %.2f GiB "
               "(%llu bytes), tensor API OK\n",
               c->device_name,
               (double)c->max_working_set_bytes / (1024.0 * 1024.0 * 1024.0),
               (unsigned long long)c->max_working_set_bytes);
        fflush(stdout);
        return ctx;
    }
}

void chonk_metal_free(chonk_metal_ctx *ctx) {
    if (!ctx) return;
    @autoreleasepool {
        /* Stop the heartbeat and tear down the residency set on the serial
         * residency queue before releasing the queue it is attached to. */
        if (ctx->residency_queue) {
            dispatch_sync(ctx->residency_queue, ^{
                @autoreleasepool {
                    if (ctx->residency_timer) {
                        dispatch_source_cancel(ctx->residency_timer);
                        ctx->residency_timer = nil;
                    }
                    if (ctx->residency) {
                        [ctx->residency endResidency];
                        [ctx->queue removeResidencySet:ctx->residency];
                        ctx->residency = nil;
                    }
                }
            });
            ctx->residency_queue = nil;
        } else if (ctx->residency) {
            [ctx->residency endResidency];
            [ctx->queue removeResidencySet:ctx->residency];
            ctx->residency = nil;
        }
        /* Nil out strong id fields first: ARC releases the Metal objects on
         * the nil-store, so the plain free() below leaks nothing. */
        ctx->device = nil;
        ctx->queue  = nil;
        free(ctx);
    }
}

void chonk_metal_get_caps(const chonk_metal_ctx *ctx, chonk_metal_caps_t *out) {
    if (!ctx || !out) return;
    *out = ctx->caps;
}

/* ------------------------------------------------------------------ */
/* Buffers                                                             */
/* ------------------------------------------------------------------ */

chonk_metal_buffer *chonk_buf_new(chonk_metal_ctx *ctx, size_t len) {
    if (!ctx || len == 0) return NULL;
    @autoreleasepool {
        chonk_metal_buffer *b =
            (chonk_metal_buffer *)calloc(1, sizeof(*b));
        if (!b) return NULL;
        b->ctx = ctx;
        b->buf = [ctx->device newBufferWithLength:len
                                          options:MTLResourceStorageModeShared];
        if (!b->buf) {
            fprintf(stderr, "chonk: buffer alloc (%zu B) failed\n", len);
            b->ctx = NULL;
            free(b);
            return NULL;
        }
        return b;
    }
}

chonk_metal_buffer *chonk_buf_new_nocopy(chonk_metal_ctx *ctx, void *ptr,
                                         size_t len) {
    if (!ctx || !ptr || len == 0) return NULL;
    @autoreleasepool {
        /* Metal rejects unaligned no-copy lengths on Apple Silicon (16 KiB
         * pages): round the length up to the OS page size. */
        size_t page   = (size_t)getpagesize();
        size_t length = ((len + page - 1) / page) * page;

        chonk_metal_buffer *b =
            (chonk_metal_buffer *)calloc(1, sizeof(*b));
        if (!b) return NULL;
        b->ctx = ctx;
        b->buf = [ctx->device newBufferWithBytesNoCopy:ptr
                                                length:length
                                              options:MTLResourceStorageModeShared
                                        deallocator:nil];
        if (!b->buf) {
            fprintf(stderr, "chonk: no-copy wrap (%zu B) failed\n", length);
            b->ctx = NULL;
            free(b);
            return NULL;
        }
        return b;
    }
}

void chonk_buf_free(chonk_metal_buffer *buf) {
    if (!buf) return;
    @autoreleasepool {
        /* Enforce removeAllocation -> commit -> free even if the caller
         * forgot the explicit residency removal. */
        if (buf->resident && buf->ctx && buf->ctx->residency && buf->buf) {
            chonk_metal_ctx *ctx = buf->ctx;
            id<MTLAllocation> alloc = (id<MTLAllocation>)buf->buf;
            if (ctx->residency_queue) {
                dispatch_sync(ctx->residency_queue, ^{
                    @autoreleasepool {
                        if (ctx->residency) {
                            [ctx->residency removeAllocation:alloc];
                            [ctx->residency commit];
                        }
                    }
                });
            } else {
                [ctx->residency removeAllocation:alloc];
                [ctx->residency commit];
            }
            buf->resident = 0;
        }
        buf->buf = nil; /* ARC release before free */
        buf->ctx = NULL;
        free(buf);
    }
}

void *chonk_buf_ptr(chonk_metal_buffer *buf) {
    if (!buf || !buf->buf) return NULL;
    return (void *)buf->buf.contents;
}

size_t chonk_buf_len(const chonk_metal_buffer *buf) {
    if (!buf || !buf->buf) return 0;
    return (size_t)buf->buf.length;
}

uint64_t chonk_buf_gpu_addr(const chonk_metal_buffer *buf) {
    if (!buf || !buf->buf) return 0;
    return (uint64_t)buf->buf.gpuAddress;
}

/* ------------------------------------------------------------------ */
/* Residency set                                                       */
/* ------------------------------------------------------------------ */

bool chonk_metal_residency_add(chonk_metal_ctx *ctx, chonk_metal_buffer *buf) {
    if (!ctx || !ctx->residency || !buf || !buf->buf) return false;
    @autoreleasepool {
        id<MTLAllocation> alloc = (id<MTLAllocation>)buf->buf;
        if (ctx->residency_queue) {
            dispatch_sync(ctx->residency_queue, ^{
                @autoreleasepool {
                    [ctx->residency addAllocation:alloc];
                }
            });
        } else {
            [ctx->residency addAllocation:alloc];
        }
        buf->resident = 1;
        return true;
    }
}

void chonk_metal_residency_remove(chonk_metal_ctx *ctx, chonk_metal_buffer *buf) {
    if (!ctx || !ctx->residency || !buf || !buf->buf) return;
    @autoreleasepool {
        id<MTLAllocation> alloc = (id<MTLAllocation>)buf->buf;
        if (ctx->residency_queue) {
            dispatch_sync(ctx->residency_queue, ^{
                @autoreleasepool {
                    [ctx->residency removeAllocation:alloc];
                }
            });
        } else {
            [ctx->residency removeAllocation:alloc];
        }
        buf->resident = 0;
    }
}

bool chonk_metal_residency_commit(chonk_metal_ctx *ctx) {
    if (!ctx || !ctx->residency) return false;
    @autoreleasepool {
        if (ctx->residency_queue) {
            dispatch_sync(ctx->residency_queue, ^{
                @autoreleasepool {
                    [ctx->residency commit];
                    [ctx->residency requestResidency];
                }
            });
        } else {
            [ctx->residency commit];
            [ctx->residency requestResidency];
        }
        return true;
    }
}

uint32_t chonk_metal_residency_count(const chonk_metal_ctx *ctx) {
    if (!ctx || !ctx->residency) return 0;
    if (ctx->residency_queue) {
        __block uint32_t count = 0;
        dispatch_sync(ctx->residency_queue, ^{
            count = (uint32_t)ctx->residency.allocationCount;
        });
        return count;
    }
    return (uint32_t)ctx->residency.allocationCount;
}

uint64_t chonk_metal_residency_beats(const chonk_metal_ctx *ctx) {
    if (!ctx) return 0;
    return atomic_load_explicit(&ctx->residency_beats, memory_order_relaxed);
}

/* ------------------------------------------------------------------ */
/* Libraries & kernels (runtime Metal 4 compilation)                   */
/* ------------------------------------------------------------------ */

static bool resolve_shader_path(const char *path, char *out, size_t out_cap) {
    if (!path || !path[0] || !out || out_cap == 0) return false;
    /* Absolute paths are used as-is. */
    if (path[0] == '/') {
        if (snprintf(out, out_cap, "%s", path) >= (int)out_cap) return false;
        return access(out, R_OK) == 0;
    }

    const char *base = strrchr(path, '/');
    base = base ? (base + 1) : path;

    char candidates[6][PATH_MAX];
    size_t n_cand = 0;

    /* 1. Explicit CHONK_SHADER_DIR override. */
    const char *shader_dir = getenv("CHONK_SHADER_DIR");
    if (shader_dir && shader_dir[0] &&
        snprintf(candidates[n_cand], sizeof(candidates[n_cand]),
                 "%s/%s", shader_dir, base) < (int)sizeof(candidates[n_cand])) {
        n_cand++;
    }

    /* 2-4. Executable-relative paths (deployed snapshot ../shaders, build/bin ../../shaders, ./shaders). */
    char exe_path[PATH_MAX];
    uint32_t exe_sz = (uint32_t)sizeof(exe_path);
    if (_NSGetExecutablePath(exe_path, &exe_sz) == 0) {
        char *resolved = realpath(exe_path, NULL);
        const char *exe = resolved ? resolved : exe_path;
        const char *slash = strrchr(exe, '/');
        char exe_dir[PATH_MAX];
        if (slash) {
            size_t dir_len = (size_t)(slash - exe);
            if (dir_len == 0) dir_len = 1;
            if (dir_len < sizeof(exe_dir)) {
                memcpy(exe_dir, exe, dir_len);
                exe_dir[dir_len] = '\0';
                const char *rels[3] = { "%s/../shaders/%s", "%s/../../shaders/%s", "%s/shaders/%s" };
                for (int r = 0; r < 3 && n_cand < 6; r++) {
                    if (snprintf(candidates[n_cand], sizeof(candidates[n_cand]),
                                 rels[r], exe_dir, base) < (int)sizeof(candidates[n_cand])) {
                        n_cand++;
                    }
                }
            }
        }
        free(resolved);
    }

    /* 5. CWD-relative fallback (never overrides installed snapshot shaders). */
    if (n_cand < 6 &&
        snprintf(candidates[n_cand], sizeof(candidates[n_cand]),
                 "%s", path) < (int)sizeof(candidates[n_cand])) {
        n_cand++;
    }

    for (size_t i = 0; i < n_cand; i++) {
        if (access(candidates[i], R_OK) == 0) {
            if (snprintf(out, out_cap, "%s", candidates[i]) < (int)out_cap) return true;
        }
    }
    return false;
}

chonk_metal_lib *chonk_metal_lib_open(chonk_metal_ctx *ctx, const char *path) {
    if (!ctx || !path) return NULL;
    @autoreleasepool {
        char resolved_path[PATH_MAX];
        const char *use_path = resolve_shader_path(path, resolved_path, sizeof(resolved_path))
                             ? resolved_path : path;
        NSString *full = [NSString stringWithUTF8String:use_path];
        if (!full) return NULL;

        NSError *read_err = nil;
        NSString *source = [NSString stringWithContentsOfFile:full
                                                     encoding:NSUTF8StringEncoding
                                                        error:&read_err];
        if (!source) {
            fprintf(stderr, "chonk: failed to read shader %s: %s\n", use_path,
                    read_err.localizedDescription.UTF8String ?: "?");
            return NULL;
        }

        id<MTLLibrary> lib = chonk_compile_source(ctx->device,
                                                  source.UTF8String);
        if (!lib) return NULL;

        chonk_metal_lib *out = (chonk_metal_lib *)calloc(1, sizeof(*out));
        if (!out) return NULL;
        out->lib = lib;
        return out;
    }
}

void chonk_metal_lib_close(chonk_metal_lib *lib) {
    if (!lib) return;
    @autoreleasepool {
        lib->lib = nil; /* ARC release before free */
        free(lib);
    }
}

chonk_metal_kernel *chonk_metal_kernel_new(chonk_metal_ctx       *ctx,
                                           const chonk_metal_lib *lib,
                                           const char *fn_name) {
    if (!ctx || !lib || !fn_name) return NULL;
    @autoreleasepool {
        NSString *fn = [NSString stringWithUTF8String:fn_name];
        id<MTLFunction> function = [lib->lib newFunctionWithName:fn];
        if (!function) {
            fprintf(stderr, "chonk: kernel function '%s' not found\n", fn_name);
            return NULL;
        }
        NSError *err = nil;
        id<MTLComputePipelineState> pso =
            [ctx->device newComputePipelineStateWithFunction:function
                                                       error:&err];
        if (!pso) {
            fprintf(stderr, "chonk: PSO creation failed for '%s': %s\n",
                    fn_name, err.localizedDescription.UTF8String ?: "?");
            return NULL;
        }
        chonk_metal_kernel *out =
            (chonk_metal_kernel *)calloc(1, sizeof(*out));
        if (!out) return NULL;
        out->pso = pso;
        return out;
    }
}

void chonk_metal_kernel_close(chonk_metal_kernel *kern) {
    if (!kern) return;
    @autoreleasepool {
        kern->pso = nil; /* ARC release before free */
        free(kern);
    }
}

/* ------------------------------------------------------------------ */
/* Synchronous dispatch                                                */
/* ------------------------------------------------------------------ */

bool chonk_metal_dispatch_sync(chonk_metal_ctx           *ctx,
                               chonk_metal_kernel        *kern,
                               const chonk_metal_buf_arg_t *bufs,
                               size_t                     n_bufs,
                               const void                *bytes_arg,
                               size_t                     bytes_len,
                               uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                               uint32_t tg_x, uint32_t tg_y, uint32_t tg_z,
                               double *out_gpu_ms) {
    if (!ctx || !kern || !kern->pso) return false;
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
        if (!cmd) return false;
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) return false;

        [enc setComputePipelineState:kern->pso];
        for (size_t i = 0; i < n_bufs; i++) {
            if (!bufs[i].buf || !bufs[i].buf->buf) {
                fprintf(stderr, "chonk: dispatch arg %zu has no buffer\n", i);
                [enc endEncoding];
                return false;
            }
            [enc setBuffer:bufs[i].buf->buf
                    offset:bufs[i].offset
                   atIndex:i];
        }
        if (bytes_arg && bytes_len > 0) {
            [enc setBytes:bytes_arg length:bytes_len atIndex:n_bufs];
        }

        MTLSize grid = MTLSizeMake(grid_x, grid_y, grid_z);
        MTLSize tg   = MTLSizeMake(tg_x, tg_y, tg_z);
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        [enc endEncoding];

        [cmd commit];
        [cmd waitUntilCompleted];

        if (cmd.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "chonk: command buffer failed: %s\n",
                    cmd.error.localizedDescription.UTF8String ?: "unknown");
            return false;
        }
        if (out_gpu_ms) {
            *out_gpu_ms = (cmd.GPUEndTime - cmd.GPUStartTime) * 1000.0;
        }
        return true;
    }
}

/* ------------------------------------------------------------------ */
/* Batched command-buffer encoding (concurrent + barriers + async)     */
/* ------------------------------------------------------------------ */

struct chonk_metal_cmd {
    id<MTLCommandBuffer>         cb;
    id<MTLComputeCommandEncoder> enc;
    chonk_metal_buffer          *ind_buf;
    uint32_t                    *ind_cursor;
    uint32_t                     ind_cap;
    bool                         concurrent;
    bool                         committed;
    bool                         error;
};

chonk_metal_cmd *chonk_metal_cmd_begin(chonk_metal_ctx *ctx, bool concurrent) {
    if (!ctx || !ctx->queue) return NULL;
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (!cb) return NULL;
        MTLDispatchType dtype = concurrent ? MTLDispatchTypeConcurrent
                                           : MTLDispatchTypeSerial;
        id<MTLComputeCommandEncoder> enc =
            [cb computeCommandEncoderWithDispatchType:dtype];
        if (!enc) return NULL;
        chonk_metal_cmd *out = (chonk_metal_cmd *)calloc(1, sizeof(*out));
        if (!out) {
            [enc endEncoding];
            return NULL;
        }
        out->cb = cb;
        out->enc = enc;
        out->concurrent = concurrent;
        return out;
    }
}

bool chonk_metal_cmd_dispatch(chonk_metal_cmd           *cmd,
                              chonk_metal_kernel        *kern,
                              const chonk_metal_buf_arg_t *bufs,
                              size_t                     n_bufs,
                              const void                *bytes_arg,
                              size_t                     bytes_len,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t tg_x,   uint32_t tg_y,   uint32_t tg_z) {
    if (!cmd || !cmd->enc || !kern || !kern->pso || cmd->committed) return false;
    [cmd->enc setComputePipelineState:kern->pso];
    for (size_t i = 0; i < n_bufs; i++) {
        if (!bufs[i].buf || !bufs[i].buf->buf) {
            fprintf(stderr, "chonk: cmd_dispatch arg %zu has no buffer\n", i);
            cmd->error = true;
            return false;
        }
        [cmd->enc setBuffer:bufs[i].buf->buf offset:bufs[i].offset atIndex:i];
    }
    if (bytes_arg && bytes_len > 0) {
        [cmd->enc setBytes:bytes_arg length:bytes_len atIndex:n_bufs];
    }
    if (cmd->ind_buf && cmd->ind_cursor) {
        uint32_t idx = *cmd->ind_cursor;
        if (idx >= cmd->ind_cap) {
            fprintf(stderr, "chonk: indirect dispatch table overflow (%u >= %u)\n",
                    idx, cmd->ind_cap);
            cmd->error = true;
            return false;
        }
        uint32_t *ip = (uint32_t *)cmd->ind_buf->buf.contents;
        ip[idx * 3u + 0u] = grid_x;
        ip[idx * 3u + 1u] = grid_y;
        ip[idx * 3u + 2u] = grid_z;
        *cmd->ind_cursor = idx + 1u;
        [cmd->enc dispatchThreadgroupsWithIndirectBuffer:cmd->ind_buf->buf
                                    indirectBufferOffset:(NSUInteger)idx * 12u
                                   threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
    } else {
        [cmd->enc dispatchThreadgroups:MTLSizeMake(grid_x, grid_y, grid_z)
                 threadsPerThreadgroup:MTLSizeMake(tg_x, tg_y, tg_z)];
    }
    return true;
}

void chonk_metal_cmd_barrier(chonk_metal_cmd *cmd) {
    if (!cmd || !cmd->enc || cmd->committed || !cmd->concurrent) return;
    [cmd->enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void chonk_metal_cmd_set_indirect(chonk_metal_cmd    *cmd,
                                  chonk_metal_buffer *ind_buf,
                                  uint32_t           *cursor,
                                  uint32_t            max_entries) {
    if (!cmd) return;
    cmd->ind_buf    = ind_buf;
    cmd->ind_cursor = cursor;
    cmd->ind_cap    = max_entries;
}

bool chonk_metal_cmd_commit_async(chonk_metal_cmd *cmd) {
    if (!cmd || !cmd->cb || cmd->committed || cmd->error) return false;
    @autoreleasepool {
        if (cmd->enc) {
            [cmd->enc endEncoding];
            cmd->enc = nil;
        }
        [cmd->cb commit];
        cmd->committed = true;
        return true;
    }
}

bool chonk_metal_cmd_wait(chonk_metal_cmd *cmd, double *out_gpu_ms) {
    if (!cmd || !cmd->cb || !cmd->committed) return false;
    @autoreleasepool {
        [cmd->cb waitUntilCompleted];
        if (cmd->cb.status != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "chonk: batched command buffer failed: %s\n",
                    cmd->cb.error.localizedDescription.UTF8String ?: "unknown");
            return false;
        }
        if (out_gpu_ms) {
            *out_gpu_ms = (cmd->cb.GPUEndTime - cmd->cb.GPUStartTime) * 1000.0;
        }
        return true;
    }
}

bool chonk_metal_cmd_commit_sync(chonk_metal_cmd *cmd, double *out_gpu_ms) {
    if (!chonk_metal_cmd_commit_async(cmd)) return false;
    return chonk_metal_cmd_wait(cmd, out_gpu_ms);
}

void chonk_metal_cmd_free(chonk_metal_cmd *cmd) {
    if (!cmd) return;
    @autoreleasepool {
        if (cmd->enc) {
            [cmd->enc endEncoding];
            cmd->enc = nil;
        }
        cmd->cb = nil;
        free(cmd);
    }
}