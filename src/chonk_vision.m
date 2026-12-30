/*
 * chonk_vision.m — Lazy Pixtral 30-layer ViT encoder in Objective-C ARC + Metal 4
 * + ImageIO/CoreGraphics.
 */
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>

#include "chonk_vision.h"
#include "chonk_gguf.h"

#include <fcntl.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* Pixtral NemoChonk-Nano constants (matches mmproj-BF16.gguf) */
#define VIS_IMAGE_MAX   1540u
#define VIS_PATCH_SIZE  14u
#define VIS_MERGE_SIZE  2u
#define VIS_ALIGN_PX    (VIS_PATCH_SIZE * VIS_MERGE_SIZE) /* 28 */
#define VIS_D           2048u
#define VIS_FF          6144u
#define VIS_LAYERS      30u
#define VIS_HEADS       16u
#define VIS_HEAD_DIM    128u
#define VIS_PROJ_DIM    3072u
#define VIS_RMS_EPS     1e-5f
#define VIS_ROPE_THETA  10000.0f
#define VIS_MAX_IMG_BYTES (32u * 1024u * 1024u)
#define VIS_MAX_PIXELS    64000000ULL
#define VIS_MAX_DIM       16384ULL

static const float kClipMean[3] = { 0.48145467f, 0.45782751f, 0.40821072f };
static const float kClipStd[3]  = { 0.26862955f, 0.26130259f, 0.27577710f };

typedef struct vis_args_norm   { uint32_t N, D; float eps; uint32_t _p; } vis_args_norm_t;
typedef struct vis_args_linear { uint32_t N, I, O, _p; } vis_args_linear_t;
typedef struct vis_args_rope   { uint32_t N, n_heads, head_dim, nx; float freq_base, freq_scale_odd; uint32_t _p0, _p1; } vis_args_rope_t;
typedef struct vis_args_mha    { uint32_t N, n_heads, head_dim; float scale; } vis_args_mha_t;
typedef struct vis_args_elem   { uint32_t count, _p0, _p1, _p2; } vis_args_elem_t;
typedef struct vis_args_unfold { uint32_t nx, ny, D, _p; } vis_args_unfold_t;

_Static_assert(sizeof(vis_args_norm_t)   == 16, "vis_args_norm_t");
_Static_assert(sizeof(vis_args_linear_t) == 16, "vis_args_linear_t");
_Static_assert(sizeof(vis_args_rope_t)   == 32, "vis_args_rope_t");
_Static_assert(sizeof(vis_args_mha_t)    == 16, "vis_args_mha_t");
_Static_assert(sizeof(vis_args_elem_t)   == 16, "vis_args_elem_t");
_Static_assert(sizeof(vis_args_unfold_t) == 16, "vis_args_unfold_t");

typedef struct vis_layer_off {
    size_t ln1, ln2;
    size_t q, k, v, o;
    size_t gate, up, down;
} vis_layer_off_t;

struct chonk_vision {
    char  *mmproj_path;
    char  *shader_path;
    bool   allow_remote_urls;
    bool   loaded;
    size_t gpu_bytes;
    uint32_t dim;
    uint32_t ff_dim;
    uint32_t n_layers;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t proj_dim;

    /* Dedicated Metal objects (allocated lazily on first encode). */
    id<MTLDevice>               device;
    id<MTLCommandQueue>         queue;
    id<MTLLibrary>              lib;
    id<MTLComputePipelineState> pso_rms_norm;
    id<MTLComputePipelineState> pso_linear_bf16;
    id<MTLComputePipelineState> pso_linear_bf16_bf16;
    id<MTLComputePipelineState> pso_linear_f32;
    id<MTLComputePipelineState> pso_rope_2d;
    id<MTLComputePipelineState> pso_mha;
    id<MTLComputePipelineState> pso_add;
    id<MTLComputePipelineState> pso_silu_mul;
    id<MTLComputePipelineState> pso_gelu;
    id<MTLComputePipelineState> pso_unfold;

    /* Single contiguous GPU buffer holding all mmproj weights. */
    id<MTLBuffer>   weights_buf;
    size_t          off_patch_embd;   /* [2048, 3, 14, 14] F32 (also read on CPU) */
    size_t          off_pre_ln;       /* [2048] F32 */
    size_t          off_mm_input_norm;/* [2048] F32 */
    size_t          off_mm_merger;    /* [2048, 8192] F32 */
    size_t          off_mm_1;         /* [3072, 2048] BF16 */
    size_t          off_mm_2;         /* [3072, 3072] BF16 */
    size_t          off_img_break;    /* [3072] F32 */
    vis_layer_off_t blk[VIS_LAYERS];
};

/* ------------------------------------------------------------------ */
/* Base64 & URI Security                                               */
/* ------------------------------------------------------------------ */

static int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

int chonk_vision_decode_base64(const char *b64, size_t b64_len,
                               uint8_t **out_bytes, size_t *out_len) {
    if (!b64 || !out_bytes || !out_len) return -1;
    *out_bytes = NULL;
    *out_len = 0;

    size_t max_out = (b64_len / 4u + 1u) * 3u;
    if (max_out > VIS_MAX_IMG_BYTES) return -1;
    uint8_t *buf = (uint8_t *)malloc(max_out ? max_out : 1u);
    if (!buf) return -1;

    uint32_t acc = 0;
    int bits = 0;
    size_t out_n = 0;
    bool saw_pad = false;

    for (size_t i = 0; i < b64_len; i++) {
        unsigned char c = (unsigned char)b64[i];
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') { saw_pad = true; continue; }
        if (saw_pad) { free(buf); return -1; }
        int v = b64_val(c);
        if (v < 0) { free(buf); return -1; }
        acc = (acc << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            if (out_n >= VIS_MAX_IMG_BYTES) { free(buf); return -1; }
            buf[out_n++] = (uint8_t)((acc >> bits) & 0xFFu);
        }
    }

    *out_bytes = buf;
    *out_len = out_n;
    return 0;
}

bool chonk_vision_uri_allowed(const chonk_vision_t *v, const char *uri) {
    if (!uri || !uri[0]) return false;
    /* NEVER allow file:// local filesystem reads (SSRF / path traversal). */
    if (strncasecmp(uri, "file:", 5) == 0) return false;
    /* Always allow safe data:image/<type>;base64,... URIs. */
    if (strncasecmp(uri, "data:image/", 11) == 0) {
        const char *comma = strchr(uri, ',');
        if (!comma) return false;
        /* Require ;base64 before comma */
        const char *b64 = strstr(uri, ";base64");
        if (!b64 || b64 > comma) return false;
        return true;
    }
    /* Reject remote URLs unless explicitly opted in. */
    if (v && v->allow_remote_urls) {
        if (strncasecmp(uri, "https://", 8) == 0 ||
            strncasecmp(uri, "http://", 7) == 0) {
            return true;
        }
    }
    return false;
}

/* ------------------------------------------------------------------ */
/* ImageIO Decode + Pixtral Aspect-Preserving Resize + CLIP Normalize  */
/* ------------------------------------------------------------------ */

static void pixtral_target_size(uint32_t w, uint32_t h,
                                uint32_t *out_w, uint32_t *out_h) {
    if (w == 0) w = VIS_ALIGN_PX;
    if (h == 0) h = VIS_ALIGN_PX;

    double max_dim = (double)(w > h ? w : h);
    double scale = 1.0;
    if (max_dim > (double)VIS_IMAGE_MAX) {
        scale = (double)VIS_IMAGE_MAX / max_dim;
    }
    uint32_t rw = (uint32_t)llround((double)w * scale);
    uint32_t rh = (uint32_t)llround((double)h * scale);

    /* Snap to nearest multiple of 28 (patch_size * spatial_merge_size), clamped [28, 1540]. */
    rw = ((rw + VIS_ALIGN_PX / 2u) / VIS_ALIGN_PX) * VIS_ALIGN_PX;
    rh = ((rh + VIS_ALIGN_PX / 2u) / VIS_ALIGN_PX) * VIS_ALIGN_PX;
    if (rw < VIS_ALIGN_PX) rw = VIS_ALIGN_PX;
    if (rh < VIS_ALIGN_PX) rh = VIS_ALIGN_PX;
    if (rw > VIS_IMAGE_MAX) rw = VIS_IMAGE_MAX;
    if (rh > VIS_IMAGE_MAX) rh = VIS_IMAGE_MAX;
    *out_w = rw;
    *out_h = rh;
}

static bool vis_dimensions_allowed(uint64_t w, uint64_t h) {
    return w != 0 && h != 0 && w <= VIS_MAX_DIM && h <= VIS_MAX_DIM &&
           w * h <= VIS_MAX_PIXELS;
}

int chonk_vision_preprocess_bytes(const uint8_t *img_bytes, size_t len,
                                  float **out_chw,
                                  uint32_t *out_w, uint32_t *out_h) {
    if (!img_bytes || len == 0 || len > VIS_MAX_IMG_BYTES ||
        !out_chw || !out_w || !out_h) {
        return -1;
    }
    *out_chw = NULL;
    *out_w = 0;
    *out_h = 0;

    @autoreleasepool {
        CFDataRef cfdata = CFDataCreateWithBytesNoCopy(kCFAllocatorDefault,
                                                       img_bytes, (CFIndex)len,
                                                       kCFAllocatorNull);
        if (!cfdata) return -1;

        CGImageSourceRef src = CGImageSourceCreateWithData(cfdata, NULL);
        CFRelease(cfdata);
        if (!src) return -1;

        CFDictionaryRef props = CGImageSourceCopyPropertiesAtIndex(src, 0, NULL);
        if (!props) {
            CFRelease(src);
            return -1;
        }
        CFNumberRef width_number = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelWidth);
        CFNumberRef height_number = (CFNumberRef)CFDictionaryGetValue(props, kCGImagePropertyPixelHeight);
        int64_t encoded_w = 0, encoded_h = 0;
        bool have_dimensions = width_number && height_number &&
            CFNumberGetValue(width_number, kCFNumberSInt64Type, &encoded_w) &&
            CFNumberGetValue(height_number, kCFNumberSInt64Type, &encoded_h);
        CFRelease(props);
        if (!have_dimensions || encoded_w <= 0 || encoded_h <= 0 ||
            !vis_dimensions_allowed((uint64_t)encoded_w, (uint64_t)encoded_h)) {
            CFRelease(src);
            return -1;
        }

        /* Reject oversized images from their headers before rasterizing them. */
        CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, NULL);
        CFRelease(src);
        if (!img) return -1;

        size_t decoded_w = CGImageGetWidth(img);
        size_t decoded_h = CGImageGetHeight(img);
        if (!vis_dimensions_allowed((uint64_t)decoded_w, (uint64_t)decoded_h)) {
            CGImageRelease(img);
            return -1;
        }
        uint32_t orig_w = (uint32_t)decoded_w;
        uint32_t orig_h = (uint32_t)decoded_h;
        uint32_t tw = 0, th = 0;
        pixtral_target_size(orig_w, orig_h, &tw, &th);

        size_t rgba_bytes = (size_t)tw * th * 4u;
        uint8_t *rgba = (uint8_t *)calloc(1, rgba_bytes);
        if (!rgba) {
            CGImageRelease(img);
            return -1;
        }

        CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef cg = CGBitmapContextCreate(
            rgba, tw, th, 8, (size_t)tw * 4u, cs,
            (CGBitmapInfo)(kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big));
        CGColorSpaceRelease(cs);
        if (!cg) {
            free(rgba);
            CGImageRelease(img);
            return -1;
        }
        /* Fill white background for transparent PNGs, high-quality bicubic-like interp. */
        CGContextSetRGBFillColor(cg, 1.0, 1.0, 1.0, 1.0);
        CGContextFillRect(cg, CGRectMake(0, 0, tw, th));
        CGContextSetInterpolationQuality(cg, kCGInterpolationHigh);
        CGContextDrawImage(cg, CGRectMake(0, 0, tw, th), img);
        CGContextRelease(cg);
        CGImageRelease(img);

        size_t hw = (size_t)tw * th;
        float *chw = (float *)malloc(3u * hw * sizeof(float));
        if (!chw) {
            free(rgba);
            return -1;
        }

        const float inv255 = 1.0f / 255.0f;
        for (size_t i = 0; i < hw; i++) {
            float r = (float)rgba[i * 4u + 0u] * inv255;
            float g = (float)rgba[i * 4u + 1u] * inv255;
            float b = (float)rgba[i * 4u + 2u] * inv255;
            chw[0u * hw + i] = (r - kClipMean[0]) / kClipStd[0];
            chw[1u * hw + i] = (g - kClipMean[1]) / kClipStd[1];
            chw[2u * hw + i] = (b - kClipMean[2]) / kClipStd[2];
        }
        free(rgba);

        *out_chw = chw;
        *out_w = tw;
        *out_h = th;
        return 0;
    }
}

/* ------------------------------------------------------------------ */
/* Lifecycle & Lazy Metal Loader                                       */
/* ------------------------------------------------------------------ */

static char *find_vision_shader(void) {
    char candidates[6][PATH_MAX];
    size_t n_candidates = 0;
    const char *shader_dir = getenv("CHONK_SHADER_DIR");
    if (shader_dir && shader_dir[0] &&
        snprintf(candidates[n_candidates], sizeof(candidates[n_candidates]),
                 "%s/chonk_vision.metal", shader_dir) < (int)sizeof(candidates[n_candidates])) {
        n_candidates++;
    }

    char exe_path[PATH_MAX];
    uint32_t exe_path_size = (uint32_t)sizeof(exe_path);
    if (_NSGetExecutablePath(exe_path, &exe_path_size) == 0) {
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
                const char *rels[3] = {
                    "%s/../shaders/chonk_vision.metal",
                    "%s/../../shaders/chonk_vision.metal",
                    "%s/shaders/chonk_vision.metal"
                };
                for (int r = 0; r < 3 && n_candidates < 6; r++) {
                    if (snprintf(candidates[n_candidates], sizeof(candidates[n_candidates]),
                                 rels[r], exe_dir) < (int)sizeof(candidates[n_candidates])) {
                        n_candidates++;
                    }
                }
            }
        }
        free(resolved);
    }

    if (n_candidates < 6 &&
        snprintf(candidates[n_candidates], sizeof(candidates[n_candidates]),
                 "shaders/chonk_vision.metal") < (int)sizeof(candidates[n_candidates])) {
        n_candidates++;
    }

    for (size_t i = 0; i < n_candidates; i++) {
        if (access(candidates[i], R_OK) == 0) return strdup(candidates[i]);
    }
    fprintf(stderr, "chonk_vision: shader not found; searched paths:\n");
    for (size_t i = 0; i < n_candidates; i++) {
        fprintf(stderr, "  %s\n", candidates[i]);
    }
    return NULL;
}

chonk_vision_t *chonk_vision_create(const char *mmproj_path,
                                    const char *shader_path,
                                    bool        allow_remote_urls) {
    chonk_vision_t *v = (chonk_vision_t *)calloc(1, sizeof(*v));
    if (!v) return NULL;
    if (mmproj_path && mmproj_path[0]) {
        v->mmproj_path = strdup(mmproj_path);
        if (!v->mmproj_path) { free(v); return NULL; }
    }
    char *resolved_shader = NULL;
    const char *sp = shader_path;
    if (!sp || !sp[0]) {
        if (v->mmproj_path) {
            resolved_shader = find_vision_shader();
        }
        sp = resolved_shader ? resolved_shader : "shaders/chonk_vision.metal";
    }
    v->shader_path = strdup(sp);
    free(resolved_shader);
    if (!v->shader_path) { free(v->mmproj_path); free(v); return NULL; }
    v->allow_remote_urls = allow_remote_urls;
    v->loaded = false;
    v->gpu_bytes = 0;
    return v;
}

static void vis_destroy_metal(chonk_vision_t *v) {
    if (!v) return;
    @autoreleasepool {
        v->pso_rms_norm = nil;
        v->pso_linear_bf16 = nil;
        v->pso_linear_bf16_bf16 = nil;
        v->pso_linear_f32 = nil;
        v->pso_rope_2d = nil;
        v->pso_mha = nil;
        v->pso_add = nil;
        v->pso_silu_mul = nil;
        v->pso_gelu = nil;
        v->pso_unfold = nil;
        v->lib = nil;
        v->queue = nil;
        v->device = nil;
    }
}

void chonk_vision_unload(chonk_vision_t *v) {
    if (!v) return;
    @autoreleasepool {
        /* Release the 3.2 GiB weights buffer (0 MiB idle GPU weight RAM) while
         * keeping the compiled Metal 4 library & PSOs cached (~1 MiB) so future
         * photo reloads skip runtime shader compilation. */
        v->weights_buf = nil;
    }
    v->loaded = false;
    v->gpu_bytes = 0;
}

void chonk_vision_destroy(chonk_vision_t *v) {
    if (!v) return;
    chonk_vision_unload(v);
    vis_destroy_metal(v);
    free(v->mmproj_path);
    free(v->shader_path);
    free(v);
}

bool chonk_vision_is_loaded(const chonk_vision_t *v) {
    return v ? v->loaded : false;
}

size_t chonk_vision_gpu_bytes(const chonk_vision_t *v) {
    return v ? v->gpu_bytes : 0u;
}

static int pread_exact(int fd, void *dst, size_t len, uint64_t off) {
    uint8_t *p = (uint8_t *)dst;
    size_t got = 0;
    while (got < len) {
        ssize_t r = pread(fd, p + got, len - got, (off_t)(off + got));
        if (r <= 0) return -1;
        got += (size_t)r;
    }
    return 0;
}

static size_t align256(size_t x) { return (x + 255u) & ~(size_t)255u; }

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name) {
    NSString *ns = [NSString stringWithUTF8String:name];
    id<MTLFunction> fn = [lib newFunctionWithName:ns];
    if (!fn) {
        fprintf(stderr, "chonk_vision: missing kernel '%s'\n", name);
        return nil;
    }
    NSError *err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "chonk_vision: PSO '%s' failed: %s\n", name,
                err ? [[err localizedDescription] UTF8String] : "unknown");
    }
    return pso;
}

static const char *vis_type_name(uint32_t type) {
    switch (type) {
        case CHONK_TYPE_F32: return "F32";
        case CHONK_TYPE_F16: return "F16";
        case 2: return "Q4_0";
        case CHONK_TYPE_Q8_0: return "Q8_0";
        case CHONK_TYPE_BF16: return "BF16";
        case CHONK_TYPE_MXFP4: return "MXFP4";
        default: return "unknown";
    }
}

static bool vis_check_tensor_type(const char *name, const chonk_tensor_t *t, uint32_t expected) {
    if (t->type == expected) return true;
    fprintf(stderr, "chonk_vision: tensor %s has dtype %s; expected %s\n",
            name, vis_type_name(t->type), vis_type_name(expected));
    return false;
}

typedef struct vis_load_job {
    size_t   dst_off;
    uint64_t file_off;
    size_t   nbytes;
} vis_load_job_t;

typedef struct vis_load_ctx {
    int                    fd;
    uint8_t               *base;
    const vis_load_job_t  *jobs;
    uint32_t               n_jobs;
    _Atomic uint32_t       next;
    _Atomic int            failed;
} vis_load_ctx_t;

static void *vis_load_worker(void *arg) {
    vis_load_ctx_t *ctx = (vis_load_ctx_t *)arg;
    for (;;) {
        if (atomic_load_explicit(&ctx->failed, memory_order_relaxed) != 0) break;
        uint32_t idx = atomic_fetch_add_explicit(&ctx->next, 1u, memory_order_relaxed);
        if (idx >= ctx->n_jobs) break;
        const vis_load_job_t *j = &ctx->jobs[idx];
        if (pread_exact(ctx->fd, ctx->base + j->dst_off, j->nbytes, j->file_off) != 0) {
            atomic_store_explicit(&ctx->failed, 1, memory_order_relaxed);
            break;
        }
    }
    return NULL;
}

static double vis_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static int vis_ensure_metal_ready(chonk_vision_t *v) {
    if (v->device && v->queue && v->lib &&
        v->pso_rms_norm && v->pso_linear_bf16 && v->pso_linear_bf16_bf16 &&
        v->pso_linear_f32 && v->pso_rope_2d && v->pso_mha && v->pso_add &&
        v->pso_silu_mul && v->pso_gelu && v->pso_unfold) {
        return 0;
    }

    v->device = MTLCreateSystemDefaultDevice();
    if (!v->device) return -1;
    v->queue = [v->device newCommandQueue];
    if (!v->queue) { vis_destroy_metal(v); return -1; }

    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:v->shader_path]
                                              encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        fprintf(stderr, "chonk_vision: failed to read %s\n", v->shader_path);
        vis_destroy_metal(v);
        return -1;
    }
    MTLCompileOptions *opts = [MTLCompileOptions new];
    opts.languageVersion = (MTLLanguageVersion)(4u << 16);
    v->lib = [v->device newLibraryWithSource:src options:opts error:&err];
    if (!v->lib) {
        fprintf(stderr, "chonk_vision: shader compile failed: %s\n",
                err ? [[err localizedDescription] UTF8String] : "unknown");
        vis_destroy_metal(v);
        return -1;
    }

    v->pso_rms_norm         = make_pso(v->device, v->lib, "vis_rms_norm_f32");
    v->pso_linear_bf16      = make_pso(v->device, v->lib, "vis_linear_bf16");
    v->pso_linear_bf16_bf16 = make_pso(v->device, v->lib, "vis_linear_bf16_bf16");
    v->pso_linear_f32       = make_pso(v->device, v->lib, "vis_linear_f32");
    v->pso_rope_2d          = make_pso(v->device, v->lib, "vis_rope_2d_bf16");
    v->pso_mha              = make_pso(v->device, v->lib, "vis_mha_bf16");
    v->pso_add              = make_pso(v->device, v->lib, "vis_add_f32");
    v->pso_silu_mul         = make_pso(v->device, v->lib, "vis_silu_mul_f32");
    v->pso_gelu             = make_pso(v->device, v->lib, "vis_gelu_f32");
    v->pso_unfold           = make_pso(v->device, v->lib, "vis_patch_merge_unfold");
    if (!v->pso_rms_norm || !v->pso_linear_bf16 || !v->pso_linear_bf16_bf16 ||
        !v->pso_linear_f32 || !v->pso_rope_2d || !v->pso_mha || !v->pso_add ||
        !v->pso_silu_mul || !v->pso_gelu || !v->pso_unfold) {
        vis_destroy_metal(v);
        return -1;
    }
    return 0;
}

static int vis_ensure_loaded(chonk_vision_t *v) {
    if (!v || !v->mmproj_path) return -1;
    if (v->loaded) return 0;

    @autoreleasepool {
        double t0 = vis_now_ms();
        chonk_gguf_t *g = NULL;
        if (chonk_gguf_open(v->mmproj_path, &g) != 0) {
            fprintf(stderr, "chonk_vision: gguf open failed: %s\n", chonk_gguf_last_error());
            return -1;
        }

        /* Collect required tensors and compute contiguous buffer layout. */
        typedef struct {
            const char *name;
            const chonk_tensor_t *t;
            size_t *dst_off;
            uint32_t expected_type;
        } req_t;
        req_t fixed[] = {
            { "v.patch_embd.weight",     NULL, &v->off_patch_embd, CHONK_TYPE_F32 },
            { "v.pre_ln.weight",         NULL, &v->off_pre_ln, CHONK_TYPE_F32 },
            { "mm.input_norm.weight",    NULL, &v->off_mm_input_norm, CHONK_TYPE_F32 },
            { "mm.patch_merger.weight",  NULL, &v->off_mm_merger, CHONK_TYPE_F32 },
            { "mm.1.weight",             NULL, &v->off_mm_1, CHONK_TYPE_BF16 },
            { "mm.2.weight",             NULL, &v->off_mm_2, CHONK_TYPE_BF16 },
            { "v.token_embd.img_break",  NULL, &v->off_img_break, CHONK_TYPE_F32 },
        };
        const size_t n_fixed = sizeof(fixed) / sizeof(fixed[0]);

        size_t total = 0;
        for (size_t i = 0; i < n_fixed; i++) {
            fixed[i].t = chonk_gguf_find_tensor(g, fixed[i].name);
            if (!fixed[i].t) {
                fprintf(stderr, "chonk_vision: missing tensor %s\n", fixed[i].name);
                chonk_gguf_free(g);
                return -1;
            }
            if (!vis_check_tensor_type(fixed[i].name, fixed[i].t, fixed[i].expected_type)) {
                chonk_gguf_free(g);
                return -1;
            }
            *fixed[i].dst_off = total;
            total = align256(total + (size_t)fixed[i].t->nbytes);
        }

        const chonk_tensor_t *blk_t[VIS_LAYERS][9];
        static const char *blk_names[9] = {
            "v.blk.%u.ln1.weight", "v.blk.%u.ln2.weight",
            "v.blk.%u.attn_q.weight", "v.blk.%u.attn_k.weight",
            "v.blk.%u.attn_v.weight", "v.blk.%u.attn_out.weight",
            "v.blk.%u.ffn_gate.weight", "v.blk.%u.ffn_up.weight",
            "v.blk.%u.ffn_down.weight"
        };
        uint32_t n_layers = 0u;
        for (uint32_t l = 0; l < VIS_LAYERS; l++) {
            char probe[64];
            snprintf(probe, sizeof(probe), blk_names[0], l);
            if (!chonk_gguf_find_tensor(g, probe)) break;
            n_layers = l + 1u;
        }
        if (n_layers == 0u) {
            fprintf(stderr, "chonk_vision: missing tensor v.blk.0.ln1.weight\n");
            chonk_gguf_free(g);
            return -1;
        }
        for (uint32_t l = 0; l < n_layers; l++) {
            size_t *offs[9] = {
                &v->blk[l].ln1, &v->blk[l].ln2,
                &v->blk[l].q, &v->blk[l].k, &v->blk[l].v, &v->blk[l].o,
                &v->blk[l].gate, &v->blk[l].up, &v->blk[l].down
            };
            for (int k = 0; k < 9; k++) {
                char tname[64];
                snprintf(tname, sizeof(tname), blk_names[k], l);
                blk_t[l][k] = chonk_gguf_find_tensor(g, tname);
                if (!blk_t[l][k]) {
                    fprintf(stderr, "chonk_vision: missing tensor %s\n", tname);
                    chonk_gguf_free(g);
                    return -1;
                }
                uint32_t expected_type = (k < 2) ? CHONK_TYPE_F32 : CHONK_TYPE_BF16;
                if (!vis_check_tensor_type(tname, blk_t[l][k], expected_type)) {
                    chonk_gguf_free(g);
                    return -1;
                }
                *offs[k] = total;
                total = align256(total + (size_t)blk_t[l][k]->nbytes);
            }
        }

        uint32_t dim = (uint32_t)fixed[1].t->ne[0];
        uint32_t proj_dim = (uint32_t)fixed[6].t->ne[0];
        uint32_t ff_dim = (uint32_t)blk_t[0][6]->ne[1];
        if (dim == 0u || (dim % VIS_HEAD_DIM) != 0u ||
            ff_dim == 0u || (ff_dim % 4u) != 0u ||
            proj_dim == 0u || (proj_dim % 4u) != 0u) {
            fprintf(stderr, "chonk_vision: unsupported tensor dims D=%u FF=%u PROJ=%u\n",
                    dim, ff_dim, proj_dim);
            chonk_gguf_free(g);
            return -1;
        }
        v->dim = dim;
        v->ff_dim = ff_dim;
        v->n_layers = n_layers;
        v->head_dim = VIS_HEAD_DIM;
        v->n_heads = dim / VIS_HEAD_DIM;
        v->proj_dim = proj_dim;

        /* Initialize (or reuse cached) dedicated Metal device, queue, and shaders. */
        bool cached_pso = (v->lib != nil && v->pso_mha != nil);
        if (vis_ensure_metal_ready(v) != 0) {
            chonk_gguf_free(g);
            return -1;
        }

        v->weights_buf = [v->device newBufferWithLength:total options:MTLResourceStorageModeShared];
        if (!v->weights_buf) {
            fprintf(stderr, "chonk_vision: failed to allocate %zu bytes GPU buffer\n", total);
            chonk_gguf_free(g);
            chonk_vision_unload(v);
            return -1;
        }

        int fd = open(v->mmproj_path, O_RDONLY);
        if (fd < 0) {
            chonk_gguf_free(g);
            chonk_vision_unload(v);
            return -1;
        }
        fcntl(fd, F_NOCACHE, 1);

        vis_load_job_t jobs[7u + VIS_LAYERS * 9u];
        uint32_t n_jobs = 0u;
        for (size_t i = 0; i < n_fixed; i++) {
            jobs[n_jobs].dst_off  = *fixed[i].dst_off;
            jobs[n_jobs].file_off = fixed[i].t->file_offset;
            jobs[n_jobs].nbytes   = (size_t)fixed[i].t->nbytes;
            n_jobs++;
        }
        for (uint32_t l = 0; l < v->n_layers; l++) {
            size_t offs[9] = {
                v->blk[l].ln1, v->blk[l].ln2,
                v->blk[l].q, v->blk[l].k, v->blk[l].v, v->blk[l].o,
                v->blk[l].gate, v->blk[l].up, v->blk[l].down
            };
            for (int k = 0; k < 9; k++) {
                jobs[n_jobs].dst_off  = offs[k];
                jobs[n_jobs].file_off = blk_t[l][k]->file_offset;
                jobs[n_jobs].nbytes   = (size_t)blk_t[l][k]->nbytes;
                n_jobs++;
            }
        }

        uint8_t *base = (uint8_t *)[v->weights_buf contents];
        vis_load_ctx_t lctx = {
            .fd     = fd,
            .base   = base,
            .jobs   = jobs,
            .n_jobs = n_jobs,
            .next   = 0u,
            .failed = 0,
        };
        /* Saturate NVMe / Thunderbolt queue depth on real mmproj (3.2 GiB)
         * via 8 lock-free pread workers; run inline on tiny synthetic files. */
        if (total >= (4u * 1024u * 1024u) && n_jobs >= 8u) {
            enum { VIS_LOAD_THREADS = 8 };
            pthread_t th[VIS_LOAD_THREADS];
            int spawned = 0;
            for (int i = 0; i < VIS_LOAD_THREADS; i++) {
                if (pthread_create(&th[i], NULL, vis_load_worker, &lctx) == 0) {
                    spawned++;
                } else {
                    break;
                }
            }
            if (spawned == 0) {
                (void)vis_load_worker(&lctx);
            } else {
                for (int i = 0; i < spawned; i++) pthread_join(th[i], NULL);
            }
        } else {
            (void)vis_load_worker(&lctx);
        }
        bool ok = (atomic_load_explicit(&lctx.failed, memory_order_relaxed) == 0);
        close(fd);
        chonk_gguf_free(g);
        if (!ok) {
            fprintf(stderr, "chonk_vision: failed reading mmproj weights\n");
            chonk_vision_unload(v);
            return -1;
        }

        v->gpu_bytes = total;
        v->loaded = true;
        fprintf(stderr, "chonk_vision: lazy-loaded Pixtral ViT (%.1f MiB GPU in %.0f ms, cached_pso=%d)\n",
                (double)total / (1024.0 * 1024.0), vis_now_ms() - t0, cached_pso ? 1 : 0);
        return 0;
    }
}

/* ------------------------------------------------------------------ */
/* Forward Pass: Pixtral 30-layer ViT -> [n_tokens, 3072] FP32         */
/* ------------------------------------------------------------------ */

static void enc_rms(id<MTLComputeCommandEncoder> enc, chonk_vision_t *v,
                    id<MTLBuffer> x, id<MTLBuffer> w, size_t w_off,
                    id<MTLBuffer> y, uint32_t N, uint32_t D) {
    vis_args_norm_t a = { N, D, VIS_RMS_EPS, 0 };
    [enc setComputePipelineState:v->pso_rms_norm];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:w_off atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

static void enc_linear(id<MTLComputeCommandEncoder> enc, chonk_vision_t *v,
                       bool is_f32, id<MTLBuffer> x, id<MTLBuffer> w, size_t w_off,
                       id<MTLBuffer> y, uint32_t N, uint32_t I, uint32_t O) {
    vis_args_linear_t a = { N, I, O, 0 };
    [enc setComputePipelineState:(is_f32 ? v->pso_linear_f32 : v->pso_linear_bf16)];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:w_off atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    uint32_t gx = is_f32 ? ((O + 31u) / 32u) : ((O + 127u) / 128u);
    uint32_t gy = (N + 63u) / 64u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

static void enc_linear_bf16(id<MTLComputeCommandEncoder> enc, chonk_vision_t *v,
                            id<MTLBuffer> x, id<MTLBuffer> w, size_t w_off,
                            id<MTLBuffer> y, uint32_t N, uint32_t I, uint32_t O) {
    vis_args_linear_t a = { N, I, O, 0 };
    [enc setComputePipelineState:v->pso_linear_bf16_bf16];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:w offset:w_off atIndex:1];
    [enc setBuffer:y offset:0 atIndex:2];
    [enc setBytes:&a length:sizeof(a) atIndex:3];
    uint32_t gx = (O + 127u) / 128u;
    uint32_t gy = (N + 63u) / 64u;
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
}

int chonk_vision_encode_bytes(chonk_vision_t *v,
                              const uint8_t  *img_bytes,
                              size_t          len,
                              float         **out_embds,
                              uint32_t       *out_n_tokens,
                              uint32_t       *out_dim) {
    if (!v || !img_bytes || !out_embds || !out_n_tokens || !out_dim) return -1;
    *out_embds = NULL;
    *out_n_tokens = 0;
    *out_dim = 0;

    float *chw = NULL;
    uint32_t w = 0, h = 0;
    if (chonk_vision_preprocess_bytes(img_bytes, len, &chw, &w, &h) != 0) return -1;

    if (vis_ensure_loaded(v) != 0) {
        free(chw);
        return -1;
    }

    @autoreleasepool {
        const uint32_t nx = w / VIS_PATCH_SIZE;
        const uint32_t ny = h / VIS_PATCH_SIZE;
        const uint32_t N  = nx * ny;
        const uint32_t px = nx / VIS_MERGE_SIZE;
        const uint32_t py = ny / VIS_MERGE_SIZE;
        const uint32_t N_m = px * py;

        const uint32_t D = v->dim ? v->dim : VIS_D;
        const uint32_t FF = v->ff_dim ? v->ff_dim : VIS_FF;
        const uint32_t NL = v->n_layers ? v->n_layers : VIS_LAYERS;
        const uint32_t NH = v->n_heads ? v->n_heads : VIS_HEADS;
        const uint32_t HD = v->head_dim ? v->head_dim : VIS_HEAD_DIM;
        const uint32_t PD = v->proj_dim ? v->proj_dim : VIS_PROJ_DIM;

        /* Scratch GPU buffers (scoped to this encode call -> freed immediately after!). */
        id<MTLBuffer> buf_x    = [v->device newBufferWithLength:(size_t)N * D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_norm = [v->device newBufferWithLength:(size_t)N * D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_q    = [v->device newBufferWithLength:(size_t)N * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_k    = [v->device newBufferWithLength:(size_t)N * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_v    = [v->device newBufferWithLength:(size_t)N * D * sizeof(uint16_t) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_att  = [v->device newBufferWithLength:(size_t)N * D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_gate = [v->device newBufferWithLength:(size_t)N * FF * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_up   = [v->device newBufferWithLength:(size_t)N * FF * sizeof(float) options:MTLResourceStorageModeShared];
        /* Patch extraction input: [N, 3*14*14=588] F32 (588 % 4 == 0). */
        const uint32_t P_IN = 3u * VIS_PATCH_SIZE * VIS_PATCH_SIZE; /* 588, divisible by 4! */
        id<MTLBuffer> buf_pin  = [v->device newBufferWithLength:(size_t)N * P_IN * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_unf  = [v->device newBufferWithLength:(size_t)N_m * (D * 4u) * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_mrg  = [v->device newBufferWithLength:(size_t)N_m * D * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_p1   = [v->device newBufferWithLength:(size_t)N_m * PD * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_p2   = [v->device newBufferWithLength:(size_t)N_m * PD * sizeof(float) options:MTLResourceStorageModeShared];

        if (!buf_x || !buf_norm || !buf_q || !buf_k || !buf_v || !buf_att ||
            !buf_gate || !buf_up || !buf_pin || !buf_unf || !buf_mrg || !buf_p1 || !buf_p2) {
            free(chw);
            return -1;
        }

        /* Pack patches [N, 3, 14, 14] into buf_pin so v.patch_embd.weight [D, 588] F32
         * runs directly through vis_linear_f32 on GPU! */
        float *pin = (float *)[buf_pin contents];
        const size_t hw = (size_t)w * h;
        for (uint32_t iy = 0; iy < ny; iy++) {
            for (uint32_t ix = 0; ix < nx; ix++) {
                float *dst = pin + (size_t)(iy * nx + ix) * P_IN;
                for (uint32_t c = 0; c < 3u; c++) {
                    const float *ch = chw + (size_t)c * hw;
                    for (uint32_t ky = 0; ky < VIS_PATCH_SIZE; ky++) {
                        uint32_t y = iy * VIS_PATCH_SIZE + ky;
                        memcpy(dst + c * (VIS_PATCH_SIZE * VIS_PATCH_SIZE) + ky * VIS_PATCH_SIZE,
                               ch + (size_t)y * w + ix * VIS_PATCH_SIZE,
                               VIS_PATCH_SIZE * sizeof(float));
                    }
                }
            }
        }
        free(chw);

        id<MTLCommandBuffer> cb = [v->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        /* 1. Patch embedding linear [N, 588] -> [N, D] + pre_ln */
        enc_linear(enc, v, true, buf_pin, v->weights_buf, v->off_patch_embd,
                   buf_norm, N, P_IN, D);
        enc_rms(enc, v, buf_norm, v->weights_buf, v->off_pre_ln, buf_x, N, D);

        /* 2. Pixtral Transformer blocks */
        const float freq_scale_odd = powf(VIS_ROPE_THETA, -2.0f / (float)HD);
        const uint32_t rope_pairs = NH * (HD / 2u);
        const vis_args_rope_t a_rope = {
            N, NH, HD, nx, VIS_ROPE_THETA, freq_scale_odd, 0, 0
        };
        const vis_args_mha_t a_mha = {
            N, NH, HD, 1.0f / sqrtf((float)HD)
        };
        const vis_args_elem_t a_add = { N * D, 0, 0, 0 };
        const vis_args_elem_t a_silu = { N * FF, 0, 0, 0 };

        for (uint32_t l = 0; l < NL; l++) {
            enc_rms(enc, v, buf_x, v->weights_buf, v->blk[l].ln1, buf_norm, N, D);
            enc_linear_bf16(enc, v, buf_norm, v->weights_buf, v->blk[l].q, buf_q, N, D, D);
            enc_linear_bf16(enc, v, buf_norm, v->weights_buf, v->blk[l].k, buf_k, N, D, D);
            enc_linear_bf16(enc, v, buf_norm, v->weights_buf, v->blk[l].v, buf_v, N, D, D);

            /* 2D RoPE on Q and K */
            [enc setComputePipelineState:v->pso_rope_2d];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBytes:&a_rope length:sizeof(a_rope) atIndex:1];
            [enc dispatchThreads:MTLSizeMake(rope_pairs, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            [enc setBuffer:buf_k offset:0 atIndex:0];
            [enc dispatchThreads:MTLSizeMake(rope_pairs, N, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

            /* Bidirectional MHA (Metal 4 matmul2d FlashAttention: BM=64, BN=64, HD=128) */
            [enc setComputePipelineState:v->pso_mha];
            [enc setBuffer:buf_q offset:0 atIndex:0];
            [enc setBuffer:buf_k offset:0 atIndex:1];
            [enc setBuffer:buf_v offset:0 atIndex:2];
            [enc setBuffer:buf_att offset:0 atIndex:3];
            [enc setBytes:&a_mha length:sizeof(a_mha) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, NH, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            /* attn_out + residual */
            enc_linear(enc, v, false, buf_att, v->weights_buf, v->blk[l].o, buf_norm, N, D, D);
            [enc setComputePipelineState:v->pso_add];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:buf_norm offset:0 atIndex:1];
            [enc setBytes:&a_add length:sizeof(a_add) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            /* SwiGLU FFN + residual */
            enc_rms(enc, v, buf_x, v->weights_buf, v->blk[l].ln2, buf_norm, N, D);
            enc_linear(enc, v, false, buf_norm, v->weights_buf, v->blk[l].gate, buf_gate, N, D, FF);
            enc_linear(enc, v, false, buf_norm, v->weights_buf, v->blk[l].up,   buf_up,   N, D, FF);

            [enc setComputePipelineState:v->pso_silu_mul];
            [enc setBuffer:buf_gate offset:0 atIndex:0];
            [enc setBuffer:buf_up   offset:0 atIndex:1];
            [enc setBuffer:buf_gate offset:0 atIndex:2];
            [enc setBytes:&a_silu length:sizeof(a_silu) atIndex:3];
            [enc dispatchThreads:MTLSizeMake(N * FF, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            enc_linear(enc, v, false, buf_gate, v->weights_buf, v->blk[l].down, buf_norm, N, FF, D);
            [enc setComputePipelineState:v->pso_add];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:buf_norm offset:0 atIndex:1];
            [enc setBytes:&a_add length:sizeof(a_add) atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N * D, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        /* 3. mm.input_norm -> 2x2 patch merger unfold -> mm.patch_merger.weight [D, 4*D] F32 */
        enc_rms(enc, v, buf_x, v->weights_buf, v->off_mm_input_norm, buf_norm, N, D);

        vis_args_unfold_t a_unf = { nx, ny, D, 0 };
        [enc setComputePipelineState:v->pso_unfold];
        [enc setBuffer:buf_norm offset:0 atIndex:0];
        [enc setBuffer:buf_unf  offset:0 atIndex:1];
        [enc setBytes:&a_unf length:sizeof(a_unf) atIndex:2];
        [enc dispatchThreads:MTLSizeMake(D, N_m, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        enc_linear(enc, v, true, buf_unf, v->weights_buf, v->off_mm_merger,
                   buf_mrg, N_m, D * 4u, D);

        /* 4. Projector: mm.1 (BF16) -> GELU -> mm.2 (BF16) */
        enc_linear(enc, v, false, buf_mrg, v->weights_buf, v->off_mm_1,
                   buf_p1, N_m, D, PD);

        vis_args_elem_t a_gelu = { N_m * PD, 0, 0, 0 };
        [enc setComputePipelineState:v->pso_gelu];
        [enc setBuffer:buf_p1 offset:0 atIndex:0];
        [enc setBytes:&a_gelu length:sizeof(a_gelu) atIndex:1];
        [enc dispatchThreads:MTLSizeMake(N_m * PD, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        enc_linear(enc, v, false, buf_p1, v->weights_buf, v->off_mm_2,
                   buf_p2, N_m, PD, PD);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if ([cb status] != MTLCommandBufferStatusCompleted) {
            fprintf(stderr, "chonk_vision: Metal command buffer error\n");
            return -1;
        }

        /* 5. Insert [IMG_BREAK] token after each merged row 0 .. py-2. */
        const uint32_t n_out = N_m + (py > 0u ? (py - 1u) : 0u);
        float *out = (float *)malloc((size_t)n_out * PD * sizeof(float));
        if (!out) return -1;

        const float *p2 = (const float *)[buf_p2 contents];
        const float *img_break = (const float *)((const uint8_t *)[v->weights_buf contents] + v->off_img_break);
        uint32_t dst_row = 0;
        for (uint32_t r = 0; r < py; r++) {
            memcpy(out + (size_t)dst_row * PD,
                   p2 + (size_t)(r * px) * PD,
                   (size_t)px * PD * sizeof(float));
            dst_row += px;
            if (r + 1u < py) {
                memcpy(out + (size_t)dst_row * PD,
                       img_break,
                       PD * sizeof(float));
                dst_row += 1u;
            }
        }

        *out_embds = out;
        *out_n_tokens = n_out;
        *out_dim = PD;
        return 0;
    }
}

int chonk_vision_encode_uri(chonk_vision_t *v,
                            const char     *uri,
                            float         **out_embds,
                            uint32_t       *out_n_tokens,
                            uint32_t       *out_dim) {
    if (!v || !chonk_vision_uri_allowed(v, uri)) return -1;
    if (strncasecmp(uri, "data:image/", 11) != 0) {
        /* Remote HTTP fetch intentionally not enabled in core C engine. */
        return -1;
    }
    const char *comma = strchr(uri, ',');
    if (!comma) return -1;
    const char *b64 = comma + 1;
    uint8_t *bytes = NULL;
    size_t len = 0;
    if (chonk_vision_decode_base64(b64, strlen(b64), &bytes, &len) != 0) return -1;
    int rc = chonk_vision_encode_bytes(v, bytes, len, out_embds, out_n_tokens, out_dim);
    free(bytes);
    return rc;
}
