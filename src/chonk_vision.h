/*
 * chonk_vision.h — Lazy-loaded Pixtral 30-layer ViT multimodal vision encoder
 * for chonky-girl (NemoChonk-Nano mmproj-BF16.gguf).
 *
 * Design invariants:
 *   - 0 bytes GPU RAM at init (weights load lazily on first image request).
 *   - Dedicated MTLCommandQueue so vision encoding never blocks text decode.
 *   - chonk_vision_unload() releases all GPU weight buffers immediately (0 MiB idle).
 *   - Security: rejects file://, http://, https:// URIs by default; only
 *     data:image/<fmt>;base64,... is accepted unless allow_remote_urls=true
 *     (and file:// is ALWAYS rejected).
 */
#ifndef CHONK_VISION_H
#define CHONK_VISION_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct chonk_vision chonk_vision_t;

/* Create lazy vision encoder handle. Allocates ZERO GPU memory.
 * mmproj_path may be NULL (disables vision encoding; URI/base64 helpers still work).
 * shader_path defaults to "shaders/chonk_vision.metal" when NULL. */
chonk_vision_t *chonk_vision_create(const char *mmproj_path,
                                    const char *shader_path,
                                    bool        allow_remote_urls);

/* Destroy vision encoder (unloads GPU weights if loaded). NULL-safe. */
void chonk_vision_destroy(chonk_vision_t *v);

/* Explicitly release GPU weight buffers (drops GPU footprint back to 0 bytes). */
void chonk_vision_unload(chonk_vision_t *v);

/* Introspection (for /health and tests). */
bool   chonk_vision_is_loaded(const chonk_vision_t *v);
size_t chonk_vision_gpu_bytes(const chonk_vision_t *v);

/* URI policy check: accepts data:image/...;base64,... only (rejects file://
 * always; rejects http(s):// unless allow_remote_urls was set). */
bool chonk_vision_uri_allowed(const chonk_vision_t *v, const char *uri);

/* Hardened Base64 decoder (ignores ASCII whitespace, rejects invalid chars).
 * Caller frees *out_bytes. Returns 0 on success, -1 on error. */
int chonk_vision_decode_base64(const char *b64, size_t b64_len,
                               uint8_t **out_bytes, size_t *out_len);

/* Decode an image (PNG/JPEG/WebP/GIF) via ImageIO + resize to Pixtral multiples
 * of 28 (<= 1540) + CLIP mean/std normalize to planar CHW FP32 [3, H, W].
 * Exposed for Tier-1 unit testing without loading mmproj weights.
 * Caller frees *out_chw. Returns 0 on success, -1 on error. */
int chonk_vision_preprocess_bytes(const uint8_t *img_bytes, size_t len,
                                  float **out_chw,
                                  uint32_t *out_w, uint32_t *out_h);

/* Encode raw image bytes (PNG/JPEG/WebP) through the 30-layer Pixtral ViT.
 * Lazily loads mmproj-BF16.gguf on first call.
 * Allocates *out_embds of shape [*out_n_tokens, *out_dim] (dim=3072) FP32;
 * caller frees *out_embds. Returns 0 on success, -1 on error. */
int chonk_vision_encode_bytes(chonk_vision_t *v,
                              const uint8_t  *img_bytes,
                              size_t          len,
                              float         **out_embds,
                              uint32_t       *out_n_tokens,
                              uint32_t       *out_dim);

/* Encode a data:image/...;base64,... URI (enforces URI security policy).
 * Caller frees *out_embds. Returns 0 on success, -1 on error. */
int chonk_vision_encode_uri(chonk_vision_t *v,
                            const char     *uri,
                            float         **out_embds,
                            uint32_t       *out_n_tokens,
                            uint32_t       *out_dim);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_VISION_H */
