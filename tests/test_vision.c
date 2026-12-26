/*
 * test_vision.c — Tier-1 unit tests for chonk_vision (< 32 MiB RAM, 0 GPU weights):
 *   1. Lazy zero-GPU-RAM invariant at create + unload.
 *   2. URI security policy (allows data:image/<fmt>;base64, rejects file://, http://, https://).
 *   3. Hardened Base64 decoder (valid, whitespace, padding, invalid rejection).
 *   4. ImageIO PNG decode + Pixtral 28-multiple resize + CLIP mean/std normalization.
 */
#include "chonk_vision.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Minimal valid 1x1 red RGB PNG (69 bytes). */
static const char *kTinyPngB64 =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";

static void put_be32(uint8_t *dst, uint32_t value) {
    dst[0] = (uint8_t)(value >> 24);
    dst[1] = (uint8_t)(value >> 16);
    dst[2] = (uint8_t)(value >> 8);
    dst[3] = (uint8_t)value;
}

static uint32_t png_crc32(const uint8_t *bytes, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= bytes[i];
        for (int bit = 0; bit < 8; bit++) {
            crc = (crc >> 1) ^ (0xEDB88320u & (uint32_t)-(int32_t)(crc & 1u));
        }
    }
    return ~crc;
}

static size_t make_oversize_png_header(uint8_t png[33]) {
    static const uint8_t signature[8] = { 137, 'P', 'N', 'G', '\r', '\n', 26, '\n' };
    memset(png, 0, 33);
    memcpy(png, signature, sizeof(signature));
    put_be32(png + 8, 13);
    memcpy(png + 12, "IHDR", 4);
    put_be32(png + 16, 20000);
    put_be32(png + 20, 20000);
    png[24] = 8;  /* bit depth */
    png[25] = 2;  /* truecolor RGB */
    put_be32(png + 29, png_crc32(png + 12, 17));
    return 33;
}

static void test_lazy_zero_ram(void) {
    chonk_vision_t *v = chonk_vision_create("/nonexistent/mmproj.gguf", NULL, false);
    assert(v != NULL);
    assert(!chonk_vision_is_loaded(v));
    assert(chonk_vision_gpu_bytes(v) == 0u);
    chonk_vision_unload(v);
    assert(!chonk_vision_is_loaded(v));
    assert(chonk_vision_gpu_bytes(v) == 0u);
    chonk_vision_destroy(v);
}

static void test_uri_security(void) {
    chonk_vision_t *v_strict = chonk_vision_create(NULL, NULL, false);
    chonk_vision_t *v_remote = chonk_vision_create(NULL, NULL, true);

    assert(chonk_vision_uri_allowed(v_strict, "data:image/png;base64,AAAA"));
    assert(chonk_vision_uri_allowed(v_strict, "data:image/jpeg;base64,AAAA"));
    assert(chonk_vision_uri_allowed(v_strict, "DATA:IMAGE/WEBP;base64,AAAA"));

    /* Must reject non-base64 data URI, file://, http://, https://, empty */
    assert(!chonk_vision_uri_allowed(v_strict, "data:image/png,raw"));
    assert(!chonk_vision_uri_allowed(v_strict, "data:text/plain;base64,AAAA"));
    assert(!chonk_vision_uri_allowed(v_strict, "file:///etc/passwd"));
    assert(!chonk_vision_uri_allowed(v_strict, "FILE:///Users/me/secret.png"));
    assert(!chonk_vision_uri_allowed(v_strict, "http://127.0.0.1:8080/x.png"));
    assert(!chonk_vision_uri_allowed(v_strict, "https://example.com/x.png"));
    assert(!chonk_vision_uri_allowed(v_strict, ""));
    assert(!chonk_vision_uri_allowed(v_strict, NULL));

    /* Even with allow_remote_urls=true, file:// is ALWAYS rejected! */
    assert(!chonk_vision_uri_allowed(v_remote, "file:///etc/passwd"));
    assert(chonk_vision_uri_allowed(v_remote, "https://example.com/x.png"));

    chonk_vision_destroy(v_strict);
    chonk_vision_destroy(v_remote);
}

static void test_base64(void) {
    uint8_t *out = NULL;
    size_t len = 0;
    assert(chonk_vision_decode_base64("SGVsbG8gV29ybGQ=", 16, &out, &len) == 0);
    assert(len == 11 && memcmp(out, "Hello World", 11) == 0);
    free(out);

    /* Reject invalid base64 characters and post-padding garbage. */
    assert(chonk_vision_decode_base64("SGVs$G8=", 8, &out, &len) != 0);
    assert(chonk_vision_decode_base64("SGVs=G8=", 8, &out, &len) != 0);
}

static void test_imageio_preprocess(void) {
    uint8_t *png = NULL;
    size_t png_len = 0;
    assert(chonk_vision_decode_base64(kTinyPngB64, strlen(kTinyPngB64), &png, &png_len) == 0);
    assert(png_len > 20);

    float *chw = NULL;
    uint32_t w = 0, h = 0;
    assert(chonk_vision_preprocess_bytes(png, png_len, &chw, &w, &h) == 0);
    free(png);

    /* 1x1 must snap to minimum Pixtral multiple of 28x28. */
    assert(w == 28u && h == 28u);
    assert(chw != NULL);

    /* Pure red pixel (1,0,0) -> R=(1-0.48145)/0.26863≈+1.930, G≈-1.752, B≈-1.480 */
    size_t hw = (size_t)w * h;
    float r0 = chw[0 * hw];
    float g0 = chw[1 * hw];
    float b0 = chw[2 * hw];
    assert(fabsf(r0 - (1.0f - 0.48145467f) / 0.26862955f) < 0.05f);
    assert(fabsf(g0 - (0.0f - 0.45782751f) / 0.26130259f) < 0.05f);
    assert(fabsf(b0 - (0.0f - 0.40821072f) / 0.27577710f) < 0.05f);
    free(chw);

    /* Garbage bytes must fail cleanly without crashing. */
    const uint8_t junk[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    assert(chonk_vision_preprocess_bytes(junk, sizeof(junk), &chw, &w, &h) != 0);

    /* A valid IHDR claiming 400 MP is rejected from metadata before decode. */
    uint8_t huge_png[33];
    size_t huge_len = make_oversize_png_header(huge_png);
    chw = NULL;
    w = h = 0;
    assert(chonk_vision_preprocess_bytes(huge_png, huge_len, &chw, &w, &h) != 0);
    assert(chw == NULL && w == 0 && h == 0);
}

int main(int argc, char **argv) {
    test_lazy_zero_ram();
    test_uri_security();
    test_base64();
    test_imageio_preprocess();
    if (argc == 3 && strcmp(argv[1], "--mmproj") == 0) {
        chonk_vision_t *v = chonk_vision_create(argv[2], NULL, false);
        assert(v != NULL && !chonk_vision_is_loaded(v) && chonk_vision_gpu_bytes(v) == 0u);
        char uri[512];
        snprintf(uri, sizeof(uri), "data:image/png;base64,%s", kTinyPngB64);
        float *embds = NULL;
        uint32_t n_tok = 0, dim = 0;
        int rc = chonk_vision_encode_uri(v, uri, &embds, &n_tok, &dim);
        assert(rc == 0);
        assert(chonk_vision_is_loaded(v));
        assert(chonk_vision_gpu_bytes(v) > 3000000000ULL);
        /* 28x28 -> nx=2, ny=2 -> px=1, py=1 -> n_tok=1, dim=3072 */
        assert(n_tok == 1u && dim == 3072u);
        double l2 = 0.0;
        for (uint32_t i = 0; i < n_tok * dim; i++) {
            assert(isfinite(embds[i]));
            l2 += (double)embds[i] * (double)embds[i];
        }
        l2 = sqrt(l2);
        assert(l2 > 0.1 && l2 < 1e5);
        printf("test_vision --mmproj: PASS (n_tok=%u dim=%u l2=%.4f gpu=%.1f MiB)\n",
               n_tok, dim, l2, (double)chonk_vision_gpu_bytes(v) / (1024.0 * 1024.0));
        free(embds);
        chonk_vision_unload(v);
        assert(!chonk_vision_is_loaded(v) && chonk_vision_gpu_bytes(v) == 0u);
        chonk_vision_destroy(v);
        return 0;
    }
    printf("test_vision: PASS (lazy 0-RAM, URI security, base64, ImageIO+CLIP preprocess)\n");
    return 0;
}
