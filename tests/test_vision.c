/*
 * test_vision.c — Tier-1 unit tests for chonk_vision (< 32 MiB RAM, 0 GPU weights):
 *   1. Lazy zero-GPU-RAM invariant at create + unload.
 *   2. URI security policy (allows data:image/<fmt>;base64, rejects file://, http://, https://).
 *   3. Hardened Base64 decoder (valid, whitespace, padding, invalid rejection).
 *   4. ImageIO PNG decode + Pixtral 28-multiple resize + CLIP mean/std normalization.
 */
#include "chonk_vision.h"
#include "chonk_types.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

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

/* --- Synthetic mmproj GGUF + BMP helpers for Tier-1 Metal vision test --- */
static void wr_u32_le(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64_le(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_str_le(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    wr_u64_le(f, l);
    fwrite(s, 1, (size_t)l, f);
}
static uint16_t f32_to_bf16(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, 4);
    return (uint16_t)(bits >> 16);
}

typedef struct {
    const char *name;
    uint32_t    ndims;
    uint64_t    ne[4];
    uint32_t    type;
    size_t      nbytes;
    uint64_t    off;
} synth_tinfo_t;

static void write_synth_mmproj(const char *path, bool bad_dtype) {
    const uint32_t D = 128u, FF = 256u, PD = 128u;
    synth_tinfo_t ts[16] = {
        { "v.patch_embd.weight",     4, { 14, 14, 3, D },   CHONK_TYPE_F32,  0, 0 },
        { "v.pre_ln.weight",         1, { D, 1, 1, 1 },     CHONK_TYPE_F32,  0, 0 },
        { "mm.input_norm.weight",    1, { D, 1, 1, 1 },     CHONK_TYPE_F32,  0, 0 },
        { "mm.patch_merger.weight",  2, { D * 4u, D, 1, 1 },CHONK_TYPE_F32,  0, 0 },
        { "mm.1.weight",             2, { D, PD, 1, 1 },    bad_dtype ? CHONK_TYPE_F16 : CHONK_TYPE_BF16, 0, 0 },
        { "mm.2.weight",             2, { PD, PD, 1, 1 },   CHONK_TYPE_BF16, 0, 0 },
        { "v.token_embd.img_break",  1, { PD, 1, 1, 1 },    CHONK_TYPE_F32,  0, 0 },
        { "v.blk.0.ln1.weight",      1, { D, 1, 1, 1 },     CHONK_TYPE_F32,  0, 0 },
        { "v.blk.0.ln2.weight",      1, { D, 1, 1, 1 },     CHONK_TYPE_F32,  0, 0 },
        { "v.blk.0.attn_q.weight",   2, { D, D, 1, 1 },     CHONK_TYPE_BF16, 0, 0 },
        { "v.blk.0.attn_k.weight",   2, { D, D, 1, 1 },     CHONK_TYPE_BF16, 0, 0 },
        { "v.blk.0.attn_v.weight",   2, { D, D, 1, 1 },     CHONK_TYPE_BF16, 0, 0 },
        { "v.blk.0.attn_out.weight", 2, { D, D, 1, 1 },     CHONK_TYPE_BF16, 0, 0 },
        { "v.blk.0.ffn_gate.weight", 2, { D, FF, 1, 1 },    CHONK_TYPE_BF16, 0, 0 },
        { "v.blk.0.ffn_up.weight",   2, { D, FF, 1, 1 },    CHONK_TYPE_BF16, 0, 0 },
        { "v.blk.0.ffn_down.weight", 2, { FF, D, 1, 1 },    CHONK_TYPE_BF16, 0, 0 },
    };
    const size_t nt = sizeof(ts) / sizeof(ts[0]);
    uint64_t off = 0;
    for (size_t i = 0; i < nt; i++) {
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < ts[i].ndims; d++) nelem *= ts[i].ne[d];
        size_t esz = (ts[i].type == CHONK_TYPE_F32) ? 4u : 2u;
        ts[i].nbytes = (size_t)nelem * esz;
        ts[i].off = off;
        off = (off + ts[i].nbytes + 31u) & ~(uint64_t)31u;
    }

    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    wr_u32_le(f, 0x46554747u); /* GGUF */
    wr_u32_le(f, 3u);
    wr_u64_le(f, nt);
    wr_u64_le(f, 0u); /* n_kv */
    for (size_t i = 0; i < nt; i++) {
        wr_str_le(f, ts[i].name);
        wr_u32_le(f, ts[i].ndims);
        for (uint32_t d = 0; d < ts[i].ndims; d++) wr_u64_le(f, ts[i].ne[d]);
        wr_u32_le(f, ts[i].type);
        wr_u64_le(f, ts[i].off);
    }
    long cur = ftell(f);
    long data_start = (cur + 31L) & ~31L;
    for (long p = cur; p < data_start; p++) fputc(0, f);

    uint8_t *payload = (uint8_t *)calloc(1, (size_t)off);
    assert(payload != NULL);
    for (size_t i = 0; i < nt; i++) {
        uint8_t *dst = payload + ts[i].off;
        if (strcmp(ts[i].name, "v.token_embd.img_break") == 0) {
            float *fp = (float *)dst;
            for (uint32_t j = 0; j < PD; j++) fp[j] = 0.25f * (float)(j + 1u);
        } else if (ts[i].type == CHONK_TYPE_F32) {
            float *fp = (float *)dst;
            size_t n = ts[i].nbytes / 4u;
            bool is_norm = (ts[i].ndims == 1);
            for (size_t j = 0; j < n; j++) {
                fp[j] = is_norm ? 1.0f : (0.01f * (float)(((int)(j % 7) - 3)));
            }
        } else {
            uint16_t *bp = (uint16_t *)dst;
            size_t n = ts[i].nbytes / 2u;
            for (size_t j = 0; j < n; j++) {
                bp[j] = f32_to_bf16(0.02f * (float)(((int)(j % 5) - 2)));
            }
        }
    }
    assert(fwrite(payload, 1, (size_t)off, f) == (size_t)off);
    free(payload);
    fclose(f);
}

static uint8_t *make_rgb_bmp(uint32_t w, uint32_t h, size_t *out_len) {
    uint32_t row_stride = (w * 3u + 3u) & ~3u;
    uint32_t pix_bytes = row_stride * h;
    uint32_t total = 54u + pix_bytes;
    uint8_t *b = (uint8_t *)calloc(1, total);
    assert(b != NULL);
    b[0] = 'B'; b[1] = 'M';
    memcpy(b + 2, &total, 4);
    uint32_t off = 54u, hdr = 40u;
    memcpy(b + 10, &off, 4);
    memcpy(b + 14, &hdr, 4);
    memcpy(b + 18, &w, 4);
    memcpy(b + 22, &h, 4);
    uint16_t planes = 1u, bpp = 24u;
    memcpy(b + 26, &planes, 2);
    memcpy(b + 28, &bpp, 2);
    memcpy(b + 34, &pix_bytes, 4);
    for (uint32_t y = 0; y < h; y++) {
        uint8_t *row = b + 54u + (size_t)y * row_stride;
        for (uint32_t x = 0; x < w; x++) {
            row[x * 3u + 0u] = (uint8_t)((x * 4u) & 0xFFu);
            row[x * 3u + 1u] = (uint8_t)((y * 4u) & 0xFFu);
            row[x * 3u + 2u] = 180u;
        }
    }
    *out_len = total;
    return b;
}

static void test_synthetic_mmproj_metal(void) {
    char p_good[] = "/tmp/chonk_test_vis_good_XXXXXX";
    int fd = mkstemp(p_good);
    assert(fd >= 0);
    close(fd);
    write_synth_mmproj(p_good, false);

    chonk_vision_t *v = chonk_vision_create(p_good, "shaders/chonk_vision.metal", true);
    assert(v != NULL && !chonk_vision_is_loaded(v) && chonk_vision_gpu_bytes(v) == 0u);

    /* Remote http:// is allowed by policy when allow_remote_urls=true, but encode_uri
     * intentionally refuses remote HTTP fetch in C core. */
    float *embds = NULL;
    uint32_t n_tok = 0, dim = 0;
    assert(chonk_vision_encode_uri(v, "http://example.com/a.png", &embds, &n_tok, &dim) != 0);

    /* 1x1 PNG -> 28x28 -> nx=2, ny=2 -> px=1, py=1 -> n_tok=1, dim=128 */
    char uri[512];
    snprintf(uri, sizeof(uri), "data:image/png;base64,%s", kTinyPngB64);
    int rc = chonk_vision_encode_uri(v, uri, &embds, &n_tok, &dim);
    assert(rc == 0);
    assert(chonk_vision_is_loaded(v));
    assert(chonk_vision_gpu_bytes(v) > 100000u && chonk_vision_gpu_bytes(v) < 8u * 1024u * 1024u);
    assert(n_tok == 1u && dim == 128u && embds != NULL);
    for (uint32_t i = 0; i < n_tok * dim; i++) assert(isfinite(embds[i]));
    free(embds);

    /* 56x56 BMP -> nx=4, ny=4 -> px=2, py=2 -> N_m=4 + 1 IMG_BREAK = 5 tokens! */
    size_t bmp_len = 0;
    uint8_t *bmp = make_rgb_bmp(56u, 56u, &bmp_len);
    embds = NULL; n_tok = 0; dim = 0;
    assert(chonk_vision_encode_bytes(v, bmp, bmp_len, &embds, &n_tok, &dim) == 0);
    assert(n_tok == 5u && dim == 128u && embds != NULL);
    for (uint32_t i = 0; i < n_tok * dim; i++) assert(isfinite(embds[i]));
    /* Row 2 must be exact [IMG_BREAK] sentinel copied from v.token_embd.img_break! */
    for (uint32_t j = 0; j < dim; j++) {
        assert(embds[2u * dim + j] == 0.25f * (float)(j + 1u));
    }
    free(embds);
    chonk_vision_unload(v);
    assert(!chonk_vision_is_loaded(v) && chonk_vision_gpu_bytes(v) == 0u);
    chonk_vision_destroy(v);
    unlink(p_good);

    /* Wrong tensor dtype (F16 instead of BF16) must fail cleanly via vis_check_tensor_type. */
    char p_bad[] = "/tmp/chonk_test_vis_bad_XXXXXX";
    fd = mkstemp(p_bad);
    assert(fd >= 0);
    close(fd);
    write_synth_mmproj(p_bad, true);
    chonk_vision_t *vbad = chonk_vision_create(p_bad, "shaders/chonk_vision.metal", false);
    assert(vbad != NULL);
    assert(chonk_vision_encode_bytes(vbad, bmp, bmp_len, &embds, &n_tok, &dim) != 0);
    assert(!chonk_vision_is_loaded(vbad));
    chonk_vision_destroy(vbad);
    unlink(p_bad);
    free(bmp);
}

int main(int argc, char **argv) {
    test_lazy_zero_ram();
    test_uri_security();
    test_base64();
    test_imageio_preprocess();
    test_synthetic_mmproj_metal();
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
