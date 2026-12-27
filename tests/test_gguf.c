/*
 * test_gguf.c — Tier 1 unit tests for the chonky-girl GGUF v3 loader and
 * MXFP4/Q8_0 dequantizers.
 *
 * Coverage:
 *   1. Exact fp16 -> fp32, E8M0 half-scale, Q8_0 and MXFP4 dequantization
 *      (edge exponents 0,1,2,127,128,254,255 and all 16 FP4 nibbles).
 *   2. Synthetic valid GGUF v3 creation + parse (/tmp/chonk_test_valid.gguf).
 *   3. Synthetic 2-split merge (/tmp/chonk_test_split1-*-of-00002.gguf).
 *   4. Three adversarial malformed GGUFs — huge array count, truncated
 *      tensor payload, unknown tensor type 99 — all must fail cleanly.
 *   5. Real NemoChonk header-only open, when the external drive is mounted.
 */

#define _POSIX_C_SOURCE 200809L

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "chonk_gguf.h"

/* ------------------------------------------------------------------ */
/* Tiny check framework                                                */
/* ------------------------------------------------------------------ */

static int g_checks;
static int g_failures;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        g_checks++;                                                                      \
        if (!(cond)) {                                                                   \
            g_failures++;                                                                \
            fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);            \
        }                                                                                \
    } while (0)

#define CHECK_EQ(a, b)                                                                   \
    do {                                                                                 \
        g_checks++;                                                                      \
        long long _a = (long long)(a), _b = (long long)(b);                              \
        if (_a != _b) {                                                                  \
            g_failures++;                                                                \
            fprintf(stderr, "  FAIL %s:%d: %s (%lld) != %s (%lld)\n",                    \
                    __FILE__, __LINE__, #a, _a, #b, _b);                                 \
        }                                                                                \
    } while (0)

/* Exact float compare with hex-float diagnostics (matches on identical
 * bit patterns, including overflow to +/-inf). */
#define CHECK_F(got, want)                                                               \
    do {                                                                                 \
        g_checks++;                                                                      \
        float _g = (got), _w = (want);                                                   \
        if (_g != _w) {                                                                  \
            g_failures++;                                                                \
            fprintf(stderr, "  FAIL %s:%d: %s (%a) != %s (%a)\n",                        \
                    __FILE__, __LINE__, #got, (double)_g, #want, (double)_w);            \
        }                                                                                \
    } while (0)

static void section(const char *name) {
    printf("[test] %s\n", name);
}

/* ------------------------------------------------------------------ */
/* Minimal GGUF writer for synthetic fixtures                          */
/* ------------------------------------------------------------------ */

typedef struct {
    FILE     *fp;
    uint64_t  pos;
} wfile_t;

static void w_fatal(void) {
    fprintf(stderr, "  FATAL: fixture write failed\n");
    exit(2);
}

static void w_raw(wfile_t *w, const void *buf, size_t n) {
    if (n > 0 && fwrite(buf, 1, n, w->fp) != n) w_fatal();
    w->pos += n;
}

static void w_u8(wfile_t *w, uint8_t v)   { w_raw(w, &v, 1); }

static void w_u16(wfile_t *w, uint16_t v) {
    uint8_t b[2] = { (uint8_t)v, (uint8_t)(v >> 8) };
    w_raw(w, b, 2);
}

static void w_u32(wfile_t *w, uint32_t v) {
    uint8_t b[4] = { (uint8_t)v, (uint8_t)(v >> 8), (uint8_t)(v >> 16), (uint8_t)(v >> 24) };
    w_raw(w, b, 4);
}

static void w_u64(wfile_t *w, uint64_t v) {
    uint8_t b[8];
    for (int i = 0; i < 8; i++) b[i] = (uint8_t)(v >> (i * 8));
    w_raw(w, b, 8);
}

static void w_f32(wfile_t *w, float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    w_u32(w, bits);
}

static void w_str(wfile_t *w, const char *s) {
    w_u64(w, (uint64_t)strlen(s));
    w_raw(w, s, strlen(s));
}

static void w_pad_to(wfile_t *w, uint64_t align) {
    uint64_t rem = w->pos % align;
    if (rem) {
        uint8_t z = 0;
        for (uint64_t i = align - rem; i > 0; i--) w_u8(w, z);
    }
}

/* GGUF v3 file preamble: magic, version, tensor_count, metadata_kv_count. */
static void w_preamble(wfile_t *w, uint64_t tensor_count, uint64_t kv_count) {
    w_u32(w, 0x46554747u); /* "GGUF" */
    w_u32(w, 3);           /* version */
    w_u64(w, tensor_count);
    w_u64(w, kv_count);
}

static void w_kv_begin(wfile_t *w, const char *name, uint32_t type) {
    w_str(w, name);
    w_u32(w, type);
}

static void w_kv_u32(wfile_t *w, const char *name, uint32_t v) {
    w_kv_begin(w, name, 4); /* UINT32 */
    w_u32(w, v);
}

static void w_kv_u16(wfile_t *w, const char *name, uint16_t v) {
    w_kv_begin(w, name, 2); /* UINT16 — matches llama.cpp split.no/split.count */
    w_u16(w, v);
}

static void w_kv_i32(wfile_t *w, const char *name, int32_t v) {
    w_kv_begin(w, name, 5); /* INT32 */
    w_u32(w, (uint32_t)v);
}

static void w_kv_f32(wfile_t *w, const char *name, float v) {
    w_kv_begin(w, name, 6); /* FLOAT32 */
    w_f32(w, v);
}

static void w_kv_bool(wfile_t *w, const char *name, int v) {
    w_kv_begin(w, name, 7); /* BOOL */
    w_u8(w, (uint8_t)v);
}

static void w_kv_array_i32(wfile_t *w, const char *name, const int32_t *vals, size_t n) {
    w_kv_begin(w, name, 9); /* ARRAY */
    w_u32(w, 5);            /* element type INT32 */
    w_u64(w, (uint64_t)n);
    for (size_t i = 0; i < n; i++) w_u32(w, (uint32_t)vals[i]);
}

static void w_kv_array_str(wfile_t *w, const char *name, const char **vals, size_t n) {
    w_kv_begin(w, name, 9); /* ARRAY */
    w_u32(w, 8);            /* element type STRING */
    w_u64(w, (uint64_t)n);
    for (size_t i = 0; i < n; i++) w_str(w, vals[i]);
}

static void w_tensor_begin(wfile_t *w, const char *name, uint32_t n_dims,
                           const uint64_t *dims, uint32_t type, uint64_t offset) {
    w_str(w, name);
    w_u32(w, n_dims);
    for (uint32_t i = 0; i < n_dims; i++) w_u64(w, dims[i]); /* this GGUF
        variant stores tensor dims as uint64 */
    w_u32(w, type);
    w_u64(w, offset);
}

static int w_finish(wfile_t *w) {
    if (ferror(w->fp)) {
        fclose(w->fp);
        return -1;
    }
    fclose(w->fp);
    return 0;
}

/* ------------------------------------------------------------------ */
/* 1. Dequantizer tests                                                */
/* ------------------------------------------------------------------ */

static void test_fp16_to_f32(void) {
    section("chonk_fp16_to_f32 exactness");
    CHECK_F(chonk_fp16_to_f32(0x0000), 0.0f);
    CHECK(signbit(chonk_fp16_to_f32(0x8000)) != 0); /* -0.0 */
    CHECK_F(chonk_fp16_to_f32(0x3C00), 1.0f);
    CHECK_F(chonk_fp16_to_f32(0x3800), 0.5f);
    CHECK_F(chonk_fp16_to_f32(0x4000), 2.0f);
    CHECK_F(chonk_fp16_to_f32(0xC000), -2.0f);
    CHECK_F(chonk_fp16_to_f32(0xBE00), -1.5f);
    CHECK_F(chonk_fp16_to_f32(0x4900), 10.0f);
    CHECK_F(chonk_fp16_to_f32(0x7BFF), 65504.0f);         /* max normal */
    CHECK_F(chonk_fp16_to_f32(0x0400), 6.103515625e-05f); /* 2^-14 min normal */
    CHECK_F(chonk_fp16_to_f32(0x0001), 5.9604644775390625e-08f); /* 2^-24 min subnormal */
    CHECK_F(chonk_fp16_to_f32(0x03FF), 6.0975551605224609e-05f); /* max subnormal */
    CHECK(isinf(chonk_fp16_to_f32(0x7C00)) && chonk_fp16_to_f32(0x7C00) > 0.0f);
    CHECK(isinf(chonk_fp16_to_f32(0xFC00)) && chonk_fp16_to_f32(0xFC00) < 0.0f);
    CHECK(isnan(chonk_fp16_to_f32(0x7C01)));
    CHECK(isnan(chonk_fp16_to_f32(0xFE00)));
}

static void test_e8m0_to_f32_half(void) {
    section("chonk_e8m0_to_f32_half edge exponents");
    const uint8_t edges[] = { 0, 1, 2, 127, 128, 254, 255 };
    for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); i++) {
        uint8_t e = edges[i];
        /* ggml_e8m0_to_fp32_half(e) == 0.5 * 2^(e-127) == 2^(e-128) */
        float expect = (float)ldexp(1.0, (int)e - 128);
        CHECK_F(chonk_e8m0_to_f32_half(e), expect);
    }
    /* Spot-check the documented subnormal / extreme edges. */
    CHECK_F(chonk_e8m0_to_f32_half(0), 2.9387358770557189e-39f);   /* 2^-128 */
    CHECK_F(chonk_e8m0_to_f32_half(1), 5.8774717541114378e-39f);   /* 2^-127 */
    CHECK_F(chonk_e8m0_to_f32_half(2), 1.1754943508222875e-38f);   /* 2^-126 */
    CHECK_F(chonk_e8m0_to_f32_half(127), 0.5f);
    CHECK_F(chonk_e8m0_to_f32_half(128), 1.0f);
    CHECK_F(chonk_e8m0_to_f32_half(254), 8.5070591730234616e+37f); /* 2^126 */
    CHECK_F(chonk_e8m0_to_f32_half(255), 1.7014118346046923e+38f); /* 2^127 */
}

static void test_dequant_q8_0(void) {
    section("Q8_0 dequant exactness");
    enum { NB = 3, N = NB * 32 };
    chonk_block_q8_0 blocks[NB];
    float out[N];
    float expect[N];

    /* Block scales: 1.0, 0.5, -2.0 (fp16 encodings). */
    const uint16_t scales[NB] = { 0x3C00, 0x3800, 0xC000 };
    const float ds[NB] = { 1.0f, 0.5f, -2.0f };

    for (int b = 0; b < NB; b++) {
        blocks[b].d = scales[b];
        for (int j = 0; j < 32; j++) {
            /* Cover extremes: -128, 127, 0, +/-1 and a ramp. */
            int v;
            switch (j % 5) {
                case 0:  v = -128; break;
                case 1:  v = 127;  break;
                case 2:  v = 0;    break;
                case 3:  v = j - 16; break;
                default: v = (j * 37) % 251 - 125; break;
            }
            blocks[b].qs[j] = (int8_t)v;
            expect[b * 32 + j] = (float)blocks[b].qs[j] * ds[b];
        }
    }

    chonk_dequant_q8_0(blocks, out, N);
    for (int i = 0; i < N; i++) {
        CHECK_F(out[i], expect[i]);
    }

    /* Same result when fed through a raw byte buffer (real file layout). */
    char raw[sizeof(blocks)];
    memcpy(raw, blocks, sizeof(blocks));
    float out2[N];
    chonk_dequant_q8_0(raw, out2, N);
    CHECK(memcmp(out, out2, sizeof(out)) == 0);
}

static void test_dequant_mxfp4(void) {
    section("MXFP4 dequant exactness (all nibbles, edge exponents)");
    static const int8_t kv[16] = { 0, 1, 2, 3, 4, 6, 8, 12,
                                   0, -1, -2, -3, -4, -6, -8, -12 };
    const uint8_t edges[] = { 0, 1, 2, 127, 128, 254, 255 };

    /* Every one of the 16 nibbles in both halves, at scale 1.0 (e = 128).
     * Low nibble = nib, high nibble = (nib + 8) & 0xF so the two halves
     * decode independently. */
    {
        chonk_block_mxfp4 blk;
        float out[32];
        for (int nib = 0; nib < 16; nib++) {
            blk.e = 128;
            memset(blk.qs, 0, sizeof(blk.qs));
            blk.qs[nib] = (uint8_t)(nib | (((nib + 8) & 0xF) << 4));
            chonk_dequant_mxfp4(&blk, out, 32);
            for (int j = 0; j < 32; j++) {
                if (j == nib) {
                    CHECK_F(out[j], (float)kv[nib]);               /* low nibble  */
                } else if (j == nib + 16) {
                    CHECK_F(out[j], (float)kv[(nib + 8) & 0xF]);   /* high nibble */
                } else {
                    CHECK_F(out[j], 0.0f);
                }
            }
        }
    }

    /* Every edge exponent x every nibble value, multi-block buffer. */
    enum { NB = (int)(sizeof(edges) / sizeof(edges[0])) * 16 };
    chonk_block_mxfp4 blocks[NB];
    float out[NB * 32];
    float expect[NB * 32];
    int bi = 0;
    for (size_t e = 0; e < sizeof(edges) / sizeof(edges[0]); e++) {
        float d = (float)ldexp(1.0, (int)edges[e] - 128);
        for (int nib = 0; nib < 16; nib++) {
            blocks[bi].e = edges[e];
            /* Fill all 16 bytes so both nibble halves vary. */
            for (int j = 0; j < 16; j++) {
                blocks[bi].qs[j] = (uint8_t)((nib + j * 5) & 0xFF);
            }
            for (int j = 0; j < 16; j++) {
                expect[bi * 32 + j]      = (float)kv[blocks[bi].qs[j] & 0x0F] * d;
                expect[bi * 32 + j + 16] = (float)kv[blocks[bi].qs[j] >> 4] * d;
            }
            bi++;
        }
    }
    CHECK_EQ(bi, NB);
    chonk_dequant_mxfp4(blocks, out, (size_t)NB * 32);
    for (int i = 0; i < NB * 32; i++) {
        /* Bit-exact compare (matches on identical inf from overflow too). */
        CHECK_F(out[i], expect[i]);
    }
}

/* ------------------------------------------------------------------ */
/* 2. Synthetic valid GGUF v3                                          */
/* ------------------------------------------------------------------ */

#define TMP_VALID "/tmp/chonk_test_valid.gguf"

static int write_valid_synthetic(const char *path, uint64_t *out_size) {
    /* Tensor payloads (contents irrelevant to the header parse). */
    enum { EMB_N = 16 * 8,      /* token_embd.weight  F32  */
           FFN_N = 8 * 16,      /* blk.0.ffn_up       Q8_0 */
           EXP_N = 8 * 16 * 4 }; /* blk.1...exps      MXFP4 */
    enum { EMB_B = EMB_N * 4, FFN_B = (FFN_N / 32) * 34, EXP_B = (EXP_N / 32) * 17 };

    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    wfile_t w = { fp, 0 };

    /* --- metadata: 34 KV pairs --- */
    const uint64_t n_kv = 34;
    w_preamble(&w, 3, n_kv);

    w_kv_u32(&w, "general.alignment", 32);
    w_kv_u32(&w, "nemochonk.block_count", 2);
    w_kv_u32(&w, "nemochonk.context_length", 128);
    w_kv_u32(&w, "nemochonk.embedding_length", 8);
    w_kv_u32(&w, "nemochonk.vocab_size", 16);
    w_kv_u32(&w, "nemochonk.attention.head_count", 2);
    {
        const int32_t hckv[2] = { 2, 2 };
        w_kv_array_i32(&w, "nemochonk.attention.head_count_kv", hckv, 2);
    }
    {
        const int32_t ffn[2] = { 16, 16 };
        w_kv_array_i32(&w, "nemochonk.feed_forward_length", ffn, 2);
    }
    {
        const int32_t effn[2] = { 0, 0 };
        w_kv_array_i32(&w, "nemochonk.expert_feed_forward_length", effn, 2);
    }
    w_kv_u32(&w, "nemochonk.expert_count", 4);
    w_kv_u32(&w, "nemochonk.expert_used_count", 2);
    w_kv_u32(&w, "nemochonk.expert_shared_count", 1);
    w_kv_u32(&w, "nemochonk.moe_latent_size", 8);
    w_kv_f32(&w, "nemochonk.expert_weights_scale", 2.0f);
    w_kv_bool(&w, "nemochonk.expert_weights_norm", 1);
    w_kv_u32(&w, "nemochonk.expert_gating_func", 2);
    w_kv_u32(&w, "nemochonk.attention.indexer.head_count", 2);
    w_kv_u32(&w, "nemochonk.attention.indexer.key_length", 64);
    w_kv_u32(&w, "nemochonk.attention.indexer.top_k", 8);
    w_kv_u32(&w, "nemochonk.ssm.conv_kernel", 4);
    w_kv_u32(&w, "nemochonk.ssm.group_count", 24);
    w_kv_u32(&w, "nemochonk.ssm.state_size", 128);
    w_kv_u32(&w, "nemochonk.ssm.time_step_rank", 24);
    w_kv_u32(&w, "nemochonk.ssm.inner_size", 1536);
    w_kv_u32(&w, "nemochonk.hyper_connection.count", 3);
    w_kv_u32(&w, "nemochonk.nextn_predict_layers", 1);
    w_kv_u32(&w, "nemochonk.attention.key_length", 64);
    w_kv_u32(&w, "nemochonk.attention.value_length", 64);
    w_kv_f32(&w, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    w_kv_f32(&w, "nemochonk.attention.layer_norm_epsilon", 1e-6f);
    w_kv_f32(&w, "general.sampling.temp", 0.7f);
    w_kv_f32(&w, "general.sampling.top_p", 0.9f);
    w_kv_f32(&w, "general.sampling.min_p", 0.05f);
    {
        const char *merges[2] = { "aa", "bb" };
        w_kv_array_str(&w, "tokenizer.ggml.merges", merges, 2);
    }

    /* --- tensor directory (offsets are relative to the data area) --- */
    {
        const uint64_t dims[2] = { 16, 8 };
        w_tensor_begin(&w, "token_embd.weight", 2, dims, CHONK_TYPE_F32, 0);
    }
    {
        const uint64_t dims[2] = { 8, 16 };
        w_tensor_begin(&w, "blk.0.ffn_up.weight", 2, dims, CHONK_TYPE_Q8_0, EMB_B);
    }
    {
        const uint64_t dims[3] = { 8, 16, 4 };
        w_tensor_begin(&w, "blk.1.ffn_down_exps.weight", 3, dims, CHONK_TYPE_MXFP4,
                       (uint64_t)EMB_B + FFN_B);
    }

    /* --- payloads at the 32-byte aligned data area --- */
    w_pad_to(&w, 32);
    for (int i = 0; i < EMB_B; i++) w_u8(&w, (uint8_t)0x11);
    for (int i = 0; i < FFN_B; i++) w_u8(&w, (uint8_t)0x22);
    for (int i = 0; i < EXP_B; i++) w_u8(&w, (uint8_t)0x33);

    if (out_size) *out_size = w.pos;
    return w_finish(&w);
}

static void test_gguf_valid_synthetic(void) {
    section("synthetic valid GGUF v3 round-trip");
    unlink(TMP_VALID);
    uint64_t fsize = 0;
    if (write_valid_synthetic(TMP_VALID, &fsize) < 0) {
        CHECK(!"write synthetic valid gguf");
        return;
    }

    chonk_gguf_t *g = NULL;
    int rc = chonk_gguf_open(TMP_VALID, &g);
    CHECK_EQ(rc, 0);
    if (rc != 0) {
        fprintf(stderr, "  error: %s\n", chonk_gguf_last_error());
        return;
    }

    CHECK_EQ(g->n_tensors, 3);
    CHECK_EQ(g->n_splits, 1);
    CHECK_EQ(g->split_file_sizes[0], (long long)fsize);

    const chonk_hparams_t *h = &g->hparams;
    CHECK_EQ(h->block_count, 2);
    CHECK_EQ(h->context_length, 128);
    CHECK_EQ(h->n_embd, 8);
    CHECK_EQ(h->vocab_size, 16);
    CHECK_EQ(h->n_head, 2);
    CHECK_EQ(h->head_count_kv[0], 2);
    CHECK_EQ(h->head_count_kv[1], 2);
    CHECK_EQ(h->key_length, 64);
    CHECK_EQ(h->value_length, 64);
    CHECK_EQ(h->ffn_length[0], 16);
    CHECK_EQ(h->ffn_length[1], 16);
    CHECK_EQ(h->exp_ffn_length[0], 0);
    CHECK_EQ(h->n_expert, 4);
    CHECK_EQ(h->n_expert_used, 2);
    CHECK_EQ(h->n_expert_shared, 1);
    CHECK_EQ(h->moe_latent_size, 8);
    CHECK_F(h->expert_weights_scale, 2.0f);
    CHECK_F(h->expert_weights_norm, 1.0f);
    CHECK_EQ(h->expert_gating_func, 2);
    CHECK_EQ(h->indexer_n_head, 2);
    CHECK_EQ(h->indexer_head_size, 64);
    CHECK_EQ(h->indexer_top_k, 8);
    CHECK_EQ(h->ssm_conv_kernel, 4);
    CHECK_EQ(h->ssm_group_count, 24);
    CHECK_EQ(h->ssm_state_size, 128);
    CHECK_EQ(h->ssm_time_step_rank, 24);
    CHECK_EQ(h->ssm_inner_size, 1536);
    CHECK_EQ(h->hc_count, 3);
    CHECK_F(h->rms_eps, 1e-5f);
    CHECK_F(h->norm_eps, 1e-6f);
    CHECK_EQ(h->nextn_predict_layers, 1);
    CHECK_F(h->sampling_temp, 0.7f);
    CHECK_F(h->sampling_top_p, 0.9f);
    CHECK_F(h->sampling_min_p, 0.05f);

    const chonk_tensor_t *t0 = chonk_gguf_find_tensor(g, "token_embd.weight");
    CHECK(t0 != NULL);
    if (t0) {
        CHECK_EQ(t0->type, CHONK_TYPE_F32);
        CHECK_EQ(t0->n_dims, 2);
        CHECK_EQ(t0->ne[0], 16);
        CHECK_EQ(t0->ne[1], 8);
        CHECK_EQ(t0->nbytes, 16 * 8 * 4);
        CHECK_EQ(t0->split_idx, 0);
        CHECK_EQ(t0->file_offset % 32, 0); /* data area is 32-aligned */
    }
    const chonk_tensor_t *t1 = chonk_gguf_find_tensor(g, "blk.0.ffn_up.weight");
    CHECK(t1 != NULL);
    if (t1) {
        CHECK_EQ(t1->type, CHONK_TYPE_Q8_0);
        CHECK_EQ(t1->nbytes, (8 * 16 / 32) * 34);
        CHECK_EQ(t1->file_offset, t0 ? t0->file_offset + 16 * 8 * 4 : 0);
    }
    const chonk_tensor_t *t2 = chonk_gguf_find_tensor(g, "blk.1.ffn_down_exps.weight");
    CHECK(t2 != NULL);
    if (t2) {
        CHECK_EQ(t2->type, CHONK_TYPE_MXFP4);
        CHECK_EQ(t2->n_dims, 3);
        CHECK_EQ(t2->ne[2], 4);
        CHECK_EQ(t2->nbytes, (8 * 16 * 4 / 32) * 17);
        CHECK_EQ(t2->file_offset, t1 ? t1->file_offset + (8 * 16 / 32) * 34 : 0);
    }
    CHECK(chonk_gguf_find_tensor(g, "does.not.exist") == NULL);

    chonk_gguf_free(g);
}

/* ------------------------------------------------------------------ */
/* 3. Synthetic 2-split merge                                          */
/* ------------------------------------------------------------------ */

/* Sibling derivation keys off the "-0000N-of-0000M" suffix, so both files
 * share the basename and differ only in the split index. */
#define TMP_SPLIT_A "/tmp/chonk_test_split1-00001-of-00002.gguf"
#define TMP_SPLIT_B "/tmp/chonk_test_split1-00002-of-00002.gguf"

/* Writes a tiny split file: split KVs (no/count/total) plus `n_ten` F32 [4]
 * tensors named ten<global_idx>.weight. Returns file size via *out_size. */
static int write_split_file(const char *path, uint16_t no, uint16_t count,
                            int base_idx, int n_ten, int total_ten,
                            uint64_t *out_size) {
    FILE *fp = fopen(path, "wb");
    if (!fp) return -1;
    wfile_t w = { fp, 0 };

    w_preamble(&w, (uint64_t)n_ten, 3);
    w_kv_u16(&w, "split.no", no);
    w_kv_u16(&w, "split.count", count);
    w_kv_i32(&w, "split.tensors.count", (int32_t)total_ten);

    for (int i = 0; i < n_ten; i++) {
        char name[24];
        snprintf(name, sizeof(name), "ten%d.weight", base_idx + i);
        const uint64_t dims[1] = { 4 };
        w_tensor_begin(&w, name, 1, dims, CHONK_TYPE_F32, (uint64_t)i * 16);
    }
    w_pad_to(&w, 32);
    for (int i = 0; i < n_ten * 16; i++) w_u8(&w, (uint8_t)(i & 0xFF));

    if (out_size) *out_size = w.pos;
    return w_finish(&w);
}

static void test_gguf_split_synthetic(void) {
    section("synthetic 2-split tensor-table merge");
    unlink(TMP_SPLIT_A);
    unlink(TMP_SPLIT_B);
    uint64_t size_a = 0, size_b = 0;
    if (write_split_file(TMP_SPLIT_A, 0, 2, 0, 2, 3, &size_a) < 0 ||
        write_split_file(TMP_SPLIT_B, 1, 2, 2, 1, 3, &size_b) < 0) {
        CHECK(!"write synthetic split ggufs");
        return;
    }

    chonk_gguf_t *g = NULL;
    int rc = chonk_gguf_open(TMP_SPLIT_A, &g);
    CHECK_EQ(rc, 0);
    if (rc != 0) {
        fprintf(stderr, "  error: %s\n", chonk_gguf_last_error());
        return;
    }

    CHECK_EQ(g->n_splits, 2);
    CHECK_EQ(g->n_tensors, 3);
    CHECK_EQ(g->split_file_sizes[0], (long long)size_a);
    CHECK_EQ(g->split_file_sizes[1], (long long)size_b);
    CHECK(g->split_data_offsets[0] % 32 == 0);
    CHECK(g->split_data_offsets[1] % 32 == 0);

    const chonk_tensor_t *a = chonk_gguf_find_tensor(g, "ten0.weight");
    const chonk_tensor_t *b = chonk_gguf_find_tensor(g, "ten1.weight");
    const chonk_tensor_t *c = chonk_gguf_find_tensor(g, "ten2.weight");
    CHECK(a != NULL && b != NULL && c != NULL);
    if (a && b && c) {
        CHECK_EQ(a->split_idx, 0);
        CHECK_EQ(b->split_idx, 0);
        CHECK_EQ(c->split_idx, 1);
        CHECK_EQ(c->file_offset, g->split_data_offsets[1]);
    }

    chonk_gguf_free(g);
    unlink(TMP_SPLIT_A);
    unlink(TMP_SPLIT_B);
}

/* ------------------------------------------------------------------ */
/* 4. Adversarial malformed GGUFs                                      */
/* ------------------------------------------------------------------ */

#define TMP_BAD1 "/tmp/chonk_test_bad_arraycount.gguf"
#define TMP_BAD2 "/tmp/chonk_test_truncated.gguf"
#define TMP_BAD3 "/tmp/chonk_test_badtype.gguf"

static void expect_open_fail(const char *path, const char *what) {
    chonk_gguf_t *g = (chonk_gguf_t *)(uintptr_t)0x1234; /* must stay untouched */
    int rc = chonk_gguf_open(path, &g);
    CHECK_EQ(rc, -1);
    CHECK(g == (chonk_gguf_t *)(uintptr_t)0x1234);
    CHECK(chonk_gguf_last_error()[0] != '\0');
    printf("  %s rejected: %s\n", what, chonk_gguf_last_error());
}

static void test_gguf_adversarial(void) {
    section("adversarial malformed GGUFs");

    /* (1) array count ((uint64_t)1 << 61) + 1 */
    {
        FILE *fp = fopen(TMP_BAD1, "wb");
        CHECK(fp != NULL);
        if (fp) {
            wfile_t w = { fp, 0 };
            w_preamble(&w, 0, 1); /* no tensors, one KV */
            w_str(&w, "tokenizer.ggml.tokens");
            w_u32(&w, 9); /* ARRAY */
            w_u32(&w, 4); /* element UINT32 */
            w_u64(&w, ((uint64_t)1 << 61) + 1);
            w_finish(&w);
        }
        expect_open_fail(TMP_BAD1, "array count 2^61+1");
        unlink(TMP_BAD1);
    }

    /* (2) tensor payload truncated past EOF */
    {
        FILE *fp = fopen(TMP_BAD2, "wb");
        CHECK(fp != NULL);
        if (fp) {
            wfile_t w = { fp, 0 };
            w_preamble(&w, 1, 0); /* one tensor, no KVs */
            const uint64_t dims[1] = { 1024 }; /* claims 4096 bytes of F32 ... */
            w_tensor_begin(&w, "t", 1, dims, CHONK_TYPE_F32, 0);
            for (int i = 0; i < 512; i++) w_u8(&w, 0); /* ... only 512 B present */
            w_finish(&w);
        }
        expect_open_fail(TMP_BAD2, "payload truncated past EOF");
        unlink(TMP_BAD2);
    }

    /* (3) unknown tensor type 99 */
    {
        FILE *fp = fopen(TMP_BAD3, "wb");
        CHECK(fp != NULL);
        if (fp) {
            wfile_t w = { fp, 0 };
            w_preamble(&w, 1, 0);
            const uint64_t dims[1] = { 4 };
            w_tensor_begin(&w, "t", 1, dims, 99, 0); /* type 99: not a GGML type */
            for (int i = 0; i < 64; i++) w_u8(&w, 0);
            w_finish(&w);
        }
        expect_open_fail(TMP_BAD3, "unknown tensor type 99");
        unlink(TMP_BAD3);
    }

    /* (4) malicious split.no = 0xFFFFFFFF (would underflow split_paths[-1]) */
    {
        const char *bad4 = "/tmp/chonk_test_bad_splitno.gguf";
        FILE *fp = fopen(bad4, "wb");
        CHECK(fp != NULL);
        if (fp) {
            wfile_t w = { fp, 0 };
            w_preamble(&w, 0, 2);
            w_str(&w, "split.count");
            w_u32(&w, 4); /* UINT32 */
            w_u32(&w, 2);
            w_str(&w, "split.no");
            w_u32(&w, 4); /* UINT32 */
            w_u32(&w, 0xFFFFFFFFu);
            w_finish(&w);
        }
        expect_open_fail(bad4, "split.no 0xFFFFFFFF");
        unlink(bad4);
    }

    /* (5) INT64 metadata exceeding UINT32_MAX */
    {
        const char *bad5 = "/tmp/chonk_test_bad_i64.gguf";
        FILE *fp = fopen(bad5, "wb");
        CHECK(fp != NULL);
        if (fp) {
            wfile_t w = { fp, 0 };
            w_preamble(&w, 0, 1);
            w_str(&w, "nemochonk.block_count");
            w_u32(&w, 11); /* INT64 */
            w_u64(&w, (uint64_t)1 << 40);
            w_finish(&w);
        }
        expect_open_fail(bad5, "INT64 > UINT32_MAX");
        unlink(bad5);
    }
}

/* ------------------------------------------------------------------ */
/* 5. Real NemoChonk model (header-only, if the drive is mounted)      */
/* ------------------------------------------------------------------ */

static void test_real_model(void) {
    const char *path = getenv("CHONK_TEST_MODEL");

    section("real NemoChonk-Nano header-only open");
    if (!path || !path[0] || access(path, F_OK) != 0) {
        printf("  SKIP: set CHONK_TEST_MODEL to test real GGUF open\n");
        return;
    }

    chonk_gguf_t *g = NULL;
    int rc = chonk_gguf_open(path, &g);
    CHECK_EQ(rc, 0);
    if (rc != 0) {
        fprintf(stderr, "  error: %s\n", chonk_gguf_last_error());
        return;
    }

    CHECK_EQ(g->n_tensors, 1048);
    CHECK_EQ(g->n_splits, 2);
    CHECK_EQ(g->hparams.block_count, 40);
    CHECK_EQ(g->hparams.n_embd, 3072);
    CHECK_EQ(g->hparams.n_expert, 512);
    CHECK_EQ(g->hparams.n_expert_used, 10);

    /* Extra sanity from LEARNINGS.md. */
    CHECK_EQ(g->hparams.vocab_size, 262144);
    CHECK_EQ(g->hparams.context_length, 1048576);
    CHECK_EQ(g->hparams.head_count_kv[3], 1); /* blk.3 is sparse MQA */
    CHECK_EQ(g->hparams.ffn_length[0], 12288);
    CHECK_EQ(g->hparams.exp_ffn_length[3], 4096);
    CHECK_EQ(g->hparams.hc_count, 3);

    const chonk_tensor_t *t = chonk_gguf_find_tensor(g, "blk.36.ffn_down_exps.weight");
    CHECK(t != NULL);
    if (t) {
        CHECK_EQ(t->split_idx, 1);
        CHECK_EQ(t->type, CHONK_TYPE_MXFP4);
        CHECK_EQ(t->n_dims, 4); /* stored as [4096, 768, 512, 1] */
        CHECK_EQ(t->ne[0], 4096);
        CHECK_EQ(t->ne[1], 768);
        CHECK_EQ(t->ne[2], 512);
    }

    printf("  ok: %zu tensors across %zu splits, %u blocks, n_embd %u\n",
           g->n_tensors, g->n_splits, g->hparams.block_count, g->hparams.n_embd);
    chonk_gguf_free(g);
}

/* ------------------------------------------------------------------ */

static void cleanup_tmp(void) {
    unlink(TMP_VALID);
    unlink(TMP_SPLIT_A);
    unlink(TMP_SPLIT_B);
    unlink(TMP_BAD1);
    unlink(TMP_BAD2);
    unlink(TMP_BAD3);
}

int main(void) {
    test_fp16_to_f32();
    test_e8m0_to_f32_half();
    test_dequant_q8_0();
    test_dequant_mxfp4();
    test_gguf_valid_synthetic();
    test_gguf_split_synthetic();
    test_gguf_adversarial();
    test_real_model();
    cleanup_tmp();

    printf("\n%d checks, %d failures\n", g_checks, g_failures);
    if (g_failures == 0) {
        printf("ALL TESTS PASSED\n");
    }
    return g_failures == 0 ? 0 : 1;
}