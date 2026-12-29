/*
 * test_model.c — Tier-1 Metal unit & integration tests for chonk_model.c and
 * the real model-backed chonk_sched_create() adapters (< 128 MiB RAM, < 2s).
 *
 * Builds two tiny (< 1 MiB) synthetic GGUF v3 files on disk:
 *   1. trunk.gguf: 2 layers (L0 = GDP recurrent + Shortcut Latent MoE w/ 8 MXFP4
 *      experts; L1 = MQA + Lightning Indexer + Dense FFN), D=64, V=64.
 *   2. mtp.gguf:   Native MTP Layer 2 (nextn.* + MQA + Indexer + 8 MXFP4 experts).
 *
 * Exercises:
 *   - chonk_model_load / free / accessors / desk_stats / mem_bytes
 *   - Solo prefill (T > top_k, MoE GEMM, GDP, MQA+Indexer) & decode_batch parity
 *   - Layer-preemptible slot_prefill_slice & ragged prefill_batch_slice
 *   - Multimodal slot_forward_prefill_embd & slot_mtp_prefill_embd
 *   - KV + GDP checkpoint export/import, CoW attach_pages, and streaming page write
 *   - Native MTP solo & batched draft/draft_sparse/verify/commit + rollback + sync
 *   - Real chonk_sched_create(model, ...) end-to-end with L1 CoW, L2 streaming shelf
 *     flush+restore, concurrent multi-slot decode, and utility lane isolation.
 */
#include "chonk_model.h"
#include "chonk_scheduler.h"
#include "chonk_shelf.h"
#include "chonk_types.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Tiny kernel-aligned NemoChonk dimensions */
#define M_VOCAB    64u
#define M_D        64u
#define M_HC       3u
#define M_H_Q      2u
#define M_D_KV     64u
#define M_H_IDX    2u
#define M_D_IDX    64u
#define M_TOPK     16u
#define M_H_GDP    2u
#define M_D_GDP    32u
#define M_V_GDP    32u
#define M_R_GDP    3u
#define M_C_GDP    (M_H_GDP * (M_D_GDP + M_R_GDP * (M_D_GDP + M_V_GDP))) /* 448 */
#define M_N_EXP    8u
#define M_K_EXP    2u
#define M_D_LAT    64u
#define M_D_FF     64u
#define M_D_EXP_FF 64u

/* ------------------------------------------------------------------ */
/* Minimal synthetic GGUF v3 builder                                   */
/* ------------------------------------------------------------------ */

static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_f32(FILE *f, float v)    { fwrite(&v, 4, 1, f); }
static void wr_str(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    wr_u64(f, l);
    if (l > 0) fwrite(s, 1, (size_t)l, f);
}
#define M_GT_UINT32  4u
#define M_GT_FLOAT32 6u
#define M_GT_STRING  8u
#define M_GT_ARRAY   9u

static void kv_u32(FILE *f, const char *k, uint32_t v) {
    wr_str(f, k); wr_u32(f, M_GT_UINT32); wr_u32(f, v);
}
static void kv_f32(FILE *f, const char *k, float v) {
    wr_str(f, k); wr_u32(f, M_GT_FLOAT32); wr_f32(f, v);
}
static void kv_str(FILE *f, const char *k, const char *v) {
    wr_str(f, k); wr_u32(f, M_GT_STRING); wr_str(f, v);
}
static void kv_u32_arr(FILE *f, const char *k, const uint32_t *a, uint32_t n) {
    wr_str(f, k); wr_u32(f, M_GT_ARRAY); wr_u32(f, M_GT_UINT32); wr_u64(f, n);
    for (uint32_t i = 0; i < n; i++) wr_u32(f, a[i]);
}

typedef struct {
    char     name[80];
    uint32_t ndims;
    uint64_t ne[4];
    uint32_t type;
    size_t   nbytes;
    uint64_t off;
    int      fill_kind; /* 0=small-weight, 1=ones-norm, 2=hc-mix, 3=hc-rw, 4=ssm-a */
} tdesc_t;

typedef struct {
    tdesc_t  items[128];
    uint32_t n;
    uint64_t cur_off;
} tlist_t;

static size_t calc_tensor_bytes(uint32_t type, uint64_t nelem) {
    switch (type) {
        case CHONK_TYPE_F32:   return (size_t)nelem * 4u;
        case CHONK_TYPE_Q8_0:  return (size_t)(nelem / 32u) * 34u;
        case CHONK_TYPE_MXFP4: return (size_t)(nelem / 32u) * 17u;
        default: assert(0); return 0;
    }
}

static void tlist_add(tlist_t *tl, const char *name, uint32_t type, int fill_kind,
                      uint32_t ndims, uint64_t d0, uint64_t d1, uint64_t d2) {
    assert(tl->n < 128u);
    tdesc_t *t = &tl->items[tl->n++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->ndims = ndims;
    t->ne[0] = d0;
    t->ne[1] = (ndims >= 2) ? d1 : 1u;
    t->ne[2] = (ndims >= 3) ? d2 : 1u;
    t->ne[3] = 1u;
    t->type = type;
    t->fill_kind = fill_kind;
    uint64_t nelem = t->ne[0] * t->ne[1] * t->ne[2];
    t->nbytes = calc_tensor_bytes(type, nelem);
    t->off = tl->cur_off;
    tl->cur_off = (tl->cur_off + t->nbytes + 31u) & ~(uint64_t)31u;
}

static void tlist_add_blk(tlist_t *tl, uint32_t il, const char *suffix, uint32_t type,
                          int fill_kind, uint32_t ndims, uint64_t d0, uint64_t d1, uint64_t d2) {
    char nm[80];
    snprintf(nm, sizeof(nm), "blk.%u.%s", il, suffix);
    tlist_add(tl, nm, type, fill_kind, ndims, d0, d1, d2);
}

static uint16_t f32_to_f16(float x) {
    uint32_t u = chonk_f32_to_bits(x);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_tensor_data(const tdesc_t *t, uint8_t *dst, uint32_t seed) {
    uint64_t nelem = t->ne[0] * t->ne[1] * t->ne[2];
    if (t->type == CHONK_TYPE_F32) {
        float *fp = (float *)dst;
        for (uint64_t i = 0; i < nelem; i++) {
            if (t->fill_kind == 1) {
                fp[i] = 1.0f;
            } else if (t->fill_kind == 2) {
                /* 3x3 HC mix matrix -> identity */
                fp[i] = ((i / 3u) == (i % 3u)) ? 1.0f : 0.0f;
            } else if (t->fill_kind == 3) {
                /* 3-stream HC read/write weights */
                fp[i] = (i == 0u) ? 1.0f : 0.25f;
            } else if (t->fill_kind == 4) {
                /* ssm_a decay: small negative */
                fp[i] = -0.1f;
            } else {
                uint32_t h = (uint32_t)(i * 2654435761u + seed * 1013904223u);
                fp[i] = 0.02f * ((float)(h & 15u) - 7.5f) / 7.5f;
            }
        }
    } else if (t->type == CHONK_TYPE_Q8_0) {
        uint64_t nb = nelem / 32u;
        uint16_t d16 = f32_to_f16(0.005f);
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + b * 34u;
            memcpy(blk, &d16, 2u);
            for (uint32_t j = 0; j < 32u; j++) {
                uint32_t h = (uint32_t)((b * 32u + j) * 2246822519u + seed * 3266489917u);
                int8_t q = (int8_t)((int)(h % 17u) - 8);
                blk[2u + j] = (uint8_t)q;
            }
        }
    } else if (t->type == CHONK_TYPE_MXFP4) {
        uint64_t nb = nelem / 32u;
        for (uint64_t b = 0; b < nb; b++) {
            uint8_t *blk = dst + b * 17u;
            blk[0] = 123u; /* E8M0 scale = 2^(123-127) = 1/16 */
            for (uint32_t j = 0; j < 16u; j++) {
                uint32_t h = (uint32_t)((b * 16u + j) * 747796405u + seed);
                uint8_t lo = (uint8_t)(h & 0xFu);
                uint8_t hi = (uint8_t)((h >> 4) & 0xFu);
                blk[1u + j] = (uint8_t)(lo | (hi << 4));
            }
        }
    }
}

static void write_common_hparams(FILE *f, uint32_t block_count,
                                 const uint32_t *hkv, const uint32_t *ffn, const uint32_t *effn) {
    kv_str(f, "general.architecture", "nemochonk");
    kv_u32(f, "nemochonk.block_count", block_count);
    kv_u32(f, "nemochonk.context_length", 512u);
    kv_u32(f, "nemochonk.embedding_length", M_D);
    kv_u32(f, "nemochonk.vocab_size", M_VOCAB);
    kv_u32(f, "nemochonk.attention.head_count", M_H_Q);
    kv_u32(f, "nemochonk.attention.key_length", M_D_KV);
    kv_u32(f, "nemochonk.attention.value_length", M_D_KV);
    kv_u32(f, "nemochonk.expert_count", M_N_EXP);
    kv_u32(f, "nemochonk.expert_used_count", M_K_EXP);
    kv_u32(f, "nemochonk.expert_shared_count", 1u);
    kv_u32(f, "nemochonk.moe_latent_size", M_D_LAT);
    kv_f32(f, "nemochonk.expert_weights_scale", 1.0f);
    kv_f32(f, "nemochonk.expert_weights_norm", 1.0f);
    kv_u32(f, "nemochonk.expert_gating_func", 2u);
    kv_u32(f, "nemochonk.attention.indexer.head_count", M_H_IDX);
    kv_u32(f, "nemochonk.attention.indexer.key_length", M_D_IDX);
    kv_u32(f, "nemochonk.attention.indexer.top_k", M_TOPK);
    kv_u32(f, "nemochonk.ssm.conv_kernel", 4u);
    kv_u32(f, "nemochonk.ssm.group_count", M_H_GDP);
    kv_u32(f, "nemochonk.ssm.state_size", M_D_GDP);
    kv_u32(f, "nemochonk.ssm.time_step_rank", M_H_GDP);
    kv_u32(f, "nemochonk.ssm.inner_size", M_H_GDP * M_V_GDP);
    kv_u32(f, "nemochonk.hyper_connection.count", M_HC);
    kv_f32(f, "nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
    kv_f32(f, "nemochonk.attention.layer_norm_epsilon", 1e-5f);
    kv_u32_arr(f, "nemochonk.attention.head_count_kv", hkv, block_count);
    kv_u32_arr(f, "nemochonk.feed_forward_length", ffn, block_count);
    kv_u32_arr(f, "nemochonk.expert_feed_forward_length", effn, block_count);
}

static void emit_gguf(const char *path, uint32_t block_count,
                      const uint32_t *hkv, const uint32_t *ffn, const uint32_t *effn,
                      const tlist_t *tl) {
    FILE *f = fopen(path, "wb");
    assert(f != NULL);
    wr_u32(f, 0x46554747u); /* GGUF */
    wr_u32(f, 3u);
    wr_u64(f, tl->n);
    wr_u64(f, 29u); /* exact count of KV entries written by write_common_hparams */
    write_common_hparams(f, block_count, hkv, ffn, effn);

    for (uint32_t i = 0; i < tl->n; i++) {
        const tdesc_t *t = &tl->items[i];
        wr_str(f, t->name);
        wr_u32(f, t->ndims);
        for (uint32_t d = 0; d < t->ndims; d++) wr_u64(f, t->ne[d]);
        wr_u32(f, t->type);
        wr_u64(f, t->off);
    }
    long cur = ftell(f);
    long data_start = (cur + 31L) & ~31L;
    for (long p = cur; p < data_start; p++) fputc(0, f);

    uint8_t *payload = (uint8_t *)calloc(1, (size_t)tl->cur_off);
    assert(payload != NULL);
    for (uint32_t i = 0; i < tl->n; i++) {
        fill_tensor_data(&tl->items[i], payload + tl->items[i].off, i + 1u);
    }
    assert(fwrite(payload, 1, (size_t)tl->cur_off, f) == (size_t)tl->cur_off);
    free(payload);
    fclose(f);
}

static void build_synth_trunk_gguf(const char *path) {
    tlist_t tl = {0};
    /* Global tensors */
    tlist_add(&tl, "token_embd.weight",   CHONK_TYPE_Q8_0, 0, 2, M_D, M_VOCAB, 0);
    tlist_add(&tl, "output.weight",       CHONK_TYPE_Q8_0, 0, 2, M_D, M_VOCAB, 0);
    tlist_add(&tl, "output_norm.weight",  CHONK_TYPE_F32,  1, 1, M_D, 0, 0);
    tlist_add(&tl, "hc_head_read.weight", CHONK_TYPE_F32,  3, 1, M_HC, 0, 0);

    /* Layer 0: GDP recurrent + Shortcut Latent MoE */
    tlist_add_blk(&tl, 0, "attn_norm.weight",     CHONK_TYPE_F32,  1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, 0, "hc_attn_read.weight",  CHONK_TYPE_F32,  3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 0, "hc_attn_write.weight", CHONK_TYPE_F32,  3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 0, "hc_attn_mix.weight",   CHONK_TYPE_F32,  2, 2, M_HC, M_HC, 0);
    tlist_add_blk(&tl, 0, "attn_q.weight",        CHONK_TYPE_Q8_0, 0, 2, M_D, M_H_GDP * M_D_GDP, 0);
    tlist_add_blk(&tl, 0, "attn_k.weight",        CHONK_TYPE_Q8_0, 0, 2, M_D, M_H_GDP * M_D_GDP * M_R_GDP, 0);
    tlist_add_blk(&tl, 0, "attn_v.weight",        CHONK_TYPE_Q8_0, 0, 2, M_D, M_H_GDP * M_V_GDP * M_R_GDP, 0);
    tlist_add_blk(&tl, 0, "attn_output.weight",   CHONK_TYPE_Q8_0, 0, 2, M_H_GDP * M_V_GDP, M_D, 0);
    tlist_add_blk(&tl, 0, "attn_gate.weight",     CHONK_TYPE_Q8_0, 0, 2, M_D, M_H_GDP * M_V_GDP, 0);
    tlist_add_blk(&tl, 0, "ssm_conv1d.weight",    CHONK_TYPE_F32,  0, 2, 4u, M_C_GDP, 0);
    tlist_add_blk(&tl, 0, "ssm_alpha.weight",     CHONK_TYPE_F32,  0, 2, M_D, M_H_GDP, 0);
    tlist_add_blk(&tl, 0, "ssm_beta.weight",      CHONK_TYPE_F32,  0, 2, M_D, M_H_GDP * M_R_GDP, 0);
    tlist_add_blk(&tl, 0, "ssm_a.weight",         CHONK_TYPE_F32,  4, 1, M_H_GDP, 0, 0);
    tlist_add_blk(&tl, 0, "ssm_dt.bias",          CHONK_TYPE_F32,  0, 1, M_H_GDP, 0, 0);
    tlist_add_blk(&tl, 0, "ssm_norm.weight",      CHONK_TYPE_F32,  1, 1, M_V_GDP, 0, 0);

    tlist_add_blk(&tl, 0, "ffn_norm.weight",         CHONK_TYPE_F32,   1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, 0, "hc_ffn_read.weight",      CHONK_TYPE_F32,   3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 0, "hc_ffn_write.weight",     CHONK_TYPE_F32,   3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 0, "hc_ffn_mix.weight",       CHONK_TYPE_F32,   2, 2, M_HC, M_HC, 0);
    tlist_add_blk(&tl, 0, "hc_moe_read.weight",      CHONK_TYPE_F32,   3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 0, "ffn_pre_exp_norm.weight", CHONK_TYPE_F32,   1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, 0, "ffn_gate_inp.weight",     CHONK_TYPE_F32,   0, 2, M_D, M_N_EXP, 0);
    tlist_add_blk(&tl, 0, "exp_probs_b.bias",        CHONK_TYPE_F32,   0, 1, M_N_EXP, 0, 0);
    tlist_add_blk(&tl, 0, "ffn_latent_down.weight",  CHONK_TYPE_Q8_0,  0, 2, M_D, M_D_LAT, 0);
    tlist_add_blk(&tl, 0, "ffn_latent_up.weight",    CHONK_TYPE_Q8_0,  0, 2, M_D_LAT, M_D, 0);
    tlist_add_blk(&tl, 0, "ffn_routed_norm.weight",  CHONK_TYPE_F32,   1, 1, M_D_LAT, 0, 0);
    tlist_add_blk(&tl, 0, "ffn_up_shexp.weight",     CHONK_TYPE_Q8_0,  0, 2, M_D, M_D_EXP_FF, 0);
    tlist_add_blk(&tl, 0, "ffn_down_shexp.weight",   CHONK_TYPE_Q8_0,  0, 2, M_D_EXP_FF, M_D, 0);
    tlist_add_blk(&tl, 0, "ffn_up_exps.weight",      CHONK_TYPE_MXFP4, 0, 3, M_D_LAT, M_D_EXP_FF, M_N_EXP);
    tlist_add_blk(&tl, 0, "ffn_down_exps.weight",    CHONK_TYPE_MXFP4, 0, 3, M_D_EXP_FF, M_D_LAT, M_N_EXP);

    /* Layer 1: MQA + Lightning Indexer + Dense FFN */
    tlist_add_blk(&tl, 1, "attn_norm.weight",      CHONK_TYPE_F32,  1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, 1, "hc_attn_read.weight",   CHONK_TYPE_F32,  3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 1, "hc_attn_write.weight",  CHONK_TYPE_F32,  3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 1, "hc_attn_mix.weight",    CHONK_TYPE_F32,  2, 2, M_HC, M_HC, 0);
    tlist_add_blk(&tl, 1, "attn_q.weight",         CHONK_TYPE_Q8_0, 0, 2, M_D, M_H_Q * M_D_KV, 0);
    tlist_add_blk(&tl, 1, "attn_k.weight",         CHONK_TYPE_Q8_0, 0, 2, M_D, M_D_KV, 0);
    tlist_add_blk(&tl, 1, "attn_v.weight",         CHONK_TYPE_Q8_0, 0, 2, M_D, M_D_KV, 0);
    tlist_add_blk(&tl, 1, "attn_output.weight",    CHONK_TYPE_Q8_0, 0, 2, M_H_Q * M_D_KV, M_D, 0);
    tlist_add_blk(&tl, 1, "indexer.q_norm.weight", CHONK_TYPE_F32,  1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, 1, "indexer.q_norm.bias",   CHONK_TYPE_F32,  0, 1, M_D, 0, 0);
    tlist_add_blk(&tl, 1, "indexer.k_norm.weight", CHONK_TYPE_F32,  1, 1, M_D_IDX, 0, 0);
    tlist_add_blk(&tl, 1, "indexer.k_norm.bias",   CHONK_TYPE_F32,  0, 1, M_D_IDX, 0, 0);
    tlist_add_blk(&tl, 1, "indexer.attn_q_b.weight", CHONK_TYPE_Q8_0, 0, 2, M_D, M_H_IDX * M_D_IDX, 0);
    tlist_add_blk(&tl, 1, "indexer.attn_k.weight", CHONK_TYPE_Q8_0, 0, 2, M_D, M_D_IDX, 0);
    tlist_add_blk(&tl, 1, "indexer.proj.weight",   CHONK_TYPE_F32,  0, 2, M_D, M_H_IDX, 0);

    tlist_add_blk(&tl, 1, "ffn_norm.weight",      CHONK_TYPE_F32,  1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, 1, "hc_ffn_read.weight",   CHONK_TYPE_F32,  3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 1, "hc_ffn_write.weight",  CHONK_TYPE_F32,  3, 1, M_HC, 0, 0);
    tlist_add_blk(&tl, 1, "hc_ffn_mix.weight",    CHONK_TYPE_F32,  2, 2, M_HC, M_HC, 0);
    tlist_add_blk(&tl, 1, "ffn_up.weight",        CHONK_TYPE_Q8_0, 0, 2, M_D, M_D_FF, 0);
    tlist_add_blk(&tl, 1, "ffn_down.weight",      CHONK_TYPE_Q8_0, 0, 2, M_D_FF, M_D, 0);

    const uint32_t hkv[2]  = { 0u, 1u };
    const uint32_t ffn[2]  = { 0u, M_D_FF };
    const uint32_t effn[2] = { M_D_EXP_FF, 0u };
    emit_gguf(path, 2u, hkv, ffn, effn, &tl);
}

static void build_synth_mtp_gguf(const char *path) {
    tlist_t tl = {0};
    const uint32_t il = 2u;
    tlist_add_blk(&tl, il, "nextn.enorm.weight",            CHONK_TYPE_F32,   1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, il, "nextn.hnorm.weight",            CHONK_TYPE_F32,   1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, il, "nextn.eh_proj.weight",          CHONK_TYPE_Q8_0,  0, 2, M_D * 2u, M_D, 0);
    tlist_add_blk(&tl, il, "nextn.shared_head_norm.weight", CHONK_TYPE_F32,   1, 1, M_D, 0, 0);

    tlist_add_blk(&tl, il, "attn_norm.weight",       CHONK_TYPE_F32,   1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, il, "attn_q.weight",          CHONK_TYPE_Q8_0,  0, 2, M_D, M_H_Q * M_D_KV, 0);
    tlist_add_blk(&tl, il, "attn_k.weight",          CHONK_TYPE_Q8_0,  0, 2, M_D, M_D_KV, 0);
    tlist_add_blk(&tl, il, "attn_v.weight",          CHONK_TYPE_Q8_0,  0, 2, M_D, M_D_KV, 0);
    tlist_add_blk(&tl, il, "attn_output.weight",     CHONK_TYPE_Q8_0,  0, 2, M_H_Q * M_D_KV, M_D, 0);
    tlist_add_blk(&tl, il, "indexer.q_norm.weight",  CHONK_TYPE_F32,   1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, il, "indexer.q_norm.bias",    CHONK_TYPE_F32,   0, 1, M_D, 0, 0);
    tlist_add_blk(&tl, il, "indexer.k_norm.weight",  CHONK_TYPE_F32,   1, 1, M_D_IDX, 0, 0);
    tlist_add_blk(&tl, il, "indexer.k_norm.bias",    CHONK_TYPE_F32,   0, 1, M_D_IDX, 0, 0);
    tlist_add_blk(&tl, il, "indexer.attn_q_b.weight",CHONK_TYPE_Q8_0,  0, 2, M_D, M_H_IDX * M_D_IDX, 0);
    tlist_add_blk(&tl, il, "indexer.attn_k.weight",  CHONK_TYPE_Q8_0,  0, 2, M_D, M_D_IDX, 0);
    tlist_add_blk(&tl, il, "indexer.proj.weight",    CHONK_TYPE_F32,   0, 2, M_D, M_H_IDX, 0);

    tlist_add_blk(&tl, il, "ffn_norm.weight",        CHONK_TYPE_F32,   1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, il, "ffn_pre_exp_norm.weight",CHONK_TYPE_F32,   1, 1, M_D, 0, 0);
    tlist_add_blk(&tl, il, "ffn_gate_inp.weight",    CHONK_TYPE_F32,   0, 2, M_D, M_N_EXP, 0);
    tlist_add_blk(&tl, il, "exp_probs_b.bias",       CHONK_TYPE_F32,   0, 1, M_N_EXP, 0, 0);
    tlist_add_blk(&tl, il, "ffn_latent_down.weight", CHONK_TYPE_Q8_0,  0, 2, M_D, M_D_LAT, 0);
    tlist_add_blk(&tl, il, "ffn_latent_up.weight",   CHONK_TYPE_Q8_0,  0, 2, M_D_LAT, M_D, 0);
    tlist_add_blk(&tl, il, "ffn_routed_norm.weight", CHONK_TYPE_F32,   1, 1, M_D_LAT, 0, 0);
    tlist_add_blk(&tl, il, "ffn_up_shexp.weight",    CHONK_TYPE_Q8_0,  0, 2, M_D, M_D_EXP_FF, 0);
    tlist_add_blk(&tl, il, "ffn_down_shexp.weight",  CHONK_TYPE_Q8_0,  0, 2, M_D_EXP_FF, M_D, 0);
    tlist_add_blk(&tl, il, "ffn_up_exps.weight",     CHONK_TYPE_MXFP4, 0, 3, M_D_LAT, M_D_EXP_FF, M_N_EXP);
    tlist_add_blk(&tl, il, "ffn_down_exps.weight",   CHONK_TYPE_MXFP4, 0, 3, M_D_EXP_FF, M_D_LAT, M_N_EXP);

    const uint32_t hkv[3]  = { 0u, 1u, 1u };
    const uint32_t ffn[3]  = { 0u, M_D_FF, 0u };
    const uint32_t effn[3] = { M_D_EXP_FF, 0u, M_D_EXP_FF };
    emit_gguf(path, 3u, hkv, ffn, effn, &tl);
}

static void assert_logits_finite(const float *lg, uint32_t n) {
    double sum_abs = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        assert(isfinite(lg[i]));
        sum_abs += fabs((double)lg[i]);
    }
    assert(sum_abs > 1e-6);
}

static float max_abs_diff(const float *a, const float *b, uint32_t n) {
    float md = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

typedef struct {
    int32_t               toks[64];
    uint32_t              n;
    bool                  done;
    chonk_finish_reason_t reason;
    chonk_cache_source_t  src;
    uint32_t              cache_read;
} sched_rec_t;

static void on_sched_tok(uint64_t req_id, int32_t tok_id, bool is_done,
                         chonk_finish_reason_t reason, uint32_t prompt_tokens,
                         uint32_t cache_read_tokens, chonk_cache_source_t cache_src,
                         void *user) {
    (void)req_id; (void)prompt_tokens;
    sched_rec_t *r = (sched_rec_t *)user;
    if (tok_id >= 0 && r->n < 64u) r->toks[r->n++] = tok_id;
    if (is_done) {
        r->done = true;
        r->reason = reason;
        r->src = cache_src;
        r->cache_read = cache_read_tokens;
    }
}

int main(void) {
    /* 0. Bad config error checks */
    assert(chonk_model_load(NULL) == NULL);
    chonk_model_cfg_t bad_cfg = { .model_path = "/tmp/chonk_nonexistent_model_999.gguf" };
    assert(chonk_model_load(&bad_cfg) == NULL);

    char trunk_path[] = "/tmp/chonk_test_model_trunk_XXXXXX";
    char mtp_path[]   = "/tmp/chonk_test_model_mtp_XXXXXX";
    int fd_t = mkstemp(trunk_path); assert(fd_t >= 0); close(fd_t);
    int fd_m = mkstemp(mtp_path);   assert(fd_m >= 0); close(fd_m);
    build_synth_trunk_gguf(trunk_path);
    build_synth_mtp_gguf(mtp_path);

    /* 1. Load synthetic 2-layer trunk + Native MTP Layer 2 (3 slots, tiny RAM) */
    chonk_model_cfg_t cfg = {
        .model_path       = trunk_path,
        .mtp_path         = mtp_path,
        .n_slots          = 3u,
        .max_seq_len      = 256u,
        .max_batch_tokens = 128u,
        .desk_mib         = 1u,
        .io_workers       = 2u,
        .verbose          = false,
    };
    chonk_model_t *m = chonk_model_load(&cfg);
    assert(m != NULL);
    assert(chonk_model_n_slots(m) == 3u);
    assert(chonk_model_has_mtp(m));
    assert(chonk_model_hparams(m)->block_count == 2u);
    assert(chonk_model_hparams(m)->vocab_size == M_VOCAB);
    assert(chonk_model_kv_pool(m) != NULL);
    assert(chonk_model_mtp_kv_pool(m) != NULL);
    assert(chonk_model_gdp_state_size(m) > 0u);
    assert(chonk_model_kv_page_bytes(m) > 0u);
    assert(chonk_model_mtp_kv_page_bytes(m) > 0u);

    uint64_t sb = 0, db = 0, kb = 0, scb = 0;
    chonk_model_mem_bytes(m, &sb, &db, &kb, &scb);
    assert(sb > 0u && db > 0u && kb > 0u && scb > 0u);

    /* 2. Solo prefill (T=20 > indexer_top_k=16 -> exercises MoE GEMM + Lightning Indexer!) */
    int32_t prompt20[20];
    for (int i = 0; i < 20; i++) prompt20[i] = (i * 7 + 3) % (int)M_VOCAB;
    float lg0[M_VOCAB], lg1[M_VOCAB];
    chonk_model_profile_t prof = {0};
    assert(chonk_model_forward(m, prompt20, 20u, lg0, NULL, NULL, &prof) == 0);
    assert(chonk_model_seq_pos(m) == 20u);
    assert_logits_finite(lg0, M_VOCAB);
    assert(chonk_model_logits_ptr(m) != NULL);
    int32_t argm = chonk_model_logit_argmax(m, 0u);
    assert(argm >= 0 && argm < (int32_t)M_VOCAB);
    chonk_logit_hint_t hint = {0};
    assert(chonk_model_logit_stats(m, 0u, &hint) == 0);
    assert(isfinite(hint.max_val) && hint.exp_sum > 0.0f);
    chonk_desk_stats_t dst = {0};
    assert(chonk_model_desk_stats(m, &dst) == 0);
    assert(dst.misses > 0u);

    /* 3. Batched decode parity: slot 0 vs slot 1 on identical prompt + ragged prefill_batch_slice */
    chonk_model_reset_state(m);
    assert(chonk_model_slot_seq_pos(m, 0u) == 0u);
    {
        uint32_t sids[2] = { 0u, 1u };
        int32_t flat_toks[40];
        memcpy(flat_toks,      prompt20, sizeof(prompt20));
        memcpy(flat_toks + 20, prompt20, sizeof(prompt20));
        uint32_t rcnt[2] = { 20u, 20u };
        uint8_t clg[2] = { 1u, 1u };
        uint8_t wmtp[2] = { 0u, 0u };
        float blg[2u * M_VOCAB];
        int rc = 1;
        while (rc == 1) {
            rc = chonk_model_prefill_batch_slice(m, sids, flat_toks, rcnt, 2u,
                                                 clg, wmtp, 0.0, blg, NULL);
        }
        assert(rc == 0);
        assert(chonk_model_slot_seq_pos(m, 0u) == 20u);
        assert(chonk_model_slot_seq_pos(m, 1u) == 20u);
        assert(max_abs_diff(blg, blg + M_VOCAB, M_VOCAB) < 1e-4f);
        assert(max_abs_diff(blg, lg0, M_VOCAB) < 1e-3f);

        /* Batched 2-slot decode step */
        int32_t dtoks[2] = { argm, argm };
        float dec_lg[2u * M_VOCAB];
        assert(chonk_model_decode_batch(m, sids, dtoks, 2u, dec_lg, NULL) == 0);
        assert(chonk_model_slot_seq_pos(m, 0u) == 21u);
        assert(chonk_model_slot_seq_pos(m, 1u) == 21u);
        assert(max_abs_diff(dec_lg, dec_lg + M_VOCAB, M_VOCAB) < 1e-5f);
    }

    /* 4. Layer-preemptible single-slot prefill_slice (incl. chunk-end MTP yield) + multimodal prefill_embd */
    chonk_model_slot_reset(m, 2u);
    {
        int rc = 1;
        uint32_t slices = 0u;
        while (rc == 1) {
            rc = chonk_model_slot_prefill_slice(m, 2u, prompt20, 20u, true, true, 0.0001, lg1, NULL);
            slices++;
        }
        assert(rc == 0);
        assert(slices >= 3u); /* layer 0 -> layer 1 -> chunk-end MTP slice */
        assert(max_abs_diff(lg1, lg0, M_VOCAB) < 1e-3f);

        float embds[4u * M_D];
        for (uint32_t i = 0; i < 4u * M_D; i++) embds[i] = 0.05f * (float)((int)(i % 9u) - 4);
        assert(chonk_model_slot_forward_prefill_embd(m, 2u, embds, 4u, true, lg1, NULL) == 0);
        assert_logits_finite(lg1, M_VOCAB);
        chonk_model_slot_reset(m, 2u);
        assert(chonk_model_slot_mtp_prefill_embd(m, 2u, embds, 4u, lg1, NULL) == 0);
        assert_logits_finite(lg1, M_VOCAB);

        /* Verify chonk_model_embed_tokens() + slot_mtp_prefill_embd() is bit-identical
         * to chonk_model_slot_mtp_prefill() (zero drift from CPU Q8_0 embed lookup!). */
        float lg_tok[M_VOCAB], lg_emb[M_VOCAB];
        float emb20[20u * M_D];
        chonk_model_slot_reset(m, 2u);
        assert(chonk_model_slot_mtp_prefill(m, 2u, prompt20, 20u, lg_tok, NULL) == 0);
        chonk_model_slot_reset(m, 2u);
        assert(chonk_model_embed_tokens(m, prompt20, 20u, emb20) == 0);
        assert(chonk_model_slot_mtp_prefill_embd(m, 2u, emb20, 20u, lg_emb, NULL) == 0);
        assert(memcmp(lg_tok, lg_emb, sizeof(lg_tok)) == 0);
    }

    /* 5. KV + GDP export/import, CoW attach_pages, streaming alloc_kv/write_kv_pages,
     *    and MTP checkpoint export/attach/streaming write! */
    {
        chonk_model_reset_state(m);
        int32_t p65[65];
        for (int i = 0; i < 65; i++) p65[i] = (i * 5 + 1) % (int)M_VOCAB;
        float ref65[M_VOCAB];
        assert(chonk_model_slot_mtp_prefill(m, 0u, p65, 64u, NULL, NULL) == 0);
        /* Capture 1-page checkpoints at pos=64 */
        uint32_t pp[4] = {0}, nfull = 0;
        assert(chonk_model_slot_get_pages(m, 0u, pp, 4u, &nfull) == 0 && nfull == 1u);
        size_t gdp_sz = chonk_model_gdp_state_size(m);
        size_t kv_pb  = chonk_model_kv_page_bytes(m);
        size_t mkv_pb = chonk_model_mtp_kv_page_bytes(m);
        void *gdp_buf = malloc(gdp_sz);
        void *kv_buf  = malloc(kv_pb);
        void *kv_buf2 = malloc(kv_pb);
        void *mkv_buf = malloc(mkv_pb);
        float mtp_ph[M_D];
        uint32_t mpp[4] = {0}, mnfull = 0;
        assert(gdp_buf && kv_buf && kv_buf2 && mkv_buf);
        assert(chonk_model_slot_export_gdp(m, 0u, gdp_buf) == 0);
        assert(chonk_model_slot_export_kv(m, 0u, 1u, kv_buf) == 0);
        assert(chonk_model_export_kv_pages(m, pp, 1u, kv_buf2) == 0);
        assert(memcmp(kv_buf, kv_buf2, kv_pb) == 0);
        assert(chonk_model_slot_get_mtp_ckpt(m, 0u, mpp, 4u, &mnfull, mtp_ph) == 0 && mnfull == 1u);
        assert(chonk_model_export_mtp_kv_pages(m, mpp, 1u, mkv_buf) == 0);

        /* Advance slot 0 by token 64 -> reference logits */
        uint32_t s0 = 0u;
        assert(chonk_model_decode_batch(m, &s0, &p65[64], 1u, ref65, NULL) == 0);
        assert_logits_finite(ref65, M_VOCAB);

        /* (a) Zero-copy CoW attach_pages + attach_mtp_ckpt on slot 1 -> exact parity! */
        assert(chonk_model_slot_attach_pages(m, 1u, pp, 1u, gdp_buf) == 0);
        assert(chonk_model_slot_attach_mtp_ckpt(m, 1u, mpp, 1u, mtp_ph) == 0);
        uint32_t s1 = 1u;
        float cow_lg[M_VOCAB];
        assert(chonk_model_decode_batch(m, &s1, &p65[64], 1u, cow_lg, NULL) == 0);
        assert(max_abs_diff(cow_lg, ref65, M_VOCAB) < 1e-5f);

        /* (b) Streaming alloc_kv + write_kv_pages + import_gdp + streaming MTP restore on slot 2! */
        assert(chonk_model_slot_alloc_kv(m, 2u, 1u) == 0);
        assert(chonk_model_slot_write_kv_pages(m, 2u, 0u, 1u, kv_buf2) == 0);
        assert(chonk_model_slot_import_gdp(m, 2u, gdp_buf) == 0);
        assert(chonk_model_slot_alloc_mtp_kv(m, 2u, 1u) == 0);
        assert(chonk_model_slot_write_mtp_kv_pages(m, 2u, 0u, 1u, mkv_buf) == 0);
        assert(chonk_model_slot_set_mtp_pending_h(m, 2u, mtp_ph) == 0);
        uint32_t s2 = 2u;
        float stream_lg[M_VOCAB];
        assert(chonk_model_decode_batch(m, &s2, &p65[64], 1u, stream_lg, NULL) == 0);
        assert(max_abs_diff(stream_lg, ref65, M_VOCAB) < 1e-5f);

        /* (c) Legacy contiguous import_kv + import_mtp_ckpt on slot 2 -> exact parity! */
        assert(chonk_model_slot_import_kv(m, 2u, 1u, kv_buf) == 0);
        assert(chonk_model_slot_import_gdp(m, 2u, gdp_buf) == 0);
        assert(chonk_model_slot_import_mtp_ckpt(m, 2u, 1u, mkv_buf, mtp_ph) == 0);
        assert(chonk_model_decode_batch(m, &s2, &p65[64], 1u, stream_lg, NULL) == 0);
        assert(max_abs_diff(stream_lg, ref65, M_VOCAB) < 1e-5f);

        free(gdp_buf); free(kv_buf); free(kv_buf2); free(mkv_buf);
    }

    /* 6. Native MTP solo + batched draft / draft_sparse / verify / commit / sync! */
    {
        chonk_model_reset_state(m);
        float lg_pf[M_VOCAB];
        assert(chonk_model_forward_mtp_prefill(m, prompt20, 20u, lg_pf, NULL) == 0);
        int32_t id_last = chonk_model_logit_argmax(m, 0u);
        uint64_t rng = 0x12345678ULL;
        int32_t drafts[CHONK_MTP_MAX_K];
        float dprobs[CHONK_MTP_MAX_K * M_VOCAB];
        int nd = chonk_model_mtp_draft(m, id_last, 2u, 0.8f, 0.0f, &rng, drafts, dprobs, NULL);
        assert(nd == 2);
        float vlg[(CHONK_MTP_MAX_K + 1u) * M_VOCAB];
        assert(chonk_model_mtp_verify(m, id_last, drafts, (uint32_t)nd, vlg, NULL) == 0);
        assert_logits_finite(vlg, (uint32_t)(nd + 1) * M_VOCAB);
        /* Commit with partial acceptance (n_acc = 1 -> rollback draft[1])! */
        assert(chonk_model_mtp_commit(m, 1u, drafts, NULL) == 0);
        assert(chonk_model_slot_seq_pos(m, 0u) == 22u);

        /* Sparse draft on slot 0 */
        chonk_sparse_dist_t sd[CHONK_MTP_MAX_K];
        nd = chonk_model_slot_mtp_draft_sparse(m, 0u, drafts[0], 2u, 0.8f, 0.0f, &rng,
                                               drafts, sd, NULL, NULL);
        assert(nd == 2 && sd[0].n > 0);
        assert(chonk_model_slot_mtp_verify(m, 0u, drafts[0], drafts, 2u, vlg, NULL) == 0);
        assert(chonk_model_slot_mtp_commit(m, 0u, 0u, drafts, NULL) == 0);

        /* Batched multi-slot MTP: slot 0 (k=2) + slot 1 (k=0 piggyback) */
        assert(chonk_model_slot_mtp_prefill(m, 1u, prompt20, 20u, lg_pf, NULL) == 0);
        uint32_t bsids[2] = { 0u, 1u };
        int32_t  blast[2] = { 5, 7 };
        uint32_t bkreq[2] = { 2u, 0u };
        float    btemp[2] = { 0.0f, 0.0f };
        uint64_t brng[2]  = { 0x111ULL, 0x222ULL };
        int32_t  bdrafts[2u * CHONK_MTP_MAX_K] = {0};
        uint32_t bnd[2] = {0}, bpoff[2] = {0}, broff[2] = {0};
        uint8_t  bstep0[2] = {0};
        assert(chonk_model_mtp_draft_batch(m, bsids, blast, bkreq, btemp, 0.0f, brng, 2u,
                                           bdrafts, bnd, bstep0, NULL, bpoff, NULL) == 0);
        assert(bnd[0] == 2u && bnd[1] == 0u);
        float bvlg[CHONK_MTP_BATCH_MAX_T * M_VOCAB];
        assert(chonk_model_mtp_verify_batch(m, bsids, blast, bdrafts, bnd, 2u, bvlg, broff, NULL) == 0);
        uint32_t bnacc[2] = { 1u, 0u };
        uint8_t  bsync[2] = { 1u, 1u };
        assert(chonk_model_mtp_commit_batch(m, bsids, blast, bdrafts, bnacc, bstep0, bsync, 2u, NULL) == 0);

        /* Batched sparse draft + sync_after_batch */
        btemp[0] = 0.8f;
        chonk_sparse_dist_t bsd[CHONK_MTP_MAX_K];
        assert(chonk_model_mtp_draft_batch_sparse(m, bsids, blast, bkreq, btemp, 0.0f, brng, 2u,
                                                  bdrafts, bnd, bstep0, bsd, NULL, bpoff, NULL) == 0);
        assert(chonk_model_mtp_verify_batch(m, bsids, blast, bdrafts, bnd, 2u, bvlg, broff, NULL) == 0);
        assert(chonk_model_mtp_commit_batch(m, bsids, blast, bdrafts, bnacc, bstep0, bsync, 2u, NULL) == 0);
        float dblg[2u * M_VOCAB];
        assert(chonk_model_decode_batch(m, bsids, blast, 2u, dblg, NULL) == 0);
        assert(chonk_model_mtp_sync_after_batch(m, bsids, blast, bsync, 2u) == 0);
    }

    /* 7. Real chonk_sched_create(m, ...) integration (exercises mbe_* adapters + streaming shelf!) */
    {
        chonk_model_reset_state(m);
        char sdir[] = "/tmp/chonk_test_model_shelf_XXXXXX";
        assert(mkdtemp(sdir) != NULL);
        chonk_shelf *sh = chonk_shelf_open(sdir, 64ULL * 1024ULL * 1024ULL, 0x9001ULL, 1u);
        assert(sh != NULL);

        chonk_sched_cfg_t scfg = {
            .n_main_slots        = 2u,
            .enable_utility_lane = true,
            .main_max_ctx        = 256u,
            .utility_max_ctx     = 128u,
            .enable_mtp          = true,
            .mtp_k               = 2u,
            .mtp_p_min           = 0.0f,
            .shelf               = sh,
        };
        chonk_sched_t *sc = chonk_sched_create(m, 63, &scfg);
        assert(sc != NULL);

        int32_t p70[70];
        for (int i = 0; i < 70; i++) p70[i] = (i * 3 + 5) % 60;
        sched_rec_t r1 = {0}, r_util = {0};
        chonk_sched_req_t rq1 = {
            .prompt_tokens = p70, .n_prompt = 70u, .max_tokens = 8u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_sched_tok, .user = &r1,
        };
        rq1.sampler.temp = 0.0f;
        chonk_sched_req_t rqu = {
            .prompt_tokens = p70, .n_prompt = 12u, .max_tokens = 4u,
            .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
            .on_token = on_sched_tok, .user = &r_util,
        };
        rqu.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq1, NULL) == CHONK_SCHED_OK);
        assert(chonk_sched_submit(sc, &rqu, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r1.done && r1.n == 8u);
        assert(r_util.done && r_util.n == 4u);

        /* Flush L1 -> L2 shelf, destroy scheduler, reboot fresh scheduler -> hit streaming L2! */
        assert(chonk_sched_flush_shelf(sc) >= 1u);
        chonk_sched_destroy(sc);

        chonk_sched_t *sc2 = chonk_sched_create(m, 63, &scfg);
        assert(sc2 != NULL);
        sched_rec_t r2 = {0};
        rq1.user = &r2;
        assert(chonk_sched_submit(sc2, &rq1, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc2) > 0) {}
        assert(r2.done && r2.n == 8u);
        assert(r2.src == CHONK_CACHE_L2_SHELF && r2.cache_read == 64u);
        assert(memcmp(r1.toks, r2.toks, 8u * sizeof(int32_t)) == 0);
        chonk_sched_destroy(sc2);

        chonk_shelf_close(sh);
        char rm_cmd[256];
        snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", sdir);
        assert(system(rm_cmd) == 0);
    }

    chonk_model_free(m);

    /* 8. --mirror byte-size guard (mismatch rejected) + 2-drive bit-exact forward parity */
    {
        char mirror_ok[]  = "/tmp/chonk_test_model_mirror_ok_XXXXXX";
        char mirror_bad[] = "/tmp/chonk_test_model_mirror_bad_XXXXXX";
        int fd_ok  = mkstemp(mirror_ok);  assert(fd_ok >= 0);  close(fd_ok);
        int fd_bad = mkstemp(mirror_bad); assert(fd_bad >= 0); close(fd_bad);

        FILE *src = fopen(trunk_path, "rb");
        FILE *fok = fopen(mirror_ok,  "wb");
        FILE *fbd = fopen(mirror_bad, "wb");
        assert(src && fok && fbd);
        uint8_t buf[4096];
        size_t nr;
        while ((nr = fread(buf, 1, sizeof(buf), src)) > 0) {
            assert(fwrite(buf, 1, nr, fok) == nr);
            assert(fwrite(buf, 1, nr, fbd) == nr);
        }
        uint8_t pad[16] = {0};
        assert(fwrite(pad, 1, sizeof(pad), fbd) == sizeof(pad));
        fclose(src);
        fclose(fok);
        fclose(fbd);

        chonk_model_cfg_t mcfg_bad = cfg;
        mcfg_bad.mtp_path    = NULL;
        mcfg_bad.mirror_path = mirror_bad;
        assert(chonk_model_load(&mcfg_bad) == NULL);

        chonk_model_cfg_t mcfg_ok = cfg;
        mcfg_ok.mtp_path    = NULL;
        mcfg_ok.mirror_path = mirror_ok;
        chonk_model_t *m2 = chonk_model_load(&mcfg_ok);
        assert(m2 != NULL);

        float lg_mir[M_VOCAB];
        assert(chonk_model_forward(m2, prompt20, 20u, lg_mir, NULL, NULL, NULL) == 0);
        assert(memcmp(lg_mir, lg0, sizeof(lg_mir)) == 0);

        chonk_desk_stats_t dst2 = {0};
        assert(chonk_model_desk_stats(m2, &dst2) == 0);
        assert(dst2.drive_reads[0] + dst2.drive_reads[1] > 0u);

        chonk_model_free(m2);
        unlink(mirror_ok);
        unlink(mirror_bad);
    }

    unlink(trunk_path);
    unlink(mtp_path);
    printf("test_model: ALL PASSED (synthetic 2L GDP+MoE+MQA+MTP Metal + real scheduler L2 streaming + 2-drive mirror)\n");
    return 0;
}
