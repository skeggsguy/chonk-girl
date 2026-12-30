/*
 * chonk_scheduler.c — Continuous-batching multi-session scheduler for chonky-girl.
 */

#include "chonk_scheduler.h"

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double sched_now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

#define CHONK_SCHED_MAX_QUEUE   64u
#define CHONK_SCHED_HIST_CAP    64u
#define CHONK_SCHED_SPILL_Q_CAP 16u

#define CHONK_SHELF_MTP_MAGIC 0x50544D43u /* "CMTP" */

typedef struct ram_ckpt {
    uint64_t  id;
    uint64_t  sibling_ckpt_id; /* paired prefill-end <-> decode-end ckpt of same turn */
    uint64_t  lru_stamp;
    uint32_t  n_pages;
    uint8_t   client_style;    /* 0=unknown, 1=keeps_reply (Anthropic), 2=strips_reply (OpenCode) */
    int32_t  *tokens;        /* [n_pages * 64] exact token prefix */
    void     *gdp_buf;       /* [gdp_state_bytes] FP32 GDP state  */
    uint32_t *ppages;        /* [n_pages] retained trunk KV pages (lazy L2 spill) */
    void     *kv_buf;        /* fallback eager KV buf only if !export_kv_pages    */
    uint32_t *mtp_ppages;    /* optional [n_pages] retained Layer-40 KV pages */
    float    *mtp_pending_h; /* optional [mtp_h_dim] Layer-40 pending_h       */
} ram_ckpt_t;

typedef struct sched_img_span {
    uint32_t  pos;
    uint32_t  n_tokens;
    uint32_t  dim;
    float    *embds;
} sched_img_span_t;

typedef struct sched_req_item {
    uint64_t               req_id;
    chonk_lane_t           lane;
    int32_t               *tokens;         /* dynamic: prompt + generated */
    uint32_t               tokens_cap;
    uint32_t               n_prompt;
    uint32_t               n_tokens;       /* total prompt + generated so far */
    uint8_t               *has_image_mask; /* optional [n_prompt] */
    sched_img_span_t      *image_spans;    /* optional owned vision spans */
    uint32_t               n_image_spans;
    uint32_t               max_tokens;
    uint32_t               generated;
    uint32_t               prefill_done;   /* prompt tokens already in KV/GDP */
    uint32_t               align_target;   /* optional mid-prefill ckpt boundary */
    uint32_t               cache_read_tokens;
    chonk_cache_source_t   cache_source;
    chonk_sampler_params_t sampler;
    chonk_rng_t            rng;
    uint64_t               mtp_rng;
    int32_t                stop_tokens[8];
    uint32_t               n_stop_tokens;
    int32_t                hist[CHONK_SCHED_HIST_CAP];
    int32_t                n_hist;
    int32_t                next_input_tok; /* last sampled token waiting for decode */
    bool                   has_next_tok;
    bool                   mtp_synced;     /* true if slot MTP Layer 40 KV is live */
    double                 mtp_accept_ema; /* per-request EMA (never globally kills MTP!) */
    uint32_t               mtp_cooldown;   /* steps to skip MTP before re-probing */
    uint32_t               mtp_rounds;     /* per-request MTP verify rounds executed */
    uint32_t               mtp_drafted;    /* per-request MTP draft tokens proposed  */
    uint32_t               mtp_accepted;   /* per-request MTP draft tokens accepted  */
    /* Latest exact 64-token page boundary captured during decode so finish_slot()
     * caches ~99% of generated assistant tokens even when cur_pos % 64 != 0! */
    uint32_t               dec_ckpt_n_full;
    void                  *dec_ckpt_gdp;       /* [gdp_state_bytes], lazy */
    float                 *dec_ckpt_mtp_h;     /* [mtp_h_dim], lazy       */
    bool                   dec_ckpt_mtp_valid;
    uint64_t               last_ckpt_id;       /* latest L1 ckpt saved by THIS req */
    uint32_t               last_ckpt_pages;    /* page count of last_ckpt_id       */
    uint64_t               parent_ckpt_id;     /* L1 ckpt restored on admission    */
    uint32_t               parent_ckpt_pages;  /* page count of parent_ckpt_id     */
    uint8_t                client_style;       /* 0=unknown, 1=keeps_reply, 2=strips_reply */
    _Atomic bool           cancelled;
    chonk_sched_mask_fn      mask_fn;
    chonk_sched_mtp_allow_fn mtp_allow_fn;
    chonk_sched_token_cb     on_token;
    void                  *user;
} sched_req_item_t;

typedef struct sched_slot {
    uint32_t          slot_id;
    chonk_lane_t      lane;
    uint32_t          max_ctx;
    sched_req_item_t *req; /* NULL when free */
    _Atomic uint32_t  pub_prefill_done;
    _Atomic uint32_t  pub_generated;
    _Atomic uint32_t  pub_seq_pos;
} sched_slot_t;

struct chonk_sched {
    chonk_sched_backend_t  be;
    chonk_sched_cfg_t      cfg;
    chonk_prefix_tree_t   *ptree;
    pthread_mutex_t        mu;

    uint32_t               n_slots;
    sched_slot_t           slots[CHONK_MAX_SLOTS];

    /* Per-lane FIFO queues of waiting requests. */
    sched_req_item_t      *q_main[CHONK_SCHED_MAX_QUEUE];
    uint32_t               q_main_len;
    sched_req_item_t      *q_util[CHONK_SCHED_MAX_QUEUE];
    uint32_t               q_util_len;

    /* L1 RAM FP32 GDP checkpoint pool (bounded LRU, spills to L2 shelf). */
    ram_ckpt_t            *ckpts;
    uint32_t               ckpt_count;
    uint32_t               ckpt_cap;
    uint64_t               next_ckpt_id;
    uint64_t               lru_clock;
    uint64_t               next_req_id;
    chonk_finish_cause_t   last_finish_cause;
    uint64_t               last_done_req_id;
    chonk_sched_req_stats_t last_done_req_stats;

    /* Scratch buffers for decoding/sampling (reused across steps). */
    float                 *logits_buf;      /* [max(n_slots, MTP_K+1) * vocab] */
    float                 *draft_probs_buf; /* [MTP_MAX_K * vocab] (overflow)  */
    chonk_sparse_dist_t   *draft_sparse;    /* [MTP_MAX_K] zero-memset sparse  */
    float                 *tgt_probs_buf;   /* [vocab]                         */
    uint8_t               *mask_buf;        /* [vocab]                         */
    void                  *tmp_gdp;         /* [gdp_state_bytes]               */

    /* Round-robin prefill/MTP cursors, layer-preemptible prefill state & stats. */
    uint32_t               prefill_rr;
    uint32_t               tiny_express_streak;
    uint32_t               mtp_rr;
    double                 pf_debt_ms;
    uint32_t               util_pf_wait;  /* main-active steps elapsed while utility waiting to prefill */
    uint32_t               util_dec_wait; /* main-active steps elapsed while utility waiting to decode  */
    int32_t                pf_active_slot;  /* -1 if none, else primary slot (or >=0 when pf_active_n > 0) */
    uint32_t               pf_active_n;     /* 0 = none, 1 = solo, 2..6 = ragged multi-slot batch */
    uint32_t               pf_active_slots[CHONK_MAX_SLOTS];
    uint32_t               pf_active_chunks[CHONK_MAX_SLOTS];
    uint8_t                pf_active_last[CHONK_MAX_SLOTS];
    uint8_t                pf_active_mtp[CHONK_MAX_SLOTS];
    int32_t               *pf_tok_buf;      /* [pf_tok_cap] packed tokens for ragged prefill */
    uint32_t               pf_tok_cap;
    chonk_sched_stats_t    stats;

    /* Dedicated background L2 SSD spill worker (2-queue handoff so chonk_kv_pool_t
     * is ONLY mutated on the scheduler thread — zero races, zero decode pauses!). */
    pthread_t              spill_thread;
    bool                   spill_thread_started;
    bool                   spill_stop;
    bool                   spill_busy;
    pthread_mutex_t        spill_mu;
    pthread_cond_t         spill_cv;
    pthread_cond_t         spill_done_cv;
    ram_ckpt_t             spill_pend[CHONK_SCHED_SPILL_Q_CAP];
    uint32_t               spill_pend_head;
    uint32_t               spill_pend_tail;
    uint32_t               spill_pend_count;
    ram_ckpt_t             spill_done[CHONK_SCHED_SPILL_Q_CAP];
    uint32_t               spill_done_count;
    uint64_t               spill_ok_count;
};

/* ------------------------------------------------------------------ */
/* Live chonk_model_t backend adapter                                  */
/* ------------------------------------------------------------------ */

static chonk_kv_pool_t *mbe_kv_pool(void *ctx) {
    return chonk_model_kv_pool((chonk_model_t *)ctx);
}
static chonk_kv_pool_t *mbe_mtp_kv_pool(void *ctx) {
    return chonk_model_mtp_kv_pool((chonk_model_t *)ctx);
}
static void mbe_slot_reset(void *ctx, uint32_t slot) {
    chonk_model_slot_reset((chonk_model_t *)ctx, slot);
}
static uint32_t mbe_slot_seq_pos(void *ctx, uint32_t slot) {
    return chonk_model_slot_seq_pos((const chonk_model_t *)ctx, slot);
}
static int mbe_slot_prefill(void *ctx, uint32_t slot, const int32_t *tokens,
                            uint32_t n_tokens, bool compute_logits,
                            float *out_logits_last) {
    return chonk_model_slot_forward_prefill((chonk_model_t *)ctx, slot, tokens,
                                            n_tokens, compute_logits,
                                            out_logits_last, NULL);
}
static int mbe_slot_prefill_slice(void *ctx, uint32_t slot, const int32_t *tokens,
                                  uint32_t n_tokens, bool compute_logits,
                                  bool with_mtp, double budget_ms,
                                  float *out_logits_last) {
    return chonk_model_slot_prefill_slice((chonk_model_t *)ctx, slot, tokens,
                                          n_tokens, compute_logits, with_mtp,
                                          budget_ms, out_logits_last, NULL);
}
static int mbe_prefill_batch_slice(void *ctx, const uint32_t *slot_ids,
                                   const int32_t *tokens_flat, const uint32_t *row_cnt,
                                   uint32_t B, const uint8_t *compute_logits,
                                   const uint8_t *with_mtp, double budget_ms,
                                   float *out_logits_flat) {
    return chonk_model_prefill_batch_slice((chonk_model_t *)ctx, slot_ids, tokens_flat,
                                           row_cnt, B, compute_logits, with_mtp,
                                           budget_ms, out_logits_flat, NULL);
}
static int mbe_slot_prefill_embd(void *ctx, uint32_t slot, const float *embds,
                                 uint32_t n_tokens, bool compute_logits,
                                 float *out_logits_last) {
    return chonk_model_slot_forward_prefill_embd((chonk_model_t *)ctx, slot, embds,
                                                 n_tokens, compute_logits,
                                                 out_logits_last, NULL);
}
static int mbe_slot_mtp_prefill_embd(void *ctx, uint32_t slot, const float *embds,
                                     uint32_t n_tokens, float *out_logits_last) {
    return chonk_model_slot_mtp_prefill_embd((chonk_model_t *)ctx, slot, embds,
                                             n_tokens, out_logits_last, NULL);
}
static int mbe_embed_tokens(void *ctx, const int32_t *tokens, uint32_t n_tokens,
                            float *out_embds) {
    return chonk_model_embed_tokens((const chonk_model_t *)ctx, tokens,
                                    n_tokens, out_embds);
}
static int mbe_decode_batch(void *ctx, const uint32_t *slot_ids,
                            const int32_t *tokens, uint32_t B,
                            float *out_logits_flat) {
    return chonk_model_decode_batch((chonk_model_t *)ctx, slot_ids, tokens, B,
                                    out_logits_flat, NULL);
}
static int mbe_export_gdp(void *ctx, uint32_t slot, void *out_gdp) {
    return chonk_model_slot_export_gdp((const chonk_model_t *)ctx, slot, out_gdp);
}
static int mbe_import_gdp(void *ctx, uint32_t slot, const void *gdp_buf) {
    return chonk_model_slot_import_gdp((chonk_model_t *)ctx, slot, gdp_buf);
}
static int mbe_get_pages(void *ctx, uint32_t slot, uint32_t *out_ppages,
                         uint32_t max_pages, uint32_t *out_n_full) {
    return chonk_model_slot_get_pages((const chonk_model_t *)ctx, slot,
                                      out_ppages, max_pages, out_n_full);
}
static int mbe_attach_pages(void *ctx, uint32_t slot, const uint32_t *ppages,
                            uint32_t n_pages, const void *gdp_ckpt) {
    return chonk_model_slot_attach_pages((chonk_model_t *)ctx, slot,
                                         ppages, n_pages, gdp_ckpt);
}
static int mbe_export_kv(void *ctx, uint32_t slot, uint32_t n_pages, void *out_kv) {
    return chonk_model_slot_export_kv((const chonk_model_t *)ctx, slot, n_pages, out_kv);
}
static int mbe_import_kv(void *ctx, uint32_t slot, uint32_t n_pages, const void *kv_buf) {
    return chonk_model_slot_import_kv((chonk_model_t *)ctx, slot, n_pages, kv_buf);
}
static int mbe_alloc_kv(void *ctx, uint32_t slot, uint32_t n_pages) {
    return chonk_model_slot_alloc_kv((chonk_model_t *)ctx, slot, n_pages);
}
static int mbe_write_kv_pages(void *ctx, uint32_t slot, uint32_t start_page,
                              uint32_t n_pages, const void *kv_buf) {
    return chonk_model_slot_write_kv_pages((chonk_model_t *)ctx, slot, start_page,
                                           n_pages, kv_buf);
}
static int mbe_mtp_prefill(void *ctx, uint32_t slot, const int32_t *tokens,
                           uint32_t n_tokens, float *out_logits_last) {
    return chonk_model_slot_mtp_prefill((chonk_model_t *)ctx, slot, tokens,
                                        n_tokens, out_logits_last, NULL);
}
static int mbe_mtp_draft(void *ctx, uint32_t slot, int32_t id_last, uint32_t K,
                         float temp, float p_min, uint64_t *rng_state,
                         int32_t *out_draft_ids, float *out_draft_probs_flat) {
    return chonk_model_slot_mtp_draft((chonk_model_t *)ctx, slot, id_last, K, temp, p_min,
                                      rng_state, out_draft_ids, out_draft_probs_flat, NULL);
}
static int mbe_mtp_verify(void *ctx, uint32_t slot, int32_t id_last,
                          const int32_t *draft_ids, uint32_t n_draft,
                          float *out_logits_all) {
    return chonk_model_slot_mtp_verify((chonk_model_t *)ctx, slot, id_last, draft_ids,
                                       n_draft, out_logits_all, NULL);
}
static int mbe_mtp_commit(void *ctx, uint32_t slot, uint32_t n_acc,
                          const int32_t *draft_ids) {
    return chonk_model_slot_mtp_commit((chonk_model_t *)ctx, slot, n_acc, draft_ids, NULL);
}
static int mbe_mtp_sync_after_batch(void *ctx, const uint32_t *slot_ids,
                                    const int32_t *tokens, const uint8_t *sync_mask,
                                    uint32_t B) {
    return chonk_model_mtp_sync_after_batch((chonk_model_t *)ctx, slot_ids, tokens,
                                            sync_mask, B);
}
static int mbe_mtp_draft_batch(void *ctx, const uint32_t *slot_ids,
                               const int32_t *id_last, const uint32_t *k_req,
                               const float *temp, float p_min, uint64_t *rng_states,
                               uint32_t B, int32_t *out_draft_ids,
                               uint32_t *out_n_draft, uint8_t *out_did_step0,
                               float *out_draft_probs_flat, uint32_t *out_prob_off) {
    return chonk_model_mtp_draft_batch((chonk_model_t *)ctx, slot_ids, id_last, k_req,
                                       temp, p_min, rng_states, B, out_draft_ids,
                                       out_n_draft, out_did_step0, out_draft_probs_flat,
                                       out_prob_off, NULL);
}
static int mbe_mtp_verify_batch(void *ctx, const uint32_t *slot_ids,
                                const int32_t *id_last, const int32_t *draft_ids_flat,
                                const uint32_t *n_draft, uint32_t B,
                                float *out_logits_all, uint32_t *out_row_off) {
    return chonk_model_mtp_verify_batch((chonk_model_t *)ctx, slot_ids, id_last,
                                        draft_ids_flat, n_draft, B, out_logits_all,
                                        out_row_off, NULL);
}
static int mbe_mtp_commit_batch(void *ctx, const uint32_t *slot_ids,
                                const int32_t *id_last, const int32_t *draft_ids_flat,
                                const uint32_t *n_acc, const uint8_t *did_step0,
                                const uint8_t *sync_mask, uint32_t B) {
    return chonk_model_mtp_commit_batch((chonk_model_t *)ctx, slot_ids, id_last,
                                        draft_ids_flat, n_acc, did_step0, sync_mask,
                                        B, NULL);
}
static int mbe_get_mtp_ckpt(void *ctx, uint32_t slot, uint32_t *out_ppages,
                            uint32_t max_pages, uint32_t *out_n_full,
                            float *out_pending_h) {
    return chonk_model_slot_get_mtp_ckpt((const chonk_model_t *)ctx, slot, out_ppages,
                                         max_pages, out_n_full, out_pending_h);
}
static int mbe_attach_mtp_ckpt(void *ctx, uint32_t slot, const uint32_t *ppages,
                               uint32_t n_pages, const float *pending_h) {
    return chonk_model_slot_attach_mtp_ckpt((chonk_model_t *)ctx, slot, ppages,
                                            n_pages, pending_h);
}
static int mbe_export_kv_pages(void *ctx, const uint32_t *ppages,
                               uint32_t n_pages, void *out_kv) {
    return chonk_model_export_kv_pages((const chonk_model_t *)ctx, ppages, n_pages, out_kv);
}
static int mbe_export_mtp_kv_pages(void *ctx, const uint32_t *ppages,
                                   uint32_t n_pages, void *out_kv) {
    return chonk_model_export_mtp_kv_pages((const chonk_model_t *)ctx, ppages, n_pages, out_kv);
}
static int mbe_import_mtp_ckpt(void *ctx, uint32_t slot, uint32_t n_pages,
                               const void *kv_buf, const float *pending_h) {
    return chonk_model_slot_import_mtp_ckpt((chonk_model_t *)ctx, slot, n_pages, kv_buf, pending_h);
}
static int mbe_alloc_mtp_kv(void *ctx, uint32_t slot, uint32_t n_pages) {
    return chonk_model_slot_alloc_mtp_kv((chonk_model_t *)ctx, slot, n_pages);
}
static int mbe_write_mtp_kv_pages(void *ctx, uint32_t slot, uint32_t start_page,
                                  uint32_t n_pages, const void *kv_buf) {
    return chonk_model_slot_write_mtp_kv_pages((chonk_model_t *)ctx, slot, start_page,
                                               n_pages, kv_buf);
}
static int mbe_set_mtp_pending_h(void *ctx, uint32_t slot, const float *pending_h) {
    return chonk_model_slot_set_mtp_pending_h((chonk_model_t *)ctx, slot, pending_h);
}
static const float *mbe_logits_ptr(void *ctx) {
    return chonk_model_logits_ptr((const chonk_model_t *)ctx);
}
static int32_t mbe_logit_argmax(void *ctx, uint32_t row) {
    return chonk_model_logit_argmax((const chonk_model_t *)ctx, row);
}
static int mbe_logit_stats(void *ctx, uint32_t row, chonk_logit_hint_t *out_hint) {
    return chonk_model_logit_stats((const chonk_model_t *)ctx, row, out_hint);
}
static int mbe_mtp_draft_sparse(void *ctx, uint32_t slot, int32_t id_last, uint32_t K,
                                float temp, float p_min, uint64_t *rng_state,
                                int32_t *out_draft_ids, chonk_sparse_dist_t *out_sparse,
                                float *out_draft_probs_flat) {
    return chonk_model_slot_mtp_draft_sparse((chonk_model_t *)ctx, slot, id_last, K, temp, p_min,
                                             rng_state, out_draft_ids, out_sparse,
                                             out_draft_probs_flat, NULL);
}
static int mbe_mtp_draft_batch_sparse(void *ctx, const uint32_t *slot_ids,
                                      const int32_t *id_last, const uint32_t *k_req,
                                      const float *temp, float p_min, uint64_t *rng_states,
                                      uint32_t B, int32_t *out_draft_ids,
                                      uint32_t *out_n_draft, uint8_t *out_did_step0,
                                      chonk_sparse_dist_t *out_sparse,
                                      float *out_draft_probs_flat, uint32_t *out_prob_off) {
    return chonk_model_mtp_draft_batch_sparse((chonk_model_t *)ctx, slot_ids, id_last, k_req,
                                              temp, p_min, rng_states, B, out_draft_ids,
                                              out_n_draft, out_did_step0, out_sparse,
                                              out_draft_probs_flat, out_prob_off, NULL);
}

/* ------------------------------------------------------------------ */
/* Helpers: request item, L1 checkpoints, L2 shelf spill               */
/* ------------------------------------------------------------------ */

static void req_item_free(sched_req_item_t *r) {
    if (!r) return;
    free(r->tokens);
    free(r->has_image_mask);
    free(r->dec_ckpt_gdp);
    free(r->dec_ckpt_mtp_h);
    if (r->image_spans) {
        for (uint32_t i = 0; i < r->n_image_spans; i++) free(r->image_spans[i].embds);
        free(r->image_spans);
    }
    free(r);
}

static bool req_push_token(sched_req_item_t *r, int32_t tok) {
    if (r->n_tokens >= r->tokens_cap) {
        uint32_t ncap = r->tokens_cap ? r->tokens_cap * 2u : 256u;
        int32_t *nt = (int32_t *)realloc(r->tokens, (size_t)ncap * sizeof(int32_t));
        if (!nt) return false;
        r->tokens = nt;
        r->tokens_cap = ncap;
    }
    r->tokens[r->n_tokens++] = tok;
    if (r->n_hist < (int32_t)CHONK_SCHED_HIST_CAP) {
        r->hist[r->n_hist++] = tok;
    } else {
        memmove(r->hist, r->hist + 1, (CHONK_SCHED_HIST_CAP - 1u) * sizeof(int32_t));
        r->hist[CHONK_SCHED_HIST_CAP - 1u] = tok;
    }
    return true;
}

static bool req_is_stop_token(const sched_req_item_t *r, int32_t tok, int32_t eos) {
    if (tok == eos) return true;
    for (uint32_t i = 0; i < r->n_stop_tokens; i++) {
        if (r->stop_tokens[i] == tok) return true;
    }
    return false;
}

static void ckpt_free_entry(chonk_sched_t *s, ram_ckpt_t *c) {
    if (c->ppages && s && s->be.kv_pool) {
        chonk_kv_pool_t *kvp = s->be.kv_pool(s->be.ctx);
        if (kvp) {
            for (uint32_t p = 0; p < c->n_pages; p++) {
                chonk_kv_pool_release(kvp, c->ppages[p]);
            }
            (void)chonk_kv_pool_shrink_idle_slabs(kvp);
        }
    }
    if (c->mtp_ppages && s && s->be.mtp_kv_pool) {
        chonk_kv_pool_t *mkvp = s->be.mtp_kv_pool(s->be.ctx);
        if (mkvp) {
            for (uint32_t p = 0; p < c->n_pages; p++) {
                chonk_kv_pool_release(mkvp, c->mtp_ppages[p]);
            }
            (void)chonk_kv_pool_shrink_idle_slabs(mkvp);
        }
    }
    free(c->ppages);
    free(c->mtp_ppages);
    free(c->mtp_pending_h);
    free(c->tokens);
    free(c->gdp_buf);
    free(c->kv_buf);
    memset(c, 0, sizeof(*c));
}

typedef int (*sched_export_pages_fn)(void *ctx, const uint32_t *ppages,
                                     uint32_t n_pages, void *out_kv);

typedef struct {
    chonk_sched_t *s;
    const uint32_t *ppages;
    uint32_t n_pages;
    size_t page_bytes;
    sched_export_pages_fn export_fn;
    uint8_t *page_buf;
    uint32_t cached_page;
    bool cached_valid;
} sched_page_export_t;

static int sched_page_export_init(sched_page_export_t *c) {
    if (!c->s || !c->ppages || c->n_pages == 0 || c->page_bytes == 0 || !c->export_fn)
        return -1;
    if (c->page_bytes > UINT64_MAX / c->n_pages)
        return -1;
    c->page_buf = malloc(c->page_bytes);
    c->cached_valid = false;
    return c->page_buf ? 0 : -1;
}

static void sched_page_export_destroy(sched_page_export_t *c) {
    free(c->page_buf);
    c->page_buf = NULL;
}

/* Export exactly one cached page at a time. A chunk may begin or end in the
 * middle of a page; the cached remainder avoids reading that page twice. */
static int sched_page_export_read(void *opaque, uint64_t off, void *dst, size_t len) {
    sched_page_export_t *c = opaque;
    uint64_t total = (uint64_t)c->n_pages * c->page_bytes;
    if (off > total || (uint64_t)len > total - off)
        return -1;
    size_t done = 0;
    while (done < len) {
        uint64_t pos = off + done;
        uint32_t page = (uint32_t)(pos / c->page_bytes);
        size_t within = (size_t)(pos % c->page_bytes);
        size_t take = c->page_bytes - within;
        if (take > len - done)
            take = len - done;
        if (!c->cached_valid || c->cached_page != page) {
            if (c->export_fn(c->s->be.ctx, c->ppages + page, 1, c->page_buf) != 0)
                return -1;
            c->cached_page = page;
            c->cached_valid = true;
        }
        memcpy((uint8_t *)dst + done, c->page_buf + within, take);
        done += take;
    }
    return 0;
}

typedef struct {
    sched_page_export_t pages;
    uint8_t *prefix;
    size_t prefix_bytes;
} sched_mtp_spill_t;

static int sched_mtp_spill_read(void *opaque, uint64_t off, void *dst, size_t len) {
    sched_mtp_spill_t *c = opaque;
    uint64_t total = (uint64_t)c->prefix_bytes +
                     (uint64_t)c->pages.n_pages * c->pages.page_bytes;
    if (off > total || (uint64_t)len > total - off)
        return -1;
    size_t done = 0;
    while (done < len) {
        uint64_t pos = off + done;
        if (pos < c->prefix_bytes) {
            size_t take = c->prefix_bytes - (size_t)pos;
            if (take > len - done)
                take = len - done;
            memcpy((uint8_t *)dst + done, c->prefix + pos, take);
            done += take;
        } else {
            size_t take = len - done;
            if (sched_page_export_read(&c->pages, pos - c->prefix_bytes,
                                       (uint8_t *)dst + done, take) != 0)
                return -1;
            done += take;
        }
    }
    return 0;
}

static bool ckpt_spill_to_shelf_stream(chonk_sched_t *s, const ram_ckpt_t *c) {
    uint32_t n_tok = c->n_pages * CHONK_KV_PAGE_TOKENS;
    uint64_t kv_sz = (uint64_t)c->n_pages * (uint64_t)s->be.kv_page_bytes;
    if (kv_sz == 0 || s->be.kv_page_bytes == 0)
        return false;

    sched_page_export_t kv = {0};
    kv.s = s;
    kv.ppages = c->ppages;
    kv.n_pages = c->n_pages;
    kv.page_bytes = s->be.kv_page_bytes;
    kv.export_fn = s->be.export_kv_pages;
    if (sched_page_export_init(&kv) != 0)
        return false;

    sched_mtp_spill_t mtp = {0};
    uint64_t mtp_sz = 0;
    if (c->mtp_ppages && c->mtp_pending_h && s->be.export_mtp_kv_pages &&
        s->be.mtp_kv_page_bytes > 0 && s->be.mtp_h_dim > 0) {
        size_t hdr_sz = 2u * sizeof(uint32_t);
        size_t h_sz = (size_t)s->be.mtp_h_dim * sizeof(float);
        if (h_sz > SIZE_MAX - hdr_sz ||
            (size_t)c->n_pages > SIZE_MAX / s->be.mtp_kv_page_bytes)
            goto fail;
        size_t prefix_bytes = hdr_sz + h_sz;
        size_t mkv_sz = (size_t)c->n_pages * s->be.mtp_kv_page_bytes;
        mtp.prefix = malloc(prefix_bytes);
        if (!mtp.prefix)
            goto fail;
        mtp.prefix_bytes = prefix_bytes;
        mtp.pages.s = s;
        mtp.pages.ppages = c->mtp_ppages;
        mtp.pages.n_pages = c->n_pages;
        mtp.pages.page_bytes = s->be.mtp_kv_page_bytes;
        mtp.pages.export_fn = s->be.export_mtp_kv_pages;
        if (sched_page_export_init(&mtp.pages) != 0)
            goto fail;
        uint32_t hdr[2] = { CHONK_SHELF_MTP_MAGIC, c->n_pages };
        memcpy(mtp.prefix, hdr, hdr_sz);
        memcpy(mtp.prefix + hdr_sz, c->mtp_pending_h, h_sz);
        mtp_sz = (uint64_t)prefix_bytes + mkv_sz;
    }

    bool ok = chonk_shelf_put_stream(s->cfg.shelf, c->tokens, n_tok,
                                     c->gdp_buf, (uint64_t)s->be.gdp_state_bytes,
                                     kv_sz, sched_page_export_read, &kv,
                                     mtp_sz, mtp_sz ? sched_mtp_spill_read : NULL,
                                     &mtp) == CHONK_SHELF_OK;
    sched_page_export_destroy(&mtp.pages);
    free(mtp.prefix);
    sched_page_export_destroy(&kv);
    return ok;

fail:
    sched_page_export_destroy(&mtp.pages);
    free(mtp.prefix);
    sched_page_export_destroy(&kv);
    return false;
}

static bool ckpt_spill_to_shelf_io(chonk_sched_t *s, const ram_ckpt_t *c) {
    if (!s->cfg.shelf || !c || !c->tokens || !c->gdp_buf || c->n_pages == 0) return false;
    if (c->ppages && s->be.export_kv_pages)
        return ckpt_spill_to_shelf_stream(s, c);

    uint32_t n_tok = c->n_pages * CHONK_KV_PAGE_TOKENS;
    uint64_t kv_sz = (uint64_t)c->n_pages * (uint64_t)s->be.kv_page_bytes;
    if (kv_sz == 0 || !c->kv_buf) return false;

    /* Optional Layer-40 MTP KV + pending_h persistence for eager-KV backends. */
    void *mtp_tmp = NULL;
    uint64_t mtp_sz = 0;
    if (c->mtp_ppages && c->mtp_pending_h && s->be.export_mtp_kv_pages &&
        s->be.mtp_kv_page_bytes > 0 && s->be.mtp_h_dim > 0) {
        size_t hdr_sz = 2u * sizeof(uint32_t);
        size_t h_sz   = (size_t)s->be.mtp_h_dim * sizeof(float);
        size_t mkv_sz = (size_t)c->n_pages * s->be.mtp_kv_page_bytes;
        mtp_tmp = malloc(hdr_sz + h_sz + mkv_sz);
        if (mtp_tmp) {
            uint32_t *hdr = (uint32_t *)mtp_tmp;
            hdr[0] = CHONK_SHELF_MTP_MAGIC;
            hdr[1] = c->n_pages;
            memcpy((uint8_t *)mtp_tmp + hdr_sz, c->mtp_pending_h, h_sz);
            if (s->be.export_mtp_kv_pages(s->be.ctx, c->mtp_ppages, c->n_pages,
                                          (uint8_t *)mtp_tmp + hdr_sz + h_sz) == 0) {
                mtp_sz = (uint64_t)(hdr_sz + h_sz + mkv_sz);
            } else {
                free(mtp_tmp);
                mtp_tmp = NULL;
            }
        }
    }

    bool ok = (chonk_shelf_put(s->cfg.shelf, c->tokens, n_tok,
                               c->gdp_buf, (uint64_t)s->be.gdp_state_bytes,
                               c->kv_buf, kv_sz, mtp_tmp, mtp_sz) == CHONK_SHELF_OK);
    free(mtp_tmp);
    return ok;
}

static void ckpt_spill_to_shelf_sync(chonk_sched_t *s, const ram_ckpt_t *c) {
    if (ckpt_spill_to_shelf_io(s, c)) {
        pthread_mutex_lock(&s->mu);
        s->stats.shelf_spills++;
        pthread_mutex_unlock(&s->mu);
    }
}

static void *spill_worker_main(void *arg) {
    chonk_sched_t *s = (chonk_sched_t *)arg;
    for (;;) {
        pthread_mutex_lock(&s->spill_mu);
        while (s->spill_pend_count == 0u && !s->spill_stop) {
            pthread_cond_wait(&s->spill_cv, &s->spill_mu);
        }
        if (s->spill_pend_count == 0u && s->spill_stop) {
            pthread_mutex_unlock(&s->spill_mu);
            break;
        }
        ram_ckpt_t job = s->spill_pend[s->spill_pend_head];
        memset(&s->spill_pend[s->spill_pend_head], 0, sizeof(job));
        s->spill_pend_head = (s->spill_pend_head + 1u) % CHONK_SCHED_SPILL_Q_CAP;
        s->spill_pend_count--;
        s->spill_busy = true;
        pthread_mutex_unlock(&s->spill_mu);

        bool ok = ckpt_spill_to_shelf_io(s, &job);

        pthread_mutex_lock(&s->spill_mu);
        if (ok) s->spill_ok_count++;
        /* spill_done has capacity CHONK_SCHED_SPILL_Q_CAP and enqueue enforces
         * (pend + done + busy <= CAP), so spill_done_count < CAP always holds. */
        if (s->spill_done_count < CHONK_SCHED_SPILL_Q_CAP) {
            s->spill_done[s->spill_done_count++] = job;
        }
        s->spill_busy = false;
        pthread_cond_broadcast(&s->spill_done_cv);
        pthread_mutex_unlock(&s->spill_mu);
    }
    return NULL;
}

/* Reap completed background spill jobs on the scheduler thread so KV page
 * refcounts and slab shrinking remain 100% single-threaded! */
static void reap_completed_spills(chonk_sched_t *s) {
    if (!s || !s->spill_thread_started) return;
    ram_ckpt_t done_local[CHONK_SCHED_SPILL_Q_CAP];
    uint32_t   n_done = 0u;
    uint64_t   ok_add = 0u;

    pthread_mutex_lock(&s->spill_mu);
    n_done = s->spill_done_count;
    if (n_done > 0u) {
        memcpy(done_local, s->spill_done, (size_t)n_done * sizeof(ram_ckpt_t));
        memset(s->spill_done, 0, (size_t)n_done * sizeof(ram_ckpt_t));
        s->spill_done_count = 0u;
    }
    ok_add = s->spill_ok_count;
    s->spill_ok_count = 0u;
    pthread_mutex_unlock(&s->spill_mu);

    for (uint32_t i = 0; i < n_done; i++) {
        ckpt_free_entry(s, &done_local[i]);
    }
    if (n_done > 0u) {
        if (s->ptree) (void)chonk_prefix_prune_dead_leaves(s->ptree);
        if (s->be.kv_pool) {
            chonk_kv_pool_t *kvp = s->be.kv_pool(s->be.ctx);
            if (kvp) (void)chonk_kv_pool_shrink_idle_slabs(kvp);
        }
        if (s->be.mtp_kv_pool) {
            chonk_kv_pool_t *mkvp = s->be.mtp_kv_pool(s->be.ctx);
            if (mkvp) (void)chonk_kv_pool_shrink_idle_slabs(mkvp);
        }
    }
    if (ok_add > 0u) {
        pthread_mutex_lock(&s->mu);
        s->stats.shelf_spills += ok_add;
        pthread_mutex_unlock(&s->mu);
    }
}

static bool has_inflight_spills(chonk_sched_t *s) {
    if (!s || !s->spill_thread_started) return false;
    pthread_mutex_lock(&s->spill_mu);
    bool any = (s->spill_pend_count > 0u || s->spill_busy || s->spill_done_count > 0u);
    pthread_mutex_unlock(&s->spill_mu);
    return any;
}

static void drain_async_spills(chonk_sched_t *s) {
    if (!s || !s->spill_thread_started) return;
    pthread_mutex_lock(&s->spill_mu);
    while (s->spill_pend_count > 0u || s->spill_busy) {
        pthread_cond_wait(&s->spill_done_cv, &s->spill_mu);
    }
    pthread_mutex_unlock(&s->spill_mu);
    reap_completed_spills(s);
}

/* Transfer ownership of *c to the background spill worker (or spill sync if
 * the queue is full). Always leaves *c zeroed so caller must not free it. */
static void enqueue_async_spill_take(chonk_sched_t *s, ram_ckpt_t *c) {
    if (!s->cfg.shelf || !c || !c->tokens || !c->gdp_buf || c->n_pages == 0) {
        ckpt_free_entry(s, c);
        return;
    }
    if (!s->spill_thread_started) {
        ckpt_spill_to_shelf_sync(s, c);
        ckpt_free_entry(s, c);
        return;
    }
    reap_completed_spills(s);
    pthread_mutex_lock(&s->spill_mu);
    uint32_t total_live = s->spill_pend_count + s->spill_done_count + (s->spill_busy ? 1u : 0u);
    if (total_live < CHONK_SCHED_SPILL_Q_CAP) {
        s->spill_pend[s->spill_pend_tail] = *c;
        memset(c, 0, sizeof(*c));
        s->spill_pend_tail = (s->spill_pend_tail + 1u) % CHONK_SCHED_SPILL_Q_CAP;
        s->spill_pend_count++;
        pthread_cond_signal(&s->spill_cv);
        pthread_mutex_unlock(&s->spill_mu);
        return;
    }
    pthread_mutex_unlock(&s->spill_mu);
    /* Backpressure fallback if >16 spills are queued simultaneously. */
    ckpt_spill_to_shelf_sync(s, c);
    ckpt_free_entry(s, c);
}

static ram_ckpt_t *ckpt_find_notouch(chonk_sched_t *s, uint64_t id) {
    if (!s || id == 0) return NULL;
    for (uint32_t i = 0; i < s->ckpt_count; i++) {
        if (s->ckpts[i].id == id) return &s->ckpts[i];
    }
    return NULL;
}

static ram_ckpt_t *ckpt_find(chonk_sched_t *s, uint64_t id) {
    ram_ckpt_t *ck = ckpt_find_notouch(s, id);
    if (ck) {
        ck->lru_stamp = ++s->lru_clock;
    }
    return ck;
}

static uint64_t ckpt_pair_lru(chonk_sched_t *s, const ram_ckpt_t *ck) {
    uint64_t stamp = ck->lru_stamp;
    if (ck->sibling_ckpt_id != 0) {
        ram_ckpt_t *sib = ckpt_find_notouch(s, ck->sibling_ckpt_id);
        if (sib && sib->lru_stamp > stamp) stamp = sib->lru_stamp;
    }
    return stamp;
}

static void ckpt_unlink_sibling(chonk_sched_t *s, uint64_t removed_id) {
    if (!s || removed_id == 0) return;
    for (uint32_t i = 0; i < s->ckpt_count; i++) {
        if (s->ckpts[i].sibling_ckpt_id == removed_id) {
            s->ckpts[i].sibling_ckpt_id = 0;
        }
    }
}

static bool ckpt_take_by_id(chonk_sched_t *s, uint64_t id, ram_ckpt_t *out) {
    if (!s || id == 0) return false;
    for (uint32_t i = 0; i < s->ckpt_count; i++) {
        if (s->ckpts[i].id == id) {
            *out = s->ckpts[i];
            if (i + 1u < s->ckpt_count) {
                s->ckpts[i] = s->ckpts[s->ckpt_count - 1u];
            }
            s->ckpt_count--;
            ckpt_unlink_sibling(s, out->id);
            if (s->ptree && out->tokens && out->n_pages > 0u) {
                chonk_prefix_clear_ckpt(s->ptree, out->tokens, out->n_pages, out->id);
            }
            return true;
        }
    }
    return false;
}

static void ckpt_evict_by_id(chonk_sched_t *s, uint64_t id, bool spill) {
    ram_ckpt_t evicted;
    if (!ckpt_take_by_id(s, id, &evicted)) return;
    if (spill) enqueue_async_spill_take(s, &evicted);
    else       ckpt_free_entry(s, &evicted);
    if (s->ptree && !spill) {
        (void)chonk_prefix_prune_dead_leaves(s->ptree);
    }
}

static void on_ptree_evict_ckpt(uint64_t ckpt_id, void *ctx) {
    chonk_sched_t *s = (chonk_sched_t *)ctx;
    ckpt_evict_by_id(s, ckpt_id, true /* async spill to L2 shelf */);
}

static uint32_t pool_free_pages(const chonk_kv_pool_t *pool, bool alloc_only) {
    if (!pool) return 0u;
    return alloc_only ? chonk_kv_pool_alloc_free_pages(pool)
                      : chonk_kv_pool_total_free_pages(pool);
}

static bool ckpt_shared_by_other_slot(const chonk_sched_t *s, uint32_t my_slot, uint64_t ckpt_id);

/* Evict the oldest L1 conversation (both prompt-end and reply-end siblings as
 * a unit, never splitting a hot pair!) and spill the right checkpoint to L2:
 *   - client_style == 1 (confirmed keeps-reply client): spill deeper reply-end.
 *   - client_style == 2 (OpenCode/strips-reply) or 0 (Turn 1): spill shallower
 *     prompt-end so OpenCode gets ~99.5% L2 hits instead of 0% cold prefills. */
static bool ckpt_evict_lru_pair(chonk_sched_t *s, uint64_t protect_id,
                                bool sync_spill, bool prefer_unshared) {
    if (!s || s->ckpt_count == 0u) return false;
    int32_t pick = -1;
    uint64_t pick_lru = 0;

    for (uint32_t pass = 0; pass < (prefer_unshared ? 2u : 1u) && pick < 0; pass++) {
        for (uint32_t i = 0; i < s->ckpt_count; i++) {
            const ram_ckpt_t *ck = &s->ckpts[i];
            if (protect_id != 0 &&
                (ck->id == protect_id || ck->sibling_ckpt_id == protect_id)) {
                continue;
            }
            if (prefer_unshared && pass == 0u) {
                if (ckpt_shared_by_other_slot(s, UINT32_MAX, ck->id)) continue;
                if (ck->sibling_ckpt_id != 0 &&
                    ckpt_shared_by_other_slot(s, UINT32_MAX, ck->sibling_ckpt_id)) {
                    continue;
                }
            }
            uint64_t lru = ckpt_pair_lru(s, ck);
            if (pick < 0 || lru < pick_lru) {
                pick = (int32_t)i;
                pick_lru = lru;
            }
        }
    }
    if (pick < 0) return false;

    uint64_t primary_id = s->ckpts[pick].id;
    uint64_t sib_id     = s->ckpts[pick].sibling_ckpt_id;

    ram_ckpt_t first;
    if (!ckpt_take_by_id(s, primary_id, &first)) return false;

    ram_ckpt_t second;
    bool has_second = (sib_id != 0 && ckpt_take_by_id(s, sib_id, &second));

    ram_ckpt_t to_spill = first;
    bool has_drop = false;
    ram_ckpt_t to_drop;
    memset(&to_drop, 0, sizeof(to_drop));

    if (has_second) {
        bool first_is_shallow = (first.n_pages <= second.n_pages);
        ram_ckpt_t shallow = first_is_shallow ? first  : second;
        ram_ckpt_t deep    = first_is_shallow ? second : first;
        uint8_t style = deep.client_style ? deep.client_style : shallow.client_style;
        if (style == 1u) {
            to_spill = deep;
            to_drop  = shallow;
        } else {
            to_spill = shallow;
            to_drop  = deep;
        }
        has_drop = true;
    }

    if (has_drop) {
        ckpt_free_entry(s, &to_drop);
    }
    if (sync_spill) {
        if (s->cfg.shelf) ckpt_spill_to_shelf_sync(s, &to_spill);
        ckpt_free_entry(s, &to_spill);
    } else {
        enqueue_async_spill_take(s, &to_spill);
    }
    if (s->ptree) {
        (void)chonk_prefix_prune_dead_leaves(s->ptree);
    }
    return true;
}

static void ensure_kv_free_pages_ex(chonk_sched_t *s, uint32_t need_p, bool alloc_only) {
    chonk_kv_pool_t *kvp  = s->be.kv_pool ? s->be.kv_pool(s->be.ctx) : NULL;
    chonk_kv_pool_t *mkvp = s->be.mtp_kv_pool ? s->be.mtp_kv_pool(s->be.ctx) : NULL;
    if (!kvp && !mkvp) return;

    for (;;) {
        const bool kv_short  = (kvp != NULL && pool_free_pages(kvp, alloc_only) < need_p);
        const bool mtp_short = (mkvp != NULL && pool_free_pages(mkvp, alloc_only) < need_p);
        if (!kv_short && !mtp_short) break;

        const uint32_t kv_before  = kvp ? pool_free_pages(kvp, alloc_only) : 0u;
        const uint32_t mtp_before = mkvp ? pool_free_pages(mkvp, alloc_only) : 0u;

        if (has_inflight_spills(s)) {
            drain_async_spills(s);
        }
        if (s->ptree) {
            (void)chonk_prefix_prune_dead_leaves(s->ptree);
            if (kvp && pool_free_pages(kvp, alloc_only) < need_p) {
                uint32_t deficit = need_p - pool_free_pages(kvp, alloc_only);
                (void)chonk_prefix_evict_pages(s->ptree, deficit, on_ptree_evict_ckpt, s);
                if (has_inflight_spills(s)) {
                    drain_async_spills(s);
                }
            }
        }

        const bool still_kv  = (kvp != NULL && pool_free_pages(kvp, alloc_only) < need_p);
        const bool still_mtp = (mkvp != NULL && pool_free_pages(mkvp, alloc_only) < need_p);
        if (!still_kv && !still_mtp) break;

        /* Break the refcount == 2 L1 deadlock (and reclaim MTP KV pages):
         * evict the oldest LRU conversation pair synchronously so both siblings
         * release their page refs and dead leaves actually free pages! */
        if (ckpt_evict_lru_pair(s, 0, true /* sync spill */, true /* prefer unshared */)) {
            if (kvp)  (void)chonk_kv_pool_shrink_idle_slabs(kvp);
            if (mkvp) (void)chonk_kv_pool_shrink_idle_slabs(mkvp);
            continue;
        }

        /* Zero-progress guard: never spin forever if all pages
         * are pinned by active slots and no L1 checkpoints remain. */
        const uint32_t kv_after  = kvp ? pool_free_pages(kvp, alloc_only) : 0u;
        const uint32_t mtp_after = mkvp ? pool_free_pages(mkvp, alloc_only) : 0u;
        if (kv_after <= kv_before && mtp_after <= mtp_before) {
            break;
        }
    }
}

static void ensure_kv_free_pages(chonk_sched_t *s, uint32_t need_p) {
    ensure_kv_free_pages_ex(s, need_p, false);
}

/* Capture lightweight slot-local GDP + MTP state whenever decode lands on an
 * exact 64-token page boundary, so finish_slot() can cache ~99% of generated
 * assistant tokens even when the turn ends mid-page (cur_pos % 64 != 0)! */
static void maybe_snapshot_decode_boundary(chonk_sched_t *s, sched_slot_t *sl) {
    if (!sl || !sl->req || !s->ptree || sl->lane == CHONK_LANE_UTILITY) return;
    sched_req_item_t *r = sl->req;
    if (s->be.gdp_state_bytes == 0 || !s->be.export_gdp) return;
    uint32_t cur_pos = s->be.slot_seq_pos(s->be.ctx, sl->slot_id);
    if (cur_pos == 0 || (cur_pos % CHONK_KV_PAGE_TOKENS) != 0) return;
    if (cur_pos <= r->prefill_done || cur_pos > r->n_tokens) return;
    uint32_t n_full = cur_pos / CHONK_KV_PAGE_TOKENS;
    if (n_full <= r->dec_ckpt_n_full) return;

    if (!r->dec_ckpt_gdp) {
        r->dec_ckpt_gdp = malloc(s->be.gdp_state_bytes);
        if (!r->dec_ckpt_gdp) return;
    }
    if (s->be.export_gdp(s->be.ctx, sl->slot_id, r->dec_ckpt_gdp) != 0) {
        return;
    }
    r->dec_ckpt_mtp_valid = false;
    if (r->mtp_synced && s->be.get_mtp_ckpt && s->be.mtp_h_dim > 0) {
        if (!r->dec_ckpt_mtp_h) {
            r->dec_ckpt_mtp_h = (float *)malloc((size_t)s->be.mtp_h_dim * sizeof(float));
        }
        uint32_t got_m = 0;
        if (r->dec_ckpt_mtp_h &&
            s->be.get_mtp_ckpt(s->be.ctx, sl->slot_id, NULL, 0, &got_m,
                               r->dec_ckpt_mtp_h) == 0 &&
            got_m == n_full) {
            r->dec_ckpt_mtp_valid = true;
        }
    }
    r->dec_ckpt_n_full = n_full;
}

static bool ckpt_shared_by_other_slot(const chonk_sched_t *s, uint32_t my_slot, uint64_t ckpt_id) {
    if (!s || ckpt_id == 0) return false;
    for (uint32_t i = 0; i < s->n_slots; i++) {
        if (i == my_slot) continue;
        const sched_req_item_t *ri = s->slots[i].req;
        if (ri && (ri->parent_ckpt_id == ckpt_id || ri->last_ckpt_id == ckpt_id)) {
            return true;
        }
    }
    return false;
}

/* Save a slot's full 64-token pages + FP32 GDP checkpoint into L1 prefix tree.
 * HYBRID INVARIANT: GDP recurrent state is only valid at an EXACT multiple of
 * CHONK_KV_PAGE_TOKENS (64); if cur_pos is mid-page (end-of-decode), promote
 * the exact saved decode boundary snapshot (r->dec_ckpt_n_full) instead! */
static void save_slot_checkpoint(chonk_sched_t *s, sched_slot_t *sl, bool also_spill_now) {
    if (!sl || !sl->req || !s->ptree || sl->lane == CHONK_LANE_UTILITY) return;
    sched_req_item_t *r = sl->req;
    uint32_t cur_pos = s->be.slot_seq_pos(s->be.ctx, sl->slot_id);
    bool use_dec_snap = false;
    uint32_t n_full = 0;
    uint32_t n_tok  = 0;

    if (cur_pos > 0 && (cur_pos % CHONK_KV_PAGE_TOKENS) == 0) {
        n_full = cur_pos / CHONK_KV_PAGE_TOKENS;
        n_tok  = cur_pos;
    } else if (r->dec_ckpt_n_full > 0 && r->dec_ckpt_gdp != NULL &&
               r->dec_ckpt_n_full <= cur_pos / CHONK_KV_PAGE_TOKENS) {
        use_dec_snap = true;
        n_full = r->dec_ckpt_n_full;
        n_tok  = n_full * CHONK_KV_PAGE_TOKENS;
    } else {
        return;
    }
    if (n_full == 0 || n_tok > r->n_tokens) return;

    /* Skip redundant save at the same page count when this request's own or
     * parent checkpoint is already live in L1 (avoids double L1/SIGTERM saves). */
    if (r->last_ckpt_id != 0 && n_full <= r->last_ckpt_pages &&
        ckpt_find(s, r->last_ckpt_id) != NULL) {
        return;
    }
    if (r->last_ckpt_id == 0 && r->parent_ckpt_id != 0 && n_full <= r->parent_ckpt_pages &&
        ckpt_find(s, r->parent_ckpt_id) != NULL) {
        return;
    }

    /* Never cache pages spanning image-pad tokens (multimodal CoW rule). */
    uint8_t *img_pages = NULL;
    if (r->has_image_mask) {
        img_pages = (uint8_t *)calloc(n_full, 1);
        if (!img_pages) return;
        for (uint32_t p = 0; p < n_full; p++) {
            uint32_t start = p * CHONK_KV_PAGE_TOKENS;
            for (uint32_t t = 0; t < CHONK_KV_PAGE_TOKENS && start + t < r->n_prompt; t++) {
                if (r->has_image_mask[start + t]) { img_pages[p] = 1; break; }
            }
        }
        /* Truncate checkpoint before first image page. */
        uint32_t clean_pages = 0;
        while (clean_pages < n_full && !img_pages[clean_pages]) clean_pages++;
        if (clean_pages == 0) { free(img_pages); return; }
        /* Hybrid invariant: never pair GDP state from n_full with fewer pages! */
        if (clean_pages != n_full) { free(img_pages); return; }
    }

    uint32_t *ppages = (uint32_t *)malloc((size_t)n_full * sizeof(uint32_t));
    if (!ppages) { free(img_pages); return; }
    uint32_t got = 0;
    if (s->be.get_pages(s->be.ctx, sl->slot_id, ppages, n_full, &got) != 0 || got < n_full) {
        free(ppages); free(img_pages); return;
    }

    ram_ckpt_t entry = {0};
    entry.id        = ++s->next_ckpt_id;
    entry.lru_stamp = ++s->lru_clock;
    entry.n_pages   = n_full;
    entry.tokens    = (int32_t *)malloc((size_t)n_tok * sizeof(int32_t));
    entry.gdp_buf   = malloc(s->be.gdp_state_bytes);
    size_t kv_sz    = (size_t)n_full * s->be.kv_page_bytes;
    /* Zero-copy lazy KV export: retain physical KV pages instead of eagerly
     * duplicating 300-500 MiB/checkpoint into host RAM! Fall back to eager
     * kv_buf only for mock backends without export_kv_pages. */
    const bool lazy_kv = (s->be.export_kv_pages != NULL && s->be.kv_pool != NULL);
    entry.kv_buf    = (!lazy_kv && s->cfg.shelf && kv_sz > 0) ? malloc(kv_sz) : NULL;

    bool gdp_ok = false;
    if (entry.tokens && entry.gdp_buf) {
        if (use_dec_snap) {
            memcpy(entry.gdp_buf, r->dec_ckpt_gdp, s->be.gdp_state_bytes);
            gdp_ok = true;
        } else {
            gdp_ok = (s->be.export_gdp(s->be.ctx, sl->slot_id, entry.gdp_buf) == 0);
        }
    }
    if (!gdp_ok) {
        ckpt_free_entry(s, &entry);
        free(ppages); free(img_pages);
        return;
    }
    memcpy(entry.tokens, r->tokens, (size_t)n_tok * sizeof(int32_t));
    if (lazy_kv) {
        chonk_kv_pool_t *kvp = s->be.kv_pool(s->be.ctx);
        entry.ppages = (uint32_t *)malloc((size_t)n_full * sizeof(uint32_t));
        if (kvp && entry.ppages) {
            memcpy(entry.ppages, ppages, (size_t)n_full * sizeof(uint32_t));
            for (uint32_t p = 0; p < n_full; p++) {
                chonk_kv_pool_retain(kvp, entry.ppages[p]);
            }
        } else {
            free(entry.ppages);
            entry.ppages = NULL;
        }
    } else if (entry.kv_buf) {
        if (s->be.export_kv(s->be.ctx, sl->slot_id, n_full, entry.kv_buf) != 0) {
            free(entry.kv_buf);
            entry.kv_buf = NULL;
        }
    }

    /* Zero-copy CoW retention of Layer-40 MTP KV pages + pending_h so L1 & L2
     * prefix cache hits on Turn 2+ keep Native MTP active at full speed! */
    const bool want_mtp = use_dec_snap ? (r->dec_ckpt_mtp_valid && r->dec_ckpt_mtp_h != NULL)
                                       : r->mtp_synced;
    if (want_mtp && s->be.get_mtp_ckpt &&
        s->be.mtp_kv_pool && s->be.mtp_h_dim > 0) {
        chonk_kv_pool_t *mkvp = s->be.mtp_kv_pool(s->be.ctx);
        uint32_t *mpp = (uint32_t *)malloc((size_t)n_full * sizeof(uint32_t));
        float *mph = (float *)malloc((size_t)s->be.mtp_h_dim * sizeof(float));
        uint32_t got_m = 0;
        if (mkvp && mpp && mph &&
            s->be.get_mtp_ckpt(s->be.ctx, sl->slot_id, mpp, n_full, &got_m,
                               use_dec_snap ? NULL : mph) == 0 &&
            got_m == n_full) {
            if (use_dec_snap) {
                memcpy(mph, r->dec_ckpt_mtp_h, (size_t)s->be.mtp_h_dim * sizeof(float));
            }
            for (uint32_t p = 0; p < n_full; p++) {
                chonk_kv_pool_retain(mkvp, mpp[p]);
            }
            entry.mtp_ppages    = mpp;
            entry.mtp_pending_h = mph;
        } else {
            free(mpp); free(mph);
        }
    }

    /* Conversation-head L1 replacement (cancel/OOM-safe: only after new entry is ready!).
     * 1) Keep BOTH prompt-end AND decode-end checkpoints of a turn when L1 capacity
     *    allows (zero extra KV pages; +30 MiB GDP RAM): Anthropic clients that
     *    preserve thinking hit decode-end (~99.9%), while OpenAI/OpenCode clients that
     *    strip reasoning on Turn 2 hit prompt-end (~99.5%) instead of cold-prefilling!
     * 2) On Turn 2+, supersede the prior turn's checkpoint AND its paired sibling in-place
     *    with 0 SSD spills across all 5 active conversations. */
    const bool is_decode_save   = use_dec_snap || (r->generated > 0u);
    const bool can_pair_prefill = (s->ckpt_cap >= s->cfg.n_main_slots * 2u);
    uint64_t paired_prefill_id  = 0;
    entry.client_style = r->client_style;

    if (r->last_ckpt_id != 0 && n_full > r->last_ckpt_pages) {
        if (is_decode_save && can_pair_prefill) {
            /* Always keep this turn's prompt-end checkpoint alive as a paired
             * sibling even when L1 is at capacity (LRU eviction below makes room
             * by evicting the oldest *other* conversation pair as a unit!). */
            paired_prefill_id = r->last_ckpt_id;
        } else {
            ckpt_evict_by_id(s, r->last_ckpt_id, false /* drop superseded entry, no spill */);
            r->last_ckpt_id    = 0;
            r->last_ckpt_pages = 0;
        }
    }
    if (r->parent_ckpt_id != 0 && n_full > r->parent_ckpt_pages &&
        !ckpt_shared_by_other_slot(s, sl->slot_id, r->parent_ckpt_id)) {
        ram_ckpt_t *pck = ckpt_find_notouch(s, r->parent_ckpt_id);
        uint64_t sib_id = pck ? pck->sibling_ckpt_id : 0;
        if (sib_id != 0 && sib_id != r->last_ckpt_id &&
            !ckpt_shared_by_other_slot(s, sl->slot_id, sib_id)) {
            ckpt_evict_by_id(s, sib_id, false /* drop unused sibling from prior turn */);
        }
        if (is_decode_save && r->last_ckpt_id == 0 && can_pair_prefill) {
            /* Turn 2's prompt had no new full page beyond parent_ckpt_id, so
             * parent_ckpt_id IS Turn 2's prompt-end checkpoint: keep it paired! */
            paired_prefill_id = r->parent_ckpt_id;
        } else {
            ckpt_evict_by_id(s, r->parent_ckpt_id, false /* supersede prior turn, no spill */);
        }
        r->parent_ckpt_id    = 0;
        r->parent_ckpt_pages = 0;
    }

    /* Enforce L1 RAM cap: evict oldest OTHER conversation pair as a unit so we
     * never strip prompt-end out from under a hot OpenCode conversation! */
    if (s->ckpt_count >= s->ckpt_cap && s->ckpt_count > 0) {
        if (!ckpt_evict_lru_pair(s, paired_prefill_id, false /* async spill */, false)) {
            (void)ckpt_evict_lru_pair(s, 0, false, false);
        }
    }

    if (also_spill_now && s->cfg.shelf) {
        ckpt_spill_to_shelf_sync(s, &entry);
    }

    if (chonk_prefix_insert(s->ptree, r->tokens, n_full, ppages, img_pages,
                            true, entry.id) == CHONK_KV_OK &&
        s->ckpt_count < s->ckpt_cap) {
        if (paired_prefill_id != 0) {
            ram_ckpt_t *pck = ckpt_find_notouch(s, paired_prefill_id);
            if (pck) {
                entry.sibling_ckpt_id = paired_prefill_id;
                pck->sibling_ckpt_id  = entry.id;
                pck->lru_stamp        = entry.lru_stamp;
                if (entry.client_style) pck->client_style = entry.client_style;
            }
        }
        s->ckpts[s->ckpt_count++] = entry;
        r->last_ckpt_id    = entry.id;
        r->last_ckpt_pages = n_full;
    } else {
        ckpt_free_entry(s, &entry);
    }

    free(ppages);
    free(img_pages);
}

static void finish_slot_with_cause(chonk_sched_t *s, sched_slot_t *sl,
                                   chonk_finish_reason_t reason,
                                   chonk_finish_cause_t cause) {
    if (!sl || !sl->req) return;
    sched_req_item_t *r = sl->req;

    /* Failed requests must never leave a partial GDP/KV state cached for retry. */
    if (reason != CHONK_FINISH_ERROR &&
        (r->prefill_done >= CHONK_KV_PAGE_TOKENS || r->dec_ckpt_n_full > 0u)) {
        save_slot_checkpoint(s, sl, false);
    } else if (reason == CHONK_FINISH_ERROR && cause == CHONK_CAUSE_FORWARD_FAILED) {
        chonk_kv_pool_t *kvp = s->be.kv_pool ? s->be.kv_pool(s->be.ctx) : NULL;
        if (kvp && (chonk_kv_pool_total_free_pages(kvp) == 0u ||
                    chonk_kv_pool_alloc_free_pages(kvp) == 0u)) {
            cause = CHONK_CAUSE_KV_EXHAUSTED;
        }
    }

    chonk_sched_token_cb cb = r->on_token;
    void *user = r->user;
    uint64_t req_id = r->req_id;
    uint32_t n_prompt = r->n_prompt;
    uint32_t cache_rd = r->cache_read_tokens;
    chonk_cache_source_t csrc = r->cache_source;
    chonk_sched_req_stats_t rstats = {
        .mtp_rounds   = r->mtp_rounds,
        .mtp_drafted  = r->mtp_drafted,
        .mtp_accepted = r->mtp_accepted,
    };

    if (s->pf_active_n > 0u) {
        for (uint32_t i = 0; i < s->pf_active_n; i++) {
            if (s->pf_active_slots[i] == sl->slot_id) {
                s->pf_active_n    = 0u;
                s->pf_active_slot = -1;
                break;
            }
        }
    }
    s->be.slot_reset(s->be.ctx, sl->slot_id);
    atomic_store_explicit(&sl->pub_prefill_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&sl->pub_generated, 0u, memory_order_relaxed);
    atomic_store_explicit(&sl->pub_seq_pos, 0u, memory_order_relaxed);

    /* Publish slot ownership before freeing the request. Cancellation can only
     * mark the old request; it can never free it or observe a dangling sl->req. */
    pthread_mutex_lock(&s->mu);
    sl->req = NULL;
    s->last_finish_cause = (reason == CHONK_FINISH_ERROR) ? cause : CHONK_CAUSE_NONE;
    if (cb) {
        s->last_done_req_id    = req_id;
        s->last_done_req_stats = rstats;
    }
    pthread_mutex_unlock(&s->mu);

    req_item_free(r);
    if (cb) {
        cb(req_id, -1, true, reason, n_prompt, cache_rd, csrc, user);
    }
}

static void finish_slot(chonk_sched_t *s, sched_slot_t *sl, chonk_finish_reason_t reason) {
    finish_slot_with_cause(s, sl, reason,
                           reason == CHONK_FINISH_ERROR ? CHONK_CAUSE_FORWARD_FAILED
                                                        : CHONK_CAUSE_NONE);
}

/* ------------------------------------------------------------------ */
/* Lifecycle                                                           */
/* ------------------------------------------------------------------ */

chonk_sched_t *chonk_sched_create_with_backend(const chonk_sched_backend_t *backend,
                                               const chonk_sched_cfg_t     *cfg) {
    if (!backend || !backend->kv_pool || !backend->slot_reset ||
        !backend->slot_prefill || !backend->decode_batch || backend->vocab_size == 0) {
        return NULL;
    }

    chonk_sched_t *s = (chonk_sched_t *)calloc(1, sizeof(*s));
    if (!s) return NULL;
    pthread_mutex_init(&s->mu, NULL);
    pthread_mutex_init(&s->spill_mu, NULL);
    pthread_cond_init(&s->spill_cv, NULL);
    pthread_cond_init(&s->spill_done_cv, NULL);
    s->be = *backend;

    if (cfg) s->cfg = *cfg;
    if (s->cfg.n_main_slots == 0) s->cfg.n_main_slots = 5u;
    if (s->cfg.main_max_ctx == 0) s->cfg.main_max_ctx = 409600u;
    if (s->cfg.utility_max_ctx == 0) s->cfg.utility_max_ctx = 61440u;
    if (s->cfg.utility_max_ctx > s->cfg.main_max_ctx) s->cfg.utility_max_ctx = s->cfg.main_max_ctx;
    if (s->cfg.max_queue_main == 0) s->cfg.max_queue_main = 16u;
    if (s->cfg.max_queue_utility == 0) s->cfg.max_queue_utility = 32u;
    if (s->cfg.max_queue_main > CHONK_SCHED_MAX_QUEUE) s->cfg.max_queue_main = CHONK_SCHED_MAX_QUEUE;
    if (s->cfg.max_queue_utility > CHONK_SCHED_MAX_QUEUE) s->cfg.max_queue_utility = CHONK_SCHED_MAX_QUEUE;
    if (s->cfg.utility_prefill_stride == 0) s->cfg.utility_prefill_stride = 8u;
    if (s->cfg.utility_decode_stride == 0) s->cfg.utility_decode_stride = 4u;
    if (s->cfg.prefill_chunk_active == 0) s->cfg.prefill_chunk_active = 256u;
    if (s->cfg.prefill_chunk_idle == 0) s->cfg.prefill_chunk_idle = 512u;
    if (s->cfg.max_ram_ckpts == 0) s->cfg.max_ram_ckpts = s->cfg.n_main_slots * 2u;
    if (s->cfg.mtp_k == 0) s->cfg.mtp_k = 2u;
    if (s->cfg.mtp_k > CHONK_MTP_MAX_K) s->cfg.mtp_k = CHONK_MTP_MAX_K;
    if (!cfg) {
        s->cfg.enable_utility_lane = true;
        s->cfg.enable_mtp = backend->has_mtp;
        s->cfg.mtp_p_min = 0.4f;
    }

    uint32_t want_slots = s->cfg.n_main_slots + (s->cfg.enable_utility_lane ? 1u : 0u);
    if (want_slots > backend->n_slots) {
        if (s->cfg.enable_utility_lane && backend->n_slots >= 2u) {
            s->cfg.n_main_slots = backend->n_slots - 1u;
            want_slots = backend->n_slots;
        } else {
            s->cfg.n_main_slots = backend->n_slots;
            s->cfg.enable_utility_lane = false;
            want_slots = backend->n_slots;
        }
    }
    s->n_slots = want_slots;
    for (uint32_t i = 0; i < s->n_slots; i++) {
        s->slots[i].slot_id = i;
        bool is_util = s->cfg.enable_utility_lane && (i == s->cfg.n_main_slots);
        s->slots[i].lane    = is_util ? CHONK_LANE_UTILITY : CHONK_LANE_MAIN;
        s->slots[i].max_ctx = is_util ? s->cfg.utility_max_ctx : s->cfg.main_max_ctx;
    }

    chonk_kv_pool_t *kvp = s->be.kv_pool(s->be.ctx);
    s->ptree = kvp ? chonk_prefix_tree_create(kvp) : NULL;

    s->ckpt_cap = s->cfg.max_ram_ckpts;
    s->ckpts = (ram_ckpt_t *)calloc(s->ckpt_cap, sizeof(ram_ckpt_t));
    uint32_t max_rows = s->n_slots > CHONK_MTP_BATCH_MAX_T ? s->n_slots : CHONK_MTP_BATCH_MAX_T;
    s->logits_buf      = (float *)malloc((size_t)max_rows * s->be.vocab_size * sizeof(float));
    s->draft_probs_buf = (float *)malloc((size_t)CHONK_MTP_MAX_K * s->be.vocab_size * sizeof(float));
    s->draft_sparse    = (chonk_sparse_dist_t *)calloc(CHONK_MTP_MAX_K, sizeof(chonk_sparse_dist_t));
    s->tgt_probs_buf   = (float *)malloc((size_t)s->be.vocab_size * sizeof(float));
    s->mask_buf        = (uint8_t *)malloc((size_t)s->be.vocab_size);
    s->tmp_gdp         = s->be.gdp_state_bytes ? malloc(s->be.gdp_state_bytes) : NULL;
    if (!s->ckpts || !s->logits_buf || !s->draft_probs_buf || !s->draft_sparse ||
        !s->tgt_probs_buf || !s->mask_buf) {
        chonk_sched_destroy(s);
        return NULL;
    }

    s->pf_active_slot = -1;
    s->pf_active_n    = 0u;
    s->pf_tok_cap     = s->cfg.prefill_chunk_idle > 2048u ? s->cfg.prefill_chunk_idle : 2048u;
    s->pf_tok_buf     = (int32_t *)malloc((size_t)s->pf_tok_cap * sizeof(int32_t));
    if (!s->pf_tok_buf) {
        chonk_sched_destroy(s);
        return NULL;
    }
    s->stats.mtp_accept_ema = 0.70;

    /* Fix #3: Purge legacy pre-MTP shelf entries (mtp_bytes == 0) at startup
     * when MTP shelf persistence is enabled so resumed sessions never inherit
     * a permanently disabled MTP state! */
    if (s->cfg.shelf && s->cfg.enable_mtp && s->be.has_mtp &&
        s->be.export_mtp_kv_pages && s->be.import_mtp_ckpt &&
        s->be.mtp_kv_page_bytes > 0) {
        uint32_t pruned = chonk_shelf_prune_without_mtp(s->cfg.shelf);
        if (pruned > 0u) {
            fprintf(stderr, "chonk_sched: pruned %u legacy shelf entries without MTP state\n",
                    pruned);
        }
    }

    /* Fix #2: Launch dedicated background L2 SSD spill worker when shelf is enabled. */
    if (s->cfg.shelf) {
        if (pthread_create(&s->spill_thread, NULL, spill_worker_main, s) == 0) {
            s->spill_thread_started = true;
        }
    }
    return s;
}

chonk_sched_t *chonk_sched_create(chonk_model_t *model, int32_t eos_token,
                                  const chonk_sched_cfg_t *cfg) {
    if (!model) return NULL;
    chonk_sched_backend_t be = {
        .ctx             = model,
        .vocab_size      = chonk_model_hparams(model)->vocab_size,
        .eos_token       = eos_token,
        .n_slots         = chonk_model_n_slots(model),
        .has_mtp         = chonk_model_has_mtp(model),
        .mtp_h_dim       = chonk_model_hparams(model)->n_embd,
        .embd_dim        = chonk_model_hparams(model)->n_embd,
        .gdp_state_bytes = chonk_model_gdp_state_size(model),
        .kv_page_bytes   = chonk_model_kv_page_bytes(model),
        .mtp_kv_page_bytes = chonk_model_mtp_kv_page_bytes(model),
        .kv_pool         = mbe_kv_pool,
        .mtp_kv_pool     = mbe_mtp_kv_pool,
        .slot_reset      = mbe_slot_reset,
        .slot_seq_pos    = mbe_slot_seq_pos,
        .slot_prefill        = mbe_slot_prefill,
        .slot_prefill_slice  = mbe_slot_prefill_slice,
        .prefill_batch_slice = mbe_prefill_batch_slice,
        .slot_prefill_embd     = mbe_slot_prefill_embd,
        .slot_mtp_prefill_embd = mbe_slot_mtp_prefill_embd,
        .embed_tokens          = mbe_embed_tokens,
        .decode_batch    = mbe_decode_batch,
        .export_gdp      = mbe_export_gdp,
        .import_gdp      = mbe_import_gdp,
        .get_pages       = mbe_get_pages,
        .attach_pages    = mbe_attach_pages,
        .export_kv       = mbe_export_kv,
        .import_kv       = mbe_import_kv,
        .alloc_kv        = mbe_alloc_kv,
        .write_kv_pages  = mbe_write_kv_pages,
        .mtp_prefill          = mbe_mtp_prefill,
        .mtp_draft            = mbe_mtp_draft,
        .mtp_verify           = mbe_mtp_verify,
        .mtp_commit           = mbe_mtp_commit,
        .mtp_sync_after_batch = mbe_mtp_sync_after_batch,
        .mtp_draft_batch      = mbe_mtp_draft_batch,
        .mtp_verify_batch     = mbe_mtp_verify_batch,
        .mtp_commit_batch     = mbe_mtp_commit_batch,
        .get_mtp_ckpt         = mbe_get_mtp_ckpt,
        .attach_mtp_ckpt      = mbe_attach_mtp_ckpt,
        .logits_ptr           = mbe_logits_ptr,
        .logit_argmax         = mbe_logit_argmax,
        .logit_stats          = mbe_logit_stats,
        .mtp_draft_sparse     = mbe_mtp_draft_sparse,
        .mtp_draft_batch_sparse = mbe_mtp_draft_batch_sparse,
        .export_kv_pages      = mbe_export_kv_pages,
        .export_mtp_kv_pages  = mbe_export_mtp_kv_pages,
        .import_mtp_ckpt      = mbe_import_mtp_ckpt,
        .alloc_mtp_kv         = mbe_alloc_mtp_kv,
        .write_mtp_kv_pages   = mbe_write_mtp_kv_pages,
        .set_mtp_pending_h    = mbe_set_mtp_pending_h,
    };
    return chonk_sched_create_with_backend(&be, cfg);
}

void chonk_sched_destroy(chonk_sched_t *s) {
    if (!s) return;
    if (s->spill_thread_started) {
        drain_async_spills(s);
        pthread_mutex_lock(&s->spill_mu);
        s->spill_stop = true;
        pthread_cond_broadcast(&s->spill_cv);
        pthread_mutex_unlock(&s->spill_mu);
        pthread_join(s->spill_thread, NULL);
        s->spill_thread_started = false;
        reap_completed_spills(s);
    }
    for (uint32_t i = 0; i < s->n_slots; i++) {
        if (s->slots[i].req) {
            s->be.slot_reset(s->be.ctx, s->slots[i].slot_id);
            req_item_free(s->slots[i].req);
            s->slots[i].req = NULL;
        }
    }
    for (uint32_t i = 0; i < s->q_main_len; i++) req_item_free(s->q_main[i]);
    for (uint32_t i = 0; i < s->q_util_len; i++) req_item_free(s->q_util[i]);
    if (s->ckpts) {
        for (uint32_t i = 0; i < s->ckpt_count; i++) ckpt_free_entry(s, &s->ckpts[i]);
        free(s->ckpts);
    }
    if (s->ptree) chonk_prefix_tree_destroy(s->ptree);
    free(s->logits_buf);
    free(s->draft_probs_buf);
    free(s->draft_sparse);
    free(s->tgt_probs_buf);
    free(s->mask_buf);
    free(s->tmp_gdp);
    free(s->pf_tok_buf);
    pthread_cond_destroy(&s->spill_done_cv);
    pthread_cond_destroy(&s->spill_cv);
    pthread_mutex_destroy(&s->spill_mu);
    pthread_mutex_destroy(&s->mu);
    free(s);
}

/* ------------------------------------------------------------------ */
/* Submit & Cancel (thread-safe)                                       */
/* ------------------------------------------------------------------ */

uint64_t chonk_sched_reserve_id(chonk_sched_t *s) {
    if (!s) return 0u;
    pthread_mutex_lock(&s->mu);
    uint64_t req_id = ++s->next_req_id;
    pthread_mutex_unlock(&s->mu);
    return req_id;
}

chonk_finish_cause_t chonk_sched_last_finish_cause(const chonk_sched_t *s) {
    if (!s) return CHONK_CAUSE_NONE;
    chonk_sched_t *mutable_s = (chonk_sched_t *)s;
    pthread_mutex_lock(&mutable_s->mu);
    chonk_finish_cause_t cause = s->last_finish_cause;
    pthread_mutex_unlock(&mutable_s->mu);
    return cause;
}

bool chonk_sched_last_req_stats(const chonk_sched_t *s, uint64_t req_id,
                                chonk_sched_req_stats_t *out) {
    if (out) memset(out, 0, sizeof(*out));
    if (!s || req_id == 0u || !out) return false;
    chonk_sched_t *mutable_s = (chonk_sched_t *)s;
    pthread_mutex_lock(&mutable_s->mu);
    bool match = (s->last_done_req_id == req_id);
    if (match) *out = s->last_done_req_stats;
    pthread_mutex_unlock(&mutable_s->mu);
    return match;
}

int chonk_sched_submit(chonk_sched_t *s, const chonk_sched_req_t *req,
                       uint64_t *out_req_id) {
    if (!s || !req || !req->prompt_tokens || req->n_prompt == 0 || !req->on_token) {
        return CHONK_SCHED_EINVAL;
    }
    chonk_lane_t lane = req->lane;
    if (lane == CHONK_LANE_UTILITY && !s->cfg.enable_utility_lane) {
        lane = CHONK_LANE_MAIN;
    }
    uint32_t max_ctx = (lane == CHONK_LANE_UTILITY) ? s->cfg.utility_max_ctx : s->cfg.main_max_ctx;
    if (req->n_prompt >= max_ctx) {
        return CHONK_SCHED_EINVAL;
    }

    pthread_mutex_lock(&s->mu);
    if (lane == CHONK_LANE_UTILITY) {
        if (s->q_util_len >= s->cfg.max_queue_utility) {
            pthread_mutex_unlock(&s->mu);
            return CHONK_SCHED_EBUSY;
        }
    } else {
        if (s->q_main_len >= s->cfg.max_queue_main) {
            pthread_mutex_unlock(&s->mu);
            return CHONK_SCHED_EBUSY;
        }
    }

    sched_req_item_t *item = (sched_req_item_t *)calloc(1, sizeof(*item));
    if (!item) { pthread_mutex_unlock(&s->mu); return CHONK_SCHED_ENOMEM; }
    item->req_id = req->req_id > 0u ? req->req_id : ++s->next_req_id;
    if (s->next_req_id < item->req_id) s->next_req_id = item->req_id;
    uint32_t remain_ctx = max_ctx - req->n_prompt;
    uint32_t eff_max_tokens = req->max_tokens ? req->max_tokens : 512u;
    if (eff_max_tokens > remain_ctx) eff_max_tokens = remain_ctx;
    uint32_t init_gen_cap = eff_max_tokens < 4096u ? eff_max_tokens : 4096u;
    uint32_t init_cap = req->n_prompt + init_gen_cap + 8u;
    if (init_cap < req->n_prompt || init_cap > max_ctx + 8u) init_cap = max_ctx + 8u;

    item->lane       = lane;
    item->n_prompt   = req->n_prompt;
    item->n_tokens   = req->n_prompt;
    item->tokens_cap = init_cap;
    item->tokens     = (int32_t *)malloc((size_t)item->tokens_cap * sizeof(int32_t));
    if (!item->tokens) {
        req_item_free(item);
        pthread_mutex_unlock(&s->mu);
        return CHONK_SCHED_ENOMEM;
    }
    memcpy(item->tokens, req->prompt_tokens, (size_t)req->n_prompt * sizeof(int32_t));
    if (req->has_image_mask) {
        item->has_image_mask = (uint8_t *)malloc(req->n_prompt);
        if (!item->has_image_mask) {
            req_item_free(item);
            pthread_mutex_unlock(&s->mu);
            return CHONK_SCHED_ENOMEM;
        }
        memcpy(item->has_image_mask, req->has_image_mask, req->n_prompt);
    }
    if (req->image_spans && req->n_image_spans > 0) {
        item->image_spans = (sched_img_span_t *)calloc(req->n_image_spans, sizeof(sched_img_span_t));
        if (!item->image_spans) {
            req_item_free(item);
            pthread_mutex_unlock(&s->mu);
            return CHONK_SCHED_ENOMEM;
        }
        item->n_image_spans = req->n_image_spans;
        for (uint32_t i = 0; i < req->n_image_spans; i++) {
            const chonk_sched_image_span_t *sp = &req->image_spans[i];
            size_t nb = (size_t)sp->n_tokens * sp->dim * sizeof(float);
            item->image_spans[i].pos      = sp->pos;
            item->image_spans[i].n_tokens = sp->n_tokens;
            item->image_spans[i].dim      = sp->dim;
            item->image_spans[i].embds    = (float *)malloc(nb ? nb : 4u);
            if (!item->image_spans[i].embds) {
                req_item_free(item);
                pthread_mutex_unlock(&s->mu);
                return CHONK_SCHED_ENOMEM;
            }
            if (nb && sp->embds) memcpy(item->image_spans[i].embds, sp->embds, nb);
        }
    }
    item->max_tokens     = eff_max_tokens;
    item->sampler        = req->sampler;
    item->rng            = chonk_rng_init(req->sampler.seed ? req->sampler.seed : (42u + item->req_id));
    item->mtp_rng        = (req->sampler.seed ? req->sampler.seed : 42u) ^ (item->req_id * 0x9E3779B97F4A7C15ULL);
    item->mtp_accept_ema = 0.70;
    item->mtp_cooldown   = 0u;
    item->n_stop_tokens = req->n_stop_tokens > 8u ? 8u : req->n_stop_tokens;
    for (uint32_t i = 0; i < item->n_stop_tokens; i++) item->stop_tokens[i] = req->stop_tokens[i];
    item->mask_fn      = req->mask_fn;
    item->mtp_allow_fn = req->mtp_allow_fn;
    item->on_token     = req->on_token;
    item->user     = req->user;

    if (lane == CHONK_LANE_UTILITY) s->q_util[s->q_util_len++] = item;
    else                            s->q_main[s->q_main_len++] = item;

    if (out_req_id) *out_req_id = item->req_id;
    pthread_mutex_unlock(&s->mu);
    return CHONK_SCHED_OK;
}

int chonk_sched_cancel(chonk_sched_t *s, uint64_t req_id) {
    if (!s || req_id == 0) return CHONK_SCHED_EINVAL;
    pthread_mutex_lock(&s->mu);
    for (uint32_t i = 0; i < s->n_slots; i++) {
        if (s->slots[i].req && s->slots[i].req->req_id == req_id) {
            s->slots[i].req->cancelled = true;
            pthread_mutex_unlock(&s->mu);
            return CHONK_SCHED_OK;
        }
    }
    for (uint32_t i = 0; i < s->q_main_len; i++) {
        if (s->q_main[i]->req_id == req_id) {
            s->q_main[i]->cancelled = true;
            pthread_mutex_unlock(&s->mu);
            return CHONK_SCHED_OK;
        }
    }
    for (uint32_t i = 0; i < s->q_util_len; i++) {
        if (s->q_util[i]->req_id == req_id) {
            s->q_util[i]->cancelled = true;
            pthread_mutex_unlock(&s->mu);
            return CHONK_SCHED_OK;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return CHONK_SCHED_OK;
}

typedef int (*sched_write_pages_fn)(void *ctx, uint32_t slot, uint32_t start_page,
                                    uint32_t n_pages, const void *kv_buf);

typedef struct {
    chonk_sched_t *s;
    uint32_t slot;
    uint32_t n_pages;
    uint32_t next_page;
    size_t page_bytes;
    sched_write_pages_fn write_fn;
    uint8_t *remainder;
    size_t remainder_bytes;
    uint64_t received;
} sched_page_restore_t;

static int sched_page_restore_init(sched_page_restore_t *c) {
    if (!c->s || c->page_bytes == 0 || !c->write_fn ||
        c->page_bytes > UINT64_MAX / (c->n_pages ? c->n_pages : 1u))
        return -1;
    c->remainder = malloc(c->page_bytes);
    c->remainder_bytes = 0;
    c->next_page = 0;
    c->received = 0;
    return c->remainder ? 0 : -1;
}

static void sched_page_restore_destroy(sched_page_restore_t *c) {
    free(c->remainder);
    c->remainder = NULL;
}

static bool sched_page_restore_finish(const sched_page_restore_t *c) {
    return c->received == (uint64_t)c->n_pages * c->page_bytes &&
           c->remainder_bytes == 0 && c->next_page == c->n_pages;
}

static int sched_page_restore_write(void *opaque, uint64_t off,
                                    const void *src, size_t len) {
    sched_page_restore_t *c = opaque;
    uint64_t total = (uint64_t)c->n_pages * c->page_bytes;
    if (off != c->received || off > total || (uint64_t)len > total - off)
        return -1;
    size_t done = 0;
    while (done < len) {
        if (c->remainder_bytes > 0) {
            size_t take = c->page_bytes - c->remainder_bytes;
            if (take > len - done)
                take = len - done;
            memcpy(c->remainder + c->remainder_bytes,
                   (const uint8_t *)src + done, take);
            c->remainder_bytes += take;
            done += take;
            if (c->remainder_bytes == c->page_bytes) {
                if (c->next_page >= c->n_pages ||
                    c->write_fn(c->s->be.ctx, c->slot, c->next_page, 1,
                                c->remainder) != 0)
                    return -1;
                c->next_page++;
                c->remainder_bytes = 0;
            }
        } else if (len - done >= c->page_bytes) {
            size_t avail = (len - done) / c->page_bytes;
            uint32_t count = avail > UINT32_MAX ? UINT32_MAX : (uint32_t)avail;
            if (count > c->n_pages - c->next_page)
                count = c->n_pages - c->next_page;
            if (count == 0 ||
                c->write_fn(c->s->be.ctx, c->slot, c->next_page, count,
                            (const uint8_t *)src + done) != 0)
                return -1;
            c->next_page += count;
            done += (size_t)count * c->page_bytes;
        } else {
            memcpy(c->remainder, (const uint8_t *)src + done, len - done);
            c->remainder_bytes = len - done;
            done = len;
        }
    }
    c->received += len;
    return 0;
}

typedef struct {
    chonk_sched_t *s;
    uint32_t slot;
    uint32_t n_pages;
    size_t hdr_sz;
    size_t h_sz;
    size_t prefix_bytes;
    uint8_t *prefix;
    size_t prefix_received;
    bool header_ok;
    bool pending_set;
    uint64_t received;
    sched_page_restore_t pages;
} sched_mtp_restore_t;

static int sched_mtp_restore_init(sched_mtp_restore_t *c) {
    if (c->h_sz > SIZE_MAX - c->hdr_sz)
        return -1;
    c->prefix_bytes = c->hdr_sz + c->h_sz;
    c->prefix = malloc(c->prefix_bytes);
    if (!c->prefix)
        return -1;
    c->pages.s = c->s;
    c->pages.slot = c->slot;
    c->pages.n_pages = c->n_pages;
    c->pages.page_bytes = c->s->be.mtp_kv_page_bytes;
    c->pages.write_fn = c->s->be.write_mtp_kv_pages;
    if (sched_page_restore_init(&c->pages) != 0) {
        free(c->prefix);
        c->prefix = NULL;
        return -1;
    }
    return 0;
}

static void sched_mtp_restore_destroy(sched_mtp_restore_t *c) {
    sched_page_restore_destroy(&c->pages);
    free(c->prefix);
    c->prefix = NULL;
}

static bool sched_mtp_restore_finish(const sched_mtp_restore_t *c) {
    return c->prefix_received == c->prefix_bytes && c->header_ok &&
           c->pending_set && sched_page_restore_finish(&c->pages);
}

static int sched_mtp_restore_write(void *opaque, uint64_t off,
                                   const void *src, size_t len) {
    sched_mtp_restore_t *c = opaque;
    uint64_t total = (uint64_t)c->prefix_bytes +
                     (uint64_t)c->n_pages * c->pages.page_bytes;
    if (off != c->received || off > total || (uint64_t)len > total - off)
        return -1;
    size_t done = 0;
    while (done < len) {
        uint64_t pos = off + done;
        if (c->prefix_received < c->prefix_bytes) {
            size_t take = c->prefix_bytes - c->prefix_received;
            if (take > len - done)
                take = len - done;
            memcpy(c->prefix + c->prefix_received, (const uint8_t *)src + done, take);
            c->prefix_received += take;
            done += take;
            if (c->prefix_received == c->prefix_bytes) {
                uint32_t hdr[2];
                memcpy(hdr, c->prefix, sizeof hdr);
                if (hdr[0] != CHONK_SHELF_MTP_MAGIC || hdr[1] != c->n_pages)
                    return -1;
                if (c->s->be.set_mtp_pending_h(c->s->be.ctx, c->slot,
                                               (const float *)(c->prefix + c->hdr_sz)) != 0)
                    return -1;
                c->header_ok = true;
                c->pending_set = true;
            }
        } else {
            size_t take = len - done;
            if (sched_page_restore_write(&c->pages, pos - c->prefix_bytes,
                                         (const uint8_t *)src + done, take) != 0)
                return -1;
            done += take;
        }
    }
    c->received += len;
    return 0;
}

static int sched_shelf_discard_write(void *ctx, uint64_t off,
                                     const void *src, size_t len) {
    (void)ctx;
    (void)off;
    (void)src;
    (void)len;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Admission: L1 CoW Prefix Match -> L2 Cold SSD Shelf -> Fresh Slot   */
/* ------------------------------------------------------------------ */

/* Called by the single compute thread WITHOUT holding s->mu (so L2 SSD reads
 * never stall /slots, /health, or HTTP submits!). sl->req is already reserved
 * under s->mu before calling; final metadata updates re-acquire s->mu briefly. */
static void admit_into_slot(chonk_sched_t *s, sched_slot_t *sl, sched_req_item_t *r) {
    if (s->pf_active_n > 0u) {
        for (uint32_t i = 0; i < s->pf_active_n; i++) {
            if (s->pf_active_slots[i] == sl->slot_id) {
                s->pf_active_n    = 0u;
                s->pf_active_slot = -1;
                break;
            }
        }
    }
    s->be.slot_reset(s->be.ctx, sl->slot_id);
    atomic_store_explicit(&sl->pub_prefill_done, 0u, memory_order_relaxed);
    atomic_store_explicit(&sl->pub_generated, 0u, memory_order_relaxed);
    atomic_store_explicit(&sl->pub_seq_pos, 0u, memory_order_relaxed);

    uint32_t             prefill_done = 0;
    uint32_t             align_target = 0;
    chonk_cache_source_t cache_source = CHONK_CACHE_MISS;
    bool                 mtp_synced   = false;
    bool                 restored     = false;
    uint64_t             parent_id    = 0;
    uint32_t             parent_pages = 0;
    uint8_t              client_style = 0;

    /* 1) Try L1 RAM CoW prefix tree first (zero-copy!). */
    if (s->ptree && r->n_prompt > CHONK_KV_PAGE_TOKENS) {
        chonk_prefix_match_t pm = {0};
        if (chonk_prefix_match(s->ptree, r->tokens, r->n_prompt,
                               r->has_image_mask, &pm) == CHONK_KV_OK) {
            if (pm.best_ckpt_pages > 0 && pm.best_ckpt_id > 0) {
                ram_ckpt_t *ck = ckpt_find(s, pm.best_ckpt_id);
                if (ck && ck->gdp_buf &&
                    s->be.attach_pages(s->be.ctx, sl->slot_id,
                                       pm.ppages, pm.best_ckpt_pages,
                                       ck->gdp_buf) == 0) {
                    prefill_done = pm.best_ckpt_pages * CHONK_KV_PAGE_TOKENS;
                    align_target = pm.align_chunk_tokens;
                    cache_source = CHONK_CACHE_L1_RAM;
                    restored     = true;
                    if (sl->lane == CHONK_LANE_MAIN) {
                        parent_id    = pm.best_ckpt_id;
                        parent_pages = pm.best_ckpt_pages;
                        client_style = ck->client_style;
                        ram_ckpt_t *sib = ck->sibling_ckpt_id
                            ? ckpt_find_notouch(s, ck->sibling_ckpt_id) : NULL;
                        if (sib) {
                            sib->lru_stamp = ck->lru_stamp;
                            if (sib->n_pages > ck->n_pages)      client_style = 2u; /* strips reply */
                            else if (sib->n_pages < ck->n_pages) client_style = 1u; /* keeps reply  */
                        }
                    }
                    if (sl->lane == CHONK_LANE_MAIN &&
                        ck->mtp_ppages && ck->mtp_pending_h &&
                        ck->n_pages >= pm.best_ckpt_pages &&
                        s->be.attach_mtp_ckpt &&
                        s->be.attach_mtp_ckpt(s->be.ctx, sl->slot_id,
                                              ck->mtp_ppages, pm.best_ckpt_pages,
                                              ck->mtp_pending_h) == 0) {
                        mtp_synced = true;
                    }
                }
            }
            chonk_prefix_match_free(&pm);
        }
    }

    /* 2) Try L2 External-SSD Cold Shelf on L1 miss (zero-alloc peek first!). */
    if (!restored && sl->lane != CHONK_LANE_UTILITY && s->cfg.shelf && !r->has_image_mask &&
        r->n_prompt > CHONK_KV_PAGE_TOKENS && s->tmp_gdp) {
        if (has_inflight_spills(s)) {
            drain_async_spills(s);
        }
        uint32_t peek_toks = 0;
        uint64_t peek_kv = 0, peek_mtp = 0;
        if (chonk_shelf_peek(s->cfg.shelf, r->tokens, r->n_prompt - 1u,
                             &peek_toks, &peek_kv, &peek_mtp) == CHONK_SHELF_OK &&
            peek_toks >= CHONK_KV_PAGE_TOKENS && (peek_toks % CHONK_KV_PAGE_TOKENS) == 0 &&
            peek_kv > 0) {
            uint32_t np = peek_toks / CHONK_KV_PAGE_TOKENS;
            uint64_t expected_kv = (uint64_t)np * (uint64_t)s->be.kv_page_bytes;
            bool stream_kv = s->be.alloc_kv && s->be.write_kv_pages &&
                             s->be.kv_page_bytes > 0 && peek_kv == expected_kv;
            if (stream_kv) {
                /* Allocate first, then let the shelf callbacks fill pages as
                 * they arrive. Only one page of remainder storage is needed. */
                ensure_kv_free_pages(s, np);
                int alloc_rc = s->be.alloc_kv(s->be.ctx, sl->slot_id, np);
                if (alloc_rc != 0) {
                    ensure_kv_free_pages_ex(s, np, true);
                    alloc_rc = s->be.alloc_kv(s->be.ctx, sl->slot_id, np);
                }

                sched_page_restore_t kv = {0};
                sched_mtp_restore_t mtp = {0};
                bool kv_ready = false, mtp_ready = false;
                uint64_t hdr_sz = 2u * sizeof(uint32_t);
                uint64_t h_sz = (uint64_t)s->be.mtp_h_dim * sizeof(float);
                uint64_t mkv_sz = (uint64_t)np * (uint64_t)s->be.mtp_kv_page_bytes;
                bool stream_mtp = sl->lane == CHONK_LANE_MAIN && alloc_rc == 0 &&
                                  peek_mtp == hdr_sz + h_sz + mkv_sz &&
                                  s->be.alloc_mtp_kv && s->be.write_mtp_kv_pages &&
                                  s->be.set_mtp_pending_h && s->be.mtp_kv_page_bytes > 0 &&
                                  s->be.mtp_h_dim > 0;
                if (alloc_rc == 0) {
                    kv.s = s;
                    kv.slot = sl->slot_id;
                    kv.n_pages = np;
                    kv.page_bytes = s->be.kv_page_bytes;
                    kv.write_fn = s->be.write_kv_pages;
                    kv_ready = sched_page_restore_init(&kv) == 0;
                    if (stream_mtp &&
                        s->be.alloc_mtp_kv(s->be.ctx, sl->slot_id, np) != 0) {
                        alloc_rc = -1;
                    }
                    if (alloc_rc == 0 && stream_mtp) {
                        mtp.s = s;
                        mtp.slot = sl->slot_id;
                        mtp.n_pages = np;
                        mtp.hdr_sz = (size_t)hdr_sz;
                        mtp.h_sz = (size_t)h_sz;
                        mtp_ready = sched_mtp_restore_init(&mtp) == 0;
                        if (!mtp_ready)
                            alloc_rc = -1;
                    }
                }

                if (alloc_rc == 0 && kv_ready && (!stream_mtp || mtp_ready)) {
                    uint32_t matched = 0;
                    int get_rc = chonk_shelf_get_stream(
                        s->cfg.shelf, r->tokens, r->n_prompt - 1u,
                        s->tmp_gdp, (uint64_t)s->be.gdp_state_bytes,
                        peek_kv, sched_page_restore_write, &kv,
                        peek_mtp,
                        peek_mtp ? (stream_mtp ? sched_mtp_restore_write
                                               : sched_shelf_discard_write) : NULL,
                        stream_mtp ? &mtp : NULL, &matched);
                    bool complete = get_rc == CHONK_SHELF_OK && matched == peek_toks &&
                                    matched >= CHONK_KV_PAGE_TOKENS &&
                                    (matched % CHONK_KV_PAGE_TOKENS) == 0 &&
                                    sched_page_restore_finish(&kv) &&
                                    (!stream_mtp || sched_mtp_restore_finish(&mtp));
                    if (complete &&
                        s->be.import_gdp(s->be.ctx, sl->slot_id, s->tmp_gdp) == 0) {
                        prefill_done = matched;
                        cache_source = CHONK_CACHE_L2_SHELF;
                        restored = true;
                        mtp_synced = stream_mtp;
                    }
                }
                sched_mtp_restore_destroy(&mtp);
                sched_page_restore_destroy(&kv);
                if (!restored)
                    s->be.slot_reset(s->be.ctx, sl->slot_id);
            } else {
                /* Mock and legacy backends retain the original contiguous import. */
                void *tmp_kv = malloc((size_t)peek_kv);
                void *tmp_mtp = peek_mtp > 0 ? malloc((size_t)peek_mtp) : NULL;
                if (tmp_mtp && peek_mtp >= 2u * sizeof(uint32_t))
                    memset(tmp_mtp, 0, 2u * sizeof(uint32_t));
                uint32_t matched = 0;
                if (tmp_kv && (peek_mtp == 0 || tmp_mtp) &&
                    chonk_shelf_get(s->cfg.shelf, r->tokens, r->n_prompt - 1u,
                                    s->tmp_gdp, (uint64_t)s->be.gdp_state_bytes,
                                    tmp_kv, peek_kv, tmp_mtp, peek_mtp,
                                    &matched) == CHONK_SHELF_OK &&
                    matched >= CHONK_KV_PAGE_TOKENS &&
                    (matched % CHONK_KV_PAGE_TOKENS) == 0) {
                    np = matched / CHONK_KV_PAGE_TOKENS;
                    ensure_kv_free_pages(s, np);
                    int imp_rc = s->be.import_kv(s->be.ctx, sl->slot_id, np, tmp_kv);
                    if (imp_rc != 0) {
                        ensure_kv_free_pages_ex(s, np, true);
                        imp_rc = s->be.import_kv(s->be.ctx, sl->slot_id, np, tmp_kv);
                    }
                    if (imp_rc == 0 &&
                        s->be.import_gdp(s->be.ctx, sl->slot_id, s->tmp_gdp) == 0) {
                        prefill_done = matched;
                        cache_source = CHONK_CACHE_L2_SHELF;
                        restored = true;
                        if (sl->lane == CHONK_LANE_MAIN && tmp_mtp &&
                            s->be.import_mtp_ckpt && s->be.mtp_kv_page_bytes > 0 &&
                            s->be.mtp_h_dim > 0) {
                            size_t hdr_sz = 2u * sizeof(uint32_t);
                            size_t h_sz = (size_t)s->be.mtp_h_dim * sizeof(float);
                            size_t mkv_sz = (size_t)np * s->be.mtp_kv_page_bytes;
                            if (peek_mtp == (uint64_t)(hdr_sz + h_sz + mkv_sz)) {
                                const uint32_t *hdr = (const uint32_t *)tmp_mtp;
                                if (hdr[0] == CHONK_SHELF_MTP_MAGIC && hdr[1] == np) {
                                    const float *ph = (const float *)((const uint8_t *)tmp_mtp + hdr_sz);
                                    const void *mkv = (const uint8_t *)tmp_mtp + hdr_sz + h_sz;
                                    if (s->be.import_mtp_ckpt(s->be.ctx, sl->slot_id, np, mkv, ph) == 0)
                                        mtp_synced = true;
                                }
                            }
                        }
                    }
                }
                free(tmp_mtp);
                free(tmp_kv);
            }
        }
    }

    pthread_mutex_lock(&s->mu);
    r->prefill_done      = prefill_done;
    r->align_target      = align_target;
    r->cache_read_tokens = prefill_done;
    r->cache_source      = cache_source;
    r->mtp_synced        = mtp_synced;
    r->parent_ckpt_id    = parent_id;
    r->parent_ckpt_pages = parent_pages;
    r->client_style      = client_style;
    atomic_store_explicit(&sl->pub_prefill_done, prefill_done, memory_order_relaxed);
    atomic_store_explicit(&sl->pub_generated, 0u, memory_order_relaxed);
    atomic_store_explicit(&sl->pub_seq_pos, s->be.slot_seq_pos(s->be.ctx, sl->slot_id), memory_order_relaxed);
    if (cache_source == CHONK_CACHE_L1_RAM)        s->stats.l1_ram_hits++;
    else if (cache_source == CHONK_CACHE_L2_SHELF) s->stats.l2_shelf_hits++;
    else                                           s->stats.cache_misses++;
    pthread_mutex_unlock(&s->mu);
}

static void drain_cancellations_and_admit(chonk_sched_t *s) {
    sched_slot_t     *to_admit_sl[CHONK_MAX_SLOTS];
    sched_req_item_t *to_admit_req[CHONK_MAX_SLOTS];
    sched_req_item_t *cancelled_q[CHONK_SCHED_MAX_QUEUE * 2u];
    sched_slot_t     *cancelled_sl[CHONK_MAX_SLOTS];
    uint32_t          n_admit = 0;
    uint32_t          n_cancel_q = 0;
    uint32_t          n_cancel_sl = 0;

    pthread_mutex_lock(&s->mu);

    /* Remove cancelled queued items under the lock, but invoke user callbacks
     * only after unlocking. */
    uint32_t w = 0;
    for (uint32_t i = 0; i < s->q_main_len; i++) {
        if (s->q_main[i]->cancelled) {
            cancelled_q[n_cancel_q++] = s->q_main[i];
        } else {
            s->q_main[w++] = s->q_main[i];
        }
    }
    s->q_main_len = w;

    w = 0;
    for (uint32_t i = 0; i < s->q_util_len; i++) {
        if (s->q_util[i]->cancelled) {
            cancelled_q[n_cancel_q++] = s->q_util[i];
        } else {
            s->q_util[w++] = s->q_util[i];
        }
    }
    s->q_util_len = w;

    /* Defer slots in a paused multi-slot prefill batch until its chunk ends. */
    for (uint32_t i = 0; i < s->n_slots; i++) {
        if (s->slots[i].req && s->slots[i].req->cancelled) {
            bool in_multi_pf = false;
            if (s->pf_active_n > 1u) {
                for (uint32_t k = 0; k < s->pf_active_n; k++) {
                    if (s->pf_active_slots[k] == i) { in_multi_pf = true; break; }
                }
            }
            if (!in_multi_pf) cancelled_sl[n_cancel_sl++] = &s->slots[i];
        }
    }
    pthread_mutex_unlock(&s->mu);

    for (uint32_t i = 0; i < n_cancel_q; i++) {
        sched_req_item_t *r = cancelled_q[i];
        if (r->on_token) {
            r->on_token(r->req_id, -1, true, CHONK_FINISH_CANCELLED,
                        r->n_prompt, 0, CHONK_CACHE_MISS, r->user);
        }
        req_item_free(r);
    }
    for (uint32_t i = 0; i < n_cancel_sl; i++) {
        finish_slot(s, cancelled_sl[i], CHONK_FINISH_CANCELLED);
    }

    /* Re-admit only after all terminal callbacks and slot resets are complete. */
    pthread_mutex_lock(&s->mu);

    /* Reserve utility slot FIRST (strict lane isolation!), then main slots. */
    if (s->cfg.enable_utility_lane && s->q_util_len > 0 && !s->q_util[0]->cancelled) {
        sched_slot_t *usl = &s->slots[s->cfg.n_main_slots];
        if (!usl->req) {
            sched_req_item_t *r = s->q_util[0];
            memmove(&s->q_util[0], &s->q_util[1], (s->q_util_len - 1u) * sizeof(sched_req_item_t *));
            s->q_util_len--;
            usl->req             = r;
            r->prefill_done      = 0;
            r->align_target      = 0;
            r->cache_read_tokens = 0;
            r->cache_source      = CHONK_CACHE_MISS;
            r->mtp_synced        = false;
            to_admit_sl[n_admit]  = usl;
            to_admit_req[n_admit] = r;
            n_admit++;
        }
    }

    for (uint32_t i = 0; i < s->cfg.n_main_slots && s->q_main_len > 0; i++) {
        if (!s->slots[i].req && !s->q_main[0]->cancelled) {
            sched_req_item_t *r = s->q_main[0];
            memmove(&s->q_main[0], &s->q_main[1], (s->q_main_len - 1u) * sizeof(sched_req_item_t *));
            s->q_main_len--;
            s->slots[i].req      = r;
            r->prefill_done      = 0;
            r->align_target      = 0;
            r->cache_read_tokens = 0;
            r->cache_source      = CHONK_CACHE_MISS;
            r->mtp_synced        = false;
            to_admit_sl[n_admit]  = &s->slots[i];
            to_admit_req[n_admit] = r;
            n_admit++;
        }
    }

    pthread_mutex_unlock(&s->mu);

    /* Run L1/L2 prefix restores OFF s->mu so SSD shelf reads never block HTTP I/O! */
    for (uint32_t i = 0; i < n_admit; i++) {
        admit_into_slot(s, to_admit_sl[i], to_admit_req[i]);
    }
}

static int32_t sample_for_req(chonk_sched_t *s, sched_req_item_t *r, const float *logits) {
    const uint8_t *mask = NULL;
    if (r->mask_fn && r->mask_fn(r->req_id, s->mask_buf, (int32_t)s->be.vocab_size, r->user)) {
        mask = s->mask_buf;
    }
    return chonk_sampler_sample(logits, (int32_t)s->be.vocab_size,
                                &r->sampler, r->hist, r->n_hist, mask, &r->rng);
}

static inline bool req_mtp_mask_ok(const sched_req_item_t *r) {
    if (r->mtp_allow_fn) return r->mtp_allow_fn(r->req_id, r->user);
    return r->mask_fn == NULL;
}

static int32_t sample_for_req_row(chonk_sched_t *s, sched_req_item_t *r,
                                  const float *logits_base, uint32_t row,
                                  bool has_gpu_argmax) {
    if (has_gpu_argmax && s->be.logit_argmax &&
        !(r->sampler.temp > 0.0f) && req_mtp_mask_ok(r) &&
        r->sampler.repeat_penalty == 1.0f &&
        r->sampler.frequency_penalty == 0.0f &&
        r->sampler.presence_penalty == 0.0f) {
        int32_t gpu_tok = s->be.logit_argmax(s->be.ctx, row);
        if (gpu_tok >= 0) return gpu_tok;
    }
    chonk_logit_hint_t hint;
    const chonk_logit_hint_t *hint_ptr = NULL;
    if (has_gpu_argmax && s->be.logit_stats &&
        s->be.logit_stats(s->be.ctx, row, &hint) == 0) {
        hint_ptr = &hint;
    }
    const uint8_t *mask = NULL;
    if (r->mask_fn && r->mask_fn(r->req_id, s->mask_buf, (int32_t)s->be.vocab_size, r->user)) {
        mask = s->mask_buf;
    }
    return chonk_sampler_sample_hint(logits_base + (size_t)row * s->be.vocab_size,
                                     (int32_t)s->be.vocab_size,
                                     &r->sampler, r->hist, r->n_hist, mask, hint_ptr, &r->rng);
}

static bool emit_sampled_token(chonk_sched_t *s, sched_slot_t *sl, int32_t tok) {
    sched_req_item_t *r = sl->req;
    if (req_is_stop_token(r, tok, s->be.eos_token)) {
        chonk_finish_reason_t reason = (tok == s->be.eos_token) ? CHONK_FINISH_EOS : CHONK_FINISH_STOP;
        finish_slot(s, sl, reason);
        return true; /* slot finished */
    }
    if (!req_push_token(r, tok)) {
        finish_slot_with_cause(s, sl, CHONK_FINISH_ERROR, CHONK_CAUSE_OOM);
        return true;
    }
    r->generated++;
    r->next_input_tok = tok;
    r->has_next_tok   = true;

    bool hit_len = (r->generated >= r->max_tokens) ||
                   (s->be.slot_seq_pos(s->be.ctx, sl->slot_id) + 1u >= sl->max_ctx);
    if (hit_len && r->on_token) {
        pthread_mutex_lock(&s->mu);
        s->last_done_req_id                 = r->req_id;
        s->last_done_req_stats.mtp_rounds   = r->mtp_rounds;
        s->last_done_req_stats.mtp_drafted  = r->mtp_drafted;
        s->last_done_req_stats.mtp_accepted = r->mtp_accepted;
        pthread_mutex_unlock(&s->mu);
    }
    if (r->on_token) {
        r->on_token(r->req_id, tok, hit_len,
                    hit_len ? CHONK_FINISH_LENGTH : CHONK_FINISH_NONE,
                    r->n_prompt, r->cache_read_tokens, r->cache_source, r->user);
    }
    if (hit_len) {
        /* Already sent terminal callback above; avoid duplicate callback. */
        r->on_token = NULL;
        finish_slot(s, sl, CHONK_FINISH_LENGTH);
        return true;
    }
    return false;
}

static inline bool req_has_remaining_images(const sched_req_item_t *r) {
    if (!r || r->n_image_spans == 0u) return false;
    for (uint32_t i = 0; i < r->n_image_spans; i++) {
        if (r->image_spans[i].pos + r->image_spans[i].n_tokens > r->prefill_done) {
            return true;
        }
    }
    return false;
}

static inline bool req_range_has_images(const sched_req_item_t *r,
                                        uint32_t start, uint32_t end) {
    if (!r || r->n_image_spans == 0u || start >= end) return false;
    for (uint32_t i = 0; i < r->n_image_spans; i++) {
        uint32_t s0 = r->image_spans[i].pos;
        uint32_t s1 = s0 + r->image_spans[i].n_tokens;
        if (s0 < end && s1 > start) return true;
    }
    return false;
}

static inline bool req_mtp_ready(const sched_req_item_t *r) {
    return r && r->mtp_cooldown == 0u && r->mtp_accept_ema >= 0.30;
}

static inline void req_mtp_on_round(sched_req_item_t *r, uint32_t nd, uint32_t n_acc) {
    if (!r || nd == 0u) return;
    r->mtp_rounds++;
    r->mtp_drafted  += nd;
    r->mtp_accepted += n_acc;
    double rate = (double)n_acc / (double)nd;
    r->mtp_accept_ema = 0.85 * r->mtp_accept_ema + 0.15 * rate;
    if (r->mtp_accept_ema < 0.30) {
        r->mtp_cooldown = 12u;
    }
}

static inline void req_mtp_on_skip(sched_req_item_t *r) {
    if (!r || r->mtp_cooldown == 0u) return;
    r->mtp_cooldown--;
    if (r->mtp_cooldown == 0u) {
        r->mtp_accept_ema = 0.40;
    }
}

/* ------------------------------------------------------------------ */
/* Step: Decode Priority + Batch-Adaptive MTP + Chunked Prefill        */
/* ------------------------------------------------------------------ */

static int chonk_sched_step_inner(chonk_sched_t *s) {
    if (!s) return CHONK_SCHED_EINVAL;
    reap_completed_spills(s);
    drain_cancellations_and_admit(s);

    /* Collect MAIN ready-to-decode/prefill slots separately from the utility lane. */
    uint32_t dec_slots[CHONK_MAX_SLOTS];
    uint32_t n_dec = 0;
    uint32_t pf_slots[CHONK_MAX_SLOTS];
    uint32_t n_pf = 0;
    int32_t util_dec_slot = -1;
    int32_t util_pf_slot = -1;

    for (uint32_t i = 0; i < s->n_slots; i++) {
        sched_req_item_t *r = s->slots[i].req;
        if (!r) continue;
        bool prefilling = (r->prefill_done < r->n_prompt);
        if (s->slots[i].lane == CHONK_LANE_UTILITY) {
            if (prefilling) util_pf_slot = (int32_t)i;
            else if (r->has_next_tok) util_dec_slot = (int32_t)i;
        } else if (prefilling) {
            pf_slots[n_pf++] = i;
        } else if (r->has_next_tok) {
            dec_slots[n_dec++] = i;
        }
    }

    const bool any_main_dec = (n_dec > 0);
    const bool any_main_pf  = (n_pf > 0);

    if (!any_main_dec && !any_main_pf && util_dec_slot < 0 && util_pf_slot < 0) {
        s->pf_debt_ms = 0.0;
        s->util_pf_wait = 0u;
        s->util_dec_wait = 0u;
        return 0; /* completely idle */
    }
    if (!any_main_dec) {
        s->pf_debt_ms = 0.0;
    }
    if (util_dec_slot < 0) {
        s->util_dec_wait = 0u;
    }
    if (util_pf_slot < 0) {
        s->util_pf_wait = 0u;
    }
    s->stats.steps++;

    const bool use_preempt = (s->be.slot_prefill_slice != NULL);

    /* 1) Decode step FIRST (decode-priority + time-sliced bursts protect p99 ITL!). */
    if (util_dec_slot >= 0) {
        if (!any_main_dec && !any_main_pf) {
            dec_slots[n_dec++] = (uint32_t)util_dec_slot;
            s->util_dec_wait = 0u;
        } else {
            s->util_dec_wait++;
            if (s->util_dec_wait >= s->cfg.utility_decode_stride) {
                dec_slots[n_dec++] = (uint32_t)util_dec_slot;
                s->util_dec_wait = 0u;
            }
        }
    }
    if (n_dec > 0) {
        double t_dec0 = sched_now_ms();
        /* Batch-adaptive MTP: active when B == 1 on ANY main slot (all slots 0..4
         * carry per-slot Layer-40 KV & pending_h!), unconstrained, per-request EMA ready. */
        sched_slot_t *sl0 = &s->slots[dec_slots[0]];
        bool try_mtp = (n_dec == 1u &&
                        sl0->lane == CHONK_LANE_MAIN &&
                        s->cfg.enable_mtp && s->be.has_mtp &&
                        sl0->req->mtp_synced && req_mtp_mask_ok(sl0->req) &&
                        s->be.mtp_draft && s->be.mtp_verify && s->be.mtp_commit &&
                        req_mtp_ready(sl0->req));

        bool try_mtp_batch = false;
        uint32_t batch_k_req[CHONK_MAX_SLOTS] = {0};
        if (!try_mtp && n_dec >= 2u && n_dec < CHONK_MTP_BATCH_MAX_T &&
            s->cfg.enable_mtp && s->be.has_mtp &&
            s->be.mtp_draft_batch && s->be.mtp_verify_batch && s->be.mtp_commit_batch) {
            uint32_t elig[CHONK_MAX_SLOTS];
            uint32_t n_elig = 0;
            for (uint32_t b = 0; b < n_dec; b++) {
                sched_slot_t *sl = &s->slots[dec_slots[b]];
                uint32_t rem = sl->req->max_tokens - sl->req->generated;
                if (sl->lane == CHONK_LANE_MAIN && sl->req->mtp_synced &&
                    req_mtp_mask_ok(sl->req) && rem > 1u && req_mtp_ready(sl->req)) {
                    elig[n_elig++] = b;
                }
            }
            if (n_elig > 0u) {
                uint32_t budget = CHONK_MTP_BATCH_MAX_T - n_dec;
                if (budget > CHONK_MTP_MAX_K) budget = CHONK_MTP_MAX_K;
                uint32_t k_per = budget / n_elig;
                if (k_per > s->cfg.mtp_k) k_per = s->cfg.mtp_k;
                /* For >=2 speculative slots, K=1 keeps Layer-40 to ONE draft pass
                 * and keeps B=2 verify in the fast T<=4 NR=2 kernel regime! */
                if (n_elig >= 2u && k_per > 1u) k_per = 1u;
                uint32_t sum_k = 0;
                if (k_per >= 1u) {
                    for (uint32_t e = 0; e < n_elig; e++) {
                        uint32_t b = elig[e];
                        sched_req_item_t *r = s->slots[dec_slots[b]].req;
                        uint32_t rem = r->max_tokens - r->generated;
                        uint32_t kb = k_per;
                        if (kb >= rem) kb = rem - 1u;
                        uint32_t cur_p = s->be.slot_seq_pos(s->be.ctx, s->slots[dec_slots[b]].slot_id);
                        uint32_t to_pg = CHONK_KV_PAGE_TOKENS - (cur_p % CHONK_KV_PAGE_TOKENS);
                        if (to_pg <= kb) kb = to_pg - 1u;
                        batch_k_req[b] = kb;
                        sum_k += kb;
                    }
                } else {
                    uint32_t start = s->mtp_rr++ % n_elig;
                    for (uint32_t i = 0; i < budget && i < n_elig; i++) {
                        uint32_t b = elig[(start + i) % n_elig];
                        uint32_t cur_p = s->be.slot_seq_pos(s->be.ctx, s->slots[dec_slots[b]].slot_id);
                        uint32_t to_pg = CHONK_KV_PAGE_TOKENS - (cur_p % CHONK_KV_PAGE_TOKENS);
                        if (to_pg <= 1u) continue;
                        batch_k_req[b] = 1u;
                        sum_k++;
                    }
                }
                if (sum_k > 0u) try_mtp_batch = true;
            }
        }

        if (try_mtp) {
            sched_req_item_t *r = sl0->req;
            uint32_t rem = r->max_tokens - r->generated;
            uint32_t k_req = s->cfg.mtp_k;
            if (k_req >= rem) k_req = (rem > 0) ? (rem - 1u) : 0u;
            uint32_t cur_p = s->be.slot_seq_pos(s->be.ctx, sl0->slot_id);
            uint32_t to_pg = CHONK_KV_PAGE_TOKENS - (cur_p % CHONK_KV_PAGE_TOKENS);
            if (to_pg <= k_req) k_req = to_pg - 1u;
            ensure_kv_free_pages(s, 1u);
            int32_t draft[CHONK_MTP_MAX_K];
            int nd = 0;
            const bool use_sparse_mtp = (s->be.mtp_draft_sparse != NULL);
            if (k_req > 0) {
                if (use_sparse_mtp) {
                    nd = s->be.mtp_draft_sparse(s->be.ctx, sl0->slot_id, r->next_input_tok, k_req,
                                                r->sampler.temp, s->cfg.mtp_p_min, &r->mtp_rng,
                                                draft,
                                                r->sampler.temp > 0.0f ? s->draft_sparse : NULL,
                                                r->sampler.temp > 0.0f ? s->draft_probs_buf : NULL);
                } else {
                    nd = s->be.mtp_draft(s->be.ctx, sl0->slot_id, r->next_input_tok, k_req,
                                         r->sampler.temp, s->cfg.mtp_p_min, &r->mtp_rng,
                                         draft, r->sampler.temp > 0.0f ? s->draft_probs_buf : NULL);
                }
                if (nd < 0) { finish_slot(s, sl0, CHONK_FINISH_ERROR); return 1; }
            }
            const bool zc_lg = (s->be.logits_ptr != NULL);
            int vrc = s->be.mtp_verify(s->be.ctx, sl0->slot_id, r->next_input_tok, draft, (uint32_t)nd,
                                       zc_lg ? NULL : s->logits_buf);
            if (vrc != 0) {
                ensure_kv_free_pages_ex(s, 1u, true);
                vrc = s->be.mtp_verify(s->be.ctx, sl0->slot_id, r->next_input_tok, draft, (uint32_t)nd,
                                       zc_lg ? NULL : s->logits_buf);
            }
            if (vrc != 0) {
                finish_slot(s, sl0, CHONK_FINISH_ERROR);
                return 1;
            }
            const float *lg_base = zc_lg ? s->be.logits_ptr(s->be.ctx) : s->logits_buf;
            const uint32_t V = s->be.vocab_size;
            uint32_t n_acc = 0;
            int32_t bonus = 0;
            for (int j = 0; j < nd; j++) {
                if (r->sampler.temp <= 0.0f) {
                    int32_t tgt = sample_for_req_row(s, r, lg_base, (uint32_t)j, zc_lg);
                    if (tgt == draft[j]) { n_acc++; }
                    else { bonus = tgt; break; }
                } else {
                    const float *row_lg = lg_base + (size_t)j * V;
                    int32_t corr = 0;
                    int acc = 0;
                    if (use_sparse_mtp) {
                        chonk_logit_hint_t hint;
                        const chonk_logit_hint_t *hp =
                            (zc_lg && s->be.logit_stats &&
                             s->be.logit_stats(s->be.ctx, (uint32_t)j, &hint) == 0)
                                ? &hint : NULL;
                        acc = chonk_sampler_spec_verify_sparse(
                            row_lg, (int32_t)V, &r->sampler, r->hist, r->n_hist, NULL, hp,
                            &s->draft_sparse[j], s->draft_probs_buf + (size_t)j * V,
                            draft[j], &r->rng, &corr);
                    } else {
                        chonk_sampler_probs(row_lg, (int32_t)V, &r->sampler,
                                            r->hist, r->n_hist, NULL, s->tgt_probs_buf);
                        acc = chonk_sampler_spec_verify(s->tgt_probs_buf,
                                                        s->draft_probs_buf + (size_t)j * V,
                                                        (int32_t)V, draft[j], &r->rng, &corr);
                    }
                    if (acc == 1) { n_acc++; }
                    else { bonus = corr; break; }
                }
            }
            if ((int)n_acc == nd) {
                bonus = sample_for_req_row(s, r, lg_base, (uint32_t)nd, zc_lg);
            }
            if (s->be.mtp_commit(s->be.ctx, sl0->slot_id, n_acc, draft) != 0) {
                finish_slot(s, sl0, CHONK_FINISH_ERROR);
                return 1;
            }
            s->stats.mtp_rounds++;
            s->stats.mtp_drafted  += (uint64_t)nd;
            s->stats.mtp_accepted += (uint64_t)n_acc;
            if (nd > 0) {
                double rate = (double)n_acc / (double)nd;
                s->stats.mtp_accept_ema = 0.85 * s->stats.mtp_accept_ema + 0.15 * rate;
                req_mtp_on_round(r, (uint32_t)nd, n_acc);
            }
            bool done = false;
            for (uint32_t j = 0; j < n_acc && !done; j++) {
                done = emit_sampled_token(s, sl0, draft[j]);
            }
            if (!done) {
                done = emit_sampled_token(s, sl0, bonus);
            }
            if (!done) {
                maybe_snapshot_decode_boundary(s, sl0);
            }
        } else if (try_mtp_batch) {
            /* Ragged batched multi-slot MTP (B = 2..6, sum(k_req) <= 4, T <= 8):
             * drafts all eligible main slots in ONE batched Layer-40 pass, verifies
             * all slots + 1-token utility/grammar piggybacks in ONE trunk pass! */
            int32_t  id_last[CHONK_MAX_SLOTS];
            float    temps[CHONK_MAX_SLOTS];
            uint64_t rngs[CHONK_MAX_SLOTS];
            uint8_t  sync_mask[CHONK_MAX_SLOTS];
            int32_t  drafts_flat[CHONK_MAX_SLOTS * CHONK_MTP_MAX_K];
            uint32_t n_draft[CHONK_MAX_SLOTS] = {0};
            uint8_t  did_step0[CHONK_MAX_SLOTS] = {0};
            uint32_t prob_off[CHONK_MAX_SLOTS] = {0};
            uint32_t row_off[CHONK_MAX_SLOTS] = {0};
            bool     any_temp = false;

            for (uint32_t b = 0; b < n_dec; b++) {
                sched_slot_t *sl = &s->slots[dec_slots[b]];
                id_last[b]   = sl->req->next_input_tok;
                temps[b]     = sl->req->sampler.temp;
                rngs[b]      = sl->req->mtp_rng;
                sync_mask[b] = sl->req->mtp_synced ? 1u : 0u;
                if (batch_k_req[b] > 0u && temps[b] > 0.0f) any_temp = true;
            }

            const bool use_sparse_batch = (s->be.mtp_draft_batch_sparse != NULL);
            int drc = use_sparse_batch
                ? s->be.mtp_draft_batch_sparse(s->be.ctx, dec_slots, id_last, batch_k_req,
                                               temps, s->cfg.mtp_p_min, rngs, n_dec,
                                               drafts_flat, n_draft, did_step0,
                                               any_temp ? s->draft_sparse : NULL,
                                               any_temp ? s->draft_probs_buf : NULL,
                                               prob_off)
                : s->be.mtp_draft_batch(s->be.ctx, dec_slots, id_last, batch_k_req,
                                        temps, s->cfg.mtp_p_min, rngs, n_dec,
                                        drafts_flat, n_draft, did_step0,
                                        any_temp ? s->draft_probs_buf : NULL,
                                        prob_off);
            if (drc != 0) {
                for (uint32_t b = 0; b < n_dec; b++) {
                    finish_slot(s, &s->slots[dec_slots[b]], CHONK_FINISH_ERROR);
                }
                return 1;
            }
            for (uint32_t b = 0; b < n_dec; b++) {
                s->slots[dec_slots[b]].req->mtp_rng = rngs[b];
            }

            /* Ensure KV pool has enough free pages if any slot crosses a page boundary. */
            ensure_kv_free_pages(s, n_dec);

            const bool zc_lg = (s->be.logits_ptr != NULL);
            if (s->be.mtp_verify_batch(s->be.ctx, dec_slots, id_last, drafts_flat,
                                       n_draft, n_dec, zc_lg ? NULL : s->logits_buf, row_off) != 0) {
                for (uint32_t b = 0; b < n_dec; b++) {
                    finish_slot(s, &s->slots[dec_slots[b]], CHONK_FINISH_ERROR);
                }
                return 1;
            }

            const float *lg_base = zc_lg ? s->be.logits_ptr(s->be.ctx) : s->logits_buf;
            const uint32_t V = s->be.vocab_size;
            uint32_t n_acc[CHONK_MAX_SLOTS] = {0};
            int32_t  bonus[CHONK_MAX_SLOTS] = {0};
            uint32_t sum_nd = 0, sum_acc = 0;

            for (uint32_t b = 0; b < n_dec; b++) {
                sched_slot_t     *sl = &s->slots[dec_slots[b]];
                sched_req_item_t *r  = sl->req;
                const uint32_t    nd = n_draft[b];
                const int32_t    *dr = drafts_flat + (size_t)b * CHONK_MTP_MAX_K;
                uint32_t          acc_b = 0;
                int32_t           bon_b = 0;

                for (uint32_t j = 0; j < nd; j++) {
                    if (r->sampler.temp <= 0.0f) {
                        int32_t tgt = sample_for_req_row(s, r, lg_base, row_off[b] + j, zc_lg);
                        if (tgt == dr[j]) { acc_b++; }
                        else { bon_b = tgt; break; }
                    } else {
                        const uint32_t row_idx = row_off[b] + j;
                        const float *row_lg = lg_base + (size_t)row_idx * V;
                        int32_t corr = 0;
                        int ok = 0;
                        if (use_sparse_batch) {
                            chonk_logit_hint_t hint;
                            const chonk_logit_hint_t *hp =
                                (zc_lg && s->be.logit_stats &&
                                 s->be.logit_stats(s->be.ctx, row_idx, &hint) == 0)
                                    ? &hint : NULL;
                            ok = chonk_sampler_spec_verify_sparse(
                                row_lg, (int32_t)V, &r->sampler, r->hist, r->n_hist, NULL, hp,
                                &s->draft_sparse[prob_off[b] + j],
                                s->draft_probs_buf + (size_t)(prob_off[b] + j) * V,
                                dr[j], &r->rng, &corr);
                        } else {
                            chonk_sampler_probs(row_lg, (int32_t)V, &r->sampler,
                                                r->hist, r->n_hist, NULL, s->tgt_probs_buf);
                            ok = chonk_sampler_spec_verify(
                                s->tgt_probs_buf,
                                s->draft_probs_buf + (size_t)(prob_off[b] + j) * V,
                                (int32_t)V, dr[j], &r->rng, &corr);
                        }
                        if (ok == 1) { acc_b++; }
                        else { bon_b = corr; break; }
                    }
                }
                if (acc_b == nd) {
                    bon_b = sample_for_req_row(s, r, lg_base, row_off[b] + nd, zc_lg);
                }
                n_acc[b] = acc_b;
                bonus[b] = bon_b;
                sum_nd  += nd;
                sum_acc += acc_b;
            }

            if (s->be.mtp_commit_batch(s->be.ctx, dec_slots, id_last, drafts_flat,
                                       n_acc, did_step0, sync_mask, n_dec) != 0) {
                for (uint32_t b = 0; b < n_dec; b++) {
                    finish_slot(s, &s->slots[dec_slots[b]], CHONK_FINISH_ERROR);
                }
                return 1;
            }

            s->stats.mtp_rounds++;
            s->stats.mtp_drafted  += (uint64_t)sum_nd;
            s->stats.mtp_accepted += (uint64_t)sum_acc;
            if (sum_nd > 0u) {
                double rate = (double)sum_acc / (double)sum_nd;
                s->stats.mtp_accept_ema = 0.85 * s->stats.mtp_accept_ema + 0.15 * rate;
            }
            for (uint32_t b = 0; b < n_dec; b++) {
                sched_req_item_t *rb = s->slots[dec_slots[b]].req;
                if (n_draft[b] > 0u) req_mtp_on_round(rb, n_draft[b], n_acc[b]);
                else if (batch_k_req[b] == 0u) req_mtp_on_skip(rb);
            }

            for (uint32_t b = 0; b < n_dec; b++) {
                sched_slot_t  *sl = &s->slots[dec_slots[b]];
                const int32_t *dr = drafts_flat + (size_t)b * CHONK_MTP_MAX_K;
                bool done = false;
                for (uint32_t j = 0; j < n_acc[b] && !done; j++) {
                    done = emit_sampled_token(s, sl, dr[j]);
                }
                if (!done) {
                    done = emit_sampled_token(s, sl, bonus[b]);
                }
                if (!done) {
                    maybe_snapshot_decode_boundary(s, sl);
                }
            }
        } else {
            /* Clean ragged multi-slot decode_batch (B = 1..6, includes 1-token
             * non-speculative utility piggyback!). Keep Layer-40 MTP KV synced
             * via <0.5 ms KV-only sync so MTP resumes immediately when B returns to 1! */
            int32_t in_toks[CHONK_MAX_SLOTS];
            uint8_t sync_mask[CHONK_MAX_SLOTS];
            bool any_sync = false;
            for (uint32_t b = 0; b < n_dec; b++) {
                sched_slot_t *sl = &s->slots[dec_slots[b]];
                in_toks[b] = sl->req->next_input_tok;
                if (sl->req->mtp_synced && s->be.mtp_sync_after_batch) {
                    sync_mask[b] = 1u;
                    any_sync = true;
                } else {
                    sync_mask[b] = 0u;
                    sl->req->mtp_synced = false;
                }
            }
            /* Ensure KV pool has >= n_dec free pages if any slot crosses page boundary. */
            ensure_kv_free_pages(s, n_dec);
            const bool zc_lg = (s->be.logits_ptr != NULL);
            int drc = s->be.decode_batch(s->be.ctx, dec_slots, in_toks, n_dec,
                                         zc_lg ? NULL : s->logits_buf);
            if (drc != 0) {
                ensure_kv_free_pages_ex(s, n_dec, true);
                drc = s->be.decode_batch(s->be.ctx, dec_slots, in_toks, n_dec,
                                         zc_lg ? NULL : s->logits_buf);
            }
            if (drc != 0) {
                if (n_dec > 1u) {
                    /* Isolate per-slot decode failure so healthy peer sessions survive! */
                    for (uint32_t b = 0; b < n_dec; b++) {
                        sched_slot_t *sl = &s->slots[dec_slots[b]];
                        uint32_t sid = dec_slots[b];
                        int32_t tok_in = in_toks[b];
                        uint8_t sm = sync_mask[b];
                        ensure_kv_free_pages_ex(s, 1u, true);
                        if (s->be.decode_batch(s->be.ctx, &sid, &tok_in, 1u,
                                               zc_lg ? NULL : s->logits_buf) != 0) {
                            finish_slot(s, sl, CHONK_FINISH_ERROR);
                            continue;
                        }
                        if (sm && s->be.mtp_sync_after_batch &&
                            s->be.mtp_sync_after_batch(s->be.ctx, &sid, &tok_in, &sm, 1u) != 0) {
                            sl->req->mtp_synced = false;
                        }
                        s->stats.decode_batches++;
                        const float *lg_solo = zc_lg ? s->be.logits_ptr(s->be.ctx) : s->logits_buf;
                        req_mtp_on_skip(sl->req);
                        int32_t tok = sample_for_req_row(s, sl->req, lg_solo, 0u, zc_lg);
                        if (!emit_sampled_token(s, sl, tok)) {
                            maybe_snapshot_decode_boundary(s, sl);
                        }
                    }
                    return 1;
                }
                finish_slot(s, &s->slots[dec_slots[0]], CHONK_FINISH_ERROR);
                return 1;
            }
            if (any_sync) {
                if (s->be.mtp_sync_after_batch(s->be.ctx, dec_slots, in_toks,
                                               sync_mask, n_dec) != 0) {
                    for (uint32_t b = 0; b < n_dec; b++) {
                        if (sync_mask[b]) s->slots[dec_slots[b]].req->mtp_synced = false;
                    }
                }
            }
            s->stats.decode_batches++;
            const float *lg_base = zc_lg ? s->be.logits_ptr(s->be.ctx) : s->logits_buf;
            for (uint32_t b = 0; b < n_dec; b++) {
                sched_slot_t *sl = &s->slots[dec_slots[b]];
                req_mtp_on_skip(sl->req);
                int32_t tok = sample_for_req_row(s, sl->req, lg_base, b, zc_lg);
                if (!emit_sampled_token(s, sl, tok)) {
                    maybe_snapshot_decode_boundary(s, sl);
                }
            }
        }
        /* A utility prefill waiting behind active MAIN decoding accrues one
         * main-active step here, before any decode-debt early return. */
        if (any_main_dec && util_pf_slot >= 0) {
            s->util_pf_wait++;
        }
        /* After a prefill slice, pay back decode debt before resuming prefill
         * so active decoding sessions stream smoothly instead of crawling! */
        if (use_preempt && any_main_dec && (n_pf > 0 || util_pf_slot >= 0) && s->pf_debt_ms > 0.0) {
            double dt_dec = sched_now_ms() - t_dec0;
            if (dt_dec < 1.0) dt_dec = 1.0;
            s->pf_debt_ms -= dt_dec;
            if (s->pf_debt_ms > 0.0) {
                return 1;
            }
        }
    }

    /* Also tick utility prefill wait when MAIN slots are prefilling without decoding,
     * so utility trickles steadily (1 small slice per stride) even during back-to-back
     * 50K-100K main prefills instead of starving until all main prefills complete! */
    if (!any_main_dec && any_main_pf && util_pf_slot >= 0) {
        s->util_pf_wait++;
    }

    /* 2) Run ONE chunked (or layer-preempted, or ragged multi-slot) prefill slice. */
    bool resuming_util = (s->pf_active_n == 1u &&
                          s->slots[s->pf_active_slots[0]].lane == CHONK_LANE_UTILITY);
    bool run_prefill = false;
    bool run_util_pf = false;
    bool resuming_pf = false;
    uint32_t pick_idx = 0;

    if (resuming_util) {
        if (!any_main_dec) {
            run_prefill = true;
            run_util_pf = true;
            s->util_pf_wait = 0u;
        } else if (s->util_pf_wait >= s->cfg.utility_prefill_stride) {
            run_prefill = true;
            run_util_pf = true;
            s->util_pf_wait = 0u;
        }
    } else if (n_pf > 0) {
        if (s->pf_active_n > 0u) {
            run_prefill = true;
            pick_idx = s->pf_active_slots[0];
            resuming_pf = true;
        } else if (util_pf_slot >= 0 && s->util_pf_wait >= s->cfg.utility_prefill_stride) {
            /* Stride due during long multi-chunk main prefills: take 1 small utility slice! */
            run_prefill = true;
            run_util_pf = true;
            s->util_pf_wait = 0u;
        } else {
            run_prefill = true;
            pick_idx = pf_slots[s->prefill_rr % n_pf];
        }
    } else if (util_pf_slot >= 0) {
        if (!any_main_dec) {
            run_prefill = true;
            run_util_pf = true;
            s->util_pf_wait = 0u;
        } else if (s->util_pf_wait >= s->cfg.utility_prefill_stride) {
            run_prefill = true;
            run_util_pf = true;
            s->util_pf_wait = 0u;
        }
    }

    if (run_util_pf) {
        pick_idx = (uint32_t)util_pf_slot;
        resuming_pf = resuming_util;
    }

    if (run_prefill) {
        /* R3-6: Ragged multi-slot concurrent prefill batching!
         * Packs 2..6 text-only prefilling slots into ONE U <= prefill_chunk_idle
         * forward pass so SSD routed experts & dense weights are read ONCE across
         * all concurrently prefilling sessions (and 64-tok page-aligned lockstep
         * finishes peer sessions together without mid-prefill decode thrash!). */
        bool do_batch_pf = false;
        uint32_t bat_n = 0;
        uint32_t bat_slots[CHONK_MAX_SLOTS];
        uint32_t bat_chunks[CHONK_MAX_SLOTS];
        uint8_t  bat_last[CHONK_MAX_SLOTS];
        uint8_t  bat_mtp[CHONK_MAX_SLOTS];

        const uint32_t tiny_express_max_tok   = 256u;
        const uint32_t tiny_express_max_burst = 4u;
        const uint32_t preempt_active_cap     = 1024u;

        bool pick_is_vision =
            (pick_idx < s->n_slots && s->slots[pick_idx].req &&
             req_has_remaining_images(s->slots[pick_idx].req));
        bool tiny_express = false;

        /* Tiny-Prefill Express Pass: when hot-cache follow-ups (<= 256 new tok)
         * coexist with large (> 256 tok) prefills, run the tiny follow-up solo
         * right away (~150-400 ms, ~100% RAM desk hits) instead of strapping it
         * onto a giant ragged SSD-streaming chunk. Never preempts a vision slot
         * and caps consecutive express turns so large prefills cannot starve. */
        if (!resuming_pf && !run_util_pf && !pick_is_vision && n_pf >= 2u) {
            bool has_large_pf = false;
            int32_t best_tiny = -1;
            uint32_t best_tiny_rem = UINT32_MAX;
            for (uint32_t i = 0; i < n_pf; i++) {
                uint32_t sid = pf_slots[i];
                sched_req_item_t *ri = s->slots[sid].req;
                if (!ri) continue;
                uint32_t rem_i = ri->n_prompt - ri->prefill_done;
                if (rem_i > tiny_express_max_tok) {
                    has_large_pf = true;
                } else if (rem_i > 0u && !req_has_remaining_images(ri) &&
                           rem_i < best_tiny_rem) {
                    best_tiny = (int32_t)sid;
                    best_tiny_rem = rem_i;
                }
            }
            if (best_tiny >= 0 && has_large_pf &&
                s->tiny_express_streak < tiny_express_max_burst) {
                pick_idx = (uint32_t)best_tiny;
                pick_is_vision = false;
                tiny_express = true;
                s->tiny_express_streak++;
            } else {
                s->tiny_express_streak = 0u;
            }
        } else if (!resuming_pf && !run_util_pf) {
            s->tiny_express_streak = 0u;
        }

        if (resuming_pf && s->pf_active_n > 1u && s->be.prefill_batch_slice) {
            do_batch_pf = true;
            bat_n = s->pf_active_n;
            for (uint32_t b = 0; b < bat_n; b++) {
                bat_slots[b]  = s->pf_active_slots[b];
                bat_chunks[b] = s->pf_active_chunks[b];
                bat_last[b]   = s->pf_active_last[b];
                bat_mtp[b]    = s->pf_active_mtp[b];
            }
        } else if (!resuming_pf && !run_util_pf && !pick_is_vision && !tiny_express &&
                   n_pf >= 2u && s->be.prefill_batch_slice != NULL) {
            uint32_t cands[CHONK_MAX_SLOTS];
            uint32_t cmax[CHONK_MAX_SLOTS];
            uint32_t n_cand = 0;
            uint32_t sum_cmax = 0;
            uint32_t cap_tot = s->cfg.prefill_chunk_idle;
            if (any_main_dec && cap_tot > preempt_active_cap) {
                cap_tot = preempt_active_cap;
            }

            for (uint32_t i = 0; i < n_pf; i++) {
                uint32_t sid = pf_slots[i];
                sched_req_item_t *ri = s->slots[sid].req;
                if (!ri || req_has_remaining_images(ri)) continue;
                uint32_t rem_i = ri->n_prompt - ri->prefill_done;
                uint32_t cm = rem_i < cap_tot ? rem_i : cap_tot;
                uint32_t full_end = (s->slots[sid].lane == CHONK_LANE_MAIN)
                                    ? (ri->n_prompt / CHONK_KV_PAGE_TOKENS) * CHONK_KV_PAGE_TOKENS
                                    : 0u;
                if (ri->align_target > ri->prefill_done && ri->prefill_done + cm > ri->align_target) {
                    cm = ri->align_target - ri->prefill_done;
                } else if (full_end > ri->prefill_done && ri->prefill_done + cm > full_end) {
                    cm = full_end - ri->prefill_done;
                }
                if (cm > 0u) {
                    cands[n_cand] = sid;
                    cmax[n_cand]  = cm;
                    sum_cmax     += cm;
                    n_cand++;
                }
            }

            if (n_cand >= 2u) {
                if (sum_cmax <= cap_tot) {
                    for (uint32_t b = 0; b < n_cand; b++) {
                        bat_slots[b]  = cands[b];
                        bat_chunks[b] = cmax[b];
                    }
                    bat_n = n_cand;
                } else {
                    /* Fair-share 64-token page-aligned split across all prefilling slots,
                     * then fill leftover 64-tok blocks round-robin up to cap_tot! */
                    uint32_t alloc[CHONK_MAX_SLOTS] = {0};
                    uint32_t share = (cap_tot / n_cand);
                    if (share >= CHONK_KV_PAGE_TOKENS) {
                        share = (share / CHONK_KV_PAGE_TOKENS) * CHONK_KV_PAGE_TOKENS;
                    }
                    if (share == 0u) share = 1u;
                    uint32_t used = 0;
                    for (uint32_t b = 0; b < n_cand; b++) {
                        uint32_t a = cmax[b] < share ? cmax[b] : share;
                        alloc[b] = a;
                        used += a;
                    }
                    bool progress = true;
                    while (used < cap_tot && progress) {
                        progress = false;
                        for (uint32_t i = 0; i < n_cand && used < cap_tot; i++) {
                            uint32_t b = (s->prefill_rr + i) % n_cand;
                            uint32_t avail = cmax[b] - alloc[b];
                            if (avail == 0u) continue;
                            uint32_t room = cap_tot - used;
                            uint32_t step = CHONK_KV_PAGE_TOKENS;
                            if (avail < step) step = avail;
                            if (step > room) step = room;
                            if (step > 0u) {
                                alloc[b] += step;
                                used += step;
                                progress = true;
                            }
                        }
                    }
                    for (uint32_t b = 0; b < n_cand; b++) {
                        if (alloc[b] > 0u) {
                            bat_slots[bat_n]  = cands[b];
                            bat_chunks[bat_n] = alloc[b];
                            bat_n++;
                        }
                    }
                }
                if (bat_n >= 2u) {
                    do_batch_pf = true;
                    uint32_t need_p = 0;
                    for (uint32_t b = 0; b < bat_n; b++) {
                        sched_slot_t *sb = &s->slots[bat_slots[b]];
                        sched_req_item_t *rb = sb->req;
                        bat_last[b] = (rb->prefill_done + bat_chunks[b] == rb->n_prompt) ? 1u : 0u;
                        bat_mtp[b]  = (sb->lane == CHONK_LANE_MAIN &&
                                       s->cfg.enable_mtp && s->be.has_mtp && s->be.mtp_prefill &&
                                       (rb->prefill_done == 0 || rb->mtp_synced) &&
                                       !req_has_remaining_images(rb)) ? 1u : 0u;
                        need_p += (bat_chunks[b] + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS + 1u;
                    }
                    ensure_kv_free_pages(s, need_p);
                }
            }
        }

        if (do_batch_pf) {
            uint32_t t_tot = 0;
            for (uint32_t b = 0; b < bat_n; b++) t_tot += bat_chunks[b];
            if (t_tot > s->pf_tok_cap) {
                int32_t *nb = (int32_t *)realloc(s->pf_tok_buf, (size_t)t_tot * sizeof(int32_t));
                if (!nb) return CHONK_SCHED_ENOMEM;
                s->pf_tok_buf = nb;
                s->pf_tok_cap = t_tot;
            }
            uint32_t off = 0;
            for (uint32_t b = 0; b < bat_n; b++) {
                sched_req_item_t *rb = s->slots[bat_slots[b]].req;
                memcpy(s->pf_tok_buf + off, rb->tokens + rb->prefill_done,
                       (size_t)bat_chunks[b] * sizeof(int32_t));
                off += bat_chunks[b];
            }

            double t_pf0 = sched_now_ms();
            double budget_ms = any_main_dec ? 40.0 : 0.0;
            int prc = s->be.prefill_batch_slice(s->be.ctx, bat_slots, s->pf_tok_buf,
                                                bat_chunks, bat_n, bat_last, bat_mtp,
                                                budget_ms, s->logits_buf);
            if (prc < 0 && !resuming_pf) {
                uint32_t retry_need = 0;
                for (uint32_t b = 0; b < bat_n; b++) {
                    retry_need += (bat_chunks[b] + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS + 1u;
                }
                ensure_kv_free_pages_ex(s, retry_need, true);
                t_pf0 = sched_now_ms();
                prc = s->be.prefill_batch_slice(s->be.ctx, bat_slots, s->pf_tok_buf,
                                                bat_chunks, bat_n, bat_last, bat_mtp,
                                                budget_ms, s->logits_buf);
            }
            double dt_pf = sched_now_ms() - t_pf0;
            if (prc == 1) {
                s->pf_active_n    = bat_n;
                s->pf_active_slot = (int32_t)bat_slots[0];
                for (uint32_t b = 0; b < bat_n; b++) {
                    s->pf_active_slots[b]  = bat_slots[b];
                    s->pf_active_chunks[b] = bat_chunks[b];
                    s->pf_active_last[b]   = bat_last[b];
                    s->pf_active_mtp[b]    = bat_mtp[b];
                }
                if (any_main_dec) {
                    double debt = dt_pf * 1.25;
                    if (debt > 200.0) debt = 200.0;
                    s->pf_debt_ms = debt;
                }
                return 1;
            }
            s->pf_active_n    = 0u;
            s->pf_active_slot = -1;
            if (prc != 0) {
                if (!resuming_pf && bat_n > 1u) {
                    /* Rollback left all batch slots clean: fall through to solo prefill
                     * on pick_idx so healthy peer sessions are not killed by one bad slot! */
                    do_batch_pf = false;
                } else {
                    for (uint32_t b = 0; b < bat_n; b++) {
                        finish_slot(s, &s->slots[bat_slots[b]], CHONK_FINISH_ERROR);
                    }
                    return 1;
                }
            }
            if (do_batch_pf) {
                if (any_main_dec) {
                    double debt = dt_pf * 1.25;
                    if (debt > 200.0) debt = 200.0;
                    s->pf_debt_ms = debt;
                }
                s->prefill_rr++;
                s->stats.prefill_chunks++;
                const uint32_t V = s->be.vocab_size;
                for (uint32_t b = 0; b < bat_n; b++) {
                    sched_slot_t *sb = &s->slots[bat_slots[b]];
                    sched_req_item_t *rb = sb->req;
                    if (!rb) continue;
                    if (rb->cancelled) {
                        finish_slot(s, sb, CHONK_FINISH_CANCELLED);
                        continue;
                    }
                    if (bat_mtp[b]) rb->mtp_synced = true;
                    rb->prefill_done += bat_chunks[b];
                    uint32_t full_end_b = (sb->lane == CHONK_LANE_MAIN)
                                          ? (rb->n_prompt / CHONK_KV_PAGE_TOKENS) * CHONK_KV_PAGE_TOKENS
                                          : 0u;
                    if (rb->prefill_done > 0 && (rb->prefill_done % CHONK_KV_PAGE_TOKENS) == 0 &&
                        (rb->prefill_done == full_end_b ||
                         (rb->align_target > 0 && rb->prefill_done == rb->align_target))) {
                        save_slot_checkpoint(s, sb, false);
                        if (rb->prefill_done == rb->align_target) rb->align_target = 0;
                    }
                    if (bat_last[b]) {
                        int32_t first_tok = sample_for_req(s, rb, s->logits_buf + (size_t)b * V);
                        (void)emit_sampled_token(s, sb, first_tok);
                    }
                }
                return 1;
            }
        }

        if (!resuming_pf && !run_util_pf && !tiny_express) {
            s->prefill_rr++;
        }

        sched_slot_t *sl = &s->slots[pick_idx];
        sched_req_item_t *r = sl->req;
        uint32_t rem = r->n_prompt - r->prefill_done;
        bool has_rem_imgs = req_has_remaining_images(r);
        bool chunk_has_imgs = false;
        bool can_preempt = (use_preempt && !has_rem_imgs);
        uint32_t chunk = 0;
        bool is_last = false;
        bool use_mtp_pf = false;

        if (resuming_pf) {
            chunk      = s->pf_active_chunks[0];
            is_last    = s->pf_active_last[0] != 0;
            use_mtp_pf = s->pf_active_mtp[0] != 0;
            chunk_has_imgs = req_range_has_images(r, r->prefill_done, r->prefill_done + chunk);
            can_preempt = (use_preempt && !chunk_has_imgs);
        } else {
            uint32_t cap;
            if (run_util_pf) {
                if (any_main_dec) {
                    /* Keep background utility prefill micro-chunked (<= 64 tok) while
                     * interactive MAIN sessions are decoding so cold SSD MoE misses
                     * never cause multi-hundred-ms decode stutters. */
                    cap = s->cfg.prefill_chunk_active < 64u ? s->cfg.prefill_chunk_active : 64u;
                } else if (any_main_pf) {
                    cap = s->cfg.prefill_chunk_active;
                } else {
                    cap = s->cfg.prefill_chunk_idle;
                }
            } else if (can_preempt) {
                cap = (any_main_dec && s->cfg.prefill_chunk_idle > preempt_active_cap)
                          ? preempt_active_cap
                          : s->cfg.prefill_chunk_idle;
            } else {
                cap = any_main_dec ? s->cfg.prefill_chunk_active
                                   : s->cfg.prefill_chunk_idle;
            }
            chunk = rem < cap ? rem : cap;

            /* Respect prefix-tree checkpoint alignment boundary (or prompt's last
             * full 64-token page boundary on MAIN lane) so GDP state is snapshotted
             * at an exact page boundary for CoW & L2 shelf reuse. One-shot UTILITY
             * lane prompts skip the 64-tok split to avoid a 2nd 40-layer sweep! */
            uint32_t full_prompt_end = (sl->lane == CHONK_LANE_MAIN)
                                       ? (r->n_prompt / CHONK_KV_PAGE_TOKENS) * CHONK_KV_PAGE_TOKENS
                                       : 0u;
            if (r->align_target > r->prefill_done && r->prefill_done + chunk > r->align_target) {
                chunk = r->align_target - r->prefill_done;
            } else if (full_prompt_end > r->prefill_done &&
                       r->prefill_done + chunk > full_prompt_end) {
                chunk = full_prompt_end - r->prefill_done;
            }
            is_last = (r->prefill_done + chunk == r->n_prompt);
            chunk_has_imgs = req_range_has_images(r, r->prefill_done, r->prefill_done + chunk);
            can_preempt = (use_preempt && !chunk_has_imgs);

            /* Evict L1 prefix leaves if KV pool needs pages for this prefill chunk. */
            uint32_t need_p = (chunk + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS + 1u;
            ensure_kv_free_pages(s, need_p);

            /* Keep Layer 40 KV synced incrementally across ALL main slots & prefill chunks
             * (including L1/L2 prefix cache hits & post-image follow-up turns!). */
            use_mtp_pf = (sl->lane == CHONK_LANE_MAIN &&
                          s->cfg.enable_mtp && s->be.has_mtp && s->be.mtp_prefill &&
                          (r->prefill_done == 0 || r->mtp_synced) &&
                          !chunk_has_imgs);
        }

        int prc = 0;
        double t_pf0 = sched_now_ms();
        uint32_t solo_need_p = (chunk + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS + 1u;
        if (can_preempt) {
            double budget_ms = 0.0;
            if (run_util_pf && any_main_dec) budget_ms = 20.0;
            else if (any_main_dec || (run_util_pf && any_main_pf)) budget_ms = 40.0;
            prc = s->be.slot_prefill_slice(s->be.ctx, sl->slot_id,
                                           r->tokens + r->prefill_done, chunk,
                                           is_last, use_mtp_pf, budget_ms,
                                           is_last ? s->logits_buf : NULL);
            if (prc < 0 && !resuming_pf) {
                ensure_kv_free_pages_ex(s, solo_need_p, true);
                t_pf0 = sched_now_ms();
                prc = s->be.slot_prefill_slice(s->be.ctx, sl->slot_id,
                                               r->tokens + r->prefill_done, chunk,
                                               is_last, use_mtp_pf, budget_ms,
                                               is_last ? s->logits_buf : NULL);
            }
            double dt_pf = sched_now_ms() - t_pf0;
            double debt_scale = run_util_pf ? 2.0 : 1.25;
            double debt_cap   = run_util_pf ? 300.0 : 200.0;
            if (prc == 1) {
                /* Yielded cleanly mid-layer-stack; resume after decode burst! */
                s->pf_active_n         = 1u;
                s->pf_active_slot      = (int32_t)sl->slot_id;
                s->pf_active_slots[0]  = sl->slot_id;
                s->pf_active_chunks[0] = chunk;
                s->pf_active_last[0]   = is_last ? 1u : 0u;
                s->pf_active_mtp[0]    = use_mtp_pf ? 1u : 0u;
                if (any_main_dec) {
                    double debt = dt_pf * debt_scale;
                    if (debt > debt_cap) debt = debt_cap;
                    s->pf_debt_ms = debt;
                }
                return 1;
            }
            s->pf_active_n    = 0u;
            s->pf_active_slot = -1;
            if (prc == 0) {
                if (use_mtp_pf) r->mtp_synced = true;
                if (any_main_dec) {
                    double debt = dt_pf * debt_scale;
                    if (debt > debt_cap) debt = debt_cap;
                    s->pf_debt_ms = debt;
                }
            }
        } else if (use_mtp_pf) {
            prc = s->be.mtp_prefill(s->be.ctx, sl->slot_id, r->tokens + r->prefill_done, chunk,
                                    is_last ? s->logits_buf : NULL);
            if (prc != 0) {
                ensure_kv_free_pages_ex(s, solo_need_p, true);
                prc = s->be.mtp_prefill(s->be.ctx, sl->slot_id, r->tokens + r->prefill_done, chunk,
                                        is_last ? s->logits_buf : NULL);
            }
            if (prc == 0) r->mtp_synced = true;
        } else if (!chunk_has_imgs || !s->be.slot_prefill_embd) {
            prc = s->be.slot_prefill(s->be.ctx, sl->slot_id,
                                     r->tokens + r->prefill_done, chunk,
                                     is_last, is_last ? s->logits_buf : NULL);
            if (prc != 0) {
                ensure_kv_free_pages_ex(s, solo_need_p, true);
                prc = s->be.slot_prefill(s->be.ctx, sl->slot_id,
                                         r->tokens + r->prefill_done, chunk,
                                         is_last, is_last ? s->logits_buf : NULL);
            }
        } else {
            /* Multimodal chunk: fuse mixed text + image spans into ONE contiguous
             * [chunk, D] embedding sweep so text<->image boundaries never trigger
             * extra 40-layer MoE SSD sweeps! Zero-copy when a single image span
             * covers the whole chunk; falls back to per-segment calls on backends
             * that don't expose embed_tokens (e.g. unit-test mocks). */
            bool use_mtp_mm = (sl->lane == CHONK_LANE_MAIN &&
                               s->cfg.enable_mtp && s->be.has_mtp &&
                               s->be.mtp_prefill && s->be.slot_mtp_prefill_embd &&
                               (r->prefill_done == 0 || r->mtp_synced));
            uint32_t start = r->prefill_done;
            uint32_t end   = r->prefill_done + chunk;

            const sched_img_span_t *full_img = NULL;
            bool dims_match = (s->be.embed_tokens != NULL && s->be.embd_dim > 0u);
            for (uint32_t i = 0; i < r->n_image_spans; i++) {
                uint32_t s0 = r->image_spans[i].pos;
                uint32_t s1 = s0 + r->image_spans[i].n_tokens;
                if (s0 <= start && s1 >= end) {
                    full_img = &r->image_spans[i];
                    break;
                }
                if (s0 < end && s1 > start && r->image_spans[i].dim != s->be.embd_dim) {
                    dims_match = false;
                }
            }

            if (full_img) {
                const float *e_ptr = full_img->embds +
                                     (size_t)(start - full_img->pos) * full_img->dim;
                if (use_mtp_mm) {
                    prc = s->be.slot_mtp_prefill_embd(
                        s->be.ctx, sl->slot_id, e_ptr, chunk,
                        is_last ? s->logits_buf : NULL);
                    if (prc != 0) {
                        ensure_kv_free_pages_ex(s, solo_need_p, true);
                        prc = s->be.slot_mtp_prefill_embd(
                            s->be.ctx, sl->slot_id, e_ptr, chunk,
                            is_last ? s->logits_buf : NULL);
                    }
                } else {
                    prc = s->be.slot_prefill_embd(
                        s->be.ctx, sl->slot_id, e_ptr, chunk,
                        is_last, is_last ? s->logits_buf : NULL);
                    if (prc != 0) {
                        ensure_kv_free_pages_ex(s, solo_need_p, true);
                        prc = s->be.slot_prefill_embd(
                            s->be.ctx, sl->slot_id, e_ptr, chunk,
                            is_last, is_last ? s->logits_buf : NULL);
                    }
                }
            } else if (dims_match) {
                const uint32_t D = s->be.embd_dim;
                float *fused = (float *)malloc((size_t)chunk * D * sizeof(float));
                if (!fused) {
                    prc = -1;
                } else {
                    uint32_t cur = start;
                    while (cur < end && prc == 0) {
                        const sched_img_span_t *hit = NULL;
                        uint32_t next_span_start = end;
                        for (uint32_t i = 0; i < r->n_image_spans; i++) {
                            uint32_t s0 = r->image_spans[i].pos;
                            uint32_t s1 = s0 + r->image_spans[i].n_tokens;
                            if (cur >= s0 && cur < s1) { hit = &r->image_spans[i]; break; }
                            if (s0 > cur && s0 < next_span_start) next_span_start = s0;
                        }
                        if (hit) {
                            uint32_t s1 = hit->pos + hit->n_tokens;
                            uint32_t seg = (s1 < end ? s1 : end) - cur;
                            memcpy(fused + (size_t)(cur - start) * D,
                                   hit->embds + (size_t)(cur - hit->pos) * D,
                                   (size_t)seg * D * sizeof(float));
                            cur += seg;
                        } else {
                            uint32_t seg = next_span_start - cur;
                            prc = s->be.embed_tokens(
                                s->be.ctx, r->tokens + cur, seg,
                                fused + (size_t)(cur - start) * D);
                            cur += seg;
                        }
                    }
                    if (prc == 0) {
                        if (use_mtp_mm) {
                            prc = s->be.slot_mtp_prefill_embd(
                                s->be.ctx, sl->slot_id, fused, chunk,
                                is_last ? s->logits_buf : NULL);
                            if (prc != 0) {
                                ensure_kv_free_pages_ex(s, solo_need_p, true);
                                prc = s->be.slot_mtp_prefill_embd(
                                    s->be.ctx, sl->slot_id, fused, chunk,
                                    is_last ? s->logits_buf : NULL);
                            }
                        } else {
                            prc = s->be.slot_prefill_embd(
                                s->be.ctx, sl->slot_id, fused, chunk,
                                is_last, is_last ? s->logits_buf : NULL);
                            if (prc != 0) {
                                ensure_kv_free_pages_ex(s, solo_need_p, true);
                                prc = s->be.slot_prefill_embd(
                                    s->be.ctx, sl->slot_id, fused, chunk,
                                    is_last, is_last ? s->logits_buf : NULL);
                            }
                        }
                    }
                    free(fused);
                }
            } else {
                uint32_t cur = start;
                while (cur < end && prc == 0) {
                    const sched_img_span_t *hit = NULL;
                    uint32_t next_span_start = end;
                    for (uint32_t i = 0; i < r->n_image_spans; i++) {
                        uint32_t s0 = r->image_spans[i].pos;
                        uint32_t s1 = s0 + r->image_spans[i].n_tokens;
                        if (cur >= s0 && cur < s1) { hit = &r->image_spans[i]; break; }
                        if (s0 > cur && s0 < next_span_start) next_span_start = s0;
                    }
                    if (hit) {
                        uint32_t s1 = hit->pos + hit->n_tokens;
                        uint32_t seg = (s1 < end ? s1 : end) - cur;
                        bool seg_last = is_last && (cur + seg == end);
                        const float *e_ptr = hit->embds + (size_t)(cur - hit->pos) * hit->dim;
                        if (use_mtp_mm) {
                            prc = s->be.slot_mtp_prefill_embd(
                                s->be.ctx, sl->slot_id, e_ptr, seg,
                                seg_last ? s->logits_buf : NULL);
                        } else {
                            prc = s->be.slot_prefill_embd(
                                s->be.ctx, sl->slot_id, e_ptr, seg,
                                seg_last, seg_last ? s->logits_buf : NULL);
                        }
                        cur += seg;
                    } else {
                        uint32_t seg = next_span_start - cur;
                        bool seg_last = is_last && (cur + seg == end);
                        if (use_mtp_mm) {
                            prc = s->be.mtp_prefill(
                                s->be.ctx, sl->slot_id, r->tokens + cur, seg,
                                seg_last ? s->logits_buf : NULL);
                        } else {
                            prc = s->be.slot_prefill(
                                s->be.ctx, sl->slot_id, r->tokens + cur, seg,
                                seg_last, seg_last ? s->logits_buf : NULL);
                        }
                        cur += seg;
                    }
                }
            }
            if (prc == 0 && use_mtp_mm) r->mtp_synced = true;
        }
        if (prc != 0) {
            finish_slot(s, sl, CHONK_FINISH_ERROR);
            return 1;
        }
        r->prefill_done += chunk;
        s->stats.prefill_chunks++;

        /* Save exact checkpoint ONLY at the prompt's final full 64-token page boundary
         * or an explicit prefix-alignment boundary — NEVER on every intermediate 2K chunk
         * (prevents 34x L1 eviction / SSD shelf thrashing on 80K prompts!). */
        uint32_t full_end_s = (sl->lane == CHONK_LANE_MAIN)
                              ? (r->n_prompt / CHONK_KV_PAGE_TOKENS) * CHONK_KV_PAGE_TOKENS
                              : 0u;
        if (r->prefill_done > 0 && (r->prefill_done % CHONK_KV_PAGE_TOKENS) == 0 &&
            (r->prefill_done == full_end_s ||
             (r->align_target > 0 && r->prefill_done == r->align_target))) {
            save_slot_checkpoint(s, sl, false);
            if (r->prefill_done == r->align_target) r->align_target = 0;
        }

        if (is_last) {
            int32_t first_tok = sample_for_req(s, r, s->logits_buf);
            (void)emit_sampled_token(s, sl, first_tok);
        }
    }

    return 1;
}

int chonk_sched_step(chonk_sched_t *s) {
    int rc = chonk_sched_step_inner(s);
    if (s) {
        for (uint32_t i = 0; i < s->n_slots; i++) {
            sched_slot_t *sl = &s->slots[i];
            if (sl->req) {
                atomic_store_explicit(&sl->pub_prefill_done, sl->req->prefill_done, memory_order_relaxed);
                atomic_store_explicit(&sl->pub_generated, sl->req->generated, memory_order_relaxed);
                atomic_store_explicit(&sl->pub_seq_pos, s->be.slot_seq_pos(s->be.ctx, sl->slot_id), memory_order_relaxed);
            }
        }
    }
    return rc;
}

/* ------------------------------------------------------------------ */
/* Clean SIGTERM Shelf Flush & Introspection                           */
/* ------------------------------------------------------------------ */

uint32_t chonk_sched_flush_shelf(chonk_sched_t *s) {
    if (!s || !s->cfg.shelf) return 0u;
    drain_async_spills(s);
    uint64_t before = s->stats.shelf_spills;

    /* 1) Spill all L1 RAM checkpoints not yet on shelf. */
    for (uint32_t i = 0; i < s->ckpt_count; i++) {
        ckpt_spill_to_shelf_sync(s, &s->ckpts[i]);
    }
    /* 2) Spill all active slots that have >= 1 full 64-token page. */
    for (uint32_t i = 0; i < s->n_slots; i++) {
        if (s->slots[i].req &&
            (s->slots[i].req->prefill_done >= CHONK_KV_PAGE_TOKENS ||
             s->slots[i].req->dec_ckpt_n_full > 0u)) {
            save_slot_checkpoint(s, &s->slots[i], true /* spill now */);
        }
    }
    drain_async_spills(s);
    return (uint32_t)(s->stats.shelf_spills - before);
}

uint32_t chonk_sched_get_slots(chonk_sched_t *s, chonk_sched_slot_info_t *out,
                               uint32_t max_out) {
    if (!s || !out) return 0u;
    pthread_mutex_lock(&s->mu);
    uint32_t n = s->n_slots < max_out ? s->n_slots : max_out;
    for (uint32_t i = 0; i < n; i++) {
        const sched_slot_t *sl = &s->slots[i];
        out[i].slot_id = sl->slot_id;
        out[i].lane    = sl->lane;
        out[i].max_ctx = sl->max_ctx;
        out[i].busy    = (sl->req != NULL);
        if (sl->req) {
            uint32_t pfd = atomic_load_explicit(&sl->pub_prefill_done, memory_order_relaxed);
            out[i].prefilling        = (pfd < sl->req->n_prompt);
            out[i].req_id            = sl->req->req_id;
            out[i].seq_pos           = atomic_load_explicit(&sl->pub_seq_pos, memory_order_relaxed);
            out[i].prompt_tokens     = sl->req->n_prompt;
            out[i].cache_read_tokens = sl->req->cache_read_tokens;
            out[i].generated_tokens  = atomic_load_explicit(&sl->pub_generated, memory_order_relaxed);
        } else {
            out[i].prefilling        = false;
            out[i].req_id            = 0;
            out[i].seq_pos           = 0;
            out[i].prompt_tokens     = 0;
            out[i].cache_read_tokens = 0;
            out[i].generated_tokens  = 0;
        }
    }
    pthread_mutex_unlock(&s->mu);
    return n;
}

void chonk_sched_get_stats(chonk_sched_t *s, chonk_sched_stats_t *out) {
    if (!s || !out) return;
    pthread_mutex_lock(&s->mu);
    *out = s->stats;
    out->active_main = 0;
    out->active_utility = 0;
    for (uint32_t i = 0; i < s->n_slots; i++) {
        if (!s->slots[i].req) continue;
        if (s->slots[i].lane == CHONK_LANE_UTILITY) out->active_utility++;
        else out->active_main++;
    }
    out->queued_main    = s->q_main_len;
    out->queued_utility = s->q_util_len;
    pthread_mutex_unlock(&s->mu);
}
