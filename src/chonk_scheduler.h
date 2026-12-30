/*
 * chonk_scheduler.h — Continuous-batching multi-session scheduler for chonky-girl.
 *
 * Manages:
 *   - 5 x 400K main slots (0..4) + optional 1 x 60K utility slot (5, X-Lane: utility)
 *     sharing the unified 1.4M lazy-slab Q8_0 KV pool (chonk_kv_pool_t).
 *   - L1 RAM CoW prefix sharing (chonk_prefix_tree_t + bounded FP32 GDP checkpoint pool).
 *   - L2 External-SSD cold session shelf (chonk_shelf, 20 GiB hard LRU cap, F_NOCACHE):
 *     spills on RAM eviction/release AND clean SIGTERM flush (chonk_sched_flush_shelf).
 *   - Decode-priority chunked prefill interleaving (bounds p99 ITL under concurrent load).
 *   - Batch-adaptive Native MTP (enabled at B=1 main with rolling EMA guard; disabled
 *     at B>=2 in favor of ragged multi-slot decode_batch + 1-token utility piggyback).
 *
 * Threading: scheduler core runs on a single engine thread; request submission /
 * cancellation / status queries are thread-safe via an internal mutex.
 */
#ifndef CHONK_SCHEDULER_H
#define CHONK_SCHEDULER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "chonk_kv_pool.h"
#include "chonk_model.h"
#include "chonk_sampler.h"
#include "chonk_shelf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct chonk_sched chonk_sched_t;

typedef enum {
    CHONK_LANE_MAIN    = 0,
    CHONK_LANE_UTILITY = 1,
} chonk_lane_t;

typedef enum {
    CHONK_FINISH_NONE      = 0,
    CHONK_FINISH_EOS       = 1,
    CHONK_FINISH_LENGTH    = 2,
    CHONK_FINISH_STOP      = 3,
    CHONK_FINISH_CANCELLED = 4,
    CHONK_FINISH_ERROR     = 5,
} chonk_finish_reason_t;

#ifndef CHONK_FINISH_CAUSE_DEFINED
#define CHONK_FINISH_CAUSE_DEFINED
typedef enum chonk_finish_cause {
    CHONK_CAUSE_NONE = 0,
    CHONK_CAUSE_PROMPT_TOO_LONG = 1,
    CHONK_CAUSE_KV_EXHAUSTED = 2,
    CHONK_CAUSE_FORWARD_FAILED = 3,
    CHONK_CAUSE_IMAGE_FAILED = 4,
    CHONK_CAUSE_OOM = 5
} chonk_finish_cause_t;
#endif

typedef enum {
    CHONK_CACHE_MISS     = 0,
    CHONK_CACHE_L1_RAM   = 1,
    CHONK_CACHE_L2_SHELF = 2,
} chonk_cache_source_t;

enum {
    CHONK_SCHED_OK     =  0,
    CHONK_SCHED_EINVAL = -1,
    CHONK_SCHED_EBUSY  = -2, /* queue full => HTTP 429/503 */
    CHONK_SCHED_ENOMEM = -3,
    CHONK_SCHED_EERR   = -4,
};

/* Optional grammar/logit-mask callback (Step 6 chonk_grammar integration).
 * Fills mask[0..vocab-1] (1=allowed, 0=banned); return false to leave unmasked. */
typedef bool (*chonk_sched_mask_fn)(uint64_t req_id, uint8_t *mask,
                                    int32_t vocab, void *user);

/* Optional dynamic MTP eligibility hook. When set, overrides the default
 * (mask_fn == NULL) gate so requests with conditional masks (e.g. Anthropic
 * thinking.budget_tokens) still run Native MTP whenever no mask is imminent. */
typedef bool (*chonk_sched_mtp_allow_fn)(uint64_t req_id, void *user);

/* Called for every generated token (tok_id >= 0) and once on terminal event
 * (is_done = true, tok_id may be -1 if finished without emitting a new token). */
typedef void (*chonk_sched_token_cb)(uint64_t              req_id,
                                     int32_t               tok_id,
                                     bool                  is_done,
                                     chonk_finish_reason_t reason,
                                     uint32_t              prompt_tokens,
                                     uint32_t              cache_read_tokens,
                                     chonk_cache_source_t  cache_source,
                                     void                 *user);

/* Backend vtable: default uses live chonk_model_t; Tier-1 tests inject a mock. */
typedef struct chonk_sched_backend {
    void     *ctx;
    uint32_t  vocab_size;
    int32_t   eos_token;
    uint32_t  n_slots;
    bool      has_mtp;
    uint32_t  mtp_h_dim;
    uint32_t  embd_dim;          /* optional: model embedding dim for fused multimodal prefill */
    size_t    gdp_state_bytes;
    size_t    kv_page_bytes;
    size_t    mtp_kv_page_bytes; /* optional: Layer-40 1-layer KV bytes/page */
    chonk_kv_pool_t *(*kv_pool)(void *ctx);
    chonk_kv_pool_t *(*mtp_kv_pool)(void *ctx);
    void (*slot_reset)(void *ctx, uint32_t slot);
    uint32_t (*slot_seq_pos)(void *ctx, uint32_t slot);
    int  (*slot_prefill)(void *ctx, uint32_t slot, const int32_t *tokens,
                         uint32_t n_tokens, bool compute_logits,
                         float *out_logits_last);
    /* Optional layer-preemptible single-chunk prefill (returns 0=done, 1=yielded, <0=err). */
    int  (*slot_prefill_slice)(void *ctx, uint32_t slot, const int32_t *tokens,
                               uint32_t n_tokens, bool compute_logits,
                               bool with_mtp, double budget_ms,
                               float *out_logits_last);
    /* Optional layer-preemptible ragged multi-slot concurrent prefill batch. */
    int  (*prefill_batch_slice)(void *ctx, const uint32_t *slot_ids,
                                const int32_t *tokens_flat, const uint32_t *row_cnt,
                                uint32_t B, const uint8_t *compute_logits,
                                const uint8_t *with_mtp, double budget_ms,
                                float *out_logits_flat);
    int  (*slot_prefill_embd)(void *ctx, uint32_t slot, const float *embds,
                              uint32_t n_tokens, bool compute_logits,
                              float *out_logits_last);
    int  (*slot_mtp_prefill_embd)(void *ctx, uint32_t slot, const float *embds,
                                  uint32_t n_tokens, float *out_logits_last);
    /* Optional CPU token_embd lookup to fuse mixed text + image spans in one sweep. */
    int  (*embed_tokens)(void *ctx, const int32_t *tokens, uint32_t n_tokens,
                         float *out_embds);
    int  (*decode_batch)(void *ctx, const uint32_t *slot_ids,
                         const int32_t *tokens, uint32_t B,
                         float *out_logits_flat);
    int  (*export_gdp)(void *ctx, uint32_t slot, void *out_gdp);
    int  (*import_gdp)(void *ctx, uint32_t slot, const void *gdp_buf);
    int  (*get_pages)(void *ctx, uint32_t slot, uint32_t *out_ppages,
                      uint32_t max_pages, uint32_t *out_n_full);
    int  (*attach_pages)(void *ctx, uint32_t slot, const uint32_t *ppages,
                         uint32_t n_pages, const void *gdp_ckpt);
    int  (*export_kv)(void *ctx, uint32_t slot, uint32_t n_pages, void *out_kv);
    int  (*import_kv)(void *ctx, uint32_t slot, uint32_t n_pages, const void *kv_buf);
    int  (*alloc_kv)(void *ctx, uint32_t slot, uint32_t n_pages);
    int  (*write_kv_pages)(void *ctx, uint32_t slot, uint32_t start_page,
                           uint32_t n_pages, const void *kv_buf);
    /* Optional per-slot MTP hooks (slots 0..n_main_slots-1). */
    int  (*mtp_prefill)(void *ctx, uint32_t slot, const int32_t *tokens,
                        uint32_t n_tokens, float *out_logits_last);
    int  (*mtp_draft)(void *ctx, uint32_t slot, int32_t id_last, uint32_t K,
                      float temp, float p_min, uint64_t *rng_state,
                      int32_t *out_draft_ids, float *out_draft_probs_flat);
    int  (*mtp_verify)(void *ctx, uint32_t slot, int32_t id_last,
                       const int32_t *draft_ids, uint32_t n_draft,
                       float *out_logits_all);
    int  (*mtp_commit)(void *ctx, uint32_t slot, uint32_t n_acc,
                       const int32_t *draft_ids);
    int  (*mtp_sync_after_batch)(void *ctx, const uint32_t *slot_ids,
                                 const int32_t *tokens, const uint8_t *sync_mask,
                                 uint32_t B);
    int  (*mtp_draft_batch)(void *ctx, const uint32_t *slot_ids,
                            const int32_t *id_last, const uint32_t *k_req,
                            const float *temp, float p_min, uint64_t *rng_states,
                            uint32_t B, int32_t *out_draft_ids,
                            uint32_t *out_n_draft, uint8_t *out_did_step0,
                            float *out_draft_probs_flat, uint32_t *out_prob_off);
    int  (*mtp_verify_batch)(void *ctx, const uint32_t *slot_ids,
                             const int32_t *id_last, const int32_t *draft_ids_flat,
                             const uint32_t *n_draft, uint32_t B,
                             float *out_logits_all, uint32_t *out_row_off);
    int  (*mtp_commit_batch)(void *ctx, const uint32_t *slot_ids,
                             const int32_t *id_last, const int32_t *draft_ids_flat,
                             const uint32_t *n_acc, const uint8_t *did_step0,
                             const uint8_t *sync_mask, uint32_t B);
    int  (*get_mtp_ckpt)(void *ctx, uint32_t slot, uint32_t *out_ppages,
                         uint32_t max_pages, uint32_t *out_n_full,
                         float *out_pending_h);
    int  (*attach_mtp_ckpt)(void *ctx, uint32_t slot, const uint32_t *ppages,
                            uint32_t n_pages, const float *pending_h);
    /* Optional zero-copy unified-memory logits & GPU argmax/stats accessors (R3-7 / R6-7). */
    const float *(*logits_ptr)(void *ctx);
    int32_t      (*logit_argmax)(void *ctx, uint32_t row);
    int          (*logit_stats)(void *ctx, uint32_t row, chonk_logit_hint_t *out_hint);
    int          (*mtp_draft_sparse)(void *ctx, uint32_t slot, int32_t id_last, uint32_t K,
                                     float temp, float p_min, uint64_t *rng_state,
                                     int32_t *out_draft_ids, chonk_sparse_dist_t *out_sparse,
                                     float *out_draft_probs_flat);
    int          (*mtp_draft_batch_sparse)(void *ctx, const uint32_t *slot_ids,
                                           const int32_t *id_last, const uint32_t *k_req,
                                           const float *temp, float p_min, uint64_t *rng_states,
                                           uint32_t B, int32_t *out_draft_ids,
                                           uint32_t *out_n_draft, uint8_t *out_did_step0,
                                           chonk_sparse_dist_t *out_sparse,
                                           float *out_draft_probs_flat, uint32_t *out_prob_off);
    /* Optional zero-copy lazy KV & Layer-40 MTP shelf persistence hooks. */
    int          (*export_kv_pages)(void *ctx, const uint32_t *ppages,
                                    uint32_t n_pages, void *out_kv);
    int          (*export_mtp_kv_pages)(void *ctx, const uint32_t *ppages,
                                        uint32_t n_pages, void *out_kv);
    int          (*import_mtp_ckpt)(void *ctx, uint32_t slot, uint32_t n_pages,
                                    const void *kv_buf, const float *pending_h);
    int          (*alloc_mtp_kv)(void *ctx, uint32_t slot, uint32_t n_pages);
    int          (*write_mtp_kv_pages)(void *ctx, uint32_t slot, uint32_t start_page,
                                       uint32_t n_pages, const void *kv_buf);
    int          (*set_mtp_pending_h)(void *ctx, uint32_t slot, const float *pending_h);
} chonk_sched_backend_t;

typedef struct chonk_sched_cfg {
    uint32_t n_main_slots;         /* default: 5 (slots 0..4)                 */
    bool     enable_utility_lane;  /* default: true (slot 5, 60K cap)         */
    uint32_t main_max_ctx;         /* default: 409600 (400K)                  */
    uint32_t utility_max_ctx;      /* default: 61440  (60K)                   */
    uint32_t max_queue_main;       /* default: 16 (overload => EBUSY / 429)   */
    uint32_t max_queue_utility;    /* default: 32                              */
    uint32_t utility_prefill_stride; /* default: 8 (1 utility prefill slice per N main decode steps when main active; 1 = unthrottled) */
    uint32_t utility_decode_stride;  /* default: 4 (1 utility decode step per N main decode steps when main active; 1 = unthrottled) */
    uint32_t prefill_chunk_active; /* default: 256 (while decoders active)    */
    uint32_t prefill_chunk_idle;   /* default: 512 (no decoders active)       */
    uint32_t max_ram_ckpts;        /* default: 5 (~151 MiB FP32 GDP L1 cache, 1 per main session) */
    bool     enable_mtp;           /* default: true if backend has_mtp        */
    uint32_t mtp_k;                /* default: 2 (1..4)                       */
    float    mtp_p_min;            /* default: 0.4f                           */
    chonk_shelf *shelf;            /* optional L2 external-SSD shelf (borrowed)*/
} chonk_sched_cfg_t;

typedef struct chonk_sched_image_span {
    uint32_t     pos;      /* start token offset in prompt_tokens */
    uint32_t     n_tokens; /* number of vision tokens             */
    uint32_t     dim;      /* embedding dim (3072)                */
    const float *embds;    /* [n_tokens, dim] FP32 (copied on submit) */
} chonk_sched_image_span_t;

typedef struct chonk_sched_req {
    uint64_t                       req_id;         /* optional pre-reserved ID; 0 = auto-assign */
    const int32_t                  *prompt_tokens;
    uint32_t                        n_prompt;
    const uint8_t                  *has_image_mask; /* optional [n_prompt] (multimodal CoW rule) */
    const chonk_sched_image_span_t *image_spans;    /* optional sorted non-overlapping vision spans */
    uint32_t                        n_image_spans;
    uint32_t                        max_tokens;     /* max generated tokens (default 512) */
    chonk_lane_t           lane;
    chonk_sampler_params_t sampler;
    int32_t                stop_tokens[8];
    uint32_t               n_stop_tokens;
    chonk_sched_mask_fn      mask_fn;        /* optional grammar/budget mask hook */
    chonk_sched_mtp_allow_fn mtp_allow_fn;   /* optional dynamic MTP gate (NULL => mask_fn == NULL) */
    chonk_sched_token_cb     on_token;       /* required callback          */
    void                  *user;
} chonk_sched_req_t;

typedef struct chonk_sched_slot_info {
    uint32_t     slot_id;
    chonk_lane_t lane;
    bool         busy;
    bool         prefilling;
    uint64_t     req_id;
    uint32_t     seq_pos;
    uint32_t     max_ctx;
    uint32_t     prompt_tokens;
    uint32_t     cache_read_tokens;
    uint32_t     generated_tokens;
} chonk_sched_slot_info_t;

typedef struct chonk_sched_req_stats {
    uint32_t mtp_rounds;
    uint32_t mtp_drafted;
    uint32_t mtp_accepted;
} chonk_sched_req_stats_t;

typedef struct chonk_sched_stats {
    uint64_t steps;
    uint64_t decode_batches;
    uint64_t mtp_rounds;
    uint64_t mtp_drafted;
    uint64_t mtp_accepted;
    uint64_t prefill_chunks;
    uint64_t l1_ram_hits;
    uint64_t l2_shelf_hits;
    uint64_t cache_misses;
    uint64_t shelf_spills;
    uint32_t active_main;
    uint32_t active_utility;
    uint32_t queued_main;
    uint32_t queued_utility;
    double   mtp_accept_ema;
} chonk_sched_stats_t;

/* Create scheduler backed by a live chonk_model_t (eos_token from tokenizer). */
chonk_sched_t *chonk_sched_create(chonk_model_t *model, int32_t eos_token,
                                  const chonk_sched_cfg_t *cfg);

/* Create scheduler with an explicit backend vtable (for Tier-1 unit tests). */
chonk_sched_t *chonk_sched_create_with_backend(const chonk_sched_backend_t *backend,
                                               const chonk_sched_cfg_t     *cfg);

/* Destroy scheduler (releases slots, L1 checkpoints, prefix tree). Does NOT
 * close the borrowed chonk_shelf or free chonk_model_t. */
void chonk_sched_destroy(chonk_sched_t *s);

/* Submit a request. On success writes assigned req_id (>0) to *out_req_id and
 * returns CHONK_SCHED_OK. Returns CHONK_SCHED_EBUSY if lane queue is full. */
int chonk_sched_submit(chonk_sched_t *s, const chonk_sched_req_t *req,
                       uint64_t *out_req_id);

/* Reserve an ID before publishing request callback state to other threads. */
uint64_t chonk_sched_reserve_id(chonk_sched_t *s);

/* Cancel a queued or active request cleanly (idempotent). */
int chonk_sched_cancel(chonk_sched_t *s, uint64_t req_id);

/* Cause associated with the most recently completed failed request. */
chonk_finish_cause_t chonk_sched_last_finish_cause(const chonk_sched_t *s);

/* Per-request MTP stats for the most recently completed request matching req_id. */
bool chonk_sched_last_req_stats(const chonk_sched_t *s, uint64_t req_id,
                                chonk_sched_req_stats_t *out);

/* Run one scheduler iteration (admit -> decode batch / MTP -> 1 prefill chunk).
 * Returns >0 if work was performed, 0 if completely idle, <0 on fatal error. */
int chonk_sched_step(chonk_sched_t *s);

/* Flush all active slots and L1-cached checkpoints to L2 chonk_shelf (SIGTERM).
 * Returns number of sessions flushed to shelf. */
uint32_t chonk_sched_flush_shelf(chonk_sched_t *s);

/* Thread-safe introspection for /slots and /health endpoints. */
uint32_t chonk_sched_get_slots(chonk_sched_t *s, chonk_sched_slot_info_t *out,
                               uint32_t max_out);
void     chonk_sched_get_stats(chonk_sched_t *s, chonk_sched_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_SCHEDULER_H */
