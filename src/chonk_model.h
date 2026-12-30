/*
 * chonk_model.h — NemoChonk-Nano 40-layer forward pass + weight/desk loader.
 *
 * Step 2 exact unfused forward pass built over:
 *   - chonk_gguf  (multi-split header parser, zero full-file mmap)
 *   - chonk_metal (Metal 4 runtime, permanent residency set, chunked buffers)
 *   - chonk_ops   (all 20 exact NemoChonk GPU kernels)
 *   - chonk_desk  (global pure-LRU MXFP4 routed-expert RAM desk, 1-2x SSD)
 *
 * Memory discipline:
 *   - Dense staff (~5.07 GiB) loaded via F_NOCACHE pread into <= 4 GiB
 *     unified Metal chunks (500 ms pause between chunks) pinned in residency.
 *   - Routed experts (44.6 GiB MXFP4) streamed on demand into a configurable
 *     desk pool (auto-sized to keep >= 16 GiB free on the host).
 *   - Single-sequence flat Q8_0 KV + FP32 GDP state in Step 2 (Step 3 replaces
 *     flat KV with chonk_kv_pool lazy slabs and aliased scratch).
 */

#ifndef CHONK_MODEL_H
#define CHONK_MODEL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "chonk_desk.h"
#include "chonk_gguf.h"
#include "chonk_kv_pool.h"
#include "chonk_sampler.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct chonk_model chonk_model_t;

#define CHONK_MTP_MAX_K        4u
#define CHONK_MTP_BATCH_MAX_T  8u
#define CHONK_MAX_SLOTS        8u

typedef struct chonk_model_cfg {
    const char *model_path;       /* required: shard 1 (or single) GGUF path */
    const char *mirror_path;      /* optional: 2nd SSD byte-identical copy   */
    const char *mtp_path;         /* optional: native MTP Layer 40 GGUF path */
    uint32_t    n_slots;          /* 0 => 1 (single slot); server uses 6     */
    uint32_t    max_seq_len;      /* 0 => default 409600                     */
    uint32_t    max_batch_tokens; /* 0 => default 512                        */
    uint32_t    desk_mib;         /* 0 => auto (<= 32768 MiB, >= 16 GiB free)*/
    uint32_t    io_workers;       /* 0 => default 8                          */
    bool        verbose;          /* print memory breakdown & load stats     */
} chonk_model_cfg_t;

typedef struct chonk_model_profile {
    uint64_t n_tokens;
    double   embed_ms;
    double   gdp_ms;
    double   mqa_ms;
    double   dense_ffn_ms;
    double   moe_route_ms;
    double   moe_desk_io_ms;
    double   moe_exps_ms;
    double   moe_shared_ms;
    double   lm_head_ms;
    double   total_ms;
    uint64_t desk_hits;
    uint64_t desk_misses;
} chonk_model_profile_t;

/*
 * Optional surgical checkpoint callback for --verify-goldens.
 * Exactly one of f32_data / i32_data is non-NULL.
 * Names emitted when probe != NULL:
 *   "embd"              f32 [T, D]
 *   "attn_norm-<il>"    f32 [T, D]          (il in 0..3)
 *   "ffn_moe_probs-3"   f32 [T, 512]        (sigmoid(router_logits))
 *   "ffn_moe_topk-3"    i32 [T, 10]
 *   "ffn_moe_weights-3" f32 [T, 10]
 *   "l_out-<il>"        f32 [T, 3, D]       (il in 0..3, 39)
 *   "result_norm"       f32 [D]             (last token only)
 *   "result_output"     f32 [vocab_size]    (last token only)
 */
typedef void (*chonk_model_probe_fn)(const char    *name,
                                     const float   *f32_data,
                                     const int32_t *i32_data,
                                     uint32_t       n_elems,
                                     void          *user);

/* Load model dense staff, initialize Metal + ops + expert desk + state.
 * Returns NULL on failure (logs diagnostic to stderr). */
chonk_model_t *chonk_model_load(const chonk_model_cfg_t *cfg);

/* Release all GPU buffers, residency entries, desk workers, and file fds. */
void chonk_model_free(chonk_model_t *m);

/* Reset KV cursor to 0 and zero all GDP conv/recurrent states. */
void chonk_model_reset_state(chonk_model_t *m);

/* Run exact 40-layer forward pass on tokens[0..n_tokens-1] at current seq_pos,
 * advancing seq_pos by n_tokens. If out_logits_last != NULL, copies the final
 * token's [vocab_size] FP32 logits into it and checks for NaN/Inf.
 * If prof != NULL, accumulates per-stage wall/GPU timings into *prof.
 * Returns 0 on success, -1 on error (OOB seq_len, NaN/Inf, I/O or GPU error). */
int chonk_model_forward(chonk_model_t         *m,
                        const int32_t         *tokens,
                        uint32_t               n_tokens,
                        float                 *out_logits_last,
                        chonk_model_probe_fn   probe,
                        void                  *probe_user,
                        chonk_model_profile_t *prof);

/* Native MTP Layer 40 speculative decoding API (requires cfg->mtp_path). */
bool             chonk_model_has_mtp(const chonk_model_t *m);
chonk_kv_pool_t *chonk_model_mtp_kv_pool(chonk_model_t *m);

/* Per-slot Native MTP API (works on ANY slot 0..n_slots-1). */
int chonk_model_slot_mtp_prefill(chonk_model_t         *m,
                                 uint32_t               slot,
                                 const int32_t         *tokens,
                                 uint32_t               n_tokens,
                                 float                 *out_logits_last,
                                 chonk_model_profile_t *prof);
int chonk_model_slot_mtp_draft(chonk_model_t         *m,
                               uint32_t               slot,
                               int32_t                id_last,
                               uint32_t               K,
                               float                  temp,
                               float                  p_min,
                               uint64_t              *rng_state,
                               int32_t               *out_draft_ids,
                               float                 *out_draft_probs_flat,
                               chonk_model_profile_t *prof);
int chonk_model_slot_mtp_draft_sparse(chonk_model_t         *m,
                                      uint32_t               slot,
                                      int32_t                id_last,
                                      uint32_t               K,
                                      float                  temp,
                                      float                  p_min,
                                      uint64_t              *rng_state,
                                      int32_t               *out_draft_ids,
                                      chonk_sparse_dist_t   *out_draft_sparse,
                                      float                 *out_draft_probs_flat,
                                      chonk_model_profile_t *prof);
int chonk_model_slot_mtp_verify(chonk_model_t         *m,
                                uint32_t               slot,
                                int32_t                id_last,
                                const int32_t         *draft_ids,
                                uint32_t               n_draft,
                                float                 *out_logits_all,
                                chonk_model_profile_t *prof);
int chonk_model_slot_mtp_commit(chonk_model_t         *m,
                                uint32_t               slot,
                                uint32_t               n_acc,
                                const int32_t         *draft_ids,
                                chonk_model_profile_t *prof);

/* Keep Layer 40 KV & pending_h synced for masked slots right after decode_batch
 * (uses result_norm already produced by decode_batch; KV-only, <0.5 ms). */
int chonk_model_mtp_sync_after_batch(chonk_model_t  *m,
                                     const uint32_t *slot_ids,
                                     const int32_t  *tokens,
                                     const uint8_t  *sync_mask,
                                     uint32_t        B);

/* Batched multi-slot Native MTP API (B = 1..CHONK_MAX_SLOTS, sum(k_req) <= 4,
 * T_total = sum(n_draft + 1) <= CHONK_MTP_BATCH_MAX_T = 8). Non-speculative
 * slots (utility lane, grammar-constrained, etc.) pass k_req[b] = 0 and
 * piggyback as 1-token decode rows in the exact same trunk verify pass! */
int chonk_model_mtp_draft_batch(chonk_model_t         *m,
                                const uint32_t        *slot_ids,
                                const int32_t         *id_last,
                                const uint32_t        *k_req,
                                const float           *temp,
                                float                  p_min,
                                uint64_t              *rng_states,
                                uint32_t               B,
                                int32_t               *out_draft_ids,
                                uint32_t              *out_n_draft,
                                uint8_t               *out_did_step0,
                                float                 *out_draft_probs_flat,
                                uint32_t              *out_prob_off,
                                chonk_model_profile_t *prof);
int chonk_model_mtp_draft_batch_sparse(chonk_model_t         *m,
                                       const uint32_t        *slot_ids,
                                       const int32_t         *id_last,
                                       const uint32_t        *k_req,
                                       const float           *temp,
                                       float                  p_min,
                                       uint64_t              *rng_states,
                                       uint32_t               B,
                                       int32_t               *out_draft_ids,
                                       uint32_t              *out_n_draft,
                                       uint8_t               *out_did_step0,
                                       chonk_sparse_dist_t   *out_draft_sparse,
                                       float                 *out_draft_probs_flat,
                                       uint32_t              *out_prob_off,
                                       chonk_model_profile_t *prof);
int chonk_model_mtp_verify_batch(chonk_model_t         *m,
                                 const uint32_t        *slot_ids,
                                 const int32_t         *id_last,
                                 const int32_t         *draft_ids_flat,
                                 const uint32_t        *n_draft,
                                 uint32_t               B,
                                 float                 *out_logits_all,
                                 uint32_t              *out_row_off,
                                 chonk_model_profile_t *prof);
int chonk_model_mtp_commit_batch(chonk_model_t         *m,
                                 const uint32_t        *slot_ids,
                                 const int32_t         *id_last,
                                 const int32_t         *draft_ids_flat,
                                 const uint32_t        *n_acc,
                                 const uint8_t         *did_step0,
                                 const uint8_t         *sync_mask,
                                 uint32_t               B,
                                 chonk_model_profile_t *prof);

/* Zero-copy CoW MTP Layer 40 checkpoint helpers (L1 prefix cache hits keep MTP!). */
int chonk_model_slot_get_mtp_ckpt(const chonk_model_t *m, uint32_t slot,
                                  uint32_t *out_ppages, uint32_t max_pages,
                                  uint32_t *out_n_full, float *out_pending_h);
int chonk_model_slot_attach_mtp_ckpt(chonk_model_t *m, uint32_t slot,
                                     const uint32_t *ppages, uint32_t n_pages,
                                     const float *pending_h);

/* Legacy slot-0 convenience wrappers (delegate to slot=0 per-slot API). */
int chonk_model_forward_mtp_prefill(chonk_model_t         *m,
                                    const int32_t         *tokens,
                                    uint32_t               n_tokens,
                                    float                 *out_logits_last,
                                    chonk_model_profile_t *prof);

/* Draft up to K (1..CHONK_MTP_MAX_K) tokens from id_last using pinned Layer 40.
 * If temp <= 0.0f: greedy draft (out_draft_probs_flat ignored).
 * If temp > 0.0f: samples from softmax(logits/temp) using *rng_state and writes
 * full draft probability distribution [n_draft, vocab] into out_draft_probs_flat
 * (if non-NULL) for exact lossless chonk_sampler_spec_verify().
 * Stops early if top-1 draft probability < p_min (set p_min=0 to always draft K).
 * Returns number of drafted tokens (0..K), or -1 on error. */
int chonk_model_mtp_draft(chonk_model_t         *m,
                          int32_t                id_last,
                          uint32_t               K,
                          float                  temp,
                          float                  p_min,
                          uint64_t              *rng_state,
                          int32_t               *out_draft_ids,
                          float                 *out_draft_probs_flat,
                          chonk_model_profile_t *prof);

/* Verify [id_last, draft_ids[0..n_draft-1]] in ONE trunk batch (T = n_draft+1),
 * saving zero-replay GDP snapshots and writing [T, vocab_size] logits to
 * out_logits_all. Follow with chonk_model_mtp_commit(). */
int chonk_model_mtp_verify(chonk_model_t         *m,
                           int32_t                id_last,
                           const int32_t         *draft_ids,
                           uint32_t               n_draft,
                           float                 *out_logits_all,
                           chonk_model_profile_t *prof);

/* Roll back trunk GDP state (zero replay) and seq_pos to pos0 + n_acc + 1,
 * refresh MTP Layer 40 KV for accepted drafts (1..n_acc) with true trunk hidden
 * states, and set pending_h = verify_h[n_acc]. */
int chonk_model_mtp_commit(chonk_model_t         *m,
                           uint32_t               n_acc,
                           const int32_t         *draft_ids,
                           chonk_model_profile_t *prof);

/* ------------------------------------------------------------------ */
/* Step 5: Multi-Slot State, Ragged Batched Decode & Checkpoint I/O.   */
/* ------------------------------------------------------------------ */

uint32_t         chonk_model_n_slots(const chonk_model_t *m);
uint32_t         chonk_model_slot_seq_pos(const chonk_model_t *m, uint32_t slot);
void             chonk_model_slot_reset(chonk_model_t *m, uint32_t slot);
chonk_kv_pool_t *chonk_model_kv_pool(chonk_model_t *m);

/* Prefill tokens[0..n_tokens-1] into `slot` (chunked by max_batch_tokens). */
int chonk_model_slot_forward_prefill(chonk_model_t         *m,
                                     uint32_t               slot,
                                     const int32_t         *tokens,
                                     uint32_t               n_tokens,
                                     bool                   compute_logits,
                                     float                 *out_logits_last,
                                     chonk_model_profile_t *prof);

/* Layer-preemptible single-chunk prefill (n_tokens <= max_batch_tokens).
 * Uses a dedicated persistent streams buffer so another slot can run decode
 * steps between layers with 0 extra compute and Tier-A memcmp==0 parity!
 *   budget_ms <= 0.0 : run all remaining layers to completion.
 *   budget_ms >  0.0 : yield at a layer boundary once elapsed >= budget_ms.
 * Returns:
 *    0 = chunk completed (slot_seq_pos advanced, logits & optional MTP done)
 *    1 = yielded mid-layer-stack (call again with same slot/tokens to resume)
 *   -1 = error. */
int chonk_model_slot_prefill_slice(chonk_model_t         *m,
                                   uint32_t               slot,
                                   const int32_t         *tokens,
                                   uint32_t               n_tokens,
                                   bool                   compute_logits,
                                   bool                   with_mtp,
                                   double                 budget_ms,
                                   float                 *out_logits_last,
                                   chonk_model_profile_t *prof);

/* Layer-preemptible ragged multi-slot concurrent prefill: packs B slots
 * (1 <= B <= CHONK_MAX_SLOTS, sum(row_cnt) <= max_batch_tokens) into ONE trunk
 * pass so SSD routed experts & dense weights are read ONCE across all slots!
 * out_logits_flat (if non-NULL) is [B, vocab_size]; only slots with
 * compute_logits[b] != 0 are written at out_logits_flat + b * vocab_size.
 * Returns 0 = completed, 1 = yielded mid-layer-stack, -1 = error. */
int chonk_model_prefill_batch_slice(chonk_model_t         *m,
                                    const uint32_t        *slot_ids,
                                    const int32_t         *tokens_flat,
                                    const uint32_t        *row_cnt,
                                    uint32_t               B,
                                    const uint8_t         *compute_logits,
                                    const uint8_t         *with_mtp,
                                    double                 budget_ms,
                                    float                 *out_logits_flat,
                                    chonk_model_profile_t *prof);

/* Look up and dequantize `n_tokens` token embeddings from token_embd.weight
 * into caller-provided FP32 buffer `out_embds` [n_tokens, n_embd].
 * Bit-identical to GPU chonk_ops_embed_q8_0; used by the scheduler to fuse
 * mixed text + vision spans into a single 40-layer prefill sweep. */
int chonk_model_embed_tokens(const chonk_model_t *m,
                             const int32_t       *tokens,
                             uint32_t             n_tokens,
                             float               *out_embds);

/* Prefill pre-computed FP32 embeddings [n_tokens, D] directly into `slot`
 * (used for multimodal vision token injection after chonk_vision_encode). */
int chonk_model_slot_forward_prefill_embd(chonk_model_t         *m,
                                          uint32_t               slot,
                                          const float           *embds,
                                          uint32_t               n_tokens,
                                          bool                   compute_logits,
                                          float                 *out_logits_last,
                                          chonk_model_profile_t *prof);

/* Multimodal prefill with Layer-40 MTP KV sync so multimodal sessions keep
 * Native MTP speculative decoding active across Turn 1 and all follow-ups. */
int chonk_model_slot_mtp_prefill_embd(chonk_model_t         *m,
                                      uint32_t               slot,
                                      const float           *embds,
                                      uint32_t               n_tokens,
                                      float                 *out_logits_last,
                                      chonk_model_profile_t *prof);

/* Ragged batched decode: 1 token per active slot in slot_ids[0..B-1]
 * (1 <= B <= n_slots, distinct slots). Writes [B, vocab_size] FP32 logits into
 * out_logits_flat and advances each slot's seq_pos by 1.
 * Guaranteed Tier-A bit-identical (memcmp == 0) to solo B=1 decode! */
int chonk_model_decode_batch(chonk_model_t         *m,
                             const uint32_t        *slot_ids,
                             const int32_t         *tokens,
                             uint32_t               B,
                             float                 *out_logits_flat,
                             chonk_model_profile_t *prof);

/* Exact FP32 GDP recurrent state & Q8_0 KV page checkpoint helpers
 * (used by L1 RAM CoW prefix tree and L2 external-SSD cold shelf). */
size_t chonk_model_gdp_state_size(const chonk_model_t *m);
size_t chonk_model_kv_page_bytes(const chonk_model_t *m);

int chonk_model_slot_export_gdp(const chonk_model_t *m, uint32_t slot, void *out_gdp);
int chonk_model_slot_import_gdp(chonk_model_t *m, uint32_t slot, const void *gdp_buf);

/* Copy slot's allocated physical page IDs covering full 64-token pages. */
int chonk_model_slot_get_pages(const chonk_model_t *m, uint32_t slot,
                               uint32_t *out_ppages, uint32_t max_pages,
                               uint32_t *out_n_full_pages);

/* Zero-copy CoW attach of `n_pages` shared prefix pages + FP32 GDP checkpoint
 * to a freshly reset slot. Retains each ppage in kv_pool and sets
 * slot_seq_pos = n_pages * CHONK_KV_PAGE_TOKENS. */
int chonk_model_slot_attach_pages(chonk_model_t *m, uint32_t slot,
                                  const uint32_t *ppages, uint32_t n_pages,
                                  const void *gdp_ckpt);

/* Pack / unpack `n_pages` of Q8_0 K+V+Indexer pages (n_pages * kv_page_bytes)
 * for L2 external-SSD cold shelf spill & restore. */
int    chonk_model_slot_export_kv(const chonk_model_t *m, uint32_t slot,
                                  uint32_t n_pages, void *out_kv);
int    chonk_model_export_kv_pages(const chonk_model_t *m,
                                   const uint32_t *ppages, uint32_t n_pages,
                                   void *out_kv);
int    chonk_model_slot_import_kv(chonk_model_t *m, uint32_t slot,
                                  uint32_t n_pages, const void *kv_buf);
int    chonk_model_slot_alloc_kv(chonk_model_t *m, uint32_t slot, uint32_t n_pages);
int    chonk_model_slot_write_kv_pages(chonk_model_t *m, uint32_t slot,
                                        uint32_t start_page, uint32_t n_pages,
                                        const void *kv_buf);
size_t chonk_model_mtp_kv_page_bytes(const chonk_model_t *m);
int    chonk_model_export_mtp_kv_pages(const chonk_model_t *m,
                                       const uint32_t *ppages, uint32_t n_pages,
                                       void *out_kv);
int    chonk_model_slot_alloc_mtp_kv(chonk_model_t *m, uint32_t slot, uint32_t n_pages);
int    chonk_model_slot_write_mtp_kv_pages(chonk_model_t *m, uint32_t slot,
                                            uint32_t start_page, uint32_t n_pages,
                                            const void *kv_buf);
int    chonk_model_slot_set_mtp_pending_h(chonk_model_t *m, uint32_t slot,
                                           const float *pending_h);
int    chonk_model_slot_import_mtp_ckpt(chonk_model_t *m, uint32_t slot,
                                        uint32_t n_pages, const void *kv_buf,
                                        const float *pending_h);

/* Accessors. */
const chonk_hparams_t *chonk_model_hparams(const chonk_model_t *m);
uint32_t               chonk_model_seq_pos(const chonk_model_t *m);
const float           *chonk_model_logits_ptr(const chonk_model_t *m);
int32_t                chonk_model_logit_argmax(const chonk_model_t *m, uint32_t row);
int                    chonk_model_logit_stats(const chonk_model_t *m,
                                               uint32_t             row,
                                               chonk_logit_hint_t  *out_hint);
int                    chonk_model_desk_stats(const chonk_model_t *m,
                                              chonk_desk_stats_t  *out);
void                   chonk_model_mem_bytes(const chonk_model_t *m,
                                             uint64_t            *staff_bytes,
                                             uint64_t            *desk_bytes,
                                             uint64_t            *kv_state_bytes,
                                             uint64_t            *scratch_bytes);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_MODEL_H */
