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

#ifdef __cplusplus
extern "C" {
#endif

typedef struct chonk_model chonk_model_t;

typedef struct chonk_model_cfg {
    const char *model_path;       /* required: shard 1 (or single) GGUF path */
    const char *mirror_path;      /* optional: 2nd SSD byte-identical copy   */
    uint32_t    max_seq_len;      /* 0 => default 4096                       */
    uint32_t    max_batch_tokens; /* 0 => default 256                        */
    uint32_t    desk_mib;         /* 0 => auto (<= 24576 MiB, >= 16 GiB free)*/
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

/* Accessors. */
const chonk_hparams_t *chonk_model_hparams(const chonk_model_t *m);
uint32_t               chonk_model_seq_pos(const chonk_model_t *m);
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
