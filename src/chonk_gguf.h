/*
 * chonk_gguf.h — hardened multi-split GGUF v3 header parser for chonky-girl.
 *
 * chonk_gguf_open() parses ONLY the header portion of each split (magic,
 * version, metadata KV pairs, tensor directory) and never mmaps or reads
 * tensor payloads, so opening a 50 GB model stays within a few MiB of RAM.
 * Every count/length read from an untrusted file is bounds-checked with
 * overflow-safe integer math before any allocation or seek.
 */

#ifndef CHONK_GGUF_H
#define CHONK_GGUF_H

#include <stddef.h>
#include <stdint.h>

#include "chonk_types.h"

/* Hard limits for untrusted-file counts and lengths. */
#define CHONK_GGUF_MAX_ARRAY_COUNT ((uint64_t)16u * 1024u * 1024u) /* elements */
#define CHONK_GGUF_MAX_STRING_LEN  ((uint64_t)16u * 1024u * 1024u) /* bytes */
#define CHONK_GGUF_MAX_LAYER_DIM   64                              /* per-layer arrays */
#define CHONK_GGUF_MAX_DIMS        4

typedef struct chonk_hparams {
    uint32_t block_count;
    uint32_t context_length;
    uint32_t n_embd;
    uint32_t vocab_size;
    uint32_t n_head;
    uint32_t head_count_kv[CHONK_GGUF_MAX_LAYER_DIM];
    uint32_t key_length;
    uint32_t value_length;
    uint32_t ffn_length[CHONK_GGUF_MAX_LAYER_DIM];
    uint32_t exp_ffn_length[CHONK_GGUF_MAX_LAYER_DIM];
    uint32_t n_expert;
    uint32_t n_expert_used;
    uint32_t n_expert_shared;
    uint32_t moe_latent_size;
    float    expert_weights_scale;
    float    expert_weights_norm;
    int32_t  expert_gating_func;
    uint32_t indexer_n_head;
    uint32_t indexer_head_size;
    uint32_t indexer_top_k;
    uint32_t ssm_conv_kernel;
    uint32_t ssm_group_count;
    uint32_t ssm_state_size;
    uint32_t ssm_time_step_rank;
    uint32_t ssm_inner_size;
    uint32_t hc_count;
    float    rms_eps;
    float    norm_eps;
    uint32_t nextn_predict_layers;
    float    sampling_temp;
    float    sampling_top_p;
    float    sampling_min_p;
} chonk_hparams_t;

/* One tensor directory entry. `file_offset` is the ABSOLUTE byte offset of
 * the tensor payload within its split file (tensor data area start + the
 * GGUF relative offset). `type` is a chonk_ggml_type value. */
typedef struct chonk_tensor {
    char     *name;
    uint32_t  n_dims;
    uint64_t  ne[CHONK_GGUF_MAX_DIMS];
    uint32_t  type;
    int32_t   split_idx;
    uint64_t  file_offset;
    uint64_t  nbytes;
} chonk_tensor_t;

typedef struct chonk_gguf {
    chonk_hparams_t hparams;

    chonk_tensor_t *tensors;   /* merged across all splits */
    size_t          n_tensors;
    size_t          cap_tensors;

    size_t   n_splits;         /* split.count (1 when the key is absent) */
    uint64_t split_count_kv;   /* raw split.count value as stored */
    uint32_t split_total_kv;   /* split.tensors.count (0 when absent) */

    /* Per-split geometry, indexed by split_idx (valid for all splits that
     * were actually opened; used by later chunks to read payloads). */
    char    **split_paths;
    uint64_t *split_file_sizes;
    uint64_t *split_data_offsets;
    size_t    n_split_geo;
} chonk_gguf_t;

/* Parse `path` (and, for split.no == 0 of a multi-split model, every sibling
 * split) header-only. Returns 0 on success, -1 on any malformed input
 * (details via chonk_gguf_last_error()). On failure *out is untouched. */
int  chonk_gguf_open(const char *path, chonk_gguf_t **out);

/* Frees everything chonk_gguf_open() allocated. NULL-safe. */
void chonk_gguf_free(chonk_gguf_t *g);

/* Linear search by exact name. Returns NULL when not found. */
const chonk_tensor_t *chonk_gguf_find_tensor(const chonk_gguf_t *g, const char *name);

/* Thread-unsafe description of the most recent failure. */
const char *chonk_gguf_last_error(void);

#endif /* CHONK_GGUF_H */