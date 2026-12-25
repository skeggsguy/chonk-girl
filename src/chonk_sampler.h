/*
 * chonk_sampler.h — exact O(V) sampler chain + lossless speculative
 * rejection sampling for chonky-girl (NemoChonk defaults: temp=1.0,
 * top_p=1.0, min_p=0.005).
 *
 * Chain order (never full-vocab qsort):
 *   1. grammar/FSM allowed-token mask
 *   2. repeat/frequency/presence penalties over the rolling history window
 *   3. greedy argmax shortcut when temp <= 0 (lowest token ID on tie)
 *   4. top_k via O(V) min-heap
 *   5. stable softmax -> min_p -> top_p (sort survivors only) -> temperature
 *   6. deterministic xoshiro256** draw (splitmix64-seeded)
 */

#ifndef CHONK_SAMPLER_H
#define CHONK_SAMPLER_H

#include <stdint.h>

/* ------------------------------------------------------------------ */
/* Deterministic RNG: xoshiro256** state seeded with splitmix64.       */
/* ------------------------------------------------------------------ */

typedef struct chonk_rng {
    uint64_t s[4];
} chonk_rng_t;

/* Seed the xoshiro256** state deterministically from `seed`. */
chonk_rng_t chonk_rng_init(uint64_t seed);

/* Next 64-bit value and a uniform double in [0, 1) (53-bit mantissa). */
uint64_t chonk_rng_next_u64(chonk_rng_t *rng);
double   chonk_rng_next_f64(chonk_rng_t *rng);

/* ------------------------------------------------------------------ */
/* Sampler parameters.                                                 */
/* ------------------------------------------------------------------ */

typedef struct chonk_sampler_params {
    float    temp;              /* <= 0.0f means greedy argmax          */
    int32_t  top_k;             /* 0 = disabled                         */
    float    top_p;             /* nucleus; 1.0f = disabled             */
    float    min_p;             /* keep p >= min_p * p_max              */
    float    repeat_penalty;    /* 1.0f = disabled                      */
    float    presence_penalty;  /* 0.0f = disabled                      */
    float    frequency_penalty; /* 0.0f = disabled                      */
    int32_t  repeat_last_n;     /* rolling penalty window (default 64)  */
    uint64_t seed;              /* RNG seed for deterministic sampling  */
} chonk_sampler_params_t;

/* NemoChonk advertised defaults: temp=1.0, top_p=1.0, min_p=0.005. */
chonk_sampler_params_t chonk_sampler_params_default(void);

/* ------------------------------------------------------------------ */
/* Sampler API.                                                        */
/*                                                                     */
/* All three share the exact same chain so the speculative target      */
/* distribution p is mathematically identical to standard sampling.    */
/* Return 0 on success, negative on invalid arguments / OOM.           */
/* ------------------------------------------------------------------ */

/* Exact target probability vector p[0..vocab-1] (zeros for pruned
 * tokens). `mask` may be NULL when unconstrained; `hist`/`n_hist`
 * describe the rolling token window for penalties. */
int chonk_sampler_probs(const float *logits, int32_t vocab,
                        const chonk_sampler_params_t *params,
                        const int32_t *hist, int32_t n_hist,
                        const uint8_t *mask, float *out_probs);

/* Draw one token through the exact same chain. */
int32_t chonk_sampler_sample(const float *logits, int32_t vocab,
                             const chonk_sampler_params_t *params,
                             const int32_t *hist, int32_t n_hist,
                             const uint8_t *mask, chonk_rng_t *rng);

/* Lossless speculative verification of `draft_tok` against the target
 * distribution: accept with probability min(1, p[d]/q[d]); on rejection
 * *out_tok is drawn from norm(max(0, p - q)). Returns 1 on accept,
 * 0 on reject, negative on invalid arguments. */
int chonk_sampler_spec_verify(const float *target_probs,
                              const float *draft_probs, int32_t vocab,
                              int32_t draft_tok, chonk_rng_t *rng,
                              int32_t *out_tok);

/* Optional GPU-precomputed row stats (from chonk_ops_logits_stats) so CPU
 * sampling can skip the full-vocab max scan and exact temp=1.0 z sum. */
typedef struct chonk_logit_hint {
    float max_val;     /* exact max finite logit across [0..vocab-1] */
    float exp_sum;     /* exact sum_{v-m > -32} exp(v - m) at temp=1 */
    int   has_nan_inf; /* non-zero => ignore hint and scan safely    */
} chonk_logit_hint_t;

/* Compact sorted sparse probability distribution for zero-memset
 * speculative verification (n > 0 => sorted by id asc; n <= 0 => dense). */
#define CHONK_SPARSE_PROB_CAP 2048

typedef struct chonk_sparse_prob {
    int32_t id;
    float   prob;
} chonk_sparse_prob_t;

typedef struct chonk_sparse_dist {
    int32_t             n;
    chonk_sparse_prob_t items[CHONK_SPARSE_PROB_CAP];
} chonk_sparse_dist_t;

/* Draw one token with optional GPU logit hint (hint may be NULL). */
int32_t chonk_sampler_sample_hint(const float *logits, int32_t vocab,
                                  const chonk_sampler_params_t *params,
                                  const int32_t *hist, int32_t n_hist,
                                  const uint8_t *mask,
                                  const chonk_logit_hint_t *hint,
                                  chonk_rng_t *rng);

/* Zero-memset exact lossless speculative verification directly against
 * target logits + sparse draft distribution. Falls back transparently to
 * dense verification (using draft_dense) if either side overflows
 * CHONK_SPARSE_PROB_CAP or falls back to uniform. */
int chonk_sampler_spec_verify_sparse(const float *target_logits, int32_t vocab,
                                     const chonk_sampler_params_t *params,
                                     const int32_t *hist, int32_t n_hist,
                                     const uint8_t *mask,
                                     const chonk_logit_hint_t *hint,
                                     const chonk_sparse_dist_t *draft_sparse,
                                     const float *draft_dense,
                                     int32_t draft_tok, chonk_rng_t *rng,
                                     int32_t *out_tok);

#endif /* CHONK_SAMPLER_H */