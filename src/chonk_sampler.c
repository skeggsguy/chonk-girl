/*
 * chonk_sampler.c — exact O(V) sampler chain + lossless speculative
 * rejection sampling for chonky-girl. See chonk_sampler.h.
 *
 * Chain (per spec, never a full-vocab qsort):
 *   1. grammar/FSM allowed-token mask (all-masked falls back to unconstrained)
 *   2. repeat/frequency/presence penalties over the rolling history window
 *   3. greedy argmax shortcut when temp <= 0 (lowest token ID on tie)
 *   4. top_k via an O(V log k) min-heap (k < vocab; tie -> lower ID wins)
 *   5. stable softmax (max subtraction) -> min_p -> top_p (sorts survivors
 *      only, keeps the minimal prefix with sum >= top_p) -> temperature
 *      scaling on surviving logits -> renormalize into p
 *   6. deterministic xoshiro256** draw (splitmix64-seeded)
 *
 * chonk_sampler_probs is the single source of the target distribution:
 * chonk_sampler_sample draws from it and chonk_sampler_spec_verify accepts
 * draft tokens against it with min(1, p/q) + residual norm(max(0, p - q)),
 * so speculative output is mathematically identical to standard decoding.
 *
 * Non-finite input logits are sanitized to -INFINITY; every output path
 * yields finite probabilities (uniform fallback when no finite candidate
 * remains). Returns 0 on success, negative on invalid arguments / OOM.
 */

#include "chonk_sampler.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* RNG: splitmix64 seeding + xoshiro256**.                             */
/* ------------------------------------------------------------------ */

static uint64_t chonk_splitmix64(uint64_t *state) {
    uint64_t z = (*state += UINT64_C(0x9E3779B97F4A7C15));
    z = (z ^ (z >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94D049BB133111EB);
    return z ^ (z >> 31);
}

chonk_rng_t chonk_rng_init(uint64_t seed) {
    chonk_rng_t rng;
    uint64_t z = seed;
    for (int i = 0; i < 4; i++) {
        rng.s[i] = chonk_splitmix64(&z);
    }
    return rng;
}

static inline uint64_t chonk_rotl64(uint64_t x, int k) {
    return (x << k) | (x >> (64 - k));
}

uint64_t chonk_rng_next_u64(chonk_rng_t *rng) {
    const uint64_t result = chonk_rotl64(rng->s[1] * 5, 7) * 9;
    const uint64_t t = rng->s[1] << 17;
    rng->s[2] ^= rng->s[0];
    rng->s[3] ^= rng->s[1];
    rng->s[1] ^= rng->s[2];
    rng->s[0] ^= rng->s[3];
    rng->s[2] ^= t;
    rng->s[3] = chonk_rotl64(rng->s[3], 45);
    return result;
}

double chonk_rng_next_f64(chonk_rng_t *rng) {
    return (double)(chonk_rng_next_u64(rng) >> 11) * 0x1.0p-53;
}

/* ------------------------------------------------------------------ */
/* Defaults (NemoChonk advertised: temp=1.0, top_p=1.0, min_p=0.005).  */
/* ------------------------------------------------------------------ */

chonk_sampler_params_t chonk_sampler_params_default(void) {
    chonk_sampler_params_t p;
    p.temp              = 1.0f;
    p.top_k             = 0;
    p.top_p             = 1.0f;
    p.min_p             = 0.005f;
    p.repeat_penalty    = 1.0f;
    p.presence_penalty  = 0.0f;
    p.frequency_penalty = 0.0f;
    p.repeat_last_n     = 64;
    p.seed              = UINT64_C(0x9E3779B97F4A7C15);
    return p;
}

/* ------------------------------------------------------------------ */
/* Internal helpers.                                                   */
/* ------------------------------------------------------------------ */

/* Candidate = (logit or probability value, token ID). */
typedef struct chonk_scand {
    float   val;
    int32_t id;
} chonk_scand_t;

/* Draw one token from a dense probability vector via one uniform double.
 * Falls back to the last positive-probability token on float rounding. */
static int32_t chonk_sample_from_probs(const float *probs, int32_t vocab,
                                       chonk_rng_t *rng) {
    const double u = chonk_rng_next_f64(rng);
    double cum = 0.0;
    int32_t last = -1;
    for (int32_t i = 0; i < vocab; i++) {
        if (probs[i] > 0.0f) {
            cum += probs[i];
            if (cum > u) return i;
            last = i;
        }
    }
    return last >= 0 ? last : 0;
}

/* Min-heap order for top-k: the root is the WORST kept candidate — a
 * smaller value is worse; on equal values the higher token ID is worse
 * (deterministic: lower IDs win ties). */
static int chonk_cand_worse(const chonk_scand_t *a, const chonk_scand_t *b) {
    if (a->val != b->val) return a->val < b->val;
    return a->id > b->id;
}

static void chonk_heap_swap(chonk_scand_t *a, chonk_scand_t *b) {
    chonk_scand_t t = *a;
    *a = *b;
    *b = t;
}

static void chonk_heap_sift_up(chonk_scand_t *h, int32_t i) {
    while (i > 0) {
        const int32_t p = (i - 1) / 2;
        if (!chonk_cand_worse(&h[i], &h[p])) break;
        chonk_heap_swap(&h[i], &h[p]);
        i = p;
    }
}

static void chonk_heap_sift_down(chonk_scand_t *h, int32_t n, int32_t i) {
    for (;;) {
        int32_t m = i;
        const int32_t l = 2 * i + 1;
        const int32_t r = l + 1;
        if (l < n && chonk_cand_worse(&h[l], &h[m])) m = l;
        if (r < n && chonk_cand_worse(&h[r], &h[m])) m = r;
        if (m == i) break;
        chonk_heap_swap(&h[i], &h[m]);
        i = m;
    }
}

/* Sort survivors for top-p: value descending, token ID ascending. */
static int chonk_scand_sort_desc(const void *a, const void *b) {
    const chonk_scand_t *x = (const chonk_scand_t *)a;
    const chonk_scand_t *y = (const chonk_scand_t *)b;
    if (x->val > y->val) return -1;
    if (x->val < y->val) return 1;
    if (x->id < y->id) return -1;
    if (x->id > y->id) return 1;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Exact target distribution.                                          */
/* ------------------------------------------------------------------ */

int chonk_sampler_probs(const float *logits, int32_t vocab,
                        const chonk_sampler_params_t *params,
                        const int32_t *hist, int32_t n_hist,
                        const uint8_t *mask, float *out_probs) {
    if (!logits || !params || !out_probs || vocab <= 0) return -1;

    float   *work   = NULL;  /* penalized/masked logits (finite or -inf) */
    int32_t *cnt    = NULL;  /* per-token history counts for penalties   */
    chonk_scand_t *heap    = NULL; /* top-k min-heap                     */
    int32_t *surv   = NULL;  /* surviving candidate IDs                  */
    chonk_scand_t *sortarr = NULL; /* top-p sort buffer                  */
    int rc = -1;

    memset(out_probs, 0, (size_t)vocab * sizeof(float));
    work = (float *)malloc((size_t)vocab * sizeof(float));
    if (!work) return -1;
    for (int32_t i = 0; i < vocab; i++) {
        work[i] = isfinite(logits[i]) ? logits[i] : -INFINITY;
    }

    /* 1. Grammar/FSM mask. An all-zero mask falls back to unconstrained
     *    decoding so we never emit NaN/Inf or an empty distribution. */
    int32_t n_allowed = 0;
    if (mask) {
        for (int32_t i = 0; i < vocab; i++) n_allowed += mask[i] ? 1 : 0;
        if (n_allowed > 0) {
            for (int32_t i = 0; i < vocab; i++)
                if (!mask[i]) work[i] = -INFINITY;
        } else {
            n_allowed = 0; /* mask ignored */
        }
    }

    /* 2. Penalties over the rolling window (last repeat_last_n tokens).
     *    Uses O(win) stack dedup (win <= 64 typical) instead of 1 MiB calloc! */
    const float repeat_pen = params->repeat_penalty;
    const float freq_pen   = params->frequency_penalty;
    const float pres_pen   = params->presence_penalty;
    const int32_t win = (hist && n_hist > 0 && params->repeat_last_n > 0)
                            ? (n_hist < params->repeat_last_n
                                   ? n_hist : params->repeat_last_n)
                            : 0;
    if (win > 0 && (repeat_pen != 1.0f || freq_pen != 0.0f
                    || pres_pen != 0.0f)) {
        const int32_t start = n_hist - win;
        if (win <= 128) {
            int32_t utok[128];
            int32_t ucnt[128];
            int32_t nu = 0;
            for (int32_t i = 0; i < win; i++) {
                const int32_t t = hist[start + i];
                if (t < 0 || t >= vocab) continue;
                int32_t found = -1;
                for (int32_t j = 0; j < nu; j++) {
                    if (utok[j] == t) { found = j; break; }
                }
                if (found >= 0) ucnt[found]++;
                else { utok[nu] = t; ucnt[nu] = 1; nu++; }
            }
            for (int32_t j = 0; j < nu; j++) {
                const int32_t t = utok[j];
                if (repeat_pen > 0.0f && repeat_pen != 1.0f) {
                    work[t] = work[t] > 0.0f ? work[t] / repeat_pen
                                             : work[t] * repeat_pen;
                }
                if (freq_pen != 0.0f) work[t] -= (float)ucnt[j] * freq_pen;
                if (pres_pen != 0.0f) work[t] -= pres_pen;
                if (!isfinite(work[t])) work[t] = -INFINITY;
            }
        } else {
            cnt = (int32_t *)calloc((size_t)vocab, sizeof(int32_t));
            if (!cnt) goto cleanup;
            for (int32_t i = 0; i < win; i++) {
                const int32_t t = hist[start + i];
                if (t >= 0 && t < vocab) cnt[t]++;
            }
            for (int32_t t = 0; t < vocab; t++) {
                if (cnt[t] == 0) continue;
                if (repeat_pen > 0.0f && repeat_pen != 1.0f) {
                    work[t] = work[t] > 0.0f ? work[t] / repeat_pen
                                             : work[t] * repeat_pen;
                }
                if (freq_pen != 0.0f) work[t] -= (float)cnt[t] * freq_pen;
                if (pres_pen != 0.0f) work[t] -= pres_pen;
                if (!isfinite(work[t])) work[t] = -INFINITY;
            }
        }
    }

    /* 3. Greedy shortcut: exact argmax, lowest token ID on tie. */
    if (!(params->temp > 0.0f)) {
        int32_t best = 0;
        float bv = work[0];
        for (int32_t i = 1; i < vocab; i++) {
            if (work[i] > bv) { bv = work[i]; best = i; }
        }
        out_probs[best] = 1.0f;
        rc = 0;
        goto cleanup;
    }

    /* 4. top_k via O(V log k) min-heap (NEVER a full-vocab qsort). */
    int32_t nsurv = 0;
    const int32_t k = params->top_k;
    if (k > 0 && k < vocab) {
        heap = (chonk_scand_t *)malloc((size_t)k * sizeof(chonk_scand_t));
        if (!heap) goto cleanup;
        int32_t n = 0;
        for (int32_t i = 0; i < vocab; i++) {
            chonk_scand_t c;
            c.val = work[i];
            c.id  = i;
            if (n < k) {
                heap[n++] = c;
                chonk_heap_sift_up(heap, n - 1);
            } else if (!chonk_cand_worse(&c, &heap[0])) {
                heap[0] = c;
                chonk_heap_sift_down(heap, k, 0);
            }
        }
        surv = (int32_t *)malloc((size_t)k * sizeof(int32_t));
        if (!surv) goto cleanup;
        for (int32_t i = 0; i < k; i++) {
            if (isfinite(heap[i].val)) surv[nsurv++] = heap[i].id;
        }
    } else {
        surv = (int32_t *)malloc((size_t)vocab * sizeof(int32_t));
        if (!surv) goto cleanup;
        for (int32_t i = 0; i < vocab; i++) {
            if (isfinite(work[i])) surv[nsurv++] = i;
        }
    }

    /* No finite candidate left -> uniform fallback over the allowed set. */
    if (nsurv == 0) {
        if (mask && n_allowed > 0) {
            const float u = 1.0f / (float)n_allowed;
            for (int32_t i = 0; i < vocab; i++)
                if (mask[i]) out_probs[i] = u;
        } else {
            const float u = 1.0f / (float)vocab;
            for (int32_t i = 0; i < vocab; i++) out_probs[i] = u;
        }
        rc = 0;
        goto cleanup;
    }

    /* 5a. Numerically stable softmax at temp=1 over the candidates.
     *     Skip expf() when x - m < -30 (exp(-30) = 9.3e-14 < float eps). */
    float m = -INFINITY;
    for (int32_t i = 0; i < nsurv; i++)
        m = fmaxf(m, work[surv[i]]);
    float z = 0.0f;
    for (int32_t i = 0; i < nsurv; i++) {
        const float diff = work[surv[i]] - m;
        const float e = (diff > -30.0f) ? expf(diff) : 0.0f;
        out_probs[surv[i]] = e;
        z += e;
    }
    const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
    for (int32_t i = 0; i < nsurv; i++) out_probs[surv[i]] *= inv_z;
    /* p_max = 1/z exactly (the max candidate contributes exp(0) = 1). */

    /* 5b. min_p: keep p >= min_p * p_max (argmax always survives). */
    float mp = params->min_p;
    if (mp > 0.0f) {
        if (mp > 1.0f) mp = 1.0f;
        const float thr = mp * (1.0f / z);
        int32_t w = 0;
        for (int32_t i = 0; i < nsurv; i++) {
            if (out_probs[surv[i]] >= thr) surv[w++] = surv[i];
        }
        nsurv = w;
    }

    /* 5c. top_p: sort survivors only, keep the minimal prefix with
     *     cumulative sum >= top_p (top_p <= 0 keeps just the top token). */
    float tp = params->top_p;
    if (tp < 1.0f) { /* NaN top_p disables the filter */
        if (!(tp > 0.0f)) tp = 0.0f;
        sortarr = (chonk_scand_t *)malloc((size_t)nsurv
                                          * sizeof(chonk_scand_t));
        if (!sortarr) goto cleanup;
        for (int32_t i = 0; i < nsurv; i++) {
            sortarr[i].val = out_probs[surv[i]];
            sortarr[i].id  = surv[i];
        }
        qsort(sortarr, (size_t)nsurv, sizeof(chonk_scand_t),
              chonk_scand_sort_desc);
        double cum = 0.0;
        int32_t w = 0;
        for (int32_t i = 0; i < nsurv; i++) {
            surv[w++] = sortarr[i].id;
            cum += (double)sortarr[i].val;
            if (cum >= (double)tp) break;
        }
        nsurv = w;
    }

    /* 5d. Zero pruned candidates, then temperature-scale the surviving
     *     logits and renormalize. Double division keeps extreme
     *     (subnormal) temps finite. */
    memset(out_probs, 0, (size_t)vocab * sizeof(float));
    const double temp = (double)params->temp;
    double m2 = -INFINITY;
    for (int32_t i = 0; i < nsurv; i++) {
        const double l = (double)work[surv[i]] / temp;
        if (l > m2) m2 = l;
    }
    double z2 = 0.0;
    for (int32_t i = 0; i < nsurv; i++) {
        out_probs[surv[i]] = expf((float)((double)work[surv[i]] / temp - m2));
        z2 += out_probs[surv[i]];
    }
    for (int32_t i = 0; i < nsurv; i++) out_probs[surv[i]] /= (float)z2;

    rc = 0;

cleanup:
    free(work);
    free(cnt);
    free(heap);
    free(surv);
    free(sortarr);
    return rc;
}

int32_t chonk_sampler_sample(const float *logits, int32_t vocab,
                             const chonk_sampler_params_t *params,
                             const int32_t *hist, int32_t n_hist,
                             const uint8_t *mask, chonk_rng_t *rng) {
    if (!logits || !params || !rng || vocab <= 0) return -1;

    /* Zero-malloc O(V) greedy fast path (temp <= 0): avoids 2 MiB malloc/free
     * + memset + full-vocab copy on every greedy token! */
    if (!(params->temp > 0.0f)) {
        const float repeat_pen = params->repeat_penalty;
        const float freq_pen   = params->frequency_penalty;
        const float pres_pen   = params->presence_penalty;
        const int has_pen = (hist && n_hist > 0 && params->repeat_last_n > 0 &&
                             (repeat_pen != 1.0f || freq_pen != 0.0f || pres_pen != 0.0f));
        if (!has_pen) {
            if (!mask) {
                int32_t best = 0;
                float bv = isfinite(logits[0]) ? logits[0] : -INFINITY;
                for (int32_t i = 1; i < vocab; i++) {
                    float v = isfinite(logits[i]) ? logits[i] : -INFINITY;
                    if (v > bv) { bv = v; best = i; }
                }
                return best;
            }
            int32_t best = -1;
            float bv = -INFINITY;
            int32_t n_allowed = 0;
            for (int32_t i = 0; i < vocab; i++) {
                if (!mask[i]) continue;
                n_allowed++;
                float v = isfinite(logits[i]) ? logits[i] : -INFINITY;
                if (best < 0 || v > bv) { bv = v; best = i; }
            }
            if (n_allowed > 0) return best;
            /* All-zero mask fallback: unconstrained argmax */
            best = 0;
            bv = isfinite(logits[0]) ? logits[0] : -INFINITY;
            for (int32_t i = 1; i < vocab; i++) {
                float v = isfinite(logits[i]) ? logits[i] : -INFINITY;
                if (v > bv) { bv = v; best = i; }
            }
            return best;
        }
    }

    float *probs = (float *)malloc((size_t)vocab * sizeof(float));
    if (!probs) return -1;
    const int rc = chonk_sampler_probs(logits, vocab, params, hist, n_hist,
                                       mask, probs);
    const int32_t tok = rc == 0 ? chonk_sample_from_probs(probs, vocab, rng)
                                : 0;
    free(probs);
    return tok;
}

/* ------------------------------------------------------------------ */
/* Lossless speculative rejection sampling.                            */
/*                                                                     */
/* Accept draft token d with probability min(1, p[d]/q[d]); on the     */
/* first rejection draw the replacement from norm(max(0, p - q)).      */
/* q[d] == 0 with p[d] > 0 accepts unconditionally; a degenerate or     */
/* empty residual falls back to the target distribution.               */
/* ------------------------------------------------------------------ */

int chonk_sampler_spec_verify(const float *target_probs,
                              const float *draft_probs, int32_t vocab,
                              int32_t draft_tok, chonk_rng_t *rng,
                              int32_t *out_tok) {
    if (!target_probs || !draft_probs || !rng || !out_tok || vocab <= 0)
        return -1;

    const double u = chonk_rng_next_f64(rng);

    if (draft_tok >= 0 && draft_tok < vocab) {
        const double p = (double)target_probs[draft_tok];
        const double q = (double)draft_probs[draft_tok];
        double accept;
        if (q > 0.0) {
            accept = p / q;
            if (!(accept < 1.0)) accept = 1.0; /* min(1, p/q); inf/NaN -> 1 */
            if (!(accept > 0.0)) accept = 0.0; /* invalid negative p -> 0   */
        } else {
            accept = p > 0.0 ? 1.0 : 0.0;      /* q == 0: p > 0 -> accept   */
        }
        if (u < accept) {
            *out_tok = draft_tok;
            return 1;
        }
    }

    /* Rejection: residual norm(max(0, p - q)), two passes, no buffer. */
    double sum = 0.0;
    for (int32_t i = 0; i < vocab; i++) {
        const double r = (double)target_probs[i] - (double)draft_probs[i];
        if (r > 0.0) sum += r;
    }
    if (!(sum > 0.0) || !isfinite(sum)) {
        /* Degenerate residual: fall back to the target distribution. */
        *out_tok = chonk_sample_from_probs(target_probs, vocab, rng);
        return 0;
    }
    const double u2 = chonk_rng_next_f64(rng);
    double cum = 0.0;
    int32_t last = -1;
    for (int32_t i = 0; i < vocab; i++) {
        const double r = (double)target_probs[i] - (double)draft_probs[i];
        if (r > 0.0) {
            cum += r / sum;
            if (cum > u2) {
                *out_tok = i;
                return 0;
            }
            last = i;
        }
    }
    *out_tok = last >= 0 ? last : 0;
    return 0;
}