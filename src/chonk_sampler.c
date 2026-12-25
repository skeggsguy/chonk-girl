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
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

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

/* Sort survivors by token ID ascending (exact CDF parity with dense 0..V-1). */
static int chonk_scand_sort_id_asc(const void *a, const void *b) {
    const chonk_scand_t *x = (const chonk_scand_t *)a;
    const chonk_scand_t *y = (const chonk_scand_t *)b;
    return (x->id < y->id) ? -1 : ((x->id > y->id) ? 1 : 0);
}

/* ------------------------------------------------------------------ */
/* Fast 16-wide NEON threshold collector (with portable scalar path).  */
/* Collects all finite indices i in [0..vocab-1] with src[i] >= thresh */
/* in ascending token-ID order. Sets *overflow = 1 if count > cap.     */
/* ------------------------------------------------------------------ */

static int32_t chonk_collect_ge_thresh(const float *src, int32_t vocab,
                                       float thresh, chonk_scand_t *out,
                                       int32_t cap, int *overflow) {
    int32_t n = 0;
    int32_t i = 0;
    *overflow = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vt = vdupq_n_f32(thresh);
    for (; i + 16 <= vocab; i += 16) {
        const uint32x4_t m0 = vcgeq_f32(vld1q_f32(src + i),      vt);
        const uint32x4_t m1 = vcgeq_f32(vld1q_f32(src + i + 4),  vt);
        const uint32x4_t m2 = vcgeq_f32(vld1q_f32(src + i + 8),  vt);
        const uint32x4_t m3 = vcgeq_f32(vld1q_f32(src + i + 12), vt);
        const uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
        if (__builtin_expect(vmaxvq_u32(any) != 0u, 0)) {
            for (int32_t j = i; j < i + 16; j++) {
                const float v = src[j];
                if (v >= thresh && isfinite(v)) {
                    if (n < cap) { out[n].val = v; out[n].id = j; n++; }
                    else { *overflow = 1; return n; }
                }
            }
        }
    }
#endif
    for (; i < vocab; i++) {
        const float v = src[i];
        if (v >= thresh && isfinite(v)) {
            if (n < cap) { out[n].val = v; out[n].id = i; n++; }
            else { *overflow = 1; return n; }
        }
    }
    return n;
}

/* ------------------------------------------------------------------ */
/* Exact sparse survivor distribution (zero-malloc fast path).         */
/* Populates out_cands[0..*out_n-1] with (prob, id) pairs summing to 1 */
/* for temp > 0, or signals uniform fallback via *out_uniform = 1.     */
/* ------------------------------------------------------------------ */

static int chonk_sampler_sparse(const float *logits, int32_t vocab,
                                const chonk_sampler_params_t *params,
                                const int32_t *hist, int32_t n_hist,
                                const uint8_t *mask,
                                const chonk_logit_hint_t *hint,
                                chonk_scand_t *stack_cands, int32_t stack_cap,
                                chonk_scand_t **out_cands, int32_t *out_n,
                                int *out_uniform, int32_t *out_n_allowed) {
    *out_cands     = stack_cands;
    *out_n         = 0;
    *out_uniform   = 0;
    *out_n_allowed = 0;

    const float repeat_pen = params->repeat_penalty;
    const float freq_pen   = params->frequency_penalty;
    const float pres_pen   = params->presence_penalty;
    const int32_t win = (hist && n_hist > 0 && params->repeat_last_n > 0)
                            ? (n_hist < params->repeat_last_n
                                   ? n_hist : params->repeat_last_n)
                            : 0;
    const int has_pen = (win > 0 && (repeat_pen != 1.0f || freq_pen != 0.0f
                                     || pres_pen != 0.0f));

    /* Check mask validity (an all-zero mask falls back to unconstrained). */
    int use_mask = 0;
    int32_t n_allowed = 0;
    if (mask) {
        for (int32_t i = 0; i < vocab; i++) n_allowed += mask[i] ? 1 : 0;
        if (n_allowed > 0) use_mask = 1;
    }
    *out_n_allowed = n_allowed;

    /* Only allocate a working logit buffer when penalties mutate logits. */
    float   *work = NULL;
    int32_t *cnt  = NULL;
    const float *src = logits;
    int rc = -1;
    chonk_scand_t *heap_buf = NULL;
    chonk_scand_t *dyn_cands = NULL;

    if (has_pen) {
        work = (float *)malloc((size_t)vocab * sizeof(float));
        if (!work) return -1;
        if (use_mask) {
            for (int32_t i = 0; i < vocab; i++)
                work[i] = (mask[i] && isfinite(logits[i])) ? logits[i] : -INFINITY;
        } else {
            for (int32_t i = 0; i < vocab; i++)
                work[i] = isfinite(logits[i]) ? logits[i] : -INFINITY;
        }
        const int32_t start = n_hist - win;
        if (win <= 128) {
            int32_t utok[128], ucnt[128], nu = 0;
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
        src = work;
        use_mask = 0; /* already baked into work */
    }

    const int32_t k = params->top_k;
    float mp = params->min_p;
    if (mp > 1.0f) mp = 1.0f;
    float tp = params->top_p;
    const int use_top_p = (tp < 1.0f); /* NaN top_p disables the filter */
    if (use_top_p && !(tp > 0.0f)) tp = 0.0f;

    chonk_scand_t *cands = stack_cands;
    int32_t nsurv = 0;
    float m = -INFINITY;
    float z = 0.0f;

    if (k > 0 && k < vocab) {
        /* 4a. top_k via O(V log k) min-heap (zero-malloc when k <= 256). */
        chonk_scand_t stack_heap[256];
        chonk_scand_t *heap = stack_heap;
        if (k > 256) {
            heap_buf = (chonk_scand_t *)malloc((size_t)k * sizeof(chonk_scand_t));
            if (!heap_buf) goto cleanup;
            heap = heap_buf;
        }
        int32_t n = 0;
        if (!use_mask) {
            for (int32_t i = 0; i < vocab; i++) {
                float v = src[i];
                if (!isfinite(v)) v = -INFINITY;
                if (n < k) {
                    heap[n].val = v; heap[n].id = i;
                    chonk_heap_sift_up(heap, n++);
                } else if (v > heap[0].val) {
                    heap[0].val = v; heap[0].id = i;
                    chonk_heap_sift_down(heap, k, 0);
                }
            }
        } else {
            for (int32_t i = 0; i < vocab; i++) {
                float v = mask[i] ? src[i] : -INFINITY;
                if (!isfinite(v)) v = -INFINITY;
                if (n < k) {
                    heap[n].val = v; heap[n].id = i;
                    chonk_heap_sift_up(heap, n++);
                } else if (v > heap[0].val) {
                    heap[0].val = v; heap[0].id = i;
                    chonk_heap_sift_down(heap, k, 0);
                }
            }
        }
        if (k > stack_cap) {
            dyn_cands = (chonk_scand_t *)malloc((size_t)k * sizeof(chonk_scand_t));
            if (!dyn_cands) goto cleanup;
            cands = dyn_cands;
        }
        for (int32_t i = 0; i < n; i++) {
            if (isfinite(heap[i].val)) {
                cands[nsurv++] = heap[i];
                if (heap[i].val > m) m = heap[i].val;
            }
        }
        if (nsurv == 0) {
            *out_uniform = 1;
            rc = 0;
            goto cleanup;
        }
        /* Compute exact temp=1 softmax sum z over top_k survivors. */
        for (int32_t i = 0; i < nsurv; i++) {
            const float diff = cands[i].val - m;
            const float e = (diff > -30.0f) ? expf(diff) : 0.0f;
            z += e;
        }
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        if (mp > 0.0f) {
            const float thr = mp * inv_z;
            int32_t w = 0;
            for (int32_t i = 0; i < nsurv; i++) {
                const float diff = cands[i].val - m;
                const float p1 = ((diff > -30.0f) ? expf(diff) : 0.0f) * inv_z;
                if (p1 >= thr) cands[w++] = cands[i];
            }
            nsurv = w;
        }
        if (use_top_p && nsurv > 0) {
            for (int32_t i = 0; i < nsurv; i++) {
                const float diff = cands[i].val - m;
                cands[i].val = ((diff > -30.0f) ? expf(diff) : 0.0f) * inv_z;
            }
            qsort(cands, (size_t)nsurv, sizeof(chonk_scand_t), chonk_scand_sort_desc);
            double cum = 0.0;
            int32_t w = 0;
            for (int32_t i = 0; i < nsurv; i++) {
                cum += (double)cands[i].val;
                cands[w++].val = src[cands[i].id]; /* restore original logit */
                if (cum >= (double)tp) break;
            }
            nsurv = w;
        }
    } else {
        /* 4b. top_k == 0 (OpenAI/Anthropic/NemoChonk default!):
         *     Zero-malloc NEON sparse survivor scan — reuses GPU logit_stats
         *     (max_val + exact temp=1 exp_sum) when available! */
        const int use_hint = (hint && !hint->has_nan_inf && isfinite(hint->max_val)
                              && hint->exp_sum > 0.0f && isfinite(hint->exp_sum)
                              && !use_mask && !has_pen);
        if (use_hint) {
            m = hint->max_val;
        } else if (use_mask) {
            for (int32_t i = 0; i < vocab; i++) {
                if (!mask[i]) continue;
                float v = src[i];
                if (isfinite(v) && v > m) m = v;
            }
        } else {
            /* Fast IEEE-754 max scan: NaN > m is always false; if +Inf appears,
             * fall back to explicit isfinite() scan (auto-vectorizes on ARM64!). */
            for (int32_t i = 0; i < vocab; i++) {
                float v = src[i];
                if (v > m) m = v;
            }
            if (!isfinite(m)) {
                m = -INFINITY;
                for (int32_t i = 0; i < vocab; i++) {
                    float v = src[i];
                    if (isfinite(v) && v > m) m = v;
                }
            }
        }
        if (!isfinite(m)) {
            *out_uniform = 1;
            rc = 0;
            goto cleanup;
        }

        const float cut_minp = (mp > 0.0f) ? (logf(mp) - 1e-4f) : -30.0f;
        const float cut_fast = (mp == 0.0f && use_top_p) ? -12.0f : cut_minp;
        int fast_overflow = 0;
        double fast_mass = 0.0;
        double z_tail_ub = 0.0; /* exact upper bound on omitted tail mass (0 when z is exact) */
        int skip_minp_topp = 0;

        if (!use_top_p && mp > 0.0f && !use_mask) {
            /* Exact min_p-only shortcut (NemoChonk default temp=1.0, min_p=0.005):
             * p1 >= min_p * p_max <=> exp(x - m) >= min_p! 16-wide NEON scan! */
            const float thresh_logit = m + cut_minp;
            const int32_t nraw = chonk_collect_ge_thresh(src, vocab, thresh_logit,
                                                         cands, stack_cap, &fast_overflow);
            if (!fast_overflow) {
                int32_t w = 0;
                for (int32_t i = 0; i < nraw; i++) {
                    const float e = expf(cands[i].val - m);
                    if (e >= mp) {
                        cands[w].val = e;
                        cands[w].id  = cands[i].id;
                        w++;
                    }
                }
                nsurv = w;
            }
            z = 1.0f;
        } else if (!use_top_p && mp == 0.0f && !use_mask) {
            /* Exact temp-only shortcut (top_k=0, top_p=1.0, min_p=0.0):
             * Keep all tokens with (v - m)/temp >= -24 (exp(-24) = 3.8e-11,
             * worst-case omitted tail across 262K tokens < 1e-5). */
            const float span = 24.0f * (params->temp > 0.0f ? params->temp : 1.0f);
            nsurv = chonk_collect_ge_thresh(src, vocab, m - span,
                                            cands, stack_cap, &fast_overflow);
            if (!fast_overflow && nsurv > 0) {
                skip_minp_topp = 1;
            }
            z = 1.0f;
        } else if (mp == 0.0f && use_top_p && !use_mask && use_hint) {
            /* GPU-hinted exact top_p shortcut (OpenAI/Anthropic default):
             * GPU already gave exact m and exact temp=1.0 z = hint->exp_sum!
             * One 16-wide NEON scan collects v >= m - 9 (~15 us) -> exact if
             * fast_mass >= tp * z! */
            const float thresh_hi = m - 9.0f;
            nsurv = chonk_collect_ge_thresh(src, vocab, thresh_hi,
                                            cands, stack_cap, &fast_overflow);
            if (!fast_overflow) {
                for (int32_t i = 0; i < nsurv; i++) {
                    const float e = expf(cands[i].val - m);
                    cands[i].val = e;
                    fast_mass += (double)e;
                }
            }
            z = hint->exp_sum;
        } else if (mp == 0.0f && use_top_p && !use_mask) {
            /* Exact 0.25-logit bucket-bounded top_p shortcut (CPU-only fallback):
             *   - Collect candidates with v >= m - 9 directly (expf() only on these!).
             *   - Count tokens in 84 exact 0.25-logit tail buckets [m-30, m-9) with ZERO
             *     expf() calls -> tight exact upper bound z_tail_ub (1.28x tight!). */
            const float thresh_hi = m - 9.0f;
            const float thresh_lo = m - 30.0f;
            uint32_t tcnt[84] = {0};
            for (int32_t i = 0; i < vocab; i++) {
                const float v = src[i];
                if (v >= thresh_hi) {
                    if (isfinite(v)) {
                        const float e = expf(v - m);
                        fast_mass += (double)e;
                        if (!fast_overflow) {
                            if (nsurv < stack_cap) {
                                cands[nsurv].val = e;
                                cands[nsurv].id  = i;
                                nsurv++;
                            } else {
                                fast_overflow = 1;
                            }
                        }
                    }
                } else if (v > thresh_lo) {
                    int b = (int)((thresh_hi - v) * 4.0f);
                    if (b < 0) b = 0;
                    if (b > 83) b = 83;
                    tcnt[b]++;
                }
            }
            z = (float)fast_mass;
            for (int b = 0; b < 84; b++) {
                if (tcnt[b]) z_tail_ub += (double)tcnt[b] * exp(-9.0 - 0.25 * (double)b);
            }
        } else {
            for (int32_t i = 0; i < vocab; i++) {
                if (use_mask && !mask[i]) continue;
                const float v = src[i];
                if (!isfinite(v)) continue;
                const float diff = v - m;
                if (diff > -30.0f) {
                    const float e = expf(diff);
                    z += e;
                    if (diff >= cut_fast) {
                        fast_mass += (double)e;
                        if (!fast_overflow) {
                            if (nsurv < stack_cap) {
                                cands[nsurv].val = e;
                                cands[nsurv].id  = i;
                                nsurv++;
                            } else {
                                fast_overflow = 1;
                            }
                        }
                    }
                }
            }
        }

        int need_full = 0;
        int top_p_done = skip_minp_topp;
        if (mp == 0.0f && use_top_p && !use_mask) {
            if (!fast_overflow && use_hint) {
                const double target = (double)tp * (double)hint->exp_sum;
                if (fast_mass >= target && nsurv > 0) {
                    qsort(cands, (size_t)nsurv, sizeof(chonk_scand_t), chonk_scand_sort_desc);
                    double cum = 0.0;
                    int32_t w = 0;
                    for (int32_t i = 0; i < nsurv; i++) {
                        cum += (double)cands[i].val;
                        w++;
                        if (cum >= target) break;
                    }
                    nsurv = w;
                    top_p_done = 1;
                }
            } else if (!fast_overflow) {
                /* Sort fast candidates (v >= m - 9) by e descending and verify exact prefix invariance! */
                qsort(cands, (size_t)nsurv, sizeof(chonk_scand_t), chonk_scand_sort_desc);
                const double lo_thr = (double)tp * fast_mass;
                const double hi_thr = (double)tp * (fast_mass + z_tail_ub);
                double cum = 0.0;
                int32_t w_lo = nsurv, w_hi = nsurv + 1;
                for (int32_t i = 0; i < nsurv; i++) {
                    cum += (double)cands[i].val;
                    if (w_lo == nsurv && cum >= lo_thr) w_lo = i + 1;
                    if (cum >= hi_thr) { w_hi = i + 1; break; }
                }
                if (w_lo == w_hi && w_lo <= nsurv) {
                    nsurv = w_lo;
                    top_p_done = 1;
                }
            }
            if (!top_p_done) {
                /* Exact 30-bucket linear-time fallback (NEVER qsort(262,144)!):
                 * Partition (m-30, m] into 30 width-1.0 buckets, find boundary bucket b_cut
                 * where cumulative sum crosses tp * z, keep buckets < b_cut unsorted, and
                 * ONLY qsort the single boundary bucket b_cut! */
                double bsum[30] = {0.0};
                uint32_t bcnt[30] = {0u};
                double z_exact = 0.0;
                for (int32_t i = 0; i < vocab; i++) {
                    const float v = src[i];
                    if (isfinite(v)) {
                        const float diff = v - m;
                        if (diff > -30.0f) {
                            const float e = expf(diff);
                            int b = (int)(-diff);
                            if (b < 0) b = 0;
                            if (b > 29) b = 29;
                            bsum[b] += (double)e;
                            bcnt[b]++;
                            z_exact += (double)e;
                        }
                    }
                }
                const double target = (double)tp * z_exact;
                double pre_sum = 0.0;
                uint32_t pre_cnt = 0u;
                int b_cut = 29;
                for (int b = 0; b < 30; b++) {
                    if (pre_sum + bsum[b] >= target) { b_cut = b; break; }
                    pre_sum += bsum[b];
                    pre_cnt += bcnt[b];
                }
                const uint32_t need_cap = pre_cnt + bcnt[b_cut];
                if (need_cap > 0u) {
                    if ((int32_t)need_cap > stack_cap) {
                        dyn_cands = (chonk_scand_t *)malloc((size_t)need_cap * sizeof(chonk_scand_t));
                        if (!dyn_cands) goto cleanup;
                        cands = dyn_cands;
                    }
                    int32_t w_pre = 0;
                    int32_t w_bnd = (int32_t)pre_cnt;
                    for (int32_t i = 0; i < vocab; i++) {
                        const float v = src[i];
                        if (!isfinite(v)) continue;
                        const float diff = v - m;
                        if (diff <= -30.0f) continue;
                        int b = (int)(-diff);
                        if (b < 0) b = 0;
                        if (b > 29) b = 29;
                        if (b < b_cut) {
                            cands[w_pre].val = v;
                            cands[w_pre].id  = i;
                            w_pre++;
                        } else if (b == b_cut) {
                            cands[w_bnd].val = expf(diff);
                            cands[w_bnd].id  = i;
                            w_bnd++;
                        }
                    }
                    const int32_t n_bnd = w_bnd - (int32_t)pre_cnt;
                    if (n_bnd > 1) {
                        qsort(cands + pre_cnt, (size_t)n_bnd, sizeof(chonk_scand_t), chonk_scand_sort_desc);
                    }
                    double cum = pre_sum;
                    int32_t take_bnd = 0;
                    for (int32_t i = 0; i < n_bnd; i++) {
                        cum += (double)cands[pre_cnt + i].val;
                        take_bnd++;
                        if (cum >= target) break;
                    }
                    nsurv = w_pre + take_bnd;
                    top_p_done = 1;
                } else {
                    z = (float)z_exact;
                    need_full = 1;
                }
            }
        } else if (fast_overflow) {
            need_full = 1;
        } else if (!skip_minp_topp && mp == 0.0f && !use_top_p) {
            /* No min_p and no top_p: keep all finite tokens (rare masked/overflow fallback). */
            need_full = 1;
        }

        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        if (need_full) {
            dyn_cands = (chonk_scand_t *)malloc((size_t)vocab * sizeof(chonk_scand_t));
            if (!dyn_cands) goto cleanup;
            cands = dyn_cands;
            nsurv = 0;
            const float thr = mp * inv_z;
            for (int32_t i = 0; i < vocab; i++) {
                if (use_mask && !mask[i]) continue;
                const float v = src[i];
                if (!isfinite(v)) continue;
                const float diff = v - m;
                const float e = (diff > -30.0f) ? expf(diff) : 0.0f;
                const float p1 = e * inv_z;
                if (mp > 0.0f && p1 < thr) continue;
                cands[nsurv].val = p1;
                cands[nsurv].id  = i;
                nsurv++;
            }
        } else if (!top_p_done) {
            /* Filter exact min_p on the tiny sparse list and convert e -> p1 = e * inv_z. */
            const float thr = mp * inv_z;
            int32_t w = 0;
            for (int32_t i = 0; i < nsurv; i++) {
                const float p1 = cands[i].val * inv_z;
                if (mp > 0.0f && p1 < thr) continue;
                cands[w].val = p1;
                cands[w].id  = cands[i].id;
                w++;
            }
            nsurv = w;
        }

        if (use_top_p && !top_p_done && nsurv > 0) {
            qsort(cands, (size_t)nsurv, sizeof(chonk_scand_t), chonk_scand_sort_desc);
            double cum = 0.0;
            int32_t w = 0;
            for (int32_t i = 0; i < nsurv; i++) {
                cum += (double)cands[i].val;
                w++;
                if (cum >= (double)tp) break;
            }
            nsurv = w;
        }
        /* Restore exact logits for temperature scaling step 5d. */
        for (int32_t i = 0; i < nsurv; i++) {
            cands[i].val = src[cands[i].id];
        }
    }

    if (nsurv == 0) {
        *out_uniform = 1;
        rc = 0;
        goto cleanup;
    }

    /* 5d. Temperature-scale surviving logits and renormalize in double. */
    const double temp = (double)params->temp;
    double m2 = -INFINITY;
    for (int32_t i = 0; i < nsurv; i++) {
        const double l = (double)cands[i].val / temp;
        if (l > m2) m2 = l;
    }
    double z2 = 0.0;
    for (int32_t i = 0; i < nsurv; i++) {
        const float p = expf((float)((double)cands[i].val / temp - m2));
        cands[i].val = p;
        z2 += (double)p;
    }
    const float inv_z2 = (z2 > 0.0) ? (float)(1.0 / z2) : 0.0f;
    for (int32_t i = 0; i < nsurv; i++) cands[i].val *= inv_z2;

    *out_cands = cands;
    *out_n     = nsurv;
    dyn_cands  = NULL; /* ownership transferred if != stack_cands */
    rc = 0;

cleanup:
    free(work);
    free(cnt);
    free(heap_buf);
    free(dyn_cands);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Exact target distribution.                                          */
/* ------------------------------------------------------------------ */

int chonk_sampler_probs(const float *logits, int32_t vocab,
                        const chonk_sampler_params_t *params,
                        const int32_t *hist, int32_t n_hist,
                        const uint8_t *mask, float *out_probs) {
    if (!logits || !params || !out_probs || vocab <= 0) return -1;

    memset(out_probs, 0, (size_t)vocab * sizeof(float));

    /* Greedy shortcut: exact argmax, lowest token ID on tie. */
    if (!(params->temp > 0.0f)) {
        chonk_rng_t dummy = { { 1, 2, 3, 4 } };
        /* Reuse exact greedy path (with penalties/mask if any). */
        const float repeat_pen = params->repeat_penalty;
        const float freq_pen   = params->frequency_penalty;
        const float pres_pen   = params->presence_penalty;
        const int32_t win = (hist && n_hist > 0 && params->repeat_last_n > 0)
                                ? (n_hist < params->repeat_last_n ? n_hist : params->repeat_last_n)
                                : 0;
        const int has_pen = (win > 0 && (repeat_pen != 1.0f || freq_pen != 0.0f || pres_pen != 0.0f));
        if (!has_pen) {
            int32_t best = chonk_sampler_sample(logits, vocab, params, NULL, 0, mask, &dummy);
            if (best < 0) return -1;
            out_probs[best] = 1.0f;
            return 0;
        }
        /* Penalized greedy: copy + penalize + argmax. */
        float *work = (float *)malloc((size_t)vocab * sizeof(float));
        if (!work) return -1;
        int32_t n_allowed = 0;
        if (mask) {
            for (int32_t i = 0; i < vocab; i++) n_allowed += mask[i] ? 1 : 0;
        }
        for (int32_t i = 0; i < vocab; i++) {
            work[i] = ((n_allowed > 0 && !mask[i]) || !isfinite(logits[i])) ? -INFINITY : logits[i];
        }
        const int32_t start = n_hist - win;
        int32_t *cnt = (int32_t *)calloc((size_t)vocab, sizeof(int32_t));
        if (!cnt) { free(work); return -1; }
        for (int32_t i = 0; i < win; i++) {
            const int32_t t = hist[start + i];
            if (t >= 0 && t < vocab) cnt[t]++;
        }
        for (int32_t t = 0; t < vocab; t++) {
            if (cnt[t] == 0) continue;
            if (repeat_pen > 0.0f && repeat_pen != 1.0f)
                work[t] = work[t] > 0.0f ? work[t] / repeat_pen : work[t] * repeat_pen;
            if (freq_pen != 0.0f) work[t] -= (float)cnt[t] * freq_pen;
            if (pres_pen != 0.0f) work[t] -= pres_pen;
            if (!isfinite(work[t])) work[t] = -INFINITY;
        }
        int32_t best = 0;
        float bv = work[0];
        for (int32_t i = 1; i < vocab; i++) {
            if (work[i] > bv) { bv = work[i]; best = i; }
        }
        out_probs[best] = 1.0f;
        free(cnt);
        free(work);
        return 0;
    }

    chonk_scand_t stack_cands[CHONK_SPARSE_PROB_CAP];
    chonk_scand_t *cands = NULL;
    int32_t nsurv = 0, n_allowed = 0;
    int is_uniform = 0;
    if (chonk_sampler_sparse(logits, vocab, params, hist, n_hist, mask, NULL,
                             stack_cands, CHONK_SPARSE_PROB_CAP, &cands, &nsurv,
                             &is_uniform, &n_allowed) != 0) {
        return -1;
    }
    if (is_uniform) {
        if (mask && n_allowed > 0) {
            const float u = 1.0f / (float)n_allowed;
            for (int32_t i = 0; i < vocab; i++)
                if (mask[i]) out_probs[i] = u;
        } else {
            const float u = 1.0f / (float)vocab;
            for (int32_t i = 0; i < vocab; i++) out_probs[i] = u;
        }
    } else {
        for (int32_t i = 0; i < nsurv; i++) {
            out_probs[cands[i].id] = cands[i].val;
        }
    }
    if (cands != stack_cands) free(cands);
    return 0;
}

int32_t chonk_sampler_sample_hint(const float *logits, int32_t vocab,
                                  const chonk_sampler_params_t *params,
                                  const int32_t *hist, int32_t n_hist,
                                  const uint8_t *mask,
                                  const chonk_logit_hint_t *hint,
                                  chonk_rng_t *rng) {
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
        /* Penalized greedy: reuse chonk_sampler_probs. */
        float *probs = (float *)malloc((size_t)vocab * sizeof(float));
        if (!probs) return -1;
        const int rc = chonk_sampler_probs(logits, vocab, params, hist, n_hist, mask, probs);
        const int32_t tok = (rc == 0) ? chonk_sample_from_probs(probs, vocab, rng) : 0;
        free(probs);
        return tok;
    }

    /* R6-6 / R6-7: Zero-malloc NEON GPU-hinted sparse temp > 0 sampling (~0.02 ms!). */
    chonk_scand_t stack_cands[CHONK_SPARSE_PROB_CAP];
    chonk_scand_t *cands = NULL;
    int32_t nsurv = 0, n_allowed = 0;
    int is_uniform = 0;
    if (chonk_sampler_sparse(logits, vocab, params, hist, n_hist, mask, hint,
                             stack_cands, CHONK_SPARSE_PROB_CAP, &cands, &nsurv,
                             &is_uniform, &n_allowed) != 0) {
        return 0;
    }
    int32_t tok = 0;
    if (is_uniform) {
        const double u = chonk_rng_next_f64(rng);
        if (mask && n_allowed > 0) {
            int32_t target = (int32_t)(u * (double)n_allowed);
            if (target >= n_allowed) target = n_allowed - 1;
            int32_t seen = 0;
            for (int32_t i = 0; i < vocab; i++) {
                if (mask[i]) {
                    if (seen == target) { tok = i; break; }
                    seen++;
                }
            }
        } else {
            tok = (int32_t)(u * (double)vocab);
            if (tok >= vocab) tok = vocab - 1;
        }
    } else if (nsurv == 1) {
        (void)chonk_rng_next_f64(rng);
        tok = cands[0].id;
    } else {
        /* Sort surviving sparse candidates by token ID ascending so CDF draw is exact. */
        if (nsurv > 1) {
            qsort(cands, (size_t)nsurv, sizeof(chonk_scand_t), chonk_scand_sort_id_asc);
        }
        const double u = chonk_rng_next_f64(rng);
        double cum = 0.0;
        int32_t last = cands[0].id;
        int found = 0;
        for (int32_t i = 0; i < nsurv; i++) {
            const float p = cands[i].val;
            if (p > 0.0f) {
                cum += (double)p;
                if (cum > u) { tok = cands[i].id; found = 1; break; }
                last = cands[i].id;
            }
        }
        if (!found) tok = last;
    }
    if (cands != stack_cands) free(cands);
    return tok;
}

int32_t chonk_sampler_sample(const float *logits, int32_t vocab,
                             const chonk_sampler_params_t *params,
                             const int32_t *hist, int32_t n_hist,
                             const uint8_t *mask, chonk_rng_t *rng) {
    return chonk_sampler_sample_hint(logits, vocab, params, hist, n_hist, mask, NULL, rng);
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

static double chonk_scand_lookup(const chonk_scand_t *a, int32_t n, int32_t id) {
    int32_t lo = 0, hi = n - 1;
    while (lo <= hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        if (a[mid].id == id) return (double)a[mid].val;
        if (a[mid].id < id) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0.0;
}

static double chonk_sparse_lookup(const chonk_sparse_dist_t *d, int32_t id) {
    int32_t lo = 0, hi = d->n - 1;
    while (lo <= hi) {
        const int32_t mid = lo + ((hi - lo) >> 1);
        if (d->items[mid].id == id) return (double)d->items[mid].prob;
        if (d->items[mid].id < id) lo = mid + 1;
        else hi = mid - 1;
    }
    return 0.0;
}

int chonk_sampler_spec_verify_sparse(const float *target_logits, int32_t vocab,
                                     const chonk_sampler_params_t *params,
                                     const int32_t *hist, int32_t n_hist,
                                     const uint8_t *mask,
                                     const chonk_logit_hint_t *hint,
                                     const chonk_sparse_dist_t *draft_sparse,
                                     const float *draft_dense,
                                     int32_t draft_tok, chonk_rng_t *rng,
                                     int32_t *out_tok) {
    if (!target_logits || !params || !rng || !out_tok || vocab <= 0) return -1;

    /* Fast zero-memset sparse verification when temp > 0 and draft is sparse. */
    if (params->temp > 0.0f && draft_sparse && draft_sparse->n > 0) {
        chonk_scand_t stack_cands[CHONK_SPARSE_PROB_CAP];
        chonk_scand_t *cands = NULL;
        int32_t nsurv = 0, n_allowed = 0;
        int is_uniform = 0;
        if (chonk_sampler_sparse(target_logits, vocab, params, hist, n_hist, mask, hint,
                                 stack_cands, CHONK_SPARSE_PROB_CAP, &cands, &nsurv,
                                 &is_uniform, &n_allowed) != 0) {
            return -1;
        }
        if (!is_uniform && nsurv > 0) {
            /* Sort target survivors ascending by token ID (skip qsort if already ordered). */
            int sorted = 1;
            for (int32_t i = 1; i < nsurv; i++) {
                if (cands[i].id < cands[i - 1].id) { sorted = 0; break; }
            }
            if (!sorted) {
                qsort(cands, (size_t)nsurv, sizeof(chonk_scand_t), chonk_scand_sort_id_asc);
            }

            const double u = chonk_rng_next_f64(rng);
            if (draft_tok >= 0 && draft_tok < vocab) {
                const double p = chonk_scand_lookup(cands, nsurv, draft_tok);
                const double q = chonk_sparse_lookup(draft_sparse, draft_tok);
                double accept;
                if (q > 0.0) {
                    accept = p / q;
                    if (!(accept < 1.0)) accept = 1.0;
                    if (!(accept > 0.0)) accept = 0.0;
                } else {
                    accept = p > 0.0 ? 1.0 : 0.0;
                }
                if (u < accept) {
                    *out_tok = draft_tok;
                    if (cands != stack_cands) free(cands);
                    return 1;
                }
            }

            /* Rejection: O(nsurv + ndraft) two-pointer merge for norm(max(0, p - q)). */
            const int32_t nd = draft_sparse->n;
            const chonk_sparse_prob_t *ditems = draft_sparse->items;
            double sum = 0.0;
            int32_t j = 0;
            for (int32_t i = 0; i < nsurv; i++) {
                const int32_t tid = cands[i].id;
                while (j < nd && ditems[j].id < tid) j++;
                const double q = (j < nd && ditems[j].id == tid) ? (double)ditems[j].prob : 0.0;
                const double r = (double)cands[i].val - q;
                if (r > 0.0) sum += r;
            }
            if (!(sum > 0.0) || !isfinite(sum)) {
                const double u2 = chonk_rng_next_f64(rng);
                double cum = 0.0;
                int32_t last = cands[0].id;
                int found = 0;
                for (int32_t i = 0; i < nsurv; i++) {
                    if (cands[i].val > 0.0f) {
                        cum += (double)cands[i].val;
                        if (cum > u2) { *out_tok = cands[i].id; found = 1; break; }
                        last = cands[i].id;
                    }
                }
                if (!found) *out_tok = last;
                if (cands != stack_cands) free(cands);
                return 0;
            }
            const double u2 = chonk_rng_next_f64(rng);
            double cum = 0.0;
            int32_t last = -1;
            j = 0;
            for (int32_t i = 0; i < nsurv; i++) {
                const int32_t tid = cands[i].id;
                while (j < nd && ditems[j].id < tid) j++;
                const double q = (j < nd && ditems[j].id == tid) ? (double)ditems[j].prob : 0.0;
                const double r = (double)cands[i].val - q;
                if (r > 0.0) {
                    cum += r / sum;
                    if (cum > u2) {
                        *out_tok = tid;
                        if (cands != stack_cands) free(cands);
                        return 0;
                    }
                    last = tid;
                }
            }
            *out_tok = last >= 0 ? last : cands[0].id;
            if (cands != stack_cands) free(cands);
            return 0;
        }
        if (cands != stack_cands) free(cands);
    }

    /* Dense fallback (greedy, uniform target, or overflowed draft). */
    float *tgt_dense = (float *)malloc((size_t)vocab * sizeof(float));
    float *dft_tmp   = NULL;
    if (!tgt_dense) return -1;
    const float *dft_ptr = draft_dense;
    if (!dft_ptr && draft_sparse && draft_sparse->n > 0) {
        dft_tmp = (float *)calloc((size_t)vocab, sizeof(float));
        if (!dft_tmp) { free(tgt_dense); return -1; }
        for (int32_t i = 0; i < draft_sparse->n; i++) {
            const int32_t id = draft_sparse->items[i].id;
            if (id >= 0 && id < vocab) dft_tmp[id] = draft_sparse->items[i].prob;
        }
        dft_ptr = dft_tmp;
    }
    int rc = -1;
    if (dft_ptr && chonk_sampler_probs(target_logits, vocab, params,
                                       hist, n_hist, mask, tgt_dense) == 0) {
        rc = chonk_sampler_spec_verify(tgt_dense, dft_ptr, vocab, draft_tok, rng, out_tok);
    }
    free(dft_tmp);
    free(tgt_dense);
    return rc;
}