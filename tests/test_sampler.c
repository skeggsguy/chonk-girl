/*
 * test_sampler.c — chonk_sampler gate: all sampler modes, O(V) speed on
 * 262K vocab, and the mandatory 200,000-draw empirical distribution parity
 * test for lossless temp > 0 speculative rejection sampling.
 */
#define _POSIX_C_SOURCE 200809L
#include "chonk_sampler.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); \
    printf("\n"); failures++; } } while (0)
#define NEAR(a, b, tol) (fabs((double)(a) - (double)(b)) <= (tol))

/* 1. Greedy argmax (temp=0), lowest-ID tie-break, grammar mask. */
static void t_greedy_mask(void) {
    const float logits[5] = { 0.1f, 5.0f, 5.0f, -1.0f, 2.0f };
    chonk_sampler_params_t p = chonk_sampler_params_default();
    float probs[5];
    p.temp = 0.0f;
    CHECK(chonk_sampler_probs(logits, 5, &p, NULL, 0, NULL, probs) == 0, "greedy rc");
    for (int i = 0; i < 5; i++)
        CHECK(probs[i] == (i == 1 ? 1.0f : 0.0f), "greedy tie->lowest id [%d]=%f", i, probs[i]);
    chonk_rng_t rng = chonk_rng_init(p.seed);
    CHECK(chonk_sampler_sample(logits, 5, &p, NULL, 0, NULL, &rng) == 1, "greedy sample");
    /* Mask enforcement at temp>0: only allowed tokens keep mass. */
    const float lg4[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    const uint8_t mask[4] = { 1, 0, 1, 0 };
    p = chonk_sampler_params_default();
    CHECK(chonk_sampler_probs(lg4, 4, &p, NULL, 0, mask, probs) == 0, "mask rc");
    CHECK(probs[1] == 0.0f && probs[3] == 0.0f, "mask prune");
    const double z = exp(-2.0) + 1.0;
    CHECK(NEAR(probs[0], exp(-2.0) / z, 1e-5) && NEAR(probs[2], 1.0 / z, 1e-5),
          "mask probs %f %f", probs[0], probs[2]);
    /* Greedy respects the mask (argmax over allowed only). */
    p.temp = 0.0f;
    CHECK(chonk_sampler_probs(lg4, 4, &p, NULL, 0, mask, probs) == 0, "mask greedy rc");
    CHECK(probs[2] == 1.0f && probs[0] == 0.0f, "mask greedy argmax");
}

/* 2. Penalties + repeat_last_n window truncation (exact expected values). */
static void t_penalties(void) {
    const float logits[4] = { 1.0f, 2.0f, 3.0f, 4.0f };
    const int32_t hist[3] = { 1, 1, 2 };
    chonk_sampler_params_t p = chonk_sampler_params_default();
    float probs[4];
    double z;
    p.repeat_penalty = 2.0f; /* work -> {1, 1, 1.5, 4} */
    CHECK(chonk_sampler_probs(logits, 4, &p, hist, 3, NULL, probs) == 0, "repeat rc");
    z = 2.0 * exp(-3.0) + exp(-2.5) + 1.0;
    CHECK(NEAR(probs[1], exp(-3.0) / z, 1e-5), "repeat p1 %f", probs[1]);
    CHECK(NEAR(probs[3], 1.0 / z, 1e-5), "repeat p3 %f", probs[3]);
    p.repeat_penalty = 1.0f;
    p.frequency_penalty = 0.5f; /* counts {1:2, 2:1} */
    p.presence_penalty = 0.25f; /* work -> {1, 0.75, 2.25, 4} */
    CHECK(chonk_sampler_probs(logits, 4, &p, hist, 3, NULL, probs) == 0, "freq rc");
    z = exp(-3.0) + exp(0.75 - 4.0) + exp(2.25 - 4.0) + 1.0;
    CHECK(NEAR(probs[1], exp(0.75 - 4.0) / z, 1e-5), "freq p1 %f", probs[1]);
    CHECK(NEAR(probs[2], exp(2.25 - 4.0) / z, 1e-5), "freq p2 %f", probs[2]);
    /* Window truncation: repeat_last_n=2 of hist {1,1,5} -> {1,5} only. */
    const float lg6[6] = { 0, -2, 0, 0, 0, 1 };
    const int32_t h3[3] = { 1, 1, 5 };
    float probs6[6];
    p = chonk_sampler_params_default();
    p.frequency_penalty = 0.5f;
    p.repeat_last_n = 2;
    CHECK(chonk_sampler_probs(lg6, 6, &p, h3, 3, NULL, probs6) == 0, "window rc");
    /* counts {1:1, 5:1} -> work {0, -2.5, 0, 0, 0, 0.5}; full window differs. */
    z = exp(-3.0) + 4.0 * exp(-0.5) + 1.0;
    CHECK(NEAR(probs6[1], exp(-3.0) / z, 1e-5), "window p1 %f", probs6[1]);
    CHECK(NEAR(probs6[5], 1.0 / z, 1e-5), "window p5 %f", probs6[5]);
}

/* 3. top_k / top_p / min_p filtering + NemoChonk default params. */
static void t_filters_defaults(void) {
    const chonk_sampler_params_t d = chonk_sampler_params_default();
    CHECK(d.temp == 1.0f && d.top_p == 1.0f && d.min_p == 0.005f,
          "defaults temp=%f top_p=%f min_p=%f", d.temp, d.top_p, d.min_p);
    CHECK(d.top_k == 0 && d.repeat_penalty == 1.0f && d.repeat_last_n == 64,
          "defaults2 top_k=%d rp=%f rln=%d", d.top_k, d.repeat_penalty, d.repeat_last_n);
    float probs[10];
    const float lg4[4] = { 0, 0, 0, 20 };
    CHECK(chonk_sampler_probs(lg4, 4, &d, NULL, 0, NULL, probs) == 0, "min_p rc");
    CHECK(probs[3] > 0.9999f && probs[0] == 0 && probs[1] == 0 && probs[2] == 0,
          "min_p prune %f", probs[3]);
    const float lg10[10] = { 2, 1, 1, 0, 0, 0, 0, 0, 0, 0 };
    chonk_sampler_params_t p = d;
    p.top_k = 2; /* value tie -> lowest IDs {0,1}; softmax over {2,1} */
    CHECK(chonk_sampler_probs(lg10, 10, &p, NULL, 0, NULL, probs) == 0, "top_k rc");
    CHECK(NEAR(probs[0], 1.0 / (1.0 + exp(-1.0)), 1e-4), "top_k p0 %f", probs[0]);
    CHECK(NEAR(probs[1], exp(-1.0) / (1.0 + exp(-1.0)), 1e-4), "top_k p1 %f", probs[1]);
    for (int i = 2; i < 10; i++) CHECK(probs[i] == 0.0f, "top_k prune %d", i);
    const float lg4b[4] = { 3, 2, 1, 0 };
    p = d;
    p.top_p = 0.9f; /* minimal prefix {0,1,2} of softmax {3,2,1,0} */
    CHECK(chonk_sampler_probs(lg4b, 4, &p, NULL, 0, NULL, probs) == 0, "top_p rc");
    CHECK(probs[3] == 0.0f && probs[0] > 0.65f && probs[0] < 0.68f,
          "top_p p0=%f p3=%f", probs[0], probs[3]);
    double s = 0;
    for (int i = 0; i < 4; i++) s += probs[i];
    CHECK(fabs(s - 1.0) < 1e-4, "top_p sum %f", s);
}

/* 4. Mandatory 200K-draw speculative distribution parity (temp > 0). */
static void t_spec_parity_200k(void) {
    enum { V = 16, N = 200000 };
    static float p[V], q[V];
    double s = 0;
    for (int i = 0; i < V; i++) p[i] = (float)(i + 1);          /* ascending */
    for (int i = 0; i < V; i++) s += p[i];
    for (int i = 0; i < V; i++) p[i] = (float)(p[i] / s);
    s = 0;
    for (int i = 0; i < V; i++) q[i] = (float)(V - i);          /* descending */
    for (int i = 0; i < V; i++) s += q[i];
    for (int i = 0; i < V; i++) q[i] = (float)(q[i] / s);
    int q_gt = 0, q_lt = 0; /* must mismatch both ways */
    for (int i = 0; i < V; i++) { q_gt += q[i] > p[i]; q_lt += q[i] < p[i]; }
    CHECK(q_gt > 0 && q_lt > 0, "q mismatch coverage q>p:%d q<p:%d", q_gt, q_lt);
    double sp = 0, sq = 0;
    for (int i = 0; i < V; i++) { sp += p[i]; sq += q[i]; }
    CHECK(fabs(sp - 1.0) < 1e-5 && fabs(sq - 1.0) < 1e-5, "p/q sums %f %f", sp, sq);

    long counts[V] = { 0 };
    long bad_ret = 0, bad_tok = 0;
    chonk_rng_t rng = chonk_rng_init(0xC0FFEEULL);
    for (int n = 0; n < N; n++) {
        const double u = chonk_rng_next_f64(&rng); /* draft a token from q */
        double cum = 0;
        int32_t d = V - 1;
        for (int i = 0; i < V; i++) { cum += q[i]; if (cum > u) { d = i; break; } }
        int32_t out = -1;
        const int ok = chonk_sampler_spec_verify(p, q, V, d, &rng, &out);
        bad_ret += (ok != 0 && ok != 1);
        bad_tok += (out < 0 || out >= V);
        if (out >= 0 && out < V) counts[out]++;
    }
    CHECK(bad_ret == 0, "verify bad returns: %ld", bad_ret);
    CHECK(bad_tok == 0, "verify bad tokens: %ld", bad_tok);
    double max_z = 0.0;
    for (int i = 0; i < V; i++) {
        const double sigma = sqrt((double)p[i] * (1.0 - p[i]) / N);
        const double dev = fabs((double)counts[i] / N - p[i]);
        const double z = dev / sigma;
        if (z > max_z) max_z = z;
        CHECK(dev <= 4.0 * sigma, "parity [%d] %f vs %f dev %f > %f",
              i, (double)counts[i] / N, p[i], dev, 4.0 * sigma);
    }
    printf("  200K speculative parity: max z-score %.3f (bound 4.0)\n", max_z);
}

/* 5. 262,144-vocab latency: no full-vocab qsort stall (< 15 ms). */
static void t_262k_latency(void) {
    enum { V = 262144 };
    static float logits[V];
    for (int i = 0; i < V; i++)
        logits[i] = (float)((unsigned)(i * 2654435761u) % 4096u) / 32.0f - 64.0f;
    chonk_sampler_params_t p = chonk_sampler_params_default();
    p.top_k = 40; /* temp=1.0, top_k=40, min_p=0.005 */
    chonk_rng_t rng = chonk_rng_init(p.seed);
    const int32_t warm = chonk_sampler_sample(logits, V, &p, NULL, 0, NULL, &rng);
    CHECK(warm >= 0 && warm < V, "warmup token %d", warm);
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int32_t tok = chonk_sampler_sample(logits, V, &p, NULL, 0, NULL, &rng);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3
                    + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    CHECK(tok >= 0 && tok < V, "262k token %d", tok);
    printf("  262144-vocab sample (temp=1.0, top_k=40, min_p=0.005): %.3f ms\n", ms);
    CHECK(ms < 15.0, "262k latency %.3f ms >= 15 ms", ms);

    /* R6-6: Realistic OpenAI/Anthropic default (top_k=0, top_p=0.95, min_p=0.0)
     * with tail logits up to m - 15 (tests 0.25-logit bucket-bounded fast path: < 2 ms vs 17.55 ms!). */
    for (int i = 0; i < V; i++) logits[i] = -5.0f + (float)(i % 100) * 0.08f; /* up to +2.92 = m - 15.08 */
    logits[1000] = 18.0f; logits[2000] = 17.5f; logits[3000] = 16.0f; logits[4000] = 14.0f;
    logits[5000] = 8.0f; /* m - 10 (inside tail bucket) */
    chonk_sampler_params_t p0 = chonk_sampler_params_default();
    p0.temp = 0.6f; p0.top_k = 0; p0.top_p = 0.95f; p0.min_p = 0.0f;
    (void)chonk_sampler_sample(logits, V, &p0, NULL, 0, NULL, &rng);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int32_t tok0 = chonk_sampler_sample(logits, V, &p0, NULL, 0, NULL, &rng);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms0 = (double)(t1.tv_sec - t0.tv_sec) * 1e3
                     + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    CHECK(tok0 == 1000 || tok0 == 2000 || tok0 == 3000 || tok0 == 4000, "sparse top_p tok %d", tok0);
    printf("  262144-vocab sample (temp=0.6, top_k=0,  top_p=0.95):  %.3f ms\n", ms0);
    CHECK(ms0 < 2.0, "R6-6 top_k=0 top_p=0.95 latency %.3f ms >= 2.0 ms", ms0);

    /* R6-7: GPU logit_stats-assisted NEON sparse sampling + TempOnly + zero-memset spec_verify_sparse. */
    double z_gpu = 0.0;
    for (int i = 0; i < V; i++) {
        float diff = logits[i] - 18.0f;
        if (diff > -32.0f) z_gpu += (double)expf(diff);
    }
    chonk_logit_hint_t hint = { 18.0f, (float)z_gpu, 0 };
    chonk_rng_t rng_a = chonk_rng_init(0x12345ULL);
    chonk_rng_t rng_b = chonk_rng_init(0x12345ULL);
    int32_t t_nohint = chonk_sampler_sample(logits, V, &p0, NULL, 0, NULL, &rng_a);
    int32_t t_hint   = chonk_sampler_sample_hint(logits, V, &p0, NULL, 0, NULL, &hint, &rng_b);
    CHECK(t_nohint == t_hint, "R6-7 hint parity %d vs %d", t_nohint, t_hint);
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int rep = 0; rep < 20; rep++) {
        (void)chonk_sampler_sample_hint(logits, V, &p0, NULL, 0, NULL, &hint, &rng_b);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms_hint = ((double)(t1.tv_sec - t0.tv_sec) * 1e3
                          + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6) / 20.0;
    printf("  262144-vocab sample (GPU-hinted top_p=0.95):          %.3f ms\n", ms_hint);
    CHECK(ms_hint < 0.5, "R6-7 GPU-hinted top_p=0.95 latency %.3f ms >= 0.5 ms", ms_hint);

    /* TempOnly (top_k=0, top_p=1.0, min_p=0.0): must NOT fall back to 262K expf()! */
    chonk_sampler_params_t p_to = chonk_sampler_params_default();
    p_to.temp = 0.6f; p_to.top_k = 0; p_to.top_p = 1.0f; p_to.min_p = 0.0f;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int rep = 0; rep < 20; rep++) {
        (void)chonk_sampler_sample_hint(logits, V, &p_to, NULL, 0, NULL, &hint, &rng_b);
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms_to = ((double)(t1.tv_sec - t0.tv_sec) * 1e3
                        + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6) / 20.0;
    printf("  262144-vocab sample (GPU-hinted temp=0.6 only):       %.3f ms\n", ms_to);
    CHECK(ms_to < 0.5, "R6-7 TempOnly latency %.3f ms >= 0.5 ms", ms_to);

    /* Exact bit-for-bit parity between sparse spec_verify and dense spec_verify! */
    static float d_tgt[V], d_dft[V];
    memset(d_dft, 0, sizeof(d_dft));
    chonk_sparse_dist_t sd;
    sd.n = 4;
    sd.items[0] = (chonk_sparse_prob_t){ 1000, 0.55f };
    sd.items[1] = (chonk_sparse_prob_t){ 2000, 0.25f };
    sd.items[2] = (chonk_sparse_prob_t){ 3000, 0.15f };
    sd.items[3] = (chonk_sparse_prob_t){ 4000, 0.05f };
    for (int i = 0; i < sd.n; i++) d_dft[sd.items[i].id] = sd.items[i].prob;
    CHECK(chonk_sampler_probs(logits, V, &p0, NULL, 0, NULL, d_tgt) == 0, "dense probs");
    chonk_rng_t r1 = chonk_rng_init(0xBEEFULL), r2 = chonk_rng_init(0xBEEFULL);
    int sp_mismatch = 0;
    for (int rep = 0; rep < 200; rep++) {
        int32_t dtok = sd.items[rep % sd.n].id;
        int32_t o1 = -1, o2 = -1;
        int a1 = chonk_sampler_spec_verify(d_tgt, d_dft, V, dtok, &r1, &o1);
        int a2 = chonk_sampler_spec_verify_sparse(logits, V, &p0, NULL, 0, NULL, &hint,
                                                  &sd, NULL, dtok, &r2, &o2);
        if (a1 != a2 || o1 != o2) sp_mismatch++;
    }
    CHECK(sp_mismatch == 0, "R6-7 sparse vs dense spec_verify mismatches: %d", sp_mismatch);
}

/* 6. 30-bucket linear-time top_p fallback (high-entropy > stack_cap distribution)
 *    + exact parity vs naive full-sort CPU reference. */
typedef struct { float p; int32_t id; } ref_pair_t;
static int ref_pair_desc(const void *a, const void *b) {
    const ref_pair_t *pa = (const ref_pair_t *)a, *pb = (const ref_pair_t *)b;
    if (pa->p != pb->p) return (pa->p < pb->p) ? 1 : -1;
    return (pa->id > pb->id) ? 1 : -1;
}

static void t_top_p_bucket_fallback(void) {
    enum { V = 8192 };
    static float logits[V], probs[V];
    static ref_pair_t ref[V];
    /* 4096 near-equal top logits spread slightly across [10.0, 9.0] plus tail:
     * forces fast-pass sparse candidate overflow (> CHONK_SPARSE_PROB_CAP=2048)
     * into the 30-bucket linear-time exact top_p fallback! */
    for (int i = 0; i < V; i++) {
        if (i < 4096) logits[i] = 10.0f - (float)i * (1.0f / 4096.0f);
        else          logits[i] = 5.0f - (float)(i - 4096) * 0.002f;
    }
    chonk_sampler_params_t p = chonk_sampler_params_default();
    p.temp = 1.0f; p.top_k = 0; p.min_p = 0.0f; p.top_p = 0.85f;
    CHECK(chonk_sampler_probs(logits, V, &p, NULL, 0, NULL, probs) == 0, "bucket top_p rc");

    /* Naive exact reference */
    double z = 0.0;
    for (int i = 0; i < V; i++) {
        ref[i].p = expf(logits[i] - 10.0f);
        ref[i].id = i;
        z += (double)ref[i].p;
    }
    for (int i = 0; i < V; i++) ref[i].p = (float)((double)ref[i].p / z);
    qsort(ref, V, sizeof(ref[0]), ref_pair_desc);
    double cum = 0.0;
    int cut = V;
    for (int i = 0; i < V; i++) {
        cum += (double)ref[i].p;
        if (cum >= 0.85) { cut = i + 1; break; }
    }
    static float ref_probs[V];
    memset(ref_probs, 0, sizeof(ref_probs));
    double z_cut = 0.0;
    for (int i = 0; i < cut; i++) z_cut += (double)ref[i].p;
    for (int i = 0; i < cut; i++) ref_probs[ref[i].id] = (float)((double)ref[i].p / z_cut);

    double sum_p = 0.0, max_diff = 0.0;
    int surv_diff = 0;
    for (int i = 0; i < V; i++) {
        sum_p += (double)probs[i];
        double d = fabs((double)probs[i] - (double)ref_probs[i]);
        if (d > max_diff) max_diff = d;
        if ((probs[i] > 0.0f) != (ref_probs[i] > 0.0f)) surv_diff++;
    }
    CHECK(fabs(sum_p - 1.0) < 1e-4, "bucket top_p sum=%f", sum_p);
    CHECK(surv_diff <= 1, "bucket top_p survivor boundary diff=%d", surv_diff);
    CHECK(max_diff < 1e-4, "bucket top_p max_diff=%e", max_diff);

    /* Also exercise sampling directly through the 30-bucket fallback. */
    chonk_rng_t rng = chonk_rng_init(0x777ULL);
    for (int rep = 0; rep < 20; rep++) {
        int32_t tok = chonk_sampler_sample(logits, V, &p, NULL, 0, NULL, &rng);
        CHECK(tok >= 0 && tok < V && probs[tok] > 0.0f, "bucket sample tok=%d p=%f", tok,
              (tok >= 0 && tok < V) ? probs[tok] : -1.0f);
    }
}

/* 7. need_full fallback (min_p=0, top_p=1, masked), uniform all-NaN/-Inf
 *    fallback, and penalized greedy chonk_sampler_probs(). */
static void t_fallbacks_and_penalized_greedy(void) {
    /* need_full with mask (min_p=0, top_p=1, top_k=0) */
    enum { V = 3000 };
    static float logits[V], probs[V];
    static uint8_t mask[V];
    for (int i = 0; i < V; i++) {
        logits[i] = 2.0f - (float)(i % 10) * 0.1f;
        mask[i] = (uint8_t)((i % 3) != 0); /* 2000 allowed, overflows or triggers need_full */
    }
    chonk_sampler_params_t p = chonk_sampler_params_default();
    p.temp = 1.0f; p.top_k = 0; p.top_p = 1.0f; p.min_p = 0.0f;
    CHECK(chonk_sampler_probs(logits, V, &p, NULL, 0, mask, probs) == 0, "need_full rc");
    double s = 0.0;
    for (int i = 0; i < V; i++) {
        if (!mask[i]) CHECK(probs[i] == 0.0f, "need_full mask leak at %d", i);
        s += (double)probs[i];
    }
    CHECK(fabs(s - 1.0) < 1e-4, "need_full sum=%f", s);

    /* Uniform fallback when all logits are -INFINITY / NaN (both masked & unmasked). */
    float bad_lg[6] = { -INFINITY, NAN, -INFINITY, NAN, -INFINITY, -INFINITY };
    uint8_t bad_mask[6] = { 0, 1, 0, 1, 0, 0 };
    float bad_p[6];
    chonk_rng_t rng = chonk_rng_init(0x555ULL);
    CHECK(chonk_sampler_probs(bad_lg, 6, &p, NULL, 0, bad_mask, bad_p) == 0, "uniform masked rc");
    CHECK(NEAR(bad_p[1], 0.5, 1e-5) && NEAR(bad_p[3], 0.5, 1e-5) && bad_p[0] == 0.0f,
          "uniform masked probs %f %f", bad_p[1], bad_p[3]);
    for (int rep = 0; rep < 20; rep++) {
        int32_t tok = chonk_sampler_sample(bad_lg, 6, &p, NULL, 0, bad_mask, &rng);
        CHECK(tok == 1 || tok == 3, "uniform masked sample tok=%d", tok);
    }
    int32_t utok = chonk_sampler_sample(bad_lg, 6, &p, NULL, 0, NULL, &rng);
    CHECK(utok >= 0 && utok < 6, "uniform unmasked sample tok=%d", utok);

    /* Penalized greedy in chonk_sampler_probs (temp=0 + repeat/freq/presence + mask). */
    const float glg[5] = { 4.0f, 3.5f, -1.0f, 3.0f, 10.0f };
    const uint8_t gmask[5] = { 1, 1, 1, 1, 0 }; /* token 4 masked out */
    const int32_t ghist[4] = { 0, 0, 1, 2 };    /* 0 repeated twice -> heavily penalized */
    float gprobs[5];
    chonk_sampler_params_t gp = chonk_sampler_params_default();
    gp.temp = 0.0f;
    gp.repeat_penalty = 2.0f;    /* 0: 4/2=2.0, 1: 3.5/2=1.75, 2: -1*2=-2.0, 3: 3.0 */
    gp.frequency_penalty = 0.5f; /* 0: 2.0-1.0=1.0, 1: 1.75-0.5=1.25 */
    gp.presence_penalty = 0.25f; /* 0: 0.75, 1: 1.0, 3: 3.0 -> argmax must be 3! */
    CHECK(chonk_sampler_probs(glg, 5, &gp, ghist, 4, gmask, gprobs) == 0, "pen greedy rc");
    for (int i = 0; i < 5; i++) {
        CHECK(gprobs[i] == (i == 3 ? 1.0f : 0.0f), "pen greedy [%d]=%f", i, gprobs[i]);
    }
}

int main(void) {
    t_greedy_mask();
    t_penalties();
    t_filters_defaults();
    t_spec_parity_200k();
    t_262k_latency();
    t_top_p_bucket_fallback();
    t_fallbacks_and_penalized_greedy();
    if (failures == 0) { printf("test_sampler: ALL PASSED\n"); return 0; }
    printf("test_sampler: %d FAILURES\n", failures);
    return 1;
}