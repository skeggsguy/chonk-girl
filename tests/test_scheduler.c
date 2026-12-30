/*
 * test_scheduler.c — Tier 1 unit tests for chonk_scheduler (6 scenarios).
 */

#include "chonk_scheduler.h"

#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define MOCK_VOCAB     64u
#define MOCK_EOS       2
#define MOCK_GDP_BYTES 128u
#define MOCK_KV_BYTES  64u
#define MOCK_MAX_PAGES 256u

typedef struct {
    chonk_kv_pool_t *kv_pool;
    uint32_t         n_slots;
    bool             has_mtp;
    uint32_t         seq_pos[CHONK_MAX_SLOTS];
    uint32_t         pages_alloc[CHONK_MAX_SLOTS];
    uint32_t         ptab[CHONK_MAX_SLOTS][MOCK_MAX_PAGES];
    uint32_t         gdp_hash[CHONK_MAX_SLOTS];
    uint32_t         kv_page_val[CHONK_KV_SLAB_PAGES * 2u];
    uint32_t         mtp_verify_pos0;
    uint32_t         mtp_verify_nd;
    uint32_t         mtp_verify_hashes[CHONK_MTP_MAX_K + 1u];
    uint32_t         mtp_b_pos0[CHONK_MAX_SLOTS];
    uint32_t         mtp_b_hashes[CHONK_MAX_SLOTS][CHONK_MTP_MAX_K + 1u];
    bool             mtp_corrupt_draft; /* force partial rejection to test rollback! */
    uint32_t         max_batch_seen;
    uint32_t         prefill_calls[CHONK_MAX_SLOTS];
    uint32_t         prefill_tokens[CHONK_MAX_SLOTS];
    uint32_t         decode_calls[CHONK_MAX_SLOTS];
    bool             fail_slab1;
    bool             fail_decode_batch2;
    int32_t          fail_decode_slot; /* >= 0: fail solo decode on this slot */
    /* S22 streaming L2 shelf restore hooks & fault injection */
    size_t           stream_kv_page_bytes;
    uint32_t         stream_kv_writes;
    uint32_t         stream_mtp_writes;
    uint32_t         stream_alloc_kv_calls;
    uint32_t         stream_set_ph_calls;
    float            stream_last_ph[4];
    bool             fail_alloc_kv_once;
    int32_t          fail_write_kv_at_page; /* >= 0: fail write_kv_pages when page matches */
    bool             fail_alloc_mtp_kv;
} mock_be_t;

static int mock_slab_alloc(uint32_t slab_idx, void *ctx) {
    mock_be_t *m = (mock_be_t *)ctx;
    if (m && m->fail_slab1 && slab_idx >= 1u) return CHONK_KV_ENOMEM;
    return CHONK_KV_OK;
}
static void mock_slab_free(uint32_t slab_idx, void *ctx) {
    (void)slab_idx; (void)ctx;
}

static uint32_t hash_step(uint32_t h, int32_t tok) {
    return (h * 16777619u) ^ (uint32_t)(tok + 131);
}

static void fill_det_logits(uint32_t h, float *out) {
    for (uint32_t i = 0; i < MOCK_VOCAB; i++) out[i] = -5.0f;
    uint32_t pick = 10u + (h % 40u); /* never EOS unless explicitly forced */
    out[pick] = 10.0f;
}

static chonk_kv_pool_t *mb_kv_pool(void *ctx) { return ((mock_be_t *)ctx)->kv_pool; }
static uint32_t mb_seq_pos(void *ctx, uint32_t s) { return ((mock_be_t *)ctx)->seq_pos[s]; }

static void mb_reset(void *ctx, uint32_t s) {
    mock_be_t *m = (mock_be_t *)ctx;
    for (uint32_t p = 0; p < m->pages_alloc[s]; p++) {
        chonk_kv_pool_release(m->kv_pool, m->ptab[s][p]);
    }
    m->pages_alloc[s] = 0;
    m->seq_pos[s] = 0;
    m->gdp_hash[s] = 0x811C9DC5u;
}

static int mb_ensure_pages(mock_be_t *m, uint32_t s, uint32_t n_kv) {
    uint32_t need = (n_kv + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
    if (need > MOCK_MAX_PAGES) return -1;
    if (need > m->pages_alloc[s]) {
        uint32_t add = need - m->pages_alloc[s];
        if (chonk_kv_pool_alloc_pages(m->kv_pool, add, &m->ptab[s][m->pages_alloc[s]]) != CHONK_KV_OK) {
            return -1;
        }
        m->pages_alloc[s] = need;
    }
    return 0;
}

static int mb_prefill(void *ctx, uint32_t s, const int32_t *toks, uint32_t n,
                      bool compute_logits, float *out_lg) {
    mock_be_t *m = (mock_be_t *)ctx;
    m->prefill_calls[s]++;
    m->prefill_tokens[s] += n;
    if (mb_ensure_pages(m, s, m->seq_pos[s] + n) != 0) return -1;
    for (uint32_t i = 0; i < n; i++) {
        m->gdp_hash[s] = hash_step(m->gdp_hash[s], toks[i]);
        uint32_t p = (m->seq_pos[s] + i) / CHONK_KV_PAGE_TOKENS;
        m->kv_page_val[m->ptab[s][p]] = m->gdp_hash[s];
    }
    m->seq_pos[s] += n;
    if (compute_logits && out_lg) fill_det_logits(m->gdp_hash[s], out_lg);
    return 0;
}

static int mb_decode_batch(void *ctx, const uint32_t *sids, const int32_t *toks,
                           uint32_t B, float *out_lg) {
    mock_be_t *m = (mock_be_t *)ctx;
    if (m->fail_decode_batch2 && B >= 2u) return -1;
    if (m->fail_decode_slot >= 0) {
        for (uint32_t b = 0; b < B; b++) {
            if ((int32_t)sids[b] == m->fail_decode_slot) return -1;
        }
    }
    if (B > m->max_batch_seen) m->max_batch_seen = B;
    for (uint32_t b = 0; b < B; b++) {
        uint32_t s = sids[b];
        m->decode_calls[s]++;
        if (mb_ensure_pages(m, s, m->seq_pos[s] + 1u) != 0) return -1;
        m->gdp_hash[s] = hash_step(m->gdp_hash[s], toks[b]);
        uint32_t p = m->seq_pos[s] / CHONK_KV_PAGE_TOKENS;
        m->kv_page_val[m->ptab[s][p]] = m->gdp_hash[s];
        m->seq_pos[s]++;
        fill_det_logits(m->gdp_hash[s], out_lg + (size_t)b * MOCK_VOCAB);
    }
    return 0;
}

static int mb_export_gdp(void *ctx, uint32_t s, void *out) {
    mock_be_t *m = (mock_be_t *)ctx;
    memset(out, 0, MOCK_GDP_BYTES);
    memcpy(out, &m->gdp_hash[s], sizeof(uint32_t));
    return 0;
}
static int mb_import_gdp(void *ctx, uint32_t s, const void *in) {
    mock_be_t *m = (mock_be_t *)ctx;
    memcpy(&m->gdp_hash[s], in, sizeof(uint32_t));
    return 0;
}
static int mb_get_pages(void *ctx, uint32_t s, uint32_t *out, uint32_t maxp, uint32_t *nfull) {
    mock_be_t *m = (mock_be_t *)ctx;
    uint32_t nf = m->seq_pos[s] / CHONK_KV_PAGE_TOKENS;
    if (out && nf > maxp) nf = maxp;
    *nfull = nf;
    if (out && nf > 0) {
        memcpy(out, m->ptab[s], nf * sizeof(uint32_t));
    }
    return 0;
}
static int mb_attach_pages(void *ctx, uint32_t s, const uint32_t *pp, uint32_t np, const void *gdp) {
    mock_be_t *m = (mock_be_t *)ctx;
    mb_reset(ctx, s);
    for (uint32_t p = 0; p < np; p++) {
        chonk_kv_pool_retain(m->kv_pool, pp[p]);
        m->ptab[s][p] = pp[p];
    }
    m->pages_alloc[s] = np;
    m->seq_pos[s] = np * CHONK_KV_PAGE_TOKENS;
    return mb_import_gdp(ctx, s, gdp);
}
static int mb_export_kv(void *ctx, uint32_t s, uint32_t np, void *out) {
    mock_be_t *m = (mock_be_t *)ctx;
    uint8_t *dst = (uint8_t *)out;
    for (uint32_t p = 0; p < np; p++) {
        memset(dst, 0, MOCK_KV_BYTES);
        memcpy(dst, &m->kv_page_val[m->ptab[s][p]], sizeof(uint32_t));
        dst += MOCK_KV_BYTES;
    }
    return 0;
}
static int mb_import_kv(void *ctx, uint32_t s, uint32_t np, const void *in) {
    mock_be_t *m = (mock_be_t *)ctx;
    mb_reset(ctx, s);
    if (chonk_kv_pool_alloc_pages(m->kv_pool, np, m->ptab[s]) != CHONK_KV_OK) return -1;
    m->pages_alloc[s] = np;
    const uint8_t *src = (const uint8_t *)in;
    for (uint32_t p = 0; p < np; p++) {
        memcpy(&m->kv_page_val[m->ptab[s][p]], src, sizeof(uint32_t));
        src += MOCK_KV_BYTES;
    }
    m->seq_pos[s] = np * CHONK_KV_PAGE_TOKENS;
    return 0;
}

static uint32_t g_lazy_kv_exports = 0;
static uint32_t g_mtp_shelf_exports = 0;
static uint32_t g_mtp_shelf_imports = 0;
static int mb_export_kv_pages(void *ctx, const uint32_t *ppages, uint32_t np, void *out) {
    mock_be_t *m = (mock_be_t *)ctx;
    uint8_t *dst = (uint8_t *)out;
    for (uint32_t p = 0; p < np; p++) {
        memset(dst, 0, MOCK_KV_BYTES);
        memcpy(dst, &m->kv_page_val[ppages[p]], sizeof(uint32_t));
        dst += MOCK_KV_BYTES;
    }
    g_lazy_kv_exports++;
    return 0;
}
static int mb_get_mtp_ckpt(void *ctx, uint32_t s, uint32_t *out_pp, uint32_t max_p,
                           uint32_t *out_nf, float *out_ph) {
    mock_be_t *m = (mock_be_t *)ctx;
    uint32_t nf = m->seq_pos[s] / CHONK_KV_PAGE_TOKENS;
    if (nf > m->pages_alloc[s]) nf = m->pages_alloc[s];
    if (out_pp && nf > max_p) nf = max_p;
    *out_nf = nf;
    if (out_pp && nf > 0) {
        memcpy(out_pp, m->ptab[s], nf * sizeof(uint32_t));
    }
    if (out_ph) out_ph[0] = (float)(m->gdp_hash[s] & 0xFFFFu);
    return 0;
}
static int mb_attach_mtp_ckpt(void *ctx, uint32_t s, const uint32_t *pp, uint32_t np, const float *ph) {
    (void)ctx; (void)s; (void)pp; (void)np; (void)ph;
    return 0;
}
static int mb_export_mtp_kv_pages(void *ctx, const uint32_t *ppages, uint32_t np, void *out) {
    (void)ctx;
    uint8_t *dst = (uint8_t *)out;
    for (uint32_t p = 0; p < np; p++) {
        memset(dst, (int)(ppages[p] & 0xFFu), 16u);
        dst += 16u;
    }
    g_mtp_shelf_exports++;
    return 0;
}
static int mb_import_mtp_ckpt(void *ctx, uint32_t s, uint32_t np, const void *kv_buf, const float *ph) {
    (void)ctx; (void)s; (void)np; (void)kv_buf; (void)ph;
    g_mtp_shelf_imports++;
    return 0;
}

/* Mock MTP hooks: predicts exact deterministic next token on ANY slot! */
static int mb_mtp_prefill(void *ctx, uint32_t slot, const int32_t *toks, uint32_t n, float *out_lg) {
    return mb_prefill(ctx, slot, toks, n, true, out_lg);
}
static uint32_t g_mm_mtp_embd_calls = 0;
static uint32_t g_mm_mtp_embd_toks  = 0;
static uint32_t g_mm_embed_tok_calls = 0;
static int mb_embed_tokens(void *ctx, const int32_t *toks, uint32_t n, float *out_embds) {
    (void)ctx;
    g_mm_embed_tok_calls++;
    for (uint32_t i = 0; i < n; i++) {
        for (uint32_t d = 0; d < 4u; d++) out_embds[i * 4u + d] = (float)toks[i] + 0.1f * (float)d;
    }
    return 0;
}
static int mb_prefill_embd(void *ctx, uint32_t slot, const float *embds, uint32_t n,
                           bool comp_lg, float *out_lg) {
    (void)embds;
    int32_t *tmp = (int32_t *)calloc(n, sizeof(int32_t));
    int rc = mb_prefill(ctx, slot, tmp, n, comp_lg, out_lg);
    free(tmp);
    return rc;
}
static int mb_mtp_prefill_embd(void *ctx, uint32_t slot, const float *embds, uint32_t n,
                               float *out_lg) {
    g_mm_mtp_embd_calls++;
    g_mm_mtp_embd_toks += n;
    return mb_prefill_embd(ctx, slot, embds, n, out_lg != NULL, out_lg);
}

static uint32_t g_slice_progress = 0;
static uint32_t g_slice_yields   = 0;
static uint32_t g_batch_pf_calls = 0;
static uint32_t g_batch_pf_max_b = 0;
static int mb_prefill_slice(void *ctx, uint32_t s, const int32_t *toks, uint32_t n,
                            bool compute_lg, bool with_mtp, double budget_ms,
                            float *out_lg) {
    (void)with_mtp;
    if (budget_ms > 0.0 && g_slice_progress < 2u) {
        g_slice_progress++;
        g_slice_yields++;
        return 1; /* yielded mid-layer-stack */
    }
    g_slice_progress = 0u;
    return mb_prefill(ctx, s, toks, n, compute_lg, out_lg);
}
static uint32_t g_batch_pf_max_toks = 0;
static int mb_prefill_batch_slice(void *ctx, const uint32_t *sids, const int32_t *toks_flat,
                                  const uint32_t *rcnt, uint32_t B, const uint8_t *comp_lg,
                                  const uint8_t *with_mtp, double budget_ms, float *out_lg) {
    (void)with_mtp; (void)budget_ms;
    g_batch_pf_calls++;
    if (B > g_batch_pf_max_b) g_batch_pf_max_b = B;
    uint32_t off = 0;
    for (uint32_t b = 0; b < B; b++) {
        if (mb_prefill(ctx, sids[b], toks_flat + off, rcnt[b],
                       comp_lg[b] != 0, comp_lg[b] ? (out_lg + (size_t)b * MOCK_VOCAB) : NULL) != 0) {
            return -1;
        }
        off += rcnt[b];
    }
    if (off > g_batch_pf_max_toks) g_batch_pf_max_toks = off;
    return 0;
}
static int mb_mtp_draft(void *ctx, uint32_t slot, int32_t id_last, uint32_t K, float temp,
                        float p_min, uint64_t *rng, int32_t *out_ids, float *out_p) {
    (void)temp; (void)p_min; (void)rng; (void)out_p;
    mock_be_t *m = (mock_be_t *)ctx;
    uint32_t h = hash_step(m->gdp_hash[slot], id_last);
    for (uint32_t k = 0; k < K; k++) {
        int32_t pred = (int32_t)(10u + (h % 40u));
        out_ids[k] = pred;
        h = hash_step(h, pred);
    }
    return (int)K;
}
static bool g_force_bad_draft = false;
static int mb_mtp_draft_toggle(void *ctx, uint32_t slot, int32_t id_last, uint32_t K, float temp,
                               float p_min, uint64_t *rng, int32_t *out_ids, float *out_p) {
    int nd = mb_mtp_draft(ctx, slot, id_last, K, temp, p_min, rng, out_ids, out_p);
    if (g_force_bad_draft) {
        for (int k = 0; k < nd; k++) out_ids[k] = 1; /* guaranteed mismatch (target in 10..49) */
    }
    return nd;
}
static int mb_mtp_verify(void *ctx, uint32_t slot, int32_t id_last, const int32_t *d, uint32_t nd, float *out_lg) {
    mock_be_t *m = (mock_be_t *)ctx;
    m->mtp_verify_pos0 = m->seq_pos[slot];
    m->mtp_verify_nd   = nd;
    uint32_t h = m->gdp_hash[slot];
    for (uint32_t i = 0; i <= nd; i++) {
        int32_t tok = (i == 0) ? id_last : d[i - 1];
        h = hash_step(h, tok);
        m->mtp_verify_hashes[i] = h;
        fill_det_logits(h, out_lg + (size_t)i * MOCK_VOCAB);
    }
    return 0;
}
static int mb_mtp_commit(void *ctx, uint32_t slot, uint32_t n_acc, const int32_t *d) {
    (void)d;
    mock_be_t *m = (mock_be_t *)ctx;
    m->gdp_hash[slot] = m->mtp_verify_hashes[n_acc];
    m->seq_pos[slot]  = m->mtp_verify_pos0 + n_acc + 1u;
    return mb_ensure_pages(m, slot, m->seq_pos[slot]);
}
static int mb_mtp_sync_after_batch(void *ctx, const uint32_t *sids, const int32_t *toks,
                                   const uint8_t *mask, uint32_t B) {
    (void)ctx; (void)sids; (void)toks; (void)mask; (void)B;
    return 0;
}
static int mb_mtp_draft_batch(void *ctx, const uint32_t *sids, const int32_t *id_last,
                              const uint32_t *k_req, const float *temp, float p_min,
                              uint64_t *rng, uint32_t B, int32_t *out_ids,
                              uint32_t *out_nd, uint8_t *out_step0,
                              float *out_probs, uint32_t *out_poff) {
    (void)temp; (void)p_min; (void)rng; (void)out_probs;
    mock_be_t *m = (mock_be_t *)ctx;
    uint32_t poff = 0;
    for (uint32_t b = 0; b < B; b++) {
        out_poff[b] = poff;
        poff += k_req[b];
        out_nd[b] = k_req[b];
        out_step0[b] = (k_req[b] > 0u) ? 1u : 0u;
        if (k_req[b] == 0u) continue;
        uint32_t h = hash_step(m->gdp_hash[sids[b]], id_last[b]);
        for (uint32_t k = 0; k < k_req[b]; k++) {
            int32_t pred = (int32_t)(10u + (h % 40u));
            /* On slot 1 when corrupt flag set, intentionally miss draft[0] to exercise rollback! */
            if (m->mtp_corrupt_draft && b == 1u && k == 0u) pred = 55;
            out_ids[(size_t)b * CHONK_MTP_MAX_K + k] = pred;
            h = hash_step(h, pred);
        }
    }
    return 0;
}
static int mb_mtp_verify_batch(void *ctx, const uint32_t *sids, const int32_t *id_last,
                               const int32_t *drafts, const uint32_t *nd, uint32_t B,
                               float *out_lg, uint32_t *out_roff) {
    mock_be_t *m = (mock_be_t *)ctx;
    if (B > m->max_batch_seen) m->max_batch_seen = B;
    uint32_t r = 0;
    for (uint32_t b = 0; b < B; b++) {
        uint32_t s = sids[b];
        out_roff[b] = r;
        m->mtp_b_pos0[b] = m->seq_pos[s];
        uint32_t h = m->gdp_hash[s];
        for (uint32_t j = 0; j <= nd[b]; j++) {
            int32_t tok = (j == 0u) ? id_last[b] : drafts[(size_t)b * CHONK_MTP_MAX_K + (j - 1u)];
            h = hash_step(h, tok);
            m->mtp_b_hashes[b][j] = h;
            fill_det_logits(h, out_lg + (size_t)(r + j) * MOCK_VOCAB);
        }
        r += nd[b] + 1u;
    }
    return 0;
}
static int mb_mtp_commit_batch(void *ctx, const uint32_t *sids, const int32_t *id_last,
                               const int32_t *drafts, const uint32_t *n_acc,
                               const uint8_t *did_step0, const uint8_t *sync_mask,
                               uint32_t B) {
    (void)id_last; (void)drafts; (void)did_step0; (void)sync_mask;
    mock_be_t *m = (mock_be_t *)ctx;
    for (uint32_t b = 0; b < B; b++) {
        uint32_t s = sids[b];
        m->gdp_hash[s] = m->mtp_b_hashes[b][n_acc[b]];
        m->seq_pos[s]  = m->mtp_b_pos0[b] + n_acc[b] + 1u;
        if (mb_ensure_pages(m, s, m->seq_pos[s]) != 0) return -1;
    }
    return 0;
}

static int mb_alloc_kv(void *ctx, uint32_t s, uint32_t np) {
    mock_be_t *m = (mock_be_t *)ctx;
    m->stream_alloc_kv_calls++;
    if (m->fail_alloc_kv_once) {
        m->fail_alloc_kv_once = false;
        return -1;
    }
    mb_reset(ctx, s);
    if (chonk_kv_pool_alloc_pages(m->kv_pool, np, m->ptab[s]) != CHONK_KV_OK) return -1;
    m->pages_alloc[s] = np;
    m->seq_pos[s] = np * CHONK_KV_PAGE_TOKENS;
    return 0;
}

static int mb_write_kv_pages(void *ctx, uint32_t s, uint32_t start_page,
                             uint32_t np, const void *kv_buf) {
    mock_be_t *m = (mock_be_t *)ctx;
    size_t pb = m->stream_kv_page_bytes ? m->stream_kv_page_bytes : MOCK_KV_BYTES;
    if (start_page + np > m->pages_alloc[s]) return -1;
    const uint8_t *src = (const uint8_t *)kv_buf;
    for (uint32_t p = 0; p < np; p++) {
        uint32_t idx = start_page + p;
        if (m->fail_write_kv_at_page >= 0 && (int32_t)idx == m->fail_write_kv_at_page) {
            return -1;
        }
        uint32_t val = 0;
        memcpy(&val, src, sizeof(uint32_t));
        /* Verify tail sentinel matches head value for large unaligned pages */
        if (pb >= 2u * sizeof(uint32_t)) {
            uint32_t tail = 0;
            memcpy(&tail, src + pb - sizeof(uint32_t), sizeof(uint32_t));
            if (tail != (val ^ 0xA5A55A5Au)) return -1;
        }
        m->kv_page_val[m->ptab[s][idx]] = val;
        src += pb;
        m->stream_kv_writes++;
    }
    return 0;
}

static int mb_export_kv_pages_stream(void *ctx, const uint32_t *ppages, uint32_t np, void *out) {
    mock_be_t *m = (mock_be_t *)ctx;
    size_t pb = m->stream_kv_page_bytes ? m->stream_kv_page_bytes : MOCK_KV_BYTES;
    uint8_t *dst = (uint8_t *)out;
    for (uint32_t p = 0; p < np; p++) {
        uint32_t val = m->kv_page_val[ppages[p]];
        uint32_t tail = val ^ 0xA5A55A5Au;
        memset(dst, 0, pb);
        memcpy(dst, &val, sizeof(uint32_t));
        if (pb >= 2u * sizeof(uint32_t)) {
            memcpy(dst + pb - sizeof(uint32_t), &tail, sizeof(uint32_t));
        }
        dst += pb;
    }
    g_lazy_kv_exports++;
    return 0;
}

static int mb_alloc_mtp_kv(void *ctx, uint32_t s, uint32_t np) {
    (void)s; (void)np;
    mock_be_t *m = (mock_be_t *)ctx;
    if (m->fail_alloc_mtp_kv) return -1;
    return 0;
}

static int mb_write_mtp_kv_pages(void *ctx, uint32_t s, uint32_t start_page,
                                 uint32_t np, const void *kv_buf) {
    (void)s; (void)start_page; (void)kv_buf;
    mock_be_t *m = (mock_be_t *)ctx;
    m->stream_mtp_writes += np;
    return 0;
}

static int mb_set_mtp_pending_h(void *ctx, uint32_t s, const float *ph) {
    (void)s;
    mock_be_t *m = (mock_be_t *)ctx;
    m->stream_set_ph_calls++;
    m->stream_last_ph[0] = ph[0];
    return 0;
}

static void init_mock(mock_be_t *m, chonk_sched_backend_t *be, uint32_t n_slots, bool has_mtp) {
    memset(m, 0, sizeof(*m));
    m->fail_decode_slot = -1;
    m->fail_write_kv_at_page = -1;
    chonk_kv_slab_callbacks_t cbs = { mock_slab_alloc, mock_slab_free, m };
    m->kv_pool = chonk_kv_pool_create(&cbs, 1u);
    chonk_kv_pool_set_max_slabs(m->kv_pool, 2u);
    m->n_slots = n_slots;
    m->has_mtp = has_mtp;
    for (uint32_t i = 0; i < n_slots; i++) m->gdp_hash[i] = 0x811C9DC5u;

    *be = (chonk_sched_backend_t){
        .ctx             = m,
        .vocab_size      = MOCK_VOCAB,
        .eos_token       = MOCK_EOS,
        .n_slots         = n_slots,
        .has_mtp         = has_mtp,
        .gdp_state_bytes = MOCK_GDP_BYTES,
        .kv_page_bytes   = MOCK_KV_BYTES,
        .kv_pool         = mb_kv_pool,
        .slot_reset      = mb_reset,
        .slot_seq_pos    = mb_seq_pos,
        .slot_prefill    = mb_prefill,
        .decode_batch    = mb_decode_batch,
        .export_gdp      = mb_export_gdp,
        .import_gdp      = mb_import_gdp,
        .get_pages       = mb_get_pages,
        .attach_pages    = mb_attach_pages,
        .export_kv       = mb_export_kv,
        .import_kv       = mb_import_kv,
        .mtp_prefill     = has_mtp ? mb_mtp_prefill : NULL,
        .mtp_draft       = has_mtp ? mb_mtp_draft : NULL,
        .mtp_verify      = has_mtp ? mb_mtp_verify : NULL,
        .mtp_commit           = has_mtp ? mb_mtp_commit : NULL,
        .mtp_sync_after_batch = has_mtp ? mb_mtp_sync_after_batch : NULL,
    };
}

typedef struct {
    int32_t               toks[256];
    uint32_t              n_toks;
    bool                  done;
    chonk_finish_reason_t reason;
    uint32_t              cache_read;
    chonk_cache_source_t  cache_src;
    uint32_t              done_step;
} rec_t;

static uint32_t g_step_counter = 0;

static void on_tok(uint64_t req_id, int32_t tok_id, bool is_done,
                   chonk_finish_reason_t reason, uint32_t prompt_tokens,
                   uint32_t cache_read_tokens, chonk_cache_source_t cache_src,
                   void *user) {
    (void)req_id; (void)prompt_tokens;
    rec_t *r = (rec_t *)user;
    if (tok_id >= 0 && r->n_toks < 256u) r->toks[r->n_toks++] = tok_id;
    r->cache_read = cache_read_tokens;
    r->cache_src  = cache_src;
    if (is_done) {
        r->done = true;
        r->reason = reason;
        r->done_step = g_step_counter;
    }
}

typedef struct {
    chonk_sched_t *sc;
    atomic_bool   *stop;
    atomic_uint   *submitted;
    atomic_uint   *cancelled;
    uint32_t       worker_id;
} s19_worker_ctx_t;

static void on_tok_s19(uint64_t req_id, int32_t tok_id, bool is_done,
                       chonk_finish_reason_t reason, uint32_t prompt_tokens,
                       uint32_t cache_read_tokens, chonk_cache_source_t cache_src,
                       void *user) {
    (void)req_id; (void)tok_id; (void)reason; (void)prompt_tokens;
    (void)cache_read_tokens; (void)cache_src;
    if (is_done && user) {
        atomic_fetch_add((atomic_uint *)user, 1u);
    }
}

static void *s19_worker_fn(void *arg) {
    s19_worker_ctx_t *w = (s19_worker_ctx_t *)arg;
    int32_t prompt[32];
    for (uint32_t i = 0; i < 32u; i++) prompt[i] = 5000 + (int32_t)(w->worker_id * 100u + i);
    uint32_t iter = 0;
    while (!atomic_load(w->stop)) {
        uint64_t rid = chonk_sched_reserve_id(w->sc);
        chonk_sched_req_t rq = {
            .req_id = rid,
            .prompt_tokens = prompt,
            .n_prompt = 32u,
            .max_tokens = 12u,
            .lane = (iter & 3u) == 0u ? CHONK_LANE_UTILITY : CHONK_LANE_MAIN,
            .sampler = chonk_sampler_params_default(),
            .on_token = on_tok_s19,
            .user = NULL,
        };
        rq.sampler.temp = 0.0f;
        uint64_t out_id = 0;
        if (chonk_sched_submit(w->sc, &rq, &out_id) == CHONK_SCHED_OK) {
            assert(out_id == rid);
            atomic_fetch_add(w->submitted, 1u);
            if ((iter & 1u) == 0u) {
                (void)chonk_sched_cancel(w->sc, rid);
                atomic_fetch_add(w->cancelled, 1u);
            }
        }
        chonk_sched_slot_info_t slots[CHONK_MAX_SLOTS];
        uint32_t ns = chonk_sched_get_slots(w->sc, slots, CHONK_MAX_SLOTS);
        (void)ns;
        chonk_sched_stats_t st;
        chonk_sched_get_stats(w->sc, &st);
        iter++;
        usleep(100);
    }
    return NULL;
}

typedef struct {
    rec_t    rec;
    uint32_t budget;
    bool     closed;
    int32_t  forced_tok;
} s21_ctx_t;

static bool s21_mask_fn(uint64_t req_id, uint8_t *mask, int32_t vocab, void *user) {
    (void)req_id;
    s21_ctx_t *c = (s21_ctx_t *)user;
    if (!c->closed && c->rec.n_toks >= c->budget && c->forced_tok < vocab) {
        memset(mask, 0, (size_t)vocab);
        mask[c->forced_tok] = 1u;
        return true;
    }
    return false;
}

static bool s21_mtp_allow_fn(uint64_t req_id, void *user) {
    (void)req_id;
    const s21_ctx_t *c = (const s21_ctx_t *)user;
    if (c->closed) return true;
    return c->rec.n_toks + 5u < c->budget;
}

static void s21_on_tok(uint64_t req_id, int32_t tok_id, bool is_done,
                       chonk_finish_reason_t reason, uint32_t prompt_tokens,
                       uint32_t cache_read_tokens, chonk_cache_source_t cache_source,
                       void *user) {
    s21_ctx_t *c = (s21_ctx_t *)user;
    if (tok_id == c->forced_tok) c->closed = true;
    on_tok(req_id, tok_id, is_done, reason, prompt_tokens, cache_read_tokens, cache_source, &c->rec);
}

int main(void) {
    int32_t prompt_a[512];
    for (int i = 0; i < 512; i++) prompt_a[i] = 100 + i;

    /* 1) 4-slot concurrent continuous batching + utility lane isolation. */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, false);
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .prefill_chunk_active = 128u, .prefill_chunk_idle = 256u,
            .max_queue_main = 8u, .max_queue_utility = 4u, .max_ram_ckpts = 4u,
            .utility_prefill_stride = 1u, .utility_decode_stride = 1u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        /* Saturate all 4 main slots + 2 queued main requests. */
        rec_t mrec[6] = {0};
        uint32_t mlens[6] = { 100, 150, 260, 400, 120, 120 };
        for (int i = 0; i < 6; i++) {
            chonk_sched_req_t rq = {
                .prompt_tokens = prompt_a, .n_prompt = mlens[i],
                .max_tokens = 12u, .lane = CHONK_LANE_MAIN,
                .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &mrec[i],
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
        }
        /* Submit a utility request while main lane is completely saturated! */
        rec_t urec = {0};
        chonk_sched_req_t urq = {
            .prompt_tokens = prompt_a, .n_prompt = 40u,
            .max_tokens = 5u, .lane = CHONK_LANE_UTILITY,
            .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &urec,
        };
        urq.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &urq, NULL) == CHONK_SCHED_OK);

        g_step_counter = 0;
        while (chonk_sched_step(sc) > 0) g_step_counter++;

        for (int i = 0; i < 6; i++) {
            assert(mrec[i].done && mrec[i].reason == CHONK_FINISH_LENGTH);
            assert(mrec[i].n_toks == 12u);
        }
        assert(urec.done && urec.reason == CHONK_FINISH_LENGTH && urec.n_toks == 5u);
        /* Utility completed BEFORE queued main requests 4 and 5! */
        assert(urec.done_step < mrec[4].done_step);
        assert(mb.max_batch_seen >= 4u);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        printf("  [PASS] S1+S2: 4-slot continuous batching (max_B=%u) + utility isolation\n",
               mb.max_batch_seen);
    }

    /* 2) L1 RAM CoW prefix sharing + image-page non-sharing + L2 SSD shelf reboot! */
    {
        char sdir[] = "/tmp/chonk_test_sched_shelf_XXXXXX";
        assert(mkdtemp(sdir) != NULL);
        chonk_shelf *shelf = chonk_shelf_open(sdir, 16u * 1024u * 1024u, 0xCAFEBABEULL, CHONK_SHELF_KV_Q8_0);
        assert(shelf != NULL);

        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, false);
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .max_ram_ckpts = 4u, .shelf = shelf,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        /* Run prompt A (192 tok) -> saves L1 checkpoint covering 192 tok (3 pages). */
        rec_t r1 = {0}, r2 = {0}, r3 = {0};
        chonk_sched_req_t rq1 = {
            .prompt_tokens = prompt_a, .n_prompt = 192u, .max_tokens = 8u,
            .sampler = chonk_sampler_params_default(), .on_token = on_tok, .user = &r1,
        };
        rq1.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq1, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r1.done && r1.cache_src == CHONK_CACHE_MISS);

        /* Run prompt B (210 tok sharing first 192 tok) -> L1 RAM hit (192 tok)! */
        chonk_sched_req_t rq2 = {
            .prompt_tokens = prompt_a, .n_prompt = 210u, .max_tokens = 8u,
            .sampler = chonk_sampler_params_default(), .on_token = on_tok, .user = &r2,
        };
        rq2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r2.done && r2.cache_src == CHONK_CACHE_L1_RAM && r2.cache_read == 192u);

        /* Run prompt C with image token at pos 70 -> stops before page 1 (shares only 64 tok?
         * Wait: ckpt is at page 3 (192), so page 0 has no ckpt -> miss, never shares image page!). */
        uint8_t img_mask[210] = {0};
        img_mask[70] = 1;
        chonk_sched_req_t rq3 = {
            .prompt_tokens = prompt_a, .n_prompt = 210u, .has_image_mask = img_mask,
            .max_tokens = 4u, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r3,
        };
        rq3.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq3, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r3.done && r3.cache_read <= 64u);

        /* Clean SIGTERM flush -> destroy scheduler -> fresh reboot scheduler -> L2 shelf hit! */
        uint32_t flushed = chonk_sched_flush_shelf(sc);
        assert(flushed >= 1u);
        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);

        mock_be_t mb2; chonk_sched_backend_t be2;
        init_mock(&mb2, &be2, 5u, false);
        chonk_sched_t *sc2 = chonk_sched_create_with_backend(&be2, &cfg);
        assert(sc2 != NULL);

        rec_t r_reboot = {0};
        chonk_sched_req_t rq_rb = {
            .prompt_tokens = prompt_a, .n_prompt = 210u, .max_tokens = 8u,
            .sampler = chonk_sampler_params_default(), .on_token = on_tok, .user = &r_reboot,
        };
        rq_rb.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc2, &rq_rb, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc2) > 0) {}
        assert(r_reboot.done && r_reboot.cache_src == CHONK_CACHE_L2_SHELF);
        assert(r_reboot.cache_read == 192u);
        assert(memcmp(r_reboot.toks, r2.toks, 8u * sizeof(int32_t)) == 0);

        chonk_sched_destroy(sc2);
        chonk_kv_pool_destroy(mb2.kv_pool);
        chonk_shelf_close(shelf);
        char rmcmd[256];
        snprintf(rmcmd, sizeof(rmcmd), "rm -rf %s", sdir);
        (void)system(rmcmd);
        printf("  [PASS] S3+S4: L1 CoW prefix (192 tok) + image-page rule + SIGTERM L2 SSD shelf reboot exact\n");
    }

    /* 3) Batch-adaptive MTP (B=1 on, B>=2 off) + Overload EBUSY + Cancellation. */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, true /* has_mtp */);
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .max_queue_main = 2u, .max_queue_utility = 1u,
            .enable_mtp = true, .mtp_k = 2u, .mtp_p_min = 0.4f,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        /* Solo B=1 with MTP enabled => runs MTP rounds! */
        rec_t r_mtp = {0};
        chonk_sched_req_t rqm = {
            .prompt_tokens = prompt_a, .n_prompt = 32u, .max_tokens = 15u,
            .sampler = chonk_sampler_params_default(), .on_token = on_tok, .user = &r_mtp,
        };
        rqm.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rqm, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        chonk_sched_stats_t st;
        chonk_sched_get_stats(sc, &st);
        assert(r_mtp.done && r_mtp.n_toks == 15u);
        assert(st.mtp_rounds > 0 && st.mtp_accepted > 0);

        /* Overload EBUSY when max_queue_main (2) exceeded + cancel clean teardown. */
        rec_t r_o[3] = {0};
        uint64_t ids[2] = {0};
        chonk_sched_req_t rqo = {
            .prompt_tokens = prompt_a, .n_prompt = 16u, .max_tokens = 10u,
            .sampler = chonk_sampler_params_default(), .on_token = on_tok, .user = &r_o[0],
        };
        assert(chonk_sched_submit(sc, &rqo, &ids[0]) == CHONK_SCHED_OK);
        rqo.user = &r_o[1];
        assert(chonk_sched_submit(sc, &rqo, &ids[1]) == CHONK_SCHED_OK);
        rqo.user = &r_o[2];
        assert(chonk_sched_submit(sc, &rqo, NULL) == CHONK_SCHED_EBUSY);

        assert(chonk_sched_cancel(sc, ids[0]) == CHONK_SCHED_OK);
        assert(chonk_sched_cancel(sc, ids[1]) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r_o[0].done && r_o[0].reason == CHONK_FINISH_CANCELLED);
        assert(r_o[1].done && r_o[1].reason == CHONK_FINISH_CANCELLED);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        printf("  [PASS] S5+S6: batch-adaptive MTP (rounds=%llu acc=%llu) + EBUSY + cancel\n",
               (unsigned long long)st.mtp_rounds, (unsigned long long)st.mtp_accepted);
    }

    /* S7: Layer-preemptible prefill interleaves with active decode & cleans up on cancel. */
    {
        mock_be_t mb;
        chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, false);
        be.slot_prefill_slice = mb_prefill_slice;
        g_slice_progress = 0u;
        g_slice_yields   = 0u;
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .prefill_chunk_active = 16u, .prefill_chunk_idle = 128u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        int32_t p_short[16], p_long[128];
        for (uint32_t i = 0; i < 16u; i++) p_short[i] = 100 + (int32_t)i;
        for (uint32_t i = 0; i < 128u; i++) p_long[i] = 200 + (int32_t)i;
        rec_t r_dec = {0}, r_pf = {0};
        chonk_sched_req_t rq_dec = {
            .prompt_tokens = p_short, .n_prompt = 16u, .max_tokens = 12u,
            .sampler = chonk_sampler_params_default(), .on_token = on_tok, .user = &r_dec,
        };
        rq_dec.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq_dec, NULL) == CHONK_SCHED_OK);
        /* Step once so r_dec enters decode phase. */
        assert(chonk_sched_step(sc) > 0);
        assert(r_dec.n_toks == 1u);

        /* Submit long prefill while r_dec is decoding; verify yield + decode interleave! */
        chonk_sched_req_t rq_pf = {
            .prompt_tokens = p_long, .n_prompt = 128u, .max_tokens = 6u,
            .sampler = chonk_sampler_params_default(), .on_token = on_tok, .user = &r_pf,
        };
        rq_pf.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq_pf, NULL) == CHONK_SCHED_OK);
        uint32_t dec_toks_before_pf_first = 0;
        while (chonk_sched_step(sc) > 0) {
            if (r_pf.n_toks == 0u) dec_toks_before_pf_first = r_dec.n_toks;
        }
        assert(g_slice_yields >= 2u);
        assert(dec_toks_before_pf_first >= 3u); /* decode kept advancing during yielded prefill! */
        assert(r_dec.done && r_dec.n_toks == 12u);
        assert(r_pf.done && r_pf.n_toks == 6u);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        printf("  [PASS] S7: layer-preemptible prefill (%u yields, %u decode toks interleaved)\n",
               g_slice_yields, dec_toks_before_pf_first);
    }

    /* S8: Ragged batched multi-slot MTP (B=4 main + utility piggyback + partial rollback)
     *     produces 100% token-for-token identical output to non-MTP decode_batch! */
    {
        int32_t p_m[4][32], p_u[24];
        for (uint32_t s = 0; s < 4u; s++) {
            for (uint32_t i = 0; i < 32u; i++) p_m[s][i] = (int32_t)(300 + s * 50 + i);
        }
        for (uint32_t i = 0; i < 24u; i++) p_u[i] = 700 + (int32_t)i;

        rec_t ref_m[4] = {0}, ref_u = {0};
        rec_t mtp_m[4] = {0}, mtp_u = {0};

        /* Reference run without MTP */
        mock_be_t mb_ref; chonk_sched_backend_t be_ref;
        init_mock(&mb_ref, &be_ref, 5u, false);
        chonk_sched_cfg_t cfg_ref = {
            .n_main_slots = 4u, .enable_utility_lane = true, .enable_mtp = false,
            .utility_prefill_stride = 1u, .utility_decode_stride = 1u,
        };
        chonk_sched_t *sc_ref = chonk_sched_create_with_backend(&be_ref, &cfg_ref);
        assert(sc_ref != NULL);
        for (uint32_t s = 0; s < 4u; s++) {
            chonk_sched_req_t rq = {
                .prompt_tokens = p_m[s], .n_prompt = 32u, .max_tokens = 20u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &ref_m[s],
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc_ref, &rq, NULL) == CHONK_SCHED_OK);
        }
        {
            chonk_sched_req_t rqu = {
                .prompt_tokens = p_u, .n_prompt = 24u, .max_tokens = 14u,
                .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &ref_u,
            };
            rqu.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc_ref, &rqu, NULL) == CHONK_SCHED_OK);
        }
        while (chonk_sched_step(sc_ref) > 0) {}
        chonk_sched_destroy(sc_ref);
        chonk_kv_pool_destroy(mb_ref.kv_pool);

        /* Batched MTP run with deliberate partial draft rejection on slot 1 */
        mock_be_t mb_m; chonk_sched_backend_t be_m;
        init_mock(&mb_m, &be_m, 5u, true);
        be_m.mtp_draft_batch  = mb_mtp_draft_batch;
        be_m.mtp_verify_batch = mb_mtp_verify_batch;
        be_m.mtp_commit_batch = mb_mtp_commit_batch;
        mb_m.mtp_corrupt_draft = true;
        chonk_sched_cfg_t cfg_m = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .enable_mtp = true, .mtp_k = 2u, .mtp_p_min = 0.4f,
            .utility_prefill_stride = 1u, .utility_decode_stride = 1u,
        };
        chonk_sched_t *sc_m = chonk_sched_create_with_backend(&be_m, &cfg_m);
        assert(sc_m != NULL);
        for (uint32_t s = 0; s < 4u; s++) {
            chonk_sched_req_t rq = {
                .prompt_tokens = p_m[s], .n_prompt = 32u, .max_tokens = 20u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &mtp_m[s],
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc_m, &rq, NULL) == CHONK_SCHED_OK);
        }
        {
            chonk_sched_req_t rqu = {
                .prompt_tokens = p_u, .n_prompt = 24u, .max_tokens = 14u,
                .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &mtp_u,
            };
            rqu.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc_m, &rqu, NULL) == CHONK_SCHED_OK);
        }
        while (chonk_sched_step(sc_m) > 0) {}
        chonk_sched_stats_t stm;
        chonk_sched_get_stats(sc_m, &stm);
        assert(stm.mtp_rounds > 0 && stm.mtp_accepted > 0);
        assert(mb_m.max_batch_seen == 5u);
        for (uint32_t s = 0; s < 4u; s++) {
            assert(mtp_m[s].done && mtp_m[s].n_toks == ref_m[s].n_toks);
            assert(memcmp(mtp_m[s].toks, ref_m[s].toks, ref_m[s].n_toks * sizeof(int32_t)) == 0);
        }
        assert(mtp_u.done && mtp_u.n_toks == ref_u.n_toks);
        assert(memcmp(mtp_u.toks, ref_u.toks, ref_u.n_toks * sizeof(int32_t)) == 0);

        chonk_sched_destroy(sc_m);
        chonk_kv_pool_destroy(mb_m.kv_pool);
        printf("  [PASS] S8: batched multi-slot MTP B=5 (4 main + 1 util, partial rollback exact; rounds=%llu acc=%llu/%llu)\n",
               (unsigned long long)stm.mtp_rounds, (unsigned long long)stm.mtp_accepted,
               (unsigned long long)stm.mtp_drafted);
    }

    /* S9: Ragged multi-slot concurrent prefill batching (4 slots, mixed lengths > cap)
     *     matches solo single-slot prefill + decode token-for-token! */
    {
        int32_t p[4][200];
        uint32_t plens[4] = { 140u, 155u, 170u, 196u };
        for (uint32_t s = 0; s < 4u; s++) {
            for (uint32_t i = 0; i < plens[s]; i++) p[s][i] = (int32_t)(800 + s * 250 + i);
        }
        rec_t ref_r[4] = {0}, bat_r[4] = {0};

        /* Solo single-slot prefill reference */
        mock_be_t mb_ref; chonk_sched_backend_t be_ref;
        init_mock(&mb_ref, &be_ref, 5u, false);
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .prefill_chunk_active = 128u, .prefill_chunk_idle = 256u,
            .enable_mtp = false,
        };
        chonk_sched_t *sc_ref = chonk_sched_create_with_backend(&be_ref, &cfg);
        assert(sc_ref != NULL);
        for (uint32_t s = 0; s < 4u; s++) {
            chonk_sched_req_t rq = {
                .prompt_tokens = p[s], .n_prompt = plens[s], .max_tokens = 12u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &ref_r[s],
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc_ref, &rq, NULL) == CHONK_SCHED_OK);
        }
        while (chonk_sched_step(sc_ref) > 0) {}
        chonk_sched_destroy(sc_ref);
        chonk_kv_pool_destroy(mb_ref.kv_pool);

        /* Ragged concurrent prefill batching */
        mock_be_t mb_b; chonk_sched_backend_t be_b;
        init_mock(&mb_b, &be_b, 5u, false);
        be_b.prefill_batch_slice = mb_prefill_batch_slice;
        g_batch_pf_calls = 0;
        g_batch_pf_max_b = 0;
        chonk_sched_t *sc_b = chonk_sched_create_with_backend(&be_b, &cfg);
        assert(sc_b != NULL);
        for (uint32_t s = 0; s < 4u; s++) {
            chonk_sched_req_t rq = {
                .prompt_tokens = p[s], .n_prompt = plens[s], .max_tokens = 12u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &bat_r[s],
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc_b, &rq, NULL) == CHONK_SCHED_OK);
        }
        while (chonk_sched_step(sc_b) > 0) {}
        assert(g_batch_pf_calls >= 2u && g_batch_pf_max_b == 4u);
        for (uint32_t s = 0; s < 4u; s++) {
            assert(bat_r[s].done && bat_r[s].n_toks == ref_r[s].n_toks);
            assert(memcmp(bat_r[s].toks, ref_r[s].toks, ref_r[s].n_toks * sizeof(int32_t)) == 0);
        }
        chonk_sched_destroy(sc_b);
        chonk_kv_pool_destroy(mb_b.kv_pool);
        printf("  [PASS] S9: ragged concurrent prefill batching (calls=%u max_B=%u, 4-slot exact)\n",
               g_batch_pf_calls, g_batch_pf_max_b);
    }

    /* ---- S10: Per-request MTP EMA isolation & cooldown recovery ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, true);
        be.mtp_draft = mb_mtp_draft_toggle;
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .prefill_chunk_active = 128u, .prefill_chunk_idle = 256u,
            .enable_mtp = true, .mtp_k = 2u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        int32_t p1[16]; for (int i = 0; i < 16; i++) p1[i] = 100 + i;
        int32_t p2[16]; for (int i = 0; i < 16; i++) p2[i] = 200 + i;

        /* Request 1: 100% rejected drafts for 25 tokens -> pauses after EMA < 0.30,
         * skips 12 steps, then re-probes at least once! */
        g_force_bad_draft = true;
        rec_t r1 = {0};
        chonk_sched_req_t rq1 = {
            .prompt_tokens = p1, .n_prompt = 16u, .max_tokens = 25u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r1,
        };
        rq1.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq1, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r1.done && r1.n_toks == 25u);
        chonk_sched_stats_t st1;
        chonk_sched_get_stats(sc, &st1);
        /* Must have paused (decode_batches >= 12) AND re-probed (mtp_rounds >= 7) */
        assert(st1.mtp_accept_ema < 0.30);
        assert(st1.decode_batches >= 12u);
        assert(st1.mtp_rounds >= 7u);

        /* Request 2: 100% matching drafts -> MUST get full MTP immediately despite
         * global EMA < 0.30 from Request 1! */
        g_force_bad_draft = false;
        rec_t r2 = {0};
        chonk_sched_req_t rq2 = {
            .prompt_tokens = p2, .n_prompt = 16u, .max_tokens = 15u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r2,
        };
        rq2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r2.done && r2.n_toks == 15u);
        chonk_sched_stats_t st2;
        chonk_sched_get_stats(sc, &st2);
        assert(st2.mtp_rounds > st1.mtp_rounds);
        assert(st2.mtp_accepted >= st1.mtp_accepted + 8u);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        printf("  [PASS] S10: per-request MTP EMA isolation + cooldown recovery (r1_skips=%llu r2_acc=+%llu)\n",
               (unsigned long long)st1.decode_batches,
               (unsigned long long)(st2.mtp_accepted - st1.mtp_accepted));
    }

    /* ---- S11: Utility lane skips 64-tok checkpoint split & never evicts MAIN L1 ckpts ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, false);
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .prefill_chunk_active = 128u, .prefill_chunk_idle = 256u,
            .max_ram_ckpts = 1u, /* tiny cap: a utility ckpt would evict MAIN! */
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        /* 1) Run MAIN prompt (128 tok) -> populates the single L1 RAM checkpoint slot. */
        rec_t rm1 = {0}, ru = {0}, rm2 = {0};
        chonk_sched_req_t rq_m1 = {
            .prompt_tokens = prompt_a, .n_prompt = 128u, .max_tokens = 4u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rm1,
        };
        rq_m1.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq_m1, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(rm1.done);

        /* 2) Run UTILITY prompt (90 tok > 64) -> must complete in ONE prefill chunk
         *    (no 64+26 checkpoint split) and must NOT evict MAIN's L1 checkpoint! */
        int32_t util_p[90];
        for (int i = 0; i < 90; i++) util_p[i] = 900 + i;
        chonk_sched_stats_t st_before;
        chonk_sched_get_stats(sc, &st_before);
        chonk_sched_req_t rq_u = {
            .prompt_tokens = util_p, .n_prompt = 90u, .max_tokens = 4u,
            .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &ru,
        };
        rq_u.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq_u, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(ru.done && ru.n_toks == 4u);
        chonk_sched_stats_t st_after;
        chonk_sched_get_stats(sc, &st_after);
        assert(st_after.prefill_chunks == st_before.prefill_chunks + 1u);

        /* 3) Follow-up MAIN prompt sharing 128 tok MUST still hit L1 RAM cache! */
        chonk_sched_req_t rq_m2 = {
            .prompt_tokens = prompt_a, .n_prompt = 140u, .max_tokens = 4u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rm2,
        };
        rq_m2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq_m2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(rm2.done && rm2.cache_src == CHONK_CACHE_L1_RAM && rm2.cache_read == 128u);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        printf("  [PASS] S11: utility lane 1-pass prefill (no 64-tok split) + MAIN L1 ckpt preserved\n");
    }

    /* ---- S12: No mid-prefill checkpoint thrash + lazy KV export + L2 MTP persistence ---- */
    {
        char s12_dir[128];
        snprintf(s12_dir, sizeof(s12_dir), "/tmp/chonk_test_s12_%d", (int)getpid());
        char rmcmd[160];
        snprintf(rmcmd, sizeof(rmcmd), "rm -rf %s", s12_dir);
        (void)system(rmcmd);
        chonk_shelf *sh = chonk_shelf_open(s12_dir, 64u * 1024u * 1024u, 0xCAFEBABEULL, CHONK_SHELF_KV_Q8_0);
        assert(sh != NULL);

        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, true);
        be.mtp_h_dim           = 1u;
        be.mtp_kv_page_bytes   = 16u;
        be.mtp_kv_pool         = mb_kv_pool;
        be.get_mtp_ckpt        = mb_get_mtp_ckpt;
        be.export_kv_pages     = mb_export_kv_pages;
        be.export_mtp_kv_pages = mb_export_mtp_kv_pages;
        be.import_mtp_ckpt     = mb_import_mtp_ckpt;

        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .prefill_chunk_active = 128u, .prefill_chunk_idle = 128u,
            .max_ram_ckpts = 2u, .enable_mtp = true, .mtp_k = 2u,
            .shelf = sh,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        g_lazy_kv_exports = 0; g_mtp_shelf_exports = 0; g_mtp_shelf_imports = 0;

        /* 1) Run peer session A (140 tok -> 1 L1 ckpt at 128). */
        rec_t ra = {0}, rb = {0}, ra2 = {0};
        chonk_sched_req_t rq_a = {
            .prompt_tokens = prompt_a, .n_prompt = 140u, .max_tokens = 4u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &ra,
        };
        rq_a.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq_a, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(ra.done);

        /* 2) Run 400-tok multi-chunk session B (4 chunks of 128): must save ONLY 1 ckpt
         *    at 384 (NOT 3 mid-prefill ckpts!) -> 0 shelf spills and peer A stays in L1! */
        int32_t long_b[420];
        for (int i = 0; i < 420; i++) long_b[i] = 5000 + i;
        chonk_sched_req_t rq_b = {
            .prompt_tokens = long_b, .n_prompt = 400u, .max_tokens = 4u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rb,
        };
        rq_b.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq_b, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(rb.done);
        chonk_sched_stats_t st1;
        chonk_sched_get_stats(sc, &st1);
        assert(st1.shelf_spills == 0u);
        assert(g_lazy_kv_exports == 0u); /* zero eager KV copies during L1 save! */

        /* Peer A MUST still hit L1 RAM (not evicted by B's multi-chunk prefill!). */
        chonk_sched_req_t rq_a2 = {
            .prompt_tokens = prompt_a, .n_prompt = 150u, .max_tokens = 4u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &ra2,
        };
        rq_a2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq_a2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(ra2.done && ra2.cache_src == CHONK_CACHE_L1_RAM && ra2.cache_read == 128u);

        /* 3) Clean SIGTERM shelf flush spills lazy KV + Layer-40 MTP blob to L2 shelf. */
        uint32_t spilled = chonk_sched_flush_shelf(sc);
        assert(spilled >= 2u && g_lazy_kv_exports >= 2u && g_mtp_shelf_exports >= 2u);
        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);

        /* 4) Reboot fresh scheduler -> follow-up on B hits L2 shelf AND keeps MTP active! */
        mock_be_t mb2; chonk_sched_backend_t be2;
        init_mock(&mb2, &be2, 5u, true);
        be2.mtp_h_dim           = 1u;
        be2.mtp_kv_page_bytes   = 16u;
        be2.mtp_kv_pool         = mb_kv_pool;
        be2.get_mtp_ckpt        = mb_get_mtp_ckpt;
        be2.export_kv_pages     = mb_export_kv_pages;
        be2.export_mtp_kv_pages = mb_export_mtp_kv_pages;
        be2.import_mtp_ckpt     = mb_import_mtp_ckpt;
        chonk_sched_t *sc2 = chonk_sched_create_with_backend(&be2, &cfg);
        assert(sc2 != NULL);
        rec_t rb2 = {0};
        chonk_sched_req_t rq_b2 = {
            .prompt_tokens = long_b, .n_prompt = 420u, .max_tokens = 8u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rb2,
        };
        rq_b2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc2, &rq_b2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc2) > 0) {}
        chonk_sched_stats_t st2;
        chonk_sched_get_stats(sc2, &st2);
        assert(rb2.done && rb2.cache_src == CHONK_CACHE_L2_SHELF && rb2.cache_read == 384u);
        assert(g_mtp_shelf_imports == 1u);
        assert(st2.mtp_rounds > 0u && st2.mtp_accepted > 0u);

        chonk_sched_destroy(sc2);
        chonk_kv_pool_destroy(mb2.kv_pool);
        chonk_shelf_close(sh);
        (void)system(rmcmd);
        printf("  [PASS] S12: 0 mid-prefill ckpt thrash + lazy KV spill + L2 shelf MTP persistence (rounds=%llu acc=%llu)\n",
               (unsigned long long)st2.mtp_rounds, (unsigned long long)st2.mtp_accepted);
    }

    /* ---- S13: End-of-decode 64-tok boundary cache + async L2 spill + legacy mtp=0 prune ---- */
    {
        char s13_dir[128];
        snprintf(s13_dir, sizeof(s13_dir), "/tmp/chonk_test_s13_%d", (int)getpid());
        char rmcmd[160];
        snprintf(rmcmd, sizeof(rmcmd), "rm -rf %s", s13_dir);
        (void)system(rmcmd);
        chonk_shelf *sh = chonk_shelf_open(s13_dir, 64u * 1024u * 1024u, 0x12345678ULL, CHONK_SHELF_KV_Q8_0);
        assert(sh != NULL);

        /* Pre-seed one legacy mtp_bytes==0 entry and one valid mtp_bytes>0 entry. */
        int32_t leg_toks[128], good_toks[128];
        for (int i = 0; i < 128; i++) { leg_toks[i] = 9000 + i; good_toks[i] = 9500 + i; }
        uint8_t dummy_gdp[MOCK_GDP_BYTES] = {0};
        uint8_t dummy_kv[2 * MOCK_KV_BYTES] = {0};
        uint8_t dummy_mtp[64] = {0};
        assert(chonk_shelf_put(sh, leg_toks, 128u, dummy_gdp, sizeof(dummy_gdp),
                               dummy_kv, sizeof(dummy_kv), NULL, 0u) == CHONK_SHELF_OK);
        assert(chonk_shelf_put(sh, good_toks, 128u, dummy_gdp, sizeof(dummy_gdp),
                               dummy_kv, sizeof(dummy_kv), dummy_mtp, sizeof(dummy_mtp)) == CHONK_SHELF_OK);

        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, true);
        be.mtp_h_dim           = 1u;
        be.mtp_kv_page_bytes   = 16u;
        be.mtp_kv_pool         = mb_kv_pool;
        be.get_mtp_ckpt        = mb_get_mtp_ckpt;
        be.attach_mtp_ckpt     = mb_attach_mtp_ckpt;
        be.export_kv_pages     = mb_export_kv_pages;
        be.export_mtp_kv_pages = mb_export_mtp_kv_pages;
        be.import_mtp_ckpt     = mb_import_mtp_ckpt;

        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .prefill_chunk_active = 256u, .prefill_chunk_idle = 256u,
            .max_ram_ckpts = 2u, .enable_mtp = true, .mtp_k = 2u,
            .shelf = sh,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        /* Verify Fix #3: legacy mtp=0 entry was pruned on startup, mtp>0 entry kept! */
        assert(chonk_shelf_peek(sh, leg_toks, 128u, NULL, NULL, NULL) == CHONK_SHELF_MISS);
        assert(chonk_shelf_peek(sh, good_toks, 128u, NULL, NULL, NULL) == CHONK_SHELF_OK);

        /* Verify Fix #1 + in-place L1 dedup: Turn 1 prompt=140 + gen=150 -> ends
         * mid-page at 290 (290%64==34!=0). Prefill saves 128, then finish_slot()
         * replaces 128 in-place with 256 (0 spills, occupies only 1 L1 slot!).
         * Turn 2 follow-up MUST hit 256 tokens in L1 RAM (NOT 128!) AND keep MTP active! */
        int32_t turn1_p[140];
        for (int i = 0; i < 140; i++) turn1_p[i] = 7000 + i;
        rec_t r1 = {0};
        chonk_sched_req_t rq1 = {
            .prompt_tokens = turn1_p, .n_prompt = 140u, .max_tokens = 150u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r1,
        };
        rq1.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq1, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r1.done && r1.n_toks == 150u);
        chonk_sched_stats_t st_t1;
        chonk_sched_get_stats(sc, &st_t1);
        assert(st_t1.shelf_spills == 0u);

        int32_t turn2_p[310];
        memcpy(turn2_p, turn1_p, sizeof(turn1_p));
        memcpy(turn2_p + 140, r1.toks, 150u * sizeof(int32_t));
        for (int i = 0; i < 20; i++) turn2_p[290 + i] = 8000 + i;

        chonk_sched_stats_t st_pre, st_post;
        chonk_sched_get_stats(sc, &st_pre);
        rec_t r2 = {0};
        chonk_sched_req_t rq2 = {
            .prompt_tokens = turn2_p, .n_prompt = 310u, .max_tokens = 12u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r2,
        };
        rq2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        chonk_sched_get_stats(sc, &st_post);
        assert(r2.done && r2.cache_src == CHONK_CACHE_L1_RAM && r2.cache_read == 256u);
        assert(st_post.shelf_spills == 0u); /* Turn 1 (1 slot) + Turn 2 (1 slot) fit in max_ram_ckpts=2 with 0 spills! */
        assert(st_post.mtp_rounds > st_pre.mtp_rounds && st_post.mtp_accepted > st_pre.mtp_accepted);

        /* Verify Fix #2: Evict turn1/turn2 L1 entries via async L2 spill, then resume turn1 from L2! */
        int32_t evict_a[140], evict_b[140];
        for (int i = 0; i < 140; i++) { evict_a[i] = 11000 + i; evict_b[i] = 12000 + i; }
        rec_t re1 = {0}, re2 = {0}, r3 = {0};
        chonk_sched_req_t rqe1 = {
            .prompt_tokens = evict_a, .n_prompt = 140u, .max_tokens = 4u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &re1,
        };
        chonk_sched_req_t rqe2 = {
            .prompt_tokens = evict_b, .n_prompt = 140u, .max_tokens = 4u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &re2,
        };
        rqe1.sampler.temp = 0.0f; rqe2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rqe1, NULL) == CHONK_SCHED_OK);
        assert(chonk_sched_submit(sc, &rqe2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(re1.done && re2.done);

        /* Follow-up Turn 3 (continuation past Turn 2's 320-tok boundary) must hit L2 shelf! */
        int32_t turn3_p[330];
        memcpy(turn3_p, turn2_p, sizeof(turn2_p));
        memcpy(turn3_p + 310, r2.toks, 12u * sizeof(int32_t));
        for (int i = 0; i < 8; i++) turn3_p[322 + i] = 8500 + i;
        chonk_sched_req_t rq3 = {
            .prompt_tokens = turn3_p, .n_prompt = 330u, .max_tokens = 8u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r3,
        };
        rq3.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq3, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        chonk_sched_stats_t st_end;
        chonk_sched_get_stats(sc, &st_end);
        assert(r3.done && r3.cache_src == CHONK_CACHE_L2_SHELF && r3.cache_read >= 256u);
        assert(st_end.shelf_spills >= 1u);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        chonk_shelf_close(sh);
        (void)system(rmcmd);
        printf("  [PASS] S13: end-of-decode 64-tok cache (256/310 L1+MTP) + async L2 spill (spills=%llu) + mtp=0 prune\n",
               (unsigned long long)st_end.shelf_spills);
    }

    /* ---- S14: Multimodal MTP prefill_embd + content-hashed L1/L2 prefix cache past image ---- */
    {
        char s14_dir[128];
        snprintf(s14_dir, sizeof(s14_dir), "/tmp/chonk_test_s14_%d", (int)getpid());
        char rmcmd[160];
        snprintf(rmcmd, sizeof(rmcmd), "rm -rf %s", s14_dir);
        (void)system(rmcmd);
        chonk_shelf *sh = chonk_shelf_open(s14_dir, 64u * 1024u * 1024u, 0x51400001ULL, CHONK_SHELF_KV_Q8_0);
        assert(sh != NULL);

        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 5u, true);
        be.mtp_h_dim             = 1u;
        be.mtp_kv_page_bytes     = 16u;
        be.mtp_kv_pool           = mb_kv_pool;
        be.get_mtp_ckpt          = mb_get_mtp_ckpt;
        be.attach_mtp_ckpt       = mb_attach_mtp_ckpt;
        be.export_kv_pages       = mb_export_kv_pages;
        be.export_mtp_kv_pages   = mb_export_mtp_kv_pages;
        be.import_mtp_ckpt       = mb_import_mtp_ckpt;
        be.slot_prefill_embd     = mb_prefill_embd;
        be.slot_mtp_prefill_embd = mb_mtp_prefill_embd;
        g_mm_mtp_embd_calls      = 0u;
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u, .enable_utility_lane = true,
            .prefill_chunk_active = 256u, .prefill_chunk_idle = 256u,
            .max_ram_ckpts = 4u, .enable_mtp = true, .mtp_k = 2u,
            .shelf = sh,
        };
        /* Test content-hashed negative synthetic image token IDs (has_image_mask == NULL):
         * Image A at [40..79] (40 tokens) with unique negative IDs -1000..-1039;
         * Image B at [40..79] with different negative IDs -2000..-2039.
         * Turn 1 (Image A, 160 tok): saves L1 ckpt at 128 -> Turn 2 (same Image A, 180 tok)
         * hits 128 in L1 (past image!) with MTP active; Turn 3 (Image B, 180 tok) MUST NOT collide!
         * Then flush to L2 SSD shelf, reboot into a fresh scheduler, and verify Turn 4
         * (Image A) restores from L2 past the image with MTP while Turn 5 (Image B) misses. */
        int32_t mm_a[180], mm_b[180];
        for (int i = 0; i < 180; i++) { mm_a[i] = 3000 + i; mm_b[i] = 3000 + i; }
        for (int t = 0; t < 40; t++) { mm_a[40 + t] = -1000 - t; mm_b[40 + t] = -2000 - t; }

        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);
        float dummy_embd[40 * 4] = {0};
        chonk_sched_image_span_t sp_a = { .pos = 40u, .n_tokens = 40u, .dim = 4u, .embds = dummy_embd };
        rec_t r1 = {0}, r2 = {0}, r3 = {0};
        chonk_sched_req_t q1 = {
            .prompt_tokens = mm_a, .n_prompt = 160u, .max_tokens = 8u,
            .image_spans = &sp_a, .n_image_spans = 1u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r1,
        };
        q1.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &q1, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r1.done);

        /* Turn 2 (same Image A): MUST hit L1 past the image (128 tok) + MTP active! */
        chonk_sched_stats_t st0, st1;
        chonk_sched_get_stats(sc, &st0);
        chonk_sched_req_t q2 = {
            .prompt_tokens = mm_a, .n_prompt = 180u, .max_tokens = 8u,
            .image_spans = &sp_a, .n_image_spans = 1u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r2,
        };
        q2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &q2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        chonk_sched_get_stats(sc, &st1);
        assert(r2.done && r2.cache_src == CHONK_CACHE_L1_RAM && r2.cache_read == 128u);
        assert(g_mm_mtp_embd_calls == 1u); /* Turn 1 ran MTP embd; Turn 2 skipped image completely! */
        assert(st1.mtp_rounds > st0.mtp_rounds && st1.mtp_accepted > st0.mtp_accepted);

        /* Flush Image A's checkpoint to L2 shelf before Turn 3 (Image B) runs so
         * L2 only holds Image A when we verify cross-image zero-collision on reboot. */
        uint32_t flushed = chonk_sched_flush_shelf(sc);
        assert(flushed >= 1u);

        /* Turn 3 (different Image B): MUST NOT collide with Image A's cached pages! */
        chonk_sched_req_t q3 = {
            .prompt_tokens = mm_b, .n_prompt = 180u, .max_tokens = 4u,
            .image_spans = &sp_a, .n_image_spans = 1u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r3,
        };
        q3.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &q3, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r3.done && r3.cache_read == 0u); /* page 0 [0..63] contains image B -> zero false hit! */

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);

        /* Reboot into a fresh scheduler (empty L1 RAM) on the same L2 shelf. */
        mock_be_t mb2; chonk_sched_backend_t be2;
        init_mock(&mb2, &be2, 5u, true);
        be2.mtp_h_dim             = 1u;
        be2.mtp_kv_page_bytes     = 16u;
        be2.mtp_kv_pool           = mb_kv_pool;
        be2.get_mtp_ckpt          = mb_get_mtp_ckpt;
        be2.attach_mtp_ckpt       = mb_attach_mtp_ckpt;
        be2.export_kv_pages       = mb_export_kv_pages;
        be2.export_mtp_kv_pages   = mb_export_mtp_kv_pages;
        be2.import_mtp_ckpt       = mb_import_mtp_ckpt;
        be2.slot_prefill_embd     = mb_prefill_embd;
        be2.slot_mtp_prefill_embd = mb_mtp_prefill_embd;
        g_mm_mtp_embd_calls       = 0u;
        chonk_sched_t *sc2 = chonk_sched_create_with_backend(&be2, &cfg);
        assert(sc2 != NULL);

        /* Turn 4 (Image A after reboot): MUST restore from L2 shelf past image with MTP! */
        rec_t r4 = {0}, r5 = {0};
        chonk_sched_req_t q4 = {
            .prompt_tokens = mm_a, .n_prompt = 180u, .max_tokens = 8u,
            .image_spans = &sp_a, .n_image_spans = 1u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r4,
        };
        q4.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc2, &q4, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc2) > 0) {}
        chonk_sched_stats_t st2;
        chonk_sched_get_stats(sc2, &st2);
        assert(r4.done && r4.cache_src == CHONK_CACHE_L2_SHELF && r4.cache_read >= 128u);
        assert(g_mm_mtp_embd_calls == 0u); /* L2 restore skipped image prefill completely! */
        assert(st2.mtp_rounds > 0u && st2.mtp_accepted > 0u);

        /* Turn 5 (Image B after reboot): MUST miss L2 shelf (zero cross-image collision). */
        chonk_sched_req_t q5 = {
            .prompt_tokens = mm_b, .n_prompt = 180u, .max_tokens = 4u,
            .image_spans = &sp_a, .n_image_spans = 1u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r5,
        };
        q5.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc2, &q5, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc2) > 0) {}
        assert(r5.done && r5.cache_src == CHONK_CACHE_MISS && r5.cache_read == 0u);

        chonk_sched_destroy(sc2);
        chonk_kv_pool_destroy(mb2.kv_pool);
        chonk_shelf_close(sh);
        (void)system(rmcmd);
        printf("  [PASS] S14: content-hashed image prefix cache past image A (128/180 L1 + %u/180 L2+MTP) + zero collision on image B\n",
               r4.cache_read);
    }

    /* ---- S15: 5-conversation L1 RAM cache (0 SSD spills across turns) + 6th spills LRU ---- */
    {
        char s15_dir[128];
        snprintf(s15_dir, sizeof(s15_dir), "/tmp/chonk_test_s15_%d", (int)getpid());
        char rmcmd[160];
        snprintf(rmcmd, sizeof(rmcmd), "rm -rf %s", s15_dir);
        (void)system(rmcmd);
        chonk_shelf *sh = chonk_shelf_open(s15_dir, 64u * 1024u * 1024u, 0x51500001ULL, CHONK_SHELF_KV_Q8_0);
        assert(sh != NULL);

        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 6u, true);
        be.mtp_h_dim           = 1u;
        be.mtp_kv_page_bytes   = 16u;
        be.mtp_kv_pool         = mb_kv_pool;
        be.get_mtp_ckpt        = mb_get_mtp_ckpt;
        be.attach_mtp_ckpt     = mb_attach_mtp_ckpt;
        be.export_kv_pages     = mb_export_kv_pages;
        be.export_mtp_kv_pages = mb_export_mtp_kv_pages;
        be.import_mtp_ckpt     = mb_import_mtp_ckpt;

        chonk_sched_cfg_t cfg = {
            .n_main_slots = 0u, /* exercise default = 5 main slots! */
            .enable_utility_lane = true,
            .prefill_chunk_active = 256u, .prefill_chunk_idle = 256u,
            .max_ram_ckpts = 0u, /* exercise default = 5 conversations! */
            .enable_mtp = true, .mtp_k = 2u,
            .shelf = sh,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        /* Verify default slot geometry: 5 x 400K main + 1 x 60K utility, 22-slab 1.4M pool. */
        chonk_sched_slot_info_t sinfo[CHONK_MAX_SLOTS];
        assert(chonk_sched_get_slots(sc, sinfo, CHONK_MAX_SLOTS) == 6u);
        for (uint32_t i = 0; i < 5u; i++) {
            assert(sinfo[i].lane == CHONK_LANE_MAIN && sinfo[i].max_ctx == 409600u);
        }
        assert(sinfo[5].lane == CHONK_LANE_UTILITY && sinfo[5].max_ctx == 61440u);
        assert(CHONK_KV_DEFAULT_MAX_SLABS == 22u);
        assert((uint64_t)CHONK_KV_DEFAULT_MAX_SLABS * CHONK_KV_SLAB_PAGES * CHONK_KV_PAGE_TOKENS == 1441792ULL);

        /* 5 distinct conversations A, B, C, D, E — each grows across 3 multi-turn rounds (15 reqs). */
        int32_t conv_toks[5][512];
        uint32_t conv_len[5] = {0};
        for (int c = 0; c < 5; c++) {
            for (int i = 0; i < 140; i++) conv_toks[c][i] = 20000 + c * 5000 + i;
            conv_len[c] = 140u;
        }
        for (int turn = 0; turn < 3; turn++) {
            for (int c = 0; c < 5; c++) {
                rec_t rc = {0};
                chonk_sched_req_t rq = {
                    .prompt_tokens = conv_toks[c], .n_prompt = conv_len[c], .max_tokens = 80u,
                    .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                    .on_token = on_tok, .user = &rc,
                };
                rq.sampler.temp = 0.0f;
                assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
                while (chonk_sched_step(sc) > 0) {}
                assert(rc.done && rc.n_toks == 80u);
                if (turn > 0) {
                    assert(rc.cache_src == CHONK_CACHE_L1_RAM && rc.cache_read >= 192u);
                }
                /* Append assistant reply + 10-token user follow-up for next turn. */
                memcpy(conv_toks[c] + conv_len[c], rc.toks, rc.n_toks * sizeof(int32_t));
                conv_len[c] += rc.n_toks;
                for (int k = 0; k < 10; k++) conv_toks[c][conv_len[c]++] = 40000 + c * 100 + turn * 20 + k;
            }
        }
        /* ZERO SSD spills across all 15 multi-turn requests in 5 conversations! */
        chonk_sched_stats_t st5;
        chonk_sched_get_stats(sc, &st5);
        assert(st5.shelf_spills == 0u);
        assert(st5.l1_ram_hits == 10u && st5.l2_shelf_hits == 0u);

        /* 6th distinct conversation F arrives -> spills ONLY LRU conversation A (index 0) to SSD! */
        int32_t conv_f[160];
        for (int i = 0; i < 160; i++) conv_f[i] = 60000 + i;
        rec_t rf = {0};
        chonk_sched_req_t rqf = {
            .prompt_tokens = conv_f, .n_prompt = 160u, .max_tokens = 8u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rf,
        };
        rqf.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rqf, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(rf.done);

        /* Conversations B, C, D, E must STILL be L1 RAM hits (0 L2 hits)! */
        for (int c = 1; c < 5; c++) {
            rec_t rhit = {0};
            chonk_sched_req_t rqh = {
                .prompt_tokens = conv_toks[c], .n_prompt = conv_len[c], .max_tokens = 4u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &rhit,
            };
            rqh.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rqh, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc) > 0) {}
            assert(rhit.done && rhit.cache_src == CHONK_CACHE_L1_RAM);
        }

        /* Conversation A returns -> MUST hit L2 SSD shelf AND keep MTP active! */
        chonk_sched_stats_t st_pre_a, st_post_a;
        chonk_sched_get_stats(sc, &st_pre_a);
        rec_t ra_back = {0};
        chonk_sched_req_t rqa_back = {
            .prompt_tokens = conv_toks[0], .n_prompt = conv_len[0], .max_tokens = 12u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &ra_back,
        };
        rqa_back.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rqa_back, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        chonk_sched_get_stats(sc, &st_post_a);
        assert(ra_back.done && ra_back.cache_src == CHONK_CACHE_L2_SHELF && ra_back.cache_read >= 320u);
        assert(st_post_a.shelf_spills >= 1u);
        assert(st_post_a.mtp_rounds > st_pre_a.mtp_rounds && st_post_a.mtp_accepted > st_pre_a.mtp_accepted);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        chonk_shelf_close(sh);
        (void)system(rmcmd);

        /* S15 Option B: MAIN prefill completes before utility prefill starts. */
        {
            enum { MAIN_PROMPT = 200u, UTIL_PROMPT = 32u };
            int32_t main_prompt[MAIN_PROMPT], util_prompt[UTIL_PROMPT];
            for (uint32_t i = 0; i < MAIN_PROMPT; i++) main_prompt[i] = 100 + (int32_t)i;
            for (uint32_t i = 0; i < UTIL_PROMPT; i++) util_prompt[i] = 500 + (int32_t)i;

            mock_be_t mb;
            chonk_sched_backend_t be;
            init_mock(&mb, &be, 5u, false);
            chonk_sched_cfg_t cfg = {
                .n_main_slots = 4u, .enable_utility_lane = true,
                .prefill_chunk_active = 64u, .prefill_chunk_idle = 64u,
            };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);
            rec_t rm = {0}, ru = {0};
            chonk_sched_req_t rmq = {
                .prompt_tokens = main_prompt, .n_prompt = MAIN_PROMPT, .max_tokens = 1u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &rm,
            };
            rmq.sampler.temp = 0.0f;
            chonk_sched_req_t ruq = {
                .prompt_tokens = util_prompt, .n_prompt = UTIL_PROMPT, .max_tokens = 1u,
                .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &ru,
            };
            ruq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rmq, NULL) == CHONK_SCHED_OK);
            assert(chonk_sched_submit(sc, &ruq, NULL) == CHONK_SCHED_OK);
            g_step_counter = 0u;
            while (chonk_sched_step(sc) > 0) {
                g_step_counter++;
                if (mb.prefill_calls[4] > 0u) {
                    assert(mb.prefill_tokens[0] >= MAIN_PROMPT);
                }
            }
            assert(rm.done && rm.n_toks == 1u && ru.done && ru.n_toks == 1u);
            assert(mb.prefill_calls[0] >= 2u && mb.prefill_calls[4] == 1u);
            assert(rm.done_step < ru.done_step);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);
            printf("  [PASS] S15 Option B: people-first multi-chunk MAIN prefill priority\n");
        }

        /* S15 Option B: default 8/4 strides throttle utility while MAIN decodes. */
        {
            int32_t p[32];
            for (uint32_t i = 0; i < 32u; i++) p[i] = 1000 + (int32_t)i;
            mock_be_t mb;
            chonk_sched_backend_t be;
            init_mock(&mb, &be, 5u, false);
            chonk_sched_cfg_t cfg = {
                .n_main_slots = 4u, .enable_utility_lane = true,
            };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);
            rec_t rm = {0}, ru = {0};
            chonk_sched_req_t rmq = {
                .prompt_tokens = p, .n_prompt = 32u, .max_tokens = 40u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &rm,
            };
            rmq.sampler.temp = 0.0f;
            chonk_sched_req_t ruq = {
                .prompt_tokens = p, .n_prompt = 32u, .max_tokens = 8u,
                .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &ru,
            };
            ruq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rmq, NULL) == CHONK_SCHED_OK);
            assert(chonk_sched_submit(sc, &ruq, NULL) == CHONK_SCHED_OK);
            g_step_counter = 0u;
            uint32_t step_no = 0u, main_at_util_first = 0u;
            uint32_t prev_u_dec = 0u, first_u_dec_step = 0u, last_u_dec_step = 0u;
            while (chonk_sched_step(sc) > 0) {
                step_no++;
                g_step_counter++;
                if (ru.n_toks > 0u && main_at_util_first == 0u) {
                    main_at_util_first = rm.n_toks;
                }
                if (mb.decode_calls[4] > prev_u_dec) {
                    if (first_u_dec_step == 0u) first_u_dec_step = step_no;
                    last_u_dec_step = step_no;
                    prev_u_dec = mb.decode_calls[4];
                }
            }
            assert(rm.done && rm.n_toks == 40u);
            assert(ru.done && ru.n_toks == 8u);
            assert(main_at_util_first >= 8u);
            assert(mb.decode_calls[4] == 7u);
            assert(first_u_dec_step > 0u && last_u_dec_step - first_u_dec_step >= 24u);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);
            printf("  [PASS] S15 Option B: dual-stride throttling (MAIN tokens before utility first=%u)\n",
                   main_at_util_first);
        }

        /* S15 Option B: utility runs at full 1:1 speed when no MAIN slot is active. */
        {
            int32_t p[32];
            for (uint32_t i = 0; i < 32u; i++) p[i] = 2000 + (int32_t)i;
            mock_be_t mb;
            chonk_sched_backend_t be;
            init_mock(&mb, &be, 5u, false);
            chonk_sched_cfg_t cfg = {
                .n_main_slots = 4u, .enable_utility_lane = true,
            };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);
            rec_t ru = {0};
            chonk_sched_req_t ruq = {
                .prompt_tokens = p, .n_prompt = 32u, .max_tokens = 6u,
                .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &ru,
            };
            ruq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &ruq, NULL) == CHONK_SCHED_OK);
            g_step_counter = 0u;
            uint32_t steps = 0u;
            while (chonk_sched_step(sc) > 0) {
                steps++;
                g_step_counter++;
            }
            assert(ru.done && ru.n_toks == 6u && steps <= 7u);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);
            printf("  [PASS] S15 Option B: idle utility full speed (%u steps)\n", steps);
        }

        /* S15 Option B: utility never restores a matching prompt from L2 SSD. */
        {
            char sdir[] = "/tmp/chonk_test_s15b_shelf_XXXXXX";
            assert(mkdtemp(sdir) != NULL);
            chonk_shelf *sh = chonk_shelf_open(sdir, 16u * 1024u * 1024u,
                                               0x5150B001ULL, CHONK_SHELF_KV_Q8_0);
            assert(sh != NULL);
            mock_be_t mb;
            chonk_sched_backend_t be;
            init_mock(&mb, &be, 5u, false);
            chonk_sched_cfg_t cfg = {
                .n_main_slots = 4u, .enable_utility_lane = true,
                .max_ram_ckpts = 4u, .shelf = sh,
            };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);
            rec_t rm = {0};
            chonk_sched_req_t rmq = {
                .prompt_tokens = prompt_a, .n_prompt = 192u, .max_tokens = 4u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &rm,
            };
            rmq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rmq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc) > 0) {}
            assert(rm.done && chonk_sched_flush_shelf(sc) >= 1u);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);

            mock_be_t mb2;
            chonk_sched_backend_t be2;
            init_mock(&mb2, &be2, 5u, false);
            sc = chonk_sched_create_with_backend(&be2, &cfg);
            assert(sc != NULL);
            rec_t ru = {0};
            chonk_sched_req_t ruq = {
                .prompt_tokens = prompt_a, .n_prompt = 192u, .max_tokens = 2u,
                .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &ru,
            };
            ruq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &ruq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc) > 0) {}
            chonk_sched_stats_t st;
            chonk_sched_get_stats(sc, &st);
            assert(ru.done && ru.cache_src == CHONK_CACHE_MISS && ru.cache_read == 0u);
            assert(st.l2_shelf_hits == 0u);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb2.kv_pool);
            chonk_shelf_close(sh);
            char rmcmd[256];
            snprintf(rmcmd, sizeof(rmcmd), "rm -rf %s", sdir);
            (void)system(rmcmd);
            printf("  [PASS] S15 Option B: utility L2 shelf lookup skipped (cache=MISS)\n");
        }

        /* S15 Option B: default utility queue is 32 and custom context cap is enforced. */
        {
            mock_be_t mb;
            chonk_sched_backend_t be;
            init_mock(&mb, &be, 5u, false);
            chonk_sched_cfg_t cfg = {
                .n_main_slots = 4u, .enable_utility_lane = true,
                .utility_max_ctx = 128u,
            };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);
            int32_t p128[128], p100[100];
            for (uint32_t i = 0; i < 128u; i++) p128[i] = 3000 + (int32_t)i;
            for (uint32_t i = 0; i < 100u; i++) p100[i] = 4000 + (int32_t)i;
            rec_t bad = {0};
            chonk_sched_req_t q = {
                .prompt_tokens = p100, .n_prompt = 100u, .max_tokens = 1u,
                .lane = CHONK_LANE_UTILITY, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = NULL,
            };
            q.sampler.temp = 0.0f;
            chonk_sched_req_t badq = q;
            badq.prompt_tokens = p128;
            badq.n_prompt = 128u;
            badq.user = &bad;
            assert(chonk_sched_submit(sc, &badq, NULL) == CHONK_SCHED_EINVAL);

            rec_t qrec[21] = {{0}};
            uint64_t ids[21] = {0};
            q.user = &qrec[0];
            assert(chonk_sched_submit(sc, &q, &ids[0]) == CHONK_SCHED_OK);
            for (uint32_t i = 1; i < 21u; i++) {
                q.user = &qrec[i];
                assert(chonk_sched_submit(sc, &q, &ids[i]) == CHONK_SCHED_OK);
            }
            for (uint32_t i = 0; i < 21u; i++) {
                assert(chonk_sched_cancel(sc, ids[i]) == CHONK_SCHED_OK);
            }
            while (chonk_sched_step(sc) > 0) {}
            for (uint32_t i = 0; i < 21u; i++) {
                assert(qrec[i].done && qrec[i].reason == CHONK_FINISH_CANCELLED);
            }
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);
            printf("  [PASS] S15 Option B: utility_max_ctx=128 + 20-request queue beyond old cap\n");
        }

        printf("  [PASS] S15: 5-conv RAM cache (15 turns = 0 SSD spills, 100%% L1) + 6th spills LRU A -> L2+MTP hit (%u tok)\n",
               ra_back.cache_read);
    }

    /* ---- S16: 5 concurrent main sessions + 1 utility (B=6) with batched MTP ---- */
    {
        mock_be_t mb_ref; chonk_sched_backend_t be_ref;
        init_mock(&mb_ref, &be_ref, 6u, false);
        chonk_sched_cfg_t cfg_ref = {
            .n_main_slots = 5u, .enable_utility_lane = true, .enable_mtp = false,
            .utility_prefill_stride = 1u, .utility_decode_stride = 1u,
        };
        chonk_sched_t *sc_ref = chonk_sched_create_with_backend(&be_ref, &cfg_ref);
        assert(sc_ref != NULL);

        int32_t prompts[6][24];
        rec_t ref_recs[6];
        for (int s = 0; s < 6; s++) {
            for (int i = 0; i < 24; i++) prompts[s][i] = 70000 + s * 100 + i;
            memset(&ref_recs[s], 0, sizeof(ref_recs[s]));
            chonk_sched_req_t rq = {
                .prompt_tokens = prompts[s], .n_prompt = 24u, .max_tokens = 12u,
                .lane = (s == 5) ? CHONK_LANE_UTILITY : CHONK_LANE_MAIN,
                .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &ref_recs[s],
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc_ref, &rq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc_ref) > 0) {}
            assert(ref_recs[s].done && ref_recs[s].n_toks == 12u);
        }
        chonk_sched_destroy(sc_ref);
        chonk_kv_pool_destroy(mb_ref.kv_pool);

        mock_be_t mb_b; chonk_sched_backend_t be_b;
        init_mock(&mb_b, &be_b, 6u, true);
        chonk_sched_cfg_t cfg_b = {
            .n_main_slots = 5u, .enable_utility_lane = true, .enable_mtp = true, .mtp_k = 2u,
            .utility_prefill_stride = 1u, .utility_decode_stride = 1u,
        };
        chonk_sched_t *sc_b = chonk_sched_create_with_backend(&be_b, &cfg_b);
        assert(sc_b != NULL);
        rec_t b_recs[6];
        for (int s = 0; s < 6; s++) {
            memset(&b_recs[s], 0, sizeof(b_recs[s]));
            chonk_sched_req_t rq = {
                .prompt_tokens = prompts[s], .n_prompt = 24u, .max_tokens = 12u,
                .lane = (s == 5) ? CHONK_LANE_UTILITY : CHONK_LANE_MAIN,
                .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &b_recs[s],
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc_b, &rq, NULL) == CHONK_SCHED_OK);
        }
        while (chonk_sched_step(sc_b) > 0) {}
        chonk_sched_stats_t stb;
        chonk_sched_get_stats(sc_b, &stb);
        assert(stb.mtp_rounds > 0u);
        for (int s = 0; s < 6; s++) {
            assert(b_recs[s].done && b_recs[s].n_toks == 12u);
            assert(memcmp(b_recs[s].toks, ref_recs[s].toks, 12u * sizeof(int32_t)) == 0);
        }
        chonk_sched_destroy(sc_b);
        chonk_kv_pool_destroy(mb_b.kv_pool);
        printf("  [PASS] S16: 5 main + 1 utility (B=6) concurrent batched MTP exact parity (rounds=%llu acc=%llu/%llu)\n",
               (unsigned long long)stb.mtp_rounds, (unsigned long long)stb.mtp_accepted,
               (unsigned long long)stb.mtp_drafted);
    }

    /* ---- S17: OpenCode prompt-end sibling L1 hit + tiny-KV refcount==2 eviction + L2 dedup ---- */
    {
        /* 17a) Paired prompt-end + reply-end checkpoints: OpenCode strips reasoning on
         * Turn 2 (diverging right after Turn 1's prompt) and MUST still get L1 RAM hit! */
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 6u, false);
        be.export_kv_pages = mb_export_kv_pages;
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 5u, .enable_utility_lane = true,
            .prefill_chunk_active = 256u, .prefill_chunk_idle = 512u,
            /* default max_ram_ckpts = 0 -> 10 (2 per main session) */
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        int32_t t1[200], t2[260];
        for (int i = 0; i < 200; i++) { t1[i] = 7000 + i; t2[i] = 7000 + i; }
        /* Diverge right at token 200 (Turn 1 reply stripped/reformatted by client). */
        for (int i = 200; i < 260; i++) t2[i] = 99000 + i;

        rec_t r1 = {0}, r2 = {0};
        chonk_sched_req_t rq1 = {
            .prompt_tokens = t1, .n_prompt = 200u, .max_tokens = 80u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r1,
        };
        rq1.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq1, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r1.done && r1.n_toks == 80u);

        chonk_sched_req_t rq2 = {
            .prompt_tokens = t2, .n_prompt = 260u, .max_tokens = 8u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r2,
        };
        rq2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r2.done && r2.cache_src == CHONK_CACHE_L1_RAM && r2.cache_read == 192u);
        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);

        /* 17b) Tiny 1-slab KV pool (1024 pages): 4 x 240-page L1 checkpoints (= 960 pages
         * at refcount==2!) + 5th 240-page session MUST evict cleanly instead of deadlocking,
         * and reloading conv 0 from L2 shelf must not duplicate pages! */
        char s17_dir[] = "/tmp/chonk_test_s17_shelf_XXXXXX";
        assert(mkdtemp(s17_dir) != NULL);
        chonk_shelf *sh = chonk_shelf_open(s17_dir, 64u * 1024u * 1024u,
                                           0x51700001ULL, CHONK_SHELF_KV_Q8_0);
        assert(sh != NULL);

        mock_be_t mb2; chonk_sched_backend_t be2;
        init_mock(&mb2, &be2, 6u, false);
        be2.export_kv_pages = mb_export_kv_pages;
        chonk_kv_pool_set_max_slabs(mb2.kv_pool, 1u); /* hard cap = 1024 pages */
        chonk_sched_cfg_t cfg2 = {
            .n_main_slots = 5u, .enable_utility_lane = true,
            .prefill_chunk_active = 2048u, .prefill_chunk_idle = 2048u,
            .max_ram_ckpts = 10u, .shelf = sh,
        };
        chonk_sched_t *sc2 = chonk_sched_create_with_backend(&be2, &cfg2);
        assert(sc2 != NULL);

        const uint32_t P_LEN = 240u * 64u; /* 15,360 tokens = 240 pages each */
        int32_t *conv[5];
        for (int c = 0; c < 5; c++) {
            conv[c] = (int32_t *)malloc((size_t)(P_LEN + 16u) * sizeof(int32_t));
            assert(conv[c] != NULL);
            for (uint32_t i = 0; i < P_LEN + 16u; i++) {
                conv[c][i] = (c + 1) * 100000 + (int32_t)i;
            }
        }
        /* Submit 5 distinct 240-page conversations sequentially: total = 1200 pages > 1024! */
        for (int c = 0; c < 5; c++) {
            rec_t rc_c = {0};
            chonk_sched_req_t rq = {
                .prompt_tokens = conv[c], .n_prompt = P_LEN, .max_tokens = 2u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &rc_c,
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc2, &rq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc2) > 0) {}
            assert(rc_c.done && rc_c.reason == CHONK_FINISH_LENGTH && rc_c.n_toks == 2u);
        }
        /* Reload conv 0 (spilled to L2 shelf) with +16 tokens -> L2 hit + zero page duplication! */
        rec_t r0_back = {0};
        chonk_sched_req_t rq0 = {
            .prompt_tokens = conv[0], .n_prompt = P_LEN + 16u, .max_tokens = 2u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r0_back,
        };
        rq0.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc2, &rq0, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc2) > 0) {}
        assert(r0_back.done && r0_back.reason == CHONK_FINISH_LENGTH);
        assert(r0_back.cache_src == CHONK_CACHE_L2_SHELF && r0_back.cache_read == P_LEN);
        assert(chonk_kv_pool_total_free_pages(mb2.kv_pool) >= 64u);

        for (int c = 0; c < 5; c++) free(conv[c]);
        chonk_sched_destroy(sc2);
        chonk_kv_pool_destroy(mb2.kv_pool);
        chonk_shelf_close(sh);
        char rmcmd[256];
        snprintf(rmcmd, sizeof(rmcmd), "rm -rf %s", s17_dir);
        (void)system(rmcmd);
        /* 17c) Full L1 cap (10 ckpts = 5 paired OpenCode convs): Turn 2 of conv 0 at
         * ckpt_count == 10 MUST keep its prompt-end sibling (100% L1), and a 6th conv
         * spilling conv 1 MUST spill conv 1's prompt-end so conv 1 gets an L2 hit! */
        {
            char s17c_dir[] = "/tmp/chonk_test_s17c_shelf_XXXXXX";
            assert(mkdtemp(s17c_dir) != NULL);
            chonk_shelf *shc = chonk_shelf_open(s17c_dir, 64u * 1024u * 1024u,
                                                0x517C0001ULL, CHONK_SHELF_KV_Q8_0);
            assert(shc != NULL);
            mock_be_t mbc; chonk_sched_backend_t bec;
            init_mock(&mbc, &bec, 6u, false);
            bec.export_kv_pages = mb_export_kv_pages;
            chonk_sched_cfg_t cfgc = {
                .n_main_slots = 5u, .enable_utility_lane = true,
                .max_ram_ckpts = 10u, .shelf = shc,
            };
            chonk_sched_t *scc = chonk_sched_create_with_backend(&bec, &cfgc);
            assert(scc != NULL);

            int32_t oc[6][260];
            for (int c = 0; c < 6; c++) {
                for (int i = 0; i < 200; i++) oc[c][i] = (c + 1) * 20000 + i;
                for (int i = 200; i < 260; i++) oc[c][i] = (c + 1) * 20000 + 9000 + i;
            }
            /* Fill all 10 L1 slots with 5 paired OpenCode conversations (prompt-end + reply-end). */
            for (int c = 0; c < 5; c++) {
                rec_t r = {0};
                chonk_sched_req_t rq = {
                    .prompt_tokens = oc[c], .n_prompt = 200u, .max_tokens = 80u,
                    .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                    .on_token = on_tok, .user = &r,
                };
                rq.sampler.temp = 0.0f;
                assert(chonk_sched_submit(scc, &rq, NULL) == CHONK_SCHED_OK);
                while (chonk_sched_step(scc) > 0) {}
                assert(r.done && r.n_toks == 80u);
            }
            /* Conv 0 Turn 2 (stripped reasoning!) at full ckpt_count == 10 -> L1 hit! */
            rec_t r0t2 = {0};
            chonk_sched_req_t rq0t2 = {
                .prompt_tokens = oc[0], .n_prompt = 260u, .max_tokens = 80u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &r0t2,
            };
            rq0t2.sampler.temp = 0.0f;
            assert(chonk_sched_submit(scc, &rq0t2, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(scc) > 0) {}
            assert(r0t2.done && r0t2.cache_src == CHONK_CACHE_L1_RAM && r0t2.cache_read == 192u);

            /* Conv 5 (6th conv) spills oldest conv (Conv 1) to L2 shelf! */
            rec_t r5 = {0};
            chonk_sched_req_t rq5 = {
                .prompt_tokens = oc[5], .n_prompt = 200u, .max_tokens = 80u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &r5,
            };
            rq5.sampler.temp = 0.0f;
            assert(chonk_sched_submit(scc, &rq5, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(scc) > 0) {}
            assert(r5.done && r5.n_toks == 80u);

            /* Conv 1 returns with stripped reasoning -> MUST hit L2 SSD shelf (192 tok)! */
            rec_t r1_back = {0};
            chonk_sched_req_t rq1b = {
                .prompt_tokens = oc[1], .n_prompt = 260u, .max_tokens = 8u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &r1_back,
            };
            rq1b.sampler.temp = 0.0f;
            assert(chonk_sched_submit(scc, &rq1b, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(scc) > 0) {}
            assert(r1_back.done && r1_back.cache_src == CHONK_CACHE_L2_SHELF &&
                   r1_back.cache_read == 192u);

            chonk_sched_destroy(scc);
            chonk_kv_pool_destroy(mbc.kv_pool);
            chonk_shelf_close(shc);
            char rmcmd2[256];
            snprintf(rmcmd2, sizeof(rmcmd2), "rm -rf %s", s17c_dir);
            (void)system(rmcmd2);
        }

        printf("  [PASS] S17: OpenCode prompt-end sibling L1+L2 hit (192 tok) + tiny-KV refcount==2 eviction & L2 dedup\n");
    }

    /* ---- S18: Slab-grow ENOMEM retry + CHONK_FINISH_ERROR cause + batch error isolation ---- */
    {
        /* 18a) slab_alloc fails on slab 1 while max_slabs == 2: alloc_free_pages
         * eviction-and-retry reclaims slab 0 L1 checkpoints and completes cleanly! */
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 6u, false);
        mb.fail_slab1 = true;
        be.export_kv_pages = mb_export_kv_pages;
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 5u, .enable_utility_lane = true,
            .prefill_chunk_active = 2048u, .prefill_chunk_idle = 2048u,
            .max_ram_ckpts = 10u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        const uint32_t P_LEN = 240u * 64u;
        int32_t *conv[5];
        for (int c = 0; c < 5; c++) {
            conv[c] = (int32_t *)malloc((size_t)P_LEN * sizeof(int32_t));
            assert(conv[c] != NULL);
            for (uint32_t i = 0; i < P_LEN; i++) conv[c][i] = (c + 1) * 300000 + (int32_t)i;
        }
        for (int c = 0; c < 5; c++) {
            rec_t r = {0};
            chonk_sched_req_t rq = {
                .prompt_tokens = conv[c], .n_prompt = P_LEN, .max_tokens = 2u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &r,
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc) > 0) {}
            assert(r.done && r.reason == CHONK_FINISH_LENGTH && r.n_toks == 2u);
        }
        for (int c = 0; c < 5; c++) free(conv[c]);
        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);

        /* 18b) Batch error isolation + finish cause: B==2 fails, solo slot 1 fails,
         * healthy peer slot 0 survives and finishes cleanly with CHONK_FINISH_LENGTH! */
        mock_be_t mb2; chonk_sched_backend_t be2;
        init_mock(&mb2, &be2, 5u, false);
        mb2.fail_decode_batch2 = true;
        mb2.fail_decode_slot   = 1;
        chonk_sched_cfg_t cfg2 = { .n_main_slots = 4u, .enable_utility_lane = true };
        chonk_sched_t *sc2 = chonk_sched_create_with_backend(&be2, &cfg2);
        assert(sc2 != NULL);

        int32_t p0[32], p1[32];
        for (int i = 0; i < 32; i++) { p0[i] = 100 + i; p1[i] = 200 + i; }
        rec_t r0 = {0}, r1 = {0};
        chonk_sched_req_t rq0 = {
            .prompt_tokens = p0, .n_prompt = 32u, .max_tokens = 6u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r0,
        };
        rq0.sampler.temp = 0.0f;
        chonk_sched_req_t rq1 = {
            .prompt_tokens = p1, .n_prompt = 32u, .max_tokens = 6u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r1,
        };
        rq1.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc2, &rq0, NULL) == CHONK_SCHED_OK);
        assert(chonk_sched_submit(sc2, &rq1, NULL) == CHONK_SCHED_OK);
        chonk_finish_cause_t err_cause = CHONK_CAUSE_NONE;
        while (chonk_sched_step(sc2) > 0) {
            if (r1.done && err_cause == CHONK_CAUSE_NONE) {
                err_cause = chonk_sched_last_finish_cause(sc2);
            }
        }
        assert(r1.done && r1.reason == CHONK_FINISH_ERROR);
        assert(err_cause == CHONK_CAUSE_FORWARD_FAILED);
        assert(mb2.seq_pos[1] == 0u && mb2.pages_alloc[1] == 0u);
        assert(r0.done && r0.reason == CHONK_FINISH_LENGTH && r0.n_toks == 6u);
        chonk_sched_destroy(sc2);
        chonk_kv_pool_destroy(mb2.kv_pool);
        printf("  [PASS] S18: slab-grow ENOMEM retry + CHONK_FINISH_ERROR cause & peer isolation\n");
    }

    /* ---- S19: Multithreaded concurrency stress (ASan + TSan clean) ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 6u, false);
        chonk_sched_cfg_t cfg = { .n_main_slots = 5u, .enable_utility_lane = true };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        atomic_bool stop = false;
        atomic_uint submitted = 0, cancelled = 0;
        s19_worker_ctx_t wctx[2] = {
            { .sc = sc, .stop = &stop, .submitted = &submitted, .cancelled = &cancelled, .worker_id = 0 },
            { .sc = sc, .stop = &stop, .submitted = &submitted, .cancelled = &cancelled, .worker_id = 1 },
        };
        pthread_t th[2];
        assert(pthread_create(&th[0], NULL, s19_worker_fn, &wctx[0]) == 0);
        assert(pthread_create(&th[1], NULL, s19_worker_fn, &wctx[1]) == 0);

        for (int step = 0; step < 200; step++) {
            int rc = chonk_sched_step(sc);
            assert(rc >= 0);
            if (rc == 0) usleep(200);
        }
        atomic_store(&stop, true);
        pthread_join(th[0], NULL);
        pthread_join(th[1], NULL);
        while (chonk_sched_step(sc) > 0) {}

        uint32_t tot_sub = atomic_load(&submitted);
        uint32_t tot_can = atomic_load(&cancelled);
        assert(tot_sub > 0u);
        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        printf("  [PASS] S19: multithreaded reserve/submit/cancel/slots/stats stress (sub=%u can=%u)\n",
               tot_sub, tot_can);
    }

    /* ---- S20: Huge max_tokens (UINT32_MAX) clamps safely without wraparound/OOM ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 2u, false);
        chonk_sched_cfg_t cfg = { .n_main_slots = 1u, .main_max_ctx = 1024u };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        int32_t p[16];
        for (int i = 0; i < 16; i++) p[i] = 100 + i;
        rec_t rec = {0};
        chonk_sched_req_t rq = {
            .prompt_tokens = p, .n_prompt = 16u, .max_tokens = UINT32_MAX,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rec,
        };
        rq.sampler.temp = 0.0f;
        uint64_t rid = 0;
        assert(chonk_sched_submit(sc, &rq, &rid) == CHONK_SCHED_OK);
        /* Run a few steps and cancel cleanly — proves no wraparound overflow or multi-GiB malloc. */
        for (int k = 0; k < 5; k++) assert(chonk_sched_step(sc) >= 0);
        chonk_sched_cancel(sc, rid);
        while (chonk_sched_step(sc) > 0) {}
        assert(rec.done);
        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        printf("  [PASS] S20: max_tokens=UINT32_MAX clamped safely without wraparound or OOM\n");
    }

    /* ---- S21: Dynamic mtp_allow_fn enables MTP with conditional mask_fn ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 2u, true);
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 1u, .enable_mtp = true, .mtp_k = 2u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        s21_ctx_t ctx = { .budget = 10u, .closed = false, .forced_tok = 42 };
        int32_t p[16];
        for (int i = 0; i < 16; i++) p[i] = 500 + i;
        chonk_sched_req_t rq = {
            .prompt_tokens = p, .n_prompt = 16u, .max_tokens = 24u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .mask_fn = s21_mask_fn, .mtp_allow_fn = s21_mtp_allow_fn,
            .on_token = s21_on_tok, .user = &ctx,
        };
        rq.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(ctx.rec.done && ctx.rec.n_toks == 24u);
        assert(ctx.closed && ctx.rec.toks[10] == 42);
        chonk_sched_stats_t st;
        chonk_sched_get_stats(sc, &st);
        assert(st.mtp_rounds >= 5u);
        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
        printf("  [PASS] S21: dynamic mtp_allow_fn ran MTP (rounds=%llu) and enforced budget exact at tok[10]\n",
               (unsigned long long)st.mtp_rounds);
    }

    /* ---- S22: Streaming L2 shelf restore (KV + MTP + >8MiB remainder + discard + faults) ---- */
    {
        char sdir[] = "/tmp/chonk_s22_shelf_XXXXXX";
        assert(mkdtemp(sdir) != NULL);
        chonk_shelf *sh = chonk_shelf_open(sdir, 64ULL * 1024ULL * 1024ULL, 0x522ULL, 1u);
        assert(sh != NULL);

        /* 3 pages * (3 MiB + 64 B) = 9 MiB + 192 B > 8 MiB CHONK_SHELF_CHUNK:
         * forces chunk 1 = 8 MiB (2 direct pages + remainder) and chunk 2 = 1 MiB + 192 B
         * (stitching partial remainder into page 2)! */
        const size_t BIG_PB = 3u * 1024u * 1024u + 64u;
        int32_t p[196];
        for (int i = 0; i < 196; i++) p[i] = 900 + i;

        /* Phase A: Populate & spill to L2 shelf via streaming-compatible exporter */
        rec_t base_rec = {0};
        {
            mock_be_t mb; chonk_sched_backend_t be;
            init_mock(&mb, &be, 2u, true);
            mb.stream_kv_page_bytes = BIG_PB;
            be.kv_page_bytes        = BIG_PB;
            be.mtp_h_dim            = 1u;
            be.mtp_kv_page_bytes    = 16u;
            be.mtp_kv_pool          = mb_kv_pool;
            be.export_kv_pages      = mb_export_kv_pages_stream;
            be.get_mtp_ckpt         = mb_get_mtp_ckpt;
            be.attach_mtp_ckpt      = mb_attach_mtp_ckpt;
            be.export_mtp_kv_pages  = mb_export_mtp_kv_pages;
            be.alloc_kv             = mb_alloc_kv;
            be.write_kv_pages       = mb_write_kv_pages;
            be.alloc_mtp_kv         = mb_alloc_mtp_kv;
            be.write_mtp_kv_pages   = mb_write_mtp_kv_pages;
            be.set_mtp_pending_h    = mb_set_mtp_pending_h;

            chonk_sched_cfg_t cfg = {
                .n_main_slots = 1u, .enable_mtp = true, .mtp_k = 2u, .shelf = sh,
            };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);
            chonk_sched_req_t rq = {
                .prompt_tokens = p, .n_prompt = 196u, .max_tokens = 8u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &base_rec,
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc) > 0) {}
            assert(base_rec.done && base_rec.n_toks == 8u);
            /* SIGTERM flush spills L1 checkpoint + MTP state to L2 shelf! */
            assert(chonk_sched_flush_shelf(sc) >= 1u);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);
        }

        /* Phase B: Cold reboot -> streaming KV+MTP restore with alloc_kv retry on 1st call! */
        {
            mock_be_t mb; chonk_sched_backend_t be;
            init_mock(&mb, &be, 3u, true);
            mb.stream_kv_page_bytes = BIG_PB;
            mb.fail_alloc_kv_once   = true; /* exercises retry via ensure_kv_free_pages_ex */
            be.kv_page_bytes        = BIG_PB;
            be.mtp_h_dim            = 1u;
            be.mtp_kv_page_bytes    = 16u;
            be.mtp_kv_pool          = mb_kv_pool;
            be.export_kv_pages      = mb_export_kv_pages_stream;
            be.get_mtp_ckpt         = mb_get_mtp_ckpt;
            be.attach_mtp_ckpt      = mb_attach_mtp_ckpt;
            be.export_mtp_kv_pages  = mb_export_mtp_kv_pages;
            be.alloc_kv             = mb_alloc_kv;
            be.write_kv_pages       = mb_write_kv_pages;
            be.alloc_mtp_kv         = mb_alloc_mtp_kv;
            be.write_mtp_kv_pages   = mb_write_mtp_kv_pages;
            be.set_mtp_pending_h    = mb_set_mtp_pending_h;

            chonk_sched_cfg_t cfg = {
                .n_main_slots = 1u, .enable_mtp = true, .mtp_k = 2u, .shelf = sh,
            };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);

            rec_t r_hit = {0};
            chonk_sched_req_t rq = {
                .prompt_tokens = p, .n_prompt = 196u, .max_tokens = 8u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &r_hit,
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc) > 0) {}
            assert(r_hit.done && r_hit.n_toks == 8u);
            assert(r_hit.cache_src == CHONK_CACHE_L2_SHELF);
            assert(r_hit.cache_read == 192u);
            assert(mb.stream_alloc_kv_calls == 2u); /* 1 failed + 1 retry succeeded */
            assert(mb.stream_kv_writes == 3u);
            assert(mb.stream_mtp_writes == 3u);
            assert(mb.stream_set_ph_calls == 1u);
            assert(memcmp(r_hit.toks, base_rec.toks, 8u * sizeof(int32_t)) == 0);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);
        }

        /* Phase C: Streaming KV restore WITHOUT MTP hooks -> exercises sched_shelf_discard_write! */
        {
            mock_be_t mb; chonk_sched_backend_t be;
            init_mock(&mb, &be, 2u, false);
            mb.stream_kv_page_bytes = BIG_PB;
            be.kv_page_bytes        = BIG_PB;
            be.alloc_kv             = mb_alloc_kv;
            be.write_kv_pages       = mb_write_kv_pages;

            chonk_sched_cfg_t cfg = { .n_main_slots = 1u, .shelf = sh };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);

            rec_t r_disc = {0};
            chonk_sched_req_t rq = {
                .prompt_tokens = p, .n_prompt = 196u, .max_tokens = 8u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &r_disc,
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc) > 0) {}
            assert(r_disc.done && r_disc.cache_src == CHONK_CACHE_L2_SHELF && r_disc.cache_read == 192u);
            assert(memcmp(r_disc.toks, base_rec.toks, 8u * sizeof(int32_t)) == 0);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);
        }

        /* Phase D: Mid-stream write_kv_pages error -> clean slot_reset + fallback to fresh prefill! */
        {
            mock_be_t mb; chonk_sched_backend_t be;
            init_mock(&mb, &be, 2u, true);
            mb.stream_kv_page_bytes  = BIG_PB;
            mb.fail_write_kv_at_page = 2; /* fail on the remainder-stitched 3rd page! */
            be.kv_page_bytes         = BIG_PB;
            be.mtp_h_dim             = 1u;
            be.mtp_kv_page_bytes     = 16u;
            be.mtp_kv_pool           = mb_kv_pool;
            be.alloc_kv              = mb_alloc_kv;
            be.write_kv_pages        = mb_write_kv_pages;
            be.alloc_mtp_kv          = mb_alloc_mtp_kv;
            be.write_mtp_kv_pages    = mb_write_mtp_kv_pages;
            be.set_mtp_pending_h     = mb_set_mtp_pending_h;

            chonk_sched_cfg_t cfg = {
                .n_main_slots = 1u, .enable_mtp = true, .mtp_k = 2u, .shelf = sh,
            };
            chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
            assert(sc != NULL);

            rec_t r_err = {0};
            chonk_sched_req_t rq = {
                .prompt_tokens = p, .n_prompt = 196u, .max_tokens = 8u,
                .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
                .on_token = on_tok, .user = &r_err,
            };
            rq.sampler.temp = 0.0f;
            assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
            while (chonk_sched_step(sc) > 0) {}
            assert(r_err.done && r_err.n_toks == 8u);
            assert(r_err.cache_src == CHONK_CACHE_MISS && r_err.cache_read == 0u);
            assert(memcmp(r_err.toks, base_rec.toks, 8u * sizeof(int32_t)) == 0);
            chonk_sched_destroy(sc);
            chonk_kv_pool_destroy(mb.kv_pool);
        }

        chonk_shelf_close(sh);
        char rm_cmd[256];
        snprintf(rm_cmd, sizeof(rm_cmd), "rm -rf %s", sdir);
        assert(system(rm_cmd) == 0);
        printf("  [PASS] S22: streaming L2 shelf restore (>8MiB remainder + MTP + discard + alloc retry + fault fallback)\n");
    }

    /* ---- S23: Vision prefill must NOT starve under >= 2 concurrent text prefills ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 4u, false);
        be.prefill_batch_slice = mb_prefill_batch_slice;
        be.slot_prefill_embd   = mb_prefill_embd;
        g_batch_pf_calls       = 0u;

        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u,
            .enable_utility_lane = false,
            .prefill_chunk_active = 256u,
            .prefill_chunk_idle   = 256u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        int32_t t0[1024], t1[1024], vtok[180];
        for (int i = 0; i < 1024; i++) { t0[i] = 100 + i; t1[i] = 5000 + i; }
        for (int i = 0; i < 180; i++)  { vtok[i] = 9000 + i; }
        float img_embd[16];
        for (int i = 0; i < 16; i++) img_embd[i] = (float)(i + 1) * 0.25f;
        chonk_sched_image_span_t sp = {
            .pos = 32u, .n_tokens = 16u, .dim = 1u, .embds = img_embd,
        };

        rec_t rt0 = {0}, rt1 = {0}, rvis = {0};
        chonk_sched_req_t q0 = {
            .prompt_tokens = t0, .n_prompt = 1024u, .max_tokens = 2u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rt0,
        };
        chonk_sched_req_t q1 = {
            .prompt_tokens = t1, .n_prompt = 1024u, .max_tokens = 2u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rt1,
        };
        chonk_sched_req_t qv = {
            .prompt_tokens = vtok, .n_prompt = 180u, .max_tokens = 2u,
            .image_spans = &sp, .n_image_spans = 1u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rvis,
        };
        q0.sampler.temp = 0.0f; q1.sampler.temp = 0.0f; qv.sampler.temp = 0.0f;

        assert(chonk_sched_submit(sc, &q0, NULL) == CHONK_SCHED_OK);
        assert(chonk_sched_submit(sc, &q1, NULL) == CHONK_SCHED_OK);
        assert(chonk_sched_submit(sc, &qv, NULL) == CHONK_SCHED_OK);

        uint32_t step = 0, vis_done_step = 0, txt_both_done_step = 0;
        while (chonk_sched_step(sc) > 0) {
            step++;
            if (rvis.done && vis_done_step == 0u) vis_done_step = step;
            if (rt0.done && rt1.done && txt_both_done_step == 0u) txt_both_done_step = step;
        }
        assert(rvis.done && rt0.done && rt1.done);
        assert(g_batch_pf_calls > 0u);          /* text slots still ragged-batched! */
        assert(vis_done_step > 0u && vis_done_step < txt_both_done_step); /* vision NOT starved! */
        printf("  [PASS] S23: vision prefill not starved by >=2 concurrent text prefills (vis_step=%u < txt_step=%u, batch_calls=%u)\n",
               vis_done_step, txt_both_done_step, g_batch_pf_calls);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
    }

    /* ---- S24: Tiny-Prefill Express Pass (<=256 tok) + 1024 active chunk cap while decoding ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 4u, false);
        be.prefill_batch_slice = mb_prefill_batch_slice;
        g_batch_pf_calls    = 0u;
        g_batch_pf_max_b    = 0u;
        g_batch_pf_max_toks = 0u;

        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u,
            .enable_utility_lane = false,
            .prefill_chunk_active = 256u,
            .prefill_chunk_idle   = 2048u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        int32_t big0[3072], big1[3072], tiny[42];
        for (int i = 0; i < 3072; i++) { big0[i] = 1000 + i; big1[i] = 9000 + i; }
        for (int i = 0; i < 42; i++)   { tiny[i] = 20000 + i; }

        rec_t r_big0 = {0}, r_big1 = {0}, r_tiny = {0};
        chonk_sched_req_t q0 = {
            .prompt_tokens = big0, .n_prompt = 3072u, .max_tokens = 2u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r_big0,
        };
        chonk_sched_req_t q1 = {
            .prompt_tokens = big1, .n_prompt = 3072u, .max_tokens = 2u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r_big1,
        };
        chonk_sched_req_t qt = {
            .prompt_tokens = tiny, .n_prompt = 42u, .max_tokens = 4u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r_tiny,
        };
        q0.sampler.temp = 0.0f; q1.sampler.temp = 0.0f; qt.sampler.temp = 0.0f;

        assert(chonk_sched_submit(sc, &q0, NULL) == CHONK_SCHED_OK);
        assert(chonk_sched_submit(sc, &q1, NULL) == CHONK_SCHED_OK);
        assert(chonk_sched_submit(sc, &qt, NULL) == CHONK_SCHED_OK);

        /* Step 1 MUST run the 42-tok tiny express pass solo (emitting its 1st token immediately
         * with 0 ragged batch calls yet!). */
        assert(chonk_sched_step(sc) > 0);
        assert(r_tiny.n_toks == 1u);
        assert(g_batch_pf_calls == 0u);

        /* While r_tiny is decoding (max_tokens=4), ragged batches MUST cap at <= 1024 tok! */
        uint32_t max_toks_while_dec = 0u;
        while (!r_tiny.done) {
            uint32_t prev_max = g_batch_pf_max_toks;
            g_batch_pf_max_toks = 0u;
            assert(chonk_sched_step(sc) > 0);
            if (g_batch_pf_max_toks > max_toks_while_dec) {
                max_toks_while_dec = g_batch_pf_max_toks;
            }
            if (prev_max > g_batch_pf_max_toks) g_batch_pf_max_toks = prev_max;
        }
        assert(max_toks_while_dec > 0u && max_toks_while_dec <= 1024u);

        /* Once r_tiny finishes decoding, ragged batches return to full 2048 tok! */
        g_batch_pf_max_toks = 0u;
        while (chonk_sched_step(sc) > 0) {}
        assert(r_big0.done && r_big1.done && r_tiny.done);
        assert(g_batch_pf_max_toks == 2048u);
        printf("  [PASS] S24: tiny express pass (42 tok solo on step 1) + 1024 active cap (dec=%u idle=%u)\n",
               max_toks_while_dec, g_batch_pf_max_toks);

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
    }

    /* ---- S25: Fused mixed text+image prefill sweeps (1 sweep per mixed chunk + zero-copy full-image chunk) ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 4u, true);
        be.embd_dim              = 4u;
        be.embed_tokens          = mb_embed_tokens;
        be.slot_prefill_embd     = mb_prefill_embd;
        be.slot_mtp_prefill_embd = mb_mtp_prefill_embd;
        g_mm_mtp_embd_calls      = 0u;
        g_mm_mtp_embd_toks       = 0u;
        g_mm_embed_tok_calls     = 0u;

        chonk_sched_cfg_t cfg = {
            .n_main_slots = 4u,
            .enable_utility_lane = false,
            .prefill_chunk_active = 128u,
            .prefill_chunk_idle   = 128u,
            .enable_mtp = true,
            .mtp_k = 2u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        /* 300-tok prompt with image span [140..280) (140 image tokens):
         *   Chunk 1 [0..128):   pure text (NO image overlap -> normal text prefill)
         *   Chunk 2 [128..256): 12 text + 116 image -> FUSED into 1 slot_mtp_prefill_embd(128) call!
         *   Chunk 3 [256..300): 24 image + 20 text  -> FUSED into 1 slot_mtp_prefill_embd(44) call!
         * Total slot_mtp_prefill_embd calls MUST be 2 (128 + 44 = 172 tok), NOT 4! */
        int32_t tok[300];
        for (int i = 0; i < 300; i++) tok[i] = 10 + (i % 100);
        float img[140u * 4u];
        for (uint32_t i = 0; i < 140u * 4u; i++) img[i] = 0.25f * (float)(i & 7u);
        chonk_sched_image_span_t sp = { .pos = 140u, .n_tokens = 140u, .dim = 4u, .embds = img };

        rec_t rec = {0};
        chonk_sched_req_t rq = {
            .req_id = 2501u,
            .prompt_tokens = tok, .n_prompt = 300u, .max_tokens = 2u,
            .image_spans = &sp, .n_image_spans = 1u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rec,
        };
        rq.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(rec.done && rec.n_toks == 2u);
        assert(g_mm_mtp_embd_calls == 2u);
        assert(g_mm_mtp_embd_toks == 172u);
        assert(g_mm_embed_tok_calls == 2u); /* 12 text in chunk 2 + 20 text in chunk 3 */

        /* Zero-copy full-image chunk: 128-tok image covering [0..128) -> 0 embed_tokens calls! */
        g_mm_mtp_embd_calls  = 0u;
        g_mm_mtp_embd_toks   = 0u;
        g_mm_embed_tok_calls = 0u;
        chonk_sched_image_span_t sp_full = { .pos = 0u, .n_tokens = 128u, .dim = 4u, .embds = img };
        rec_t rec2 = {0};
        chonk_sched_req_t rq2 = {
            .req_id = 2502u,
            .prompt_tokens = tok, .n_prompt = 128u, .max_tokens = 1u,
            .image_spans = &sp_full, .n_image_spans = 1u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &rec2,
        };
        rq2.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq2, NULL) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(rec2.done && rec2.n_toks == 1u);
        assert(g_mm_mtp_embd_calls == 1u);
        assert(g_mm_mtp_embd_toks == 128u);
        assert(g_mm_embed_tok_calls == 0u);
        printf("  [PASS] S25: fused mixed text+image chunks (2 sweeps vs 4) + zero-copy full-image sweep\n");

        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
    }

    /* ---- S26: per-request MTP telemetry via chonk_sched_last_req_stats ---- */
    {
        mock_be_t mb; chonk_sched_backend_t be;
        init_mock(&mb, &be, 2u, true);
        chonk_sched_cfg_t cfg = {
            .n_main_slots = 2u,
            .enable_utility_lane = false,
            .enable_mtp = true,
            .mtp_k = 2u,
        };
        chonk_sched_t *sc = chonk_sched_create_with_backend(&be, &cfg);
        assert(sc != NULL);

        /* Capture last_req_stats after completion (mirrors chonky_server.c). */
        int32_t p1[8] = {10, 11, 12, 13, 14, 15, 16, 17};
        int32_t p2[8] = {20, 21, 22, 23, 24, 25, 26, 27};

        /* Solo request hitting max_tokens (hit_len path in emit_sampled_token). */
        rec_t r1 = {0};
        uint64_t id1 = 0;
        chonk_sched_req_t rq1 = {
            .prompt_tokens = p1, .n_prompt = 8u, .max_tokens = 10u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r1,
        };
        rq1.sampler.temp = 0.0f;
        assert(chonk_sched_submit(sc, &rq1, &id1) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r1.done && r1.n_toks == 10u && r1.reason == CHONK_FINISH_LENGTH);

        chonk_sched_req_stats_t rs1 = {0};
        assert(chonk_sched_last_req_stats(sc, id1, &rs1));
        assert(rs1.mtp_rounds >= 1u && rs1.mtp_drafted >= 1u &&
               rs1.mtp_accepted <= rs1.mtp_drafted);

        chonk_sched_stats_t gst1 = {0};
        chonk_sched_get_stats(sc, &gst1);
        assert(rs1.mtp_rounds == gst1.mtp_rounds);
        assert(rs1.mtp_drafted == gst1.mtp_drafted);
        assert(rs1.mtp_accepted == gst1.mtp_accepted);

        /* Non-matching req_id must return false and zero output. */
        chonk_sched_req_stats_t rs_miss = {99u, 99u, 99u};
        assert(!chonk_sched_last_req_stats(sc, id1 + 999u, &rs_miss));
        assert(rs_miss.mtp_rounds == 0u && rs_miss.mtp_drafted == 0u && rs_miss.mtp_accepted == 0u);

        /* Second solo request ending on stop token (finish_slot_with_cause path).
         * Pick a token from r1 that first appears at index >= 4 so MTP runs first. */
        int32_t stop_tok = -1;
        for (uint32_t k = 4u; k < r1.n_toks; k++) {
            bool seen_earlier = false;
            for (uint32_t j = 0; j < k; j++) {
                if (r1.toks[j] == r1.toks[k]) { seen_earlier = true; break; }
            }
            if (!seen_earlier) { stop_tok = r1.toks[k]; break; }
        }
        assert(stop_tok >= 0);

        rec_t r2 = {0};
        uint64_t id2 = 0;
        chonk_sched_req_t rq2 = {
            .prompt_tokens = p1, .n_prompt = 8u, .max_tokens = 32u,
            .lane = CHONK_LANE_MAIN, .sampler = chonk_sampler_params_default(),
            .on_token = on_tok, .user = &r2,
        };
        rq2.sampler.temp = 0.0f;
        rq2.stop_tokens[0] = stop_tok;
        rq2.n_stop_tokens  = 1u;
        (void)p2;
        assert(chonk_sched_submit(sc, &rq2, &id2) == CHONK_SCHED_OK);
        while (chonk_sched_step(sc) > 0) {}
        assert(r2.done && r2.reason == CHONK_FINISH_STOP);

        chonk_sched_req_stats_t rs2 = {0};
        assert(chonk_sched_last_req_stats(sc, id2, &rs2));
        chonk_sched_stats_t gst2 = {0};
        chonk_sched_get_stats(sc, &gst2);
        assert(rs2.mtp_rounds >= 1u && rs2.mtp_drafted >= 1u);
        assert(rs1.mtp_rounds + rs2.mtp_rounds == gst2.mtp_rounds);
        assert(rs1.mtp_drafted + rs2.mtp_drafted == gst2.mtp_drafted);
        assert(rs1.mtp_accepted + rs2.mtp_accepted == gst2.mtp_accepted);

        printf("  [PASS] S26: per-request MTP telemetry (length + stop paths match global deltas)\n");
        chonk_sched_destroy(sc);
        chonk_kv_pool_destroy(mb.kv_pool);
    }

    printf("test_scheduler: ALL 26 SCENARIOS PASSED\n");
    return 0;
}
