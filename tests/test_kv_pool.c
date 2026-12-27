/*
 * test_kv_pool.c — chonk_kv_pool gate: lazy slab growth/shrink, deterministic
 * partial-allocation rollback, hybrid checkpoint boundary alignment, image-pad
 * exclusion, and refcount-1-first LRU leaf eviction. Runs clean under
 * ASan + UBSan (gate_kv_chain.sh compiles with both sanitizers).
 */
#include "chonk_kv_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); \
    printf("\n"); failures++; } } while (0)

/* KV<->desk slab callback bookkeeping. */
static int g_slab_allocs, g_slab_frees;
static uint32_t g_last_free_slab;

static int slab_alloc_cb(uint32_t idx, void *ctx) {
    (void)idx; (void)ctx;
    g_slab_allocs++;
    return 0;
}
static void slab_free_cb(uint32_t idx, void *ctx) {
    (void)ctx;
    g_last_free_slab = idx;
    g_slab_frees++;
}
static chonk_kv_slab_callbacks_t CB = { slab_alloc_cb, slab_free_cb, NULL };

/* 1. Lazy slab growth & shrink: 0 slabs at create, 1025 pages grow exactly
 * two slabs; freeing slab 1's only page lets shrink hand it back while slab 0
 * stays warm. */
static void t_lazy_slabs(void) {
    chonk_kv_pool_t *p = chonk_kv_pool_create(&CB, CHONK_KV_MIN_WARM_SLABS);
    CHECK(p != NULL, "create");
    CHECK(chonk_kv_pool_n_slabs(p) == 0, "lazy start: %u slabs",
          chonk_kv_pool_n_slabs(p));

    static uint32_t pp[1025];
    CHECK(chonk_kv_pool_alloc_pages(p, 1025, pp) == CHONK_KV_OK, "alloc 1025");
    CHECK(chonk_kv_pool_n_slabs(p) == 2, "2 slabs: %u", chonk_kv_pool_n_slabs(p));
    CHECK(g_slab_allocs == 2, "slab_alloc twice: %d", g_slab_allocs);
    CHECK(chonk_kv_pool_alloc_free_pages(p) == 1023, "alloc_free 1023: %u",
          chonk_kv_pool_alloc_free_pages(p));
    CHECK(pp[1024] == 1024, "slab 1 holds page 1024: %u", pp[1024]);

    chonk_kv_pool_release(p, pp[1024]); /* empty slab 1 */
    g_slab_frees = 0;
    CHECK(chonk_kv_pool_shrink_idle_slabs(p) == 1, "shrunk 1");
    CHECK(g_slab_frees == 1 && g_last_free_slab == 1, "slab_free(1): %u/%d",
          g_last_free_slab, g_slab_frees);
    CHECK(chonk_kv_pool_n_slabs(p) == 1, "slab 0 stays warm");

    chonk_kv_pool_destroy(p); /* releases the warm slab too */
    CHECK(g_slab_frees == 2, "destroy freed warm slab: %d", g_slab_frees);
}

/* 2. Deterministic partial multi-page rollback: with the slab ceiling at 1,
 * a 10-page request against 4 free pages must fail cleanly and leak nothing. */
static void t_rollback(void) {
    chonk_kv_pool_t *p = chonk_kv_pool_create(&CB, CHONK_KV_MIN_WARM_SLABS);
    chonk_kv_pool_set_max_slabs(p, 1);

    static uint32_t pp[1020];
    CHECK(chonk_kv_pool_alloc_pages(p, 1020, pp) == CHONK_KV_OK, "alloc 1020");
    CHECK(chonk_kv_pool_alloc_free_pages(p) == 4, "4 free left: %u",
          chonk_kv_pool_alloc_free_pages(p));

    static uint32_t req[10];
    CHECK(chonk_kv_pool_alloc_pages(p, 10, req) == CHONK_KV_ENOSPC, "10 fails");
    CHECK(chonk_kv_pool_alloc_free_pages(p) == 4, "ZERO leaked: %u",
          chonk_kv_pool_alloc_free_pages(p));
    CHECK(chonk_kv_pool_n_slabs(p) == 1, "no slab stranded: %u",
          chonk_kv_pool_n_slabs(p));

    int held = 1;
    for (int i = 0; i < 1020; i++)
        if (chonk_kv_pool_page_refcount(p, pp[i]) != 1) held = 0;
    CHECK(held, "held pages intact at refcount 1");
    chonk_kv_pool_destroy(p);
}

/* 3. Hybrid checkpoint matching & the n_tokens-1 rule: ckpt 42 at page 2,
 * ckpt 99 at page 4. 256 tokens -> 3 full pages, best ckpt depth 2, align
 * 192; 257 tokens -> 4 pages, best ckpt depth 4 (id 99). */
static void t_ckpt_match(void) {
    chonk_kv_pool_t *p = chonk_kv_pool_create(&CB, CHONK_KV_MIN_WARM_SLABS);
    chonk_prefix_tree_t *t = chonk_prefix_tree_create(p);
    CHECK(t != NULL, "tree create");

    static int32_t toks[256];
    for (int i = 0; i < 256; i++) toks[i] = i + 1;
    uint32_t pp[4];
    CHECK(chonk_kv_pool_alloc_pages(p, 4, pp) == CHONK_KV_OK, "alloc 4");
    /* ckpt 42 lands on page 2 (depth 2); the full insert lands ckpt 99 on
     * the exact terminal page 4 (depth 4). */
    CHECK(chonk_prefix_insert(t, toks, 2, pp, NULL, true, 42) == CHONK_KV_OK, "ins 2");
    CHECK(chonk_prefix_insert(t, toks, 4, pp, NULL, true, 99) == CHONK_KV_OK, "ins 4");
    for (int i = 0; i < 4; i++) chonk_kv_pool_release(p, pp[i]);

    chonk_prefix_match_t m;
    CHECK(chonk_prefix_match(t, toks, 256, NULL, &m) == CHONK_KV_OK, "match 256");
    CHECK(m.matched_pages == 3, "255 -> 3 full pages: %u", m.matched_pages);
    CHECK(m.best_ckpt_pages == 2, "best_ckpt_pages 2: %u", m.best_ckpt_pages);
    CHECK(m.best_ckpt_id == 42, "best_ckpt_id 42: %llu",
          (unsigned long long)m.best_ckpt_id);
    CHECK(m.align_chunk_tokens == 192, "align 192: %u", m.align_chunk_tokens);
    chonk_prefix_match_free(&m);

    static int32_t toks257[257];
    memcpy(toks257, toks, sizeof(toks));
    toks257[256] = 9999; /* fresh suffix token */
    CHECK(chonk_prefix_match(t, toks257, 257, NULL, &m) == CHONK_KV_OK, "match 257");
    CHECK(m.matched_pages == 4, "257 -> 4 pages: %u", m.matched_pages);
    CHECK(m.best_ckpt_pages == 4, "best_ckpt_pages 4: %u", m.best_ckpt_pages);
    CHECK(m.best_ckpt_id == 99, "best_ckpt_id 99: %llu",
          (unsigned long long)m.best_ckpt_id);
    CHECK(m.align_chunk_tokens == 0, "matched == ckpt depth -> no align: %u",
          m.align_chunk_tokens);
    chonk_prefix_match_free(&m);

    chonk_prefix_tree_destroy(t);
    chonk_kv_pool_destroy(p);
}

/* 4. Image-pad exclusion: has_image_page[2] = true, image mask over page 2's
 * tokens -> pages 0..1 match, page 2+ is never matched and no checkpoint is
 * ever attached across the image. */
static void t_image_exclusion(void) {
    chonk_kv_pool_t *p = chonk_kv_pool_create(&CB, CHONK_KV_MIN_WARM_SLABS);
    chonk_prefix_tree_t *t = chonk_prefix_tree_create(p);

    static int32_t toks[256];
    for (int i = 0; i < 256; i++) toks[i] = i + 1;
    uint32_t pp[4];
    CHECK(chonk_kv_pool_alloc_pages(p, 4, pp) == CHONK_KV_OK, "alloc 4");
    static const uint8_t img_page[4] = { 0, 0, 1, 0 };
    CHECK(chonk_prefix_insert(t, toks, 4, pp, img_page, true, 55) == CHONK_KV_OK, "ins");
    for (int i = 0; i < 4; i++) chonk_kv_pool_release(p, pp[i]);

    static uint8_t mask[256];
    memset(mask, 0, sizeof(mask));
    for (uint32_t i = 2 * CHONK_KV_PAGE_TOKENS; i < 3 * CHONK_KV_PAGE_TOKENS; i++)
        mask[i] = 1; /* image tokens inside page 2 */

    chonk_prefix_match_t m;
    CHECK(chonk_prefix_match(t, toks, 256, mask, &m) == CHONK_KV_OK, "match");
    CHECK(m.matched_pages == 2, "pages 0..1 only: %u", m.matched_pages);
    CHECK(m.n_ppages == 2 && m.ppages[0] == pp[0] && m.ppages[1] == pp[1],
          "matched ppages are 0..1");
    CHECK(m.best_ckpt_pages == 0, "no ckpt across image: %u", m.best_ckpt_pages);
    chonk_prefix_match_free(&m);

    chonk_prefix_tree_destroy(t);
    chonk_kv_pool_destroy(p);
}

/* 5. Refcount-1-first LRU leaf eviction: branch A is held by an active slot
 * (refcount 2), branch B is idle with ckpt 77. evict_pages(2) must take ONLY
 * B (firing the ckpt spill callback) and leave A fully intact. */
static int g_ckpt_events;
static uint64_t g_ckpt_id;
static void ckpt_cb(uint64_t ckpt_id, void *ctx) {
    (void)ctx;
    g_ckpt_events++;
    g_ckpt_id = ckpt_id;
}

static void t_evict_refcount1(void) {
    chonk_kv_pool_t *p = chonk_kv_pool_create(&CB, CHONK_KV_MIN_WARM_SLABS);
    chonk_prefix_tree_t *t = chonk_prefix_tree_create(p);

    /* branch A: 2 pages (+1 fresh suffix token for the n_tokens-1 rule) */
    static int32_t ta[129];
    for (int i = 0; i < 128; i++) ta[i] = i + 1;
    ta[128] = 777;
    /* branch B: 1 idle page, distinct page 0, ckpt 77 at its terminal */
    static int32_t tb[65];
    for (int i = 0; i < 64; i++) tb[i] = 1000 + i;
    tb[64] = 888;

    uint32_t pa[2], pb[1];
    CHECK(chonk_kv_pool_alloc_pages(p, 2, pa) == CHONK_KV_OK, "alloc A");
    CHECK(chonk_kv_pool_alloc_pages(p, 1, pb) == CHONK_KV_OK, "alloc B");
    CHECK(chonk_prefix_insert(t, ta, 2, pa, NULL, false, 0) == CHONK_KV_OK, "ins A");
    CHECK(chonk_prefix_insert(t, tb, 1, pb, NULL, true, 77) == CHONK_KV_OK, "ins B");
    for (int i = 0; i < 2; i++) chonk_kv_pool_release(p, pa[i]);
    chonk_kv_pool_release(p, pb[0]);
    /* the active slot keeps holding branch A's pages */
    chonk_kv_pool_retain(p, pa[0]);
    chonk_kv_pool_retain(p, pa[1]);
    CHECK(chonk_kv_pool_page_refcount(p, pa[0]) == 2 &&
          chonk_kv_pool_page_refcount(p, pa[1]) == 2, "A shared (refcount 2)");
    CHECK(chonk_kv_pool_page_refcount(p, pb[0]) == 1, "B idle (refcount 1)");

    g_ckpt_events = 0;
    g_ckpt_id = 0;
    uint32_t freed = chonk_prefix_evict_pages(t, 2, ckpt_cb, NULL);
    CHECK(freed == 1, "ONLY B evicted: %u", freed);
    CHECK(g_ckpt_events == 1 && g_ckpt_id == 77, "on_evict_ckpt(77): %d/%llu",
          g_ckpt_events, (unsigned long long)g_ckpt_id);
    CHECK(chonk_kv_pool_page_refcount(p, pb[0]) == 0, "B page freed");
    CHECK(chonk_kv_pool_page_refcount(p, pa[0]) == 2, "A page 0 intact");
    CHECK(chonk_kv_pool_page_refcount(p, pa[1]) == 2, "A page 1 intact");

    chonk_prefix_match_t m;
    CHECK(chonk_prefix_match(t, ta, 129, NULL, &m) == CHONK_KV_OK, "match A");
    CHECK(m.matched_pages == 2, "A still fully matchable: %u", m.matched_pages);
    chonk_prefix_match_free(&m);
    CHECK(chonk_prefix_match(t, tb, 65, NULL, &m) == CHONK_KV_OK, "match B");
    CHECK(m.matched_pages == 0, "B gone from the tree");
    chonk_prefix_match_free(&m);

    /* drop the slot refs: branch A must now drain too */
    chonk_kv_pool_release(p, pa[0]);
    chonk_kv_pool_release(p, pa[1]);
    freed = chonk_prefix_evict_pages(t, 2, NULL, NULL);
    CHECK(freed == 2, "A drains after slot release: %u", freed);

    chonk_prefix_tree_destroy(t);
    chonk_kv_pool_destroy(p);
}

/* 6. chonk_prefix_retain_match pins every matched page in the pool so
 * eviction cannot reclaim them until the caller releases them. */
static void t_retain_match(void) {
    chonk_kv_pool_t *p = chonk_kv_pool_create(&CB, CHONK_KV_MIN_WARM_SLABS);
    chonk_prefix_tree_t *t = chonk_prefix_tree_create(p);

    static int32_t toks[129];
    for (int i = 0; i < 128; i++) toks[i] = 500 + i;
    toks[128] = 9999;

    uint32_t pp[2];
    CHECK(chonk_kv_pool_alloc_pages(p, 2, pp) == CHONK_KV_OK, "alloc 2");
    CHECK(chonk_prefix_insert(t, toks, 2, pp, NULL, true, 123) == CHONK_KV_OK, "ins 2");
    chonk_kv_pool_release(p, pp[0]);
    chonk_kv_pool_release(p, pp[1]);
    CHECK(chonk_kv_pool_page_refcount(p, pp[0]) == 1 &&
          chonk_kv_pool_page_refcount(p, pp[1]) == 1, "tree holds refcount 1");

    chonk_prefix_match_t m;
    CHECK(chonk_prefix_match(t, toks, 129, NULL, &m) == CHONK_KV_OK, "match 129");
    CHECK(m.matched_pages == 2 && m.n_ppages == 2, "matched 2 pages");

    /* Null-safe edge calls must be no-ops. */
    chonk_prefix_retain_match(NULL, &m);
    chonk_prefix_retain_match(t, NULL);

    /* Retaining the match raises refcount to 2 and blocks eviction. */
    chonk_prefix_retain_match(t, &m);
    CHECK(chonk_kv_pool_page_refcount(p, pp[0]) == 2 &&
          chonk_kv_pool_page_refcount(p, pp[1]) == 2, "retained refcount 2");
    CHECK(chonk_prefix_evict_pages(t, 2, NULL, NULL) == 0, "pinned pages not evicted");

    /* Releasing caller refs allows full eviction again. */
    for (uint32_t i = 0; i < m.n_ppages; i++) chonk_kv_pool_release(p, m.ppages[i]);
    chonk_prefix_match_free(&m);
    CHECK(chonk_prefix_evict_pages(t, 2, NULL, NULL) == 2, "evicted after release");

    chonk_prefix_tree_destroy(t);
    chonk_kv_pool_destroy(p);
}

int main(void) {
    t_lazy_slabs();
    t_rollback();
    t_ckpt_match();
    t_image_exclusion();
    t_evict_refcount1();
    t_retain_match();
    if (failures == 0) {
        printf("test_kv_pool: ALL PASS\n");
        return 0;
    }
    printf("test_kv_pool: %d failure(s)\n", failures);
    return 1;
}