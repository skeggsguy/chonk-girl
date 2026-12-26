/*
 * chonk_kv_pool.h — lazy slab-backed KV physical page pool + hybrid CoW
 * prefix tree for chonky-girl.
 *
 * Two cooperating structures:
 *
 *  1. chonk_kv_pool_t — a lazy slab allocator for KV physical pages. Logical
 *     page IDs are backed by grow-on-demand slabs of CHONK_KV_SLAB_PAGES
 *     pages (slab = ppage >> 10, local = ppage & 1023). Slabs are created on
 *     demand through caller-provided KV<->desk slab callbacks (so idle slabs
 *     can lend their RAM to the expert desk) and shrink back down to a warm
 *     floor between steps. Allocation packs into the lowest allocated slab
 *     first (O(1) per-slab freelist) and rolls back every page it already
 *     took if any later step fails (partial multi-page rollback at refcount
 *     0). Because global free-page counts also include not-yet-grown slabs,
 *     chonk_kv_pool_alloc_free_pages() exposes the free pages inside CURRENTLY
 *     ALLOCATED slabs so the scheduler can evict live-slab pages and retry
 *     before failing a request.
 *
 *  2. chonk_prefix_tree_t — a copy-on-write radix prefix tree whose nodes are
 *     full CHONK_KV_PAGE_TOKENS-token pages (exact tokens + hash + ppage +
 *     hybrid-checkpoint metadata + LRU stamp). Matching never shares or
 *     caches pages spanning image-pad tokens (multimodal CoW collision rule)
 *     and always leaves at least one fresh suffix token. Hybrid (GDP) models
 *     can only resume from checkpoint-bearing pages, so match reports the
 *     deepest checkpoint (best_ckpt_pages / best_ckpt_id) and the caller-side
 *     chunk alignment (align_chunk_tokens). Eviction destroys refcount-1 LRU
 *     leaves FIRST (never shared nodes whose ppage refcount > 1) and invokes
 *     the checkpoint callback so callers can spill to the cold shelf.
 *
 * Thread-safety: neither structure is internally locked; the scheduler is
 * single-threaded with respect to KV pool / prefix-tree mutation.
 */
#ifndef CHONK_KV_POOL_H
#define CHONK_KV_POOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* Geometry constants                                                  */
/* ------------------------------------------------------------------ */

/* Tokens per KV page (a page is the atomic CoW unit). */
#define CHONK_KV_PAGE_TOKENS   64u
/* Pages per slab: 1024 pages = 65,536 tokens per slab. */
#define CHONK_KV_SLAB_PAGES    1024u
/* Hard ceiling: 32 slabs = 2M tokens (NemoChonk's 1.4M unified pool needs
 * 22 slabs = 1,441,792 tokens). */
#define CHONK_KV_MAX_SLABS         32u
/* Default unified KV pool cap: 22 slabs = 1,441,792 tokens (~1.4M). */
#define CHONK_KV_DEFAULT_MAX_SLABS 22u
/* Default warm floor kept by chonk_kv_pool_shrink_idle_slabs(). */
#define CHONK_KV_MIN_WARM_SLABS 1u

/* Return codes. */
enum {
    CHONK_KV_OK     =  0,
    CHONK_KV_EINVAL = -1, /* bad arguments                          */
    CHONK_KV_ENOMEM = -2, /* internal allocation failed             */
    CHONK_KV_ENOSPC = -3, /* slab ceiling reached / backend refused */
};

/* ------------------------------------------------------------------ */
/* Lazy slab pool                                                      */
/* ------------------------------------------------------------------ */

/*
 * KV<->desk slab callbacks, passed at create time.
 *
 * slab_alloc(slab_idx, ctx): materialize slab `slab_idx` (0-based). Return 0
 *   on success, negative on OOM / capacity ceiling.
 * slab_free(slab_idx, ctx): release a slab previously materialized (called
 *   when shrinking empty slabs down to min_warm_slabs and at destroy).
 */
typedef struct {
    int  (*slab_alloc)(uint32_t slab_idx, void *ctx);
    void (*slab_free)(uint32_t slab_idx, void *ctx);
    void *ctx;
} chonk_kv_slab_callbacks_t;

typedef struct chonk_kv_pool chonk_kv_pool_t;

/*
 * Create an EMPTY pool (no slabs materialized — fully lazy). `min_warm_slabs`
 * is the warm floor kept by chonk_kv_pool_shrink_idle_slabs() (use
 * CHONK_KV_MIN_WARM_SLABS for the default 1-slab floor). Returns NULL on
 * allocation failure.
 */
chonk_kv_pool_t *chonk_kv_pool_create(const chonk_kv_slab_callbacks_t *cbs,
                                      uint32_t min_warm_slabs);

/*
 * Destroy the pool: every still-materialized slab is released through
 * slab_free (highest index first), then all bookkeeping is freed.
 */
void chonk_kv_pool_destroy(chonk_kv_pool_t *pool);

/*
 * Deterministic test hook: lower (or raise, up to CHONK_KV_MAX_SLABS) the
 * slab ceiling so Tier 1 tests can trigger mid-allocation failure cleanly.
 * Never lowers below the number of currently allocated slabs.
 */
void chonk_kv_pool_set_max_slabs(chonk_kv_pool_t *pool, uint32_t max_slabs);

/* Number of currently materialized slabs. */
uint32_t chonk_kv_pool_n_slabs(const chonk_kv_pool_t *pool);

/* Refcount of one physical page (0 = free / never allocated). */
uint32_t chonk_kv_pool_page_refcount(const chonk_kv_pool_t *pool, uint32_t ppage);

/*
 * Free pages inside CURRENTLY ALLOCATED slabs only (immediately usable
 * without growing). Distinct from chonk_kv_pool_total_free_pages(), which
 * also counts the full capacity of not-yet-grown slabs up to the ceiling.
 */
uint32_t chonk_kv_pool_alloc_free_pages(const chonk_kv_pool_t *pool);

/* Total free pages: alloc-free plus un-grown slab capacity up to the ceiling. */
uint32_t chonk_kv_pool_total_free_pages(const chonk_kv_pool_t *pool);

/*
 * Allocate `count` physical pages into out_ppages (caller-sized array).
 * Packs into the lowest allocated slab first (O(1) per-slab freelist) and
 * grows a new slab only when the existing ones cannot satisfy the request.
 * On ANY failure midway, every page already allocated [0..i-1] is rolled
 * back to free with refcount 0 (no leaks, no pinned slabs). Returns CHONK_KV_OK
 * or a negative code (CHONK_KV_ENOSPC on ceiling / backend refusal).
 */
int chonk_kv_pool_alloc_pages(chonk_kv_pool_t *pool, uint32_t count,
                              uint32_t *out_ppages);

/*
 * Retain / release one physical page. release() frees the page (returns it
 * to its slab's freelist) when the refcount hits 0. Both ignore out-of-range
 * pages and refuse to underflow / retain free pages.
 */
void chonk_kv_pool_retain(chonk_kv_pool_t *pool, uint32_t ppage);
void chonk_kv_pool_release(chonk_kv_pool_t *pool, uint32_t ppage);

/*
 * Shrink: free completely-empty trailing slabs through slab_free (so the
 * expert desk can reclaim the RAM), keeping at least `min_warm_slabs`
 * materialized. Returns the number of slabs freed.
 */
uint32_t chonk_kv_pool_shrink_idle_slabs(chonk_kv_pool_t *pool);

/* ------------------------------------------------------------------ */
/* Hybrid CoW prefix tree                                              */
/* ------------------------------------------------------------------ */

typedef struct chonk_prefix_tree chonk_prefix_tree_t;

/*
 * Result of chonk_prefix_match(). `ppages` holds the ppage of every matched
 * tree page (dynamic array owned by the match; release with
 * chonk_prefix_match_free()). Nothing is retained by the match itself: call
 * chonk_prefix_retain_match() to pin the matched pages for the caller.
 *
 *   matched_pages     — total matching tree pages (full 64-token pages).
 *   best_ckpt_pages   — depth of the deepest matched node with has_ckpt.
 *   best_ckpt_id      — checkpoint id of that node (0 when none).
 *   align_chunk_tokens— matched_pages * CHONK_KV_PAGE_TOKENS when
 *                       matched_pages > best_ckpt_pages (the caller must end
 *                       the first prefill chunk there and save a checkpoint
 *                       at that boundary), else 0.
 */
typedef struct {
    uint32_t *ppages;
    uint32_t  n_ppages;          /* == matched_pages */
    uint32_t  matched_pages;
    uint32_t  best_ckpt_pages;
    uint64_t  best_ckpt_id;
    uint32_t  align_chunk_tokens;
} chonk_prefix_match_t;

/*
 * Create / destroy a prefix tree bound to a KV pool (the tree retains every
 * ppage it inserts and releases it on eviction / destroy).
 */
chonk_prefix_tree_t *chonk_prefix_tree_create(chonk_kv_pool_t *pool);
void chonk_prefix_tree_destroy(chonk_prefix_tree_t *tree);

/*
 * Match `tokens` (n_tokens entries) against the tree.
 *
 * Rules:
 *  - matches AT MOST n_tokens - 1 tokens: at least one fresh suffix token
 *    always remains so first-token logits are produced without mutating
 *    shared CoW pages;
 *  - stops strictly before any page where has_image_mask (per-token, may be
 *    NULL) is true — never shares/caches pages spanning image tokens;
 *  - touches (LRU-refreshes) every matched node.
 *
 * Fills *out (see chonk_prefix_match_t). Returns CHONK_KV_OK or negative.
 */
int chonk_prefix_match(chonk_prefix_tree_t *tree, const int32_t *tokens,
                       uint32_t n_tokens, const uint8_t *has_image_mask,
                       chonk_prefix_match_t *out);

/* Retain every ppage reported by a match (caller pins the shared pages). */
void chonk_prefix_retain_match(chonk_prefix_tree_t *tree,
                               const chonk_prefix_match_t *m);

/* Free the dynamic ppage array inside a match result. */
void chonk_prefix_match_free(chonk_prefix_match_t *m);

/*
 * Insert `n_pages` full pages (tokens = n_pages * CHONK_KV_PAGE_TOKENS
 * int32s, ppages the matching physical pages). Each newly created node
 * retains its ppage (the tree owns one reference). `has_image_page` (per-page,
 * may be NULL) marks pages spanning image-pad tokens.
 *
 * A checkpoint is attached ONLY when insertion reaches the exact terminal
 * page (cur != root && reached == n_pages) and never across image pages (any
 * image page in the inserted chain refuses the attach).
 * Returns CHONK_KV_OK or negative.
 */
int chonk_prefix_insert(chonk_prefix_tree_t *tree, const int32_t *tokens,
                        uint32_t n_pages, const uint32_t *ppages,
                        const uint8_t *has_image_page,
                        bool attach_ckpt, uint64_t ckpt_id);

/* Clear a checkpoint tag on the exact `n_pages` terminal node if it still
 * matches `ckpt_id` (used when replacing a request's prefill-only L1 entry
 * in-place with its longer end-of-decode checkpoint). */
void chonk_prefix_clear_ckpt(chonk_prefix_tree_t *tree, const int32_t *tokens,
                             uint32_t n_pages, uint64_t ckpt_id);

/* Prune all leaf nodes (and newly exposed un-checkpointed parent leaves)
 * that have !has_ckpt and refcount == 1. Returns number of pages released. */
uint32_t chonk_prefix_prune_dead_leaves(chonk_prefix_tree_t *tree);

/*
 * Evict toward `target_free` freed pages: refcount-1 LRU leaves FIRST (a leaf
 * whose ppage refcount == 1, i.e. only the tree holds it). Shared nodes
 * (ppage refcount > 1) are NEVER destroyed. Whenever a checkpoint-bearing
 * node is evicted, on_evict_ckpt(ckpt_id, ctx) fires so the caller can spill
 * the checkpoint to the cold shelf. Returns the number of pages evicted
 * (may be < target_free when nothing more is safely evictable — the caller
 * then falls through to idle-slot eviction).
 */
uint32_t chonk_prefix_evict_pages(chonk_prefix_tree_t *tree, uint32_t target_free,
                                  void (*on_evict_ckpt)(uint64_t ckpt_id, void *ctx),
                                  void *ctx);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_KV_POOL_H */