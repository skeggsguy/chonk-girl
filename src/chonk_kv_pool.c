/*
 * chonk_kv_pool.c — lazy slab-backed KV physical page pool + hybrid CoW
 * prefix tree for chonky-girl. See chonk_kv_pool.h for the contract.
 *
 * Slab math: slab = ppage >> 10, local = ppage & 1023 (CHONK_KV_SLAB_PAGES
 * is a power of two). Allocation packs into the lowest allocated slab first;
 * a new slab grows only when every existing slab is exhausted; any failure
 * midway rolls back all pages taken so far at refcount 0.
 *
 * Prefix tree: nodes are full 64-token pages keyed by content hash (verified
 * with an exact memcmp, so hash collisions can never alias two pages). The
 * tree retains one reference per inserted ppage; eviction destroys
 * refcount-1 LRU leaves first and never touches shared (refcount > 1) pages.
 */
#include "chonk_kv_pool.h"

#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Slab pool internals                                                 */
/* ------------------------------------------------------------------ */

/* One slab: LIFO freelist of local page ids. free_top == CHONK_KV_SLAB_PAGES
 * means the slab is completely empty (every page free). Invariant: a page is
 * on the freelist iff its refcount is 0, and off it iff refcount >= 1. */
typedef struct {
    uint32_t free_top;
    uint16_t free_stack[CHONK_KV_SLAB_PAGES];
} kv_slab_t;

struct chonk_kv_pool {
    chonk_kv_slab_callbacks_t cbs;
    uint32_t n_slabs;                  /* materialized slabs: [0, n_slabs)   */
    uint32_t min_warm_slabs;           /* warm floor for shrink              */
    uint32_t max_slabs;                /* ceiling (test hook can lower)      */
    kv_slab_t slabs[CHONK_KV_MAX_SLABS];
    uint16_t *refcount;                /* [CHONK_KV_MAX_SLABS * SLAB_PAGES]  */
};

/* Return one page to its slab freelist at refcount 0. ppage must be inside
 * an allocated slab. */
static void kv_page_free_internal(chonk_kv_pool_t *pool, uint32_t ppage) {
    const uint32_t s = ppage >> 10;
    const uint16_t local = (uint16_t)(ppage & (CHONK_KV_SLAB_PAGES - 1));
    kv_slab_t *slab = &pool->slabs[s];
    pool->refcount[ppage] = 0;
    slab->free_stack[slab->free_top++] = local;
}

/* Take one page off slab s's freelist at refcount 1. */
static void kv_page_take_internal(chonk_kv_pool_t *pool, uint32_t s,
                                  uint32_t *out_ppage) {
    kv_slab_t *slab = &pool->slabs[s];
    const uint32_t ppage = (s << 10) | slab->free_stack[--slab->free_top];
    pool->refcount[ppage] = 1;
    *out_ppage = ppage;
}

/* Materialize a freshly grown slab: every page free. The freelist is
 * initialized so LIFO pops hand pages out in ASCENDING order (deterministic,
 * cache-friendly sequential packing). */
static void kv_slab_init(kv_slab_t *slab) {
    slab->free_top = CHONK_KV_SLAB_PAGES;
    for (uint32_t i = 0; i < CHONK_KV_SLAB_PAGES; i++) {
        slab->free_stack[i] = (uint16_t)(CHONK_KV_SLAB_PAGES - 1 - i);
    }
}

chonk_kv_pool_t *chonk_kv_pool_create(const chonk_kv_slab_callbacks_t *cbs,
                                      uint32_t min_warm_slabs) {
    chonk_kv_pool_t *pool = calloc(1, sizeof(*pool));
    if (!pool) {
        return NULL;
    }
    if (cbs) {
        pool->cbs = *cbs;
    }
    pool->min_warm_slabs = min_warm_slabs;
    pool->max_slabs = CHONK_KV_MAX_SLABS;
    pool->refcount = calloc((size_t)CHONK_KV_MAX_SLABS * CHONK_KV_SLAB_PAGES,
                            sizeof(*pool->refcount));
    if (!pool->refcount) {
        free(pool);
        return NULL;
    }
    /* Fully lazy: no slabs materialized here. */
    return pool;
}

void chonk_kv_pool_destroy(chonk_kv_pool_t *pool) {
    if (!pool) {
        return;
    }
    /* Release every materialized slab, highest index first (teardown order). */
    for (uint32_t s = pool->n_slabs; s-- > 0;) {
        if (pool->cbs.slab_free) {
            pool->cbs.slab_free(s, pool->cbs.ctx);
        }
    }
    free(pool->refcount);
    free(pool);
}

void chonk_kv_pool_set_max_slabs(chonk_kv_pool_t *pool, uint32_t max_slabs) {
    if (!pool) {
        return;
    }
    if (max_slabs > CHONK_KV_MAX_SLABS) {
        max_slabs = CHONK_KV_MAX_SLABS;
    }
    if (max_slabs < pool->n_slabs) {
        max_slabs = pool->n_slabs; /* never strand allocated slabs */
    }
    pool->max_slabs = max_slabs;
}

uint32_t chonk_kv_pool_n_slabs(const chonk_kv_pool_t *pool) {
    return pool ? pool->n_slabs : 0;
}

uint32_t chonk_kv_pool_page_refcount(const chonk_kv_pool_t *pool, uint32_t ppage) {
    if (!pool || ppage >= (uint32_t)CHONK_KV_MAX_SLABS * CHONK_KV_SLAB_PAGES) {
        return 0;
    }
    return pool->refcount[ppage];
}

uint32_t chonk_kv_pool_alloc_free_pages(const chonk_kv_pool_t *pool) {
    if (!pool) {
        return 0;
    }
    uint32_t n = 0;
    for (uint32_t s = 0; s < pool->n_slabs; s++) {
        n += pool->slabs[s].free_top;
    }
    return n;
}

uint32_t chonk_kv_pool_total_free_pages(const chonk_kv_pool_t *pool) {
    if (!pool) {
        return 0;
    }
    /* Free pages inside live slabs PLUS the full capacity of the not-yet-grown
     * slabs up to the current ceiling (the "global" free-page count). */
    return chonk_kv_pool_alloc_free_pages(pool) +
           (pool->max_slabs - pool->n_slabs) * CHONK_KV_SLAB_PAGES;
}

int chonk_kv_pool_alloc_pages(chonk_kv_pool_t *pool, uint32_t count,
                              uint32_t *out_ppages) {
    if (!pool || !out_ppages) {
        return CHONK_KV_EINVAL;
    }
    if (count == 0) {
        return CHONK_KV_OK;
    }

    uint32_t got = 0;

    /* 1) Pack into the lowest allocated slabs first (scan ALL of them before
     *    growing — growing first would strand empty slabs). */
    for (uint32_t s = 0; s < pool->n_slabs && got < count; s++) {
        kv_slab_t *slab = &pool->slabs[s];
        while (slab->free_top > 0 && got < count) {
            kv_page_take_internal(pool, s, &out_ppages[got++]);
        }
    }

    /* 2) Grow new slabs only when the existing ones cannot satisfy us. */
    while (got < count) {
        if (pool->n_slabs >= pool->max_slabs) {
            /* Ceiling hit: roll back every page taken so far at refcount 0
             * so nothing leaks and no slab stays pinned. */
            for (uint32_t i = 0; i < got; i++) {
                kv_page_free_internal(pool, out_ppages[i]);
            }
            return CHONK_KV_ENOSPC;
        }
        const uint32_t s = pool->n_slabs;
        const int rc = pool->cbs.slab_alloc
                           ? pool->cbs.slab_alloc(s, pool->cbs.ctx)
                           : CHONK_KV_OK;
        if (rc != 0) {
            for (uint32_t i = 0; i < got; i++) {
                kv_page_free_internal(pool, out_ppages[i]);
            }
            return rc < 0 ? rc : CHONK_KV_ENOSPC;
        }
        pool->n_slabs = s + 1;
        kv_slab_init(&pool->slabs[s]);
        while (pool->slabs[s].free_top > 0 && got < count) {
            kv_page_take_internal(pool, s, &out_ppages[got++]);
        }
    }
    return CHONK_KV_OK;
}

void chonk_kv_pool_retain(chonk_kv_pool_t *pool, uint32_t ppage) {
    if (!pool || ppage >= (uint32_t)CHONK_KV_MAX_SLABS * CHONK_KV_SLAB_PAGES) {
        return;
    }
    /* Retaining a free page is a caller bug; ignore it rather than corrupt
     * the freelist invariant. */
    if (pool->refcount[ppage] == 0) {
        return;
    }
    pool->refcount[ppage]++;
}

void chonk_kv_pool_release(chonk_kv_pool_t *pool, uint32_t ppage) {
    if (!pool || ppage >= (uint32_t)CHONK_KV_MAX_SLABS * CHONK_KV_SLAB_PAGES) {
        return;
    }
    if (pool->refcount[ppage] == 0) {
        return; /* no underflow */
    }
    if (--pool->refcount[ppage] == 0) {
        kv_page_free_internal(pool, ppage);
    }
}

uint32_t chonk_kv_pool_shrink_idle_slabs(chonk_kv_pool_t *pool) {
    if (!pool) {
        return 0;
    }
    /* Only trailing slabs can be freed: ppage ids encode the slab index, so
     * freeing a mid slab would invalidate live pages above it. Scan down from
     * the top while the trailing slab is completely empty and the warm floor
     * allows it. */
    uint32_t freed = 0;
    while (pool->n_slabs > pool->min_warm_slabs) {
        const uint32_t s = pool->n_slabs - 1;
        if (pool->slabs[s].free_top != CHONK_KV_SLAB_PAGES) {
            break; /* trailing slab still holds live pages */
        }
        if (pool->cbs.slab_free) {
            pool->cbs.slab_free(s, pool->cbs.ctx);
        }
        pool->n_slabs = s;
        freed++;
    }
    return freed;
}

/* ------------------------------------------------------------------ */
/* Hybrid CoW prefix tree                                              */
/* ------------------------------------------------------------------ */

typedef struct kv_prefix_node {
    struct kv_prefix_node *parent;
    struct kv_prefix_node *first_child;   /* head of children            */
    struct kv_prefix_node *next_sibling;  /* next child of the same parent */
    int32_t  tokens[CHONK_KV_PAGE_TOKENS];
    uint64_t hash;
    uint32_t ppage;
    bool     has_ckpt;
    uint64_t ckpt_id;
    uint64_t last_used_seq;
} kv_prefix_node_t;

struct chonk_prefix_tree {
    chonk_kv_pool_t *pool;
    kv_prefix_node_t *root;            /* sentinel: no tokens / ppage */
    uint64_t seq;
};

/* FNV-1a over the exact 64 tokens. Nodes are only ever accepted on a hash
 * match AND a full memcmp, so collisions can never alias two pages. */
static uint64_t kv_prefix_page_hash(const int32_t *tokens) {
    uint64_t h = UINT64_C(0xcbf29ce484222325);
    const uint8_t *b = (const uint8_t *)tokens;
    for (size_t i = 0; i < sizeof(int32_t) * CHONK_KV_PAGE_TOKENS; i++) {
        h ^= b[i];
        h *= UINT64_C(0x100000001b3);
    }
    return h;
}

/* Find the child of `parent` holding exactly this 64-token page. */
static kv_prefix_node_t *kv_prefix_find_child(const kv_prefix_node_t *parent,
                                              const int32_t *tokens,
                                              uint64_t hash) {
    for (const kv_prefix_node_t *c = parent->first_child; c;
         c = c->next_sibling) {
        if (c->hash == hash &&
            memcmp(c->tokens, tokens, sizeof(c->tokens)) == 0) {
            return (kv_prefix_node_t *)c;
        }
    }
    return NULL;
}

/* Iterative DFS (explicit stack: tree depth can reach the full slab ceiling)
 * returning the LRU leaf whose ppage refcount == 1 (only the tree holds it),
 * or NULL when nothing is safely evictable. Shared leaves (refcount > 1) and
 * inner nodes are never candidates. When dead_only is true, checkpoint-bearing
 * leaves are excluded so they can be pruned without spilling their checkpoints. */
static kv_prefix_node_t *kv_prefix_lru_evictable_leaf(chonk_prefix_tree_t *tree,
                                                       bool dead_only) {
    kv_prefix_node_t **stack = malloc(64 * sizeof(*stack));
    if (!stack) {
        return NULL;
    }
    size_t cap = 64, len = 0;
    kv_prefix_node_t *best = NULL;

    stack[len++] = tree->root;
    while (len > 0) {
        kv_prefix_node_t *node = stack[--len];

        if (node != tree->root && node->first_child == NULL &&
            (!dead_only || !node->has_ckpt) &&
            chonk_kv_pool_page_refcount(tree->pool, node->ppage) == 1 &&
            (!best || node->last_used_seq < best->last_used_seq)) {
            best = node;
        }

        for (kv_prefix_node_t *c = node->first_child; c;
             c = c->next_sibling) {
            if (len == cap) {
                const size_t ncap = cap * 2;
                kv_prefix_node_t **ns = realloc(stack, ncap * sizeof(*ns));
                if (!ns) {
                    free(stack);
                    return best; /* best effort: evict what we found */
                }
                stack = ns;
                cap = ncap;
            }
            stack[len++] = c;
        }
    }
    free(stack);
    return best;
}

chonk_prefix_tree_t *chonk_prefix_tree_create(chonk_kv_pool_t *pool) {
    if (!pool) {
        return NULL;
    }
    chonk_prefix_tree_t *tree = calloc(1, sizeof(*tree));
    if (!tree) {
        return NULL;
    }
    tree->root = calloc(1, sizeof(*tree->root));
    if (!tree->root) {
        free(tree);
        return NULL;
    }
    tree->pool = pool;
    return tree;
}

void chonk_prefix_tree_destroy(chonk_prefix_tree_t *tree) {
    if (!tree) {
        return;
    }
    /* Iterative post-order: release every tree-owned page ref, then free the
     * nodes. Order is irrelevant (refcounts are independent per page). */
    kv_prefix_node_t **stack = NULL;
    size_t cap = 0, len = 0;
    stack = malloc(64 * sizeof(*stack));
    if (stack) {
        cap = 64;
        len = 1;
        stack[0] = tree->root;
        while (len > 0) {
            kv_prefix_node_t *node = stack[--len];
            for (kv_prefix_node_t *c = node->first_child; c;
                 c = c->next_sibling) {
                if (len + 1 > cap) {
                    const size_t ncap = cap * 2;
                    kv_prefix_node_t **ns = realloc(stack, ncap * sizeof(*ns));
                    if (!ns) {
                        break; /* leak-safe bail: best effort teardown */
                    }
                    stack = ns;
                    cap = ncap;
                }
                stack[len++] = c;
            }
            if (node != tree->root) {
                chonk_kv_pool_release(tree->pool, node->ppage);
                free(node);
            }
        }
    }
    free(tree->root);
    free(stack);
    free(tree);
}

int chonk_prefix_match(chonk_prefix_tree_t *tree, const int32_t *tokens,
                       uint32_t n_tokens, const uint8_t *has_image_mask,
                       chonk_prefix_match_t *out) {
    if (!tree || !tokens || !out) {
        return CHONK_KV_EINVAL;
    }
    memset(out, 0, sizeof(*out));

    const uint64_t seq = ++tree->seq;
    /* At most n_tokens - 1 tokens may match: one fresh suffix token always
     * remains so first-token logits come from a cold, unshared tail. */
    const uint32_t max_match = n_tokens > 0 ? n_tokens - 1 : 0;

    kv_prefix_node_t *cur = tree->root;
    uint32_t cap = 0; /* capacity of out->ppages (local; count lands in out) */
    for (uint32_t page = 0;; page++) {
        const uint32_t base = page * CHONK_KV_PAGE_TOKENS;
        if (base >= n_tokens) {
            break;
        }
        /* Stop strictly before any page spanning image-pad tokens: different
         * images produce identical <image> token ids, so such pages must
         * never be shared or cached. */
        if (has_image_mask) {
            bool image = false;
            const uint32_t end = base + CHONK_KV_PAGE_TOKENS < n_tokens
                                     ? base + CHONK_KV_PAGE_TOKENS
                                     : n_tokens;
            for (uint32_t t = base; t < end; t++) {
                if (has_image_mask[t]) {
                    image = true;
                    break;
                }
            }
            if (image) {
                break;
            }
        }
        /* A matched page must be a FULL page that still leaves the fresh
         * suffix intact (base + 64 <= n_tokens - 1). */
        if (base + CHONK_KV_PAGE_TOKENS > max_match) {
            break;
        }

        const uint64_t h = kv_prefix_page_hash(tokens + base);
        kv_prefix_node_t *child = kv_prefix_find_child(cur, tokens + base, h);
        if (!child) {
            break;
        }

        cur = child;
        cur->last_used_seq = seq; /* LRU touch */

        /* Append the matched ppage (dynamic array owned by the match). */
        if (out->n_ppages == cap) {
            const uint32_t ncap = cap ? cap * 2 : 8;
            uint32_t *np = realloc(out->ppages, ncap * sizeof(*np));
            if (!np) {
                chonk_prefix_match_free(out);
                return CHONK_KV_ENOMEM;
            }
            out->ppages = np;
            cap = ncap;
        }
        out->ppages[out->n_ppages++] = cur->ppage;

        /* Deepest checkpoint-bearing matched node wins (hybrid GDP layers
         * can only resume from checkpoints). */
        if (cur->has_ckpt && out->n_ppages > out->best_ckpt_pages) {
            out->best_ckpt_pages = out->n_ppages;
            out->best_ckpt_id = cur->ckpt_id;
        }
    }

    out->matched_pages = out->n_ppages; /* final count (capacity -> count) */
    /* Hybrid checkpoint alignment: when we matched further than the deepest
     * existing checkpoint, the first prefill chunk must end at the shared
     * boundary (matched_pages * PAGE_TOKENS) and save a checkpoint there. */
    out->align_chunk_tokens =
        out->n_ppages > out->best_ckpt_pages
            ? out->n_ppages * CHONK_KV_PAGE_TOKENS
            : 0;
    return CHONK_KV_OK;
}

void chonk_prefix_retain_match(chonk_prefix_tree_t *tree,
                               const chonk_prefix_match_t *m) {
    if (!tree || !m) {
        return;
    }
    for (uint32_t i = 0; i < m->n_ppages; i++) {
        chonk_kv_pool_retain(tree->pool, m->ppages[i]);
    }
}

void chonk_prefix_match_free(chonk_prefix_match_t *m) {
    if (!m) {
        return;
    }
    free(m->ppages);
    m->ppages = NULL;
    m->n_ppages = 0;
    m->matched_pages = 0;
    m->best_ckpt_pages = 0;
    m->best_ckpt_id = 0;
    m->align_chunk_tokens = 0;
}

int chonk_prefix_insert(chonk_prefix_tree_t *tree, const int32_t *tokens,
                        uint32_t n_pages, const uint32_t *ppages,
                        const uint8_t *has_image_page,
                        bool attach_ckpt, uint64_t ckpt_id) {
    if (!tree) {
        return CHONK_KV_EINVAL;
    }
    if (n_pages == 0) {
        return CHONK_KV_OK;
    }
    if (!tokens || !ppages) {
        return CHONK_KV_EINVAL;
    }

    const uint64_t seq = ++tree->seq;
    kv_prefix_node_t *cur = tree->root;
    uint32_t reached = 0;

    for (uint32_t i = 0; i < n_pages; i++) {
        const int32_t *page_tokens = tokens + (size_t)i * CHONK_KV_PAGE_TOKENS;
        const uint64_t h = kv_prefix_page_hash(page_tokens);
        kv_prefix_node_t *child = kv_prefix_find_child(cur, page_tokens, h);
        if (!child) {
            child = calloc(1, sizeof(*child));
            if (!child) {
                return CHONK_KV_ENOMEM;
            }
            memcpy(child->tokens, page_tokens, sizeof(child->tokens));
            child->hash = h;
            child->ppage = ppages[i];
            child->parent = cur;
            chonk_kv_pool_retain(tree->pool, ppages[i]); /* tree owns one ref */
            child->next_sibling = cur->first_child;
            cur->first_child = child;
        }
        child->last_used_seq = seq; /* LRU touch on reuse too */
        cur = child;
        reached = i + 1;
    }

    /* Checkpoint ONLY at the exact terminal page (never at the root sentinel)
     * and never across image pages: a checkpoint whose span contains an
     * image-pad page is unsafe to resume (multimodal CoW collisions), so any
     * image page in the inserted chain refuses the attach. */
    if (attach_ckpt && cur != tree->root && reached == n_pages) {
        bool spans_image = false;
        if (has_image_page) {
            for (uint32_t i = 0; i < n_pages; i++) {
                if (has_image_page[i]) {
                    spans_image = true;
                    break;
                }
            }
        }
        if (!spans_image) {
            cur->has_ckpt = true;
            cur->ckpt_id = ckpt_id;
        }
    }
    return CHONK_KV_OK;
}

/* Unlink a leaf node from its parent's child list. */
static void kv_prefix_unlink(kv_prefix_node_t *node);

void chonk_prefix_clear_ckpt(chonk_prefix_tree_t *tree, const int32_t *tokens,
                             uint32_t n_pages, uint64_t ckpt_id) {
    if (!tree || !tokens || n_pages == 0 || ckpt_id == 0) {
        return;
    }
    kv_prefix_node_t *cur = tree->root;
    for (uint32_t i = 0; i < n_pages; i++) {
        const int32_t *page_tokens = tokens + (size_t)i * CHONK_KV_PAGE_TOKENS;
        const uint64_t h = kv_prefix_page_hash(page_tokens);
        kv_prefix_node_t *child = kv_prefix_find_child(cur, page_tokens, h);
        if (!child) {
            return;
        }
        cur = child;
    }
    if (cur != tree->root && cur->has_ckpt && cur->ckpt_id == ckpt_id) {
        cur->has_ckpt = false;
        cur->ckpt_id = 0;

        kv_prefix_node_t *node = cur;
        while (node != tree->root && node->first_child == NULL && !node->has_ckpt &&
               chonk_kv_pool_page_refcount(tree->pool, node->ppage) == 1u) {
            kv_prefix_node_t *parent = node->parent;
            kv_prefix_unlink(node);
            chonk_kv_pool_release(tree->pool, node->ppage);
            free(node);
            node = parent;
        }
    }
}

uint32_t chonk_prefix_prune_dead_leaves(chonk_prefix_tree_t *tree) {
    if (!tree) {
        return 0u;
    }
    uint32_t freed = 0u;
    for (;;) {
        kv_prefix_node_t *leaf = kv_prefix_lru_evictable_leaf(tree, true);
        if (!leaf) {
            break;
        }
        kv_prefix_unlink(leaf);
        chonk_kv_pool_release(tree->pool, leaf->ppage);
        free(leaf);
        freed++;
    }
    return freed;
}

/* Unlink a leaf node from its parent's child list. */
static void kv_prefix_unlink(kv_prefix_node_t *node) {
    kv_prefix_node_t *parent = node->parent;
    if (!parent) {
        return;
    }
    kv_prefix_node_t **link = &parent->first_child;
    while (*link && *link != node) {
        link = &(*link)->next_sibling;
    }
    if (*link == node) {
        *link = node->next_sibling;
    }
    node->parent = NULL;
}

uint32_t chonk_prefix_evict_pages(chonk_prefix_tree_t *tree, uint32_t target_free,
                                  void (*on_evict_ckpt)(uint64_t ckpt_id, void *ctx),
                                  void *ctx) {
    if (!tree || target_free == 0) {
        return 0;
    }
    uint32_t freed = 0;
    while (freed < target_free) {
        kv_prefix_node_t *leaf = kv_prefix_lru_evictable_leaf(tree, false);
        if (!leaf) {
            break; /* nothing safely evictable: caller falls through to
                      idle-slot eviction */
        }
        kv_prefix_unlink(leaf);
        if (leaf->has_ckpt && on_evict_ckpt) {
            on_evict_ckpt(leaf->ckpt_id, ctx); /* caller spills to shelf */
        }
        chonk_kv_pool_release(tree->pool, leaf->ppage); /* refcount 1 -> 0 */
        free(leaf);
        freed++;
    }
    return freed;
}