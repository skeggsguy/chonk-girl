/*
 * chonk_desk.h — global pure-LRU routed-expert RAM desk for chonky-girl.
 *
 * One shared expert desk across ALL MoE layers (layers with wider topical
 * spread adapt automatically; no static per-layer slot tuning). Pure LRU
 * eviction, dynamic KV<->desk capacity lending via chonk_desk_set_active_slots,
 * pin refcounting for desk-first GPU/SSD overlap, and a 1-or-2-drive
 * F_NOCACHE dynamic lowest-in-flight pread worker pool (QOS_CLASS_USER_INTERACTIVE
 * on macOS). No learned lookahead predictor.
 *
 * Each expert is 2 contiguous file extents (up + down, 3,342,336 B total for
 * NemoChonk MXFP4 — an exact multiple of 16 KiB) packed into one caller-provided
 * unified-memory slot of `slot_stride_bytes` (16 KiB aligned). Drive fds are
 * caller-provided; the desk applies fcntl(fd, F_NOCACHE, 1) and never closes
 * them. Keep pool_base and file offsets block-aligned for F_NOCACHE.
 */
#ifndef CHONK_DESK_H
#define CHONK_DESK_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Max experts per lookup_and_fetch / prefetch_carousel call (plan arrays). */
#define CHONK_DESK_MAX_BATCH  512
#define CHONK_DESK_MAX_SPLITS 4

enum {
    CHONK_DESK_OK     =  0,
    CHONK_DESK_EINVAL = -1, /* bad args / no capacity for the request   */
    CHONK_DESK_ENOMEM = -2, /* internal allocation failed               */
    CHONK_DESK_EIO    = -3, /* pread failed on one or more extents      */
    CHONK_DESK_ENOSPC = -4  /* no free desk slot (plan partially filled)*/
};

typedef struct chonk_desk chonk_desk_t;

/*
 * Expert layout descriptor: the two file extents holding one expert's weights.
 * up_bytes + down_bytes must be <= slot_stride_bytes (16 KiB aligned). Both
 * drives hold byte-identical copies, so up_split/down_split are informational
 * only — actual dispatch is dynamic lowest-in-flight across active drives.
 * Offsets may exceed 4 GiB (GGUF shards are tens of GB).
 */
typedef struct {
    uint32_t up_split;    /* informational: drive index the extent lives on */
    uint64_t up_offset;   /* file offset of the up extent                   */
    size_t   up_bytes;    /* up extent size in bytes                        */
    uint32_t down_split;  /* informational: drive index the extent lives on */
    uint64_t down_offset; /* file offset of the down extent                 */
    size_t   down_bytes;  /* down extent size in bytes                      */
} chonk_expert_loc_t;

/*
 * Desk-first split plan for one layer. Filled by chonk_desk_lookup_and_fetch:
 * hits are READY now (GPU can run them immediately); misses are being fetched
 * by workers (wait with chonk_desk_wait, then run). Caller unpins everything
 * with chonk_desk_unpin once the layer finishes.
 */
typedef struct {
    uint32_t layer;
    uint32_t n_hits;
    uint32_t n_misses;
    uint32_t hit_experts[CHONK_DESK_MAX_BATCH];
    uint32_t hit_slots[CHONK_DESK_MAX_BATCH];
    uint32_t miss_experts[CHONK_DESK_MAX_BATCH];
    uint32_t miss_slots[CHONK_DESK_MAX_BATCH];
    uint64_t batch_id;
} chonk_desk_plan_t;

typedef struct {
    uint64_t hits;          /* READY-in-desk lookups since init            */
    uint64_t misses;        /* LOADING or newly-dispatched lookups         */
    uint64_t evictions;     /* LRU / active-shrink evictions               */
    uint64_t bytes_read;    /* total pread bytes landed in the pool        */
    uint64_t drive_reads[2];/* reads dispatched per drive                  */
    uint64_t io_errors;     /* failed extent reads                         */
} chonk_desk_stats_t;

/*
 * Initialize a desk over a caller-provided unified-memory pool and return a
 * heap-allocated desk (free with chonk_desk_destroy), or NULL on failure.
 * `pool_base` must offer max_slots * slot_stride_bytes writable bytes
 * (16 KiB-aligned slot_stride_bytes required; the desk writes each expert's
 * up extent at slot offset 0 and its down extent at offset up_bytes).
 * Spawns `n_workers` I/O threads (QOS_CLASS_USER_INTERACTIVE on macOS).
 * No drives attached yet: call chonk_desk_add_drive before any fetch.
 */
chonk_desk_t *chonk_desk_init(uint8_t *pool_base,
                              uint32_t max_slots, size_t slot_stride_bytes,
                              uint32_t n_layers, uint32_t n_experts_per_layer,
                              uint32_t n_workers);

/*
 * Attach a read-only drive fd for (drive_idx, split_idx) where drive_idx is
 * 0 or 1 (identical model copies across 1-2 SSDs) and split_idx is 0..3
 * (GGUF split shard index matching loc->up_split / loc->down_split).
 * Applies fcntl(fd, F_NOCACHE, 1) and never closes the fd.
 */
int chonk_desk_add_drive_split(chonk_desk_t *desk, uint32_t drive_idx,
                               uint32_t split_idx, int fd);

/* Convenience wrapper attaching split_idx = 0 on drive `drive_idx` (0 or 1). */
int chonk_desk_add_drive(chonk_desk_t *desk, uint32_t drive_idx, int fd);

/* Tie-break bandwidth weights used when both drives have equal in-flight
 * counts (default 0.53 / 0.47; ignored when only one drive is active). */
void chonk_desk_set_drive_bw(chonk_desk_t *desk, float ratio_a, float ratio_b);

/* Register (or replace) the on-disk extents of one (layer, expert_id). */
int chonk_desk_map_expert(chonk_desk_t *desk, uint32_t layer,
                          uint32_t expert_id, const chonk_expert_loc_t *loc);

/*
 * Dynamic capacity: resize the usable prefix of slots (idle KV slabs lend /
 * reclaim desk memory). new_active must be <= max_slots. When shrinking,
 * unpinned LRU slots with index >= new_active are evicted immediately so the
 * memory can be handed back cleanly.
 */
int chonk_desk_set_active_slots(chonk_desk_t *desk, uint32_t new_active);

/* Toggle decode-hot slot protection during MRU prefill sweeps (enable only
 * when at least one active decoding session is interleaved with prefill). */
void chonk_desk_set_decode_protect(chonk_desk_t *desk, int enable);

/* Pace first-time physical page faults on cold EMPTY slots to `mbps` MiB/s
 * (0 = disabled, default). Once a slot has been faulted into RAM (until
 * released via MADV_FREE on active-slot shrink), subsequent reloads run at
 * full NVMe speed with zero throttling. */
void chonk_desk_set_cold_fault_mbps(chonk_desk_t *desk, uint32_t mbps);

/*
 * Desk-first split for one layer's router output. Under the desk mutex, for
 * each unique expert: READY -> pin + MRU + hit; LOADING -> pin + MRU + miss;
 * not resident -> take an unpinned EMPTY/LRU-victim slot (idx < active_slots),
 * evict the old mapping, mark LOADING, pin = 1, miss, and enqueue a
 * priority-0 demand job. Returns immediately so the GPU can execute hits +
 * the shared expert while workers fetch misses in parallel. On ENOSPC the
 * plan is partially filled (still valid for wait/unpin of recorded entries).
 */
int chonk_desk_lookup_and_fetch(chonk_desk_t *desk, uint32_t layer,
                                const uint32_t *unique_experts,
                                uint32_t n_unique, chonk_desk_plan_t *out_plan);

/* Block until every miss slot in the plan is READY. Non-zero if any fetch
 * recorded an I/O error. */
int chonk_desk_wait(chonk_desk_t *desk, const chonk_desk_plan_t *plan);

/* Drop the pins taken by lookup_and_fetch on all hit + miss slots, once the
 * layer's GPU work has finished. */
void chonk_desk_unpin(chonk_desk_t *desk, const chonk_desk_plan_t *plan);

/*
 * Prefill reading-room carousel helper: best-effort priority-1 prefetch of
 * non-resident experts (strictly lower priority than demand misses; never
 * evicts, only uses free EMPTY slots within active_slots). Returns the number
 * of jobs enqueued, or negative on bad args.
 */
int chonk_desk_prefetch_carousel(chonk_desk_t *desk, uint32_t layer,
                                 const uint32_t *experts, uint32_t n_experts);

/* Snapshot of desk statistics. */
int chonk_desk_get_stats(chonk_desk_t *desk, chonk_desk_stats_t *out);

/* R3-11: Bind a unified-memory uint64_t[n_layers * n_experts_per_layer] GPU offset
 * table maintained automatically on slot load/evict (UINT64_MAX when not READY). */
void chonk_desk_set_gpu_offs(chonk_desk_t *desk, uint64_t *gpu_offs);

/* R3-11: Batch-touch LRU + decode_hot + st_hits for GPU-direct hit layers in
 * a single mutex acquisition. Returns total unique expert hits recorded. */
uint32_t chonk_desk_touch_gpu_hits(chonk_desk_t *desk,
                                   const uint32_t *layers, uint32_t n_layers,
                                   const int32_t *all_topk_ids,
                                   uint32_t per_layer_n);

/* Stop workers (draining queued jobs) and free the desk plus all
 * desk-owned memory. Does NOT close caller-provided drive fds or free
 * pool_base. */
void chonk_desk_destroy(chonk_desk_t *desk);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_DESK_H */