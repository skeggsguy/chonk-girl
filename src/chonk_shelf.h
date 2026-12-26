/*
 * chonk_shelf.h — external-SSD L2 cold-session shelf for chonky-girl.
 *
 * Persists evicted / SIGTERM-flushed session state (FP32 GDP recurrent state
 * + Q8_0 KV pages + token prefix) as `*.chks` checkpoint files under a hard
 * LRU byte quota (default 20 GiB via --shelf-dir).
 *
 * All I/O uses fcntl(F_NOCACHE) and 8 MiB chunked writes; every checkpoint is
 * written atomically (tmp + fsync + rename) and CRC-32C protected. The shelf
 * is thread-safe (internal mutex) so async spill workers and scheduler
 * lookups never race.
 */
#ifndef CHONK_SHELF_H
#define CHONK_SHELF_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* kv_format codes stored in the checkpoint header. */
#define CHONK_SHELF_KV_Q8_0 8u
#define CHONK_SHELF_KV_F16  1u
#define CHONK_SHELF_CHUNK   (8u * 1024u * 1024u)

/* Return codes. get() returns 0 on hit, CHONK_SHELF_MISS on miss, negative
 * on error. put() returns CHONK_SHELF_OK on success, CHONK_SHELF_EBIG when
 * the single entry exceeds max_bytes (refused cleanly, nothing evicted),
 * negative on error. */
enum {
    CHONK_SHELF_OK     =  0,
    CHONK_SHELF_MISS   =  1,
    CHONK_SHELF_EINVAL = -1,
    CHONK_SHELF_EIO    = -2,
    CHONK_SHELF_ENOMEM = -3,
    CHONK_SHELF_EBIG   = -4
};

typedef struct chonk_shelf chonk_shelf;

typedef int (*chonk_shelf_read_fn)(void *ctx, uint64_t off, void *dst, size_t len);
typedef int (*chonk_shelf_write_fn)(void *ctx, uint64_t off, const void *src, size_t len);

typedef struct {
    uint64_t entry_count;    /* live *.chks entries in the index            */
    uint64_t used_bytes;     /* total on-disk bytes of live entries         */
    uint64_t max_bytes;      /* hard LRU quota                              */
    uint64_t hits;           /* successful get() count since open           */
    uint64_t misses;         /* failed get() count since open               */
    uint64_t evictions;      /* LRU evictions (incl. open-time quota trim)  */
    uint64_t corrupt_purged; /* files purged: CRC/structure corrupt, stale
                                model_sha_prefix / kv_format, unreadable    */
} chonk_shelf_stats_t;

/*
 * Open (creating the directory if needed) the shelf rooted at `dir`.
 * Scans existing *.chks files, purges leftover .tmp.* files and entries with
 * a mismatched model_sha_prefix or kv_format, rebuilds the LRU index
 * (oldest mtime first) and immediately enforces `max_bytes`.
 * Returns NULL on failure.
 */
chonk_shelf *chonk_shelf_open(const char *dir, uint64_t max_bytes,
                              uint64_t model_sha_prefix, uint32_t kv_format);

/* Close the shelf. Checkpoint files on disk are kept. */
void chonk_shelf_close(chonk_shelf *shelf);

/*
 * Atomically spill one session state. `tokens` is the exact int32 token
 * prefix; recr is FP32 GDP recurrent state, kv the Q8_0 (or F16) KV pages,
 * mtp optional extra bytes (may be NULL with size 0). Refuses cleanly with
 * CHONK_SHELF_EBIG if entry > max_bytes (no eviction happens); otherwise
 * evicts least-recently-used entries until the quota fits, then writes.
 */
int chonk_shelf_put(chonk_shelf *shelf, const int32_t *tokens, uint32_t n_tokens,
                    const void *recr, uint64_t recr_bytes,
                    const void *kv, uint64_t kv_bytes,
                    const void *mtp, uint64_t mtp_bytes);

/* Callback-based variants stream KV and MTP through one buffer of at most
 * CHONK_SHELF_CHUNK bytes. Offsets are relative to each payload. A nonzero
 * callback result aborts the operation without purging an existing entry. */
int chonk_shelf_put_stream(chonk_shelf *shelf, const int32_t *tokens, uint32_t n_tokens,
                           const void *recr, uint64_t recr_bytes,
                           uint64_t kv_bytes, chonk_shelf_read_fn kv_read, void *kv_ctx,
                           uint64_t mtp_bytes, chonk_shelf_read_fn mtp_read, void *mtp_ctx);

int chonk_shelf_get_stream(chonk_shelf *shelf, const int32_t *tokens, uint32_t n_tokens,
                           void *out_recr, uint64_t max_recr,
                           uint64_t max_kv, chonk_shelf_write_fn kv_write, void *kv_ctx,
                           uint64_t max_mtp, chonk_shelf_write_fn mtp_write, void *mtp_ctx,
                           uint32_t *out_n_matched);

/*
 * Look up a session state. Exact token match wins; otherwise the longest
 * indexed entry whose token array is an exact prefix of `tokens` is used.
 * On hit, copies recr/kv/mtp into the out buffers (each entry's stored size
 * must fit the corresponding max_*), sets *out_n_matched to the number of
 * leading tokens the entry covers, refreshes the file mtime (utimes) and the
 * in-memory LRU order. Corrupt files are purged (miss). Returns
 * CHONK_SHELF_OK on hit, CHONK_SHELF_MISS otherwise.
 */
int chonk_shelf_get(chonk_shelf *shelf, const int32_t *tokens, uint32_t n_tokens,
                    void *out_recr, uint64_t max_recr,
                    void *out_kv, uint64_t max_kv,
                    void *out_mtp, uint64_t max_mtp,
                    uint32_t *out_n_matched);

/* Zero-I/O metadata lookup: returns CHONK_SHELF_OK and fills the exact byte
 * sizes of the best matching prefix entry without allocating or reading disk,
 * or CHONK_SHELF_MISS if no prefix exists. */
int chonk_shelf_peek(chonk_shelf *shelf, const int32_t *tokens, uint32_t n_tokens,
                     uint32_t *out_n_matched, uint64_t *out_kv_bytes,
                     uint64_t *out_mtp_bytes);

/* Purge legacy entries written without Layer-40 MTP state (mtp_bytes == 0)
 * so MTP-enabled sessions never restore into a permanently non-MTP state.
 * Returns the number of entries removed. */
uint32_t chonk_shelf_prune_without_mtp(chonk_shelf *shelf);

/* Snapshot of shelf statistics. */
int chonk_shelf_stats(chonk_shelf *shelf, chonk_shelf_stats_t *out);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_SHELF_H */