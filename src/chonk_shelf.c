/*
 * chonk_shelf.c — external-SSD L2 cold-session shelf implementation.
 *
 * On-disk layout of a `<hash_hex>_<n_tokens>.chks` checkpoint:
 *   [shelf_header][int32 tokens * n][recr bytes][kv bytes][mtp bytes]
 * The header carries magic / version / model_sha256_prefix / kv_format and
 * an IEEE CRC-32 over [tokens | recr | kv | mtp]. Writes go to
 * `.tmp.<hash>.<pid>.<seq>`, are fsync'd, then renamed into place; every
 * read and write uses fcntl(F_NOCACHE) and streams in 8 MiB chunks.
 */
#include "chonk_shelf.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#ifndef F_NOCACHE
#define F_NOCACHE 48
#endif

#define SHELF_MAGIC    0x31534B43u               /* "CKS1" */
#define SHELF_VERSION  1u
#define SHELF_IO_CHUNK ((uint64_t)CHONK_SHELF_CHUNK)
#define SHELF_MAX_TOKENS ((uint32_t)64u * 1024u * 1024u)

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint64_t model_sha_prefix;
    uint32_t kv_format;
    uint32_t n_tokens;
    uint64_t recr_bytes;
    uint64_t kv_bytes;
    uint64_t mtp_bytes;
    uint64_t payload_crc;   /* IEEE CRC-32 over tokens|recr|kv|mtp */
} shelf_header;

typedef struct shelf_entry {
    struct shelf_entry *prev, *next;   /* MRU head .. LRU tail */
    char     *path;
    uint64_t  hash;                    /* FNV-1a of the token array */
    uint32_t  n_tokens;
    int32_t  *tokens;
    uint64_t  recr_bytes, kv_bytes, mtp_bytes, total_bytes, payload_crc;
    uint64_t  generation;              /* distinguishes replacement entries   */
    time_t    mtime;
} shelf_entry;

struct chonk_shelf {
    char           *dir;
    uint64_t        max_bytes;
    uint64_t        model_sha_prefix;
    uint32_t        kv_format;
    _Atomic uint64_t seq;
    int             oom;
    pthread_mutex_t lock;
    shelf_entry    *mru, *lru;
    uint64_t        next_generation;
    chonk_shelf_stats_t stats;
};

/* ---------------------------------------------------------------- helpers */

#if !defined(__ARM_FEATURE_CRC32)
static pthread_once_t crc32_table_once = PTHREAD_ONCE_INIT;
static uint32_t crc32_table[4][256];

static void crc32_init_table(void) {
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++)
            c = (c >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(c & 1u)));
        crc32_table[0][i] = c;
    }
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = crc32_table[0][i];
        for (int k = 1; k < 4; k++) {
            c = (c >> 8) ^ crc32_table[0][c & 0xFFu];
            crc32_table[k][i] = c;
        }
    }
}
#endif

/* IEEE 802.3 CRC-32 (polynomial 0xEDB88320). Uses ARMv8 hardware CRC32
 * instructions on Apple Silicon (bit-identical to the portable slice-by-4
 * table fallback used on other architectures). */
static uint32_t crc32_buf(uint32_t crc, const void *data, size_t n) {
    const uint8_t *p = data;
#if defined(__ARM_FEATURE_CRC32)
    crc = ~crc;
    while (n >= 8u) {
        uint64_t v64;
        memcpy(&v64, p, sizeof(v64));
        crc = __crc32d(crc, v64);
        p += 8;
        n -= 8;
    }
    if (n >= 4u) {
        uint32_t v32;
        memcpy(&v32, p, sizeof(v32));
        crc = __crc32w(crc, v32);
        p += 4;
        n -= 4;
    }
    if (n >= 2u) {
        uint16_t v16;
        memcpy(&v16, p, sizeof(v16));
        crc = __crc32h(crc, v16);
        p += 2;
        n -= 2;
    }
    if (n > 0u) {
        crc = __crc32b(crc, *p);
    }
    return ~crc;
#else
    pthread_once(&crc32_table_once, crc32_init_table);
    crc = ~crc;
    while (n >= 4) {
        crc = crc32_table[3][(crc ^ p[0]) & 0xFFu] ^
              crc32_table[2][((crc >> 8) ^ p[1]) & 0xFFu] ^
              crc32_table[1][((crc >> 16) ^ p[2]) & 0xFFu] ^
              crc32_table[0][((crc >> 24) ^ p[3]) & 0xFFu];
        p += 4;
        n -= 4;
    }
    while (n-- > 0)
        crc = crc32_table[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
    return ~crc;
#endif
}

static uint64_t fnv1a64(const void *data, size_t n) {
    const uint8_t *p = data;
    uint64_t h = 0xCBF29CE484222325ull;
    for (size_t i = 0; i < n; i++)
        h = (h ^ p[i]) * 0x100000001B3ull;
    return h;
}

static char *join_path(const char *dir, const char *name) {
    size_t n = strlen(dir) + strlen(name) + 2;
    char *p = malloc(n);
    if (p)
        snprintf(p, n, "%s/%s", dir, name);
    return p;
}

/* Every .chks read/write goes through open_nocache (fcntl F_NOCACHE, best
 * effort) and streams in <= 8 MiB chunks via write_all/read_all. */
static int open_nocache(const char *path, int flags, mode_t mode) {
    int fd = open(path, flags, mode);
    if (fd >= 0)
        fcntl(fd, F_NOCACHE, 1);
    return fd;
}

static int write_all(int fd, const void *buf, uint64_t n) {
    const uint8_t *p = buf;
    while (n > 0) {
        ssize_t w = write(fd, p, n > SHELF_IO_CHUNK ? SHELF_IO_CHUNK : n);
        if (w <= 0) {
            if (w < 0 && errno == EINTR)
                continue;
            return -1;
        }
        p += w;
        n -= (uint64_t)w;
    }
    return 0;
}

/* Read exactly n bytes, folding them through the running CRC (*crc may be
 * NULL) and copying into dst. -1 on short read / I/O error. */
static int read_all(int fd, void *dst, uint64_t n, uint32_t *crc) {
    uint8_t *p = dst;
    while (n > 0) {
        ssize_t r = read(fd, p, n > SHELF_IO_CHUNK ? SHELF_IO_CHUNK : n);
        if (r <= 0) {
            if (r < 0 && errno == EINTR)
                continue;
            return -1;
        }
        if (crc)
            *crc = crc32_buf(*crc, p, (size_t)r);
        p += r;
        n -= (uint64_t)r;
    }
    return 0;
}

static int pwrite_all(int fd, const void *buf, size_t n, uint64_t off) {
    const uint8_t *p = buf;
    size_t done = 0;
    while (done < n) {
        ssize_t w = pwrite(fd, p + done, n - done, (off_t)(off + done));
        if (w < 0 && errno == EINTR)
            continue;
        if (w <= 0)
            return -1;
        done += (size_t)w;
    }
    return 0;
}

/* Fill one shelf chunk from a caller payload and fold it into the running
 * CRC. -2 denotes a callback error; -1 denotes an allocation-independent I/O
 * or callback-contract error. */
static int stream_write_payload(int fd, void *chunk, size_t chunk_cap,
                                uint64_t bytes, chonk_shelf_read_fn read_fn,
                                void *read_ctx, uint32_t *crc) {
    uint64_t off = 0;
    while (off < bytes) {
        size_t n = (size_t)(bytes - off < (uint64_t)chunk_cap
                                ? bytes - off : (uint64_t)chunk_cap);
        if (read_fn(read_ctx, off, chunk, n) != 0)
            return -2;
        *crc = crc32_buf(*crc, chunk, n);
        if (write_all(fd, chunk, n) != 0)
            return -1;
        off += n;
    }
    return 0;
}

/* Read one on-disk payload region and deliver each chunk to the caller. */
static int stream_read_payload(int fd, void *chunk, size_t chunk_cap,
                               uint64_t bytes, chonk_shelf_write_fn write_fn,
                               void *write_ctx, uint32_t *crc) {
    uint64_t off = 0;
    while (off < bytes) {
        size_t n = (size_t)(bytes - off < (uint64_t)chunk_cap
                                ? bytes - off : (uint64_t)chunk_cap);
        size_t done = 0;
        while (done < n) {
            ssize_t r = read(fd, (uint8_t *)chunk + done, n - done);
            if (r < 0 && errno == EINTR)
                continue;
            if (r <= 0)
                return -1;
            done += (size_t)r;
        }
        *crc = crc32_buf(*crc, chunk, n);
        if (write_fn(write_ctx, off, chunk, n) != 0)
            return -2;
        off += n;
    }
    return 0;
}

static uint32_t prefix_len(const int32_t *a, uint32_t na,
                           const int32_t *b, uint32_t nb) {
    uint32_t i = 0, m = na < nb ? na : nb;
    while (i < m && a[i] == b[i])
        i++;
    return i;
}

static void list_detach(chonk_shelf *s, shelf_entry *e) {
    if (e->prev) e->prev->next = e->next; else s->mru = e->next;
    if (e->next) e->next->prev = e->prev; else s->lru = e->prev;
    e->prev = e->next = NULL;
}

static void list_push_front(chonk_shelf *s, shelf_entry *e) {
    e->prev = NULL;
    e->next = s->mru;
    if (s->mru) s->mru->prev = e; else s->lru = e;
    s->mru = e;
}

static void entry_free(shelf_entry *e) {
    free(e->path);
    free(e->tokens);
    free(e);
}

/* Unlink from disk, detach from the index, fix up the accounting. */
static void drop_entry(chonk_shelf *s, shelf_entry *e) {
    unlink(e->path);
    list_detach(s, e);
    s->stats.used_bytes -= e->total_bytes;
    s->stats.entry_count--;
    entry_free(e);
}

static int cmp_mtime(const void *a, const void *b) {
    const shelf_entry *x = *(shelf_entry *const *)a;
    const shelf_entry *y = *(shelf_entry *const *)b;
    return (x->mtime > y->mtime) - (x->mtime < y->mtime);
}

static int make_dirs(const char *path) {
    char *c = malloc(strlen(path) + 1);
    if (!c)
        return -1;
    memcpy(c, path, strlen(path) + 1);
    int rc = 0;
    for (char *p = c + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = '\0';
        if (mkdir(c, 0700) != 0 && errno != EEXIST)
            rc = -1;
        *p = '/';
        if (rc)
            break;
    }
    if (!rc && mkdir(c, 0700) != 0 && errno != EEXIST)
        rc = -1;
    free(c);
    return rc;
}

/* Load + validate one `<hash_hex>_<n>.chks` file into a fresh entry. Returns
 * NULL after purging the file when it is stale, corrupt or unreadable. */
static shelf_entry *load_entry(chonk_shelf *s, const char *dir, const char *name) {
    char *path = join_path(dir, name);
    if (!path) {
        s->oom = 1;
        return NULL;
    }
    int fd = open_nocache(path, O_RDONLY, 0);
    if (fd < 0) {
        unlink(path);
        s->stats.corrupt_purged++;
        free(path);
        return NULL;
    }
    shelf_header h;
    const char *us = strrchr(name, '_');
    uint64_t name_hash = strtoull(name, NULL, 16);
    uint32_t name_tokens = us ? (uint32_t)strtoul(us + 1, NULL, 10) : 0;
    uint64_t total;
    struct stat st;
    if (read_all(fd, &h, sizeof h, NULL) != 0 ||
        h.magic != SHELF_MAGIC || h.version != SHELF_VERSION ||
        h.model_sha_prefix != s->model_sha_prefix || h.kv_format != s->kv_format ||
        h.n_tokens != name_tokens || h.n_tokens > SHELF_MAX_TOKENS ||
        fstat(fd, &st) != 0)
        goto corrupt;
    uint64_t tok_bytes = (uint64_t)h.n_tokens * 4u;
    if (__builtin_add_overflow((uint64_t)sizeof h, tok_bytes, &total) ||
        __builtin_add_overflow(total, h.recr_bytes, &total) ||
        __builtin_add_overflow(total, h.kv_bytes, &total) ||
        __builtin_add_overflow(total, h.mtp_bytes, &total))
        goto corrupt;
    if ((uint64_t)st.st_size != total)
        goto corrupt;
    shelf_entry *e = calloc(1, sizeof *e);
    if (!e) {
        close(fd);
        free(path);
        s->oom = 1;
        return NULL;
    }
    e->tokens = h.n_tokens ? malloc((size_t)h.n_tokens * 4) : NULL;
    if (h.n_tokens && !e->tokens) {
        free(e);
        close(fd);
        free(path);
        s->oom = 1;
        return NULL;
    }
    if (read_all(fd, e->tokens, (uint64_t)h.n_tokens * 4, NULL) != 0 ||
        fnv1a64(e->tokens, (size_t)h.n_tokens * 4) != name_hash) {
        free(e->tokens);
        free(e);
        goto corrupt;
    }
    *e = (shelf_entry){ .path = path, .tokens = e->tokens, .hash = name_hash,
        .n_tokens = h.n_tokens, .recr_bytes = h.recr_bytes, .kv_bytes = h.kv_bytes,
        .mtp_bytes = h.mtp_bytes, .total_bytes = total, .payload_crc = h.payload_crc,
        .generation = ++s->next_generation, .mtime = st.st_mtime };
    close(fd);
    return e;
corrupt:
    close(fd);
    unlink(path);
    s->stats.corrupt_purged++;
    free(path);
    return NULL;
}

/* ------------------------------------------------------------------- API */

chonk_shelf *chonk_shelf_open(const char *dir, uint64_t max_bytes,
                              uint64_t model_sha_prefix, uint32_t kv_format) {
    if (!dir || !*dir)
        return NULL;
    chonk_shelf *s = calloc(1, sizeof *s);
    if (!s)
        return NULL;
    s->dir = malloc(strlen(dir) + 1);
    if (!s->dir) {
        free(s);
        return NULL;
    }
    memcpy(s->dir, dir, strlen(dir) + 1);
    s->max_bytes = max_bytes;
    s->model_sha_prefix = model_sha_prefix;
    s->kv_format = kv_format;
    s->stats.max_bytes = max_bytes;
    pthread_mutex_init(&s->lock, NULL);

    shelf_entry **arr = NULL;
    size_t n = 0, cap = 0;
    DIR *d = make_dirs(dir) == 0 ? opendir(dir) : NULL;
    if (!d)
        goto fail;
    struct dirent *de;
    while ((de = readdir(d)) != NULL) {
        const char *nm = de->d_name;
        size_t len = strlen(nm);
        if (!strcmp(nm, ".") || !strcmp(nm, ".."))
            continue;
        if (!strncmp(nm, ".tmp.", 5)) {          /* stale write -> purge */
            char *p = join_path(dir, nm);
            if (p) {
                unlink(p);
                free(p);
            }
            continue;
        }
        if (len < 6 || strcmp(nm + len - 5, ".chks"))
            continue;
        shelf_entry *e = load_entry(s, dir, nm);
        if (!e)
            continue;
        s->stats.entry_count++;
        s->stats.used_bytes += e->total_bytes;
        if (n == cap) {
            cap = cap ? cap * 2 : 16;
            shelf_entry **na = realloc(arr, cap * sizeof *na);
            if (!na) {
                free(arr);
                closedir(d);
                goto fail;
            }
            arr = na;
        }
        arr[n++] = e;
    }
    closedir(d);
    if (s->oom) {
        for (size_t i = 0; i < n; i++)
            entry_free(arr[i]);
        free(arr);
        goto fail;
    }
    if (n)
        qsort(arr, n, sizeof *arr, cmp_mtime);   /* oldest mtime first */
    for (size_t i = 0; i < n; i++)
        list_push_front(s, arr[i]);
    free(arr);
    while (s->lru && s->stats.used_bytes > s->max_bytes) {  /* quota trim */
        drop_entry(s, s->lru);
        s->stats.evictions++;
    }
    return s;
fail:
    pthread_mutex_destroy(&s->lock);
    free(s->dir);
    free(s);
    return NULL;
}

void chonk_shelf_close(chonk_shelf *shelf) {
    if (!shelf)
        return;
    pthread_mutex_lock(&shelf->lock);
    for (shelf_entry *e = shelf->mru; e;) {
        shelf_entry *next = e->next;
        entry_free(e);
        e = next;
    }
    pthread_mutex_unlock(&shelf->lock);
    pthread_mutex_destroy(&shelf->lock);
    free(shelf->dir);
    free(shelf);
}

typedef struct {
    const uint8_t *data;
    uint64_t bytes;
} shelf_mem_read_ctx;

typedef struct {
    uint8_t *data;
    uint64_t bytes;
} shelf_mem_write_ctx;

static int shelf_mem_read(void *opaque, uint64_t off, void *dst, size_t len) {
    shelf_mem_read_ctx *c = opaque;
    if (off > c->bytes || (uint64_t)len > c->bytes - off)
        return -1;
    memcpy(dst, c->data + off, len);
    return 0;
}

static int shelf_mem_write(void *opaque, uint64_t off, const void *src, size_t len) {
    shelf_mem_write_ctx *c = opaque;
    if (off > c->bytes || (uint64_t)len > c->bytes - off)
        return -1;
    memcpy(c->data + off, src, len);
    return 0;
}

int chonk_shelf_put_stream(chonk_shelf *s, const int32_t *tokens, uint32_t n_tokens,
                           const void *recr, uint64_t recr_bytes,
                           uint64_t kv_bytes, chonk_shelf_read_fn kv_read, void *kv_ctx,
                           uint64_t mtp_bytes, chonk_shelf_read_fn mtp_read, void *mtp_ctx) {
    if (!s || (n_tokens && !tokens) || (recr_bytes && !recr) ||
        (kv_bytes && !kv_read) || (mtp_bytes && !mtp_read) ||
        n_tokens > SHELF_MAX_TOKENS)
        return CHONK_SHELF_EINVAL;
    const uint64_t entry_bytes = sizeof(shelf_header) + (uint64_t)n_tokens * 4 +
                                 recr_bytes + kv_bytes + mtp_bytes;
    const uint64_t hash = fnv1a64(tokens, (size_t)n_tokens * 4);
    int rc = CHONK_SHELF_OK;

    /* Phase 1: quota check and atomic temporary-name reservation are off-lock. */
    if (entry_bytes > s->max_bytes)
        return CHONK_SHELF_EBIG;
    uint64_t seq = atomic_fetch_add_explicit(&s->seq, 1, memory_order_relaxed);

    char tmp_path[PATH_MAX], final_path[PATH_MAX];
    snprintf(tmp_path, sizeof tmp_path, "%s/.tmp.%016llx.%ld.%llu", s->dir,
             (unsigned long long)hash, (long)getpid(), (unsigned long long)seq);
    snprintf(final_path, sizeof final_path, "%s/%016llx_%u.chks", s->dir,
             (unsigned long long)hash, n_tokens);
    int fd = open_nocache(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    if (fd < 0)
        return CHONK_SHELF_EIO;

    uint64_t max_payload = kv_bytes > mtp_bytes ? kv_bytes : mtp_bytes;
    size_t chunk_cap = (size_t)(max_payload < (uint64_t)CHONK_SHELF_CHUNK
                                    ? max_payload : (uint64_t)CHONK_SHELF_CHUNK);
    uint8_t *chunk = chunk_cap ? malloc(chunk_cap) : NULL;
    if (chunk_cap && !chunk) {
        close(fd);
        unlink(tmp_path);
        return CHONK_SHELF_ENOMEM;
    }

    /* The placeholder is overwritten only after the single KV/MTP pass has
     * produced the final incremental IEEE CRC. */
    shelf_header h = { SHELF_MAGIC, SHELF_VERSION, s->model_sha_prefix,
                       s->kv_format, n_tokens, recr_bytes, kv_bytes, mtp_bytes, 0 };
    uint32_t crc = crc32_buf(0, tokens, (size_t)n_tokens * 4);
    crc = crc32_buf(crc, recr, (size_t)recr_bytes);
    int io_rc = write_all(fd, &h, sizeof h) ||
                write_all(fd, tokens, (uint64_t)n_tokens * 4) ||
                write_all(fd, recr, recr_bytes);
    if (!io_rc && kv_bytes)
        io_rc = stream_write_payload(fd, chunk, chunk_cap, kv_bytes,
                                     kv_read, kv_ctx, &crc) != 0;
    if (!io_rc && mtp_bytes)
        io_rc = stream_write_payload(fd, chunk, chunk_cap, mtp_bytes,
                                     mtp_read, mtp_ctx, &crc) != 0;
    h.payload_crc = crc;
    if (!io_rc && (pwrite_all(fd, &h, sizeof h, 0) || fsync(fd)))
        io_rc = 1;
    if (close(fd) != 0)
        io_rc = 1;
    if (io_rc) {
        unlink(tmp_path);
        free(chunk);
        return CHONK_SHELF_EIO;
    }
    free(chunk);

    shelf_entry *e = calloc(1, sizeof *e);
    if (e) {
        e->path = malloc(strlen(final_path) + 1);
        e->tokens = n_tokens ? malloc((size_t)n_tokens * 4) : NULL;
    }
    if (!e || !e->path || (n_tokens && !e->tokens)) {
        if (e) {
            free(e->path);
            free(e->tokens);
            free(e);
        }
        unlink(tmp_path);
        return CHONK_SHELF_ENOMEM;
    }
    memcpy(e->path, final_path, strlen(final_path) + 1);
    if (n_tokens)
        memcpy(e->tokens, tokens, (size_t)n_tokens * 4);
    e->hash = hash;
    e->n_tokens = n_tokens;
    e->recr_bytes = recr_bytes;
    e->kv_bytes = kv_bytes;
    e->mtp_bytes = mtp_bytes;
    e->total_bytes = entry_bytes;
    e->payload_crc = crc;
    e->mtime = time(NULL);

    /* Phase 3: LRU trim, atomic rename, and index insertion only. */
    pthread_mutex_lock(&s->lock);
    for (shelf_entry *cur = s->mru; cur;) {
        shelf_entry *next = cur->next;
        if (cur->hash == hash && cur->n_tokens == n_tokens)
            drop_entry(s, cur);
        cur = next;
    }
    while (s->lru && s->stats.used_bytes + entry_bytes > s->max_bytes) {
        drop_entry(s, s->lru);
        s->stats.evictions++;
    }
    if (rename(tmp_path, final_path) != 0) {
        unlink(tmp_path);
        entry_free(e);
        rc = CHONK_SHELF_EIO;
        goto out;
    }
    list_push_front(s, e);
    e->generation = ++s->next_generation;
    s->stats.entry_count++;
    s->stats.used_bytes += entry_bytes;
out:
    pthread_mutex_unlock(&s->lock);
    return rc;
}

int chonk_shelf_put(chonk_shelf *s, const int32_t *tokens, uint32_t n_tokens,
                    const void *recr, uint64_t recr_bytes,
                    const void *kv, uint64_t kv_bytes,
                    const void *mtp, uint64_t mtp_bytes) {
    if ((kv_bytes && !kv) || (mtp_bytes && !mtp))
        return CHONK_SHELF_EINVAL;
    shelf_mem_read_ctx kc = { kv, kv_bytes };
    shelf_mem_read_ctx mc = { mtp, mtp_bytes };
    return chonk_shelf_put_stream(s, tokens, n_tokens, recr, recr_bytes,
                                  kv_bytes, kv_bytes ? shelf_mem_read : NULL, &kc,
                                  mtp_bytes, mtp_bytes ? shelf_mem_read : NULL, &mc);
}

int chonk_shelf_get_stream(chonk_shelf *s, const int32_t *tokens, uint32_t n_tokens,
                           void *out_recr, uint64_t max_recr,
                           uint64_t max_kv, chonk_shelf_write_fn kv_write, void *kv_ctx,
                           uint64_t max_mtp, chonk_shelf_write_fn mtp_write, void *mtp_ctx,
                           uint32_t *out_n_matched) {
    if (!s || (n_tokens && !tokens) || !out_n_matched ||
        (max_recr && !out_recr) || (max_kv && !kv_write) ||
        (max_mtp && !mtp_write))
        return CHONK_SHELF_EINVAL;

    shelf_entry snapshot, *best = NULL, *current;
    char path[PATH_MAX];
    int32_t *expected = NULL, *disk = NULL;
    uint8_t *chunk = NULL;
    int fd = -1;
    int rc = CHONK_SHELF_OK;
    memset(&snapshot, 0, sizeof snapshot);
    snapshot.path = path;

    pthread_mutex_lock(&s->lock);
    uint32_t best_len = 0;
    for (shelf_entry *e = s->mru; e; e = e->next) {
        uint32_t m = prefix_len(e->tokens, e->n_tokens, tokens, n_tokens);
        if (m != e->n_tokens)
            continue;
        if (m == n_tokens) {
            best = e;
            break;
        }
        if (m > best_len) {
            best = e;
            best_len = m;
        }
    }
    if (!best || best->recr_bytes > max_recr || best->kv_bytes > max_kv ||
        best->mtp_bytes > max_mtp || strlen(best->path) >= sizeof path)
        goto miss_locked;

    snprintf(path, sizeof path, "%s", best->path);
    snapshot.hash = best->hash;
    snapshot.generation = best->generation;
    snapshot.n_tokens = best->n_tokens;
    snapshot.recr_bytes = best->recr_bytes;
    snapshot.kv_bytes = best->kv_bytes;
    snapshot.mtp_bytes = best->mtp_bytes;
    snapshot.payload_crc = best->payload_crc;
    if (best->n_tokens) {
        expected = malloc((size_t)best->n_tokens * 4);
        disk = malloc((size_t)best->n_tokens * 4);
        if (!expected || !disk)
            goto enomem_locked;
        memcpy(expected, best->tokens, (size_t)best->n_tokens * 4);
    }

    fd = open_nocache(path, O_RDONLY, 0);
    if (fd < 0)
        goto purge_locked;
    pthread_mutex_unlock(&s->lock);

    uint64_t max_payload = snapshot.kv_bytes > snapshot.mtp_bytes
                               ? snapshot.kv_bytes : snapshot.mtp_bytes;
    size_t chunk_cap = (size_t)(max_payload < (uint64_t)CHONK_SHELF_CHUNK
                                    ? max_payload : (uint64_t)CHONK_SHELF_CHUNK);
    if (chunk_cap) {
        chunk = malloc(chunk_cap);
        if (!chunk) {
            close(fd);
            fd = -1;
            rc = CHONK_SHELF_ENOMEM;
            goto out_offlock;
        }
    }

    shelf_header h;
    uint32_t crc = 0;
    int bad = read_all(fd, &h, sizeof h, NULL) != 0 ||
              h.magic != SHELF_MAGIC || h.version != SHELF_VERSION ||
              h.model_sha_prefix != s->model_sha_prefix || h.kv_format != s->kv_format ||
              h.n_tokens != snapshot.n_tokens || h.recr_bytes != snapshot.recr_bytes ||
              h.kv_bytes != snapshot.kv_bytes || h.mtp_bytes != snapshot.mtp_bytes ||
              h.payload_crc != snapshot.payload_crc;
    if (!bad && snapshot.n_tokens) {
        bad = read_all(fd, disk, (uint64_t)snapshot.n_tokens * 4, NULL) != 0 ||
              memcmp(disk, expected, (size_t)snapshot.n_tokens * 4) != 0;
        if (!bad)
            crc = crc32_buf(crc, disk, (size_t)snapshot.n_tokens * 4);
    }
    if (!bad)
        bad = read_all(fd, out_recr, snapshot.recr_bytes, &crc) != 0;

    int callback_failed = 0;
    if (!bad && snapshot.kv_bytes) {
        int src = stream_read_payload(fd, chunk, chunk_cap, snapshot.kv_bytes,
                                      kv_write, kv_ctx, &crc);
        callback_failed = (src == -2);
        bad = (src != 0 && !callback_failed);
    }
    if (!bad && !callback_failed && snapshot.mtp_bytes) {
        int src = stream_read_payload(fd, chunk, chunk_cap, snapshot.mtp_bytes,
                                      mtp_write, mtp_ctx, &crc);
        callback_failed = (src == -2);
        bad = (src != 0 && !callback_failed);
    }
    free(disk);
    disk = NULL;
    free(chunk);
    chunk = NULL;
    close(fd);
    fd = -1;

    if (callback_failed) {
        rc = CHONK_SHELF_EIO;
        goto out_offlock;
    }
    if (bad || crc != h.payload_crc)
        goto corrupt_offlock;

    pthread_mutex_lock(&s->lock);
    current = NULL;
    for (shelf_entry *e = s->mru; e; e = e->next) {
        if (e->generation == snapshot.generation) {
            current = e;
            break;
        }
    }
    if (current) {
        struct timeval tv, times[2];
        gettimeofday(&tv, NULL);
        times[0] = times[1] = tv;
        (void)utimes(current->path, times);
        current->mtime = tv.tv_sec;
        list_detach(s, current);
        list_push_front(s, current);
    }
    *out_n_matched = snapshot.n_tokens;
    s->stats.hits++;
    pthread_mutex_unlock(&s->lock);
    free(expected);
    return CHONK_SHELF_OK;

corrupt_offlock:
    pthread_mutex_lock(&s->lock);
    current = NULL;
    for (shelf_entry *e = s->mru; e; e = e->next) {
        if (e->generation == snapshot.generation) {
            current = e;
            break;
        }
    }
    if (current)
        drop_entry(s, current);
    s->stats.corrupt_purged++;
    s->stats.misses++;
    pthread_mutex_unlock(&s->lock);
    rc = CHONK_SHELF_MISS;
    goto out_offlock;

purge_locked:
    drop_entry(s, best);
    s->stats.corrupt_purged++;
    s->stats.misses++;
    rc = CHONK_SHELF_MISS;
    goto out_locked;
miss_locked:
    s->stats.misses++;
    rc = CHONK_SHELF_MISS;
    goto out_locked;
enomem_locked:
    rc = CHONK_SHELF_ENOMEM;
out_locked:
    free(expected);
    free(disk);
    pthread_mutex_unlock(&s->lock);
    return rc;
out_offlock:
    free(expected);
    free(disk);
    free(chunk);
    if (fd >= 0)
        close(fd);
    return rc;
}

int chonk_shelf_get(chonk_shelf *s, const int32_t *tokens, uint32_t n_tokens,
                    void *out_recr, uint64_t max_recr,
                    void *out_kv, uint64_t max_kv,
                    void *out_mtp, uint64_t max_mtp,
                    uint32_t *out_n_matched) {
    if ((max_kv && !out_kv) || (max_mtp && !out_mtp))
        return CHONK_SHELF_EINVAL;
    shelf_mem_write_ctx kc = { out_kv, max_kv };
    shelf_mem_write_ctx mc = { out_mtp, max_mtp };
    return chonk_shelf_get_stream(s, tokens, n_tokens, out_recr, max_recr,
                                  max_kv, max_kv ? shelf_mem_write : NULL, &kc,
                                  max_mtp, max_mtp ? shelf_mem_write : NULL, &mc,
                                  out_n_matched);
}

int chonk_shelf_peek(chonk_shelf *s, const int32_t *tokens, uint32_t n_tokens,
                     uint32_t *out_n_matched, uint64_t *out_kv_bytes,
                     uint64_t *out_mtp_bytes) {
    if (!s || (n_tokens && !tokens)) return CHONK_SHELF_EINVAL;
    pthread_mutex_lock(&s->lock);
    shelf_entry *best = NULL;
    uint32_t best_len = 0;
    for (shelf_entry *e = s->mru; e; e = e->next) {
        uint32_t m = prefix_len(e->tokens, e->n_tokens, tokens, n_tokens);
        if (m != e->n_tokens) continue;
        if (m == n_tokens) { best = e; break; }
        if (m > best_len) { best = e; best_len = m; }
    }
    int rc = CHONK_SHELF_MISS;
    if (best) {
        if (out_n_matched) *out_n_matched = best->n_tokens;
        if (out_kv_bytes)  *out_kv_bytes  = best->kv_bytes;
        if (out_mtp_bytes) *out_mtp_bytes = best->mtp_bytes;
        rc = CHONK_SHELF_OK;
    }
    pthread_mutex_unlock(&s->lock);
    return rc;
}

uint32_t chonk_shelf_prune_without_mtp(chonk_shelf *s) {
    if (!s) return 0u;
    pthread_mutex_lock(&s->lock);
    uint32_t pruned = 0u;
    for (shelf_entry *e = s->mru; e; ) {
        shelf_entry *next = e->next;
        if (e->mtp_bytes == 0) {
            drop_entry(s, e);
            pruned++;
        }
        e = next;
    }
    pthread_mutex_unlock(&s->lock);
    return pruned;
}

int chonk_shelf_stats(chonk_shelf *s, chonk_shelf_stats_t *out) {
    if (!s || !out)
        return CHONK_SHELF_EINVAL;
    pthread_mutex_lock(&s->lock);
    *out = s->stats;
    pthread_mutex_unlock(&s->lock);
    return CHONK_SHELF_OK;
}