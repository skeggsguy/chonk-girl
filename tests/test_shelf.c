/*
 * tests/test_shelf.c — ASan/UBSan unit tests for the chonk_shelf L2 shelf.
 * Covers: round-trip, LRU eviction, restart persistence, model-SHA purge,
 * CRC corruption purge, EBIG refusal, stale .tmp cleanup.
 */
#include "chonk_shelf.h"

#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAX_BYTES ((uint64_t)2 * 1024 * 1024)
#define MODEL_SHA 0xA1B2C3D4E5F60718ull
#define KV        CHONK_SHELF_KV_Q8_0
#define BIG       (600 * 1024) /* ~3 BIG entries fit in the 2 MiB quota */

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            exit(1);                                                         \
        }                                                                    \
    } while (0)

static char *g_dirs[32];
static int g_n_dirs;

static void rm_tree(const char *path) {
    DIR *d = opendir(path);
    struct dirent *de;
    if (!d)
        return;
    while ((de = readdir(d)) != NULL) {
        char sub[4096];
        struct stat st;
        if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, ".."))
            continue;
        snprintf(sub, sizeof sub, "%s/%s", path, de->d_name);
        if (lstat(sub, &st) == 0 && S_ISDIR(st.st_mode))
            rm_tree(sub);
        else
            unlink(sub);
    }
    closedir(d);
    rmdir(path);
}

static void cleanup(void) {
    while (g_n_dirs > 0)
        rm_tree(g_dirs[--g_n_dirs]);
}

static const char *fresh_dir(void) {
    char tmpl[] = "/tmp/chonk_shelf_test_XXXXXX";
    char *d = mkdtemp(tmpl), *c;
    size_t n;
    CHECK(d != NULL);
    n = strlen(d) + 1;
    c = malloc(n);
    CHECK(c != NULL);
    memcpy(c, d, n);
    CHECK(g_n_dirs < (int)(sizeof(g_dirs) / sizeof(g_dirs[0])));
    g_dirs[g_n_dirs++] = c;
    return c;
}

static void fill(uint8_t *p, size_t n, unsigned seed) {
    for (size_t i = 0; i < n; i++)
        p[i] = (uint8_t)(seed * 131u + i * 7u);
}

static int count_sfx(const char *dir, const char *sfx) {
    DIR *d = opendir(dir);
    struct dirent *de;
    int n = 0;
    if (!d)
        return -1;
    while ((de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l >= strlen(sfx) && !strcmp(de->d_name + l - strlen(sfx), sfx))
            n++;
    }
    closedir(d);
    return n;
}

static int find_checkpoint(const char *dir, const char *skip, char *path, size_t cap) {
    DIR *d = opendir(dir);
    struct dirent *de;
    int found = 0;
    CHECK(d != NULL);
    while ((de = readdir(d)) != NULL) {
        size_t l = strlen(de->d_name);
        if (l > 5 && !strcmp(de->d_name + l - 5, ".chks")) {
            snprintf(path, cap, "%s/%s", dir, de->d_name);
            if (!skip || strcmp(path, skip) != 0) {
                found = 1;
                break;
            }
        }
    }
    closedir(d);
    return found;
}

static void flip_last_byte(const char *path) {
    uint8_t b;
    int fd = open(path, O_RDWR);
    CHECK(fd >= 0);
    off_t end = lseek(fd, 0, SEEK_END);
    CHECK(end > 1);
    CHECK(lseek(fd, end - 1, SEEK_SET) == end - 1 && read(fd, &b, 1) == 1);
    b ^= 1u; /* one bit in the final MTP payload byte */
    CHECK(lseek(fd, end - 1, SEEK_SET) == end - 1 && write(fd, &b, 1) == 1);
    CHECK(close(fd) == 0);
}

#define CONCURRENT_ITERS 256u
#define TEST_RECR_BYTES 257u
#define TEST_KV_BYTES   1031u
#define TEST_MTP_BYTES  517u
#define STREAM_KV_BYTES (9u * 1024u * 1024u + 123u)

typedef struct {
    const uint8_t *data;
    uint64_t bytes;
} stream_mem_read_t;

typedef struct {
    uint8_t *data;
    uint64_t bytes;
    int fail;
} stream_mem_write_t;

static int stream_mem_read(void *opaque, uint64_t off, void *dst, size_t len) {
    stream_mem_read_t *c = opaque;
    if (off > c->bytes || (uint64_t)len > c->bytes - off)
        return -1;
    memcpy(dst, c->data + off, len);
    return 0;
}

static int stream_mem_write(void *opaque, uint64_t off, const void *src, size_t len) {
    stream_mem_write_t *c = opaque;
    if (c->fail || off > c->bytes || (uint64_t)len > c->bytes - off)
        return -1;
    memcpy(c->data + off, src, len);
    return 0;
}

static uint64_t checkpoint_crc(const char *path) {
    uint64_t crc = 0;
    int fd = open(path, O_RDONLY);
    CHECK(fd >= 0);
    CHECK(lseek(fd, 48, SEEK_SET) == 48);
    CHECK(read(fd, &crc, sizeof crc) == (ssize_t)sizeof crc);
    CHECK(close(fd) == 0);
    return crc;
}

typedef struct {
    chonk_shelf *s;
    const int32_t *tokens;
    const uint8_t *recr, *kv, *mtp;
    int read_failed, meta_failed;
} shelf_concurrent_arg;

static void *shelf_reader(void *opaque) {
    shelf_concurrent_arg *a = opaque;
    uint8_t ro[TEST_RECR_BYTES], ko[TEST_KV_BYTES], mo[TEST_MTP_BYTES];
    for (uint32_t i = 0; i < CONCURRENT_ITERS; ++i) {
        uint32_t nm = 0;
        int rc = chonk_shelf_get(a->s, a->tokens, 3, ro, sizeof ro,
                                 ko, sizeof ko, mo, sizeof mo, &nm);
        if (rc != CHONK_SHELF_OK || nm != 3 || memcmp(ro, a->recr, sizeof ro) ||
            memcmp(ko, a->kv, sizeof ko) || memcmp(mo, a->mtp, sizeof mo)) {
            a->read_failed = 1;
            break;
        }
    }
    return NULL;
}

static void *shelf_metadata_reader(void *opaque) {
    shelf_concurrent_arg *a = opaque;
    for (uint32_t i = 0; i < CONCURRENT_ITERS; ++i) {
        chonk_shelf_stats_t st;
        uint32_t nm = 0;
        uint64_t kv_bytes = 0, mtp_bytes = 0;
        int prc = chonk_shelf_peek(a->s, a->tokens, 3, &nm, &kv_bytes, &mtp_bytes);
        int src = chonk_shelf_stats(a->s, &st);
        if (prc != CHONK_SHELF_OK || src != CHONK_SHELF_OK || nm != 3 ||
            kv_bytes != TEST_KV_BYTES || mtp_bytes != TEST_MTP_BYTES ||
            st.entry_count != 1 || st.misses != 0 || st.corrupt_purged != 0 ||
            st.hits > CONCURRENT_ITERS) {
            a->meta_failed = 1;
            break;
        }
    }
    return NULL;
}

int main(void) {
    atexit(cleanup);
    const int32_t tok3[3] = { 7, 42, 999 };
    chonk_shelf_stats_t st;
    uint32_t nm;

    /* 1. put + get round-trip (exact + longest-prefix), stats sanity. */
    {
        chonk_shelf *s = chonk_shelf_open(fresh_dir(), MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        static uint8_t r[4096], k[8192], m[512], or_[4096], ok_[8192], om_[512];
        fill(r, sizeof r, 1); fill(k, sizeof k, 2); fill(m, sizeof m, 3);
        CHECK(chonk_shelf_put(s, tok3, 3, r, sizeof r, k, sizeof k, m, sizeof m) == CHONK_SHELF_OK);
        CHECK(chonk_shelf_get(s, tok3, 3, or_, sizeof or_, ok_, sizeof ok_, om_, sizeof om_, &nm) == CHONK_SHELF_OK);
        CHECK(nm == 3 && !memcmp(r, or_, sizeof r) && !memcmp(k, ok_, sizeof k) && !memcmp(m, om_, sizeof m));
        const int32_t tok5[5] = { 7, 42, 999, 11, 12 };
        CHECK(chonk_shelf_get(s, tok5, 5, or_, sizeof or_, ok_, sizeof ok_, om_, sizeof om_, &nm) == CHONK_SHELF_OK);
        CHECK(nm == 3);
        const int32_t nope[2] = { 8, 42 };
        CHECK(chonk_shelf_get(s, nope, 2, or_, sizeof or_, ok_, sizeof ok_, om_, sizeof om_, &nm) == CHONK_SHELF_MISS);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.entry_count == 1 && st.hits == 2 && st.misses == 1 && st.used_bytes > 0);
        chonk_shelf_close(s);
    }

    /* 2. LRU eviction: recently-read entry survives, oldest evicted. */
    {
        const char *dir = fresh_dir();
        chonk_shelf *s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        static uint8_t big[BIG], out[BIG];
        fill(big, sizeof big, 5);
        const int32_t ta[3] = { 1, 0, 0 }, tb[3] = { 2, 0, 0 }, tc[3] = { 3, 0, 0 }, td[3] = { 4, 0, 0 };
        CHECK(chonk_shelf_put(s, ta, 3, big, BIG, NULL, 0, NULL, 0) == CHONK_SHELF_OK);
        CHECK(chonk_shelf_put(s, tb, 3, big, BIG, NULL, 0, NULL, 0) == CHONK_SHELF_OK);
        CHECK(chonk_shelf_put(s, tc, 3, big, BIG, NULL, 0, NULL, 0) == CHONK_SHELF_OK);
        CHECK(count_sfx(dir, ".chks") == 3);
        CHECK(chonk_shelf_get(s, ta, 3, out, BIG, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_OK); /* ta -> MRU */
        CHECK(chonk_shelf_put(s, td, 3, big, BIG, NULL, 0, NULL, 0) == CHONK_SHELF_OK);      /* evicts tb */
        CHECK(count_sfx(dir, ".chks") == 3);
        CHECK(chonk_shelf_get(s, ta, 3, out, BIG, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_OK);
        CHECK(chonk_shelf_get(s, tc, 3, out, BIG, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_OK);
        CHECK(chonk_shelf_get(s, tb, 3, out, BIG, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_MISS);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.evictions == 1 && st.entry_count == 3);
        chonk_shelf_close(s);
    }

    /* 3. Restart persistence: close + reopen, hit still works. */
    {
        const char *dir = fresh_dir();
        chonk_shelf *s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        const int32_t tok[2] = { 5, 6 };
        static uint8_t r[128], k[256], or_[128], ok_[256];
        fill(r, sizeof r, 9); fill(k, sizeof k, 10);
        CHECK(chonk_shelf_put(s, tok, 2, r, sizeof r, k, sizeof k, NULL, 0) == CHONK_SHELF_OK);
        chonk_shelf_close(s);
        s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        CHECK(chonk_shelf_get(s, tok, 2, or_, sizeof or_, ok_, sizeof ok_, NULL, 0, &nm) == CHONK_SHELF_OK);
        CHECK(nm == 2 && !memcmp(r, or_, sizeof r) && !memcmp(k, ok_, sizeof k));
        chonk_shelf_close(s);
    }

    /* 4. Model SHA mismatch auto-purges old entries on reopen. */
    {
        const char *dir = fresh_dir();
        chonk_shelf *s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        const int32_t tok[1] = { 77 };
        static uint8_t r[64], out[64];
        fill(r, sizeof r, 4);
        CHECK(chonk_shelf_put(s, tok, 1, r, sizeof r, NULL, 0, NULL, 0) == CHONK_SHELF_OK);
        chonk_shelf_close(s);
        s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA + 1, KV); /* different model */
        CHECK(s != NULL);
        CHECK(chonk_shelf_get(s, tok, 1, out, sizeof out, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_MISS);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.corrupt_purged == 1 && st.entry_count == 0);
        CHECK(count_sfx(dir, ".chks") == 0);
        chonk_shelf_close(s);
    }

    /* 5. Payload bit-flip -> CRC mismatch -> miss + purge of corrupt file. */
    {
        const char *dir = fresh_dir();
        chonk_shelf *s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        const int32_t tok[2] = { 21, 22 };
        static uint8_t r[256], k[256], or_[256], ok_[256];
        fill(r, sizeof r, 6); fill(k, sizeof k, 7);
        CHECK(chonk_shelf_put(s, tok, 2, r, sizeof r, k, sizeof k, NULL, 0) == CHONK_SHELF_OK);
        chonk_shelf_close(s);
        DIR *d = opendir(dir);
        struct dirent *de;
        char path[4096];
        int found = 0;
        while ((de = readdir(d)) != NULL && !found) {
            size_t l = strlen(de->d_name);
            if (l > 5 && !strcmp(de->d_name + l - 5, ".chks")) {
                snprintf(path, sizeof path, "%s/%s", dir, de->d_name);
                found = 1;
            }
        }
        closedir(d);
        CHECK(found);
        int fd = open(path, O_RDWR);
        off_t end;
        uint8_t b = 0;
        CHECK(fd >= 0);
        end = lseek(fd, 0, SEEK_END);
        CHECK(end > 1);
        CHECK(lseek(fd, end - 1, SEEK_SET) == end - 1 && read(fd, &b, 1) == 1);
        b = (uint8_t)~b; /* flip one payload byte (last byte of kv) */
        CHECK(lseek(fd, end - 1, SEEK_SET) == end - 1 && write(fd, &b, 1) == 1);
        close(fd);
        s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        CHECK(chonk_shelf_get(s, tok, 2, or_, sizeof or_, ok_, sizeof ok_, NULL, 0, &nm) == CHONK_SHELF_MISS);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.corrupt_purged == 1 && st.entry_count == 0);
        CHECK(count_sfx(dir, ".chks") == 0);
        chonk_shelf_close(s);
    }

    /* 6. Entry > max_bytes -> EBIG, valid entries kept, nothing evicted. */
    {
        chonk_shelf *s = chonk_shelf_open(fresh_dir(), MAX_BYTES, MODEL_SHA, KV);
        const int32_t tok[1] = { 31 };
        static uint8_t small[128], huge[3 * 1024 * 1024], out[128];
        fill(small, sizeof small, 8);
        CHECK(chonk_shelf_put(s, tok, 1, small, sizeof small, NULL, 0, NULL, 0) == CHONK_SHELF_OK);
        CHECK(chonk_shelf_put(s, tok, 1, huge, sizeof huge, NULL, 0, NULL, 0) == CHONK_SHELF_EBIG);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.evictions == 0 && st.entry_count == 1);
        CHECK(chonk_shelf_get(s, tok, 1, out, sizeof out, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_OK);
        CHECK(!memcmp(small, out, sizeof small));
        chonk_shelf_close(s);
    }

    /* 7. Leftover .tmp.* file is cleaned on open; shelf stays usable. */
    {
        const char *dir = fresh_dir();
        char tmp[4096];
        struct stat sb;
        snprintf(tmp, sizeof tmp, "%s/.tmp.deadbeef.4242.1", dir);
        int fd = open(tmp, O_WRONLY | O_CREAT | O_TRUNC, 0644);
        CHECK(fd >= 0);
        CHECK(write(fd, "junk", 4) == 4);
        close(fd);
        chonk_shelf *s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        CHECK(stat(tmp, &sb) != 0); /* tmp gone */
        const int32_t tok[1] = { 55 };
        static uint8_t r[32], out[32];
        fill(r, sizeof r, 11);
        CHECK(chonk_shelf_put(s, tok, 1, r, sizeof r, NULL, 0, NULL, 0) == CHONK_SHELF_OK);
        CHECK(count_sfx(dir, ".chks") == 1);
        CHECK(chonk_shelf_get(s, tok, 1, out, sizeof out, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_OK);
        chonk_shelf_close(s);
    }

    /* 8. IEEE check value, exact round-trip, and MTP single-bit corruption purge. */
    {
        const char *dir = fresh_dir();
        chonk_shelf *s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        static const uint8_t known[] = "123456789";
        static uint8_t known_out[sizeof known], r[64], k[128], m[256];
        static uint8_t ro[64], ko[128], mo[256];
        const int32_t tok[3] = { 81, 82, 83 };
        fill(r, sizeof r, 12); fill(k, sizeof k, 13); fill(m, sizeof m, 14);
        /* Single 9-byte region exercises the slice-by-4 CRC loop directly (n >= 4). */
        CHECK(chonk_shelf_put(s, NULL, 0, known, 9, NULL, 0, NULL, 0) == CHONK_SHELF_OK);
        char known_path[4096], corrupt_path[4096];
        CHECK(find_checkpoint(dir, NULL, known_path, sizeof known_path));
        int fd = open(known_path, O_RDONLY);
        uint64_t stored_crc = 0;
        CHECK(fd >= 0);
        CHECK(lseek(fd, 48, SEEK_SET) == 48); /* payload_crc in shelf_header */
        CHECK(read(fd, &stored_crc, sizeof stored_crc) == (ssize_t)sizeof stored_crc);
        CHECK(close(fd) == 0);
        CHECK(stored_crc == UINT64_C(0xCBF43926));
        uint32_t nm = 99;
        CHECK(chonk_shelf_get(s, NULL, 0, known_out, 9, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_OK);
        CHECK(nm == 0 && !memcmp(known_out, known, 9));

        CHECK(chonk_shelf_put(s, tok, 3, r, sizeof r, k, sizeof k, m, sizeof m) == CHONK_SHELF_OK);
        CHECK(find_checkpoint(dir, known_path, corrupt_path, sizeof corrupt_path));
        flip_last_byte(corrupt_path);
        CHECK(chonk_shelf_get(s, tok, 3, ro, sizeof ro, ko, sizeof ko,
                              mo, sizeof mo, &nm) == CHONK_SHELF_MISS);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.corrupt_purged == 1 && st.entry_count == 1);
        CHECK(count_sfx(dir, ".chks") == 1);
        CHECK(chonk_shelf_get(s, NULL, 0, known_out, 9, NULL, 0, NULL, 0, &nm) == CHONK_SHELF_OK);
        CHECK(!memcmp(known_out, known, 9));
        chonk_shelf_close(s);
    }

    /* 9. Concurrent off-lock payload reads with metadata/stats readers. */
    {
        chonk_shelf *s = chonk_shelf_open(fresh_dir(), MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        static uint8_t r[TEST_RECR_BYTES], k[TEST_KV_BYTES], m[TEST_MTP_BYTES];
        const int32_t tok[3] = { 91, 92, 93 };
        fill(r, sizeof r, 15); fill(k, sizeof k, 16); fill(m, sizeof m, 17);
        CHECK(chonk_shelf_put(s, tok, 3, r, sizeof r, k, sizeof k, m, sizeof m) == CHONK_SHELF_OK);
        shelf_concurrent_arg a = { .s = s, .tokens = tok, .recr = r, .kv = k, .mtp = m };
        pthread_t reader, metadata;
        CHECK(pthread_create(&reader, NULL, shelf_reader, &a) == 0);
        CHECK(pthread_create(&metadata, NULL, shelf_metadata_reader, &a) == 0);
        CHECK(pthread_join(reader, NULL) == 0);
        CHECK(pthread_join(metadata, NULL) == 0);
        CHECK(a.read_failed == 0 && a.meta_failed == 0);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.hits == CONCURRENT_ITERS && st.misses == 0 && st.corrupt_purged == 0);
        CHECK(st.entry_count == 1);
        chonk_shelf_close(s);
    }

    /* 10. Streaming put/get, legacy interoperability, CRC equivalence, and
     * corruption/callback-error behavior across multiple 8 MiB chunks. */
    {
        const char *dir = fresh_dir();
        chonk_shelf *s = chonk_shelf_open(dir, 32u * 1024u * 1024u, MODEL_SHA, KV);
        CHECK(s != NULL);
        static uint8_t r[257], sk[1031], sm[517], lk[STREAM_KV_BYTES];
        static uint8_t ro[257], ko[1031], mo[517], lko[STREAM_KV_BYTES];
        static uint8_t lko_stream[STREAM_KV_BYTES];
        const int32_t tok_small[3] = { 101, 102, 103 };
        const int32_t tok_large[3] = { 111, 112, 113 };
        const int32_t tok_cross[3] = { 121, 122, 123 };
        fill(r, sizeof r, 21); fill(sk, sizeof sk, 22); fill(sm, sizeof sm, 23);
        fill(lk, sizeof lk, 24);
        stream_mem_read_t skr = { sk, sizeof sk }, smr = { sm, sizeof sm };
        stream_mem_read_t lkr = { lk, sizeof lk };
        CHECK(chonk_shelf_put_stream(s, tok_small, 3, r, sizeof r,
                                     sizeof sk, stream_mem_read, &skr,
                                     sizeof sm, stream_mem_read, &smr) == CHONK_SHELF_OK);
        char small_path[4096], large_path[4096];
        CHECK(find_checkpoint(dir, NULL, small_path, sizeof small_path));
        CHECK(chonk_shelf_put_stream(s, tok_large, 3, r, sizeof r,
                                     sizeof lk, stream_mem_read, &lkr,
                                     sizeof sm, stream_mem_read, &smr) == CHONK_SHELF_OK);
        CHECK(find_checkpoint(dir, small_path, large_path, sizeof large_path));

        CHECK(chonk_shelf_get(s, tok_small, 3, ro, sizeof ro, ko, sizeof ko,
                              mo, sizeof mo, &nm) == CHONK_SHELF_OK);
        CHECK(nm == 3 && !memcmp(ro, r, sizeof r) && !memcmp(ko, sk, sizeof sk) &&
              !memcmp(mo, sm, sizeof sm));
        stream_mem_write_t ko_out = { ko, sizeof ko, 0 }, mo_out = { mo, sizeof mo, 0 };
        CHECK(chonk_shelf_get_stream(s, tok_small, 3, ro, sizeof ro,
                                     sizeof ko, stream_mem_write, &ko_out,
                                     sizeof mo, stream_mem_write, &mo_out, &nm) == CHONK_SHELF_OK);
        CHECK(nm == 3 && !memcmp(ko, sk, sizeof sk) && !memcmp(mo, sm, sizeof sm));

        CHECK(chonk_shelf_get(s, tok_large, 3, ro, sizeof ro, lko, sizeof lko,
                              mo, sizeof mo, &nm) == CHONK_SHELF_OK);
        CHECK(nm == 3 && !memcmp(lko, lk, sizeof lk) && !memcmp(mo, sm, sizeof sm));
        stream_mem_write_t lko_out = { lko_stream, sizeof lko_stream, 0 };
        mo_out.data = mo; mo_out.bytes = sizeof mo; mo_out.fail = 0;
        CHECK(chonk_shelf_get_stream(s, tok_large, 3, ro, sizeof ro,
                                     sizeof lko_stream, stream_mem_write, &lko_out,
                                     sizeof mo, stream_mem_write, &mo_out, &nm) == CHONK_SHELF_OK);
        CHECK(nm == 3 && !memcmp(lko_stream, lk, sizeof lk) && !memcmp(mo, sm, sizeof sm));

        uint64_t stream_crc = checkpoint_crc(large_path);
        CHECK(chonk_shelf_put(s, tok_large, 3, r, sizeof r,
                              lk, sizeof lk, sm, sizeof sm) == CHONK_SHELF_OK);
        CHECK(checkpoint_crc(large_path) == stream_crc);
        lko_out.data = lko_stream; lko_out.bytes = sizeof lko_stream; lko_out.fail = 0;
        mo_out.data = mo; mo_out.bytes = sizeof mo; mo_out.fail = 0;
        CHECK(chonk_shelf_get_stream(s, tok_large, 3, ro, sizeof ro,
                                     sizeof lko_stream, stream_mem_write, &lko_out,
                                     sizeof mo, stream_mem_write, &mo_out, &nm) == CHONK_SHELF_OK);
        CHECK(!memcmp(lko_stream, lk, sizeof lk) && !memcmp(mo, sm, sizeof sm));

        CHECK(chonk_shelf_put(s, tok_cross, 3, r, sizeof r,
                              sk, sizeof sk, sm, sizeof sm) == CHONK_SHELF_OK);
        ko_out.data = ko; ko_out.bytes = sizeof ko; ko_out.fail = 0;
        mo_out.data = mo; mo_out.bytes = sizeof mo; mo_out.fail = 0;
        CHECK(chonk_shelf_get_stream(s, tok_cross, 3, ro, sizeof ro,
                                     sizeof ko, stream_mem_write, &ko_out,
                                     sizeof mo, stream_mem_write, &mo_out, &nm) == CHONK_SHELF_OK);
        CHECK(!memcmp(ko, sk, sizeof sk) && !memcmp(mo, sm, sizeof sm));
        chonk_shelf_close(s);
    }
    {
        const char *dir = fresh_dir();
        chonk_shelf *s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        static uint8_t r[257], k[1031], m[517], ro[257], ko[1031], mo[517];
        const int32_t tok[2] = { 131, 132 };
        fill(r, sizeof r, 25); fill(k, sizeof k, 26); fill(m, sizeof m, 27);
        stream_mem_read_t kr = { k, sizeof k }, mr = { m, sizeof m };
        CHECK(chonk_shelf_put_stream(s, tok, 2, r, sizeof r,
                                     sizeof k, stream_mem_read, &kr,
                                     sizeof m, stream_mem_read, &mr) == CHONK_SHELF_OK);
        char path[4096];
        CHECK(find_checkpoint(dir, NULL, path, sizeof path));
        stream_mem_write_t bad_out = { ko, sizeof ko, 1 }, good_out = { ko, sizeof ko, 0 };
        stream_mem_write_t bad_mtp = { mo, sizeof mo, 1 }, good_mtp = { mo, sizeof mo, 0 };
        CHECK(chonk_shelf_get_stream(s, tok, 2, ro, sizeof ro,
                                     sizeof ko, stream_mem_write, &bad_out,
                                     sizeof mo, stream_mem_write, &bad_mtp, &nm) == CHONK_SHELF_EIO);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.entry_count == 1 && st.corrupt_purged == 0);
        flip_last_byte(path);
        CHECK(chonk_shelf_get_stream(s, tok, 2, ro, sizeof ro,
                                     sizeof ko, stream_mem_write, &good_out,
                                     sizeof mo, stream_mem_write, &good_mtp, &nm) == CHONK_SHELF_MISS);
        CHECK(chonk_shelf_stats(s, &st) == CHONK_SHELF_OK);
        CHECK(st.entry_count == 0 && st.corrupt_purged == 1);
        CHECK(count_sfx(dir, ".chks") == 0);
        chonk_shelf_close(s);
    }

    /* Scenario 11: verify hardware/software CRC-32 matches portable IEEE 802.3 bit-by-bit reference */
    {
        const char *dir = fresh_dir();
        chonk_shelf *s = chonk_shelf_open(dir, MAX_BYTES, MODEL_SHA, KV);
        CHECK(s != NULL);
        const int32_t tok[3] = { 7, 11, 13 };
        uint8_t r[19], k[37], m[5]; /* odd lengths exercise 8/4/2/1-byte CRC tail paths */
        fill(r, sizeof r, 31); fill(k, sizeof k, 32); fill(m, sizeof m, 33);
        CHECK(chonk_shelf_put(s, tok, 3, r, sizeof r, k, sizeof k, m, sizeof m) == CHONK_SHELF_OK);
        char path[4096];
        CHECK(find_checkpoint(dir, NULL, path, sizeof path));
        uint64_t got_crc = checkpoint_crc(path);
        /* Independent bit-by-bit IEEE 802.3 CRC-32 over [tok | r | k | m] */
        uint32_t ref = 0xFFFFFFFFu;
        const uint8_t *parts[4] = { (const uint8_t *)tok, r, k, m };
        const size_t   lens[4]  = { sizeof tok, sizeof r, sizeof k, sizeof m };
        for (int p = 0; p < 4; p++) {
            for (size_t i = 0; i < lens[p]; i++) {
                ref ^= parts[p][i];
                for (int b = 0; b < 8; b++)
                    ref = (ref >> 1) ^ (0xEDB88320u & (uint32_t)(-(int32_t)(ref & 1u)));
            }
        }
        ref = ~ref;
        CHECK(got_crc == (uint64_t)ref);
        chonk_shelf_close(s);
    }

    printf("test_shelf: all 11 scenarios passed\n");
    return 0;
}