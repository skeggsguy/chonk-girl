/*
 * tests/test_shelf.c — ASan/UBSan unit tests for the chonk_shelf L2 shelf.
 * Covers: round-trip, LRU eviction, restart persistence, model-SHA purge,
 * CRC corruption purge, EBIG refusal, stale .tmp cleanup.
 */
#include "chonk_shelf.h"

#include <dirent.h>
#include <fcntl.h>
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

static char *g_dirs[8];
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

    printf("test_shelf: all 7 scenarios passed\n");
    return 0;
}