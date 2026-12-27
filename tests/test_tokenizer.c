/*
 * test_tokenizer.c — chonk_tokenizer ASan/UBSan gate: exact BPE merge rank
 * order + round-trip, stale min-heap regression and sub-quadratic speed on a
 * 64 KB letters-only blob, parse_special=false prompt-injection defense, and
 * streaming UTF-8 carry across a split multi-byte character.
 */
#define _POSIX_C_SOURCE 200809L
#include "chonk_tokenizer.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static int failures = 0;
#define CHECK(cond, ...) do { if (!(cond)) { \
    printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); \
    printf("\n"); failures++; } } while (0)

/* Synthetic GPT-2 byte-level vocab: 256 base byte tokens (ids 0..255,
 * byte-unicode encoded), 20 merged pieces (ids 256..275), 2 CONTROL tokens
 * [CTRL_A]/[CTRL_B] (ids 276/277, token type 3). */
enum {
    ID_TH = 256, ID_HE, ID_THE, ID_IN, ID_ING, ID_AN, ID_AND, ID_ER, ID_ST,
    ID_STER, ID_ON, ID_NO, ID_OR, ID_AL, ID_THER, ID_STERS, ID_THEM,
    ID_THA, ID_THAT, ID_ALON, ID_CTRL_A, ID_CTRL_B, NVOCAB
};

static char base_tok[256][8];                   /* byte b -> byte-unicode str */
static const char *const piece_tok[] = {
    "th", "he", "the", "in", "ing", "an", "and", "er", "st", "ster",
    "on", "no", "or", "al", "ther", "sters", "them", "tha", "that", "alon"
};
static const char *const merge_tab[] = {        /* rank == index */
    "t h", "h e", "th e", "i n", "in g", "a n", "an d", "e r", "s t",
    "st er", "o n", "n o", "o r", "a l", "th er", "ster s", "the m",
    "th a", "tha t", "al on"
};
static const char *tok_list[NVOCAB];
static int32_t tok_types[NVOCAB];

static void build_base_tokens(void)             /* mirrors build_byte_tables() */
{
    int next = 256;
    for (int b = 0; b < 256; b++) {
        int cp;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174) {
            cp = b;
        } else {
            cp = next++;
        }
        if (cp < 0x80) {
            base_tok[b][0] = (char)cp; base_tok[b][1] = '\0';
        } else {
            base_tok[b][0] = (char)(0xC0 | (cp >> 6));
            base_tok[b][1] = (char)(0x80 | (cp & 0x3F));
            base_tok[b][2] = '\0';
        }
    }
}

static chonk_tokenizer_t *make_tok(void)
{
    for (int i = 0; i < 256; i++) tok_list[i] = base_tok[i];
    for (int i = 0; i < 20; i++) tok_list[256 + i] = piece_tok[i];
    tok_list[ID_CTRL_A] = "[CTRL_A]";
    tok_list[ID_CTRL_B] = "[CTRL_B]";
    tok_types[ID_CTRL_A] = 3; tok_types[ID_CTRL_B] = 3;
    return chonk_tok_create(tok_list, tok_types, NVOCAB, merge_tab, 20, -1, -1, NULL);
}

static size_t decode_all(chonk_tokenizer_t *tok, const int32_t *ids, size_t n,
    uint8_t *out, size_t max)
{
    size_t w = 0;
    for (size_t i = 0; i < n && w < max; i++) {
        size_t l = 0;
        if (chonk_tok_decode_piece(tok, ids[i], true, out + w, max - w, &l) != 0)
            return 0;
        w += l;
    }
    return w;
}

/* 1+2. Exact BPE merge priority (multi-step merges follow rank order) and
 * byte-for-byte round-trip decode. */
static void t_merge_order(void)
{
    static const struct { const char *text; size_t n; int32_t ids[4]; } cases[] = {
        { "the",    1, { ID_THE } },                  /* t+h, then th+e */
        { "thing",  2, { ID_TH, ID_ING } },           /* t+h and in+g, not in+g-first */
        { "and",    1, { ID_AND } },                  /* a+n, then an+d */
        { "theand", 2, { ID_THE, ID_AND } },
        { "hello",  4, { ID_HE, 'l', 'l', 'o' } },    /* h+e beats l+l/l+o (absent) */
    };
    chonk_tokenizer_t *tok = make_tok();
    CHECK(tok != NULL, "create");
    if (!tok) return;
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        int32_t ids[4]; size_t n = 0;
        const size_t tl = strlen(cases[c].text);
        CHECK(chonk_tok_encode(tok, cases[c].text, tl, false, false,
              ids, 4, &n) == 0 && n == cases[c].n,
              "[%s] n=%zu want %zu", cases[c].text, n, cases[c].n);
        for (size_t i = 0; i < n; i++)
            CHECK(ids[i] == cases[c].ids[i], "[%s] id[%zu]=%d want %d",
                  cases[c].text, i, ids[i], cases[c].ids[i]);
        uint8_t buf[64];
        const size_t w = decode_all(tok, ids, n, buf, sizeof buf);
        CHECK(w == tl && memcmp(buf, cases[c].text, w) == 0,
              "[%s] roundtrip w=%zu want %zu", cases[c].text, w, tl);
    }
    chonk_tok_destroy(tok);
}

/* 3. Stale min-heap regression + 64 KB letters-only blob: exact round-trip
 * and < 50 ms encode (sub-quadratic O(N log N), zero stale-entry corruption). */
static void t_blob_64k(void)
{
    enum { N = 65536 };
    static char blob[N];
    static int32_t ids[N];
    static uint8_t dec[N + 64];
    static const char pat[] = "theandthing";
    for (size_t i = 0; i < N; i++) blob[i] = pat[i % (sizeof pat - 1)];
    memcpy(blob + N / 2, "NEEDLE", 6);           /* embedded needle, mid-blob */
    chonk_tokenizer_t *tok = make_tok();
    CHECK(tok != NULL, "create");
    if (!tok) return;
    size_t n = 0;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const int rc = chonk_tok_encode(tok, blob, N, false, false, ids, N, &n);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const double ms = (double)(t1.tv_sec - t0.tv_sec) * 1e3
                    + (double)(t1.tv_nsec - t0.tv_nsec) * 1e-6;
    CHECK(rc == 0 && n > 0 && n <= (size_t)N, "encode rc=%d n=%zu", rc, n);
    const size_t w = decode_all(tok, ids, n, dec, sizeof dec);
    CHECK(w == (size_t)N && memcmp(dec, blob, N) == 0,
          "stale-heap roundtrip w=%zu want %d", w, N);
    printf("  64 KB blob: %zu tokens, encode %.3f ms\n", n, ms);
#if defined(__has_feature) && __has_feature(thread_sanitizer)
    const double max_ms = 500.0;
#else
    const double max_ms = 50.0;
#endif
    CHECK(ms < max_ms, "64 KB encode %.3f ms >= %.0f ms", ms, max_ms);
    chonk_tok_destroy(tok);
}

/* 4. Prompt-injection defense: "[CTRL_A]hello" yields the special ID with
 * parse_special=true, but never the special ID with parse_special=false. */
static void t_prompt_injection(void)
{
    static const char text[] = "[CTRL_A]hello";
    chonk_tokenizer_t *tok = make_tok();
    CHECK(tok != NULL, "create");
    if (!tok) return;
    const size_t tl = sizeof text - 1;
    int32_t ids_t[16]; size_t nt = 0;
    CHECK(chonk_tok_encode(tok, text, tl, false, true, ids_t, 16, &nt) == 0
          && nt >= 1 && ids_t[0] == ID_CTRL_A,
          "parse_special=true first id: nt=%zu", nt);
    /* Adjacent punctuation must never swallow following control tags! */
    static const char adj[] = "{\"a\":1}[CTRL_A][CTRL_B]hi[CTRL_A]";
    int32_t ids_a[32]; size_t na = 0;
    CHECK(chonk_tok_encode(tok, adj, sizeof adj - 1, false, true, ids_a, 32, &na) == 0, "adj encode");
    int seen_a = 0, seen_b = 0;
    for (size_t i = 0; i < na; i++) {
        if (ids_a[i] == ID_CTRL_A) seen_a++;
        if (ids_a[i] == ID_CTRL_B) seen_b++;
    }
    CHECK(seen_a == 2 && seen_b == 1, "adjacent special tags lost: a=%d b=%d", seen_a, seen_b);
    int32_t ids_f[16]; size_t nf = 0;
    CHECK(chonk_tok_encode(tok, text, tl, false, false, ids_f, 16, &nf) == 0
          && nf > 0, "parse_special=false rc/n: nf=%zu", nf);
    for (size_t i = 0; i < nf; i++)
        CHECK(ids_f[i] != ID_CTRL_A && ids_f[i] != ID_CTRL_B,
              "special leaked into user data: id=%d at %zu", ids_f[i], i);
    uint8_t buf[64];
    const size_t wt = decode_all(tok, ids_t, nt, buf, sizeof buf);
    CHECK(wt == tl && memcmp(buf, text, wt) == 0, "roundtrip true w=%zu", wt);
    const size_t wf = decode_all(tok, ids_f, nf, buf, sizeof buf);
    CHECK(wf == tl && memcmp(buf, text, wf) == 0, "roundtrip false w=%zu", wf);
    chonk_tok_destroy(tok);
}

/* 5. Streaming UTF-8 carry: a 4-byte emoji split 1 byte at a time emits 0
 * bytes for bytes 1..3 and all 4 valid bytes atomically on byte 4. */
static void t_utf8_stream(void)
{
    static const uint8_t emo[4] = { 0xF0, 0x9F, 0x9A, 0x80 };  /* U+1F680 */
    chonk_utf8_carry_t carry = { 0 };
    char out[8];
    for (int i = 0; i < 3; i++) {
        const size_t w = chonk_tok_utf8_stream_push(&carry, emo + i, 1, out, sizeof out);
        CHECK(w == 0 && carry.len == (uint8_t)(i + 1),
              "partial byte %d: w=%zu len=%u", i, w, (unsigned)carry.len);
    }
    const size_t w = chonk_tok_utf8_stream_push(&carry, emo + 3, 1, out, sizeof out);
    CHECK(w == 4 && carry.len == 0 && memcmp(out, emo, 4) == 0,
          "atomic 4-byte emit: w=%zu len=%u", w, (unsigned)carry.len);
}

/* 6. Invalid UTF-8 sanitization must encode the full expanded replacement length. */
static void t_invalid_utf8_encode(void)
{
    chonk_tokenizer_t *tok = make_tok();
    CHECK(tok != NULL, "create");
    if (!tok) return;
    /* 0xFF invalid byte expands to 3-byte U+FFFD + "hi" (5 bytes total). */
    static const char bad[] = { (char)0xFF, 'h', 'i' };
    int32_t ids[32]; size_t n = 0;
    CHECK(chonk_tok_encode(tok, bad, sizeof bad, false, false, ids, 32, &n) == 0 && n >= 5,
          "invalid utf8 encode expanded: n=%zu", n);
    uint8_t dec[32];
    size_t w = decode_all(tok, ids, n, dec, sizeof dec);
    static const uint8_t want[5] = { 0xEF, 0xBF, 0xBD, 'h', 'i' };
    CHECK(w == 5 && memcmp(dec, want, 5) == 0, "invalid utf8 roundtrip w=%zu", w);
    chonk_tok_destroy(tok);
}

typedef struct {
    const chonk_tokenizer_t *tok;
    int tid;
    int ok;
} tok_mt_arg_t;

static void *tok_mt_worker(void *arg)
{
    tok_mt_arg_t *a = (tok_mt_arg_t *)arg;
    static const char *const samples[4] = {
        "the quick brown fox jumps over 1234567890 lazy dogs",
        "[CTRL_A]hello world[CTRL_B] testing concurrent pcre2 encode",
        "another thread running token counting and vision text segments",
        "123456789!@#$%^&*()_+-=[]{}|;':\",./<>? the and ing"
    };
    int32_t ids[256];
    a->ok = 1;
    for (int iter = 0; iter < 200; iter++) {
        const char *s = samples[(a->tid + iter) & 3];
        size_t n = 0;
        if (chonk_tok_encode(a->tok, s, strlen(s), false, true, ids, 256, &n) != 0 || n == 0) {
            a->ok = 0;
            break;
        }
    }
    return NULL;
}

/* 7. Concurrent chonk_tok_encode() across threads (TSan regression gate). */
static void t_concurrent_encode(void)
{
    chonk_tokenizer_t *tok = make_tok();
    CHECK(tok != NULL, "create");
    if (!tok) return;
    pthread_t th[4];
    tok_mt_arg_t args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tok = tok; args[i].tid = i; args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, tok_mt_worker, &args[i]) == 0, "pthread_create %d", i);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "mt worker %d ok", i);
    }
    chonk_tok_destroy(tok);
}

/* Minimal GGUF v3 binary write helpers for testing chonk_tok_load_gguf(). */
static void wr_u32(FILE *f, uint32_t v) { fwrite(&v, 4, 1, f); }
static void wr_u64(FILE *f, uint64_t v) { fwrite(&v, 8, 1, f); }
static void wr_str(FILE *f, const char *s) {
    uint64_t l = (uint64_t)strlen(s);
    wr_u64(f, l);
    if (l > 0) fwrite(s, 1, (size_t)l, f);
}

/* 8. chonk_tok_load_gguf() round-trip, bos/eos getters, gguf_skip_val coverage,
 *    duplicate-key handling, and malformed GGUF rejection. */
static void t_load_gguf(void)
{
    for (int i = 0; i < 256; i++) tok_list[i] = base_tok[i];
    for (int i = 0; i < 20; i++) tok_list[256 + i] = piece_tok[i];
    tok_list[ID_CTRL_A] = "[CTRL_A]";
    tok_list[ID_CTRL_B] = "[CTRL_B]";
    memset(tok_types, 0, sizeof(tok_types));
    tok_types[ID_CTRL_A] = 3;
    tok_types[ID_CTRL_B] = 3;

    char path[] = "/tmp/chonk_test_tok_XXXXXX";
    int fd = mkstemp(path);
    CHECK(fd >= 0, "mkstemp valid gguf");
    if (fd < 0) return;
    FILE *f = fdopen(fd, "wb");
    CHECK(f != NULL, "fdopen valid gguf");
    if (!f) { close(fd); unlink(path); return; }

    /* Write header: magic="GGUF", version=3, n_tensors=0, n_kv=12 (includes
     * extra scalar/string/array/nested-array keys for gguf_skip_val + dup tokens). */
    wr_u32(f, 0x46554747u);
    wr_u32(f, 3u);
    wr_u64(f, 0u);
    wr_u64(f, 12u);

    /* KV 1: extra uint8 scalar to skip */
    wr_str(f, "general.extra_u8"); wr_u32(f, 0u);
    uint8_t b1 = 7; fwrite(&b1, 1, 1, f);
    /* KV 2: extra string to skip */
    wr_str(f, "general.architecture"); wr_u32(f, 8u); wr_str(f, "nemochonk");
    /* KV 3: extra scalar array (uint32[2]) to skip */
    wr_str(f, "general.extra_u32_arr"); wr_u32(f, 9u); wr_u32(f, 4u); wr_u64(f, 2u);
    wr_u32(f, 11u); wr_u32(f, 22u);
    /* KV 4: extra string array (str[2]) to skip (recursive gguf_skip_val) */
    wr_str(f, "general.extra_str_arr"); wr_u32(f, 9u); wr_u32(f, 8u); wr_u64(f, 2u);
    wr_str(f, "skip_a"); wr_str(f, "skip_b");
    /* KV 5: first tokenizer.ggml.tokens (will be replaced by KV 6 to test dup free) */
    wr_str(f, "tokenizer.ggml.tokens"); wr_u32(f, 9u); wr_u32(f, 8u); wr_u64(f, 1u);
    wr_str(f, "stale");
    /* KV 6: real tokenizer.ggml.tokens */
    wr_str(f, "tokenizer.ggml.tokens"); wr_u32(f, 9u); wr_u32(f, 8u); wr_u64(f, NVOCAB);
    for (uint32_t i = 0; i < NVOCAB; i++) wr_str(f, tok_list[i]);
    /* KV 7: tokenizer.ggml.token_type */
    wr_str(f, "tokenizer.ggml.token_type"); wr_u32(f, 9u); wr_u32(f, 5u); wr_u64(f, NVOCAB);
    fwrite(tok_types, sizeof(int32_t), NVOCAB, f);
    /* KV 8: first merges (replaced by KV 9 to test dup free) */
    wr_str(f, "tokenizer.ggml.merges"); wr_u32(f, 9u); wr_u32(f, 8u); wr_u64(f, 1u);
    wr_str(f, "a b");
    /* KV 9: real merges */
    wr_str(f, "tokenizer.ggml.merges"); wr_u32(f, 9u); wr_u32(f, 8u); wr_u64(f, 20u);
    for (uint32_t i = 0; i < 20u; i++) wr_str(f, merge_tab[i]);
    /* KV 10: pre */
    wr_str(f, "tokenizer.ggml.pre"); wr_u32(f, 8u); wr_str(f, "tekken-num3");
    /* KV 11: bos_token_id */
    wr_str(f, "tokenizer.ggml.bos_token_id"); wr_u32(f, 4u); wr_u32(f, (uint32_t)ID_CTRL_A);
    /* KV 12: eos_token_id */
    wr_str(f, "tokenizer.ggml.eos_token_id"); wr_u32(f, 4u); wr_u32(f, (uint32_t)ID_CTRL_B);
    fclose(f);

    chonk_tokenizer_t *tok = chonk_tok_load_gguf(path);
    CHECK(tok != NULL, "chonk_tok_load_gguf succeeded");
    if (tok) {
        CHECK(chonk_tok_bos_id(tok) == ID_CTRL_A, "bos_id=%d want %d", chonk_tok_bos_id(tok), ID_CTRL_A);
        CHECK(chonk_tok_eos_id(tok) == ID_CTRL_B, "eos_id=%d want %d", chonk_tok_eos_id(tok), ID_CTRL_B);
        int32_t ids[16]; size_t n = 0;
        CHECK(chonk_tok_encode(tok, "theand", 6, true, false, ids, 16, &n) == 0
              && n == 3 && ids[0] == ID_CTRL_A && ids[1] == ID_THE && ids[2] == ID_AND,
              "gguf tok encode with add_bos: n=%zu ids=[%d,%d,%d]", n, ids[0], ids[1], ids[2]);
        chonk_tok_destroy(tok);
    }
    unlink(path);

    /* NULL & nonexistent paths */
    CHECK(chonk_tok_load_gguf(NULL) == NULL, "null path rejected");
    CHECK(chonk_tok_load_gguf("/tmp/chonk_nonexistent_tok_999.gguf") == NULL, "missing file rejected");
    CHECK(chonk_tok_bos_id(NULL) == -1 && chonk_tok_eos_id(NULL) == -1, "null bos/eos == -1");

    /* Malformed GGUF 1: bad magic */
    char bad1[] = "/tmp/chonk_test_tok_bad1_XXXXXX";
    fd = mkstemp(bad1);
    if (fd >= 0) {
        f = fdopen(fd, "wb");
        wr_u32(f, 0xDEADBEEFu); wr_u32(f, 3u); wr_u64(f, 0u); wr_u64(f, 0u);
        fclose(f);
        CHECK(chonk_tok_load_gguf(bad1) == NULL, "bad magic rejected");
        unlink(bad1);
    }

    /* Malformed GGUF 2: truncated tokens array / oversized count */
    char bad2[] = "/tmp/chonk_test_tok_bad2_XXXXXX";
    fd = mkstemp(bad2);
    if (fd >= 0) {
        f = fdopen(fd, "wb");
        wr_u32(f, 0x46554747u); wr_u32(f, 3u); wr_u64(f, 0u); wr_u64(f, 1u);
        wr_str(f, "tokenizer.ggml.tokens"); wr_u32(f, 9u); wr_u32(f, 8u); wr_u64(f, (1u << 23));
        fclose(f);
        CHECK(chonk_tok_load_gguf(bad2) == NULL, "oversized tokens array rejected");
        unlink(bad2);
    }

    /* Malformed GGUF 3: truncated skip_val string past EOF */
    char bad3[] = "/tmp/chonk_test_tok_bad3_XXXXXX";
    fd = mkstemp(bad3);
    if (fd >= 0) {
        f = fdopen(fd, "wb");
        wr_u32(f, 0x46554747u); wr_u32(f, 3u); wr_u64(f, 0u); wr_u64(f, 1u);
        wr_str(f, "general.trunc"); wr_u32(f, 8u); wr_u64(f, 999999u);
        fclose(f);
        CHECK(chonk_tok_load_gguf(bad3) == NULL, "truncated skip string rejected");
        unlink(bad3);
    }
}

int main(void)
{
    build_base_tokens();
    t_merge_order();
    t_blob_64k();
    t_prompt_injection();
    t_utf8_stream();
    t_invalid_utf8_encode();
    t_concurrent_encode();
    t_load_gguf();
    if (failures == 0) { printf("test_tokenizer: ALL PASSED\n"); return 0; }
    printf("test_tokenizer: %d FAILURES\n", failures);
    return 1;
}