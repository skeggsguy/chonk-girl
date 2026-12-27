/* chonk_tokenizer.c — byte-level GPT-2 / Tekken v15 BPE tokenizer: PCRE2 (UTF+UCP,
 * JIT) pre-tokenizer, FNV-1a open-addressing hash tables, O(N log N) min-heap BPE,
 * GPT-2 byte-to-unicode mapping, streaming UTF-8 carry. */
#define PCRE2_CODE_UNIT_WIDTH 8
#include "chonk_tokenizer.h"
#include <pcre2.h>
#include <stdlib.h>
#include <string.h>

#define RANK_NONE UINT32_MAX

typedef struct { uint64_t hash; const char *key; int32_t val; uint8_t used; } ht_ent_t;
typedef struct { ht_ent_t *ent; uint32_t mask; } ht_t;
typedef struct { uint32_t off, len; int32_t prev, next; } sym_t;
typedef struct { uint32_t rank; int32_t left, right; uint32_t left_len, right_len; } hent_t;
typedef struct { int32_t *out; size_t max, n, w; } enc_t;

struct chonk_tokenizer {
    const char *const *tokens;
    const int32_t *token_types;              /* may be NULL */
    char **owned_tokens;                     /* non-NULL if loaded via chonk_tok_load_gguf */
    int32_t *owned_ttypes;
    uint32_t n_vocab, n_merges, n_spec;
    int32_t bos_id, eos_id;
    uint8_t b2u[256][2], b2u_len[256];       /* byte -> 1-2 byte UTF-8 (byte-unicode) */
    int16_t u2b[324];                        /* codepoint -> byte (-1 invalid) */
    ht_t piece, merge;                       /* token str -> id ; "L\1R" -> rank */
    char **merge_keys;                       /* owned merge keys (ht stores pointers) */
    uint64_t spec_first[4];                  /* 256-bit first-byte mask of specials */
    int32_t *spec_ids, *spec_head, *spec_next;
    pcre2_code *re; bool jit;
};

static uint64_t fnv1a(const char *s)
{
    uint64_t h = 0xcbf29ce484222325ULL;
    while (*s) h = (h ^ (uint8_t)*s++) * 0x100000001b3ULL;
    return h;
}

static ht_t ht_new(uint32_t n)
{
    uint32_t cap = 16;
    while (cap < 2 * (n + 1)) cap <<= 1;
    ht_t t = { .mask = cap - 1 };
    t.ent = calloc(cap, sizeof(*t.ent));
    return t;
}

static int32_t ht_get(const ht_t *t, const char *key)
{
    uint64_t h = fnv1a(key);
    for (uint32_t i = (uint32_t)h & t->mask;; i = (i + 1) & t->mask) {
        const ht_ent_t *e = &t->ent[i];
        if (!e->used) return -1;
        if (e->hash == h && strcmp(e->key, key) == 0) return e->val;
    }
}

static void ht_put(ht_t *t, const char *key, int32_t val) /* first occurrence wins */
{
    uint64_t h = fnv1a(key);
    for (uint32_t i = (uint32_t)h & t->mask;; i = (i + 1) & t->mask) {
        ht_ent_t *e = &t->ent[i];
        if (!e->used) { e->used = 1; e->hash = h; e->key = key; e->val = val; return; }
        if (e->hash == h && strcmp(e->key, key) == 0) return;
    }
}

/* RFC 3629 sequence length at s[0..rem), 0 if invalid. */
static int utf8_seq_len(const uint8_t *s, size_t rem)
{
    uint8_t b = s[0];
    if (b < 0x80) return 1;
    if (b >= 0xC2 && b <= 0xDF) return (rem >= 2 && (s[1] & 0xC0) == 0x80) ? 2 : 0;
    if (b >= 0xE0 && b <= 0xEF) {
        if (rem < 3 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80) return 0;
        if ((b == 0xE0 && s[1] < 0xA0) || (b == 0xED && s[1] >= 0xA0)) return 0;
        return 3;
    }
    if (b >= 0xF0 && b <= 0xF4) {
        if (rem < 4 || (s[1] & 0xC0) != 0x80 || (s[2] & 0xC0) != 0x80 || (s[3] & 0xC0) != 0x80) return 0;
        if ((b == 0xF0 && s[1] < 0x90) || (b == 0xF4 && s[1] > 0x8F)) return 0;
        return 4;
    }
    return 0;
}

static int utf8_validate(const uint8_t *s, size_t len)
{
    for (size_t i = 0; i < len;) {
        int n = utf8_seq_len(s + i, len - i);
        if (!n) return 0;
        i += (size_t)n;
    }
    return 1;
}

static size_t utf8_sanitize(const uint8_t *src, size_t len, uint8_t *dst)
{
    size_t w = 0, i = 0;
    while (i < len) {
        int n = utf8_seq_len(src + i, len - i);
        if (n > 0) { memcpy(dst + w, src + i, (size_t)n); w += (size_t)n; i += (size_t)n; }
        else { dst[w++] = 0xEF; dst[w++] = 0xBF; dst[w++] = 0xBD; i++; }
    }
    return w;
}

static bool hent_less(const hent_t *a, const hent_t *b) /* rank asc, tie-break left asc */
{
    return a->rank < b->rank || (a->rank == b->rank && a->left < b->left);
}

static void heap_push(hent_t *h, uint32_t *n, uint32_t cap, hent_t e)
{
    if (*n >= cap) return;
    uint32_t i = (*n)++;
    while (i > 0) {
        uint32_t p = (i - 1) >> 1;
        if (!hent_less(&e, &h[p])) break;
        h[i] = h[p];
        i = p;
    }
    h[i] = e;
}

static hent_t heap_pop(hent_t *h, uint32_t *n)
{
    hent_t top = h[0], last = h[--(*n)];
    if (*n == 0) return top;
    uint32_t i = 0;
    for (;;) {
        uint32_t l = 2 * i + 1, r = l + 1;
        if (l >= *n) break;
        uint32_t c = (r < *n && hent_less(&h[r], &h[l])) ? r : l;
        if (!hent_less(&h[c], &last)) break;
        h[i] = h[c];
        i = c;
    }
    h[i] = last;
    return top;
}

static void build_byte_tables(chonk_tokenizer_t *t)
{
    int next = 256;
    for (int b = 0; b < 256; b++) {
        t->u2b[b] = (int16_t)b;
        if (b >= 33 && b <= 126) {
            t->b2u[b][0] = (uint8_t)b;
            t->b2u_len[b] = 1;
        } else {
            int cp = ((b >= 161 && b <= 172) || b >= 174) ? b : next++;
            t->u2b[cp] = (int16_t)b;
            t->b2u[b][0] = (uint8_t)(0xC0 | (cp >> 6));
            t->b2u[b][1] = (uint8_t)(0x80 | (cp & 0x3F));
            t->b2u_len[b] = 2;
        }
    }
}

void chonk_tok_destroy(chonk_tokenizer_t *tok)
{
    if (!tok) return;
    free(tok->piece.ent); free(tok->merge.ent);
    for (uint32_t i = 0; i < tok->n_merges; i++) free(tok->merge_keys[i]);
    free(tok->merge_keys);
    if (tok->owned_tokens) {
        for (uint32_t i = 0; i < tok->n_vocab; i++) free(tok->owned_tokens[i]);
        free(tok->owned_tokens);
    }
    free(tok->owned_ttypes);
    free(tok->spec_ids); free(tok->spec_head); free(tok->spec_next);
    if (tok->re) pcre2_code_free(tok->re);
    free(tok);
}

static const char PAT_NUM3[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}{1,3}(?=(?:\\p{N}{3})*(?!\\p{N}))| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

static const char PAT_TEKKEN[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*|"
    "\\p{N}+| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+";

chonk_tokenizer_t *chonk_tok_create(const char *const *tokens,
    const int32_t *token_types, uint32_t n_vocab, const char *const *merges,
    uint32_t n_merges, int32_t bos_id, int32_t eos_id, const char *pre_type)
{
    if (tokens == NULL && n_vocab > 0) return NULL;
    chonk_tokenizer_t *t = calloc(1, sizeof(*t));
    if (!t) return NULL;
    t->tokens = tokens; t->token_types = token_types;
    t->n_vocab = n_vocab; t->n_merges = n_merges;
    t->bos_id = bos_id; t->eos_id = eos_id;
    build_byte_tables(t);
    uint32_t nspec = 0;
    for (uint32_t i = 0; i < n_vocab; i++) {
        int32_t ty = token_types ? token_types[i] : 0;
        if (ty == 3 || ty == 4) nspec++;
    }
    t->spec_head = malloc(256 * sizeof(int32_t));
    if (nspec) {
        t->spec_ids = malloc(nspec * sizeof(int32_t));
        t->spec_next = malloc(nspec * sizeof(int32_t));
    }
    t->piece = ht_new(n_vocab);
    if (n_merges) t->merge = ht_new(n_merges);
    if (n_merges) t->merge_keys = calloc(n_merges, sizeof(*t->merge_keys));
    if (!t->spec_head || (nspec && (!t->spec_ids || !t->spec_next)) ||
        (n_vocab && !t->piece.ent) || (n_merges && !t->merge.ent) ||
        (n_merges && !t->merge_keys)) goto fail;
    for (uint32_t i = 0; i < 256; i++) t->spec_head[i] = -1;
    for (uint32_t i = 0; i < n_vocab; i++) {
        int32_t ty = token_types ? token_types[i] : 0;
        if (ty == 3 || ty == 4) {
            uint8_t fb = (uint8_t)tokens[i][0];
            t->spec_ids[t->n_spec] = (int32_t)i;
            t->spec_first[fb >> 6] |= 1ULL << (fb & 63);
            t->spec_next[t->n_spec] = t->spec_head[fb];
            t->spec_head[fb] = (int32_t)t->n_spec++;
        } else ht_put(&t->piece, tokens[i], (int32_t)i);
    }
    for (uint32_t i = 0; i < n_merges; i++) {   /* "left right" -> "left\1right" */
        const char *sp = strchr(merges[i], ' ');
        if (!sp) continue;
        size_t nl = (size_t)(sp - merges[i]), rl = strlen(sp + 1);
        char *key = malloc(nl + rl + 2);
        if (!key) goto fail;
        memcpy(key, merges[i], nl); key[nl] = 1; memcpy(key + nl + 1, sp + 1, rl + 1);
        ht_put(&t->merge, key, (int32_t)i);   /* ht stores the pointer: keep it */
        t->merge_keys[i] = key;               /* owned; freed in chonk_tok_destroy */
    }
    const char *pat = (pre_type && strcmp(pre_type, "tekken") == 0) ? PAT_TEKKEN : PAT_NUM3;
    int ec = 0; PCRE2_SIZE eo = 0;
    t->re = pcre2_compile((PCRE2_SPTR)pat, PCRE2_ZERO_TERMINATED, PCRE2_UTF | PCRE2_UCP, &ec, &eo, NULL);
    if (!t->re) goto fail;
    t->jit = pcre2_jit_compile(t->re, PCRE2_JIT_COMPLETE) == 0;
    return t;
fail:
    chonk_tok_destroy(t);
    return NULL;
}

static void enc_put(enc_t *e, int32_t id) { e->n++; if (e->w < e->max) e->out[e->w++] = id; }

static void push_pair(const chonk_tokenizer_t *tok, const uint8_t *bu, const sym_t *sym,
    hent_t *heap, uint32_t *hn, uint32_t cap, int32_t L, int32_t R, char *key)
{
    uint32_t ll = sym[L].len, rl = sym[R].len, rank;
    if (tok->n_merges > 0) {                    /* rank from merge table */
        memcpy(key, bu + sym[L].off, ll);
        key[ll] = 1;                            /* 0x01 sep: never in byte-unicode content,
                                                 * survives fnv1a/strcmp (NUL would truncate) */
        memcpy(key + ll + 1, bu + sym[R].off, rl);
        key[ll + 1 + rl] = '\0';
        int32_t r = ht_get(&tok->merge, key);
        rank = r < 0 ? RANK_NONE : (uint32_t)r;
    } else {                                    /* vocab-order rank = merged id */
        memcpy(key, bu + sym[L].off, ll + rl);
        key[ll + rl] = '\0';
        int32_t id = ht_get(&tok->piece, key);
        rank = id < 0 ? RANK_NONE : (uint32_t)id;
    }
    if (rank != RANK_NONE) {
        hent_t en = { rank, L, R, ll, rl };
        heap_push(heap, hn, cap, en);
    }
}

static int bpe_span(const chonk_tokenizer_t *tok, const uint8_t *buf,
    size_t off, size_t slen, enc_t *e)
{
    if (slen == 0) return 0;
    size_t ncp = 2 * slen;                      /* max codepoints after byte->unicode */
    uint8_t *bu = malloc(ncp + 1);
    sym_t *sym = malloc((2 * ncp + 4) * sizeof(sym_t));
    hent_t *heap = malloc((3 * ncp + 8) * sizeof(hent_t));
    char *key = malloc(ncp + 8);
    int rc = 0;
    if (!bu || !sym || !heap || !key) { rc = -1; goto done; }
    size_t bn = 0;                              /* 1. bytes -> byte-unicode string */
    for (size_t i = 0; i < slen; i++) {
        uint8_t b = buf[off + i];
        bu[bn++] = tok->b2u[b][0];
        if (tok->b2u_len[b] == 2) bu[bn++] = tok->b2u[b][1];
    }
    bu[bn] = '\0';
    /* Tekken (ignore_merges=true): if whole pre-tokenized piece is in vocab, emit directly. */
    {
        int32_t whole_id = ht_get(&tok->piece, (const char *)bu);
        if (whole_id >= 0) {
            enc_put(e, whole_id);
            goto done;
        }
    }
    uint32_t nsym = 0, hn = 0, ns = 0;          /* 2. split into codepoint symbols */
    int32_t head = -1, tail = -1;
    for (size_t i = 0; i < bn;) {
        int cl = bu[i] >= 0x80 ? 2 : 1;
        int32_t idx = (int32_t)nsym++;
        sym[idx].off = (uint32_t)i; sym[idx].len = (uint32_t)cl;
        sym[idx].prev = tail; sym[idx].next = -1;
        if (tail != -1) sym[tail].next = idx;
        if (head == -1) head = idx;
        tail = idx;
        i += (size_t)cl;
    }
    ns = nsym;
    uint32_t hcap = (uint32_t)(3 * ncp + 8);
    for (int32_t i = head; i != -1 && sym[i].next != -1; i = sym[i].next)
        push_pair(tok, bu, sym, heap, &hn, hcap, i, sym[i].next, key);
    while (hn > 0) {                            /* 3. min-heap merge loop */
        hent_t en = heap_pop(heap, &hn);
        int32_t L = en.left, R = en.right;
        if (sym[L].len == 0 || sym[R].len == 0 || sym[L].next != R ||
            sym[L].len != en.left_len || sym[R].len != en.right_len) continue;
        int32_t P = sym[L].prev, N = sym[R].next, M = (int32_t)ns++;
        sym[M].off = sym[L].off; sym[M].len = sym[L].len + sym[R].len;
        sym[M].prev = P; sym[M].next = N;
        if (P != -1) sym[P].next = M; else head = M;
        if (N != -1) sym[N].prev = M;
        sym[L].len = 0; sym[R].len = 0;
        if (P != -1) push_pair(tok, bu, sym, heap, &hn, hcap, P, M, key);
        if (N != -1) push_pair(tok, bu, sym, heap, &hn, hcap, M, N, key);
    }
    for (int32_t i = head; i != -1; i = sym[i].next) { /* 4. emit token ids */
        memcpy(key, bu + sym[i].off, sym[i].len);
        key[sym[i].len] = '\0';
        int32_t id = ht_get(&tok->piece, key);
        if (id < 0) { rc = -1; goto done; }
        enc_put(e, id);
    }
done:
    free(bu); free(sym); free(heap); free(key);
    return rc;
}

int chonk_tok_encode(const chonk_tokenizer_t *tok, const char *text, size_t len,
    bool add_bos, bool parse_special, int32_t *out_ids, size_t max_out, size_t *out_n)
{
    if (out_n) *out_n = 0;
    if (!tok || (!text && len > 0)) return -1;
    const uint8_t *buf = (const uint8_t *)text;
    uint8_t *san = NULL;
    if (len > 0 && !utf8_validate(buf, len)) {
        if (len > (SIZE_MAX - 1u) / 3u) return -1;
        san = malloc(3 * len + 1);
        if (!san) return -1;
        len = utf8_sanitize(buf, len, san);
        buf = san;
    }
    pcre2_match_data *md = pcre2_match_data_create_from_pattern(tok->re, NULL);
    if (!md) { free(san); return -1; }
    enc_t e = { out_ids, max_out, 0, 0 };
    int err = 0;
    if (add_bos && tok->bos_id >= 0) enc_put(&e, tok->bos_id);
    for (size_t pos = 0; pos < len && !err;) {
        /* When parse_special is enabled, find the earliest special token at or
         * after `pos` BEFORE running the PCRE2 regex so punctuation adjacent to
         * a control tag (e.g. `}[/MODEL_SETTINGS][INST][IMG]`) never swallows
         * the tag's opening bracket! */
        size_t seg_end = len;
        int32_t next_best = -1;
        size_t next_bestlen = 0;
        if (parse_special && tok->n_spec) {
            for (size_t scan = pos; scan < len; scan++) {
                uint8_t b = buf[scan];
                if (tok->spec_first[b >> 6] & (1ULL << (b & 63))) {
                    int32_t best = -1;
                    size_t bestlen = 0;
                    for (int32_t s = tok->spec_head[b]; s != -1; s = tok->spec_next[s]) {
                        const char *st = tok->tokens[tok->spec_ids[s]];
                        size_t sl = strlen(st);
                        if (sl > bestlen && sl <= len - scan && memcmp(buf + scan, st, sl) == 0) {
                            best = tok->spec_ids[s]; bestlen = sl;
                        }
                    }
                    if (best >= 0) {
                        seg_end = scan;
                        next_best = best;
                        next_bestlen = bestlen;
                        break;
                    }
                }
            }
        }
        /* Run PCRE2 + BPE strictly within [pos, seg_end). */
        while (pos < seg_end && !err) {
            int mrc = tok->jit ? pcre2_jit_match(tok->re, (PCRE2_SPTR)buf, seg_end, pos, PCRE2_NO_UTF_CHECK, md, NULL)
                               : pcre2_match(tok->re, (PCRE2_SPTR)buf, seg_end, pos, PCRE2_NO_UTF_CHECK, md, NULL);
            if (mrc < 1) { err = bpe_span(tok, buf, pos, seg_end - pos, &e) != 0; pos = seg_end; break; }
            PCRE2_SIZE *ov = pcre2_get_ovector_pointer(md);
            if (ov[1] <= ov[0]) { pos++; continue; } /* empty-match guard */
            if (ov[0] > pos) err = bpe_span(tok, buf, pos, ov[0] - pos, &e) != 0;
            if (!err) err = bpe_span(tok, buf, ov[0], ov[1] - ov[0], &e) != 0;
            pos = ov[1];
        }
        if (!err && next_best >= 0) {
            enc_put(&e, next_best);
            pos = seg_end + next_bestlen;
        }
    }
    pcre2_match_data_free(md);
    free(san);
    if (out_n) *out_n = e.n;
    if (err) return -1;
    return e.n <= max_out ? 0 : -1;
}

int chonk_tok_decode_piece(const chonk_tokenizer_t *tok, int32_t id,
    bool include_special, uint8_t *out, size_t max_out, size_t *out_len)
{
    if (out_len) *out_len = 0;
    if (!tok || id < 0 || (uint32_t)id >= tok->n_vocab) return -1;
    int32_t ty = tok->token_types ? tok->token_types[id] : 0;
    const char *s = tok->tokens[id];
    size_t slen = strlen(s);
    if (ty == 3 || ty == 4) {
        if (!include_special) return 0;         /* out_len stays 0 */
        if (slen > max_out) return -1;
        if (slen) memcpy(out, s, slen);
        if (out_len) *out_len = slen;
        return 0;
    }
    size_t w = 0;
    for (size_t i = 0; i < slen;) {
        uint8_t b = (uint8_t)s[i];
        uint32_t cp;
        int n;
        if (b < 0x80) { cp = b; n = 1; }
        else if ((b & 0xE0) == 0xC0) { cp = b & 0x1Fu; n = 2; }
        else if ((b & 0xF0) == 0xE0) { cp = b & 0x0Fu; n = 3; }
        else if ((b & 0xF8) == 0xF0) { cp = b & 0x07u; n = 4; }
        else return -1;
        if (i + (size_t)n > slen) return -1;
        for (int k = 1; k < n; k++) {
            uint8_t c = (uint8_t)s[i + (size_t)k];
            if ((c & 0xC0) != 0x80) return -1;
            cp = (cp << 6) | (c & 0x3Fu);
        }
        if (cp >= 324 || tok->u2b[cp] < 0 || w >= max_out) return -1;
        out[w++] = (uint8_t)tok->u2b[cp];
        i += (size_t)n;
    }
    if (out_len) *out_len = w;
    return 0;
}

size_t chonk_tok_utf8_stream_push(chonk_utf8_carry_t *carry, const uint8_t *raw,
    size_t raw_len, char *out_valid_utf8, size_t max_out)
{
    static const uint8_t REPL[3] = { 0xEF, 0xBF, 0xBD };
    size_t w = 0, i = 0;
    while (i < raw_len) {
        uint8_t b = raw[i++];
        if (carry->len == 0) {
            if (b < 0x80) { if (w < max_out) out_valid_utf8[w++] = (char)b; }
            else if ((b >= 0xC2 && b <= 0xEF) || (b >= 0xF0 && b <= 0xF4)) { carry->buf[0] = b; carry->len = 1; }
            else if (w + 3 <= max_out) { memcpy(out_valid_utf8 + w, REPL, 3); w += 3; }
            continue;
        }
        if ((b & 0xC0) != 0x80) {               /* partial sequence broken */
            if (w + 3 <= max_out) { memcpy(out_valid_utf8 + w, REPL, 3); w += 3; }
            carry->len = 0;
            i--;                                /* reprocess b as new lead */
            continue;
        }
        carry->buf[carry->len++] = b;
        uint8_t need = carry->buf[0] < 0xE0 ? 2 : (carry->buf[0] < 0xF0 ? 3 : 4);
        if (carry->len == need) {
            if (utf8_seq_len(carry->buf, need) == need) {
                if (w + need <= max_out) { memcpy(out_valid_utf8 + w, carry->buf, need); w += need; }
            } else if (w + 3 <= max_out) { memcpy(out_valid_utf8 + w, REPL, 3); w += 3; }
            carry->len = 0;
        }
    }
    return w;
}

size_t chonk_tok_utf8_stream_flush(chonk_utf8_carry_t *carry, char *out_valid_utf8, size_t max_out)
{
    if (carry->len == 0) return 0;
    carry->len = 0;
    if (max_out < 3) return 0;
    memcpy(out_valid_utf8, "\xEF\xBF\xBD", 3);
    return 3;
}

int32_t chonk_tok_bos_id(const chonk_tokenizer_t *tok) { return tok ? tok->bos_id : -1; }
int32_t chonk_tok_eos_id(const chonk_tokenizer_t *tok) { return tok ? tok->eos_id : -1; }

#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <sys/stat.h>

static bool gguf_rd_bytes(FILE *f, void *dst, size_t n) {
    return fread(dst, 1, n, f) == n;
}
static bool gguf_rd_u32(FILE *f, uint32_t *out) { return gguf_rd_bytes(f, out, 4); }
static bool gguf_rd_u64(FILE *f, uint64_t *out) { return gguf_rd_bytes(f, out, 8); }
static bool gguf_skip_bytes(FILE *f, uint64_t n, uint64_t file_size) {
    off_t cur = ftello(f);
    if (cur < 0 || (uint64_t)cur > file_size || n > file_size - (uint64_t)cur) return false;
    if (n > (uint64_t)LLONG_MAX) return false;
    return fseeko(f, (off_t)n, SEEK_CUR) == 0;
}
static char *gguf_rd_str(FILE *f) {
    uint64_t len = 0;
    if (!gguf_rd_u64(f, &len) || len > (16u * 1024u * 1024u)) return NULL;
    char *s = (char *)malloc((size_t)len + 1u);
    if (!s) return NULL;
    if (len > 0 && !gguf_rd_bytes(f, s, (size_t)len)) { free(s); return NULL; }
    s[len] = '\0';
    return s;
}
static bool gguf_skip_val(FILE *f, uint32_t t, uint64_t file_size, int depth) {
    if (depth > 8) return false;
    static const size_t scalar_sz[13] = { 1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8 };
    if (t < 13 && scalar_sz[t] > 0) return gguf_skip_bytes(f, scalar_sz[t], file_size);
    if (t == 8) {
        uint64_t len = 0;
        return gguf_rd_u64(f, &len) && gguf_skip_bytes(f, len, file_size);
    }
    if (t == 9) {
        uint32_t et = 0; uint64_t cnt = 0;
        if (!gguf_rd_u32(f, &et) || !gguf_rd_u64(f, &cnt)) return false;
        if (et < 13 && scalar_sz[et] > 0) {
            uint64_t total = 0;
            if (__builtin_mul_overflow((uint64_t)scalar_sz[et], cnt, &total)) return false;
            return gguf_skip_bytes(f, total, file_size);
        }
        if (cnt > (1u << 23)) return false;
        for (uint64_t i = 0; i < cnt; i++) {
            if (!gguf_skip_val(f, et, file_size, depth + 1)) return false;
        }
        return true;
    }
    return false;
}

chonk_tokenizer_t *chonk_tok_load_gguf(const char *path)
{
    if (!path) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "chonk_tok_load_gguf: failed to open '%s': %s\n", path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fileno(f), &st) != 0 || st.st_size < 24) {
        fprintf(stderr, "chonk_tok_load_gguf: invalid GGUF file '%s'\n", path);
        fclose(f);
        return NULL;
    }
    uint64_t file_size = (uint64_t)st.st_size;

    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!gguf_rd_u32(f, &magic) || !gguf_rd_u32(f, &ver) ||
        !gguf_rd_u64(f, &n_tensors) || !gguf_rd_u64(f, &n_kv) ||
        magic != 0x46554747u || ver != 3u) {
        fclose(f);
        return NULL;
    }

    char **tokens = NULL; uint32_t n_vocab = 0;
    int32_t *ttypes = NULL; uint32_t n_ttypes = 0;
    char **merges = NULL; uint32_t n_merges = 0;
    char *pre = NULL;
    int32_t bos = 1, eos = 2;
    bool ok = true;

    for (uint64_t i = 0; i < n_kv && ok; i++) {
        char *key = gguf_rd_str(f);
        uint32_t vtype = 0;
        if (!key || !gguf_rd_u32(f, &vtype)) { free(key); ok = false; break; }

        if (strcmp(key, "tokenizer.ggml.tokens") == 0 && vtype == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!gguf_rd_u32(f, &et) || !gguf_rd_u64(f, &cnt) || et != 8 || cnt > (1u << 22)) {
                ok = false;
            } else {
                if (tokens) {
                    for (uint32_t k = 0; k < n_vocab; k++) free(tokens[k]);
                    free(tokens);
                    tokens = NULL; n_vocab = 0;
                }
                tokens = (char **)calloc((size_t)cnt, sizeof(char *));
                if (!tokens && cnt > 0) { ok = false; }
                else {
                    n_vocab = (uint32_t)cnt;
                    for (uint64_t j = 0; j < cnt && ok; j++) {
                        tokens[j] = gguf_rd_str(f);
                        if (!tokens[j]) ok = false;
                    }
                }
            }
        } else if (strcmp(key, "tokenizer.ggml.token_type") == 0 && vtype == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!gguf_rd_u32(f, &et) || !gguf_rd_u64(f, &cnt) || (et != 4 && et != 5) || cnt > (1u << 22)) {
                ok = false;
            } else {
                free(ttypes);
                ttypes = (int32_t *)malloc((size_t)cnt * sizeof(int32_t));
                n_ttypes = (uint32_t)cnt;
                if (!ttypes || !gguf_rd_bytes(f, ttypes, (size_t)cnt * sizeof(int32_t))) ok = false;
            }
        } else if (strcmp(key, "tokenizer.ggml.merges") == 0 && vtype == 9) {
            uint32_t et = 0; uint64_t cnt = 0;
            if (!gguf_rd_u32(f, &et) || !gguf_rd_u64(f, &cnt) || et != 8 || cnt > (1u << 23)) {
                ok = false;
            } else {
                if (merges) {
                    for (uint32_t k = 0; k < n_merges; k++) free(merges[k]);
                    free(merges);
                    merges = NULL; n_merges = 0;
                }
                merges = (char **)calloc((size_t)cnt, sizeof(char *));
                if (!merges && cnt > 0) { ok = false; }
                else {
                    n_merges = (uint32_t)cnt;
                    for (uint64_t j = 0; j < cnt && ok; j++) {
                        merges[j] = gguf_rd_str(f);
                        if (!merges[j]) ok = false;
                    }
                }
            }
        } else if (strcmp(key, "tokenizer.ggml.pre") == 0 && vtype == 8) {
            free(pre);
            pre = gguf_rd_str(f);
            if (!pre) ok = false;
        } else if (strcmp(key, "tokenizer.ggml.bos_token_id") == 0 && (vtype == 4 || vtype == 5)) {
            uint32_t v = 0;
            if (!gguf_rd_u32(f, &v)) ok = false;
            else bos = (int32_t)v;
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0 && (vtype == 4 || vtype == 5)) {
            uint32_t v = 0;
            if (!gguf_rd_u32(f, &v)) ok = false;
            else eos = (int32_t)v;
        } else {
            if (!gguf_skip_val(f, vtype, file_size, 0)) ok = false;
        }
        free(key);
    }
    fclose(f);

    chonk_tokenizer_t *tok = NULL;
    if (ok && tokens && n_vocab > 0) {
        tok = chonk_tok_create((const char *const *)tokens,
                               (n_ttypes == n_vocab) ? ttypes : NULL,
                               n_vocab,
                               (const char *const *)merges, n_merges,
                               bos, eos, pre ? pre : "tekken-num3");
        if (tok) {
            tok->owned_tokens = tokens;
            tokens = NULL;
            if (n_ttypes == n_vocab) {
                tok->owned_ttypes = ttypes;
                ttypes = NULL;
            }
        }
    }
    if (tokens) {
        for (uint32_t i = 0; i < n_vocab; i++) free(tokens[i]);
        free(tokens);
    }
    if (merges) {
        for (uint32_t i = 0; i < n_merges; i++) free(merges[i]);
        free(merges);
    }
    free(ttypes);
    free(pre);
    return tok;
}