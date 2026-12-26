/*
 * chonky_server.c — Production HTTP/1.1 + SSE inference server for chonky-girl.
 *
 * Features:
 *   - Dedicated kqueue non-blocking I/O loop (127.0.0.1 default, SO_NOSIGPIPE,
 *     EVFILT_WRITE backpressure, 15s SSE keepalive timer, EVFILT_SIGNAL SIGTERM).
 *   - Dedicated engine thread driving chonk_sched_step() (0% CPU when idle).
 *   - OpenAI POST /v1/chat/completions (streaming & non-streaming, tools,
 *     incremental tool-argument deltas, reasoning_content, response_format
 *     JSON schema grammar, cached_tokens, vision image_url, X-Lane: utility).
 *   - Anthropic POST /v1/messages (streaming & non-streaming, thinking +
 *     budget_tokens enforcement, tool_use / tool_result, input_json_delta,
 *     cache_read_input_tokens, vision base64 image, X-Lane: utility).
 *   - GET /health, GET /slots, GET /v1/models.
 *   - Pre-parse body cap (HTTP 413), overload shedding (HTTP 429),
 *     client disconnect -> chonk_sched_cancel(), SIGTERM -> chonk_sched_flush_shelf().
 *   - Optional --mock-engine mode for fast Tier-1 HTTP/SSE contract tests (< 32 MiB).
 */
#define _DARWIN_C_SOURCE

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/event.h>
#include <sys/socket.h>
#include <sys/sysctl.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include <json-c/json.h>

#include "chonk_chat.h"
#include "chonk_chat_tokens.h"
#include "chonk_contract.h"
#include "chonk_gguf.h"
#include "chonk_grammar.h"
#include "chonk_model.h"
#include "chonk_sampler.h"
#include "chonk_scheduler.h"
#include "chonk_shelf.h"
#include "chonk_tokenizer.h"
#include "chonk_vision.h"

#define SRV_MAX_CONNS         128
#define SRV_MAX_HEADER_BYTES  (64u * 1024u)
#define SRV_MAX_OUTBUF_BYTES  (4u * 1024u * 1024u)
#define SRV_KEEPALIVE_SEC     15
#define SRV_WAKE_IDENT        1u
#define SRV_TIMER_IDENT       2u

static uint64_t monotonic_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec;
}

/* ------------------------------------------------------------------ */
/* Dynamic byte buffer                                                 */
/* ------------------------------------------------------------------ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
} sbuf_t;

static bool sbuf_append(sbuf_t *b, const char *s, size_t n) {
    if (n == 0) return true;
    if (b->len + n + 1 > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 1024;
        while (ncap < b->len + n + 1) ncap *= 2;
        char *nd = (char *)realloc(b->data, ncap);
        if (!nd) return false;
        b->data = nd;
        b->cap = ncap;
    }
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

static bool sbuf_append_str(sbuf_t *b, const char *s) {
    return sbuf_append(b, s, strlen(s));
}

static void sbuf_free(sbuf_t *b) {
    free(b->data);
    b->data = NULL;
    b->len = b->cap = 0;
}

/* ------------------------------------------------------------------ */
/* Mock backend for fast Tier-1 HTTP/SSE contract tests (< 32 MiB)     */
/* ------------------------------------------------------------------ */

#define MOCK_VOCAB 288u
#define MOCK_EOS   2

static const char *kMockBase[32] = {
    "<unk>", "<s>", "</s>",
    "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "[IMG]",
    "Let\xc4\xa0", "me\xc4\xa0", "think", ".", "Hello", "\xc4\xa0world", "!", "\xc4\xa0",
    "read_file", "{\"path\":", "\"main.c\"", "}", "The\xc4\xa0", "answer\xc4\xa0",
    "is\xc4\xa0", "42", "done", "ok", "yes", "no", "{", "\"a\":1", "}", "\xc4\x8a"
};
static const int32_t kMockBaseTypes[32] = {
    3, 3, 3, 3, 3, 3, 3, 3,
    1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
};

static chonk_tokenizer_t *create_mock_tokenizer(void) {
    /* Build 288-token byte-complete GPT-2 vocab: 0..31 scripted + 32..287 all 256 byte tokens */
    static char byte_strs[256][4];
    static const char *toks[MOCK_VOCAB];
    static int32_t types[MOCK_VOCAB];
    for (int i = 0; i < 32; i++) { toks[i] = kMockBase[i]; types[i] = kMockBaseTypes[i]; }
    int n_ext = 0;
    for (int b = 0; b < 256; b++) {
        uint32_t cp;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = (uint32_t)b;
        } else {
            cp = 256u + (uint32_t)(n_ext++);
        }
        char *dst = byte_strs[b];
        if (cp < 0x80u) {
            dst[0] = (char)cp; dst[1] = '\0';
        } else {
            dst[0] = (char)(0xC0u | (cp >> 6));
            dst[1] = (char)(0x80u | (cp & 0x3Fu));
            dst[2] = '\0';
        }
        toks[32 + b] = dst;
        types[32 + b] = 1;
    }
    return chonk_tok_create(toks, types, MOCK_VOCAB, NULL, 0, 1, MOCK_EOS, "tekken-num3");
}

typedef struct mock_engine {
    chonk_kv_pool_t *kvp;
    uint32_t         n_slots;
    uint32_t         slot_pos[CHONK_MAX_SLOTS];
    uint32_t         slot_step[CHONK_MAX_SLOTS];
    int32_t          slot_mode[CHONK_MAX_SLOTS]; /* 0=think+text, 1=tool, 2=json, 3=fail decode */
    uint32_t         slot_pages[CHONK_MAX_SLOTS][64];
    uint32_t         slot_n_pages[CHONK_MAX_SLOTS];
    uint32_t         delay_ms;
} mock_engine_t;

static chonk_kv_pool_t *mock_kv_pool(void *ctx) { return ((mock_engine_t *)ctx)->kvp; }
static uint32_t mock_slot_pos(void *ctx, uint32_t sl) { return ((mock_engine_t *)ctx)->slot_pos[sl]; }

static void mock_slot_reset(void *ctx, uint32_t sl) {
    mock_engine_t *m = (mock_engine_t *)ctx;
    for (uint32_t i = 0; i < m->slot_n_pages[sl]; i++) {
        chonk_kv_pool_release(m->kvp, m->slot_pages[sl][i]);
    }
    m->slot_n_pages[sl] = 0;
    m->slot_pos[sl] = 0;
    m->slot_step[sl] = 0;
    m->slot_mode[sl] = 0;
}

static void mock_fill_logits(mock_engine_t *m, uint32_t sl, float *out) {
    /* Scripted deterministic token sequences:
     *   mode 0 (default): [THINK] "Let " "me " "think" "." [/THINK] "Hello" " world" "!" </s>
     *   mode 1 (tool):    [THINK] "Let " "think" [/THINK] [TOOL_CALLS] "read_file" [ARGS] "{\"path\":" "\"main.c\"" "}" </s>
     *   mode 2 (json):    "{" "\"a\":1" "}" </s> */
    static const int32_t seq0[] = { 3, 8, 9, 10, 11, 4, 12, 13, 14, MOCK_EOS };
    static const int32_t seq1[] = { 3, 8, 10, 4, 5, 16, 6, 17, 18, 19, MOCK_EOS };
    static const int32_t seq2[] = { 28, 29, 30, MOCK_EOS };
    const int32_t *seq = seq0;
    uint32_t slen = (uint32_t)(sizeof(seq0) / sizeof(seq0[0]));
    if (m->slot_mode[sl] == 1) { seq = seq1; slen = (uint32_t)(sizeof(seq1) / sizeof(seq1[0])); }
    else if (m->slot_mode[sl] == 2) { seq = seq2; slen = (uint32_t)(sizeof(seq2) / sizeof(seq2[0])); }

    uint32_t st = m->slot_step[sl]++;
    int32_t want = (st < slen) ? seq[st] : MOCK_EOS;
    if (m->slot_mode[sl] == 3) want = 8; /* emit a parser-visible token before decode failure */
    for (uint32_t v = 0; v < MOCK_VOCAB; v++) out[v] = -5.0f;
    out[want] = 20.0f;
}

static int mock_ensure_pages(mock_engine_t *m, uint32_t sl, uint32_t end_pos) {
    uint32_t need = (end_pos + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
    if (need > 64u) need = 64u;
    while (m->slot_n_pages[sl] < need) {
        uint32_t pp = 0;
        if (chonk_kv_pool_alloc_pages(m->kvp, 1u, &pp) != CHONK_KV_OK) return -1;
        m->slot_pages[sl][m->slot_n_pages[sl]++] = pp;
    }
    return 0;
}

static bool mock_toks_contain_ascii(const int32_t *tokens, uint32_t n, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0 || n < nl) return false;
    for (uint32_t i = 0; i + nl <= n; i++) {
        bool ok = true;
        for (size_t j = 0; j < nl; j++) {
            if (tokens[i + j] != 32 + (int32_t)(unsigned char)needle[j]) { ok = false; break; }
        }
        if (ok) return true;
    }
    return false;
}

static int mock_slot_prefill(void *ctx, uint32_t sl, const int32_t *tokens,
                             uint32_t n_tokens, bool compute_logits, float *out_logits) {
    mock_engine_t *m = (mock_engine_t *)ctx;
    if (m->delay_ms > 0) usleep(m->delay_ms * 1000u);
    if (mock_toks_contain_ascii(tokens, n_tokens, "trigger_error")) return -1;
    if (mock_toks_contain_ascii(tokens, n_tokens, "trigger_mid_error")) {
        m->slot_mode[sl] = 3;
    } else if (mock_toks_contain_ascii(tokens, n_tokens, "read_file")) m->slot_mode[sl] = 1;
    else if (mock_toks_contain_ascii(tokens, n_tokens, "json_mode")) m->slot_mode[sl] = 2;
    m->slot_pos[sl] += n_tokens;
    if (mock_ensure_pages(m, sl, m->slot_pos[sl]) != 0) return -1;
    if (compute_logits && out_logits) mock_fill_logits(m, sl, out_logits);
    return 0;
}

static int mock_slot_prefill_embd(void *ctx, uint32_t sl, const float *embds,
                                  uint32_t n_tokens, bool compute_logits, float *out_logits) {
    (void)embds;
    mock_engine_t *m = (mock_engine_t *)ctx;
    m->slot_pos[sl] += n_tokens;
    if (mock_ensure_pages(m, sl, m->slot_pos[sl]) != 0) return -1;
    if (compute_logits && out_logits) mock_fill_logits(m, sl, out_logits);
    return 0;
}

static int mock_decode_batch(void *ctx, const uint32_t *slot_ids,
                             const int32_t *tokens, uint32_t B, float *out_logits) {
    (void)tokens;
    mock_engine_t *m = (mock_engine_t *)ctx;
    if (m->delay_ms > 0) usleep(m->delay_ms * 1000u);
    for (uint32_t b = 0; b < B; b++) {
        uint32_t sl = slot_ids[b];
        if (m->slot_mode[sl] == 3) return -1;
        m->slot_pos[sl] += 1u;
        if (mock_ensure_pages(m, sl, m->slot_pos[sl]) != 0) return -1;
        mock_fill_logits(m, sl, out_logits + (size_t)b * MOCK_VOCAB);
    }
    return 0;
}

static int mock_export_gdp(void *ctx, uint32_t sl, void *out) {
    uint32_t p = ((mock_engine_t *)ctx)->slot_pos[sl];
    memcpy(out, &p, sizeof(p));
    return 0;
}
static int mock_import_gdp(void *ctx, uint32_t sl, const void *in) {
    uint32_t p = 0;
    memcpy(&p, in, sizeof(p));
    ((mock_engine_t *)ctx)->slot_pos[sl] = p;
    return 0;
}
static int mock_get_pages(void *ctx, uint32_t sl, uint32_t *out, uint32_t max_p, uint32_t *out_n) {
    mock_engine_t *m = (mock_engine_t *)ctx;
    uint32_t nf = m->slot_pos[sl] / CHONK_KV_PAGE_TOKENS;
    if (nf > m->slot_n_pages[sl]) nf = m->slot_n_pages[sl];
    if (nf > max_p) nf = max_p;
    for (uint32_t i = 0; i < nf; i++) out[i] = m->slot_pages[sl][i];
    *out_n = nf;
    return 0;
}
static int mock_attach_pages(void *ctx, uint32_t sl, const uint32_t *pp, uint32_t n, const void *gdp) {
    (void)gdp;
    mock_engine_t *m = (mock_engine_t *)ctx;
    mock_slot_reset(ctx, sl);
    for (uint32_t i = 0; i < n && i < 64u; i++) {
        chonk_kv_pool_retain(m->kvp, pp[i]);
        m->slot_pages[sl][m->slot_n_pages[sl]++] = pp[i];
    }
    m->slot_pos[sl] = n * CHONK_KV_PAGE_TOKENS;
    return 0;
}
static int mock_export_kv(void *ctx, uint32_t sl, uint32_t n_pages, void *out) {
    (void)ctx; (void)sl;
    memset(out, 0x5A, (size_t)n_pages * 64u);
    return 0;
}
static int mock_import_kv(void *ctx, uint32_t sl, uint32_t n_pages, const void *in) {
    (void)in;
    mock_engine_t *m = (mock_engine_t *)ctx;
    mock_slot_reset(ctx, sl);
    if (mock_ensure_pages(m, sl, n_pages * CHONK_KV_PAGE_TOKENS) != 0) return -1;
    m->slot_pos[sl] = n_pages * CHONK_KV_PAGE_TOKENS;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Server State & Connection Structures                                */
/* ------------------------------------------------------------------ */

typedef enum {
    API_OPENAI    = 0,
    API_ANTHROPIC = 1,
} api_kind_t;

typedef enum {
    ANTH_BLK_NONE     = 0,
    ANTH_BLK_THINKING = 1,
    ANTH_BLK_TEXT     = 2,
    ANTH_BLK_TOOL     = 3,
} anth_blk_kind_t;

typedef struct srv_tool_accum {
    char   id[64];
    char   name[256];
    sbuf_t args;
} srv_tool_accum_t;

struct chonk_server;

typedef struct srv_req_ctx {
    struct chonk_server *srv;
    int                  conn_idx;
    uint64_t             conn_gen;
    uint64_t             req_id;
    api_kind_t           api;
    bool                 stream;
    bool                 include_usage;
    char                 resp_id[64];
    int64_t              created_ts;

    /* Token decode + chat stream parser */
    chonk_utf8_carry_t   utf8;
    chonk_chat_stream_t  chat;

    /* Optional JSON-schema grammar */
    chonk_grammar_t     *grammar;
    chonk_gram_state_t   gram_state;

    /* Anthropic thinking budget enforcement */
    bool                 thinking_enabled;
    uint32_t             thinking_budget;
    uint32_t             thinking_tokens_used;
    bool                 force_close_think;

    /* Anthropic SSE block state */
    bool                 anth_started;
    anth_blk_kind_t      anth_blk;
    uint32_t             anth_blk_idx;

    /* Non-streaming accumulators */
    sbuf_t               acc_thinking;
    sbuf_t               acc_text;
    srv_tool_accum_t    *acc_tools;
    uint32_t             acc_n_tools;

    /* Counters */
    uint32_t             prompt_tokens;
    uint32_t             completion_tokens;
    uint32_t             cache_read_tokens;
    bool                 finished;
} srv_req_ctx_t;

typedef struct srv_conn {
    int             fd;
    bool            active;
    uint64_t        gen;
    bool            in_done;
    bool            read_in_flight;
    bool            is_sse;
    bool            sse_headers_pending;
    bool            close_after_write;
    bool            want_write_ev;
    uint64_t        last_write_sec;

    /* Incoming HTTP buffer */
    sbuf_t          inbuf;
    size_t          header_end;
    size_t          content_len;
    bool            headers_parsed;

    /* Outgoing write queue (guarded by srv->io_mu when engine pushes) */
    sbuf_t          outbuf;
    size_t          out_sent;

    /* Associated active generation request (if any) */
    uint64_t        req_id;
    srv_req_ctx_t  *req_ctx;
} srv_conn_t;

#define SRV_IMG_CACHE_CAP          8u
#define SRV_VISION_IDLE_UNLOAD_SEC 60u

typedef struct {
    uint64_t hash1;
    uint64_t hash2;
    size_t   src_len;
    float   *embds;
    uint32_t n_tokens;
    uint32_t dim;
    uint64_t lru;
} srv_img_cache_entry_t;

typedef struct chonk_server {
    char               host[64];
    int                port;
    char               model_id[128];
    size_t             max_body_bytes;
    bool               mock_engine;
    uint32_t           mock_delay_ms;

    int                kq;
    int                listen_fd;
    volatile bool      shutting_down;

    /* Core engine objects */
    chonk_model_t     *model;
    mock_engine_t     *mock;
    chonk_tokenizer_t *tok;
    chonk_shelf       *shelf;
    chonk_vision_t    *vision;
    uint64_t           vision_last_used_sec;
    srv_img_cache_entry_t img_cache[SRV_IMG_CACHE_CAP];
    uint64_t           img_cache_clock;
    chonk_sched_t     *sched;
    uint32_t           main_max_ctx;
    uint32_t           utility_max_ctx; /* 0 = utility lane disabled */
    uint32_t           vocab_size;
    int32_t            eos_id;
    int32_t            think_close_id;
    int32_t            img_tok_id;
    int32_t            img_end_id;

    /* Pre-decoded token pieces for fast grammar masking */
    uint8_t          **piece_ptrs;
    uint16_t          *piece_lens;
    uint8_t           *piece_arena;

    /* Engine thread wakeup */
    pthread_t          engine_tid;
    bool               engine_started;
    pthread_mutex_t    wake_mu;
    pthread_cond_t     wake_cv;
    bool               engine_stop;
    bool               wake_signaled;
    bool               pending_engine_wake; /* I/O thread batch-wakeup flag */

    /* Connection table + outgoing buffer lock */
    pthread_mutex_t    io_mu;
    srv_conn_t         conns[SRV_MAX_CONNS];
    int32_t            in_flight_reads;
    uint64_t           next_gen;
    uint64_t           next_resp_seq;
} chonk_server_t;

/* ------------------------------------------------------------------ */
/* Helpers: kqueue wake, JSON formatting, HTTP response enqueue        */
/* ------------------------------------------------------------------ */

static void srv_wake_io(chonk_server_t *srv) {
    struct kevent ev;
    EV_SET(&ev, SRV_WAKE_IDENT, EVFILT_USER, 0, NOTE_TRIGGER, 0, NULL);
    (void)kevent(srv->kq, &ev, 1, NULL, 0, NULL);
}

static void srv_wake_engine(chonk_server_t *srv) {
    pthread_mutex_lock(&srv->wake_mu);
    srv->wake_signaled = true;
    pthread_cond_signal(&srv->wake_cv);
    pthread_mutex_unlock(&srv->wake_mu);
}

static void conn_finish_read_in_flight(chonk_server_t *srv, int idx) {
    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[idx];
    if (c->active && c->read_in_flight) {
        c->read_in_flight = false;
        if (srv->in_flight_reads > 0) srv->in_flight_reads--;
    }
    pthread_mutex_unlock(&srv->io_mu);
}

static const char kSseHeaders[] =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream\r\n"
    "Cache-Control: no-cache\r\n"
    "Connection: close\r\n"
    "X-Accel-Buffering: no\r\n"
    "\r\n";

/* io_mu must already be held. Returns a request ID to cancel after unlocking. */
static uint64_t conn_enqueue_locked(chonk_server_t *srv, int idx, uint64_t gen,
                                    const char *data, size_t len, bool close_after) {
    srv_conn_t *c = &srv->conns[idx];
    if (!c->active || c->gen != gen) return 0u;
    size_t pending = c->outbuf.len - c->out_sent;
    uint64_t cancel_id = 0u;
    if (pending + len > SRV_MAX_OUTBUF_BYTES || !sbuf_append(&c->outbuf, data, len)) {
        /* Slow client backpressure or allocation failure: cancel off io_mu. */
        cancel_id = c->req_id;
        c->close_after_write = true;
        return cancel_id;
    }
    if (close_after) c->close_after_write = true;
    return 0u;
}

static bool conn_flush_sse_headers_locked(srv_conn_t *c, size_t extra_len,
                                          uint64_t *out_cancel_id) {
    if (!c->sse_headers_pending) return true;
    size_t pending = c->outbuf.len - c->out_sent;
    if (pending + sizeof(kSseHeaders) - 1u + extra_len <= SRV_MAX_OUTBUF_BYTES &&
        sbuf_append(&c->outbuf, kSseHeaders, sizeof(kSseHeaders) - 1u)) {
        c->sse_headers_pending = false;
        c->is_sse = true;
        c->last_write_sec = monotonic_sec();
        return true;
    }
    if (out_cancel_id) *out_cancel_id = c->req_id;
    c->close_after_write = true;
    return false;
}

static bool conn_enqueue_from_engine(chonk_server_t *srv, int idx, uint64_t gen,
                                     const char *data, size_t len, bool close_after) {
    uint64_t cancel_id = 0u;
    bool accepted = false;
    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[idx];
    if (c->active && c->gen == gen) {
        accepted = true;
        if (conn_flush_sse_headers_locked(c, len, &cancel_id) && !c->close_after_write) {
            uint64_t locked_cancel = conn_enqueue_locked(srv, idx, gen, data, len, close_after);
            if (locked_cancel != 0u) cancel_id = locked_cancel;
        }
    }
    pthread_mutex_unlock(&srv->io_mu);

    if (cancel_id != 0u) chonk_sched_cancel(srv->sched, cancel_id);
    srv_wake_io(srv);
    return accepted;
}

static void send_http_json_gen(chonk_server_t *srv, int idx, uint64_t gen,
                               int status, const char *reason, const char *json_body) {
    size_t blen = strlen(json_body);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n"
                        "\r\n",
                        status, reason, blen);
    uint64_t cancel_id = 0u;
    pthread_mutex_lock(&srv->io_mu);
    uint64_t first_cancel = conn_enqueue_locked(srv, idx, gen, hdr, (size_t)hlen, false);
    uint64_t second_cancel = conn_enqueue_locked(srv, idx, gen, json_body, blen, true);
    cancel_id = first_cancel != 0u ? first_cancel : second_cancel;
    pthread_mutex_unlock(&srv->io_mu);
    if (cancel_id != 0u) chonk_sched_cancel(srv->sched, cancel_id);
    srv_wake_io(srv);
}

static void send_http_json(chonk_server_t *srv, int idx, int status,
                           const char *reason, const char *json_body) {
    pthread_mutex_lock(&srv->io_mu);
    uint64_t gen = srv->conns[idx].gen;
    pthread_mutex_unlock(&srv->io_mu);
    send_http_json_gen(srv, idx, gen, status, reason, json_body);
}

static void send_api_error_gen(chonk_server_t *srv, int idx, uint64_t gen,
                               api_kind_t api, int status, const char *reason,
                               const char *type, const char *code, const char *msg) {
    char body[2048];
    size_t n = (api == API_ANTHROPIC)
        ? chonk_contract_format_anthropic_error(body, sizeof(body), type, msg)
        : chonk_contract_format_openai_error(body, sizeof(body), type, code, msg);
    if (n == 0u) {
        snprintf(body, sizeof(body), "%s", "{\"error\":{\"message\":\"internal error\"}}");
    }
    send_http_json_gen(srv, idx, gen, status, reason, body);
}

static void send_api_error(chonk_server_t *srv, int idx, api_kind_t api, int status,
                           const char *reason, const char *type, const char *code,
                           const char *msg) {
    pthread_mutex_lock(&srv->io_mu);
    uint64_t gen = srv->conns[idx].gen;
    pthread_mutex_unlock(&srv->io_mu);
    send_api_error_gen(srv, idx, gen, api, status, reason, type, code, msg);
}

static void send_http_error(chonk_server_t *srv, int idx, int status,
                            const char *reason, const char *err_type, const char *msg) {
    send_api_error(srv, idx, API_OPENAI, status, reason, err_type, err_type, msg);
}

/* ------------------------------------------------------------------ */
/* Streaming Output Formatting: OpenAI & Anthropic SSE                 */
/* ------------------------------------------------------------------ */

static void anth_emit_event(srv_req_ctx_t *rc, const char *ev_name, json_object *obj) {
    const char *js = json_object_to_json_string_ext(obj, JSON_C_TO_STRING_PLAIN);
    sbuf_t frame = {0};
    sbuf_append_str(&frame, "event: ");
    sbuf_append_str(&frame, ev_name);
    sbuf_append_str(&frame, "\ndata: ");
    sbuf_append_str(&frame, js);
    sbuf_append_str(&frame, "\n\n");
    conn_enqueue_from_engine(rc->srv, rc->conn_idx, rc->conn_gen, frame.data, frame.len, false);
    sbuf_free(&frame);
}

static void anth_ensure_started(srv_req_ctx_t *rc) {
    if (rc->anth_started) return;
    rc->anth_started = true;
    json_object *root = json_object_new_object();
    json_object_object_add(root, "type", json_object_new_string("message_start"));
    json_object *msg = json_object_new_object();
    json_object_object_add(msg, "id", json_object_new_string(rc->resp_id));
    json_object_object_add(msg, "type", json_object_new_string("message"));
    json_object_object_add(msg, "role", json_object_new_string("assistant"));
    json_object_object_add(msg, "model", json_object_new_string(rc->srv->model_id));
    json_object_object_add(msg, "content", json_object_new_array());
    json_object_object_add(msg, "stop_reason", NULL);
    json_object_object_add(msg, "stop_sequence", NULL);
    json_object *usage = json_object_new_object();
    json_object_object_add(usage, "input_tokens", json_object_new_int64((int64_t)rc->prompt_tokens));
    json_object_object_add(usage, "output_tokens", json_object_new_int64(0));
    json_object_object_add(usage, "cache_read_input_tokens", json_object_new_int64((int64_t)rc->cache_read_tokens));
    json_object_object_add(msg, "usage", usage);
    json_object_object_add(root, "message", msg);
    anth_emit_event(rc, "message_start", root);
    json_object_put(root);
}

static void anth_close_block(srv_req_ctx_t *rc) {
    if (rc->anth_blk == ANTH_BLK_NONE) return;
    json_object *root = json_object_new_object();
    json_object_object_add(root, "type", json_object_new_string("content_block_stop"));
    json_object_object_add(root, "index", json_object_new_int((int)rc->anth_blk_idx));
    anth_emit_event(rc, "content_block_stop", root);
    json_object_put(root);
    rc->anth_blk = ANTH_BLK_NONE;
    rc->anth_blk_idx++;
}

static void anth_open_block(srv_req_ctx_t *rc, anth_blk_kind_t kind,
                            const char *tool_id, const char *tool_name) {
    anth_ensure_started(rc);
    if (rc->anth_blk == kind && kind != ANTH_BLK_TOOL) return;
    anth_close_block(rc);

    json_object *root = json_object_new_object();
    json_object_object_add(root, "type", json_object_new_string("content_block_start"));
    json_object_object_add(root, "index", json_object_new_int((int)rc->anth_blk_idx));
    json_object *cb = json_object_new_object();
    if (kind == ANTH_BLK_THINKING) {
        json_object_object_add(cb, "type", json_object_new_string("thinking"));
        json_object_object_add(cb, "thinking", json_object_new_string(""));
    } else if (kind == ANTH_BLK_TEXT) {
        json_object_object_add(cb, "type", json_object_new_string("text"));
        json_object_object_add(cb, "text", json_object_new_string(""));
    } else {
        json_object_object_add(cb, "type", json_object_new_string("tool_use"));
        json_object_object_add(cb, "id", json_object_new_string(tool_id ? tool_id : "toolu_0"));
        json_object_object_add(cb, "name", json_object_new_string(tool_name ? tool_name : ""));
        json_object_object_add(cb, "input", json_object_new_object());
    }
    json_object_object_add(root, "content_block", cb);
    anth_emit_event(rc, "content_block_start", root);
    json_object_put(root);
    rc->anth_blk = kind;
}

static void openai_emit_delta(srv_req_ctx_t *rc, json_object *delta, const char *finish_reason) {
    json_object *root = json_object_new_object();
    json_object_object_add(root, "id", json_object_new_string(rc->resp_id));
    json_object_object_add(root, "object", json_object_new_string("chat.completion.chunk"));
    json_object_object_add(root, "created", json_object_new_int64(rc->created_ts));
    json_object_object_add(root, "model", json_object_new_string(rc->srv->model_id));
    json_object *choices = json_object_new_array();
    json_object *c0 = json_object_new_object();
    json_object_object_add(c0, "index", json_object_new_int(0));
    json_object_object_add(c0, "delta", delta);
    json_object_object_add(c0, "finish_reason",
                           finish_reason ? json_object_new_string(finish_reason) : NULL);
    json_object_array_add(choices, c0);
    json_object_object_add(root, "choices", choices);

    const char *js = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
    sbuf_t frame = {0};
    sbuf_append_str(&frame, "data: ");
    sbuf_append_str(&frame, js);
    sbuf_append_str(&frame, "\n\n");
    conn_enqueue_from_engine(rc->srv, rc->conn_idx, rc->conn_gen, frame.data, frame.len, false);
    sbuf_free(&frame);
    json_object_put(root);
}

/* Callback fired by chonk_chat_stream_push() on engine thread. */
static void on_chat_event(chonk_chat_evt_type_t type, uint32_t tool_idx,
                          const char *tool_id, const char *tool_name,
                          const char *data, size_t len, void *user) {
    srv_req_ctx_t *rc = (srv_req_ctx_t *)user;

    if (!rc->stream) {
        if (type == CHONK_EVT_THINKING) {
            (void)sbuf_append(&rc->acc_thinking, data, len);
        } else if (type == CHONK_EVT_TEXT) {
            (void)sbuf_append(&rc->acc_text, data, len);
        } else if (type == CHONK_EVT_TOOL_START) {
            srv_tool_accum_t *nt = (srv_tool_accum_t *)realloc(
                rc->acc_tools, (size_t)(rc->acc_n_tools + 1u) * sizeof(*nt));
            if (nt) {
                rc->acc_tools = nt;
                srv_tool_accum_t *t = &rc->acc_tools[rc->acc_n_tools++];
                memset(t, 0, sizeof(*t));
                snprintf(t->id, sizeof(t->id), "%s", tool_id ? tool_id : "call_0");
                snprintf(t->name, sizeof(t->name), "%s", tool_name ? tool_name : "");
            }
        } else if (type == CHONK_EVT_TOOL_ARGS_DELTA && rc->acc_n_tools > 0) {
            (void)sbuf_append(&rc->acc_tools[rc->acc_n_tools - 1u].args, data, len);
        }
        return;
    }

    if (rc->api == API_OPENAI) {
        json_object *delta = json_object_new_object();
        if (type == CHONK_EVT_THINKING) {
            json_object_object_add(delta, "reasoning_content",
                                   json_object_new_string_len(data, (int)len));
        } else if (type == CHONK_EVT_TEXT) {
            json_object_object_add(delta, "content",
                                   json_object_new_string_len(data, (int)len));
        } else if (type == CHONK_EVT_TOOL_START) {
            json_object *arr = json_object_new_array();
            json_object *tc = json_object_new_object();
            json_object_object_add(tc, "index", json_object_new_int((int)tool_idx));
            json_object_object_add(tc, "id", json_object_new_string(tool_id ? tool_id : "call_0"));
            json_object_object_add(tc, "type", json_object_new_string("function"));
            json_object *fn = json_object_new_object();
            json_object_object_add(fn, "name", json_object_new_string(tool_name ? tool_name : ""));
            json_object_object_add(fn, "arguments", json_object_new_string(""));
            json_object_object_add(tc, "function", fn);
            json_object_array_add(arr, tc);
            json_object_object_add(delta, "tool_calls", arr);
        } else if (type == CHONK_EVT_TOOL_ARGS_DELTA) {
            json_object *arr = json_object_new_array();
            json_object *tc = json_object_new_object();
            json_object_object_add(tc, "index", json_object_new_int((int)tool_idx));
            json_object *fn = json_object_new_object();
            json_object_object_add(fn, "arguments",
                                   json_object_new_string_len(data, (int)len));
            json_object_object_add(tc, "function", fn);
            json_object_array_add(arr, tc);
            json_object_object_add(delta, "tool_calls", arr);
        }
        openai_emit_delta(rc, delta, NULL);
    } else {
        /* Anthropic SSE */
        if (type == CHONK_EVT_THINKING) {
            anth_open_block(rc, ANTH_BLK_THINKING, NULL, NULL);
            json_object *root = json_object_new_object();
            json_object_object_add(root, "type", json_object_new_string("content_block_delta"));
            json_object_object_add(root, "index", json_object_new_int((int)rc->anth_blk_idx));
            json_object *d = json_object_new_object();
            json_object_object_add(d, "type", json_object_new_string("thinking_delta"));
            json_object_object_add(d, "thinking", json_object_new_string_len(data, (int)len));
            json_object_object_add(root, "delta", d);
            anth_emit_event(rc, "content_block_delta", root);
            json_object_put(root);
        } else if (type == CHONK_EVT_TEXT) {
            anth_open_block(rc, ANTH_BLK_TEXT, NULL, NULL);
            json_object *root = json_object_new_object();
            json_object_object_add(root, "type", json_object_new_string("content_block_delta"));
            json_object_object_add(root, "index", json_object_new_int((int)rc->anth_blk_idx));
            json_object *d = json_object_new_object();
            json_object_object_add(d, "type", json_object_new_string("text_delta"));
            json_object_object_add(d, "text", json_object_new_string_len(data, (int)len));
            json_object_object_add(root, "delta", d);
            anth_emit_event(rc, "content_block_delta", root);
            json_object_put(root);
        } else if (type == CHONK_EVT_TOOL_START) {
            anth_open_block(rc, ANTH_BLK_TOOL, tool_id, tool_name);
        } else if (type == CHONK_EVT_TOOL_ARGS_DELTA) {
            json_object *root = json_object_new_object();
            json_object_object_add(root, "type", json_object_new_string("content_block_delta"));
            json_object_object_add(root, "index", json_object_new_int((int)rc->anth_blk_idx));
            json_object *d = json_object_new_object();
            json_object_object_add(d, "type", json_object_new_string("input_json_delta"));
            json_object_object_add(d, "partial_json", json_object_new_string_len(data, (int)len));
            json_object_object_add(root, "delta", d);
            anth_emit_event(rc, "content_block_delta", root);
            json_object_put(root);
        }
    }
}

/* ------------------------------------------------------------------ */
/* Grammar & Thinking-Budget Mask Callback                             */
/* ------------------------------------------------------------------ */

static bool on_sched_mask(uint64_t req_id, uint8_t *mask, int32_t vocab, void *user) {
    (void)req_id;
    srv_req_ctx_t *rc = (srv_req_ctx_t *)user;
    if (rc->force_close_think && rc->srv->think_close_id >= 0 &&
        rc->srv->think_close_id < vocab) {
        memset(mask, 0, (size_t)vocab);
        mask[rc->srv->think_close_id] = 1u;
        return true;
    }
    if (rc->grammar && rc->srv->piece_ptrs) {
        uint32_t allowed = chonk_grammar_build_mask(
            rc->grammar, &rc->gram_state,
            (const uint8_t *const *)rc->srv->piece_ptrs,
            rc->srv->piece_lens, (uint32_t)vocab, rc->srv->eos_id, mask);
        return allowed > 0u;
    }
    return false;
}

/* ------------------------------------------------------------------ */
/* Scheduler Token Callback (runs on engine thread)                    */
/* ------------------------------------------------------------------ */

static void req_ctx_free(srv_req_ctx_t *rc) {
    if (!rc) return;
    if (rc->grammar) chonk_grammar_free(rc->grammar);
    sbuf_free(&rc->acc_thinking);
    sbuf_free(&rc->acc_text);
    for (uint32_t i = 0; i < rc->acc_n_tools; i++) sbuf_free(&rc->acc_tools[i].args);
    free(rc->acc_tools);
    free(rc);
}

static void finish_non_streaming(srv_req_ctx_t *rc, chonk_finish_reason_t reason) {
    json_object *root = json_object_new_object();
    if (rc->api == API_OPENAI) {
        const char *fr = chonk_contract_openai_finish_reason(reason, rc->acc_n_tools > 0);

        json_object_object_add(root, "id", json_object_new_string(rc->resp_id));
        json_object_object_add(root, "object", json_object_new_string("chat.completion"));
        json_object_object_add(root, "created", json_object_new_int64(rc->created_ts));
        json_object_object_add(root, "model", json_object_new_string(rc->srv->model_id));

        json_object *choices = json_object_new_array();
        json_object *c0 = json_object_new_object();
        json_object_object_add(c0, "index", json_object_new_int(0));
        json_object *msg = json_object_new_object();
        json_object_object_add(msg, "role", json_object_new_string("assistant"));
        if (rc->acc_thinking.len > 0) {
            json_object_object_add(msg, "reasoning_content",
                                   json_object_new_string_len(rc->acc_thinking.data, (int)rc->acc_thinking.len));
        }
        if (rc->acc_text.len > 0 || rc->acc_n_tools == 0) {
            json_object_object_add(msg, "content",
                                   json_object_new_string_len(rc->acc_text.data ? rc->acc_text.data : "",
                                                              (int)rc->acc_text.len));
        } else {
            json_object_object_add(msg, "content", NULL);
        }
        if (rc->acc_n_tools > 0) {
            json_object *tarr = json_object_new_array();
            for (uint32_t i = 0; i < rc->acc_n_tools; i++) {
                json_object *tc = json_object_new_object();
                json_object_object_add(tc, "id", json_object_new_string(rc->acc_tools[i].id));
                json_object_object_add(tc, "type", json_object_new_string("function"));
                json_object *fn = json_object_new_object();
                json_object_object_add(fn, "name", json_object_new_string(rc->acc_tools[i].name));
                json_object_object_add(fn, "arguments",
                                       json_object_new_string(rc->acc_tools[i].args.data ? rc->acc_tools[i].args.data : "{}"));
                json_object_object_add(tc, "function", fn);
                json_object_array_add(tarr, tc);
            }
            json_object_object_add(msg, "tool_calls", tarr);
        }
        json_object_object_add(c0, "message", msg);
        json_object_object_add(c0, "finish_reason", json_object_new_string(fr));
        json_object_array_add(choices, c0);
        json_object_object_add(root, "choices", choices);

        json_object *usage = json_object_new_object();
        json_object_object_add(usage, "prompt_tokens", json_object_new_int64((int64_t)rc->prompt_tokens));
        json_object_object_add(usage, "completion_tokens", json_object_new_int64((int64_t)rc->completion_tokens));
        json_object_object_add(usage, "total_tokens",
                               json_object_new_int64((int64_t)(rc->prompt_tokens + rc->completion_tokens)));
        json_object *pd = json_object_new_object();
        json_object_object_add(pd, "cached_tokens", json_object_new_int64((int64_t)rc->cache_read_tokens));
        json_object_object_add(usage, "prompt_tokens_details", pd);
        json_object_object_add(root, "usage", usage);
    } else {
        const char *sr = chonk_contract_anthropic_stop_reason(reason, rc->acc_n_tools > 0, false);

        json_object_object_add(root, "id", json_object_new_string(rc->resp_id));
        json_object_object_add(root, "type", json_object_new_string("message"));
        json_object_object_add(root, "role", json_object_new_string("assistant"));
        json_object_object_add(root, "model", json_object_new_string(rc->srv->model_id));

        json_object *content = json_object_new_array();
        if (rc->acc_thinking.len > 0) {
            json_object *b = json_object_new_object();
            json_object_object_add(b, "type", json_object_new_string("thinking"));
            json_object_object_add(b, "thinking",
                                   json_object_new_string_len(rc->acc_thinking.data, (int)rc->acc_thinking.len));
            json_object_array_add(content, b);
        }
        if (rc->acc_text.len > 0) {
            json_object *b = json_object_new_object();
            json_object_object_add(b, "type", json_object_new_string("text"));
            json_object_object_add(b, "text",
                                   json_object_new_string_len(rc->acc_text.data, (int)rc->acc_text.len));
            json_object_array_add(content, b);
        }
        for (uint32_t i = 0; i < rc->acc_n_tools; i++) {
            json_object *b = json_object_new_object();
            json_object_object_add(b, "type", json_object_new_string("tool_use"));
            json_object_object_add(b, "id", json_object_new_string(rc->acc_tools[i].id));
            json_object_object_add(b, "name", json_object_new_string(rc->acc_tools[i].name));
            json_object *inp = NULL;
            if (rc->acc_tools[i].args.data && rc->acc_tools[i].args.len > 0) {
                inp = json_tokener_parse(rc->acc_tools[i].args.data);
            }
            if (!inp) inp = json_object_new_object();
            json_object_object_add(b, "input", inp);
            json_object_array_add(content, b);
        }
        json_object_object_add(root, "content", content);
        json_object_object_add(root, "stop_reason", json_object_new_string(sr));
        json_object_object_add(root, "stop_sequence", NULL);

        json_object *usage = json_object_new_object();
        json_object_object_add(usage, "input_tokens", json_object_new_int64((int64_t)rc->prompt_tokens));
        json_object_object_add(usage, "output_tokens", json_object_new_int64((int64_t)rc->completion_tokens));
        json_object_object_add(usage, "cache_read_input_tokens", json_object_new_int64((int64_t)rc->cache_read_tokens));
        json_object_object_add(root, "usage", usage);
    }

    const char *body = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
    size_t blen = strlen(body);
    char hdr[512];
    int hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n"
                        "\r\n", blen);
    uint64_t cancel_id = 0u;
    pthread_mutex_lock(&rc->srv->io_mu);
    uint64_t first_cancel = conn_enqueue_locked(rc->srv, rc->conn_idx, rc->conn_gen, hdr, (size_t)hlen, false);
    uint64_t second_cancel = conn_enqueue_locked(rc->srv, rc->conn_idx, rc->conn_gen, body, blen, true);
    cancel_id = first_cancel != 0u ? first_cancel : second_cancel;
    pthread_mutex_unlock(&rc->srv->io_mu);
    if (cancel_id != 0u) chonk_sched_cancel(rc->srv->sched, cancel_id);
    srv_wake_io(rc->srv);
    json_object_put(root);
}

static void finish_with_error(srv_req_ctx_t *rc) {
    chonk_finish_cause_t cause = chonk_sched_last_finish_cause(rc->srv->sched);
    chonk_contract_error_info_t ei = chonk_contract_cause_info(cause);
    bool send_http = !rc->stream;

    pthread_mutex_lock(&rc->srv->io_mu);
    srv_conn_t *c = &rc->srv->conns[rc->conn_idx];
    if (c->gen == rc->conn_gen && c->sse_headers_pending) {
        c->sse_headers_pending = false;
        c->is_sse = false;
        send_http = true;
    }
    pthread_mutex_unlock(&rc->srv->io_mu);

    if (send_http) {
        send_api_error_gen(rc->srv, rc->conn_idx, rc->conn_gen, rc->api,
                           ei.http_status, ei.http_reason,
                           rc->api == API_ANTHROPIC ? ei.anth_type : ei.oai_type,
                           ei.code, ei.message);
        return;
    }

    char ebuf[1024];
    size_t n = (rc->api == API_ANTHROPIC)
        ? chonk_contract_format_anthropic_sse_error(ebuf, sizeof(ebuf), cause, NULL)
        : chonk_contract_format_openai_sse_error(ebuf, sizeof(ebuf), cause, NULL);
    if (n > 0u) {
        (void)conn_enqueue_from_engine(rc->srv, rc->conn_idx, rc->conn_gen,
                                       ebuf, n, true);
    }
}

static void on_sched_token(uint64_t req_id, int32_t tok_id, bool is_done,
                           chonk_finish_reason_t reason, uint32_t prompt_tokens,
                           uint32_t cache_read_tokens, chonk_cache_source_t cache_source,
                           void *user) {
    (void)cache_source;
    srv_req_ctx_t *rc = (srv_req_ctx_t *)user;
    rc->prompt_tokens = prompt_tokens;
    rc->cache_read_tokens = cache_read_tokens;

    if (tok_id >= 0 && tok_id != rc->srv->eos_id) {
        rc->completion_tokens++;
        uint8_t raw[256];
        size_t raw_len = 0;
        if (chonk_tok_decode_piece(rc->srv->tok, tok_id, true, raw, sizeof(raw), &raw_len) == 0 && raw_len > 0) {
            if (rc->grammar) {
                (void)chonk_grammar_advance_bytes(rc->grammar, &rc->gram_state, raw, raw_len);
            }
            char valid[512];
            size_t vlen = chonk_tok_utf8_stream_push(&rc->utf8, raw, raw_len, valid, sizeof(valid));
            if (vlen > 0) {
                if (rc->stream && rc->api == API_ANTHROPIC) anth_ensure_started(rc);
                chonk_chat_stream_push(&rc->chat, valid, vlen);
            }
        }
        /* Hard thinking.budget_tokens enforcement */
        if (rc->thinking_enabled && rc->thinking_budget > 0) {
            if (tok_id == rc->srv->think_close_id || rc->chat.state != CHONK_PSTATE_THINK) {
                rc->force_close_think = false;
            } else if (rc->chat.state == CHONK_PSTATE_THINK) {
                rc->thinking_tokens_used++;
                if (rc->thinking_tokens_used >= rc->thinking_budget) {
                    rc->force_close_think = true;
                }
            }
        }
    }

    if (!is_done) {
        pthread_mutex_lock(&rc->srv->io_mu);
        srv_conn_t *c = &rc->srv->conns[rc->conn_idx];
        bool connected = c->active && c->gen == rc->conn_gen && c->req_ctx == rc;
        pthread_mutex_unlock(&rc->srv->io_mu);
        if (!connected) chonk_sched_cancel(rc->srv->sched, req_id);
    }

    if (is_done) {
        if (reason == CHONK_FINISH_ERROR) {
            finish_with_error(rc);
        } else {
            char tail[16];
            size_t tlen = chonk_tok_utf8_stream_flush(&rc->utf8, tail, sizeof(tail));
            if (tlen > 0) chonk_chat_stream_push(&rc->chat, tail, tlen);
            chonk_chat_stream_flush(&rc->chat);

            if (reason != CHONK_FINISH_CANCELLED) {
                if (!rc->stream) {
                    finish_non_streaming(rc, reason);
                } else if (rc->api == API_OPENAI) {
                    const char *fr = chonk_contract_openai_finish_reason(reason, rc->chat.has_tool_calls);
                    openai_emit_delta(rc, json_object_new_object(), fr);

                    /* Final usage chunk (always included when stream_options.include_usage or default) */
                    json_object *u_root = json_object_new_object();
                    json_object_object_add(u_root, "id", json_object_new_string(rc->resp_id));
                    json_object_object_add(u_root, "object", json_object_new_string("chat.completion.chunk"));
                    json_object_object_add(u_root, "created", json_object_new_int64(rc->created_ts));
                    json_object_object_add(u_root, "model", json_object_new_string(rc->srv->model_id));
                    json_object_object_add(u_root, "choices", json_object_new_array());
                    json_object *usage = json_object_new_object();
                    json_object_object_add(usage, "prompt_tokens", json_object_new_int64((int64_t)rc->prompt_tokens));
                    json_object_object_add(usage, "completion_tokens", json_object_new_int64((int64_t)rc->completion_tokens));
                    json_object_object_add(usage, "total_tokens",
                                           json_object_new_int64((int64_t)(rc->prompt_tokens + rc->completion_tokens)));
                    json_object *pd = json_object_new_object();
                    json_object_object_add(pd, "cached_tokens", json_object_new_int64((int64_t)rc->cache_read_tokens));
                    json_object_object_add(usage, "prompt_tokens_details", pd);
                    json_object_object_add(u_root, "usage", usage);
                    const char *ujs = json_object_to_json_string_ext(u_root, JSON_C_TO_STRING_PLAIN);
                    sbuf_t fin = {0};
                    sbuf_append_str(&fin, "data: ");
                    sbuf_append_str(&fin, ujs);
                    sbuf_append_str(&fin, "\n\ndata: [DONE]\n\n");
                    (void)conn_enqueue_from_engine(rc->srv, rc->conn_idx, rc->conn_gen, fin.data, fin.len, true);
                    sbuf_free(&fin);
                    json_object_put(u_root);
                } else {
                    anth_ensure_started(rc);
                    anth_close_block(rc);
                    const char *sr = chonk_contract_anthropic_stop_reason(reason, rc->chat.has_tool_calls, false);

                    json_object *md = json_object_new_object();
                    json_object_object_add(md, "type", json_object_new_string("message_delta"));
                    json_object *d = json_object_new_object();
                    json_object_object_add(d, "stop_reason", json_object_new_string(sr));
                    json_object_object_add(d, "stop_sequence", NULL);
                    json_object_object_add(md, "delta", d);
                    json_object *u = json_object_new_object();
                    json_object_object_add(u, "output_tokens", json_object_new_int64((int64_t)rc->completion_tokens));
                    json_object_object_add(md, "usage", u);
                    anth_emit_event(rc, "message_delta", md);
                    json_object_put(md);

                    static const char kStop[] = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
                    (void)conn_enqueue_from_engine(rc->srv, rc->conn_idx, rc->conn_gen, kStop, sizeof(kStop) - 1, true);
                }
            }
        }

        pthread_mutex_lock(&rc->srv->io_mu);
        srv_conn_t *c = &rc->srv->conns[rc->conn_idx];
        if (c->active && c->gen == rc->conn_gen && c->req_ctx == rc) {
            c->req_ctx = NULL;
            c->req_id = 0;
            if (c->sse_headers_pending) {
                c->sse_headers_pending = false;
                c->is_sse = false;
            }
        }
        pthread_mutex_unlock(&rc->srv->io_mu);
        req_ctx_free(rc);
    }
}

/* ------------------------------------------------------------------ */
/* Vision Image Extraction from OpenAI / Anthropic Requests            */
/* ------------------------------------------------------------------ */

typedef struct {
    float   *embds;
    uint32_t n_tokens;
    uint32_t dim;
    uint64_t hash1;
    uint64_t hash2;
} encoded_img_t;

static void srv_hash128(const void *data, size_t len, uint64_t *h1_out, uint64_t *h2_out) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h1 = 0xCBF29CE484222325ULL;
    uint64_t h2 = 0x100000001B3ULL ^ (uint64_t)len;
    for (size_t i = 0; i < len; i++) {
        h1 = (h1 ^ p[i]) * 0x100000001B3ULL;
        h2 = ((h2 << 7) | (h2 >> 57)) ^ ((uint64_t)p[i] * 0x9E3779B97F4A7C15ULL);
    }
    *h1_out = h1;
    *h2_out = h2;
}

static bool srv_img_cache_lookup(chonk_server_t *srv, uint64_t h1, uint64_t h2, size_t len,
                                 float **out_embds, uint32_t *out_ntok, uint32_t *out_dim) {
    for (uint32_t i = 0; i < SRV_IMG_CACHE_CAP; i++) {
        srv_img_cache_entry_t *e = &srv->img_cache[i];
        if (e->embds && e->hash1 == h1 && e->hash2 == h2 && e->src_len == len) {
            size_t nb = (size_t)e->n_tokens * e->dim * sizeof(float);
            float *copy = (float *)malloc(nb ? nb : 4u);
            if (!copy) return false;
            if (nb) memcpy(copy, e->embds, nb);
            e->lru = ++srv->img_cache_clock;
            *out_embds = copy;
            *out_ntok  = e->n_tokens;
            *out_dim   = e->dim;
            return true;
        }
    }
    return false;
}

static void srv_img_cache_store(chonk_server_t *srv, uint64_t h1, uint64_t h2, size_t len,
                                const float *embds, uint32_t ntok, uint32_t dim) {
    if (!embds || ntok == 0 || dim == 0) return;
    uint32_t slot = 0;
    for (uint32_t i = 0; i < SRV_IMG_CACHE_CAP; i++) {
        if (!srv->img_cache[i].embds) { slot = i; break; }
        if (srv->img_cache[i].lru < srv->img_cache[slot].lru) slot = i;
    }
    size_t nb = (size_t)ntok * dim * sizeof(float);
    float *copy = (float *)malloc(nb);
    if (!copy) return;
    memcpy(copy, embds, nb);
    free(srv->img_cache[slot].embds);
    srv->img_cache[slot].hash1    = h1;
    srv->img_cache[slot].hash2    = h2;
    srv->img_cache[slot].src_len  = len;
    srv->img_cache[slot].embds    = copy;
    srv->img_cache[slot].n_tokens = ntok;
    srv->img_cache[slot].dim      = dim;
    srv->img_cache[slot].lru      = ++srv->img_cache_clock;
}

static int extract_and_encode_images(chonk_server_t *srv, api_kind_t api,
                                     json_object *req_obj,
                                     encoded_img_t **out_imgs, uint32_t *out_n,
                                     char *err_msg, size_t err_cap) {
    *out_imgs = NULL;
    *out_n = 0;
    json_object *msgs = NULL;
    if (!json_object_object_get_ex(req_obj, "messages", &msgs) ||
        !json_object_is_type(msgs, json_type_array)) {
        return 0;
    }

    encoded_img_t *list = NULL;
    uint32_t count = 0;
    size_t n_msg = json_object_array_length(msgs);

    for (size_t i = 0; i < n_msg; i++) {
        json_object *m = json_object_array_get_idx(msgs, i);
        json_object *content = NULL;
        if (!json_object_object_get_ex(m, "content", &content) ||
            !json_object_is_type(content, json_type_array)) {
            continue;
        }
        size_t n_parts = json_object_array_length(content);
        for (size_t j = 0; j < n_parts; j++) {
            json_object *p = json_object_array_get_idx(content, j);
            json_object *t_obj = NULL;
            if (!json_object_object_get_ex(p, "type", &t_obj)) continue;
            const char *ptype = json_object_get_string(t_obj);
            if (!ptype) continue;

            float *embds = NULL;
            uint32_t ntok = 0, dim = 0;
            uint64_t h1 = 0, h2 = 0;

            if (api == API_OPENAI && strcmp(ptype, "image_url") == 0) {
                json_object *iu = NULL, *u = NULL;
                if (!json_object_object_get_ex(p, "image_url", &iu) ||
                    !json_object_object_get_ex(iu, "url", &u)) {
                    snprintf(err_msg, err_cap, "missing image_url.url");
                    goto fail;
                }
                const char *uri = json_object_get_string(u);
                if (!chonk_vision_uri_allowed(srv->vision, uri)) {
                    snprintf(err_msg, err_cap, "image_url URI scheme rejected by policy");
                    goto fail;
                }
                size_t ulen = strlen(uri);
                srv_hash128(uri, ulen, &h1, &h2);
                if (!srv_img_cache_lookup(srv, h1, h2, ulen, &embds, &ntok, &dim)) {
                    if (srv->mock_engine) {
                        ntok = 4; dim = 16;
                        embds = (float *)calloc((size_t)ntok * dim, sizeof(float));
                    } else {
                        if (chonk_vision_encode_uri(srv->vision, uri, &embds, &ntok, &dim) != 0) {
                            snprintf(err_msg, err_cap, "vision encoding failed (check --mmproj and image data)");
                            goto fail;
                        }
                        srv->vision_last_used_sec = monotonic_sec();
                    }
                    srv_img_cache_store(srv, h1, h2, ulen, embds, ntok, dim);
                }
            } else if (api == API_ANTHROPIC && strcmp(ptype, "image") == 0) {
                json_object *src = NULL, *st = NULL, *data = NULL;
                if (!json_object_object_get_ex(p, "source", &src) ||
                    !json_object_object_get_ex(src, "type", &st)) {
                    snprintf(err_msg, err_cap, "missing image.source");
                    goto fail;
                }
                if (strcmp(json_object_get_string(st), "base64") != 0 ||
                    !json_object_object_get_ex(src, "data", &data)) {
                    snprintf(err_msg, err_cap, "only base64 image source is permitted");
                    goto fail;
                }
                const char *b64 = json_object_get_string(data);
                size_t blen = strlen(b64);
                srv_hash128(b64, blen, &h1, &h2);
                if (!srv_img_cache_lookup(srv, h1, h2, blen, &embds, &ntok, &dim)) {
                    uint8_t *raw = NULL;
                    size_t raw_len = 0;
                    if (chonk_vision_decode_base64(b64, blen, &raw, &raw_len) != 0) {
                        snprintf(err_msg, err_cap, "invalid base64 image data");
                        goto fail;
                    }
                    if (srv->mock_engine) {
                        ntok = 4; dim = 16;
                        embds = (float *)calloc((size_t)ntok * dim, sizeof(float));
                    } else {
                        int rc = chonk_vision_encode_bytes(srv->vision, raw, raw_len, &embds, &ntok, &dim);
                        if (rc != 0) {
                            free(raw);
                            snprintf(err_msg, err_cap, "vision encoding failed (check --mmproj and image data)");
                            goto fail;
                        }
                        srv->vision_last_used_sec = monotonic_sec();
                    }
                    free(raw);
                    srv_img_cache_store(srv, h1, h2, blen, embds, ntok, dim);
                }
            } else {
                continue;
            }

            encoded_img_t *nl = (encoded_img_t *)realloc(list, (size_t)(count + 1u) * sizeof(*nl));
            if (!nl) { free(embds); snprintf(err_msg, err_cap, "oom"); goto fail; }
            list = nl;
            list[count].embds = embds;
            list[count].n_tokens = ntok;
            list[count].dim = dim;
            list[count].hash1 = h1;
            list[count].hash2 = h2;
            count++;
        }
    }
    *out_imgs = list;
    *out_n = count;
    return 0;

fail:
    for (uint32_t k = 0; k < count; k++) free(list[k].embds);
    free(list);
    return -1;
}

/* ------------------------------------------------------------------ */
/* HTTP Request Dispatch                                               */
/* ------------------------------------------------------------------ */

static bool header_value_ci(const char *hdrs, size_t hdr_len, const char *name,
                            char *out, size_t out_cap) {
    size_t nlen = strlen(name);
    const char *p = hdrs;
    const char *end = hdrs + hdr_len;
    while (p < end) {
        const char *eol = (const char *)memchr(p, '\n', (size_t)(end - p));
        if (!eol) eol = end;
        size_t llen = (size_t)(eol - p);
        if (llen > 0 && p[llen - 1] == '\r') llen--;
        if (llen > nlen + 1 && strncasecmp(p, name, nlen) == 0 && p[nlen] == ':') {
            const char *v = p + nlen + 1;
            const char *vend = p + llen;
            while (v < vend && (*v == ' ' || *v == '\t')) v++;
            size_t vl = (size_t)(vend - v);
            if (vl >= out_cap) vl = out_cap - 1;
            memcpy(out, v, vl);
            out[vl] = '\0';
            return true;
        }
        p = (eol < end) ? (eol + 1) : end;
    }
    return false;
}

static void handle_health(chonk_server_t *srv, int idx) {
    chonk_sched_stats_t st = {0};
    chonk_sched_get_stats(srv->sched, &st);
    chonk_shelf_stats_t sh = {0};
    bool has_shelf = (srv->shelf != NULL && chonk_shelf_stats(srv->shelf, &sh) == CHONK_SHELF_OK);

    json_object *root = json_object_new_object();
    json_object_object_add(root, "status", json_object_new_string("ok"));
    json_object_object_add(root, "model", json_object_new_string(srv->model_id));
    json_object_object_add(root, "slots_active", json_object_new_int((int)(st.active_main + st.active_utility)));
    json_object_object_add(root, "queued_main", json_object_new_int((int)st.queued_main));
    json_object_object_add(root, "queued_utility", json_object_new_int((int)st.queued_utility));
    json_object_object_add(root, "l1_ram_hits", json_object_new_int64((int64_t)st.l1_ram_hits));
    json_object_object_add(root, "l2_shelf_hits", json_object_new_int64((int64_t)st.l2_shelf_hits));
    json_object_object_add(root, "shelf_spills", json_object_new_int64((int64_t)st.shelf_spills));
    json_object_object_add(root, "mtp_rounds", json_object_new_int64((int64_t)st.mtp_rounds));
    json_object_object_add(root, "mtp_drafted", json_object_new_int64((int64_t)st.mtp_drafted));
    json_object_object_add(root, "mtp_accepted", json_object_new_int64((int64_t)st.mtp_accepted));
    json_object_object_add(root, "mtp_accept_ema", json_object_new_double(st.mtp_accept_ema));
    json_object_object_add(root, "vision_loaded", json_object_new_boolean(chonk_vision_is_loaded(srv->vision)));
    json_object_object_add(root, "vision_gpu_mib",
                           json_object_new_double((double)chonk_vision_gpu_bytes(srv->vision) / (1024.0 * 1024.0)));
    json_object_object_add(root, "shelf_enabled", json_object_new_boolean(has_shelf));
    if (has_shelf) {
        json_object_object_add(root, "shelf_entries", json_object_new_int64((int64_t)sh.entry_count));
        json_object_object_add(root, "shelf_used_bytes", json_object_new_int64((int64_t)sh.used_bytes));
        json_object_object_add(root, "shelf_max_bytes", json_object_new_int64((int64_t)sh.max_bytes));
    }
    const char *s = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
    send_http_json(srv, idx, 200, "OK", s);
    json_object_put(root);
}

static void handle_slots(chonk_server_t *srv, int idx) {
    chonk_sched_slot_info_t info[CHONK_MAX_SLOTS];
    uint32_t n = chonk_sched_get_slots(srv->sched, info, CHONK_MAX_SLOTS);
    json_object *arr = json_object_new_array();
    for (uint32_t i = 0; i < n; i++) {
        json_object *o = json_object_new_object();
        uint32_t pf_proc = info[i].seq_pos < info[i].prompt_tokens ? info[i].seq_pos : info[i].prompt_tokens;
        uint32_t pf_new  = pf_proc > info[i].cache_read_tokens ? (pf_proc - info[i].cache_read_tokens) : 0u;
        json_object_object_add(o, "id", json_object_new_int((int)info[i].slot_id));
        json_object_object_add(o, "slot_id", json_object_new_int((int)info[i].slot_id));
        json_object_object_add(o, "lane", json_object_new_string(info[i].lane == CHONK_LANE_UTILITY ? "utility" : "main"));
        json_object_object_add(o, "busy", json_object_new_boolean(info[i].busy));
        json_object_object_add(o, "is_processing", json_object_new_boolean(info[i].busy));
        json_object_object_add(o, "prefilling", json_object_new_boolean(info[i].prefilling));
        json_object_object_add(o, "req_id", json_object_new_int64((int64_t)info[i].req_id));
        json_object_object_add(o, "id_task", json_object_new_int64(info[i].busy ? (int64_t)info[i].req_id : -1));
        json_object_object_add(o, "seq_pos", json_object_new_int64((int64_t)info[i].seq_pos));
        json_object_object_add(o, "max_ctx", json_object_new_int64((int64_t)info[i].max_ctx));
        json_object_object_add(o, "n_ctx", json_object_new_int64((int64_t)info[i].max_ctx));
        json_object_object_add(o, "prompt_tokens", json_object_new_int64((int64_t)info[i].prompt_tokens));
        json_object_object_add(o, "n_prompt_tokens", json_object_new_int64((int64_t)info[i].prompt_tokens));
        json_object_object_add(o, "cache_read_tokens", json_object_new_int64((int64_t)info[i].cache_read_tokens));
        json_object_object_add(o, "n_prompt_tokens_cache", json_object_new_int64((int64_t)info[i].cache_read_tokens));
        json_object_object_add(o, "n_prompt_tokens_processed", json_object_new_int64((int64_t)pf_new));
        json_object_object_add(o, "generated_tokens", json_object_new_int64((int64_t)info[i].generated_tokens));
        json_object *nt_arr = json_object_new_array();
        json_object *nt0 = json_object_new_object();
        json_object_object_add(nt0, "n_decoded", json_object_new_int64((int64_t)info[i].generated_tokens));
        json_object_array_add(nt_arr, nt0);
        json_object_object_add(o, "next_token", nt_arr);
        json_object_array_add(arr, o);
    }
    const char *s = json_object_to_json_string_ext(arr, JSON_C_TO_STRING_PLAIN);
    send_http_json(srv, idx, 200, "OK", s);
    json_object_put(arr);
}

static void handle_models(chonk_server_t *srv, int idx) {
    json_object *root = json_object_new_object();
    json_object_object_add(root, "object", json_object_new_string("list"));
    json_object *arr = json_object_new_array();
    json_object *m = json_object_new_object();
    json_object_object_add(m, "id", json_object_new_string(srv->model_id));
    json_object_object_add(m, "object", json_object_new_string("model"));
    json_object_object_add(m, "owned_by", json_object_new_string("chonky-girl"));
    json_object_array_add(arr, m);
    json_object_object_add(root, "data", arr);
    const char *s = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
    send_http_json(srv, idx, 200, "OK", s);
    json_object_put(root);
}

static void handle_inference(chonk_server_t *srv, int idx, api_kind_t api,
                             const char *hdrs, size_t hdr_len,
                             const char *body, size_t body_len) {
    json_tokener *tok = json_tokener_new();
    json_object *req_obj = json_tokener_parse_ex(tok, body, (int)body_len);
    json_tokener_free(tok);
    if (!req_obj || !json_object_is_type(req_obj, json_type_object)) {
        if (req_obj) json_object_put(req_obj);
        send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error", "invalid_request_error", "invalid JSON body");
        return;
    }

    /* Check X-Lane header (utility vs main) */
    chonk_lane_t lane = CHONK_LANE_MAIN;
    char lane_hdr[64] = {0};
    if (header_value_ci(hdrs, hdr_len, "X-Lane", lane_hdr, sizeof(lane_hdr)) &&
        strcasecmp(lane_hdr, "utility") == 0) {
        lane = CHONK_LANE_UTILITY;
    }

    /* Extract and encode any multimodal images first (enforces URI policy!). */
    encoded_img_t *imgs = NULL;
    uint32_t n_imgs = 0;
    char img_err[256] = {0};
    if (extract_and_encode_images(srv, api, req_obj, &imgs, &n_imgs, img_err, sizeof(img_err)) != 0) {
        json_object_put(req_obj);
        send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error", "invalid_request_error", img_err);
        return;
    }

    /* Render Tekken v15 prompt */
    char *prompt_str = NULL;
    size_t prompt_len = 0;
    bool thinking_enabled = false;
    uint32_t thinking_budget = 0;
    chonk_grammar_t *grammar = NULL;

    if (api == API_OPENAI) {
        json_object *msgs = NULL, *tools = NULL, *rf = NULL, *re = NULL;
        if (!json_object_object_get_ex(req_obj, "messages", &msgs) ||
            !json_object_is_type(msgs, json_type_array)) {
            goto bad_req;
        }
        (void)json_object_object_get_ex(req_obj, "tools", &tools);
        chonk_chat_render_opts_t ro = {0};
        if (json_object_object_get_ex(req_obj, "reasoning_effort", &re) &&
            json_object_is_type(re, json_type_string)) {
            ro.reasoning_effort = json_object_get_string(re);
        } else {
            json_object *ctk = NULL, *ro_obj = NULL;
            if (json_object_object_get_ex(req_obj, "chat_template_kwargs", &ctk) &&
                json_object_is_type(ctk, json_type_object) &&
                json_object_object_get_ex(ctk, "reasoning_effort", &re) &&
                json_object_is_type(re, json_type_string)) {
                ro.reasoning_effort = json_object_get_string(re);
            } else if (json_object_object_get_ex(req_obj, "reasoning", &ro_obj) &&
                       json_object_is_type(ro_obj, json_type_object) &&
                       json_object_object_get_ex(ro_obj, "effort", &re) &&
                       json_object_is_type(re, json_type_string)) {
                ro.reasoning_effort = json_object_get_string(re);
            }
        }
        if (json_object_object_get_ex(req_obj, "response_format", &rf) &&
            json_object_is_type(rf, json_type_object)) {
            json_object *rft = NULL;
            if (json_object_object_get_ex(rf, "type", &rft) &&
                json_object_is_type(rft, json_type_string)) {
                const char *ts = json_object_get_string(rft);
                if (strcmp(ts, "json_schema") == 0) {
                    json_object *js_wrap = NULL, *sch = NULL;
                    if (json_object_object_get_ex(rf, "json_schema", &js_wrap) &&
                        json_object_object_get_ex(js_wrap, "schema", &sch)) {
                        ro.json_schema = sch;
                        grammar = chonk_grammar_compile(sch);
                    }
                } else if (strcmp(ts, "json_object") == 0) {
                    grammar = chonk_grammar_compile(NULL);
                }
            }
        }
        if (chonk_chat_render_openai(msgs, tools, &ro, &prompt_str, &prompt_len) != 0) {
            goto bad_req;
        }
    } else {
        if (chonk_chat_render_anthropic(req_obj, &prompt_str, &prompt_len,
                                        &thinking_enabled, &thinking_budget) != 0) {
            goto bad_req;
        }
    }

    /* Tokenize rendered prompt */
    size_t max_toks = prompt_len + 64u;
    int32_t *raw_ids = (int32_t *)malloc(max_toks * sizeof(int32_t));
    size_t n_raw = 0;
    if (!raw_ids || chonk_tok_encode(srv->tok, prompt_str, prompt_len, true, true,
                                     raw_ids, max_toks, &n_raw) != 0) {
        free(raw_ids);
        goto bad_req;
    }
    free(prompt_str);
    prompt_str = NULL;

    /* Expand [IMG] tokens into vision embedding spans if images are present */
    int32_t *final_ids = raw_ids;
    uint32_t n_final = (uint32_t)n_raw;
    uint8_t *img_mask = NULL;
    chonk_sched_image_span_t *spans = NULL;
    uint32_t n_spans = 0;

    if (n_imgs > 0) {
        uint32_t extra = 0;
        for (uint32_t k = 0; k < n_imgs; k++) extra += imgs[k].n_tokens + 1u;
        final_ids = (int32_t *)malloc((n_raw + extra + 8u) * sizeof(int32_t));
        img_mask  = (uint8_t *)calloc(n_raw + extra + 8u, 1);
        spans     = (chonk_sched_image_span_t *)calloc(n_imgs, sizeof(*spans));
        if (!final_ids || !img_mask || !spans) {
            free(raw_ids); free(final_ids); free(img_mask); free(spans);
            goto oom_req;
        }
        uint32_t out_pos = 0, img_i = 0;
        for (size_t i = 0; i < n_raw; i++) {
            if (raw_ids[i] == srv->img_tok_id && img_i < n_imgs) {
                spans[n_spans].pos = out_pos;
                spans[n_spans].n_tokens = imgs[img_i].n_tokens;
                spans[n_spans].dim = imgs[img_i].dim;
                spans[n_spans].embds = imgs[img_i].embds;
                n_spans++;
                for (uint32_t t = 0; t < imgs[img_i].n_tokens; t++) {
                    /* Deterministic 128-bit content-hashed negative synthetic token IDs:
                     * allows safe L1/L2 prefix caching past identical screenshots across
                     * turns with zero collision across different images (real vocab >= 0;
                     * slot_prefill_embd injects spans[].embds at these exact positions). */
                    uint64_t mix = imgs[img_i].hash1 ^ (imgs[img_i].hash2 >> 17) ^
                                   ((uint64_t)t * 0x9E3779B97F4A7C15ULL);
                    int32_t synth_id = (int32_t)(0x80000000u | (uint32_t)(mix & 0x7FFFFFFFu));
                    if (synth_id == 0) synth_id = -1;
                    final_ids[out_pos] = synth_id;
                    out_pos++;
                }
                if (srv->img_end_id >= 0) {
                    final_ids[out_pos] = srv->img_end_id;
                    out_pos++;
                }
                img_i++;
            } else {
                final_ids[out_pos++] = raw_ids[i];
            }
        }
        /* Content-hashed synthetic IDs make CoW prefix caching past identical images
         * collision-free; free unused img_mask so L1 & L2 cache past images! */
        free(img_mask);
        img_mask = NULL;
        n_final = out_pos;
        free(raw_ids);
        raw_ids = NULL;
    }

    /* Reject empty/oversized prompts before reserving an ID or starting SSE. */
    uint32_t lane_max = srv->main_max_ctx ? srv->main_max_ctx : 409600u;
    if (lane == CHONK_LANE_UTILITY && srv->utility_max_ctx > 0u) {
        lane_max = srv->utility_max_ctx;
    }
    if (n_final == 0u || n_final >= lane_max) {
        free(final_ids);
        free(img_mask);
        free(spans);
        for (uint32_t k = 0; k < n_imgs; k++) free(imgs[k].embds);
        free(imgs);
        if (grammar) chonk_grammar_free(grammar);
        json_object_put(req_obj);
        char ctx_buf[512];
        size_t ctx_len = (api == API_ANTHROPIC)
            ? chonk_contract_format_anthropic_ctx_error(ctx_buf, sizeof(ctx_buf), n_final, lane_max)
            : chonk_contract_format_openai_ctx_error(ctx_buf, sizeof(ctx_buf), n_final, lane_max);
        if (ctx_len > 0u) send_http_json(srv, idx, 400, "Bad Request", ctx_buf);
        return;
    }

    /* Parse sampling & streaming parameters */
    bool stream = false;
    json_object *o = NULL;
    if (json_object_object_get_ex(req_obj, "stream", &o)) stream = json_object_get_boolean(o);

    uint32_t max_tokens = (api == API_ANTHROPIC) ? 1024u : 512u;
    if (json_object_object_get_ex(req_obj, "max_completion_tokens", &o)) {
        int v = json_object_get_int(o);
        if (v > 0) max_tokens = (uint32_t)v;
    } else if (json_object_object_get_ex(req_obj, "max_tokens", &o)) {
        int v = json_object_get_int(o);
        if (v > 0) max_tokens = (uint32_t)v;
    }

    chonk_sampler_params_t sp = chonk_sampler_params_default();
    if (srv->mock_engine) sp.temp = 0.0f;
    if (json_object_object_get_ex(req_obj, "temperature", &o)) sp.temp = (float)json_object_get_double(o);
    if (json_object_object_get_ex(req_obj, "top_p", &o)) sp.top_p = (float)json_object_get_double(o);
    if (json_object_object_get_ex(req_obj, "top_k", &o)) sp.top_k = json_object_get_int(o);
    if (json_object_object_get_ex(req_obj, "min_p", &o)) sp.min_p = (float)json_object_get_double(o);
    if (json_object_object_get_ex(req_obj, "repeat_penalty", &o)) sp.repeat_penalty = (float)json_object_get_double(o);
    if (json_object_object_get_ex(req_obj, "seed", &o)) sp.seed = (uint64_t)json_object_get_int64(o);

    /* Allocate request context */
    srv_req_ctx_t *rc = (srv_req_ctx_t *)calloc(1, sizeof(*rc));
    if (!rc) {
        free(final_ids); free(img_mask); free(spans);
        goto oom_req;
    }
    rc->srv = srv;
    rc->conn_idx = idx;
    rc->conn_gen = srv->conns[idx].gen;
    rc->api = api;
    rc->stream = stream;
    rc->created_ts = (int64_t)time(NULL);
    rc->grammar = grammar;
    grammar = NULL;
    if (rc->grammar) chonk_grammar_init_state(rc->grammar, &rc->gram_state);
    rc->thinking_enabled = thinking_enabled;
    rc->thinking_budget = thinking_budget;
    uint64_t seq = ++srv->next_resp_seq;
    snprintf(rc->resp_id, sizeof(rc->resp_id), "%s%llu",
             api == API_OPENAI ? "chatcmpl-" : "msg_", (unsigned long long)seq);
    chonk_chat_stream_init(&rc->chat, on_chat_event, rc);

    uint64_t req_id = chonk_sched_reserve_id(srv->sched);
    rc->req_id = req_id;

    chonk_sched_req_t sreq = {
        .req_id         = req_id,
        .prompt_tokens  = final_ids,
        .n_prompt       = n_final,
        .has_image_mask = img_mask,
        .image_spans    = spans,
        .n_image_spans  = n_spans,
        .max_tokens     = max_tokens,
        .lane           = lane,
        .sampler        = sp,
        .mask_fn        = (rc->grammar || (thinking_enabled && thinking_budget > 0)) ? on_sched_mask : NULL,
        .on_token       = on_sched_token,
        .user           = rc,
    };

    /* Publish callback state before submission can run on the engine thread. */
    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[idx];
    if (!c->active || c->gen != rc->conn_gen) {
        pthread_mutex_unlock(&srv->io_mu);
        req_ctx_free(rc);
        free(final_ids);
        free(img_mask);
        free(spans);
        for (uint32_t k = 0; k < n_imgs; k++) free(imgs[k].embds);
        free(imgs);
        json_object_put(req_obj);
        return;
    }
    c->req_id = req_id;
    c->req_ctx = rc;
    c->sse_headers_pending = stream;
    c->is_sse = false;
    c->last_write_sec = monotonic_sec();
    pthread_mutex_unlock(&srv->io_mu);

    int sub_rc = chonk_sched_submit(srv->sched, &sreq, NULL);
    free(final_ids);
    free(img_mask);
    free(spans);
    for (uint32_t k = 0; k < n_imgs; k++) free(imgs[k].embds);
    free(imgs);
    json_object_put(req_obj);

    if (sub_rc != CHONK_SCHED_OK) {
        pthread_mutex_lock(&srv->io_mu);
        c = &srv->conns[idx];
        if (c->active && c->gen == rc->conn_gen && c->req_ctx == rc) {
            c->req_ctx = NULL;
            c->req_id = 0;
            c->sse_headers_pending = false;
            c->is_sse = false;
        }
        pthread_mutex_unlock(&srv->io_mu);
        req_ctx_free(rc);
        if (sub_rc == CHONK_SCHED_EBUSY) {
            send_api_error(srv, idx, api, 429, "Too Many Requests", "rate_limit_error",
                           "rate_limit_error", "server queue saturated; retry shortly");
        } else if (sub_rc == CHONK_SCHED_EINVAL) {
            send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error",
                           "invalid_request_error", "prompt rejected (exceeds context limit or empty)");
        } else {
            send_api_error(srv, idx, api, 500, "Internal Server Error", "server_error",
                           "out_of_memory", "out of memory");
        }
        return;
    }

    /* On success the scheduler owns rc; do not touch it after this point. */
    /* Defer wakeup until the current kqueue batch finishes reading/tokenizing
     * all ready sockets so concurrent arrivals batch from token 0! */
    srv->pending_engine_wake = true;
    return;

bad_req:
    free(prompt_str);
    if (grammar) chonk_grammar_free(grammar);
    for (uint32_t k = 0; k < n_imgs; k++) free(imgs[k].embds);
    free(imgs);
    json_object_put(req_obj);
    send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error", "invalid_request_error", "malformed request");
    return;

oom_req:
    free(prompt_str);
    if (grammar) chonk_grammar_free(grammar);
    for (uint32_t k = 0; k < n_imgs; k++) free(imgs[k].embds);
    free(imgs);
    json_object_put(req_obj);
    send_api_error(srv, idx, api, 500, "Internal Server Error", "server_error", "out_of_memory", "out of memory");
}

static void dispatch_http_request(chonk_server_t *srv, int idx) {
    srv_conn_t *c = &srv->conns[idx];
    const char *hdr = c->inbuf.data;
    const char *eol = strstr(hdr, "\r\n");
    if (!eol) {
        send_http_error(srv, idx, 400, "Bad Request", "invalid_request_error", "bad request line");
        return;
    }
    char method[16] = {0}, path[256] = {0};
    if (sscanf(hdr, "%15s %255s", method, path) != 2) {
        send_http_error(srv, idx, 400, "Bad Request", "invalid_request_error", "bad request line");
        return;
    }
    /* Strip query string from path */
    char *q = strchr(path, '?');
    if (q) *q = '\0';

    const char *body = c->inbuf.data + c->header_end;
    size_t body_len = c->content_len;

    if (strcmp(method, "GET") == 0) {
        if (strcmp(path, "/health") == 0) { handle_health(srv, idx); return; }
        if (strcmp(path, "/slots") == 0)  { handle_slots(srv, idx); return; }
        if (strcmp(path, "/v1/models") == 0) { handle_models(srv, idx); return; }
        send_http_error(srv, idx, 404, "Not Found", "not_found_error", "unknown endpoint");
        return;
    }
    if (strcmp(method, "POST") == 0) {
        if (strcmp(path, "/v1/chat/completions") == 0) {
            handle_inference(srv, idx, API_OPENAI, hdr, c->header_end, body, body_len);
            return;
        }
        if (strcmp(path, "/v1/messages") == 0) {
            handle_inference(srv, idx, API_ANTHROPIC, hdr, c->header_end, body, body_len);
            return;
        }
        send_http_error(srv, idx, 404, "Not Found", "not_found_error", "unknown endpoint");
        return;
    }
    send_http_error(srv, idx, 405, "Method Not Allowed", "invalid_request_error", "unsupported method");
}

/* ------------------------------------------------------------------ */
/* Connection I/O Management                                           */
/* ------------------------------------------------------------------ */

static void conn_close(chonk_server_t *srv, int idx) {
    uint64_t cancel_id = 0;
    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[idx];
    if (!c->active) { pthread_mutex_unlock(&srv->io_mu); return; }
    cancel_id = c->req_id;
    int fd = c->fd;
    if (c->read_in_flight) {
        c->read_in_flight = false;
        if (srv->in_flight_reads > 0) srv->in_flight_reads--;
    }
    c->active = false;
    c->fd = -1;
    c->req_id = 0;
    c->req_ctx = NULL;
    c->sse_headers_pending = false;
    c->is_sse = false;
    c->want_write_ev = false;
    sbuf_free(&c->inbuf);
    sbuf_free(&c->outbuf);
    c->out_sent = 0;
    pthread_mutex_unlock(&srv->io_mu);

    if (fd >= 0) close(fd); /* automatically removes from kqueue */
    if (cancel_id != 0) {
        chonk_sched_cancel(srv->sched, cancel_id);
        srv_wake_engine(srv);
    }
}

static void conn_update_write_ev(chonk_server_t *srv, int idx) {
    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[idx];
    if (!c->active) { pthread_mutex_unlock(&srv->io_mu); return; }
    bool need = (c->outbuf.len > c->out_sent);
    bool have = c->want_write_ev;
    int fd = c->fd;
    c->want_write_ev = need;
    pthread_mutex_unlock(&srv->io_mu);

    if (need != have) {
        struct kevent ev;
        EV_SET(&ev, (uintptr_t)fd, EVFILT_WRITE,
               need ? (EV_ADD | EV_ENABLE) : EV_DELETE, 0, 0,
               (void *)(intptr_t)idx);
        (void)kevent(srv->kq, &ev, 1, NULL, 0, NULL);
    }
}

static void conn_try_write(chonk_server_t *srv, int idx) {
    bool should_close = false;
    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[idx];
    if (!c->active) { pthread_mutex_unlock(&srv->io_mu); return; }

    while (c->out_sent < c->outbuf.len) {
        ssize_t w = write(c->fd, c->outbuf.data + c->out_sent,
                          c->outbuf.len - c->out_sent);
        if (w > 0) {
            c->out_sent += (size_t)w;
            c->last_write_sec = monotonic_sec();
        } else if (w < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            break;
        } else {
            should_close = true;
            break;
        }
    }
    if (c->out_sent == c->outbuf.len) {
        c->outbuf.len = 0;
        c->out_sent = 0;
        if (c->close_after_write) should_close = true;
    }
    pthread_mutex_unlock(&srv->io_mu);

    if (should_close) conn_close(srv, idx);
    else conn_update_write_ev(srv, idx);
}

static void conn_try_read(chonk_server_t *srv, int idx) {
    srv_conn_t *c = &srv->conns[idx];
    char tmp[8192];
    for (;;) {
        ssize_t r = read(c->fd, tmp, sizeof(tmp));
        if (r > 0) {
            if (c->in_done) continue;
            if (!sbuf_append(&c->inbuf, tmp, (size_t)r)) {
                conn_close(srv, idx);
                return;
            }
            if (!c->headers_parsed) {
                char *sep = strstr(c->inbuf.data, "\r\n\r\n");
                if (!sep) {
                    if (c->inbuf.len > SRV_MAX_HEADER_BYTES) {
                        send_http_error(srv, idx, 431, "Request Header Fields Too Large",
                                        "invalid_request_error", "headers exceed cap");
                        c->in_done = true;
                        conn_finish_read_in_flight(srv, idx);
                        conn_try_write(srv, idx);
                        return;
                    }
                    continue;
                }
                c->header_end = (size_t)(sep - c->inbuf.data) + 4u;
                c->headers_parsed = true;
                char cl_str[32] = {0};
                if (header_value_ci(c->inbuf.data, c->header_end, "Content-Length",
                                    cl_str, sizeof(cl_str))) {
                    unsigned long long cl = strtoull(cl_str, NULL, 10);
                    /* Pre-parse body cap -> HTTP 413 BEFORE allocating/parsing! */
                    if (cl > srv->max_body_bytes) {
                        send_http_error(srv, idx, 413, "Payload Too Large",
                                        "invalid_request_error", "request body exceeds size limit");
                        c->in_done = true;
                        conn_finish_read_in_flight(srv, idx);
                        conn_try_write(srv, idx);
                        return;
                    }
                    c->content_len = (size_t)cl;
                }
            }
            if (c->headers_parsed) {
                size_t got_body = c->inbuf.len - c->header_end;
                if (got_body > srv->max_body_bytes) {
                    send_http_error(srv, idx, 413, "Payload Too Large",
                                    "invalid_request_error", "request body exceeds size limit");
                    c->in_done = true;
                    conn_finish_read_in_flight(srv, idx);
                    conn_try_write(srv, idx);
                    return;
                }
                if (got_body >= c->content_len) {
                    c->in_done = true;
                    dispatch_http_request(srv, idx);
                    conn_finish_read_in_flight(srv, idx);
                    conn_try_write(srv, idx);
                    return;
                }
            }
        } else if (r == 0) {
            /* Client closed connection (EOF) -> cancel any active generation! */
            conn_close(srv, idx);
            return;
        } else {
            if (errno == EAGAIN || errno == EWOULDBLOCK) break;
            conn_close(srv, idx);
            return;
        }
    }
}

/* ------------------------------------------------------------------ */
/* Engine Worker Thread                                                */
/* ------------------------------------------------------------------ */

static void *engine_thread_main(void *arg) {
    chonk_server_t *srv = (chonk_server_t *)arg;
    bool was_idle = true;
    for (;;) {
        pthread_mutex_lock(&srv->wake_mu);
        if (srv->engine_stop) {
            pthread_mutex_unlock(&srv->wake_mu);
            break;
        }
        bool woke_from_signal = srv->wake_signaled;
        srv->wake_signaled = false;
        pthread_mutex_unlock(&srv->wake_mu);

        /* Idle-to-prefill micro-coalesce: when waking from completely idle
         * (0 active decode/prefill slots), wait briefly (1.5 ms) so sibling
         * concurrent requests arriving in the same millisecond burst — plus
         * any HTTP bodies still actively reading/tokenizing on the I/O thread
         * (up to 20 ms cap) — enter ragged batch prefill together from token 0
         * instead of letting slot 0 launch solo and preempt its peers! */
        if (was_idle && woke_from_signal && !srv->mock_engine) {
            usleep(1500u);
            for (int w = 0; w < 37; w++) {
                pthread_mutex_lock(&srv->io_mu);
                int32_t inflight = srv->in_flight_reads;
                pthread_mutex_unlock(&srv->io_mu);
                if (inflight <= 0 || srv->engine_stop) break;
                usleep(500u);
            }
        }

        int did = chonk_sched_step(srv->sched);
        if (did > 0) {
            was_idle = false;
        } else {
            was_idle = true;
            pthread_mutex_lock(&srv->wake_mu);
            if (!srv->engine_stop && !srv->wake_signaled) {
                struct timespec ts;
                struct timeval tv;
                gettimeofday(&tv, NULL);
                ts.tv_sec = tv.tv_sec;
                ts.tv_nsec = (tv.tv_usec + 20000L) * 1000L; /* 20ms max sleep */
                if (ts.tv_nsec >= 1000000000L) {
                    ts.tv_sec++;
                    ts.tv_nsec -= 1000000000L;
                }
                pthread_cond_timedwait(&srv->wake_cv, &srv->wake_mu, &ts);
            }
            pthread_mutex_unlock(&srv->wake_mu);
        }
    }
    return NULL;
}

/* ------------------------------------------------------------------ */
/* Startup: Precompute Token Piece Table + Wire Engine                 */
/* ------------------------------------------------------------------ */

static bool build_piece_table(chonk_server_t *srv) {
    uint32_t V = srv->vocab_size;
    srv->piece_ptrs = (uint8_t **)calloc(V, sizeof(uint8_t *));
    srv->piece_lens = (uint16_t *)calloc(V, sizeof(uint16_t));
    if (!srv->piece_ptrs || !srv->piece_lens) return false;

    size_t total = 0;
    uint8_t tmp[256];
    for (uint32_t i = 0; i < V; i++) {
        size_t n = 0;
        if (chonk_tok_decode_piece(srv->tok, (int32_t)i, false, tmp, sizeof(tmp), &n) == 0) {
            srv->piece_lens[i] = (uint16_t)(n > 65535u ? 65535u : n);
            total += srv->piece_lens[i];
        }
    }
    srv->piece_arena = (uint8_t *)malloc(total ? total : 1u);
    if (!srv->piece_arena) return false;

    size_t off = 0;
    for (uint32_t i = 0; i < V; i++) {
        size_t n = 0;
        if (srv->piece_lens[i] > 0 &&
            chonk_tok_decode_piece(srv->tok, (int32_t)i, false, srv->piece_arena + off,
                                   srv->piece_lens[i], &n) == 0) {
            srv->piece_ptrs[i] = srv->piece_arena + off;
            off += n;
        }
    }
    return true;
}

static int32_t find_special_token_id(chonk_tokenizer_t *tok, const char *lit) {
    int32_t ids[8];
    size_t n = 0;
    if (chonk_tok_encode(tok, lit, strlen(lit), false, true, ids, 8, &n) == 0 && n == 1) {
        return ids[0];
    }
    return -1;
}

static size_t auto_desk_mib(void) {
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, NULL, 0) != 0 || mem == 0) {
        return 16384u;
    }
    /* Reserve 16 GiB free + ~14 GiB fixed (5.1G staff + 1.8G MTP + lazy KV + scratch + vision)
     * -> desk gets remainder, clamped [4096, 32768] MiB (32 GiB on 64 GiB Mac). */
    int64_t mib = (int64_t)(mem / (1024ULL * 1024ULL)) - 16384 - 14336;
    if (mib < 4096) mib = 4096;
    if (mib > 32768) mib = 32768;
    return (size_t)mib;
}

static uint64_t fnv1a_path_hash(const char *s) {
    uint64_t h = 14695981039346656037ULL;
    for (; s && *s; s++) { h ^= (uint8_t)*s; h *= 1099511628211ULL; }
    return h;
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s [options]\n"
            "  --model <gguf>        Main GGUF shard 1 (required unless --mock-engine)\n"
            "  --mtp <gguf>          Native MTP Layer 40 GGUF\n"
            "  --mmproj <gguf>       Pixtral ViT vision GGUF (lazy, 0 MiB idle)\n"
            "  --mirror <gguf>       Optional 2nd-SSD mirror for 2x expert striping\n"
            "  --host <addr>         Bind address (default: 127.0.0.1)\n"
            "  --port <port>         Listen port (default: 8080)\n"
            "  --model-id <name>     Reported model id (default: NemoChonk-Nano-95B-A7B-Preview)\n"
            "  --shelf-dir <dir>     L2 SSD cold session shelf directory\n"
            "  --shelf-gb <N>        L2 shelf hard LRU cap in GiB (default: 20)\n"
            "  --no-shelf            Disable L2 SSD session shelf\n"
            "  --desk-mib <N>        Expert desk RAM budget MiB (default: auto)\n"
            "  --no-utility-lane     Disable dedicated 60K utility slot\n"
            "  --utility-lane <N>    Utility slot context tokens (default: 61440; 0 disables)\n"
            "  --no-mtp              Disable native MTP speculation\n"
            "  --allow-remote-urls   Allow http(s):// image URLs (default: data:base64 only)\n"
            "  --max-body-mib <N>    Pre-parse HTTP body cap MiB (default: 32)\n"
            "  --mock-engine         Lightweight deterministic mock backend (Tier-1 tests)\n"
            "  --mock-delay-ms <N>   Per-step mock delay ms\n",
            prog);
}

int main(int argc, char **argv) {
    chonk_server_t srv;
    memset(&srv, 0, sizeof(srv));
    snprintf(srv.host, sizeof(srv.host), "127.0.0.1");
    srv.port = 8080;
    snprintf(srv.model_id, sizeof(srv.model_id), "NemoChonk-Nano-95B-A7B-Preview");
    srv.max_body_bytes = 32u * 1024u * 1024u;
    srv.listen_fd = -1;
    srv.kq = -1;

    const char *model_path = NULL;
    const char *mtp_path = NULL;
    const char *mmproj_path = NULL;
    const char *mirror_path = NULL;
    const char *shelf_dir = NULL;
    uint64_t    shelf_gb = 20u;
    bool        no_shelf = false;
    size_t      desk_mib = 0;
    uint32_t    utility_max_ctx = 61440u;
    bool        enable_utility = true;
    bool        enable_mtp = true;
    bool        allow_remote_urls = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (strcmp(argv[i], "--mtp") == 0 && i + 1 < argc) mtp_path = argv[++i];
        else if (strcmp(argv[i], "--mmproj") == 0 && i + 1 < argc) mmproj_path = argv[++i];
        else if (strcmp(argv[i], "--mirror") == 0 && i + 1 < argc) mirror_path = argv[++i];
        else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) snprintf(srv.host, sizeof(srv.host), "%s", argv[++i]);
        else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) srv.port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--model-id") == 0 && i + 1 < argc) snprintf(srv.model_id, sizeof(srv.model_id), "%s", argv[++i]);
        else if (strcmp(argv[i], "--shelf-dir") == 0 && i + 1 < argc) shelf_dir = argv[++i];
        else if (strcmp(argv[i], "--shelf-gb") == 0 && i + 1 < argc) shelf_gb = (uint64_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--no-shelf") == 0) no_shelf = true;
        else if (strcmp(argv[i], "--desk-mib") == 0 && i + 1 < argc) desk_mib = (size_t)strtoull(argv[++i], NULL, 10);
        else if (strcmp(argv[i], "--utility-lane") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "chonky-server: --utility-lane requires a non-negative integer\n");
                return 2;
            }
            const char *arg = argv[++i];
            char *endptr = NULL;
            errno = 0;
            unsigned long long parsed = strtoull(arg, &endptr, 10);
            if (arg[0] == '-' || endptr == arg || *endptr != '\0' ||
                errno == ERANGE || parsed > UINT32_MAX) {
                fprintf(stderr, "chonky-server: invalid --utility-lane value '%s'\n", arg);
                return 2;
            }
            if (parsed > 409600ULL) {
                fprintf(stderr, "chonky-server: warning: --utility-lane clamped to 409600\n");
                parsed = 409600ULL;
            }
            utility_max_ctx = (uint32_t)parsed;
            enable_utility = (parsed > 0ULL);
            if (!enable_utility) utility_max_ctx = 0u;
        }
        else if (strcmp(argv[i], "--no-utility-lane") == 0) enable_utility = false;
        else if (strcmp(argv[i], "--no-mtp") == 0) enable_mtp = false;
        else if (strcmp(argv[i], "--allow-remote-urls") == 0) allow_remote_urls = true;
        else if (strcmp(argv[i], "--max-body-mib") == 0 && i + 1 < argc) srv.max_body_bytes = (size_t)strtoull(argv[++i], NULL, 10) * 1024u * 1024u;
        else if (strcmp(argv[i], "--mock-engine") == 0) srv.mock_engine = true;
        else if (strcmp(argv[i], "--mock-delay-ms") == 0 && i + 1 < argc) srv.mock_delay_ms = (uint32_t)atoi(argv[++i]);
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "chonky-server: unknown arg '%s'\n", argv[i]); usage(argv[0]); return 2; }
    }

    if (!srv.mock_engine && !model_path) {
        fprintf(stderr, "chonky-server: --model is required (or pass --mock-engine)\n");
        return 2;
    }

    signal(SIGPIPE, SIG_IGN);
    /* Block SIGTERM & SIGINT so kqueue EVFILT_SIGNAL delivers them synchronously */
    sigset_t sigmask;
    sigemptyset(&sigmask);
    sigaddset(&sigmask, SIGTERM);
    sigaddset(&sigmask, SIGINT);
    pthread_sigmask(SIG_BLOCK, &sigmask, NULL);

    pthread_mutex_init(&srv.wake_mu, NULL);
    pthread_cond_init(&srv.wake_cv, NULL);
    pthread_mutex_init(&srv.io_mu, NULL);

    /* Open L2 external-SSD cold session shelf if configured */
    if (!no_shelf && shelf_dir && shelf_dir[0]) {
        uint64_t sha = fnv1a_path_hash(srv.mock_engine ? "mock-v1" : model_path);
        srv.shelf = chonk_shelf_open(shelf_dir, shelf_gb * 1024ULL * 1024ULL * 1024ULL,
                                     sha, CHONK_SHELF_KV_Q8_0);
        if (!srv.shelf) {
            fprintf(stderr, "chonky-server: warning: failed to open shelf at %s\n", shelf_dir);
        } else {
            fprintf(stderr, "chonky-server: L2 SSD shelf ready at %s (cap=%llu GiB)\n",
                    shelf_dir, (unsigned long long)shelf_gb);
        }
    }

    /* Create lazy vision encoder (0 bytes GPU RAM until first image!) */
    srv.vision = chonk_vision_create(mmproj_path, NULL, allow_remote_urls);

    uint32_t n_slots = enable_utility ? 6u : 5u;
    chonk_sched_cfg_t scfg = {
        .n_main_slots        = 5u,
        .enable_utility_lane = enable_utility,
        .main_max_ctx        = 409600u,
        .utility_max_ctx     = utility_max_ctx,
        .max_queue_main      = srv.mock_engine ? 2u : 16u,
        .max_queue_utility   = srv.mock_engine ? 2u : 32u,
        .utility_prefill_stride = 8u,
        .utility_decode_stride = 4u,
        .prefill_chunk_active = 256u,
        .prefill_chunk_idle  = 2048u,
        .max_ram_ckpts       = 10u,
        .enable_mtp          = enable_mtp,
        .mtp_k               = 2u,
        .mtp_p_min           = 0.4f,
        .shelf               = srv.shelf,
    };

    srv.main_max_ctx = scfg.main_max_ctx;
    srv.utility_max_ctx = enable_utility ? utility_max_ctx : 0u;

    if (srv.mock_engine) {
        srv.tok = create_mock_tokenizer();
        srv.vocab_size = MOCK_VOCAB;
        srv.eos_id = MOCK_EOS;
        srv.mock = (mock_engine_t *)calloc(1, sizeof(mock_engine_t));
        srv.mock->n_slots = n_slots;
        srv.mock->delay_ms = srv.mock_delay_ms;
        srv.mock->kvp = chonk_kv_pool_create(NULL, 1u);
        chonk_kv_pool_set_max_slabs(srv.mock->kvp, 2u);
        chonk_sched_backend_t be = {
            .ctx = srv.mock,
            .vocab_size = MOCK_VOCAB,
            .eos_token = MOCK_EOS,
            .n_slots = n_slots,
            .has_mtp = false,
            .gdp_state_bytes = sizeof(uint32_t),
            .kv_page_bytes = 64u,
            .kv_pool = mock_kv_pool,
            .slot_reset = mock_slot_reset,
            .slot_seq_pos = mock_slot_pos,
            .slot_prefill = mock_slot_prefill,
            .slot_prefill_embd = mock_slot_prefill_embd,
            .decode_batch = mock_decode_batch,
            .export_gdp = mock_export_gdp,
            .import_gdp = mock_import_gdp,
            .get_pages = mock_get_pages,
            .attach_pages = mock_attach_pages,
            .export_kv = mock_export_kv,
            .import_kv = mock_import_kv,
        };
        srv.sched = chonk_sched_create_with_backend(&be, &scfg);
    } else {
        srv.tok = chonk_tok_load_gguf(model_path);
        if (!srv.tok) { fprintf(stderr, "chonky-server: tokenizer load failed\n"); return 1; }
        chonk_model_cfg_t mcfg = {
            .model_path       = model_path,
            .mirror_path      = mirror_path,
            .mtp_path         = enable_mtp ? mtp_path : NULL,
            .n_slots          = n_slots,
            .max_seq_len      = 409600u,
            .max_batch_tokens = 2048u,
            .desk_mib         = (uint32_t)(desk_mib ? desk_mib : auto_desk_mib()),
            .io_workers       = 8u,
            .verbose          = true,
        };
        srv.model = chonk_model_load(&mcfg);
        if (!srv.model) { fprintf(stderr, "chonky-server: model load failed\n"); return 1; }
        srv.vocab_size = chonk_model_hparams(srv.model)->vocab_size;
        srv.eos_id = chonk_tok_eos_id(srv.tok);
        srv.sched = chonk_sched_create(srv.model, srv.eos_id, &scfg);
    }

    if (!srv.sched || !build_piece_table(&srv)) {
        fprintf(stderr, "chonky-server: scheduler/piece-table init failed\n");
        return 1;
    }
    srv.think_close_id = find_special_token_id(srv.tok, CHONK_TOK_THINK_CLOSE);
    srv.img_tok_id     = find_special_token_id(srv.tok, CHONK_TOK_IMG);
    srv.img_end_id     = find_special_token_id(srv.tok, CHONK_TOK_IMG_END);

    /* Bind & listen TCP socket */
    srv.listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (srv.listen_fd < 0) { perror("socket"); return 1; }
    int one = 1;
    setsockopt(srv.listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    fcntl(srv.listen_fd, F_SETFL, O_NONBLOCK);

    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)srv.port);
    if (inet_pton(AF_INET, srv.host, &addr.sin_addr) != 1) {
        fprintf(stderr, "chonky-server: invalid host '%s'\n", srv.host);
        return 2;
    }
    if (bind(srv.listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        return 1;
    }
    if (listen(srv.listen_fd, 64) != 0) {
        perror("listen");
        return 1;
    }

    /* Set up kqueue: listen fd, user wakeup, 1s keepalive timer, SIGTERM/SIGINT */
    srv.kq = kqueue();
    if (srv.kq < 0) { perror("kqueue"); return 1; }
    struct kevent init_evs[5];
    EV_SET(&init_evs[0], (uintptr_t)srv.listen_fd, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, NULL);
    EV_SET(&init_evs[1], SRV_WAKE_IDENT, EVFILT_USER, EV_ADD | EV_ENABLE | EV_CLEAR, 0, 0, NULL);
    EV_SET(&init_evs[2], SRV_TIMER_IDENT, EVFILT_TIMER, EV_ADD | EV_ENABLE, 0, 1000, NULL);
    EV_SET(&init_evs[3], SIGTERM, EVFILT_SIGNAL, EV_ADD | EV_ENABLE, 0, 0, NULL);
    EV_SET(&init_evs[4], SIGINT,  EVFILT_SIGNAL, EV_ADD | EV_ENABLE, 0, 0, NULL);
    if (kevent(srv.kq, init_evs, 5, NULL, 0, NULL) < 0) { perror("kevent init"); return 1; }

    /* Start engine thread */
    if (pthread_create(&srv.engine_tid, NULL, engine_thread_main, &srv) != 0) {
        perror("pthread_create");
        return 1;
    }
    srv.engine_started = true;

    fprintf(stderr, "chonky-server: listening on http://%s:%d (model=%s, slots=%u, mock=%d)\n",
            srv.host, srv.port, srv.model_id, n_slots, srv.mock_engine ? 1 : 0);
    fflush(stderr);

    /* Main kqueue I/O event loop */
    struct kevent evs[64];
    while (!srv.shutting_down) {
        int nev = kevent(srv.kq, NULL, 0, evs, 64, NULL);
        if (nev < 0) {
            if (errno == EINTR) continue;
            break;
        }
        for (int i = 0; i < nev; i++) {
            struct kevent *e = &evs[i];
            if (e->filter == EVFILT_SIGNAL) {
                fprintf(stderr, "chonky-server: received signal %d, shutting down cleanly...\n",
                        (int)e->ident);
                srv.shutting_down = true;
                break;
            }
            if (e->filter == EVFILT_USER) {
                /* Engine enqueued response data -> flush all connections with pending bytes */
                for (int c = 0; c < SRV_MAX_CONNS; c++) {
                    if (srv.conns[c].active) conn_try_write(&srv, c);
                }
                continue;
            }
            if (e->filter == EVFILT_TIMER) {
                uint64_t now = monotonic_sec();
                if (srv.vision && chonk_vision_is_loaded(srv.vision) &&
                    (now >= srv.vision_last_used_sec + SRV_VISION_IDLE_UNLOAD_SEC)) {
                    chonk_vision_unload(srv.vision);
                    fprintf(stderr, "chonky-server: unloaded idle vision encoder (freed GPU RAM)\n");
                    fflush(stderr);
                }
                for (int c = 0; c < SRV_MAX_CONNS; c++) {
                    uint64_t cancel_id = 0u;
                    pthread_mutex_lock(&srv.io_mu);
                    srv_conn_t *cn = &srv.conns[c];
                    /* Flush deferred SSE headers + keepalive after 2s of prefill/queueing
                     * so SDK clients never hit headersTimeout, then keepalive every 15s. */
                    bool ka_pending = cn->active && cn->sse_headers_pending &&
                                      (now >= cn->last_write_sec + 2u);
                    bool ka_sse     = cn->active && cn->is_sse &&
                                      (now >= cn->last_write_sec + SRV_KEEPALIVE_SEC);
                    bool ka = ka_pending || ka_sse;
                    if (ka) {
                        static const char kKA[] = ": keepalive\n\n";
                        if (conn_flush_sse_headers_locked(cn, sizeof(kKA) - 1u, &cancel_id) &&
                            !cn->close_after_write) {
                            uint64_t locked_cancel = conn_enqueue_locked(&srv, c, cn->gen, kKA, sizeof(kKA) - 1u, false);
                            if (locked_cancel != 0u) cancel_id = locked_cancel;
                            cn->last_write_sec = now;
                        }
                    }
                    pthread_mutex_unlock(&srv.io_mu);
                    if (cancel_id != 0u) chonk_sched_cancel(srv.sched, cancel_id);
                    if (ka) conn_try_write(&srv, c);
                }
                continue;
            }
            if (e->filter == EVFILT_READ && (int)e->ident == srv.listen_fd) {
                for (;;) {
                    int cfd = accept(srv.listen_fd, NULL, NULL);
                    if (cfd < 0) break;
                    int slot = -1;
                    for (int c = 0; c < SRV_MAX_CONNS; c++) {
                        if (!srv.conns[c].active) { slot = c; break; }
                    }
                    if (slot < 0) { close(cfd); continue; }
                    fcntl(cfd, F_SETFL, O_NONBLOCK);
                    int opt = 1;
                    setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &opt, sizeof(opt));
                    setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));

                    pthread_mutex_lock(&srv.io_mu);
                    srv_conn_t *cn = &srv.conns[slot];
                    memset(cn, 0, sizeof(*cn));
                    cn->fd = cfd;
                    cn->active = true;
                    cn->read_in_flight = true;
                    srv.in_flight_reads++;
                    cn->gen = ++srv.next_gen;
                    cn->last_write_sec = monotonic_sec();
                    pthread_mutex_unlock(&srv.io_mu);

                    struct kevent cev;
                    EV_SET(&cev, (uintptr_t)cfd, EVFILT_READ, EV_ADD | EV_ENABLE,
                           0, 0, (void *)(intptr_t)slot);
                    (void)kevent(srv.kq, &cev, 1, NULL, 0, NULL);
                }
                continue;
            }
            int cidx = (int)(intptr_t)e->udata;
            if (cidx < 0 || cidx >= SRV_MAX_CONNS || !srv.conns[cidx].active) continue;
            if (e->flags & EV_EOF) {
                if (e->filter == EVFILT_READ && e->data > 0) conn_try_read(&srv, cidx);
                if (srv.conns[cidx].active && !srv.conns[cidx].in_done) conn_close(&srv, cidx);
                else if (srv.conns[cidx].active &&
                         (srv.conns[cidx].is_sse || srv.conns[cidx].sse_headers_pending ||
                          e->filter == EVFILT_WRITE)) {
                    conn_close(&srv, cidx);
                }
                continue;
            }
            if (e->filter == EVFILT_READ) conn_try_read(&srv, cidx);
            else if (e->filter == EVFILT_WRITE) conn_try_write(&srv, cidx);
        }
        if (srv.pending_engine_wake) {
            srv.pending_engine_wake = false;
            srv_wake_engine(&srv);
        }
    }

    /* Clean shutdown: stop engine thread -> flush active & L1 sessions to L2 shelf! */
    if (srv.engine_started) {
        pthread_mutex_lock(&srv.wake_mu);
        srv.engine_stop = true;
        pthread_cond_broadcast(&srv.wake_cv);
        pthread_mutex_unlock(&srv.wake_mu);
        pthread_join(srv.engine_tid, NULL);
    }
    if (srv.shelf && srv.sched) {
        uint32_t flushed = chonk_sched_flush_shelf(srv.sched);
        fprintf(stderr, "chonky-server: SIGTERM shelf flush saved %u session(s)\n", flushed);
        fflush(stderr);
    }

    for (int c = 0; c < SRV_MAX_CONNS; c++) {
        if (srv.conns[c].active) conn_close(&srv, c);
    }
    if (srv.listen_fd >= 0) close(srv.listen_fd);
    if (srv.kq >= 0) close(srv.kq);

    chonk_sched_destroy(srv.sched);
    if (srv.model) chonk_model_free(srv.model);
    if (srv.mock) {
        chonk_kv_pool_destroy(srv.mock->kvp);
        free(srv.mock);
    }
    for (uint32_t k = 0; k < SRV_IMG_CACHE_CAP; k++) free(srv.img_cache[k].embds);
    chonk_vision_destroy(srv.vision);
    if (srv.shelf) chonk_shelf_close(srv.shelf);
    chonk_tok_destroy(srv.tok);
    free(srv.piece_ptrs);
    free(srv.piece_lens);
    free(srv.piece_arena);
    pthread_mutex_destroy(&srv.wake_mu);
    pthread_cond_destroy(&srv.wake_cv);
    pthread_mutex_destroy(&srv.io_mu);
    return 0;
}
