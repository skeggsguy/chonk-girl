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

#include <math.h>
#include <ctype.h>
#include <limits.h>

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
#define SRV_MAX_STOP_SEQS     16u
#define SRV_MAX_STOP_LEN      128u

static uint64_t monotonic_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec;
}

static uint64_t monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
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
    int32_t          slot_mode[CHONK_MAX_SLOTS]; /* 0=text, 1=tool, 2=json, 3=error, 4=truncated tool */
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
     *   mode 2 (json):    "{" "\"a\":1" "}"
     *   mode 4 (truncated tool): tool name + partial JSON arguments, then length </s> */
    static const int32_t seq0[] = { 3, 8, 9, 10, 11, 4, 12, 13, 14, MOCK_EOS };
    static const int32_t seq1[] = { 3, 8, 10, 4, 5, 16, 6, 17, 18, 19, MOCK_EOS };
    static const int32_t seq2[] = { 28, 29, 30, MOCK_EOS };
    static const int32_t seq4[] = { 5, 16, 6, 17, 17, 17, 17, 17, 17, 17 };
    const int32_t *seq = seq0;
    uint32_t slen = (uint32_t)(sizeof(seq0) / sizeof(seq0[0]));
    if (m->slot_mode[sl] == 1) { seq = seq1; slen = (uint32_t)(sizeof(seq1) / sizeof(seq1[0])); }
    else if (m->slot_mode[sl] == 2) { seq = seq2; slen = (uint32_t)(sizeof(seq2) / sizeof(seq2[0])); }
    else if (m->slot_mode[sl] == 4) { seq = seq4; slen = (uint32_t)(sizeof(seq4) / sizeof(seq4[0])); }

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
    } else if (mock_toks_contain_ascii(tokens, n_tokens, "trigger_trunc_tool")) {
        m->slot_mode[sl] = 4;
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
    chonk_lane_t         lane;
    int                  slot_id;
    uint64_t             submit_ns;
    uint64_t             first_tok_ns;

    /* String stop sequences and the streaming holdback tail. */
    char                 stop_seqs[SRV_MAX_STOP_SEQS][SRV_MAX_STOP_LEN + 1u];
    size_t               stop_lens[SRV_MAX_STOP_SEQS];
    uint32_t             n_stop_seqs;
    size_t               max_stop_len;
    sbuf_t               stop_holdback;
    bool                 stop_seq_matched;
    char                 matched_stop_seq[SRV_MAX_STOP_LEN + 1u];
    size_t               matched_stop_len;
    uint32_t             valid_tools;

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
    chonk_cache_source_t cache_source;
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
    bool            vision_pending;
    bool            close_after_write;
    bool            want_write_ev;
    uint64_t        last_write_sec;

    /* Incoming HTTP buffer */
    sbuf_t          inbuf;
    size_t          header_end;
    size_t          content_len;
    bool            headers_parsed;
    bool            chunked;
    size_t          chunk_pos;
    size_t          chunk_remaining;
    size_t          chunk_raw_bytes;
    size_t          chunk_trailer_bytes;
    int             chunk_state; /* 0=size, 1=data, 2=data-CR, 3=data-LF, 4=trailers */
    sbuf_t          decoded_body;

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

typedef struct srv_image_input {
    char     *data;       /* OpenAI data/remote URI, or Anthropic base64 payload */
    char     *sentinel;   /* unique rendered-prompt marker for this image */
    uint64_t  hash1;
    uint64_t  hash2;
    size_t    src_len;
} srv_image_input_t;

typedef struct srv_pending_vision {
    struct srv_pending_vision *next;
    srv_req_ctx_t             *rc;
    char                      *prompt_str;
    size_t                     prompt_len;
    srv_image_input_t         *images;
    uint32_t                   n_images;
    chonk_lane_t               lane;
    uint32_t                   max_tokens;
    uint32_t                   lane_max;
    chonk_sampler_params_t     sampler;
    int32_t                    stop_tokens[8];
    uint32_t                   n_stop_tokens;
} srv_pending_vision_t;

typedef struct chonk_server {
    char               host[64];
    int                port;
    char               model_id[128];
    char               cors_origin[256]; /* empty => CORS headers omitted */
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
    uint64_t           last_vision_use_ns;
    bool               vision_loaded;
    size_t             vision_gpu_bytes;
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

    /* Vision jobs and cached introspection state. Only the engine thread encodes
     * or unloads the encoder; the I/O thread reads the cached state below. */
    pthread_mutex_t    vision_mu;
    srv_pending_vision_t *vision_head;
    srv_pending_vision_t *vision_tail;
    uint64_t           next_sentinel;

    /* Connection table + outgoing buffer lock */
    pthread_mutex_t    io_mu;
    srv_conn_t         conns[SRV_MAX_CONNS];
    int32_t            in_flight_reads;
    uint64_t           next_gen;
    uint64_t           next_resp_seq;
    int64_t            last_id_task[CHONK_MAX_SLOTS];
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

static size_t format_sse_headers(const chonk_server_t *srv, char *buf, size_t cap) {
    int n;
    if (srv->cors_origin[0] != '\0') {
        n = snprintf(buf, cap,
                     "HTTP/1.1 200 OK\r\n"
                     "Content-Type: text/event-stream\r\n"
                     "Cache-Control: no-cache\r\n"
                     "Connection: close\r\n"
                     "X-Accel-Buffering: no\r\n"
                     "Access-Control-Allow-Origin: %s\r\n"
                     "\r\n",
                     srv->cors_origin);
    } else {
        n = snprintf(buf, cap,
                     "HTTP/1.1 200 OK\r\n"
                     "Content-Type: text/event-stream\r\n"
                     "Cache-Control: no-cache\r\n"
                     "Connection: close\r\n"
                     "X-Accel-Buffering: no\r\n"
                     "\r\n");
    }
    return (n > 0 && (size_t)n < cap) ? (size_t)n : 0u;
}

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

static bool conn_flush_sse_headers_locked(const chonk_server_t *srv, srv_conn_t *c,
                                          size_t extra_len, uint64_t *out_cancel_id) {
    if (!c->sse_headers_pending) return true;
    char hdr[512];
    size_t hlen = format_sse_headers(srv, hdr, sizeof(hdr));
    size_t pending = c->outbuf.len - c->out_sent;
    if (hlen > 0u &&
        pending + hlen + extra_len <= SRV_MAX_OUTBUF_BYTES &&
        sbuf_append(&c->outbuf, hdr, hlen)) {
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
        if (conn_flush_sse_headers_locked(srv, c, len, &cancel_id) && !c->close_after_write) {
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
    char hdr[768];
    int hlen;
    if (srv->cors_origin[0] != '\0') {
        hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n"
                        "Access-Control-Allow-Origin: %s\r\n"
                        "\r\n",
                        status, reason, blen, srv->cors_origin);
    } else {
        hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 %d %s\r\n"
                        "Content-Type: application/json\r\n"
                        "Content-Length: %zu\r\n"
                        "Connection: close\r\n"
                        "\r\n",
                        status, reason, blen);
    }
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr)) return;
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

static void send_http_options(chonk_server_t *srv, int idx) {
    char hdr[1024];
    int hlen;
    if (srv->cors_origin[0] != '\0') {
        hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 204 No Content\r\n"
                        "Access-Control-Allow-Origin: %s\r\n"
                        "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                        "Access-Control-Allow-Headers: Content-Type, Authorization, X-Lane, x-api-key, anthropic-version, anthropic-beta, x-stainless-lang, x-stainless-package-version, x-stainless-os, x-stainless-arch, x-stainless-runtime, x-stainless-runtime-version, x-stainless-retry-count, x-stainless-timeout\r\n"
                        "Access-Control-Max-Age: 86400\r\n"
                        "Content-Length: 0\r\n"
                        "Connection: close\r\n"
                        "\r\n",
                        srv->cors_origin);
    } else {
        hlen = snprintf(hdr, sizeof(hdr),
                        "HTTP/1.1 204 No Content\r\n"
                        "Allow: GET, POST, OPTIONS\r\n"
                        "Content-Length: 0\r\n"
                        "Connection: close\r\n"
                        "\r\n");
    }
    if (hlen <= 0 || (size_t)hlen >= sizeof(hdr)) return;
    pthread_mutex_lock(&srv->io_mu);
    uint64_t gen = srv->conns[idx].gen;
    uint64_t cancel_id = conn_enqueue_locked(srv, idx, gen, hdr, (size_t)hlen, true);
    pthread_mutex_unlock(&srv->io_mu);
    if (cancel_id != 0u) chonk_sched_cancel(srv->sched, cancel_id);
    srv_wake_io(srv);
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
        /* Arguments arrive as input_json_delta; never invent an input object. */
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

static void srv_emit_text(srv_req_ctx_t *rc, const char *data, size_t len) {
    if (len == 0 || rc->stop_seq_matched) return;
    if (!rc->stream) {
        (void)sbuf_append(&rc->acc_text, data, len);
        return;
    }
    if (rc->api == API_OPENAI) {
        json_object *delta = json_object_new_object();
        json_object_object_add(delta, "content", json_object_new_string_len(data, (int)len));
        openai_emit_delta(rc, delta, NULL);
    } else {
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
    }
}

static size_t srv_find_stop(const char *haystack, size_t haystack_len,
                            const char *needle, size_t needle_len) {
    if (needle_len == 0 || haystack_len < needle_len) return SIZE_MAX;
    for (size_t i = 0; i + needle_len <= haystack_len; i++) {
        if (memcmp(haystack + i, needle, needle_len) == 0) return i;
    }
    return SIZE_MAX;
}

static void srv_stop_text(srv_req_ctx_t *rc, const char *data, size_t len) {
    if (len == 0 || rc->stop_seq_matched) return;
    if (rc->n_stop_seqs == 0) {
        srv_emit_text(rc, data, len);
        return;
    }
    if (!sbuf_append(&rc->stop_holdback, data, len)) return;

    size_t best = SIZE_MAX;
    uint32_t best_idx = 0;
    for (uint32_t i = 0; i < rc->n_stop_seqs; i++) {
        size_t at = srv_find_stop(rc->stop_holdback.data, rc->stop_holdback.len,
                                  rc->stop_seqs[i], rc->stop_lens[i]);
        if (at != SIZE_MAX && (best == SIZE_MAX || at < best)) {
            best = at;
            best_idx = i;
        }
    }
    if (best != SIZE_MAX) {
        if (best > 0) srv_emit_text(rc, rc->stop_holdback.data, best);
        rc->stop_seq_matched = true;
        rc->matched_stop_len = rc->stop_lens[best_idx];
        memcpy(rc->matched_stop_seq, rc->stop_seqs[best_idx], rc->matched_stop_len);
        rc->matched_stop_seq[rc->matched_stop_len] = '\0';
        rc->stop_holdback.len = 0;
        if (rc->stop_holdback.data) rc->stop_holdback.data[0] = '\0';
        (void)chonk_sched_cancel(rc->srv->sched, rc->req_id);
        return;
    }

    /* Keep max_stop_len-1 bytes so a match spanning any token boundary is seen. */
    size_t keep = rc->max_stop_len > 0 ? rc->max_stop_len - 1u : 0u;
    size_t emit_len = rc->stop_holdback.len > keep ? rc->stop_holdback.len - keep : 0u;
    if (emit_len > 0) {
        srv_emit_text(rc, rc->stop_holdback.data, emit_len);
        size_t remaining = rc->stop_holdback.len - emit_len;
        memmove(rc->stop_holdback.data, rc->stop_holdback.data + emit_len, remaining);
        rc->stop_holdback.len = remaining;
        rc->stop_holdback.data[remaining] = '\0';
    }
}

static void srv_flush_stop_holdback(srv_req_ctx_t *rc) {
    if (rc->stop_seq_matched) {
        rc->stop_holdback.len = 0;
        return;
    }
    if (rc->n_stop_seqs > 0 && rc->stop_holdback.len > 0) {
        srv_emit_text(rc, rc->stop_holdback.data, rc->stop_holdback.len);
        rc->stop_holdback.len = 0;
        if (rc->stop_holdback.data) rc->stop_holdback.data[0] = '\0';
    }
}

/* Callback fired by chonk_chat_stream_push() on engine thread. */
static void on_chat_event(chonk_chat_evt_type_t type, uint32_t tool_idx,
                          const char *tool_id, const char *tool_name,
                          const char *data, size_t len, void *user) {
    srv_req_ctx_t *rc = (srv_req_ctx_t *)user;
    if (rc->stop_seq_matched) return;
    if (type == CHONK_EVT_TEXT) {
        srv_stop_text(rc, data, len);
        return;
    }

    /* Keep a parallel accumulator for terminal validation in both modes. */
    if (type == CHONK_EVT_TOOL_START) {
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
    if (!rc->stream) {
        if (type == CHONK_EVT_THINKING) (void)sbuf_append(&rc->acc_thinking, data, len);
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

static bool on_sched_mtp_allow(uint64_t req_id, void *user) {
    (void)req_id;
    const srv_req_ctx_t *rc = (const srv_req_ctx_t *)user;
    if (rc->grammar) return false;
    if (rc->force_close_think) return false;
    if (rc->thinking_enabled && rc->thinking_budget > 0u) {
        /* Keep CHONK_MTP_MAX_K + 1 headroom before thinking_budget so a single
         * MTP round can never overshoot the budget; once thinking closes, MTP
         * runs at full speed for the entire answer and tool calls. */
        bool think_active_or_pending =
            (rc->chat.state == CHONK_PSTATE_THINK) ||
            (rc->thinking_tokens_used == 0u && rc->completion_tokens == 0u);
        if (think_active_or_pending &&
            rc->thinking_tokens_used + 5u >= rc->thinking_budget) {
            return false;
        }
    }
    return true;
}

/* ------------------------------------------------------------------ */
/* Scheduler Token Callback (runs on engine thread)                    */
/* ------------------------------------------------------------------ */

static json_object *srv_parse_tool_args(const srv_tool_accum_t *tool) {
    if (!tool->args.data || tool->args.len == 0 || tool->args.len > INT_MAX) return NULL;
    json_tokener *tok = json_tokener_new();
    if (!tok) return NULL;
    json_object *obj = json_tokener_parse_ex(tok, tool->args.data, (int)tool->args.len);
    enum json_tokener_error err = json_tokener_get_error(tok);
    size_t end = json_tokener_get_parse_end(tok);
    while (end < tool->args.len && isspace((unsigned char)tool->args.data[end])) end++;
    bool valid = (err == json_tokener_success && obj != NULL && end == tool->args.len);
    json_tokener_free(tok);
    if (!valid) {
        if (obj) json_object_put(obj);
        return NULL;
    }
    return obj;
}

static const char *srv_finish_log_name(chonk_finish_reason_t reason) {
    switch (reason) {
        case CHONK_FINISH_LENGTH: return "length";
        case CHONK_FINISH_STOP: return "stop";
        case CHONK_FINISH_CANCELLED: return "cancelled";
        case CHONK_FINISH_ERROR: return "error";
        default: return "stop";
    }
}

static void srv_log_dropped_tool(srv_req_ctx_t *rc, chonk_finish_reason_t reason) {
    fprintf(stderr,
            "[server] request %llu slot %d: dropped truncated tool call (finish=%s gen=%u)\n",
            (unsigned long long)rc->req_id, rc->slot_id, srv_finish_log_name(reason),
            (unsigned int)rc->completion_tokens);
    fflush(stderr);
}

/* Validate at the terminal callback. Non-streaming callers compact the array;
 * streaming callers only need the valid count for the terminal finish reason. */
static uint32_t srv_prepare_tools(srv_req_ctx_t *rc, chonk_finish_reason_t reason,
                                  bool compact) {
    uint32_t n = rc->acc_n_tools;
    if (n == 0) {
        if (rc->chat.has_tool_calls &&
            (rc->chat.state == CHONK_PSTATE_TOOL_NAME || rc->chat.state == CHONK_PSTATE_TOOL_ARGS)) {
            srv_log_dropped_tool(rc, reason);
        }
        rc->valid_tools = 0;
        return 0;
    }
    bool *keep = (bool *)calloc(n, sizeof(*keep));
    if (!keep) {
        if (compact) {
            for (uint32_t i = 0; i < n; i++) sbuf_free(&rc->acc_tools[i].args);
            rc->acc_n_tools = 0;
        }
        rc->valid_tools = 0;
        return 0;
    }
    if (rc->chat.state == CHONK_PSTATE_TOOL_NAME && rc->chat.has_tool_calls) {
        srv_log_dropped_tool(rc, reason);
    }
    uint32_t valid = 0;
    for (uint32_t i = 0; i < n; i++) {
        json_object *args = srv_parse_tool_args(&rc->acc_tools[i]);
        bool cut_off = (rc->chat.state == CHONK_PSTATE_TOOL_ARGS && i + 1u == n &&
                        (reason == CHONK_FINISH_LENGTH || !args));
        if (args && !cut_off) {
            keep[i] = true;
            valid++;
            json_object_put(args);
        } else {
            if (args) json_object_put(args);
            srv_log_dropped_tool(rc, reason);
        }
    }
    if (compact) {
        uint32_t dst = 0;
        for (uint32_t i = 0; i < n; i++) {
            if (keep[i]) {
                if (dst != i) rc->acc_tools[dst] = rc->acc_tools[i];
                dst++;
            } else {
                sbuf_free(&rc->acc_tools[i].args);
            }
        }
        rc->acc_n_tools = dst;
    }
    free(keep);
    rc->valid_tools = valid;
    return valid;
}

static void req_ctx_free(srv_req_ctx_t *rc) {
    if (!rc) return;
    if (rc->grammar) chonk_grammar_free(rc->grammar);
    sbuf_free(&rc->acc_thinking);
    sbuf_free(&rc->acc_text);
    sbuf_free(&rc->stop_holdback);
    for (uint32_t i = 0; i < rc->acc_n_tools; i++) sbuf_free(&rc->acc_tools[i].args);
    free(rc->acc_tools);
    free(rc);
}

static void finish_non_streaming(srv_req_ctx_t *rc, chonk_finish_reason_t reason) {
    json_object *root = json_object_new_object();
    if (rc->api == API_OPENAI) {
        const char *fr = chonk_contract_openai_finish_reason(reason, rc->valid_tools > 0);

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
                                       json_object_new_string_len(rc->acc_tools[i].args.data,
                                                                  (int)rc->acc_tools[i].args.len));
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
        const char *sr = chonk_contract_anthropic_stop_reason(reason, rc->valid_tools > 0,
                                                               rc->stop_seq_matched);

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
            json_object *inp = srv_parse_tool_args(&rc->acc_tools[i]);
            if (!inp) {
                json_object_put(b);
                continue;
            }
            json_object_object_add(b, "input", inp);
            json_object_array_add(content, b);
        }
        json_object_object_add(root, "content", content);
        json_object_object_add(root, "stop_reason", json_object_new_string(sr));
        json_object_object_add(root, "stop_sequence",
                               rc->stop_seq_matched
                                   ? json_object_new_string_len(rc->matched_stop_seq,
                                                                (int)rc->matched_stop_len)
                                   : NULL);

        json_object *usage = json_object_new_object();
        json_object_object_add(usage, "input_tokens", json_object_new_int64((int64_t)rc->prompt_tokens));
        json_object_object_add(usage, "output_tokens", json_object_new_int64((int64_t)rc->completion_tokens));
        json_object_object_add(usage, "cache_read_input_tokens", json_object_new_int64((int64_t)rc->cache_read_tokens));
        json_object_object_add(root, "usage", usage);
    }

    const char *body = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
    send_http_json_gen(rc->srv, rc->conn_idx, rc->conn_gen, 200, "OK", body);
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

static void srv_note_slot(srv_req_ctx_t *rc) {
    chonk_sched_slot_info_t info[CHONK_MAX_SLOTS];
    uint32_t n = chonk_sched_get_slots(rc->srv->sched, info, CHONK_MAX_SLOTS);
    pthread_mutex_lock(&rc->srv->io_mu);
    for (uint32_t i = 0; i < n; i++) {
        if (info[i].busy && info[i].req_id == rc->req_id && info[i].req_id > 0) {
            rc->slot_id = (int)info[i].slot_id;
            rc->lane = info[i].lane;
            rc->srv->last_id_task[info[i].slot_id] = (int64_t)info[i].req_id;
        }
    }
    pthread_mutex_unlock(&rc->srv->io_mu);
}

static void srv_log_request(srv_req_ctx_t *rc, chonk_finish_reason_t reason) {
    uint64_t now = monotonic_ns();
    double ttft = 0.0;
    double tps = 0.0;
    if (rc->first_tok_ns > 0 && rc->first_tok_ns >= rc->submit_ns) {
        ttft = (double)(rc->first_tok_ns - rc->submit_ns) / 1000000.0;
    }
    uint64_t elapsed_start = rc->first_tok_ns ? rc->first_tok_ns : rc->submit_ns;
    if (elapsed_start > 0 && now > elapsed_start) {
        tps = (double)rc->completion_tokens * 1000000000.0 / (double)(now - elapsed_start);
    }
    const char *end = "stop";
    if (reason == CHONK_FINISH_ERROR) end = "error";
    else if (reason == CHONK_FINISH_LENGTH) end = "length";
    else if (reason == CHONK_FINISH_CANCELLED && !rc->stop_seq_matched) end = "cancelled";
    else if (rc->stop_seq_matched) end = "stop_sequence";
    else if (rc->valid_tools > 0) end = "tool_calls";

    time_t now_sec = time(NULL);
    struct tm tm_now;
    localtime_r(&now_sec, &tm_now);
    uint32_t new_tokens = rc->prompt_tokens > rc->cache_read_tokens
                              ? rc->prompt_tokens - rc->cache_read_tokens : 0u;
    const char *cache_src = "miss";
    if (rc->cache_source == CHONK_CACHE_L1_RAM) cache_src = "l1";
    else if (rc->cache_source == CHONK_CACHE_L2_SHELF) cache_src = "l2";
    fprintf(stderr,
            "[req %02d:%02d:%02d] #%llu api=%s lane=%s prompt=%u (cached=%u src=%s new=%u) gen=%u ttft=%.1fms tps=%.1f end=%s\n",
            tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec,
            (unsigned long long)rc->req_id,
            rc->api == API_OPENAI ? "openai" : "anthropic",
            rc->lane == CHONK_LANE_UTILITY ? "utility" : "main",
            rc->prompt_tokens, rc->cache_read_tokens, cache_src, new_tokens,
            rc->completion_tokens, ttft, tps, end);
    fflush(stderr);
}

static void on_sched_token(uint64_t req_id, int32_t tok_id, bool is_done,
                           chonk_finish_reason_t reason, uint32_t prompt_tokens,
                           uint32_t cache_read_tokens, chonk_cache_source_t cache_source,
                           void *user) {
    srv_req_ctx_t *rc = (srv_req_ctx_t *)user;
    rc->prompt_tokens = prompt_tokens;
    rc->cache_read_tokens = cache_read_tokens;
    rc->cache_source = cache_source;
    if (tok_id >= 0) srv_note_slot(rc);

    if (tok_id >= 0 && tok_id != rc->srv->eos_id) {
        if (rc->first_tok_ns == 0) rc->first_tok_ns = monotonic_ns();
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
        chonk_finish_reason_t final_reason = reason;
        if (reason == CHONK_FINISH_CANCELLED && rc->stop_seq_matched) {
            final_reason = CHONK_FINISH_STOP;
        }
        if (final_reason == CHONK_FINISH_ERROR) {
            (void)srv_prepare_tools(rc, final_reason, !rc->stream);
            finish_with_error(rc);
        } else {
            char tail[16];
            size_t tlen = chonk_tok_utf8_stream_flush(&rc->utf8, tail, sizeof(tail));
            if (tlen > 0) chonk_chat_stream_push(&rc->chat, tail, tlen);
            chonk_chat_stream_flush(&rc->chat);
            if (final_reason == CHONK_FINISH_CANCELLED && rc->stop_seq_matched) {
                final_reason = CHONK_FINISH_STOP;
            }
            (void)srv_prepare_tools(rc, final_reason, !rc->stream);
            if (final_reason != CHONK_FINISH_CANCELLED) srv_flush_stop_holdback(rc);

            if (final_reason != CHONK_FINISH_CANCELLED) {
                if (!rc->stream) {
                    finish_non_streaming(rc, final_reason);
                } else if (rc->api == API_OPENAI) {
                    const char *fr = chonk_contract_openai_finish_reason(final_reason, rc->valid_tools > 0);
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
                    const char *sr = chonk_contract_anthropic_stop_reason(final_reason, rc->valid_tools > 0,
                                                                           rc->stop_seq_matched);

                    json_object *md = json_object_new_object();
                    json_object_object_add(md, "type", json_object_new_string("message_delta"));
                    json_object *d = json_object_new_object();
                    json_object_object_add(d, "stop_reason", json_object_new_string(sr));
                    json_object_object_add(d, "stop_sequence",
                                           rc->stop_seq_matched
                                               ? json_object_new_string_len(rc->matched_stop_seq,
                                                                            (int)rc->matched_stop_len)
                                               : NULL);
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

        srv_log_request(rc, final_reason);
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

static void srv_image_inputs_free(srv_image_input_t *images, uint32_t n) {
    if (!images) return;
    for (uint32_t i = 0; i < n; i++) {
        free(images[i].data);
        free(images[i].sentinel);
    }
    free(images);
}

static bool srv_image_role(const char *role) {
    return role && (strcmp(role, "user") == 0 || strcmp(role, "tool") == 0);
}

static bool srv_image_part_type(api_kind_t api, const char *type) {
    return type && ((api == API_OPENAI && strcmp(type, "image_url") == 0) ||
                    (api == API_ANTHROPIC && strcmp(type, "image") == 0));
}

/* Validate policy and copy only the raw source on the I/O thread. Decoding and
 * ViT execution happen later on the engine thread. */
static int srv_collect_image_inputs(chonk_server_t *srv, api_kind_t api,
                                    json_object *req_obj,
                                    srv_image_input_t **out_images, uint32_t *out_n,
                                    char *err_msg, size_t err_cap) {
    *out_images = NULL;
    *out_n = 0;
    json_object *msgs = NULL;
    if (!json_object_object_get_ex(req_obj, "messages", &msgs) ||
        !json_object_is_type(msgs, json_type_array)) return 0;

    srv_image_input_t *list = NULL;
    uint32_t count = 0;
    size_t n_msg = json_object_array_length(msgs);
    for (size_t i = 0; i < n_msg; i++) {
        json_object *m = json_object_array_get_idx(msgs, i);
        json_object *role_obj = NULL, *content = NULL;
        if (!json_object_object_get_ex(m, "role", &role_obj) ||
            !json_object_is_type(role_obj, json_type_string)) continue;
        if (!srv_image_role(json_object_get_string(role_obj))) continue;
        if (!json_object_object_get_ex(m, "content", &content) ||
            !json_object_is_type(content, json_type_array)) continue;
        size_t n_parts = json_object_array_length(content);
        for (size_t j = 0; j < n_parts; j++) {
            json_object *p = json_object_array_get_idx(content, j);
            json_object *type_obj = NULL;
            if (!json_object_object_get_ex(p, "type", &type_obj) ||
                !json_object_is_type(type_obj, json_type_string)) continue;
            const char *type = json_object_get_string(type_obj);
            if (!srv_image_part_type(api, type)) continue;

            const char *source = NULL;
            if (api == API_OPENAI) {
                json_object *iu = NULL, *url = NULL;
                if (!json_object_object_get_ex(p, "image_url", &iu) ||
                    !json_object_object_get_ex(iu, "url", &url) ||
                    !json_object_is_type(url, json_type_string)) {
                    snprintf(err_msg, err_cap, "missing image_url.url");
                    goto fail;
                }
                source = json_object_get_string(url);
                if (!chonk_vision_uri_allowed(srv->vision, source)) {
                    snprintf(err_msg, err_cap, "image_url URI scheme rejected by policy");
                    goto fail;
                }
            } else {
                json_object *src = NULL, *st = NULL, *data = NULL;
                if (!json_object_object_get_ex(p, "source", &src) ||
                    !json_object_object_get_ex(src, "type", &st) ||
                    !json_object_is_type(st, json_type_string)) {
                    snprintf(err_msg, err_cap, "missing image.source");
                    goto fail;
                }
                if (strcmp(json_object_get_string(st), "base64") != 0 ||
                    !json_object_object_get_ex(src, "data", &data) ||
                    !json_object_is_type(data, json_type_string)) {
                    snprintf(err_msg, err_cap, "only base64 image source is permitted");
                    goto fail;
                }
                source = json_object_get_string(data);
            }

            srv_image_input_t *nl = (srv_image_input_t *)realloc(
                list, (size_t)(count + 1u) * sizeof(*nl));
            if (!nl) { snprintf(err_msg, err_cap, "oom"); goto fail; }
            list = nl;
            memset(&list[count], 0, sizeof(list[count]));
            count++;
            list[count - 1u].data = strdup(source ? source : "");
            if (!list[count - 1u].data) { snprintf(err_msg, err_cap, "oom"); goto fail; }
            list[count - 1u].src_len = strlen(list[count - 1u].data);
            srv_hash128(list[count - 1u].data, list[count - 1u].src_len,
                        &list[count - 1u].hash1, &list[count - 1u].hash2);
        }
    }
    *out_images = list;
    *out_n = count;
    return 0;

fail:
    srv_image_inputs_free(list, count);
    return -1;
}

static void srv_publish_vision_state(chonk_server_t *srv) {
    pthread_mutex_lock(&srv->vision_mu);
    srv->vision_loaded = chonk_vision_is_loaded(srv->vision);
    srv->vision_gpu_bytes = chonk_vision_gpu_bytes(srv->vision);
    pthread_mutex_unlock(&srv->vision_mu);
}

static int srv_encode_image_inputs(chonk_server_t *srv, api_kind_t api,
                                   const srv_image_input_t *inputs, uint32_t n_inputs,
                                   encoded_img_t **out_imgs, uint32_t *out_n,
                                   char *err_msg, size_t err_cap) {
    *out_imgs = NULL;
    *out_n = 0;
    encoded_img_t *list = NULL;
    uint32_t count = 0;
    uint8_t *raw = NULL;
    size_t raw_len = 0;
    float *pending_embds = NULL;
    for (uint32_t i = 0; i < n_inputs; i++) {
        const srv_image_input_t *in = &inputs[i];
        float *embds = NULL;
        uint32_t ntok = 0, dim = 0;
        bool cached = srv_img_cache_lookup(srv, in->hash1, in->hash2,
                                           in->src_len, &embds, &ntok, &dim);
        pending_embds = embds;
        if (!cached) {
            raw = NULL;
            raw_len = 0;
            if (api == API_ANTHROPIC || srv->mock_engine) {
                const char *b64 = in->data;
                if (api == API_OPENAI) {
                    if (strncasecmp(b64, "data:image/", 11) == 0) {
                        const char *comma = strchr(b64, ',');
                        if (!comma) { snprintf(err_msg, err_cap, "invalid image data URI"); goto fail; }
                        b64 = comma + 1;
                    } else {
                        b64 = NULL; /* remote URLs are not fetched by the mock backend */
                    }
                }
                if (b64 && chonk_vision_decode_base64(b64, strlen(b64), &raw, &raw_len) != 0) {
                    snprintf(err_msg, err_cap, "invalid base64 image data");
                    goto fail;
                }
            }
            if (srv->mock_engine) {
                ntok = 4;
                dim = 16;
                embds = (float *)calloc((size_t)ntok * dim, sizeof(float));
                if (!embds) { snprintf(err_msg, err_cap, "oom"); goto fail; }
            } else if (api == API_ANTHROPIC) {
                if (chonk_vision_encode_bytes(srv->vision, raw, raw_len,
                                              &embds, &ntok, &dim) != 0) {
                    snprintf(err_msg, err_cap, "vision encoding failed (check --mmproj and image data)");
                    goto fail;
                }
            } else if (chonk_vision_encode_uri(srv->vision, in->data,
                                               &embds, &ntok, &dim) != 0) {
                snprintf(err_msg, err_cap, "vision encoding failed (check --mmproj and image data)");
                goto fail;
            }
            free(raw);
            raw = NULL;
            srv_img_cache_store(srv, in->hash1, in->hash2, in->src_len,
                                embds, ntok, dim);
        }
        srv->last_vision_use_ns = monotonic_ns();
        encoded_img_t *nl = (encoded_img_t *)realloc(
            list, (size_t)(count + 1u) * sizeof(*nl));
        if (!nl) { snprintf(err_msg, err_cap, "oom"); goto fail; }
        list = nl;
        list[count].embds = embds;
        list[count].n_tokens = ntok;
        list[count].dim = dim;
        list[count].hash1 = in->hash1;
        list[count].hash2 = in->hash2;
        count++;
        pending_embds = NULL;
    }
    if (!srv->mock_engine) srv_publish_vision_state(srv);
    *out_imgs = list;
    *out_n = count;
    return 0;

fail:
    free(pending_embds);
    free(raw);
    for (uint32_t k = 0; k < count; k++) free(list[k].embds);
    free(list);
    return -1;
}

static json_object *srv_json_copy(json_object *obj) {
    const char *s = json_object_to_json_string_ext(obj, JSON_C_TO_STRING_PLAIN);
    return s ? json_tokener_parse(s) : NULL;
}

static const char *srv_json_str(json_object *obj, const char *key) {
    json_object *v = NULL;
    if (!obj || !json_object_object_get_ex(obj, key, &v) ||
        !json_object_is_type(v, json_type_string)) return NULL;
    return json_object_get_string(v);
}

static void srv_mark_image_sentinels(json_object *req_obj, api_kind_t api,
                                     srv_image_input_t *images, uint32_t n_images,
                                     uint64_t generation) {
    json_object *msgs = NULL;
    if (!json_object_object_get_ex(req_obj, "messages", &msgs) ||
        !json_object_is_type(msgs, json_type_array)) return;
    uint32_t image_idx = 0;
    size_t n_msg = json_object_array_length(msgs);
    for (size_t i = 0; i < n_msg && image_idx < n_images; i++) {
        json_object *m = json_object_array_get_idx(msgs, i);
        const char *role = srv_json_str(m, "role");
        json_object *content = NULL;
        if (!srv_image_role(role) ||
            !json_object_object_get_ex(m, "content", &content) ||
            !json_object_is_type(content, json_type_array)) continue;
        size_t n_parts = json_object_array_length(content);
        for (size_t j = 0; j < n_parts && image_idx < n_images; j++) {
            json_object *p = json_object_array_get_idx(content, j);
            const char *type = srv_json_str(p, "type");
            if (!srv_image_part_type(api, type)) continue;
            char sentinel[96];
            snprintf(sentinel, sizeof(sentinel),
                     "\x1f" "CHONK_IMG_SLOT_%llu_%u" "\x1e",
                     (unsigned long long)generation, image_idx);
            free(images[image_idx].sentinel);
            images[image_idx].sentinel = strdup(sentinel);
            json_object_object_add(p, "type", json_object_new_string("media_marker"));
            json_object_object_add(p, "text", json_object_new_string(sentinel));
            image_idx++;
        }
    }
}

static size_t srv_count_occurrences(const char *haystack, const char *needle) {
    size_t n = 0, len = strlen(needle);
    if (!len) return 0;
    const char *p = haystack;
    while ((p = strstr(p, needle)) != NULL) {
        n++;
        p += len;
    }
    return n;
}

/* Normalize an Anthropic request for the sentinel renderer. This is the same
 * conversion as chonk_chat_render_anthropic(), but preserves media_marker
 * blocks so real images can carry unique, out-of-band sentinels. */
static int srv_anthropic_render_sentinel(json_object *req_obj,
                                         char **out_prompt, size_t *out_len,
                                         bool *out_thinking_enabled,
                                         uint32_t *out_thinking_budget) {
    json_object *oai_msgs = json_object_new_array();
    json_object *oai_tools = NULL;
    sbuf_t think_sb = {0};
    if (!oai_msgs) return -1;

    json_object *sys = NULL;
    if (json_object_object_get_ex(req_obj, "system", &sys) && sys &&
        !json_object_is_type(sys, json_type_null)) {
        json_object *sm = json_object_new_object();
        if (json_object_is_type(sys, json_type_string)) {
            json_object_object_add(sm, "role", json_object_new_string("system"));
            json_object_object_add(sm, "content", json_object_get(sys));
        } else if (json_object_is_type(sys, json_type_array)) {
            sbuf_t sb = {0};
            size_t n = json_object_array_length(sys);
            for (size_t i = 0; i < n; i++) {
                const char *tx = srv_json_str(json_object_array_get_idx(sys, i), "text");
                if (tx && tx[0]) {
                    if (sb.len > 0) sbuf_append_str(&sb, "\n\n");
                    sbuf_append_str(&sb, tx);
                }
            }
            json_object_object_add(sm, "role", json_object_new_string("system"));
            json_object_object_add(sm, "content",
                                   json_object_new_string(sb.data ? sb.data : ""));
            free(sb.data);
        }
        json_object_array_add(oai_msgs, sm);
    }

    json_object *tools = NULL;
    if (json_object_object_get_ex(req_obj, "tools", &tools) && tools &&
        json_object_is_type(tools, json_type_array) && json_object_array_length(tools) > 0) {
        oai_tools = json_object_new_array();
        size_t n = json_object_array_length(tools);
        for (size_t i = 0; i < n; i++) {
            json_object *tool = json_object_array_get_idx(tools, i);
            const char *name = srv_json_str(tool, "name");
            const char *desc = srv_json_str(tool, "description");
            json_object *schema = NULL;
            (void)json_object_object_get_ex(tool, "input_schema", &schema);
            json_object *fn = json_object_new_object();
            json_object_object_add(fn, "name", json_object_new_string(name ? name : ""));
            json_object_object_add(fn, "description", json_object_new_string(desc ? desc : ""));
            json_object_object_add(fn, "parameters", schema ? json_object_get(schema) : json_object_new_object());
            json_object *tc = json_object_new_object();
            json_object_object_add(tc, "type", json_object_new_string("function"));
            json_object_object_add(tc, "function", fn);
            json_object_array_add(oai_tools, tc);
        }
    }

    json_object *amsgs = NULL;
    if (!json_object_object_get_ex(req_obj, "messages", &amsgs) ||
        !json_object_is_type(amsgs, json_type_array)) goto fail;
    size_t n_msg = json_object_array_length(amsgs);
    for (size_t i = 0; i < n_msg; i++) {
        json_object *am = json_object_array_get_idx(amsgs, i);
        const char *role = srv_json_str(am, "role");
        json_object *c = NULL;
        (void)json_object_object_get_ex(am, "content", &c);
        if (!role) continue;
        if (!c || json_object_is_type(c, json_type_string)) {
            json_object *om = json_object_new_object();
            json_object_object_add(om, "role", json_object_new_string(role));
            json_object_object_add(om, "content", c ? json_object_get(c) : json_object_new_string(""));
            json_object_array_add(oai_msgs, om);
            continue;
        }
        if (!json_object_is_type(c, json_type_array)) continue;

        json_object *parts = json_object_new_array();
        json_object *tcalls = NULL;
        think_sb.len = 0;
        if (think_sb.data) think_sb.data[0] = '\0';
        size_t nb = json_object_array_length(c);
        for (size_t bi = 0; bi < nb; bi++) {
            json_object *blk = json_object_array_get_idx(c, bi);
            const char *bt = srv_json_str(blk, "type");
            if (!bt) continue;
            if (strcmp(bt, "text") == 0) {
                json_object_array_add(parts, json_object_get(blk));
            } else if (strcmp(bt, "image") == 0 || strcmp(bt, "media_marker") == 0) {
                if (strcmp(bt, "media_marker") == 0) {
                    json_object_array_add(parts, json_object_get(blk));
                } else {
                    json_object *im = json_object_new_object();
                    json_object_object_add(im, "type", json_object_new_string("image"));
                    json_object_array_add(parts, im);
                }
            } else if (strcmp(bt, "thinking") == 0) {
                const char *th = srv_json_str(blk, "thinking");
                if (th && th[0]) sbuf_append_str(&think_sb, th);
            } else if (strcmp(bt, "tool_use") == 0) {
                if (!tcalls) tcalls = json_object_new_array();
                json_object *tc = json_object_new_object();
                const char *tid = srv_json_str(blk, "id");
                const char *tname = srv_json_str(blk, "name");
                json_object *input = NULL;
                (void)json_object_object_get_ex(blk, "input", &input);
                json_object_object_add(tc, "id", json_object_new_string(tid ? tid : ""));
                json_object_object_add(tc, "type", json_object_new_string("function"));
                json_object *fn = json_object_new_object();
                json_object_object_add(fn, "name", json_object_new_string(tname ? tname : ""));
                json_object_object_add(fn, "description", json_object_new_string(""));
                json_object *parameters = input ? json_object_get(input) : json_object_new_object();
                json_object_object_add(fn, "parameters", parameters);
                const char *args = json_object_to_json_string_ext(parameters, JSON_C_TO_STRING_PLAIN);
                json_object_object_add(fn, "arguments", json_object_new_string(args ? args : "{}"));
                json_object_object_add(tc, "function", fn);
                json_object_array_add(tcalls, tc);
            } else if (strcmp(bt, "tool_result") == 0) {
                json_object *tm = json_object_new_object();
                const char *tuid = srv_json_str(blk, "tool_use_id");
                json_object *trc = NULL;
                (void)json_object_object_get_ex(blk, "content", &trc);
                json_object_object_add(tm, "role", json_object_new_string("tool"));
                json_object_object_add(tm, "tool_call_id", json_object_new_string(tuid ? tuid : ""));
                if (trc && json_object_is_type(trc, json_type_string)) {
                    json_object_object_add(tm, "content", json_object_get(trc));
                } else if (trc && json_object_is_type(trc, json_type_array)) {
                    sbuf_t rs = {0};
                    size_t rn = json_object_array_length(trc);
                    for (size_t ri = 0; ri < rn; ri++) {
                        const char *tx = srv_json_str(json_object_array_get_idx(trc, ri), "text");
                        if (tx) sbuf_append_str(&rs, tx);
                    }
                    json_object_object_add(tm, "content", json_object_new_string(rs.data ? rs.data : ""));
                    free(rs.data);
                } else {
                    json_object_object_add(tm, "content", json_object_new_string(""));
                }
                json_object_array_add(oai_msgs, tm);
            }
        }
        if (json_object_array_length(parts) > 0 || tcalls || think_sb.len > 0) {
            json_object *om = json_object_new_object();
            json_object_object_add(om, "role", json_object_new_string(role));
            if (json_object_array_length(parts) > 0) {
                json_object_object_add(om, "content", parts);
            } else {
                json_object_put(parts);
                json_object_object_add(om, "content", NULL);
            }
            if (think_sb.len > 0) {
                json_object_object_add(om, "reasoning_content", json_object_new_string(think_sb.data));
            }
            if (tcalls) json_object_object_add(om, "tool_calls", tcalls);
            json_object_array_add(oai_msgs, om);
        } else {
            json_object_put(parts);
        }
        free(think_sb.data);
        think_sb.data = NULL;
        think_sb.len = think_sb.cap = 0;
    }

    bool think_on = true;
    uint32_t budget = 0;
    const char *effort = "high";
    chonk_chat_resolve_anthropic_thinking(req_obj, &effort, &think_on, &budget);
    chonk_chat_render_opts_t ropts = {
        .reasoning_effort = effort,
        .json_schema = NULL,
        .add_bos = false,
    };
    int rc = chonk_chat_render_openai(oai_msgs, oai_tools, &ropts,
                                      out_prompt, out_len);
    json_object_put(oai_msgs);
    if (oai_tools) json_object_put(oai_tools);
    free(think_sb.data);
    if (out_thinking_enabled) *out_thinking_enabled = think_on;
    if (out_thinking_budget) *out_thinking_budget = budget;
    return rc;

fail:
    json_object_put(oai_msgs);
    if (oai_tools) json_object_put(oai_tools);
    free(think_sb.data);
    return -1;
}

static int srv_render_with_sentinels(chonk_server_t *srv, api_kind_t api,
                                     json_object *req_obj,
                                     srv_image_input_t *images, uint32_t n_images,
                                     const chonk_chat_render_opts_t *ro,
                                     char **out_prompt, size_t *out_len,
                                     bool *thinking_enabled, uint32_t *thinking_budget) {
    *out_prompt = NULL;
    *out_len = 0;
    for (uint32_t attempt = 0; attempt < 8; attempt++) {
        uint64_t generation = ++srv->next_sentinel;
        json_object *copy = srv_json_copy(req_obj);
        if (!copy) return -1;
        srv_mark_image_sentinels(copy, api, images, n_images, generation);
        int rc;
        if (api == API_OPENAI) {
            json_object *msgs = NULL, *tools = NULL;
            if (!json_object_object_get_ex(copy, "messages", &msgs) ||
                !json_object_is_type(msgs, json_type_array)) {
                json_object_put(copy);
                return -1;
            }
            (void)json_object_object_get_ex(copy, "tools", &tools);
            rc = chonk_chat_render_openai(msgs, tools, ro, out_prompt, out_len);
        } else {
            rc = srv_anthropic_render_sentinel(copy, out_prompt, out_len,
                                               thinking_enabled, thinking_budget);
        }
        json_object_put(copy);
        if (rc != 0) { free(*out_prompt); *out_prompt = NULL; return -1; }
        bool unique = true;
        for (uint32_t i = 0; i < n_images; i++) {
            if (!images[i].sentinel || srv_count_occurrences(*out_prompt, images[i].sentinel) != 1) {
                unique = false;
                break;
            }
        }
        if (unique) return 0;
        free(*out_prompt);
        *out_prompt = NULL;
        *out_len = 0;
    }
    return -1;
}

static int extract_and_encode_images_legacy(chonk_server_t *srv, api_kind_t api,
                                     json_object *req_obj,
                                     encoded_img_t **out_imgs, uint32_t *out_n,
                                     char *err_msg, size_t err_cap) __attribute__((unused));

static int extract_and_encode_images_legacy(chonk_server_t *srv, api_kind_t api,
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
                        srv->last_vision_use_ns = monotonic_ns();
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
                        srv->last_vision_use_ns = monotonic_ns();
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

typedef struct {
    int32_t *ids;
    size_t   n;
    size_t   cap;
} srv_token_vec_t;

static bool srv_token_vec_reserve(srv_token_vec_t *v, size_t extra) {
    if (extra > SIZE_MAX - v->n) return false;
    size_t need = v->n + extra;
    if (need <= v->cap) return true;
    size_t cap = v->cap ? v->cap : 64u;
    while (cap < need) {
        if (cap > SIZE_MAX / 2u) { cap = need; break; }
        cap *= 2u;
    }
    if (cap > SIZE_MAX / sizeof(*v->ids)) return false;
    int32_t *ids = (int32_t *)realloc(v->ids, cap * sizeof(*ids));
    if (!ids) return false;
    v->ids = ids;
    v->cap = cap;
    return true;
}

static bool srv_token_vec_push(srv_token_vec_t *v, int32_t id) {
    if (!srv_token_vec_reserve(v, 1u)) return false;
    v->ids[v->n++] = id;
    return true;
}

/* Tokenize a rendered text segment. Any image-start token produced from user
 * text is re-encoded as literal bytes; structural non-image special tokens are
 * left untouched. */
static int srv_tokenize_text_segment(chonk_server_t *srv, const char *text, size_t len,
                                     bool add_bos, srv_token_vec_t *out) {
    if (len > (SIZE_MAX - 64u)) return -1;
    size_t cap = len + 64u;
    int32_t *tmp = NULL;
    size_t n = 0;
    for (;;) {
        if (cap > SIZE_MAX / sizeof(*tmp)) return -1;
        tmp = (int32_t *)malloc(cap * sizeof(*tmp));
        if (!tmp) return -1;
        n = 0;
        int rc = chonk_tok_encode(srv->tok, text, len, add_bos, true,
                                  tmp, cap, &n);
        if (rc == 0) break;
        free(tmp);
        tmp = NULL;
        if (n <= cap) return -1;
        cap = n + 64u;
    }
    for (size_t i = 0; i < n; i++) {
        if (srv->img_tok_id >= 0 && tmp[i] == srv->img_tok_id) {
            /* parse_special=false is not sufficient by itself: a BPE vocabulary
             * may still contain the marker as a piece. Encode each literal byte
             * separately so no accidental image token can survive. */
            const char *marker = CHONK_TOK_IMG;
            size_t marker_len = strlen(marker);
            for (size_t b = 0; b < marker_len; b++) {
                int32_t literal[64];
                size_t literal_n = 0;
                char byte[2] = { marker[b], '\0' };
                if (chonk_tok_encode(srv->tok, byte, 1, false, false,
                                     literal, 64, &literal_n) != 0 || literal_n == 0) {
                    free(tmp);
                    return -1;
                }
                for (size_t j = 0; j < literal_n; j++) {
                    if (literal[j] == srv->img_tok_id || !srv_token_vec_push(out, literal[j])) {
                        free(tmp);
                        return -1;
                    }
                }
            }
            continue;
        }
        if (!srv_token_vec_push(out, tmp[i])) { free(tmp); return -1; }
    }
    free(tmp);
    return 0;
}

static int srv_tokenize_image_prompt(chonk_server_t *srv,
                                     const srv_pending_vision_t *job,
                                     const encoded_img_t *imgs,
                                     int32_t **out_ids, uint32_t *out_n,
                                     uint8_t **out_mask,
                                     chonk_sched_image_span_t **out_spans,
                                     uint32_t *out_n_spans) {
    *out_ids = NULL;
    *out_n = 0;
    *out_mask = NULL;
    *out_spans = NULL;
    *out_n_spans = 0;
    srv_token_vec_t vec = {0};
    chonk_sched_image_span_t *spans = (chonk_sched_image_span_t *)calloc(
        job->n_images ? job->n_images : 1u, sizeof(*spans));
    bool *used = (bool *)calloc(job->n_images ? job->n_images : 1u, sizeof(*used));
    if (!spans || !used) { free(spans); free(used); return -1; }

    const char *cursor = job->prompt_str;
    bool first_segment = true;
    uint32_t emitted = 0;
    while (emitted < job->n_images) {
        const char *best = NULL;
        uint32_t best_idx = 0;
        for (uint32_t i = 0; i < job->n_images; i++) {
            if (used[i] || !job->images[i].sentinel) continue;
            const char *p = strstr(cursor, job->images[i].sentinel);
            if (p && (!best || p < best)) { best = p; best_idx = i; }
        }
        if (!best) goto fail;
        if (srv_tokenize_text_segment(srv, cursor, (size_t)(best - cursor),
                                      first_segment, &vec) != 0) goto fail;
        first_segment = false;
        if (vec.n > UINT32_MAX) goto fail;
        uint32_t pos = (uint32_t)vec.n;
        const encoded_img_t *im = &imgs[best_idx];
        spans[emitted].pos = pos;
        spans[emitted].n_tokens = im->n_tokens;
        spans[emitted].dim = im->dim;
        spans[emitted].embds = im->embds;
        emitted++;
        for (uint32_t t = 0; t < im->n_tokens; t++) {
            uint64_t mix = im->hash1 ^ (im->hash2 >> 17) ^
                           ((uint64_t)t * 0x9E3779B97F4A7C15ULL);
            int32_t synth_id = (int32_t)(0x80000000u | (uint32_t)(mix & 0x7FFFFFFFu));
            if (synth_id == 0) synth_id = -1;
            if (!srv_token_vec_push(&vec, synth_id)) goto fail;
        }
        if (srv->img_end_id >= 0 && !srv_token_vec_push(&vec, srv->img_end_id)) goto fail;
        used[best_idx] = true;
        cursor = best + strlen(job->images[best_idx].sentinel);
    }
    if (srv_tokenize_text_segment(srv, cursor, strlen(cursor), first_segment, &vec) != 0 ||
        vec.n == 0 || vec.n > UINT32_MAX) goto fail;

    /*
     * IMPORTANT — keep *out_mask = NULL here (do NOT populate has_image_mask):
     * Every image token above is already encoded as a deterministic 128-bit
     * content-hashed negative synthetic token ID (real vocab IDs are >= 0),
     * so two different images can never collide in the L1 CoW prefix tree or
     * L2 SSD shelf, while identical screenshots across turns match cleanly.
     *
     * Passing a non-NULL has_image_mask tells chonk_scheduler to treat image
     * positions as opaque/colliding placeholders:
     *   - L1 chonk_prefix_match() stops strictly before the first image page,
     *   - L2 chonk_shelf_peek()/get_stream() is skipped entirely (!r->has_image_mask),
     *   - save_slot_checkpoint() refuses to save any checkpoint past the image.
     * Regression note (Wave 2a / 3b1f022): populating *out_mask broke L1/L2
     * caching for every multi-turn session that had ever contained an image.
     */
    free(used);
    *out_ids = vec.ids;
    *out_n = (uint32_t)vec.n;
    *out_mask = NULL;
    *out_spans = spans;
    *out_n_spans = emitted;
    return 0;

fail:
    free(vec.ids);
    free(spans);
    free(used);
    return -1;
}

static void srv_pending_vision_free(srv_pending_vision_t *job, bool free_rc) {
    if (!job) return;
    if (free_rc) req_ctx_free(job->rc);
    free(job->prompt_str);
    srv_image_inputs_free(job->images, job->n_images);
    free(job);
}

static bool srv_pending_vision_live(chonk_server_t *srv, const srv_req_ctx_t *rc) {
    pthread_mutex_lock(&srv->io_mu);
    const srv_conn_t *c = &srv->conns[rc->conn_idx];
    bool live = c->active && c->gen == rc->conn_gen && c->req_ctx == rc;
    pthread_mutex_unlock(&srv->io_mu);
    return live;
}

static void srv_pending_vision_clear_connection(chonk_server_t *srv,
                                                const srv_req_ctx_t *rc) {
    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[rc->conn_idx];
    if (c->active && c->gen == rc->conn_gen && c->req_ctx == rc) {
        c->req_ctx = NULL;
        c->req_id = 0;
        c->sse_headers_pending = false;
        c->vision_pending = false;
        c->is_sse = false;
    }
    pthread_mutex_unlock(&srv->io_mu);
}

static void srv_pending_vision_fail(srv_pending_vision_t *job, int status,
                                    const char *reason, const char *type,
                                    const char *code, const char *msg) {
    chonk_server_t *srv = job->rc->srv;
    int idx = job->rc->conn_idx;
    uint64_t gen = job->rc->conn_gen;
    api_kind_t api = job->rc->api;
    srv_pending_vision_clear_connection(srv, job->rc);
    send_api_error_gen(srv, idx, gen, api, status, reason, type, code, msg);
    srv_pending_vision_free(job, true);
}

static void srv_pending_vision_context_fail(srv_pending_vision_t *job,
                                             uint32_t n_final, uint32_t lane_max) {
    chonk_server_t *srv = job->rc->srv;
    int idx = job->rc->conn_idx;
    uint64_t gen = job->rc->conn_gen;
    api_kind_t api = job->rc->api;
    char body[512];
    size_t n = (api == API_ANTHROPIC)
        ? chonk_contract_format_anthropic_ctx_error(body, sizeof(body), n_final, lane_max)
        : chonk_contract_format_openai_ctx_error(body, sizeof(body), n_final, lane_max);
    srv_pending_vision_clear_connection(srv, job->rc);
    if (n > 0) send_http_json_gen(srv, idx, gen, 400, "Bad Request", body);
    srv_pending_vision_free(job, true);
}

static void srv_abort_pending_visions(chonk_server_t *srv) {
    for (;;) {
        pthread_mutex_lock(&srv->vision_mu);
        srv_pending_vision_t *job = srv->vision_head;
        if (job) {
            srv->vision_head = job->next;
            if (!srv->vision_head) srv->vision_tail = NULL;
        }
        pthread_mutex_unlock(&srv->vision_mu);
        if (!job) break;
        srv_pending_vision_clear_connection(srv, job->rc);
        srv_pending_vision_free(job, true);
    }
}

static void srv_process_pending_visions(chonk_server_t *srv) {
    for (;;) {
        pthread_mutex_lock(&srv->vision_mu);
        srv_pending_vision_t *job = srv->vision_head;
        if (job) {
            srv->vision_head = job->next;
            if (!srv->vision_head) srv->vision_tail = NULL;
        }
        pthread_mutex_unlock(&srv->vision_mu);
        if (!job) break;
        if (!srv_pending_vision_live(srv, job->rc)) {
            srv_pending_vision_free(job, true);
            continue;
        }

        encoded_img_t *imgs = NULL;
        uint32_t n_imgs = 0;
        char err[256] = {0};
        if (srv_encode_image_inputs(srv, job->rc->api, job->images, job->n_images,
                                    &imgs, &n_imgs, err, sizeof(err)) != 0) {
            int status = strcmp(err, "oom") == 0 ? 500 : 400;
            srv_pending_vision_fail(job, status,
                                    status == 500 ? "Internal Server Error" : "Bad Request",
                                    status == 500 ? "server_error" : "invalid_request_error",
                                    status == 500 ? "out_of_memory" : "invalid_request_error",
                                    err);
            continue;
        }

        int32_t *final_ids = NULL;
        uint32_t n_final = 0;
        uint8_t *img_mask = NULL;
        chonk_sched_image_span_t *spans = NULL;
        uint32_t n_spans = 0;
        if (srv_tokenize_image_prompt(srv, job, imgs, &final_ids, &n_final,
                                      &img_mask, &spans, &n_spans) != 0) {
            for (uint32_t i = 0; i < n_imgs; i++) free(imgs[i].embds);
            free(imgs);
            srv_pending_vision_fail(job, 400, "Bad Request", "invalid_request_error",
                                    "invalid_request_error", "could not tokenize image prompt");
            continue;
        }
        if (n_final == 0 || n_final >= job->lane_max) {
            free(final_ids);
            free(img_mask);
            free(spans);
            for (uint32_t i = 0; i < n_imgs; i++) free(imgs[i].embds);
            free(imgs);
            srv_pending_vision_context_fail(job, n_final, job->lane_max);
            continue;
        }
        if (!srv_pending_vision_live(srv, job->rc)) {
            free(final_ids);
            free(img_mask);
            free(spans);
            for (uint32_t i = 0; i < n_imgs; i++) free(imgs[i].embds);
            free(imgs);
            srv_pending_vision_free(job, true);
            continue;
        }

        srv_req_ctx_t *rc = job->rc;
        chonk_sched_req_t sreq = {
            .req_id = rc->req_id,
            .prompt_tokens = final_ids,
            .n_prompt = n_final,
            .has_image_mask = img_mask,
            .image_spans = spans,
            .n_image_spans = n_spans,
            .max_tokens = job->max_tokens,
            .lane = job->lane,
            .sampler = job->sampler,
            .stop_tokens = {0},
            .n_stop_tokens = 0,
            .mask_fn = (rc->grammar || (rc->thinking_enabled && rc->thinking_budget > 0))
                           ? on_sched_mask : NULL,
            .mtp_allow_fn = on_sched_mtp_allow,
            .on_token = on_sched_token,
            .user = rc,
        };
        memcpy(sreq.stop_tokens, job->stop_tokens, sizeof(sreq.stop_tokens));
        sreq.n_stop_tokens = job->n_stop_tokens;

        /* Keep the connection locked through submit so a disconnect either
         * happens before submission (and is observed here) or cancels the
         * newly queued request through conn_close(). */
        pthread_mutex_lock(&srv->io_mu);
        srv_conn_t *c = &srv->conns[rc->conn_idx];
        bool live = c->active && c->gen == rc->conn_gen && c->req_ctx == rc;
        int sub_rc = live ? chonk_sched_submit(srv->sched, &sreq, NULL) : CHONK_SCHED_EINVAL;
        if (live && sub_rc == CHONK_SCHED_OK) c->vision_pending = false;
        pthread_mutex_unlock(&srv->io_mu);
        free(final_ids);
        free(img_mask);
        free(spans);
        for (uint32_t i = 0; i < n_imgs; i++) free(imgs[i].embds);
        free(imgs);
        if (!live) {
            srv_pending_vision_free(job, true);
            continue;
        }
        if (sub_rc != CHONK_SCHED_OK) {
            if (sub_rc == CHONK_SCHED_EBUSY) {
                srv_pending_vision_fail(job, 429, "Too Many Requests", "rate_limit_error",
                                        "rate_limit_error", "server queue saturated; retry shortly");
            } else if (sub_rc == CHONK_SCHED_EINVAL) {
                srv_pending_vision_fail(job, 400, "Bad Request", "invalid_request_error",
                                        "invalid_request_error", "prompt rejected (exceeds context limit or empty)");
            } else {
                srv_pending_vision_fail(job, 500, "Internal Server Error", "server_error",
                                        "out_of_memory", "out of memory");
            }
            continue;
        }
        /* The scheduler owns rc after a successful submit. */
        srv_pending_vision_free(job, false);
    }
}

static void srv_maybe_unload_vision(chonk_server_t *srv) {
    if (!srv->vision) return;
    pthread_mutex_lock(&srv->vision_mu);
    bool empty = srv->vision_head == NULL;
    bool loaded = srv->vision_loaded;
    uint64_t last = srv->last_vision_use_ns;
    pthread_mutex_unlock(&srv->vision_mu);
    if (!empty || !loaded) return;
    uint64_t now = monotonic_ns();
    if (last && now >= last && now - last >= (uint64_t)SRV_VISION_IDLE_UNLOAD_SEC * 1000000000ULL) {
        chonk_vision_unload(srv->vision);
        srv_publish_vision_state(srv);
        fprintf(stderr, "chonky-server: unloaded idle vision encoder (freed GPU RAM)\n");
        fflush(stderr);
    }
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

static bool header_value_has_token_ci(const char *value, const char *token) {
    size_t token_len = strlen(token);
    const char *p = value;
    while (*p) {
        while (*p == ' ' || *p == '\t' || *p == ',') p++;
        const char *end = p;
        while (*end && *end != ',') end++;
        const char *trim = end;
        while (trim > p && (trim[-1] == ' ' || trim[-1] == '\t')) trim--;
        if ((size_t)(trim - p) == token_len && strncasecmp(p, token, token_len) == 0) return true;
        p = *end ? end + 1 : end;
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
    pthread_mutex_lock(&srv->vision_mu);
    bool vision_loaded = srv->vision_loaded;
    size_t vision_gpu_bytes = srv->vision_gpu_bytes;
    pthread_mutex_unlock(&srv->vision_mu);
    json_object_object_add(root, "vision_loaded", json_object_new_boolean(vision_loaded));
    json_object_object_add(root, "vision_gpu_mib",
                           json_object_new_double((double)vision_gpu_bytes / (1024.0 * 1024.0)));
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
    int64_t last_id_task[CHONK_MAX_SLOTS];
    pthread_mutex_lock(&srv->io_mu);
    for (uint32_t i = 0; i < n; i++) {
        if (info[i].busy && info[i].req_id > 0) {
            srv->last_id_task[info[i].slot_id] = (int64_t)info[i].req_id;
        }
        last_id_task[i] = srv->last_id_task[info[i].slot_id];
    }
    pthread_mutex_unlock(&srv->io_mu);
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
        json_object_object_add(o, "req_id", json_object_new_int64(info[i].busy ? (int64_t)info[i].req_id : 0));
        json_object_object_add(o, "id_task", json_object_new_int64(info[i].busy ? (int64_t)info[i].req_id : last_id_task[i]));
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

static float srv_clamp_penalty(double value) {
    if (value > 2.0) value = 2.0;
    if (value < -2.0) value = -2.0;
    return (float)value;
}

static int srv_parse_generation_params(json_object *req_obj, api_kind_t api, bool mock_engine,
                                       uint32_t *out_max_tokens, chonk_sampler_params_t *out_sampler,
                                       char *err, size_t err_cap) {
    uint32_t max_tokens = api == API_ANTHROPIC ? 1024u : 512u;
    json_object *o = NULL, *max_completion = NULL, *max_tokens_obj = NULL;
    bool has_max_completion = json_object_object_get_ex(req_obj, "max_completion_tokens", &max_completion);
    bool has_max_tokens = json_object_object_get_ex(req_obj, "max_tokens", &max_tokens_obj);
    const uint32_t hard_max_tokens = 409600u;
    if (has_max_completion && max_completion && !json_object_is_type(max_completion, json_type_null)) {
        int64_t value = json_object_get_int64(max_completion);
        if (value > 0) max_tokens = value > (int64_t)hard_max_tokens ? hard_max_tokens : (uint32_t)value;
    } else if (has_max_tokens) {
        int64_t value = json_object_get_int64(max_tokens_obj);
        if (value > 0) max_tokens = value > (int64_t)hard_max_tokens ? hard_max_tokens : (uint32_t)value;
    }

    chonk_sampler_params_t sp = chonk_sampler_params_default();
    if (mock_engine) sp.temp = 0.0f;
    if (json_object_object_get_ex(req_obj, "temperature", &o) && o &&
        !json_object_is_type(o, json_type_null)) {
        double temperature = json_object_get_double(o);
        float as_float = (float)temperature;
        if (!isfinite(temperature) || !isfinite(as_float) || temperature < 0.0) {
            snprintf(err, err_cap, "temperature must be a finite non-negative number");
            return -1;
        }
        sp.temp = as_float;
    }
    if (json_object_object_get_ex(req_obj, "top_p", &o)) sp.top_p = (float)json_object_get_double(o);
    if (json_object_object_get_ex(req_obj, "top_k", &o)) sp.top_k = json_object_get_int(o);
    if (json_object_object_get_ex(req_obj, "min_p", &o)) sp.min_p = (float)json_object_get_double(o);
    if (json_object_object_get_ex(req_obj, "repeat_penalty", &o)) sp.repeat_penalty = (float)json_object_get_double(o);
    if (json_object_object_get_ex(req_obj, "frequency_penalty", &o)) {
        double value = json_object_get_double(o);
        if (!isfinite(value)) {
            snprintf(err, err_cap, "frequency_penalty must be finite");
            return -1;
        }
        sp.frequency_penalty = srv_clamp_penalty(value);
    }
    if (json_object_object_get_ex(req_obj, "presence_penalty", &o)) {
        double value = json_object_get_double(o);
        if (!isfinite(value)) {
            snprintf(err, err_cap, "presence_penalty must be finite");
            return -1;
        }
        sp.presence_penalty = srv_clamp_penalty(value);
    }
    if (json_object_object_get_ex(req_obj, "seed", &o)) {
        if (!o || json_object_is_type(o, json_type_null)) sp.seed = 0;
        else {
            int64_t seed = json_object_get_int64(o);
            sp.seed = seed < 0 ? 0u : (uint64_t)seed;
        }
    }
    *out_max_tokens = max_tokens;
    *out_sampler = sp;
    return 0;
}

static void srv_parse_stop_sequences(json_object *req_obj, api_kind_t api, srv_req_ctx_t *rc) {
    json_object *stop = NULL;
    const char *key = api == API_OPENAI ? "stop" : "stop_sequences";
    if (!json_object_object_get_ex(req_obj, key, &stop) && api == API_ANTHROPIC) {
        (void)json_object_object_get_ex(req_obj, "stop", &stop);
    }
    if (!stop) return;
    if (json_object_is_type(stop, json_type_string)) {
        size_t len = json_object_get_string_len(stop);
        if (len > 0 && len <= SRV_MAX_STOP_LEN && rc->n_stop_seqs < SRV_MAX_STOP_SEQS) {
            memcpy(rc->stop_seqs[rc->n_stop_seqs], json_object_get_string(stop), len);
            rc->stop_lens[rc->n_stop_seqs] = len;
            rc->stop_seqs[rc->n_stop_seqs][len] = '\0';
            if (len > rc->max_stop_len) rc->max_stop_len = len;
            rc->n_stop_seqs++;
        }
        return;
    }
    if (!json_object_is_type(stop, json_type_array)) return;
    size_t count = json_object_array_length(stop);
    for (size_t i = 0; i < count && rc->n_stop_seqs < SRV_MAX_STOP_SEQS; i++) {
        json_object *item = json_object_array_get_idx(stop, i);
        if (!item || !json_object_is_type(item, json_type_string)) continue;
        size_t len = json_object_get_string_len(item);
        if (len == 0 || len > SRV_MAX_STOP_LEN) continue;
        memcpy(rc->stop_seqs[rc->n_stop_seqs], json_object_get_string(item), len);
        rc->stop_lens[rc->n_stop_seqs] = len;
        rc->stop_seqs[rc->n_stop_seqs][len] = '\0';
        if (len > rc->max_stop_len) rc->max_stop_len = len;
        rc->n_stop_seqs++;
    }
}

static void handle_inference_vision(chonk_server_t *srv, int idx, api_kind_t api,
                                    chonk_lane_t lane, json_object *req_obj,
                                    srv_image_input_t *images, uint32_t n_images) {
    char *prompt_str = NULL;
    size_t prompt_len = 0;
    bool thinking_enabled = false;
    uint32_t thinking_budget = 0;
    chonk_grammar_t *grammar = NULL;

    if (api == API_OPENAI) {
        json_object *msgs = NULL, *tools = NULL, *rf = NULL, *re = NULL;
        if (!json_object_object_get_ex(req_obj, "messages", &msgs) ||
            !json_object_is_type(msgs, json_type_array)) goto bad_req;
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
                    json_object *wrap = NULL, *schema = NULL;
                    if (json_object_object_get_ex(rf, "json_schema", &wrap) &&
                        json_object_object_get_ex(wrap, "schema", &schema)) {
                        ro.json_schema = schema;
                        grammar = chonk_grammar_compile(schema);
                    }
                } else if (strcmp(ts, "json_object") == 0) {
                    grammar = chonk_grammar_compile(NULL);
                }
            }
        }
        if (srv_render_with_sentinels(srv, api, req_obj, images, n_images, &ro,
                                      &prompt_str, &prompt_len,
                                      &thinking_enabled, &thinking_budget) != 0) goto bad_req;
    } else if (srv_render_with_sentinels(srv, api, req_obj, images, n_images, NULL,
                                         &prompt_str, &prompt_len,
                                         &thinking_enabled, &thinking_budget) != 0) {
        goto bad_req;
    }

    bool stream = false;
    json_object *o = NULL;
    if (json_object_object_get_ex(req_obj, "stream", &o)) stream = json_object_get_boolean(o);
    char param_err[256] = {0};
    uint32_t max_tokens = 0;
    chonk_sampler_params_t sp;
    if (srv_parse_generation_params(req_obj, api, srv->mock_engine, &max_tokens, &sp,
                                    param_err, sizeof(param_err)) != 0) {
        free(prompt_str);
        if (grammar) chonk_grammar_free(grammar);
        srv_image_inputs_free(images, n_images);
        json_object_put(req_obj);
        send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error",
                       "invalid_request_error", param_err);
        return;
    }

    srv_req_ctx_t *rc = (srv_req_ctx_t *)calloc(1, sizeof(*rc));
    if (!rc) goto oom_req;
    rc->srv = srv;
    rc->conn_idx = idx;
    pthread_mutex_lock(&srv->io_mu);
    rc->conn_gen = srv->conns[idx].gen;
    pthread_mutex_unlock(&srv->io_mu);
    rc->api = api;
    rc->lane = lane;
    rc->slot_id = -1;
    rc->submit_ns = monotonic_ns();
    srv_parse_stop_sequences(req_obj, api, rc);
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
    rc->req_id = chonk_sched_reserve_id(srv->sched);

    srv_pending_vision_t *job = (srv_pending_vision_t *)calloc(1, sizeof(*job));
    if (!job || rc->req_id == 0) {
        free(job);
        req_ctx_free(rc);
        goto oom_req;
    }
    job->rc = rc;
    job->prompt_str = prompt_str;
    job->prompt_len = prompt_len;
    job->images = images;
    job->n_images = n_images;
    job->lane = lane;
    job->max_tokens = max_tokens;
    job->lane_max = (lane == CHONK_LANE_UTILITY && srv->utility_max_ctx > 0)
                        ? srv->utility_max_ctx
                        : (srv->main_max_ctx ? srv->main_max_ctx : 409600u);
    job->sampler = sp;
    prompt_str = NULL;
    images = NULL;
    n_images = 0;

    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[idx];
    if (!c->active || c->gen != rc->conn_gen) {
        pthread_mutex_unlock(&srv->io_mu);
        srv_pending_vision_free(job, true);
        json_object_put(req_obj);
        return;
    }
    c->req_id = rc->req_id;
    c->req_ctx = rc;
    c->sse_headers_pending = stream;
    c->vision_pending = true;
    c->is_sse = false;
    pthread_mutex_unlock(&srv->io_mu);

    pthread_mutex_lock(&srv->vision_mu);
    if (srv->vision_tail) srv->vision_tail->next = job;
    else srv->vision_head = job;
    srv->vision_tail = job;
    pthread_mutex_unlock(&srv->vision_mu);
    json_object_put(req_obj);
    srv_wake_engine(srv);
    return;

bad_req:
    free(prompt_str);
    if (grammar) chonk_grammar_free(grammar);
    srv_image_inputs_free(images, n_images);
    json_object_put(req_obj);
    send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error",
                   "invalid_request_error", "malformed request");
    return;

oom_req:
    free(prompt_str);
    if (grammar) chonk_grammar_free(grammar);
    srv_image_inputs_free(images, n_images);
    json_object_put(req_obj);
    send_api_error(srv, idx, api, 500, "Internal Server Error", "server_error",
                   "out_of_memory", "out of memory");
}

static void handle_vision_inference(chonk_server_t *srv, int idx, api_kind_t api,
                                    json_object *req_obj, srv_image_input_t *images,
                                    uint32_t n_images, chonk_lane_t lane) __attribute__((unused));

static void handle_vision_inference(chonk_server_t *srv, int idx, api_kind_t api,
                                    json_object *req_obj, srv_image_input_t *images,
                                    uint32_t n_images, chonk_lane_t lane) {
    srv_pending_vision_t *job = (srv_pending_vision_t *)calloc(1, sizeof(*job));
    if (!job) {
        srv_image_inputs_free(images, n_images);
        json_object_put(req_obj);
        send_api_error(srv, idx, api, 500, "Internal Server Error", "server_error",
                       "out_of_memory", "out of memory");
        return;
    }
    job->images = images;
    job->n_images = n_images;
    job->lane = lane;
    job->lane_max = (lane == CHONK_LANE_UTILITY && srv->utility_max_ctx > 0u)
                        ? srv->utility_max_ctx
                        : (srv->main_max_ctx ? srv->main_max_ctx : 409600u);

    char *prompt = NULL;
    size_t prompt_len = 0;
    bool thinking_enabled = false;
    uint32_t thinking_budget = 0;
    chonk_grammar_t *grammar = NULL;
    chonk_chat_render_opts_t ro = {0};

    if (api == API_OPENAI) {
        json_object *msgs = NULL, *tools = NULL, *rf = NULL, *re = NULL;
        if (!json_object_object_get_ex(req_obj, "messages", &msgs) ||
            !json_object_is_type(msgs, json_type_array)) goto bad_req;
        (void)json_object_object_get_ex(req_obj, "tools", &tools);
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
                const char *type = json_object_get_string(rft);
                if (strcmp(type, "json_schema") == 0) {
                    json_object *wrap = NULL, *schema = NULL;
                    if (json_object_object_get_ex(rf, "json_schema", &wrap) &&
                        json_object_object_get_ex(wrap, "schema", &schema)) {
                        ro.json_schema = schema;
                        grammar = chonk_grammar_compile(schema);
                    }
                } else if (strcmp(type, "json_object") == 0) {
                    grammar = chonk_grammar_compile(NULL);
                }
            }
        }
    }

    if (srv_render_with_sentinels(srv, api, req_obj, images, n_images, &ro,
                                  &prompt, &prompt_len,
                                  &thinking_enabled, &thinking_budget) != 0) {
        goto bad_req;
    }
    job->prompt_str = prompt;
    job->prompt_len = prompt_len;
    prompt = NULL;

    bool stream = false;
    json_object *o = NULL;
    if (json_object_object_get_ex(req_obj, "stream", &o)) stream = json_object_get_boolean(o);
    char param_err[256] = {0};
    if (srv_parse_generation_params(req_obj, api, srv->mock_engine, &job->max_tokens, &job->sampler,
                                    param_err, sizeof(param_err)) != 0) {
        if (grammar) chonk_grammar_free(grammar);
        srv_pending_vision_free(job, true);
        json_object_put(req_obj);
        send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error",
                       "invalid_request_error", param_err);
        return;
    }

    job->rc = (srv_req_ctx_t *)calloc(1, sizeof(*job->rc));
    if (!job->rc) goto oom_req;
    srv_req_ctx_t *rc = job->rc;
    rc->srv = srv;
    rc->conn_idx = idx;
    rc->api = api;
    rc->lane = lane;
    rc->slot_id = -1;
    rc->submit_ns = monotonic_ns();
    srv_parse_stop_sequences(req_obj, api, rc);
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
    rc->req_id = chonk_sched_reserve_id(srv->sched);

    pthread_mutex_lock(&srv->io_mu);
    srv_conn_t *c = &srv->conns[idx];
    if (!c->active) {
        pthread_mutex_unlock(&srv->io_mu);
        srv_pending_vision_free(job, true);
        json_object_put(req_obj);
        return;
    }
    rc->conn_gen = c->gen;
    c->req_id = rc->req_id;
    c->req_ctx = rc;
    c->sse_headers_pending = stream;
    c->vision_pending = true;
    c->is_sse = false;
    c->last_write_sec = monotonic_sec();
    pthread_mutex_unlock(&srv->io_mu);

    pthread_mutex_lock(&srv->vision_mu);
    if (srv->vision_tail) srv->vision_tail->next = job;
    else srv->vision_head = job;
    srv->vision_tail = job;
    pthread_mutex_unlock(&srv->vision_mu);
    srv_wake_engine(srv);
    json_object_put(req_obj);
    return;

bad_req:
    free(prompt);
    if (grammar) chonk_grammar_free(grammar);
    srv_pending_vision_free(job, true);
    json_object_put(req_obj);
    send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error",
                   "invalid_request_error", "malformed request");
    return;

oom_req:
    free(prompt);
    if (grammar) chonk_grammar_free(grammar);
    srv_pending_vision_free(job, true);
    json_object_put(req_obj);
    send_api_error(srv, idx, api, 500, "Internal Server Error", "server_error",
                   "out_of_memory", "out of memory");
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

    /* Validate image policy on the I/O thread. Image requests are rendered
     * with sentinels and queued; text-only requests retain the original path. */
    srv_image_input_t *vision_inputs = NULL;
    uint32_t n_vision_inputs = 0;
    char img_err[256] = {0};
    if (srv_collect_image_inputs(srv, api, req_obj, &vision_inputs, &n_vision_inputs,
                                 img_err, sizeof(img_err)) != 0) {
        json_object_put(req_obj);
        send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error",
                       "invalid_request_error", img_err);
        return;
    }
    if (n_vision_inputs > 0) {
        handle_inference_vision(srv, idx, api, lane, req_obj,
                                vision_inputs, n_vision_inputs);
        return;
    }
    encoded_img_t *imgs = NULL;
    uint32_t n_imgs = 0;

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

    char param_err[256] = {0};
    uint32_t max_tokens = 0;
    chonk_sampler_params_t sp;
    if (srv_parse_generation_params(req_obj, api, srv->mock_engine, &max_tokens, &sp,
                                    param_err, sizeof(param_err)) != 0) {
        free(final_ids);
        free(img_mask);
        free(spans);
        for (uint32_t k = 0; k < n_imgs; k++) free(imgs[k].embds);
        free(imgs);
        if (grammar) chonk_grammar_free(grammar);
        json_object_put(req_obj);
        send_api_error(srv, idx, api, 400, "Bad Request", "invalid_request_error",
                       "invalid_request_error", param_err);
        return;
    }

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
    rc->lane = lane;
    rc->slot_id = -1;
    rc->submit_ns = monotonic_ns();
    srv_parse_stop_sequences(req_obj, api, rc);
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
        .mtp_allow_fn   = on_sched_mtp_allow,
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

static void handle_count_tokens(chonk_server_t *srv, int idx,
                                const char *body, size_t body_len) {
    json_tokener *tok = json_tokener_new();
    json_object *req_obj = tok ? json_tokener_parse_ex(tok, body, (int)body_len) : NULL;
    if (tok) json_tokener_free(tok);
    if (!req_obj || !json_object_is_type(req_obj, json_type_object)) {
        if (req_obj) json_object_put(req_obj);
        send_api_error(srv, idx, API_ANTHROPIC, 400, "Bad Request", "invalid_request_error",
                       "invalid_request_error", "invalid JSON body");
        return;
    }
    char *prompt = NULL;
    size_t prompt_len = 0;
    if (chonk_chat_render_anthropic(req_obj, &prompt, &prompt_len, NULL, NULL) != 0) {
        json_object_put(req_obj);
        send_api_error(srv, idx, API_ANTHROPIC, 400, "Bad Request", "invalid_request_error",
                       "invalid_request_error", "malformed request");
        return;
    }
    size_t cap = prompt_len + 64u;
    int32_t *ids = NULL;
    size_t n_ids = 0;
    for (;;) {
        free(ids);
        ids = (int32_t *)malloc(cap * sizeof(*ids));
        if (!ids) {
            free(prompt);
            json_object_put(req_obj);
            send_api_error(srv, idx, API_ANTHROPIC, 500, "Internal Server Error", "server_error",
                           "out_of_memory", "out of memory");
            return;
        }
        n_ids = 0;
        int rc = chonk_tok_encode(srv->tok, prompt, prompt_len, true, true, ids, cap, &n_ids);
        if (rc == 0) break;
        if (n_ids <= cap) {
            free(ids);
            free(prompt);
            json_object_put(req_obj);
            send_api_error(srv, idx, API_ANTHROPIC, 400, "Bad Request", "invalid_request_error",
                           "invalid_request_error", "could not tokenize prompt");
            return;
        }
        cap = n_ids + 64u;
    }
    json_object *root = json_object_new_object();
    json_object_object_add(root, "input_tokens", json_object_new_int64((int64_t)n_ids));
    const char *out = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
    send_http_json(srv, idx, 200, "OK", out);
    json_object_put(root);
    free(ids);
    free(prompt);
    json_object_put(req_obj);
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

    const char *body = c->chunked ? (c->decoded_body.data ? c->decoded_body.data : "")
                                  : (c->inbuf.data + c->header_end);
    size_t body_len = c->chunked ? c->decoded_body.len : c->content_len;

    if (strcmp(method, "OPTIONS") == 0) {
        send_http_options(srv, idx);
        return;
    }
    if (strcmp(method, "GET") == 0) {
        if (strcmp(path, "/health") == 0 || strcmp(path, "/v1/health") == 0) {
            handle_health(srv, idx); return;
        }
        if (strcmp(path, "/slots") == 0)  { handle_slots(srv, idx); return; }
        if (strcmp(path, "/v1/models") == 0 || strcmp(path, "/models") == 0) {
            handle_models(srv, idx); return;
        }
        send_http_error(srv, idx, 404, "Not Found", "not_found_error", "unknown endpoint");
        return;
    }
    if (strcmp(method, "POST") == 0) {
        if (strcmp(path, "/v1/chat/completions") == 0 || strcmp(path, "/chat/completions") == 0) {
            handle_inference(srv, idx, API_OPENAI, hdr, c->header_end, body, body_len);
            return;
        }
        if (strcmp(path, "/v1/messages") == 0 || strcmp(path, "/messages") == 0) {
            handle_inference(srv, idx, API_ANTHROPIC, hdr, c->header_end, body, body_len);
            return;
        }
        if (strcmp(path, "/v1/messages/count_tokens") == 0 ||
            strcmp(path, "/messages/count_tokens") == 0) {
            handle_count_tokens(srv, idx, body, body_len);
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
    c->vision_pending = false;
    c->is_sse = false;
    c->want_write_ev = false;
    sbuf_free(&c->inbuf);
    sbuf_free(&c->decoded_body);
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

/* Decode whatever complete chunk frames are available. Returns 0 for more
 * input, 1 for the terminal chunk, -1 for malformed framing, -2 for overflow. */
static int srv_decode_chunked(srv_conn_t *c, size_t max_body_bytes) {
    if (c->decoded_body.len > max_body_bytes) return -2;
    const char *buf = c->inbuf.data;
    for (;;) {
        if (c->chunk_state == 0) { /* chunk size line */
            if (c->chunk_pos >= c->inbuf.len) return 0;
            const char *start = buf + c->chunk_pos;
            const char *eol = (const char *)memchr(start, '\n', c->inbuf.len - c->chunk_pos);
            if (!eol) {
                if (c->inbuf.len - c->chunk_pos > 1024u) return -1;
                return 0;
            }
            if (eol == start || eol[-1] != '\r') return -1;
            size_t line_len = (size_t)(eol - start - 1);
            size_t i = 0;
            size_t chunk_size = 0;
            bool have_digit = false;
            while (i < line_len && isxdigit((unsigned char)start[i])) {
                unsigned digit = (unsigned)(isdigit((unsigned char)start[i])
                                                ? start[i] - '0'
                                                : tolower((unsigned char)start[i]) - 'a' + 10);
                if (chunk_size > (SIZE_MAX - digit) / 16u) return -2;
                chunk_size = chunk_size * 16u + digit;
                have_digit = true;
                i++;
            }
            if (!have_digit) return -1;
            if (i < line_len && start[i] != ';' && !isspace((unsigned char)start[i])) return -1;
            if (chunk_size > max_body_bytes - c->decoded_body.len) return -2;
            c->chunk_pos += line_len + 2u;
            if (chunk_size == 0) {
                c->chunk_state = 4; /* trailers, ending with an empty line */
            } else {
                c->chunk_remaining = chunk_size;
                c->chunk_state = 1;
            }
        } else if (c->chunk_state == 1) { /* chunk data */
            size_t available = c->inbuf.len - c->chunk_pos;
            if (available == 0) return 0;
            size_t take = available < c->chunk_remaining ? available : c->chunk_remaining;
            if (take > max_body_bytes - c->decoded_body.len) return -2;
            if (!sbuf_append(&c->decoded_body, buf + c->chunk_pos, take)) return -1;
            c->chunk_pos += take;
            c->chunk_remaining -= take;
            if (c->chunk_remaining == 0) c->chunk_state = 2;
        } else if (c->chunk_state == 2) { /* CR after data */
            if (c->chunk_pos >= c->inbuf.len) return 0;
            if (buf[c->chunk_pos++] != '\r') return -1;
            c->chunk_state = 3;
        } else if (c->chunk_state == 3) { /* LF after data */
            if (c->chunk_pos >= c->inbuf.len) return 0;
            if (buf[c->chunk_pos++] != '\n') return -1;
            c->chunk_state = 0;
        } else { /* trailer section */
            if (c->chunk_pos >= c->inbuf.len) return 0;
            const char *start = buf + c->chunk_pos;
            const char *eol = (const char *)memchr(start, '\n', c->inbuf.len - c->chunk_pos);
            if (!eol) {
                if (c->chunk_trailer_bytes + (c->inbuf.len - c->chunk_pos) > SRV_MAX_HEADER_BYTES) {
                    return -2;
                }
                return 0;
            }
            if (eol == start || eol[-1] != '\r') return -1;
            size_t line_len = (size_t)(eol - start - 1);
            c->chunk_trailer_bytes += line_len + 2u;
            if (c->chunk_trailer_bytes > SRV_MAX_HEADER_BYTES) return -2;
            c->chunk_pos += line_len + 2u;
            if (line_len == 0) return 1;
        }
    }
}

static void srv_compact_chunked_inbuf(srv_conn_t *c) {
    if (!c->chunked || c->chunk_pos <= c->header_end) return;
    size_t remain = c->inbuf.len - c->chunk_pos;
    if (remain > 0u) {
        memmove(c->inbuf.data + c->header_end, c->inbuf.data + c->chunk_pos, remain);
    }
    c->inbuf.len = c->header_end + remain;
    c->inbuf.data[c->inbuf.len] = '\0';
    c->chunk_pos = c->header_end;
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
                bool has_content_length = header_value_ci(c->inbuf.data, c->header_end, "Content-Length",
                                                          cl_str, sizeof(cl_str));
                if (has_content_length) {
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
                } else {
                    char te[128] = {0};
                    if (header_value_ci(c->inbuf.data, c->header_end, "Transfer-Encoding",
                                        te, sizeof(te)) && header_value_has_token_ci(te, "chunked")) {
                        c->chunked = true;
                        c->chunk_pos = c->header_end;
                        c->chunk_raw_bytes = c->inbuf.len - c->header_end;
                        c->chunk_trailer_bytes = 0u;
                        c->chunk_state = 0;
                    }
                }
            } else if (c->chunked) {
                c->chunk_raw_bytes += (size_t)r;
            }
            if (c->headers_parsed) {
                if (c->chunked) {
                    size_t max_raw = srv->max_body_bytes + 2u * SRV_MAX_HEADER_BYTES;
                    if (c->chunk_raw_bytes > max_raw) {
                        send_http_error(srv, idx, 413, "Payload Too Large",
                                        "invalid_request_error", "chunked request exceeds raw size limit");
                        c->in_done = true;
                        conn_finish_read_in_flight(srv, idx);
                        conn_try_write(srv, idx);
                        return;
                    }
                    int chunk_rc = srv_decode_chunked(c, srv->max_body_bytes);
                    srv_compact_chunked_inbuf(c);
                    if (chunk_rc == -2) {
                        send_http_error(srv, idx, 413, "Payload Too Large",
                                        "invalid_request_error", "decoded request body exceeds size limit");
                        c->in_done = true;
                        conn_finish_read_in_flight(srv, idx);
                        conn_try_write(srv, idx);
                        return;
                    }
                    if (chunk_rc == -1) {
                        send_http_error(srv, idx, 400, "Bad Request",
                                        "invalid_request_error", "malformed chunked request body");
                        c->in_done = true;
                        conn_finish_read_in_flight(srv, idx);
                        conn_try_write(srv, idx);
                        return;
                    }
                    if (chunk_rc == 1) {
                        c->in_done = true;
                        dispatch_http_request(srv, idx);
                        conn_finish_read_in_flight(srv, idx);
                        conn_try_write(srv, idx);
                        return;
                    }
                    continue;
                }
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
            srv_abort_pending_visions(srv);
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

        /* Vision encoding/unloading belongs to this sole engine thread. Drain
         * queued image jobs even when text traffic keeps the scheduler busy. */
        srv_process_pending_visions(srv);
        srv_maybe_unload_vision(srv);

        int did = chonk_sched_step(srv->sched);
        chonk_sched_slot_info_t busy_info[CHONK_MAX_SLOTS];
        uint32_t busy_n = chonk_sched_get_slots(srv->sched, busy_info, CHONK_MAX_SLOTS);
        pthread_mutex_lock(&srv->io_mu);
        for (uint32_t i = 0; i < busy_n; i++) {
            if (busy_info[i].busy && busy_info[i].req_id > 0) {
                srv->last_id_task[busy_info[i].slot_id] = (int64_t)busy_info[i].req_id;
            }
        }
        pthread_mutex_unlock(&srv->io_mu);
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

/* Strict CLI unsigned parser: no signs, whitespace, empty values, trailing
 * garbage, or overflow are accepted. */
static bool parse_u64_arg(const char *arg, uint64_t min, uint64_t max, uint64_t *out) {
    if (!arg || !arg[0] || arg[0] < '0' || arg[0] > '9') return false;
    char *end = NULL;
    errno = 0;
    unsigned long long value = strtoull(arg, &end, 10);
    if (errno == ERANGE || end == arg || !end || *end != '\0' ||
        value < min || value > max) return false;
    *out = (uint64_t)value;
    return true;
}

static bool parse_u32_arg(const char *arg, uint32_t min, uint32_t max, uint32_t *out) {
    uint64_t value = 0;
    if (!parse_u64_arg(arg, min, max, &value)) return false;
    *out = (uint32_t)value;
    return true;
}

static uint64_t host_physical_ram(void) {
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, NULL, 0) != 0) return 0;
    return mem;
}

/* Return -1 when startup must be refused. The estimates are in MiB and are
 * deliberately conservative; vision is lazy and is shown separately. */
static int memory_plan_gate(size_t desk_mib, uint32_t n_main_slots,
                            uint32_t utility_lane, uint32_t max_kv_slabs,
                            bool has_mtp, bool has_vision, bool force) {
    const uint64_t mib = 1024ULL * 1024ULL;
    uint64_t host = host_physical_ram();
    const uint64_t staff = 5222ULL;       /* ~5.1 GiB dense staff */
    const uint64_t mtp = has_mtp ? 1946ULL : 0ULL; /* ~1.9 GiB */
    const uint64_t scratch = 768ULL;      /* ~0.75 GiB */
    const uint64_t vision = has_vision ? 3277ULL : 0ULL; /* ~3.2 GiB, lazy */

    uint64_t context_tokens = (uint64_t)n_main_slots * 409600ULL +
                              (utility_lane ? (uint64_t)utility_lane : 0ULL);
    uint64_t needed_slabs = (context_tokens + 65535ULL) / 65536ULL;
    if (needed_slabs > max_kv_slabs) needed_slabs = max_kv_slabs;
    if (needed_slabs > CHONK_KV_DEFAULT_MAX_SLABS) needed_slabs = CHONK_KV_DEFAULT_MAX_SLABS;
    uint64_t kv_peak = needed_slabs * 340ULL;
    uint64_t static_mib = staff + (uint64_t)desk_mib + mtp + scratch;
    uint64_t peak_mib = static_mib + kv_peak;
    double host_gib = (double)host / (double)mib / 1024.0;
    double static_gib = (double)static_mib / 1024.0;
    double peak_gib = (double)peak_mib / 1024.0;
    double idle_gib = host ? host_gib - peak_gib : 0.0;
    double peak_pct = host ? 100.0 * (double)peak_mib * mib / (double)host : 0.0;
    bool warn = host && peak_pct > 90.0;
    bool refuse = host && (double)static_mib * mib > 0.95 * (double)host;
    const char *status = refuse ? "REFUSED" : (warn ? "WARN" : "OK");

    fprintf(stderr,
            "[memplan] host RAM: %.1f GiB | static: staff=5.1G desk=%.1fG mtp=%.1fG scratch=0.8G (total %.1f GiB)\n",
            host_gib, (double)desk_mib / 1024.0, (double)mtp / 1024.0, static_gib);
    fprintf(stderr,
            "[memplan] dynamic: kv_peak=%.1fG (%llu slabs) vision_lazy=%.1fG | peak_est=%.1f GiB (%.1f%% of RAM)\n",
            (double)kv_peak / 1024.0, (unsigned long long)needed_slabs,
            (double)vision / 1024.0, peak_gib, peak_pct);
    fprintf(stderr,
            "[memplan] idle_headroom=%.1f GiB | status=%s\n",
            idle_gib, status);
    if (warn) {
        fprintf(stderr, "[memplan] WARNING: estimated peak uses %.1f%% of host RAM\n", peak_pct);
    }
    if (refuse) {
        fprintf(stderr,
                "[memplan] WARNING: static footprint exceeds 95%% of host RAM; refusing startup (use --desk-mib or --force)\n");
        if (!force) return -1;
        fprintf(stderr, "[memplan] continuing because --force was specified\n");
    }
    return 0;
}

static int open_listen_socket(chonk_server_t *srv) {
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)srv->port);
    const char *host = srv->host;
    if (strcasecmp(host, "localhost") == 0) host = "127.0.0.1";
    if (inet_pton(AF_INET, host, &addr.sin_addr) != 1) {
        fprintf(stderr, "chonky-server: invalid host '%s' (expected IPv4 address or localhost)\n", srv->host);
        return -1;
    }

    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) { perror("socket"); return -1; }
    int one = 1;
    if (setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one)) != 0) {
        perror("setsockopt(SO_REUSEADDR)");
        close(fd);
        return -1;
    }
    int flags = fcntl(fd, F_GETFL, 0);
    if (flags < 0 || fcntl(fd, F_SETFL, flags | O_NONBLOCK) != 0) {
        perror("fcntl(O_NONBLOCK)");
        close(fd);
        return -1;
    }
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("bind");
        close(fd);
        return -1;
    }
    if (listen(fd, 64) != 0) {
        perror("listen");
        close(fd);
        return -1;
    }
    srv->listen_fd = fd;
    return 0;
}

static int startup_listen_error(chonk_server_t *srv) {
    if (srv->listen_fd >= 0) {
        close(srv->listen_fd);
        srv->listen_fd = -1;
    }
    return 1;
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
            "  --cors-origin <orig>  Enable CORS for <orig> (default: disabled; e.g. '*')\n"
            "  --max-body-mib <N>    Pre-parse HTTP body cap MiB (default: 32)\n"
            "  --mock-engine         Lightweight deterministic mock backend (Tier-1 tests)\n"
            "  --mock-delay-ms <N>   Per-step mock delay ms\n"
            "  --force               Bypass the startup RAM refusal\n",
            prog);
}

int main(int argc, char **argv) {
    chonk_server_t srv;
    memset(&srv, 0, sizeof(srv));
    for (uint32_t i = 0; i < CHONK_MAX_SLOTS; i++) srv.last_id_task[i] = -1;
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
    bool        force = false;

#define REQUIRE_VAL(flag_name)                                                     \
    do {                                                                           \
        if (i + 1 >= argc) {                                                       \
            fprintf(stderr, "chonky-server: missing value for '%s'\n", flag_name); \
            return 2;                                                              \
        }                                                                          \
    } while (0)

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "--model") == 0) { REQUIRE_VAL(arg); model_path = argv[++i]; }
        else if (strcmp(arg, "--mtp") == 0) { REQUIRE_VAL(arg); mtp_path = argv[++i]; }
        else if (strcmp(arg, "--mmproj") == 0) { REQUIRE_VAL(arg); mmproj_path = argv[++i]; }
        else if (strcmp(arg, "--mirror") == 0) { REQUIRE_VAL(arg); mirror_path = argv[++i]; }
        else if (strcmp(arg, "--host") == 0) {
            REQUIRE_VAL(arg);
            const char *host = argv[++i];
            if (strlen(host) >= sizeof(srv.host)) {
                fprintf(stderr, "chonky-server: host is too long\n");
                return 2;
            }
            snprintf(srv.host, sizeof(srv.host), "%s", host);
        }
        else if (strcmp(arg, "--port") == 0) {
            REQUIRE_VAL(arg);
            uint32_t value;
            if (!parse_u32_arg(argv[++i], 1, 65535, &value)) {
                fprintf(stderr, "chonky-server: invalid --port value '%s' (expected 1..65535)\n", argv[i]);
                return 2;
            }
            srv.port = (int)value;
        }
        else if (strcmp(arg, "--model-id") == 0) {
            REQUIRE_VAL(arg);
            snprintf(srv.model_id, sizeof(srv.model_id), "%s", argv[++i]);
        }
        else if (strcmp(arg, "--cors-origin") == 0) {
            REQUIRE_VAL(arg);
            const char *orig = argv[++i];
            if (strlen(orig) >= sizeof(srv.cors_origin) ||
                strchr(orig, '\r') || strchr(orig, '\n')) {
                fprintf(stderr, "chonky-server: invalid --cors-origin value\n");
                return 2;
            }
            snprintf(srv.cors_origin, sizeof(srv.cors_origin), "%s", orig);
        }
        else if (strcmp(arg, "--shelf-dir") == 0) { REQUIRE_VAL(arg); shelf_dir = argv[++i]; }
        else if (strcmp(arg, "--shelf-gb") == 0) {
            REQUIRE_VAL(arg);
            if (!parse_u64_arg(argv[++i], 0, 1024, &shelf_gb)) {
                fprintf(stderr, "chonky-server: invalid --shelf-gb value '%s' (expected 0..1024)\n", argv[i]);
                return 2;
            }
        }
        else if (strcmp(arg, "--no-shelf") == 0) no_shelf = true;
        else if (strcmp(arg, "--desk-mib") == 0) {
            REQUIRE_VAL(arg);
            uint64_t value;
            if (!parse_u64_arg(argv[++i], 0, 1048576, &value)) {
                fprintf(stderr, "chonky-server: invalid --desk-mib value '%s' (expected 0..1048576)\n", argv[i]);
                return 2;
            }
            desk_mib = (size_t)value;
        }
        else if (strcmp(arg, "--utility-lane") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "chonky-server: --utility-lane requires a non-negative integer\n");
                return 2;
            }
            const char *value_arg = argv[++i];
            uint64_t parsed;
            if (!parse_u64_arg(value_arg, 0, UINT32_MAX, &parsed)) {
                fprintf(stderr, "chonky-server: invalid --utility-lane value '%s'\n", value_arg);
                return 2;
            }
            /* Preserve the existing clamp behavior for oversized contexts. */
            if (parsed > 409600ULL) {
                fprintf(stderr, "chonky-server: warning: --utility-lane clamped to 409600\n");
                parsed = 409600ULL;
            }
            utility_max_ctx = (uint32_t)parsed;
            enable_utility = (parsed > 0ULL);
            if (!enable_utility) utility_max_ctx = 0u;
        }
        else if (strcmp(arg, "--no-utility-lane") == 0) enable_utility = false;
        else if (strcmp(arg, "--no-mtp") == 0) enable_mtp = false;
        else if (strcmp(arg, "--max-body-mib") == 0) {
            REQUIRE_VAL(arg);
            uint32_t value;
            if (!parse_u32_arg(argv[++i], 1, 1024, &value)) {
                fprintf(stderr, "chonky-server: invalid --max-body-mib value '%s' (expected 1..1024)\n", argv[i]);
                return 2;
            }
            srv.max_body_bytes = (size_t)value * 1024u * 1024u;
        }
        else if (strcmp(arg, "--mock-engine") == 0) srv.mock_engine = true;
        else if (strcmp(arg, "--mock-delay-ms") == 0) {
            REQUIRE_VAL(arg);
            if (!parse_u32_arg(argv[++i], 0, 60000, &srv.mock_delay_ms)) {
                fprintf(stderr, "chonky-server: invalid --mock-delay-ms value '%s' (expected 0..60000)\n", argv[i]);
                return 2;
            }
        }
        else if (strcmp(arg, "--force") == 0) force = true;
        else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "chonky-server: unknown arg '%s'\n", arg); usage(argv[0]); return 2; }
    }
#undef REQUIRE_VAL

    if (!srv.mock_engine && !model_path) {
        fprintf(stderr, "chonky-server: --model is required (or pass --mock-engine)\n");
        return 2;
    }
    if (!srv.mock_engine) {
        const char *paths[4] = { model_path, enable_mtp ? mtp_path : NULL, mmproj_path, mirror_path };
        const char *flags[4] = { "--model", "--mtp", "--mmproj", "--mirror" };
        for (int p = 0; p < 4; p++) {
            if (paths[p] && access(paths[p], R_OK) != 0) {
                fprintf(stderr, "chonky-server: cannot read %s '%s': %s\n",
                        flags[p], paths[p], strerror(errno));
                return 1;
            }
        }
    }

    /* Fail host/bind/listen errors before opening shelves or loading weights. */
    if (open_listen_socket(&srv) != 0) return 1;
    size_t resolved_desk_mib = desk_mib ? desk_mib : auto_desk_mib();
    if (!srv.mock_engine &&
        memory_plan_gate(resolved_desk_mib, 5u,
                         enable_utility ? utility_max_ctx : 0u,
                         CHONK_KV_DEFAULT_MAX_SLABS,
                         enable_mtp && mtp_path != NULL, mmproj_path != NULL,
                         force) != 0) {
        close(srv.listen_fd);
        srv.listen_fd = -1;
        return 1;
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
    pthread_mutex_init(&srv.vision_mu, NULL);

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
    srv.vision = chonk_vision_create(mmproj_path, NULL, false);

    uint32_t n_slots = enable_utility ? 6u : 5u;
    chonk_sched_cfg_t scfg = {
        .n_main_slots        = 5u,
        .enable_utility_lane = enable_utility,
        .main_max_ctx        = 409600u,
        .utility_max_ctx     = utility_max_ctx,
        .max_queue_main      = srv.mock_engine ? 2u : 16u,
        .max_queue_utility   = srv.mock_engine ? 2u : 32u,
        .utility_prefill_stride = 16u,
        .utility_decode_stride = 6u,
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
        if (!srv.tok) { fprintf(stderr, "chonky-server: tokenizer load failed\n"); return startup_listen_error(&srv); }
        chonk_model_cfg_t mcfg = {
            .model_path       = model_path,
            .mirror_path      = mirror_path,
            .mtp_path         = enable_mtp ? mtp_path : NULL,
            .n_slots          = n_slots,
            .max_seq_len      = 409600u,
            .max_batch_tokens = 2048u,
            .desk_mib         = (uint32_t)resolved_desk_mib,
            .io_workers       = 8u,
            .verbose          = true,
        };
        srv.model = chonk_model_load(&mcfg);
        if (!srv.model) { fprintf(stderr, "chonky-server: model load failed\n"); return startup_listen_error(&srv); }
        srv.vocab_size = chonk_model_hparams(srv.model)->vocab_size;
        srv.eos_id = chonk_tok_eos_id(srv.tok);
        srv.sched = chonk_sched_create(srv.model, srv.eos_id, &scfg);
    }

    if (!srv.sched || !build_piece_table(&srv)) {
        fprintf(stderr, "chonky-server: scheduler/piece-table init failed\n");
        return startup_listen_error(&srv);
    }
    srv.think_close_id = find_special_token_id(srv.tok, CHONK_TOK_THINK_CLOSE);
    srv.img_tok_id     = find_special_token_id(srv.tok, CHONK_TOK_IMG);
    srv.img_end_id     = find_special_token_id(srv.tok, CHONK_TOK_IMG_END);

    /* Set up kqueue: listen fd, user wakeup, 1s keepalive timer, SIGTERM/SIGINT */
    srv.kq = kqueue();
    if (srv.kq < 0) { perror("kqueue"); return startup_listen_error(&srv); }
    struct kevent init_evs[5];
    EV_SET(&init_evs[0], (uintptr_t)srv.listen_fd, EVFILT_READ, EV_ADD | EV_ENABLE, 0, 0, NULL);
    EV_SET(&init_evs[1], SRV_WAKE_IDENT, EVFILT_USER, EV_ADD | EV_ENABLE | EV_CLEAR, 0, 0, NULL);
    EV_SET(&init_evs[2], SRV_TIMER_IDENT, EVFILT_TIMER, EV_ADD | EV_ENABLE, 0, 1000, NULL);
    EV_SET(&init_evs[3], SIGTERM, EVFILT_SIGNAL, EV_ADD | EV_ENABLE, 0, 0, NULL);
    EV_SET(&init_evs[4], SIGINT,  EVFILT_SIGNAL, EV_ADD | EV_ENABLE, 0, 0, NULL);
    if (kevent(srv.kq, init_evs, 5, NULL, 0, NULL) < 0) { perror("kevent init"); return startup_listen_error(&srv); }

    /* Start engine thread */
    if (pthread_create(&srv.engine_tid, NULL, engine_thread_main, &srv) != 0) {
        perror("pthread_create");
        return startup_listen_error(&srv);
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
                for (int c = 0; c < SRV_MAX_CONNS; c++) {
                    uint64_t cancel_id = 0u;
                    pthread_mutex_lock(&srv.io_mu);
                    srv_conn_t *cn = &srv.conns[c];
                    /* Flush deferred SSE headers + keepalive after 2s of prefill/queueing
                     * so SDK clients never hit headersTimeout, then keepalive every 15s. */
                    bool ka_pending = cn->active && cn->sse_headers_pending &&
                                      !cn->vision_pending &&
                                      (now >= cn->last_write_sec + 2u);
                    bool ka_sse     = cn->active && cn->is_sse &&
                                      (now >= cn->last_write_sec + SRV_KEEPALIVE_SEC);
                    bool ka = ka_pending || ka_sse;
                    if (ka) {
                        static const char kKA[] = ": keepalive\n\n";
                        if (conn_flush_sse_headers_locked(&srv, cn, sizeof(kKA) - 1u, &cancel_id) &&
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
    srv_abort_pending_visions(&srv);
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
    pthread_mutex_destroy(&srv.vision_mu);
    return 0;
}
