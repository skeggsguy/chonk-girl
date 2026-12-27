/*
 * chonk_gguf.c — hardened multi-split GGUF v3 header parser.
 *
 * Threat model: the input file is untrusted. Every length/count read from the
 * file is validated with overflow-checked arithmetic and against the actual
 * file size BEFORE any allocation, read or seek. Tensor payloads are never
 * touched here (header-only parse).
 */

#define _POSIX_C_SOURCE 200809L

#include "chonk_gguf.h"

#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHONK_GGUF_MAGIC   0x46554747u /* "GGUF" little-endian */
#define CHONK_GGUF_VERSION 3u

/* GGUF metadata value types. */
#define CHONK_GT_UINT8    0u
#define CHONK_GT_INT8     1u
#define CHONK_GT_UINT16   2u
#define CHONK_GT_INT16    3u
#define CHONK_GT_UINT32   4u
#define CHONK_GT_INT32    5u
#define CHONK_GT_FLOAT32  6u
#define CHONK_GT_BOOL     7u
#define CHONK_GT_STRING   8u
#define CHONK_GT_ARRAY    9u
#define CHONK_GT_UINT64   10u
#define CHONK_GT_INT64    11u
#define CHONK_GT_FLOAT64  12u

/* ------------------------------------------------------------------ */
/* Error reporting                                                     */
/* ------------------------------------------------------------------ */

static char chonk_gguf_err_buf[256];

const char *chonk_gguf_last_error(void) {
    return chonk_gguf_err_buf;
}

static void set_err(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(chonk_gguf_err_buf, sizeof(chonk_gguf_err_buf), fmt, ap);
    va_end(ap);
}

/* ------------------------------------------------------------------ */
/* Bounds-checked file source                                          */
/* ------------------------------------------------------------------ */

typedef struct {
    FILE       *fp;
    const char *path; /* not owned */
    uint64_t    size;
    uint64_t    pos;
    int         failed;
} chonk_src_t;

static void src_fail(chonk_src_t *s, const char *fmt, ...) {
    if (!s->failed) {
        va_list ap;
        char detail[192];
        va_start(ap, fmt);
        vsnprintf(detail, sizeof(detail), fmt, ap);
        va_end(ap);
        set_err("%s: %s", s->path, detail);
        s->failed = 1;
    }
}

static int src_open(chonk_src_t *s, const char *path) {
    s->fp = fopen(path, "rb");
    if (!s->fp) {
        set_err("%s: %s", path, strerror(errno));
        return -1;
    }
    s->path = path;
    s->pos = 0;
    s->failed = 0;
    if (fseek(s->fp, 0, SEEK_END) != 0) {
        src_fail(s, "seek to end failed");
        fclose(s->fp);
        s->fp = NULL;
        return -1;
    }
    long hi = ftell(s->fp);
    if (hi < 0) {
        src_fail(s, "ftell failed");
        fclose(s->fp);
        s->fp = NULL;
        return -1;
    }
    s->size = (uint64_t)hi;
    if (fseek(s->fp, 0, SEEK_SET) != 0) {
        src_fail(s, "seek to start failed");
        fclose(s->fp);
        s->fp = NULL;
        return -1;
    }
    return 0;
}

static void src_close(chonk_src_t *s) {
    if (s->fp) {
        fclose(s->fp);
        s->fp = NULL;
    }
}

static int src_read(chonk_src_t *s, void *buf, size_t n) {
    if (s->failed) {
        return -1;
    }
    if (n > 0) {
        if (n > s->size - s->pos) {
            src_fail(s, "unexpected EOF (wanted %zu bytes at %" PRIu64 ")", n, s->pos);
            return -1;
        }
        if (fread(buf, 1, n, s->fp) != n) {
            src_fail(s, "short read at %" PRIu64, s->pos);
            return -1;
        }
        s->pos += n;
    }
    return 0;
}

static int src_u8(chonk_src_t *s, uint8_t *out) {
    uint8_t b;
    if (src_read(s, &b, 1) < 0) return -1;
    *out = b;
    return 0;
}

static int src_u16(chonk_src_t *s, uint16_t *out) {
    uint8_t b[2];
    if (src_read(s, b, 2) < 0) return -1;
    *out = (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
    return 0;
}

static int src_u32(chonk_src_t *s, uint32_t *out) {
    uint8_t b[4];
    if (src_read(s, b, 4) < 0) return -1;
    *out = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
    return 0;
}

static int src_u64(chonk_src_t *s, uint64_t *out) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        uint8_t b;
        if (src_u8(s, &b) < 0) return -1;
        v |= (uint64_t)b << (i * 8); /* little-endian */
    }
    *out = v;
    return 0;
}

static int src_f32(chonk_src_t *s, float *out) {
    uint32_t bits;
    if (src_u32(s, &bits) < 0) return -1;
    *out = chonk_f32_from_bits(bits);
    return 0;
}

/* Bounds-checked forward skip. */
static int src_skip(chonk_src_t *s, uint64_t n) {
    if (s->failed) return -1;
    if (n > s->size - s->pos) {
        src_fail(s, "skip of %" PRIu64 " bytes runs past EOF", n);
        return -1;
    }
    if (n > 0 && fseek(s->fp, (long)n, SEEK_CUR) != 0) {
        src_fail(s, "seek skip failed");
        return -1;
    }
    s->pos += n;
    return 0;
}

/* Read a NUL-terminated string with a hard length cap. Caller owns *out. */
static int src_string(chonk_src_t *s, char **out) {
    uint64_t len;
    if (src_u64(s, &len) < 0) return -1;
    if (len > CHONK_GGUF_MAX_STRING_LEN) {
        src_fail(s, "string length %" PRIu64 " exceeds cap %" PRIu64,
                 len, (uint64_t)CHONK_GGUF_MAX_STRING_LEN);
        return -1;
    }
    char *buf = (char *)malloc(len + 1);
    if (!buf) {
        set_err("%s: out of memory", s->path);
        return -1;
    }
    if (len > 0 && src_read(s, buf, (size_t)len) < 0) {
        free(buf);
        return -1;
    }
    buf[len] = '\0';
    *out = buf;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Metadata (KV) parsing                                               */
/* ------------------------------------------------------------------ */

static int is_uint_type(uint32_t t) {
    return t == CHONK_GT_UINT8 || t == CHONK_GT_UINT16 || t == CHONK_GT_UINT32 ||
           t == CHONK_GT_UINT64;
}

static int is_int_type(uint32_t t) {
    return t == CHONK_GT_INT8 || t == CHONK_GT_INT16 || t == CHONK_GT_INT32 ||
           t == CHONK_GT_INT64;
}

/* Read a scalar of any numeric type and store it as uint32 (rejects
 * negatives and > UINT32_MAX). */
static int kv_read_u32(chonk_src_t *s, uint32_t type, uint32_t *out) {
    if (is_uint_type(type)) {
        uint64_t v = 0;
        switch (type) {
            case CHONK_GT_UINT8:  { uint8_t  x; if (src_u8(s, &x) < 0) return -1;  v = x; break; }
            case CHONK_GT_UINT16: { uint16_t x; if (src_u16(s, &x) < 0) return -1; v = x; break; }
            case CHONK_GT_UINT32: { uint32_t x; if (src_u32(s, &x) < 0) return -1; v = x; break; }
            default:              { if (src_u64(s, &v) < 0) return -1; break; }
        }
        if (v > UINT32_MAX) {
            src_fail(s, "uint64 value %" PRIu64 " does not fit uint32", v);
            return -1;
        }
        *out = (uint32_t)v;
        return 0;
    }
    if (is_int_type(type)) {
        int64_t v = 0;
        switch (type) {
            case CHONK_GT_INT8:  { uint8_t  b; if (src_u8(s, &b) < 0) return -1;  v = (int8_t)b;  break; }
            case CHONK_GT_INT16: { uint16_t b; if (src_u16(s, &b) < 0) return -1; v = (int16_t)b; break; }
            case CHONK_GT_INT32: { uint32_t x; if (src_u32(s, &x) < 0) return -1; v = (int32_t)x; break; }
            default: {
                uint64_t u;
                if (src_u64(s, &u) < 0) return -1;
                v = (int64_t)u;
                break;
            }
        }
        if (v < 0 || (uint64_t)v > UINT32_MAX) {
            src_fail(s, "signed int field out of uint32 range");
            return -1;
        }
        *out = (uint32_t)v;
        return 0;
    }
    src_fail(s, "expected integer metadata type, got %u", type);
    return -1;
}

/* Read a scalar of any numeric/bool type and store it as float. */
static int kv_read_f32(chonk_src_t *s, uint32_t type, float *out) {
    switch (type) {
        case CHONK_GT_FLOAT32:
            return src_f32(s, out);
        case CHONK_GT_FLOAT64: {
            uint64_t bits;
            if (src_u64(s, &bits) < 0) return -1;
            double d;
            memcpy(&d, &bits, sizeof(d));
            *out = (float)d;
            return 0;
        }
        case CHONK_GT_BOOL: {
            uint8_t b;
            if (src_u8(s, &b) < 0) return -1;
            if (b > 1) {
                src_fail(s, "invalid bool value %u", b);
                return -1;
            }
            *out = (float)b;
            return 0;
        }
        default: {
            uint32_t v;
            if (kv_read_u32(s, type, &v) < 0) return -1;
            *out = (float)v;
            return 0;
        }
    }
}

static int type_elem_size(uint32_t etype, uint64_t *out) {
    switch (etype) {
        case CHONK_GT_UINT8:
        case CHONK_GT_INT8:
        case CHONK_GT_BOOL:   *out = 1; return 0;
        case CHONK_GT_UINT16:
        case CHONK_GT_INT16:  *out = 2; return 0;
        case CHONK_GT_UINT32:
        case CHONK_GT_INT32:
        case CHONK_GT_FLOAT32:*out = 4; return 0;
        case CHONK_GT_UINT64:
        case CHONK_GT_INT64:
        case CHONK_GT_FLOAT64:*out = 8; return 0;
        default:              return -1;
    }
}

typedef struct {
    chonk_hparams_t *hp; /* NULL when hparams must not be populated */
} kv_ctx_t;

/* Parse an array of non-negative integers into dst (cap entries), skipping
 * any surplus. Validates element type, count and total byte size first. */
static int parse_int_array(chonk_src_t *s, uint32_t *dst, size_t cap, uint64_t *total_out) {
    uint32_t etype;
    uint64_t count;
    if (src_u32(s, &etype) < 0) return -1;
    if (src_u64(s, &count) < 0) return -1;
    if (count > CHONK_GGUF_MAX_ARRAY_COUNT) {
        src_fail(s, "array count %" PRIu64 " exceeds cap %" PRIu64,
                 count, (uint64_t)CHONK_GGUF_MAX_ARRAY_COUNT);
        return -1;
    }
    if (etype != CHONK_GT_UINT32 && etype != CHONK_GT_INT32) {
        src_fail(s, "expected int32 array, got element type %u", etype);
        return -1;
    }
    uint64_t total;
    if (__builtin_mul_overflow(count, (uint64_t)4, &total)) {
        src_fail(s, "array byte size overflow");
        return -1;
    }
    if (total > s->size - s->pos) {
        src_fail(s, "array of %" PRIu64 " int32 runs past EOF", count);
        return -1;
    }
    size_t take = count < (uint64_t)cap ? (size_t)count : cap;
    for (size_t i = 0; i < take; i++) {
        uint32_t v;
        if (src_u32(s, &v) < 0) return -1;
        if (etype == CHONK_GT_INT32 && (int32_t)v < 0) {
            src_fail(s, "negative element in integer array");
            return -1;
        }
        dst[i] = v;
    }
    if (src_skip(s, (count - take) * 4) < 0) return -1;
    if (total_out) *total_out = count;
    return 0;
}

/* Skip any metadata value; validates counts/lengths but keeps nothing. */
static int skip_value(chonk_src_t *s, uint32_t type) {
    switch (type) {
        case CHONK_GT_UINT8:
        case CHONK_GT_INT8:
        case CHONK_GT_BOOL:   return src_skip(s, 1);
        case CHONK_GT_UINT16:
        case CHONK_GT_INT16:  return src_skip(s, 2);
        case CHONK_GT_UINT32:
        case CHONK_GT_INT32:
        case CHONK_GT_FLOAT32:return src_skip(s, 4);
        case CHONK_GT_UINT64:
        case CHONK_GT_INT64:
        case CHONK_GT_FLOAT64:return src_skip(s, 8);
        case CHONK_GT_STRING: {
            uint64_t len;
            if (src_u64(s, &len) < 0) return -1;
            if (len > CHONK_GGUF_MAX_STRING_LEN) {
                src_fail(s, "string length %" PRIu64 " exceeds cap", len);
                return -1;
            }
            return src_skip(s, len);
        }
        case CHONK_GT_ARRAY: {
            uint32_t etype;
            uint64_t count;
            if (src_u32(s, &etype) < 0) return -1;
            if (src_u64(s, &count) < 0) return -1;
            if (count > CHONK_GGUF_MAX_ARRAY_COUNT) {
                src_fail(s, "array count %" PRIu64 " exceeds cap %" PRIu64,
                         count, (uint64_t)CHONK_GGUF_MAX_ARRAY_COUNT);
                return -1;
            }
            if (etype == CHONK_GT_STRING) {
                for (uint64_t i = 0; i < count; i++) {
                    uint64_t len;
                    if (src_u64(s, &len) < 0) return -1;
                    if (len > CHONK_GGUF_MAX_STRING_LEN) {
                        src_fail(s, "array string length %" PRIu64 " exceeds cap", len);
                        return -1;
                    }
                    if (src_skip(s, len) < 0) return -1;
                }
                return 0;
            }
            uint64_t esz;
            if (type_elem_size(etype, &esz) < 0) {
                src_fail(s, "invalid array element type %u", etype);
                return -1;
            }
            uint64_t total;
            if (__builtin_mul_overflow(count, esz, &total)) {
                src_fail(s, "array byte size overflow");
                return -1;
            }
            return src_skip(s, total);
        }
        default:
            src_fail(s, "invalid metadata value type %u", type);
            return -1;
    }
}

static int parse_metadata(chonk_src_t *s, chonk_gguf_t *g, uint32_t *alignment_out,
                          uint64_t *split_no_out, uint64_t *split_count_out,
                          int apply_hparams) {
    uint64_t n_kv;
    if (src_u64(s, &n_kv) < 0) return -1;

    kv_ctx_t ctx = { apply_hparams ? &g->hparams : NULL };

    for (uint64_t i = 0; i < n_kv; i++) {
        char *name;
        uint32_t type;
        if (src_string(s, &name) < 0) return -1;
        if (src_u32(s, &type) < 0) {
            free(name);
            return -1;
        }
        if (type > CHONK_GT_FLOAT64) {
            src_fail(s, "invalid metadata value type %u (key '%s')", type, name);
            free(name);
            return -1;
        }

        int handled = 1;
        uint32_t u32;
        float f32;

        if (strcmp(name, "general.alignment") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            if (u32 == 0 || (u32 & (u32 - 1)) != 0 || u32 > (1u << 24)) {
                src_fail(s, "invalid general.alignment %u", u32);
                free(name);
                return -1;
            }
            *alignment_out = u32;
        } else if (strcmp(name, "split.no") == 0) {
            uint64_t v64;
            if (is_uint_type(type) || is_int_type(type)) {
                if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
                v64 = u32;
            } else {
                src_fail(s, "split.no must be integral, got type %u", type);
                free(name);
                return -1;
            }
            if (v64 >= 64u) {
                src_fail(s, "split.no %" PRIu64 " exceeds max 63", v64);
                free(name);
                return -1;
            }
            *split_no_out = v64;
        } else if (strcmp(name, "split.count") == 0) {
            uint64_t v64;
            if (is_uint_type(type) || is_int_type(type)) {
                if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
                v64 = u32;
            } else {
                src_fail(s, "split.count must be integral, got type %u", type);
                free(name);
                return -1;
            }
            if (v64 == 0 || v64 > 64u) {
                src_fail(s, "split.count %" PRIu64 " out of range (1..64)", v64);
                free(name);
                return -1;
            }
            *split_count_out = v64;
        } else if (strcmp(name, "split.tensors.count") == 0) {
            /* Total tensors across all splits; cross-checked after merging. */
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            g->split_total_kv = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.block_count") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->block_count = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.context_length") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->context_length = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.embedding_length") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->n_embd = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.vocab_size") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->vocab_size = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.head_count") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->n_head = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.key_length") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->key_length = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.value_length") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->value_length = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.expert_count") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->n_expert = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.expert_used_count") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->n_expert_used = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.expert_shared_count") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->n_expert_shared = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.moe_latent_size") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->moe_latent_size = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.expert_weights_scale") == 0) {
            if (kv_read_f32(s, type, &f32) < 0) { free(name); return -1; }
            ctx.hp->expert_weights_scale = f32;
        } else if (ctx.hp && strcmp(name, "nemochonk.expert_weights_norm") == 0) {
            if (kv_read_f32(s, type, &f32) < 0) { free(name); return -1; }
            ctx.hp->expert_weights_norm = f32;
        } else if (ctx.hp && strcmp(name, "nemochonk.expert_gating_func") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->expert_gating_func = (int32_t)u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.indexer.head_count") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->indexer_n_head = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.indexer.key_length") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->indexer_head_size = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.indexer.top_k") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->indexer_top_k = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.ssm.conv_kernel") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->ssm_conv_kernel = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.ssm.group_count") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->ssm_group_count = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.ssm.state_size") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->ssm_state_size = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.ssm.time_step_rank") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->ssm_time_step_rank = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.ssm.inner_size") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->ssm_inner_size = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.hyper_connection.count") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->hc_count = u32;
        } else if (ctx.hp && strcmp(name, "nemochonk.nextn_predict_layers") == 0) {
            if (kv_read_u32(s, type, &u32) < 0) { free(name); return -1; }
            ctx.hp->nextn_predict_layers = u32;
        } else if (ctx.hp && strcmp(name, "general.sampling.temp") == 0) {
            if (kv_read_f32(s, type, &f32) < 0) { free(name); return -1; }
            ctx.hp->sampling_temp = f32;
        } else if (ctx.hp && strcmp(name, "general.sampling.top_p") == 0) {
            if (kv_read_f32(s, type, &f32) < 0) { free(name); return -1; }
            ctx.hp->sampling_top_p = f32;
        } else if (ctx.hp && strcmp(name, "general.sampling.min_p") == 0) {
            if (kv_read_f32(s, type, &f32) < 0) { free(name); return -1; }
            ctx.hp->sampling_min_p = f32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.layer_norm_rms_epsilon") == 0) {
            if (kv_read_f32(s, type, &f32) < 0) { free(name); return -1; }
            ctx.hp->rms_eps = f32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.layer_norm_epsilon") == 0) {
            if (kv_read_f32(s, type, &f32) < 0) { free(name); return -1; }
            ctx.hp->norm_eps = f32;
        } else if (ctx.hp && strcmp(name, "nemochonk.attention.head_count_kv") == 0) {
            if (parse_int_array(s, ctx.hp->head_count_kv, CHONK_GGUF_MAX_LAYER_DIM, NULL) < 0) {
                free(name);
                return -1;
            }
        } else if (ctx.hp && strcmp(name, "nemochonk.feed_forward_length") == 0) {
            if (parse_int_array(s, ctx.hp->ffn_length, CHONK_GGUF_MAX_LAYER_DIM, NULL) < 0) {
                free(name);
                return -1;
            }
        } else if (ctx.hp && strcmp(name, "nemochonk.expert_feed_forward_length") == 0) {
            if (parse_int_array(s, ctx.hp->exp_ffn_length, CHONK_GGUF_MAX_LAYER_DIM, NULL) < 0) {
                free(name);
                return -1;
            }
        } else {
            handled = 0;
        }

        free(name);

        if (!handled) {
            if (skip_value(s, type) < 0) return -1;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Tensor directory parsing                                            */
/* ------------------------------------------------------------------ */

static int tensor_block_size(uint32_t type, uint64_t *blck, uint64_t *tsz) {
    switch (type) {
        case CHONK_TYPE_F32:   *blck = 1;  *tsz = 4;  return 0;
        case CHONK_TYPE_F16:   *blck = 1;  *tsz = 2;  return 0;
        case CHONK_TYPE_BF16:  *blck = 1;  *tsz = 2;  return 0;
        case CHONK_TYPE_Q8_0:  *blck = 32; *tsz = 34; return 0;
        case CHONK_TYPE_MXFP4: *blck = 32; *tsz = 17; return 0;
        default:               return -1;
    }
}

static int tensors_append(chonk_gguf_t *g, const chonk_tensor_t *t) {
    if (g->n_tensors == g->cap_tensors) {
        size_t ncap = g->cap_tensors ? g->cap_tensors * 2 : 64;
        chonk_tensor_t *nt = (chonk_tensor_t *)realloc(g->tensors, ncap * sizeof(*nt));
        if (!nt) {
            set_err("out of memory growing tensor table");
            return -1;
        }
        g->tensors = nt;
        g->cap_tensors = ncap;
    }
    g->tensors[g->n_tensors] = *t;
    g->n_tensors++;
    return 0;
}

static int parse_tensor_dir(chonk_src_t *s, chonk_gguf_t *g, uint32_t alignment,
                            int32_t split_idx, uint64_t header_tensor_count) {
    /* GGUF v3 carries tensor_count only in the file header; the directory
     * is exactly that many entries. Every entry occupies at least 32 bytes
     * on disk (name-len u64 + n_dims u32 + one u64 dim + type u32 + offset
     * u64), so a count beyond what the remaining bytes can hold is
     * provably malformed. */
    uint64_t n_tensors = header_tensor_count;
    if (n_tensors > (s->size - s->pos) / 32) {
        src_fail(s, "tensor count %" PRIu64 " impossible for remaining %" PRIu64 " bytes",
                 n_tensors, s->size - s->pos);
        return -1;
    }

    /* Pass 1: parse directory entries into a staging array (file_offset
     * temporarily holds the raw GGUF offset relative to the data area). */
    chonk_tensor_t *tmp = NULL;
    size_t tmp_n = 0, tmp_cap = 0;

    for (uint64_t i = 0; i < n_tensors; i++) {
        chonk_tensor_t t;
        memset(&t, 0, sizeof(t));

        if (src_string(s, &t.name) < 0) goto fail;

        uint32_t n_dims;
        if (src_u32(s, &n_dims) < 0) { free(t.name); goto fail; }
        if (n_dims == 0 || n_dims > CHONK_GGUF_MAX_DIMS) {
            src_fail(s, "tensor '%s': invalid n_dims %u", t.name, n_dims);
            free(t.name);
            goto fail;
        }
        t.n_dims = n_dims;

        uint64_t ne_total = 1;
        for (uint32_t d = 0; d < n_dims; d++) {
            uint64_t nd; /* this GGUF variant stores tensor dims as uint64 */
            if (src_u64(s, &nd) < 0) { free(t.name); goto fail; }
            if (nd == 0) {
                src_fail(s, "tensor '%s': zero dimension", t.name);
                free(t.name);
                goto fail;
            }
            if (__builtin_mul_overflow(ne_total, (uint64_t)nd, &ne_total)) {
                src_fail(s, "tensor '%s': element count overflow", t.name);
                free(t.name);
                goto fail;
            }
            t.ne[d] = nd;
        }

        uint32_t type;
        if (src_u32(s, &type) < 0) { free(t.name); goto fail; }
        uint64_t blck, tsz;
        if (tensor_block_size(type, &blck, &tsz) < 0) {
            src_fail(s, "tensor '%s': unknown GGML tensor type %u", t.name, type);
            free(t.name);
            goto fail;
        }
        t.type = type;

        uint64_t offset;
        if (src_u64(s, &offset) < 0) { free(t.name); goto fail; }

        if (ne_total > UINT64_MAX - (blck - 1)) {
            src_fail(s, "tensor '%s': element count overflow", t.name);
            free(t.name);
            goto fail;
        }
        uint64_t nblocks = (ne_total + blck - 1) / blck;
        uint64_t nbytes;
        if (__builtin_mul_overflow(nblocks, tsz, &nbytes)) {
            src_fail(s, "tensor '%s': byte size overflow", t.name);
            free(t.name);
            goto fail;
        }
        t.nbytes = nbytes;
        t.split_idx = split_idx;
        t.file_offset = offset; /* raw until data_offset is known */

        if (tmp_n == tmp_cap) {
            size_t ncap = tmp_cap ? tmp_cap * 2 : 64;
            chonk_tensor_t *nt = (chonk_tensor_t *)realloc(tmp, ncap * sizeof(*nt));
            if (!nt) {
                set_err("out of memory staging tensor directory");
                free(t.name);
                goto fail;
            }
            tmp = nt;
            tmp_cap = ncap;
        }
        tmp[tmp_n++] = t;
    }

    /* Tensor data starts at the next aligned boundary after the directory. */
    uint64_t data_offset = (s->pos + alignment - 1) / alignment * alignment;

    /* Pass 2: verify every payload lies inside this file, then commit. */
    size_t committed = g->n_tensors;
    for (size_t i = 0; i < tmp_n; i++) {
        chonk_tensor_t *t = &tmp[i];
        uint64_t end;
        if (__builtin_add_overflow(data_offset, t->file_offset, &end) ||
            __builtin_add_overflow(end, t->nbytes, &end) ||
            end > s->size) {
            src_fail(s, "tensor '%s': payload [%" PRIu64 ", %" PRIu64 ") exceeds file size %" PRIu64,
                     t->name, data_offset + t->file_offset,
                     data_offset + t->file_offset + t->nbytes, s->size);
            goto fail2;
        }
        t->file_offset = data_offset + t->file_offset;
        if (tensors_append(g, t) < 0) goto fail2;
    }
    free(tmp);

    /* Record split geometry. */
    if (split_idx < 0 || split_idx >= 64) {
        src_fail(s, "invalid split index %d", split_idx);
        return -1;
    }
    if (g->n_split_geo <= (size_t)split_idx) {
        size_t ncap = (size_t)split_idx + 1;
        char    **sp   = (char **)realloc(g->split_paths, ncap * sizeof(*sp));
        uint64_t *fs   = (uint64_t *)realloc(g->split_file_sizes, ncap * sizeof(*fs));
        uint64_t *dofs = (uint64_t *)realloc(g->split_data_offsets, ncap * sizeof(*dofs));
        if (!sp || !fs || !dofs) {
            /* keep whichever succeeded to avoid leaking */
            g->split_paths = sp ? sp : g->split_paths;
            g->split_file_sizes = fs ? fs : g->split_file_sizes;
            g->split_data_offsets = dofs ? dofs : g->split_data_offsets;
            set_err("out of memory for split geometry");
            return -1;
        }
        g->split_paths = sp;
        g->split_file_sizes = fs;
        g->split_data_offsets = dofs;
        for (size_t k = g->n_split_geo; k < ncap; k++) {
            g->split_paths[k] = NULL;
            g->split_file_sizes[k] = 0;
            g->split_data_offsets[k] = 0;
        }
        g->n_split_geo = ncap;
    }
    free(g->split_paths[split_idx]);
    g->split_paths[split_idx] = strdup(s->path);
    if (!g->split_paths[split_idx]) {
        set_err("out of memory duplicating split path");
        return -1;
    }
    g->split_file_sizes[split_idx] = s->size;
    g->split_data_offsets[split_idx] = data_offset;
    return 0;

fail:
    for (size_t i = 0; i < tmp_n; i++) {
        free(tmp[i].name);
    }
    free(tmp);
    return -1;

fail2:
    /* Undo any tensors already committed to g by this directory pass;
     * tmp still owns every staged name, so free them all below. */
    for (size_t k = committed; k < g->n_tensors; k++) {
        free(g->tensors[k].name);
    }
    g->n_tensors = committed;
    goto fail;
}

/* ------------------------------------------------------------------ */
/* Split path construction                                             */
/* ------------------------------------------------------------------ */

/* Build the sibling split path for on-disk index `idx` (1-based) from a path
 * like "...-00001-of-00002.gguf". `expected_cur` is the on-disk index of the
 * file we are deriving from. Returns a malloc'd string or NULL. */
static char *build_sibling_path(const char *path, uint64_t idx, uint64_t expected_cur) {
    /* Find the last "-of-" occurrence. */
    const char *of = strstr(path, "-of-");
    if (!of) return NULL;
    for (const char *p = of; (p = strstr(p + 1, "-of-")) != NULL;) of = p;

    /* Digits immediately before "-of-" form the current split index,
     * preceded by a '-' separator: "...-NNNNN-of-...". */
    const char *dend = of;
    while (dend > path && dend[-1] >= '0' && dend[-1] <= '9') dend--;
    if (dend == of) return NULL;                        /* no digits */
    if (dend == path || dend[-1] != '-') return NULL;   /* need "-NNNNN-of-" */

    size_t width = (size_t)(of - dend);
    if (width > 10) return NULL;

    uint64_t cur = 0;
    for (const char *p = dend; p < of; p++) {
        cur = cur * 10 + (uint64_t)(*p - '0');
    }
    if (cur != expected_cur) return NULL;

    /* Anything >= 10^width cannot be represented in the same width. */
    uint64_t cap = 1;
    for (size_t i = 0; i < width; i++) cap *= 10;
    if (idx >= cap) return NULL;

    size_t prefix_len = (size_t)(dend - path); /* includes the '-' */
    size_t suffix_len = strlen(of);            /* "-of-..." */
    char digits[11];
    int dn = snprintf(digits, sizeof(digits), "%0*llu", (int)width, (unsigned long long)idx);
    if (dn <= 0 || (size_t)dn > width) return NULL;

    char *out = (char *)malloc(prefix_len + (size_t)dn + suffix_len + 1);
    if (!out) return NULL;
    memcpy(out, path, prefix_len);
    memcpy(out + prefix_len, digits, (size_t)dn);
    memcpy(out + prefix_len + (size_t)dn, of, suffix_len + 1);
    return out;
}

/* ------------------------------------------------------------------ */
/* Public API                                                          */
/* ------------------------------------------------------------------ */

static int parse_one_split(chonk_gguf_t *g, const char *path, int32_t split_idx,
                           int apply_hparams, uint32_t *alignment_out,
                           uint64_t *split_no_out, uint64_t *split_count_out) {
    chonk_src_t s = {0};
    *alignment_out = 0;
    *split_no_out = 0;
    *split_count_out = 0;

    if (src_open(&s, path) < 0) return -1;

    uint32_t magic, version;
    if (src_u32(&s, &magic) < 0 || src_u32(&s, &version) < 0) {
        src_close(&s);
        return -1;
    }
    if (magic != CHONK_GGUF_MAGIC) {
        src_fail(&s, "bad magic 0x%08X (expected GGUF)", magic);
        src_close(&s);
        return -1;
    }
    if (version != CHONK_GGUF_VERSION) {
        src_fail(&s, "unsupported GGUF version %u (expected 3)", version);
        src_close(&s);
        return -1;
    }

    /* GGUF v3 layout: magic, version, tensor_count, metadata_kv_count, ... */
    uint64_t header_tensor_count;
    if (src_u64(&s, &header_tensor_count) < 0) {
        src_close(&s);
        return -1;
    }

    uint32_t alignment = 0;
    int rc = -1;

    if (parse_metadata(&s, g, &alignment, split_no_out, split_count_out, apply_hparams) < 0) {
        goto done;
    }
    if (alignment == 0) alignment = 32; /* default when general.alignment absent */

    if (*split_count_out > 0 && *split_no_out >= *split_count_out) {
        src_fail(&s, "split.no %" PRIu64 " >= split.count %" PRIu64,
                 *split_no_out, *split_count_out);
        goto done;
    }
    /* When opening a non-first split of a multi-split model directly, its
     * tensors belong to that split index. */
    int32_t dir_idx = (*split_count_out > 1 && *split_no_out > 0)
                    ? (int32_t)*split_no_out : split_idx;

    if (parse_tensor_dir(&s, g, alignment, dir_idx, header_tensor_count) < 0) goto done;

    *alignment_out = alignment;
    rc = 0;

done:
    src_close(&s);
    return rc;
}

int chonk_gguf_open(const char *path, chonk_gguf_t **out) {
    if (!path || !out) {
        set_err("NULL argument");
        return -1;
    }
    chonk_gguf_err_buf[0] = '\0';

    chonk_gguf_t *g = (chonk_gguf_t *)calloc(1, sizeof(*g));
    if (!g) {
        set_err("out of memory");
        return -1;
    }
    g->split_count_kv = 1;

    uint32_t alignment = 0;
    uint64_t split_no = 0, split_count = 1;

    if (parse_one_split(g, path, 0, 1, &alignment, &split_no, &split_count) < 0) {
        chonk_gguf_free(g);
        return -1;
    }

    g->split_count_kv = split_count;
    g->n_splits = split_count > 0 ? (size_t)split_count : 1;

    if (split_count > 1 && split_no == 0) {
        for (uint64_t i = 1; i < split_count; i++) {
            /* On-disk split indices are 1-based: "-0000N-of-0000M". */
            char *sib = build_sibling_path(path, i + 1, split_no + 1);
            if (!sib) {
                set_err("%s: cannot derive sibling split path for index %" PRIu64, path, i);
                chonk_gguf_free(g);
                return -1;
            }
            uint32_t sib_align = 0;
            uint64_t sib_no = 0, sib_count = 1;
            if (parse_one_split(g, sib, (int32_t)i, 0, &sib_align, &sib_no, &sib_count) < 0) {
                free(sib);
                chonk_gguf_free(g);
                return -1;
            }
            free(sib);
            if (sib_no != i) {
                set_err("%s: sibling split.no %" PRIu64 " != expected %" PRIu64, path, sib_no, i);
                chonk_gguf_free(g);
                return -1;
            }
        }
    }

    /* Cross-check total tensor count when the metadata declares it. */
    if (g->split_total_kv > 0 && g->n_tensors != (size_t)g->split_total_kv) {
        set_err("%s: merged tensor count %zu != split.tensors.count %" PRIu32,
                path, g->n_tensors, g->split_total_kv);
        chonk_gguf_free(g);
        return -1;
    }

    *out = g;
    return 0;
}

void chonk_gguf_free(chonk_gguf_t *g) {
    if (!g) return;
    for (size_t i = 0; i < g->n_tensors; i++) {
        free(g->tensors[i].name);
    }
    free(g->tensors);
    if (g->split_paths) {
        for (size_t i = 0; i < g->n_split_geo; i++) {
            free(g->split_paths[i]);
        }
        free(g->split_paths);
    }
    free(g->split_file_sizes);
    free(g->split_data_offsets);
    free(g);
}

const chonk_tensor_t *chonk_gguf_find_tensor(const chonk_gguf_t *g, const char *name) {
    if (!g || !name) return NULL;
    for (size_t i = 0; i < g->n_tensors; i++) {
        if (strcmp(g->tensors[i].name, name) == 0) {
            return &g->tensors[i];
        }
    }
    return NULL;
}