#include "chonk_contract.h"

#include <stdio.h>
#include <string.h>

const char *chonk_contract_openai_finish_reason(chonk_finish_reason_t reason,
                                                bool has_tool_calls) {
    if (reason == CHONK_FINISH_LENGTH) return "length";
    if (has_tool_calls) return "tool_calls";
    return "stop";
}

const char *chonk_contract_anthropic_stop_reason(chonk_finish_reason_t reason,
                                                 bool has_tool_use,
                                                 bool matched_stop_seq) {
    if (reason == CHONK_FINISH_LENGTH) return "max_tokens";
    if (matched_stop_seq) return "stop_sequence";
    if (has_tool_use) return "tool_use";
    return "end_turn";
}

chonk_contract_error_info_t chonk_contract_cause_info(chonk_finish_cause_t cause) {
    switch (cause) {
        case CHONK_CAUSE_PROMPT_TOO_LONG:
            return (chonk_contract_error_info_t){
                400, "Bad Request", "invalid_request_error",
                "invalid_request_error", "context_length_exceeded",
                "prompt is too long"
            };
        case CHONK_CAUSE_IMAGE_FAILED:
            return (chonk_contract_error_info_t){
                400, "Bad Request", "invalid_request_error",
                "invalid_request_error", "invalid_image",
                "image embedding failed"
            };
        case CHONK_CAUSE_KV_EXHAUSTED:
            return (chonk_contract_error_info_t){
                503, "Service Unavailable", "overloaded_error",
                "overloaded_error", "kv_cache_exhausted",
                "KV cache exhausted: no free pages left for this request"
            };
        case CHONK_CAUSE_OOM:
            return (chonk_contract_error_info_t){
                500, "Internal Server Error", "server_error", "api_error",
                "out_of_memory", "out of memory"
            };
        case CHONK_CAUSE_FORWARD_FAILED:
            return (chonk_contract_error_info_t){
                500, "Internal Server Error", "server_error", "api_error",
                "inference_error", "model forward pass failed"
            };
        case CHONK_CAUSE_NONE:
            return (chonk_contract_error_info_t){
                500, "Internal Server Error", "server_error", "api_error",
                "inference_error", "internal error"
            };
        default:
            return (chonk_contract_error_info_t){
                500, "Internal Server Error", "server_error", "api_error",
                "inference_error", "model forward pass failed"
            };
    }
}

/* Every append leaves room for the final NUL. */
static bool contract_app(char *buf, size_t cap, size_t *off, const char *s) {
    size_t len = strlen(s);
    if (*off >= cap || len >= cap - *off) return false;
    memcpy(buf + *off, s, len);
    *off += len;
    return true;
}

static bool contract_app_escaped(char *buf, size_t cap, size_t *off,
                                 const char *s) {
    static const char hex[] = "0123456789abcdef";
    const unsigned char *p = (const unsigned char *)s;

    for (; *p != '\0'; ++p) {
        const char *replacement = NULL;
        switch (*p) {
            case '"':  replacement = "\\\""; break;
            case '\\': replacement = "\\\\"; break;
            case '\b': replacement = "\\b";  break;
            case '\f': replacement = "\\f";  break;
            case '\n': replacement = "\\n";  break;
            case '\r': replacement = "\\r";  break;
            case '\t': replacement = "\\t";  break;
            default: break;
        }
        if (replacement != NULL) {
            if (!contract_app(buf, cap, off, replacement)) return false;
        } else if (*p < 0x20u) {
            char escaped[6] = {'\\', 'u', '0', '0', hex[*p >> 4], hex[*p & 0x0f]};
            if (*off >= cap || sizeof(escaped) >= cap - *off) return false;
            memcpy(buf + *off, escaped, sizeof(escaped));
            *off += sizeof(escaped);
        } else {
            if (*off >= cap || cap - *off < 2) return false;
            buf[(*off)++] = (char)*p;
        }
    }
    return true;
}

static size_t contract_finish(char *buf, size_t off, bool ok) {
    if (!ok) {
        buf[0] = '\0';
        return 0;
    }
    buf[off] = '\0';
    return off;
}

static size_t format_openai_error(char *buf, size_t cap, const char *type,
                                  const char *code, const char *message) {
    if (type == NULL) type = "";
    if (message == NULL) message = "";

    size_t off = 0;
    bool ok = contract_app(buf, cap, &off, "{\"error\":{\"message\":\"");
    ok = ok && contract_app_escaped(buf, cap, &off, message);
    ok = ok && contract_app(buf, cap, &off, "\",\"type\":\"");
    ok = ok && contract_app_escaped(buf, cap, &off, type);
    ok = ok && contract_app(buf, cap, &off, "\"");
    if (code != NULL && code[0] != '\0') {
        ok = ok && contract_app(buf, cap, &off, ",\"code\":\"");
        ok = ok && contract_app_escaped(buf, cap, &off, code);
        ok = ok && contract_app(buf, cap, &off, "\"");
    }
    ok = ok && contract_app(buf, cap, &off, "}}");
    return contract_finish(buf, off, ok);
}

static size_t format_anthropic_error(char *buf, size_t cap, const char *type,
                                     const char *message) {
    if (type == NULL) type = "";
    if (message == NULL) message = "";

    size_t off = 0;
    bool ok = contract_app(buf, cap, &off,
                           "{\"type\":\"error\",\"error\":{\"type\":\"");
    ok = ok && contract_app_escaped(buf, cap, &off, type);
    ok = ok && contract_app(buf, cap, &off, "\",\"message\":\"");
    ok = ok && contract_app_escaped(buf, cap, &off, message);
    ok = ok && contract_app(buf, cap, &off, "\"}}");
    return contract_finish(buf, off, ok);
}

size_t chonk_contract_format_openai_error(char *buf, size_t cap,
                                          const char *type, const char *code,
                                          const char *message) {
    if (buf == NULL || cap == 0) return 0;
    return format_openai_error(buf, cap, type, code, message);
}

size_t chonk_contract_format_anthropic_error(char *buf, size_t cap,
                                             const char *type,
                                             const char *message) {
    if (buf == NULL || cap == 0) return 0;
    return format_anthropic_error(buf, cap, type, message);
}

size_t chonk_contract_format_openai_ctx_error(char *buf, size_t cap,
                                              uint32_t n_prompt,
                                              uint32_t max_ctx) {
    if (buf == NULL || cap == 0) return 0;
    int n = snprintf(buf, cap,
                     "{\"error\":{\"message\":\"prompt is too long: %u tokens > "
                     "%u maximum\",\"type\":\"invalid_request_error\","
                     "\"code\":\"context_length_exceeded\",\"n_prompt_tokens\":%u,"
                     "\"n_ctx\":%u}}",
                     (unsigned)n_prompt, (unsigned)max_ctx,
                     (unsigned)n_prompt, (unsigned)max_ctx);
    if (n < 0 || (size_t)n >= cap) {
        buf[0] = '\0';
        return 0;
    }
    return (size_t)n;
}

size_t chonk_contract_format_anthropic_ctx_error(char *buf, size_t cap,
                                                 uint32_t n_prompt,
                                                 uint32_t max_ctx) {
    if (buf == NULL || cap == 0) return 0;
    int n = snprintf(buf, cap,
                     "{\"type\":\"error\",\"error\":{\"type\":"
                     "\"invalid_request_error\",\"message\":\"prompt is too long: "
                     "%u tokens > %u maximum\"}}",
                     (unsigned)n_prompt, (unsigned)max_ctx);
    if (n < 0 || (size_t)n >= cap) {
        buf[0] = '\0';
        return 0;
    }
    return (size_t)n;
}

size_t chonk_contract_format_openai_sse_error(char *buf, size_t cap,
                                              chonk_finish_cause_t cause,
                                              const char *detail) {
    if (buf == NULL || cap == 0) return 0;
    chonk_contract_error_info_t info = chonk_contract_cause_info(cause);
    const char *message = (detail != NULL && detail[0] != '\0') ? detail : info.message;

    size_t off = 0;
    if (!contract_app(buf, cap, &off, "data: ")) {
        buf[0] = '\0';
        return 0;
    }
    size_t body_len = format_openai_error(buf + off, cap - off, info.oai_type,
                                          info.code, message);
    if (body_len == 0) {
        buf[0] = '\0';
        return 0;
    }
    off += body_len;
    bool ok = contract_app(buf, cap, &off, "\n\ndata: [DONE]\n\n");
    return contract_finish(buf, off, ok);
}

size_t chonk_contract_format_anthropic_sse_error(char *buf, size_t cap,
                                                 chonk_finish_cause_t cause,
                                                 const char *detail) {
    if (buf == NULL || cap == 0) return 0;
    chonk_contract_error_info_t info = chonk_contract_cause_info(cause);
    const char *message = (detail != NULL && detail[0] != '\0') ? detail : info.message;

    size_t off = 0;
    if (!contract_app(buf, cap, &off, "event: error\ndata: ")) {
        buf[0] = '\0';
        return 0;
    }
    size_t body_len = format_anthropic_error(buf + off, cap - off, info.anth_type,
                                             message);
    if (body_len == 0) {
        buf[0] = '\0';
        return 0;
    }
    off += body_len;
    bool ok = contract_app(buf, cap, &off, "\n\n");
    return contract_finish(buf, off, ok);
}
