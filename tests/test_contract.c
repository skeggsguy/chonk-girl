#include "chonk_contract.h"

#include <assert.h>
#include <json-c/json.h>
#include <stdio.h>
#include <string.h>

static struct json_object *parse_obj(const char *text) {
    struct json_object *root = json_tokener_parse(text);
    assert(root != NULL);
    assert(json_object_is_type(root, json_type_object));
    return root;
}

static struct json_object *field(struct json_object *obj, const char *name) {
    struct json_object *value = NULL;
    assert(json_object_object_get_ex(obj, name, &value));
    assert(value != NULL);
    return value;
}

static void assert_string_field(struct json_object *obj, const char *name,
                                const char *expected) {
    struct json_object *value = field(obj, name);
    assert(json_object_is_type(value, json_type_string));
    assert(strcmp(json_object_get_string(value), expected) == 0);
}

static void assert_int_field(struct json_object *obj, const char *name,
                             int64_t expected) {
    struct json_object *value = field(obj, name);
    assert(json_object_is_type(value, json_type_int));
    assert(json_object_get_int64(value) == expected);
}

static void test_finish_reason_precedence(void) {
    assert(strcmp(chonk_contract_openai_finish_reason(CHONK_FINISH_LENGTH, true),
                  "length") == 0);
    assert(strcmp(chonk_contract_openai_finish_reason(CHONK_FINISH_LENGTH, false),
                  "length") == 0);
    assert(strcmp(chonk_contract_openai_finish_reason(CHONK_FINISH_STOP, true),
                  "tool_calls") == 0);
    assert(strcmp(chonk_contract_openai_finish_reason(CHONK_FINISH_STOP, false),
                  "stop") == 0);
    assert(strcmp(chonk_contract_openai_finish_reason(CHONK_FINISH_EOS, true),
                  "tool_calls") == 0);
    assert(strcmp(chonk_contract_openai_finish_reason(CHONK_FINISH_ERROR, false),
                  "stop") == 0);

    assert(strcmp(chonk_contract_anthropic_stop_reason(CHONK_FINISH_LENGTH, true, true),
                  "max_tokens") == 0);
    assert(strcmp(chonk_contract_anthropic_stop_reason(CHONK_FINISH_LENGTH, false, false),
                  "max_tokens") == 0);
    assert(strcmp(chonk_contract_anthropic_stop_reason(CHONK_FINISH_LENGTH, true, false),
                  "max_tokens") == 0);
    assert(strcmp(chonk_contract_anthropic_stop_reason(CHONK_FINISH_STOP, true, true),
                  "stop_sequence") == 0);
    assert(strcmp(chonk_contract_anthropic_stop_reason(CHONK_FINISH_STOP, false, true),
                  "stop_sequence") == 0);
    assert(strcmp(chonk_contract_anthropic_stop_reason(CHONK_FINISH_STOP, true, false),
                  "tool_use") == 0);
    assert(strcmp(chonk_contract_anthropic_stop_reason(CHONK_FINISH_STOP, false, false),
                  "end_turn") == 0);
    printf("test_contract: finish-reason precedence PASS\n");
}

static void assert_info_equal(chonk_contract_error_info_t actual,
                              chonk_contract_error_info_t expected) {
    assert(actual.http_status == expected.http_status);
    assert(strcmp(actual.http_reason, expected.http_reason) == 0);
    assert(strcmp(actual.oai_type, expected.oai_type) == 0);
    assert(strcmp(actual.anth_type, expected.anth_type) == 0);
    assert(strcmp(actual.code, expected.code) == 0);
    assert(strcmp(actual.message, expected.message) == 0);
    assert(actual.http_reason[0] != '\0');
    assert(actual.oai_type[0] != '\0');
    assert(actual.anth_type[0] != '\0');
    assert(actual.code[0] != '\0');
    assert(actual.message[0] != '\0');
}

static void test_cause_mappings(void) {
    struct cause_expectation {
        chonk_finish_cause_t cause;
        chonk_contract_error_info_t info;
    };
    const struct cause_expectation expected[] = {
        {CHONK_CAUSE_NONE,
         {500, "Internal Server Error", "server_error", "api_error",
          "inference_error", "internal error"}},
        {CHONK_CAUSE_PROMPT_TOO_LONG,
         {400, "Bad Request", "invalid_request_error", "invalid_request_error",
          "context_length_exceeded", "prompt is too long"}},
        {CHONK_CAUSE_KV_EXHAUSTED,
         {503, "Service Unavailable", "overloaded_error", "overloaded_error",
          "kv_cache_exhausted", "KV cache exhausted: no free pages left for this request"}},
        {CHONK_CAUSE_FORWARD_FAILED,
         {500, "Internal Server Error", "server_error", "api_error",
          "inference_error", "model forward pass failed"}},
        {CHONK_CAUSE_IMAGE_FAILED,
         {400, "Bad Request", "invalid_request_error", "invalid_request_error",
          "invalid_image", "image embedding failed"}},
        {CHONK_CAUSE_OOM,
         {500, "Internal Server Error", "server_error", "api_error",
          "out_of_memory", "out of memory"}}
    };

    for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
        assert_info_equal(chonk_contract_cause_info(expected[i].cause), expected[i].info);
    }
    assert_info_equal(chonk_contract_cause_info((chonk_finish_cause_t)99), expected[3].info);
    printf("test_contract: cause mappings PASS\n");
}

static void test_ctx_error_payloads(void) {
    char buf[512];
    size_t n = chonk_contract_format_openai_ctx_error(buf, sizeof(buf), 205000u, 200000u);
    assert(n > 0 && n == strlen(buf));
    struct json_object *root = parse_obj(buf);
    struct json_object *error = field(root, "error");
    assert_string_field(error, "type", "invalid_request_error");
    assert_string_field(error, "code", "context_length_exceeded");
    assert_string_field(error, "message",
                        "prompt is too long: 205000 tokens > 200000 maximum");
    assert_int_field(error, "n_prompt_tokens", 205000);
    assert_int_field(error, "n_ctx", 200000);
    json_object_put(root);

    n = chonk_contract_format_anthropic_ctx_error(buf, sizeof(buf), 205000u, 200000u);
    assert(n > 0 && n == strlen(buf));
    root = parse_obj(buf);
    assert_string_field(root, "type", "error");
    error = field(root, "error");
    assert_string_field(error, "type", "invalid_request_error");
    assert_string_field(error, "message",
                        "prompt is too long: 205000 tokens > 200000 maximum");
    json_object_put(root);
    printf("test_contract: context-overflow payloads PASS\n");
}

static struct json_object *parse_sse_body(const char *payload) {
    const char *start = strstr(payload, "data: ");
    assert(start != NULL);
    start += strlen("data: ");
    const char *end = strstr(start, "\n\n");
    assert(end != NULL);
    size_t len = (size_t)(end - start);
    assert(len < 512);
    char json[512];
    memcpy(json, start, len);
    json[len] = '\0';
    return parse_obj(json);
}

static bool ends_with(const char *text, const char *suffix) {
    size_t text_len = strlen(text);
    size_t suffix_len = strlen(suffix);
    return text_len >= suffix_len &&
           strcmp(text + text_len - suffix_len, suffix) == 0;
}

static void test_sse_error_framing(void) {
    char buf[1024];
    size_t n = chonk_contract_format_openai_sse_error(buf, sizeof(buf),
                                                      CHONK_CAUSE_KV_EXHAUSTED, NULL);
    assert(n > 0 && n == strlen(buf));
    assert(strncmp(buf, "data: ", 6) == 0);
    assert(ends_with(buf, "data: [DONE]\n\n"));
    assert(strstr(buf, "finish_reason") == NULL);
    struct json_object *root = parse_sse_body(buf);
    struct json_object *error = field(root, "error");
    assert_string_field(error, "type", "overloaded_error");
    assert_string_field(error, "code", "kv_cache_exhausted");
    assert_string_field(error, "message",
                        "KV cache exhausted: no free pages left for this request");
    json_object_put(root);

    n = chonk_contract_format_anthropic_sse_error(buf, sizeof(buf),
                                                  CHONK_CAUSE_IMAGE_FAILED,
                                                  "bad \"image\"\n");
    assert(n > 0 && n == strlen(buf));
    assert(strncmp(buf, "event: error\ndata: ", 19) == 0);
    assert(ends_with(buf, "\n\n"));
    assert(strstr(buf, "message_stop") == NULL);
    root = parse_sse_body(buf);
    assert_string_field(root, "type", "error");
    error = field(root, "error");
    assert_string_field(error, "type", "invalid_request_error");
    assert_string_field(error, "message", "bad \"image\"\n");
    json_object_put(root);
    printf("test_contract: SSE error framing PASS\n");
}

static void test_error_escaping(void) {
    const char message[] = "q\"b\\s\n\r\t\b\f\x01\x1f end";
    char buf[1024];

    size_t n = chonk_contract_format_openai_error(buf, sizeof(buf), "server_error",
                                                  "inference_error", message);
    assert(n > 0 && n == strlen(buf));
    assert(strstr(buf, "\\\"") != NULL);
    assert(strstr(buf, "\\\\") != NULL);
    assert(strstr(buf, "\\n") != NULL);
    assert(strstr(buf, "\\t") != NULL);
    assert(strstr(buf, "\\u0001") != NULL);
    assert(strstr(buf, "\\u001f") != NULL);
    struct json_object *root = parse_obj(buf);
    struct json_object *error = field(root, "error");
    assert_string_field(error, "message", message);
    assert_string_field(error, "type", "server_error");
    assert_string_field(error, "code", "inference_error");
    json_object_put(root);

    n = chonk_contract_format_anthropic_error(buf, sizeof(buf), "overloaded_error",
                                              message);
    assert(n > 0 && n == strlen(buf));
    root = parse_obj(buf);
    assert_string_field(root, "type", "error");
    error = field(root, "error");
    assert_string_field(error, "type", "overloaded_error");
    assert_string_field(error, "message", message);
    json_object_put(root);

    n = chonk_contract_format_openai_error(buf, sizeof(buf), "ty\"pe", "co\\de",
                                           message);
    assert(n > 0);
    root = parse_obj(buf);
    error = field(root, "error");
    assert_string_field(error, "type", "ty\"pe");
    assert_string_field(error, "code", "co\\de");
    assert_string_field(error, "message", message);
    json_object_put(root);

    n = chonk_contract_format_openai_error(buf, sizeof(buf), "server_error", NULL,
                                           message);
    assert(n > 0);
    root = parse_obj(buf);
    error = field(root, "error");
    struct json_object *code = NULL;
    assert(!json_object_object_get_ex(error, "code", &code));
    json_object_put(root);
    printf("test_contract: JSON escaping PASS\n");
}

static void test_error_truncation(void) {
    const size_t caps[] = {0, 1, 2, 16, 48};
    const char message[] = "a fairly long message that cannot fit in a tiny buffer";

    for (size_t i = 0; i < sizeof(caps) / sizeof(caps[0]); ++i) {
        char buf[256];
        size_t cap = caps[i];

#define CHECK_TRUNC(expression)                                                     \
        do {                                                                        \
            memset(buf, 0xAA, sizeof(buf));                                         \
            size_t written = (expression);                                           \
            assert(written == 0);                                                    \
            if (cap == 0) {                                                          \
                for (size_t j = 0; j < sizeof(buf); ++j)                            \
                    assert((unsigned char)buf[j] == 0xAA);                           \
            } else {                                                                 \
                assert(buf[0] == '\0');                                              \
                for (size_t j = cap; j < sizeof(buf); ++j)                          \
                    assert((unsigned char)buf[j] == 0xAA);                           \
            }                                                                        \
        } while (0)

        CHECK_TRUNC(chonk_contract_format_openai_error(
            buf, cap, "server_error", "inference_error", message));
        CHECK_TRUNC(chonk_contract_format_anthropic_error(
            buf, cap, "server_error", message));
        CHECK_TRUNC(chonk_contract_format_openai_ctx_error(buf, cap, 205000u, 200000u));
        CHECK_TRUNC(chonk_contract_format_anthropic_ctx_error(buf, cap, 205000u, 200000u));
        CHECK_TRUNC(chonk_contract_format_openai_sse_error(
            buf, cap, CHONK_CAUSE_KV_EXHAUSTED, message));
        CHECK_TRUNC(chonk_contract_format_anthropic_sse_error(
            buf, cap, CHONK_CAUSE_IMAGE_FAILED, message));
#undef CHECK_TRUNC
    }

    char full[512];
    size_t n = chonk_contract_format_openai_error(full, sizeof(full), "server_error",
                                                  "inference_error", message);
    assert(n > 0 && n + 2 < sizeof(full));
    char exact[512];
    memset(exact, 0xAA, sizeof(exact));
    size_t exact_n = chonk_contract_format_openai_error(exact, n + 1, "server_error",
                                                        "inference_error", message);
    assert(exact_n == n);
    assert(exact[n] == '\0');
    assert((unsigned char)exact[n + 1] == 0xAA);
    printf("test_contract: truncation and guard bytes PASS\n");
}

int main(void) {
    test_finish_reason_precedence();
    test_cause_mappings();
    test_ctx_error_payloads();
    test_sse_error_framing();
    test_error_escaping();
    test_error_truncation();
    printf("test_contract: ALL PASS\n");
    return 0;
}
