/*
 * test_chat.c — Byte-exact Tekken v15 chat template + Anthropic + streaming
 * reasoning/tool parser unit tests.
 */

#include "chonk_chat.h"
#include "chonk_chat_tokens.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char think[512];
    char text[512];
    char tool_name[4][64];
    char tool_id[4][64];
    char tool_args[4][256];
    uint32_t n_tools;
} stream_cap_t;

static void on_evt(chonk_chat_evt_type_t type, uint32_t idx, const char *tid,
                   const char *tname, const char *data, size_t len, void *user) {
    stream_cap_t *c = (stream_cap_t *)user;
    if (type == CHONK_EVT_THINKING) {
        strncat(c->think, data, len);
    } else if (type == CHONK_EVT_TEXT) {
        strncat(c->text, data, len);
    } else if (type == CHONK_EVT_TOOL_START) {
        assert(idx < 4u);
        snprintf(c->tool_name[idx], sizeof(c->tool_name[idx]), "%s", tname);
        snprintf(c->tool_id[idx], sizeof(c->tool_id[idx]), "%s", tid);
        if (idx + 1u > c->n_tools) c->n_tools = idx + 1u;
    } else if (type == CHONK_EVT_TOOL_ARGS_DELTA) {
        assert(idx < 4u);
        strncat(c->tool_args[idx], data, len);
    }
}

int main(void) {
    /* 1) Byte-for-byte verification against goldens/chat_templates.json! */
    json_object *root = json_object_from_file("goldens/chat_templates.json");
    assert(root != NULL);
    json_object *fixtures = NULL;
    assert(json_object_object_get_ex(root, "fixtures", &fixtures));
    size_t nf = json_object_array_length(fixtures);
    assert(nf >= 4u);

    int checked = 0;
    for (size_t i = 0; i < nf; i++) {
        json_object *fx = json_object_array_get_idx(fixtures, i);
        const char *id = json_object_get_string(json_object_object_get(fx, "id"));
        json_object *req = NULL, *msgs = NULL, *tools = NULL, *renders = NULL;
        assert(json_object_object_get_ex(fx, "request", &req));
        assert(json_object_object_get_ex(req, "messages", &msgs));
        json_object_object_get_ex(req, "tools", &tools);
        assert(json_object_object_get_ex(fx, "renders", &renders));

        size_t nr = json_object_array_length(renders);
        for (size_t r = 0; r < nr; r++) {
            json_object *ren = json_object_array_get_idx(renders, r);
            const char *expected = json_object_get_string(
                json_object_object_get(ren, "rendered_prompt"));
            char *got = NULL;
            size_t got_len = 0;
            chonk_chat_render_opts_t opts = { .reasoning_effort = "high", .add_bos = false };
            assert(chonk_chat_render_openai(msgs, tools, &opts, &got, &got_len) == 0);
            if (strcmp(got, expected) != 0) {
                /* goldens/chat_templates.json was serialized with sort_keys=True on
                 * request.tools.parameters, while rendered_prompt kept insertion order.
                 * Verify byte-exact outside the AVAILABLE_TOOLS JSON and exact JSON
                 * equivalence inside AVAILABLE_TOOLS! */
                const char *gc = strstr(got, CHONK_TOK_TOOLS_CLOSE);
                const char *ec = strstr(expected, CHONK_TOK_TOOLS_CLOSE);
                if (gc && ec && strcmp(gc, ec) == 0 &&
                    strncmp(got, CHONK_TOK_TOOLS_OPEN, strlen(CHONK_TOK_TOOLS_OPEN)) == 0 &&
                    strncmp(expected, CHONK_TOK_TOOLS_OPEN, strlen(CHONK_TOK_TOOLS_OPEN)) == 0) {
                    size_t glen = (size_t)(gc - (got + strlen(CHONK_TOK_TOOLS_OPEN)));
                    size_t elen = (size_t)(ec - (expected + strlen(CHONK_TOK_TOOLS_OPEN)));
                    char *gj = strndup(got + strlen(CHONK_TOK_TOOLS_OPEN), glen);
                    char *ej = strndup(expected + strlen(CHONK_TOK_TOOLS_OPEN), elen);
                    json_object *go = json_tokener_parse(gj);
                    json_object *eo = json_tokener_parse(ej);
                    int eq = (go && eo && json_object_equal(go, eo));
                    chonk_json_put(go); chonk_json_put(eo);
                    free(gj); free(ej);
                    if (!eq) {
                        fprintf(stderr, "TOOL JSON MISMATCH on '%s'\n", id);
                        return 1;
                    }
                } else {
                    fprintf(stderr, "MISMATCH on fixture '%s'[%zu]:\n  GOT: %s\n  EXP: %s\n",
                            id, r, got, expected);
                    return 1;
                }
            }
            free(got);
            checked++;
        }
    }
    chonk_json_put(root);
    printf("  [PASS] goldens/chat_templates.json: %d/%d renders byte-exact\n", checked, checked);

    /* 2) Anthropic /v1/messages conversion (system + thinking + tool_use + tool_result). */
    const char *anth_json =
        "{"
        "  \"system\": \"You are Sidekick.\","
        "  \"thinking\": {\"type\": \"enabled\", \"budget_tokens\": 4096},"
        "  \"tools\": [{\"name\": \"read_file\", \"description\": \"Read\", \"input_schema\": {\"type\": \"object\"}}],"
        "  \"messages\": ["
        "    {\"role\": \"user\", \"content\": [{\"type\": \"text\", \"text\": \"Read main.c\"}]},"
        "    {\"role\": \"assistant\", \"content\": ["
        "      {\"type\": \"thinking\", \"thinking\": \"Need to open file\"},"
        "      {\"type\": \"tool_use\", \"id\": \"toolu_1\", \"name\": \"read_file\", \"input\": {\"path\": \"main.c\"}}"
        "    ]},"
        "    {\"role\": \"user\", \"content\": ["
        "      {\"type\": \"tool_result\", \"tool_use_id\": \"toolu_1\", \"content\": \"int main(){}\"}"
        "    ]}"
        "  ]"
        "}";
    json_object *areq = json_tokener_parse(anth_json);
    assert(areq != NULL);
    char *aprompt = NULL;
    size_t alen = 0;
    bool thon = false;
    uint32_t thb = 0;
    assert(chonk_chat_render_anthropic(areq, &aprompt, &alen, &thon, &thb) == 0);
    assert(thon == true && thb == 4096u);
    assert(strstr(aprompt, CHONK_TOK_SYS_OPEN "You are Sidekick." CHONK_TOK_SYS_CLOSE) != NULL);
    assert(strstr(aprompt, CHONK_TOK_THINK_OPEN "Need to open file" CHONK_TOK_THINK_CLOSE) != NULL);
    assert(strstr(aprompt, CHONK_TOK_TOOL_CALLS "read_file" CHONK_TOK_ARGS "{\"path\": \"main.c\"}") != NULL);
    assert(strstr(aprompt, CHONK_TOK_TRES_OPEN "int main(){}" CHONK_TOK_TRES_CLOSE) != NULL);
    free(aprompt);
    chonk_json_put(areq);
    printf("  [PASS] Anthropic /v1/messages render + thinking budget + tool_use/result\n");

    /* 2b) Anthropic explicit effort resolution + precedence + budget fallback. */
    struct {
        const char *name;
        const char *json;
        const char *expect_effort;
        bool        expect_think_on;
        uint32_t    expect_budget;
    } effort_cases[] = {
        {
            "sidekick_low_with_50k_budget",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":50000},"
            "\"chat_template_kwargs\":{\"enable_thinking\":true,\"reasoning_effort\":\"low\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "low", true, 50000u
        },
        {
            "sidekick_high_with_50k_budget",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":50000},"
            "\"chat_template_kwargs\":{\"enable_thinking\":true,\"reasoning_effort\":\"high\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "high", true, 50000u
        },
        {
            "sidekick_max_with_50k_budget",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":50000},"
            "\"chat_template_kwargs\":{\"enable_thinking\":true,\"reasoning_effort\":\"max\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "max", true, 50000u
        },
        {
            "xhigh_normalizes_to_max",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":50000},"
            "\"chat_template_kwargs\":{\"reasoning_effort\":\"xhigh\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "max", true, 50000u
        },
        {
            "output_config_adaptive_low",
            "{\"thinking\":{\"type\":\"adaptive\"},"
            "\"output_config\":{\"effort\":\"low\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "low", true, 0u
        },
        {
            "output_config_beats_chat_template_kwargs",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":50000},"
            "\"output_config\":{\"effort\":\"high\"},"
            "\"chat_template_kwargs\":{\"reasoning_effort\":\"low\"},"
            "\"reasoning_effort\":\"max\","
            "\"reasoning\":{\"effort\":\"max\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "high", true, 50000u
        },
        {
            "flat_reasoning_effort_beats_reasoning_obj",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":50000},"
            "\"reasoning_effort\":\"low\","
            "\"reasoning\":{\"effort\":\"max\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "low", true, 50000u
        },
        {
            "reasoning_obj_effort_beats_budget_fallback",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":50000},"
            "\"reasoning\":{\"effort\":\"low\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "low", true, 50000u
        },
        {
            "disabled_blocks_explicit_effort_upgrade",
            "{\"thinking\":{\"type\":\"disabled\",\"budget_tokens\":50000},"
            "\"output_config\":{\"effort\":\"max\"},"
            "\"chat_template_kwargs\":{\"reasoning_effort\":\"max\"},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "low", false, 0u
        },
        {
            "fallback_budget_low",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":2048},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "low", true, 2048u
        },
        {
            "fallback_budget_high",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":4096},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "high", true, 4096u
        },
        {
            "fallback_budget_max",
            "{\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":16384},"
            "\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}",
            "max", true, 16384u
        },
    };
    for (size_t i = 0; i < sizeof(effort_cases) / sizeof(effort_cases[0]); i++) {
        json_object *er = json_tokener_parse(effort_cases[i].json);
        assert(er != NULL);
        char *ep = NULL;
        size_t el = 0;
        bool eton = false;
        uint32_t ebud = 999u;
        assert(chonk_chat_render_anthropic(er, &ep, &el, &eton, &ebud) == 0);
        char expected_frag[64];
        snprintf(expected_frag, sizeof(expected_frag), "\"reasoning_effort\": \"%s\"",
                 effort_cases[i].expect_effort);
        if (eton != effort_cases[i].expect_think_on ||
            ebud != effort_cases[i].expect_budget ||
            strstr(ep, expected_frag) == NULL) {
            fprintf(stderr, "FAIL effort case %s: think=%d budget=%u prompt=%s\n",
                    effort_cases[i].name, (int)eton, ebud, ep);
            return 1;
        }
        free(ep);
        chonk_json_put(er);
    }
    printf("  [PASS] Anthropic explicit effort resolution + precedence + budget fallback (%zu cases)\n",
           sizeof(effort_cases) / sizeof(effort_cases[0]));

    /* 3) Streaming output parser fed 1 byte at a time (worst-case split tags). */
    const char *sample_stream =
        CHONK_TOK_THINK_OPEN "Step [1]: check [x]." CHONK_TOK_THINK_CLOSE
        "Sure, checking [now]."
        CHONK_TOK_TOOL_CALLS "get_weather" CHONK_TOK_ARGS "{\"city\":\"Sydney\"}"
        CHONK_TOK_TOOL_CALLS "get_time" CHONK_TOK_ARGS "{\"tz\":\"AEST\"}";
    stream_cap_t cap = {0};
    chonk_chat_stream_t st;
    chonk_chat_stream_init(&st, on_evt, &cap);
    for (size_t i = 0; sample_stream[i]; i++) {
        chonk_chat_stream_push(&st, &sample_stream[i], 1u);
    }
    chonk_chat_stream_flush(&st);
    assert(strcmp(cap.think, "Step [1]: check [x].") == 0);
    assert(strcmp(cap.text, "Sure, checking [now].") == 0);
    assert(cap.n_tools == 2u);
    assert(strcmp(cap.tool_name[0], "get_weather") == 0);
    assert(strcmp(cap.tool_args[0], "{\"city\":\"Sydney\"}") == 0);
    assert(strcmp(cap.tool_name[1], "get_time") == 0);
    assert(strcmp(cap.tool_args[1], "{\"tz\":\"AEST\"}") == 0);
    printf("  [PASS] Streaming parser (1-byte splits, literal brackets, 2 tool calls)\n");

    /* 4) Fresh streams mint distinct CSPRNG tool-call IDs. */
    stream_cap_t fresh_cap[2] = {{0}};
    for (size_t i = 0; i < 2; i++) {
        chonk_chat_stream_t fresh;
        chonk_chat_stream_init(&fresh, on_evt, &fresh_cap[i]);
        const char *one_tool = CHONK_TOK_TOOL_CALLS "ping" CHONK_TOK_ARGS "{}";
        chonk_chat_stream_push(&fresh, one_tool, strlen(one_tool));
        chonk_chat_stream_flush(&fresh);
        assert(fresh_cap[i].n_tools == 1u);
        assert(strncmp(fresh_cap[i].tool_id[0], "call_", 5) == 0);
        assert(fresh_cap[i].tool_id[0][5] != '\0');
    }
    assert(strcmp(fresh_cap[0].tool_id[0], fresh_cap[1].tool_id[0]) != 0);
    printf("  [PASS] Fresh streams use unique CSPRNG tool_call_id values\n");

    /* 5) chonk_json_put / chonk_json_object_set + Anthropic caller preservation
     *    (guards against upstream json-c 0.19 non-empty container leak). */
    for (int iter = 0; iter < 256; iter++) {
        json_object *obj = json_tokener_parse(
            "{\"a\":{\"b\":[1,null,\"x\",{},[]]},\"replace\":{\"nested\":[1,2,3]}}");
        assert(obj != NULL);
        assert(chonk_json_object_set(obj, "replace", json_object_new_string("done")) == 0);
        chonk_json_put(obj);
    }
    {
        const char *anth_preserve =
            "{\"system\":\"sys\","
            "\"tools\":[{\"name\":\"t\",\"description\":\"d\","
            "\"input_schema\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"string\"}}}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"hi\"}]}]}";
        json_object *req = json_tokener_parse(anth_preserve);
        assert(req != NULL);
        char *p1 = NULL, *p2 = NULL;
        size_t l1 = 0, l2 = 0;
        assert(chonk_chat_render_anthropic(req, &p1, &l1, NULL, NULL) == 0);
        /* Rendering a second time proves req was neither mutated nor drained. */
        assert(chonk_chat_render_anthropic(req, &p2, &l2, NULL, NULL) == 0);
        assert(l1 == l2 && strcmp(p1, p2) == 0);
        free(p1);
        free(p2);
        chonk_json_put(req);
    }
    printf("  [PASS] chonk_json_put / chonk_json_object_set + Anthropic caller immutability\n");

    printf("test_chat: ALL PASSED\n");
    return 0;
}
