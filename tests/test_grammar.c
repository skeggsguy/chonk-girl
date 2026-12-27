/*
 * test_grammar.c — Tier 1 JSON-Schema Grammar FSM unit + fuzz tests.
 */

#include "chonk_grammar.h"

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static bool accepts(const chonk_grammar_t *g, const char *s) {
    chonk_gram_state_t st;
    chonk_grammar_init_state(g, &st);
    if (!chonk_grammar_advance_bytes(g, &st, (const uint8_t *)s, strlen(s))) return false;
    return chonk_grammar_is_complete(&st);
}

int main(void) {
    /* 1) OpenCode Zod-style strict object schema (required, enum, array, additionalProperties:false). */
    const char *zod_sch =
        "{"
        "  \"type\": \"object\","
        "  \"additionalProperties\": false,"
        "  \"required\": [\"path\", \"mode\"],"
        "  \"properties\": {"
        "    \"path\": {\"type\": \"string\"},"
        "    \"mode\": {\"type\": \"string\", \"enum\": [\"read\", \"read_write\", \"append\"]},"
        "    \"limit\": {\"type\": \"integer\"},"
        "    \"tags\": {\"type\": \"array\", \"items\": {\"type\": \"string\"}}"
        "  }"
        "}";
    json_object *js = json_tokener_parse(zod_sch);
    assert(js != NULL);
    chonk_grammar_t *g = chonk_grammar_compile(js);
    assert(g != NULL);

    assert(accepts(g, "{\"path\":\"src/main.c\",\"mode\":\"read_write\",\"limit\":42,\"tags\":[\"a\",\"b\"]}"));
    assert(accepts(g, "{\"mode\":\"read\",\"path\":\"foo\\\"bar\\n\"}"));
    assert(!accepts(g, "{\"path\":\"src/main.c\"}")); /* missing required 'mode' */
    assert(!accepts(g, "{\"path\":\"src/main.c\",\"mode\":\"invalid\"}")); /* bad enum */
    assert(!accepts(g, "{\"path\":\"src/main.c\",\"mode\":\"read\",\"extra\":1}")); /* additionalProperties:false */
    assert(!accepts(g, "{\"path\":\"src/main.c\",\"mode\":\"read\",\"limit\":3.14}")); /* float for integer */
    assert(!accepts(g, "{\"path\":\"src/main.c\",\"mode\":\"read\",}")); /* trailing comma */
    assert(!accepts(g, "{\"path\":\"a\",\"path\":\"b\",\"mode\":\"read\"}")); /* duplicate key */
    assert(!accepts(g, "      {\"path\":\"a\",\"mode\":\"read\"}")); /* whitespace run cap > 4 */

    /* Snapshot & rollback exactness (MTP). */
    chonk_gram_state_t st, snap;
    chonk_grammar_init_state(g, &st);
    const char *pfx = "{\"path\":\"ok\",";
    assert(chonk_grammar_advance_bytes(g, &st, (const uint8_t *)pfx, strlen(pfx)));
    snap = st;
    assert(!chonk_grammar_advance_bytes(g, &st, (const uint8_t *)"\"bad\":1}", 8));
    assert(memcmp(&st, &snap, sizeof(st)) == 0); /* unchanged on reject! */
    assert(chonk_grammar_advance_bytes(g, &st, (const uint8_t *)"\"mode\":\"append\"}", 16));
    assert(chonk_grammar_is_complete(&st));

    /* Vocab mask builder smoke check. */
    const uint8_t *pieces[4] = {
        (const uint8_t *)"{", (const uint8_t *)"[", (const uint8_t *)"abc", (const uint8_t *)"}"
    };
    uint16_t plens[4] = { 1, 1, 3, 1 };
    uint8_t mask[5] = {0};
    chonk_grammar_init_state(g, &st);
    uint32_t al = chonk_grammar_build_mask(g, &st, pieces, plens, 4u, 4, mask);
    assert(al == 1u && mask[0] == 1 && mask[1] == 0 && mask[2] == 0 && mask[3] == 0);

    chonk_grammar_free(g);
    json_object_put(js);
    printf("  [PASS] Zod strict schema + required + enum + snapshot/rollback + mask\n");

    /* 2) anyOf first-byte collision + $ref/$defs resolution! */
    const char *anyof_sch =
        "{"
        "  \"$defs\": {"
        "    \"A\": {\"type\": \"object\", \"additionalProperties\": false, \"required\": [\"a\"], \"properties\": {\"a\": {\"type\": \"integer\"}}},"
        "    \"B\": {\"type\": \"object\", \"additionalProperties\": false, \"required\": [\"b\"], \"properties\": {\"b\": {\"type\": \"string\"}}}"
        "  },"
        "  \"anyOf\": [{\"$ref\": \"#/$defs/A\"}, {\"$ref\": \"#/$defs/B\"}]"
        "}";
    json_object *js2 = json_tokener_parse(anyof_sch);
    chonk_grammar_t *g2 = chonk_grammar_compile(js2);
    assert(g2 != NULL);
    assert(accepts(g2, "{\"a\": 123}"));
    assert(accepts(g2, "{\"b\": \"hello\"}"));
    assert(!accepts(g2, "{\"a\": \"wrong\"}"));
    assert(!accepts(g2, "{\"b\": 999}"));
    assert(!accepts(g2, "{\"c\": 1}"));

    /* 3) Depth-aware pretty printing, typeless enums, and long keys. */
    const char *nested_sch =
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"object\",\"properties\":{"
        "\"b\":{\"type\":\"object\",\"properties\":{\"c\":{\"type\":\"integer\"}}}}}}}";
    json_object *nested_js = json_tokener_parse(nested_sch);
    assert(nested_js != NULL);
    chonk_grammar_t *nested = chonk_grammar_compile(nested_js);
    assert(nested != NULL);
    assert(accepts(nested,
        "{\n  \"a\": {\n    \"b\": {\n      \"c\": 2\n    }\n  }\n}"));
    assert(accepts(nested,
        "{\n    \"a\": {\n        \"b\": {\n            \"c\": 2\n        }\n    }\n}"));
    chonk_grammar_free(nested);
    json_object_put(nested_js);

    json_object *enum_js = json_tokener_parse("{\"enum\":[1,2,3]}");
    assert(enum_js != NULL);
    chonk_grammar_t *enum_gram = chonk_grammar_compile(enum_js);
    assert(enum_gram != NULL);
    assert(accepts(enum_gram, "2"));
    assert(!accepts(enum_gram, "4"));
    assert(!accepts(enum_gram, "\"2\""));
    chonk_grammar_free(enum_gram);
    json_object_put(enum_js);

    json_object *mixed_js = json_tokener_parse("{\"enum\":[true,false,null,1,\"auto\"]}");
    assert(mixed_js != NULL);
    chonk_grammar_t *mixed = chonk_grammar_compile(mixed_js);
    assert(mixed != NULL);
    assert(accepts(mixed, "true") && accepts(mixed, "null") && accepts(mixed, "\"auto\""));
    assert(!accepts(mixed, "falsex") && !accepts(mixed, "2"));
    chonk_grammar_free(mixed);
    json_object_put(mixed_js);

    char long_key[101];
    memset(long_key, 'k', 100);
    long_key[100] = '\0';
    char long_sch[512];
    snprintf(long_sch, sizeof(long_sch),
             "{\"type\":\"object\",\"additionalProperties\":false,\"required\":[\"%s\"],\"properties\":{\"%s\":{\"type\":\"string\"}}}",
             long_key, long_key);
    json_object *long_js = json_tokener_parse(long_sch);
    assert(long_js != NULL);
    chonk_grammar_t *long_gram = chonk_grammar_compile(long_js);
    assert(long_gram != NULL);
    char long_json[256];
    snprintf(long_json, sizeof(long_json), "{\"%s\":\"value\"}", long_key);
    assert(accepts(long_gram, long_json));
    chonk_grammar_free(long_gram);
    json_object_put(long_js);
    printf("  [PASS] pretty JSON + typeless/mixed enums + 100-byte property key\n");

    /* 4) Random fuzz test (5,000 byte sequences, no crash/UB). */
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int iter = 0; iter < 5000; iter++) {
        chonk_gram_state_t fst;
        chonk_grammar_init_state(g2, &fst);
        uint8_t buf[32];
        for (int k = 0; k < 32; k++) {
            rng ^= rng >> 12; rng ^= rng << 25; rng ^= rng >> 27;
            buf[k] = (uint8_t)(rng & 0x7Fu);
        }
        (void)chonk_grammar_advance_bytes(g2, &fst, buf, 32u);
    }
    chonk_grammar_free(g2);
    json_object_put(js2);
    printf("  [PASS] anyOf first-byte collision + $ref/$defs + 5000x fuzz\n");

    /* 5) >512-node overflow with anyOf/type-array must fail cleanly (NULL, no OOB). */
    {
        json_object *root = json_object_new_object();
        json_object_object_add(root, "type", json_object_new_string("object"));
        json_object *props = json_object_new_object();
        /* 200 properties x (1 anyOf + 3 children) = 800 > MAX_NODES (512). */
        for (int p = 0; p < 200; p++) {
            char key[16];
            snprintf(key, sizeof(key), "p%d", p);
            json_object *prop = json_object_new_object();
            json_object *arr = json_object_new_array();
            json_object_array_add(arr, json_object_new_string("string"));
            json_object_array_add(arr, json_object_new_string("integer"));
            json_object_array_add(arr, json_object_new_string("null"));
            json_object_object_add(prop, "type", arr);
            json_object_object_add(props, key, prop);
        }
        json_object_object_add(root, "properties", props);
        chonk_grammar_t *overflow = chonk_grammar_compile(root);
        assert(overflow == NULL);
        json_object_put(root);
        printf("  [PASS] >512-node schema rejected cleanly (NULL, no OOB)\n");
    }

    printf("test_grammar: ALL PASSED\n");
    return 0;
}
