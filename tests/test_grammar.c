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

    /* 3) Random fuzz test (5,000 byte sequences, no crash/UB). */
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
    printf("test_grammar: ALL PASSED\n");
    return 0;
}
