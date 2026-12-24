/*
 * chonk_grammar.h — Compact JSON-Schema Grammar FSM for chonky-girl.
 *
 * Enforces valid JSON conforming to a JSON Schema (OpenAI response_format
 * json_schema/json_object and OpenCode/Sidekick Zod tool schemas), with:
 *   - CHONK_MAX_TOOLS = 256, CHONK_MAX_TOOL_NAME = 192
 *   - object (properties, required, additionalProperties), array (items),
 *     string (enum), integer, number, boolean, null, anyOf/oneOf, $ref/$defs
 *   - depth-aware whitespace cap (prevents infinite whitespace loops)
 *   - O(1) POD state snapshot/rollback for MTP speculative decoding
 *   - multi-branch frontier tracking (handles anyOf first-byte collisions!)
 */
#ifndef CHONK_GRAMMAR_H
#define CHONK_GRAMMAR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <json-c/json.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CHONK_MAX_TOOLS     256u
#define CHONK_MAX_TOOL_NAME 192u
#define CHONK_GRAM_MAX_DEPTH 24u
#define CHONK_GRAM_MAX_BRANCHES 16u

typedef struct chonk_grammar chonk_grammar_t;

/* Compact POD frame on the JSON parser stack (no heap pointers -> O(1) copy!). */
typedef enum {
    CHONK_GF_VALUE = 0,     /* expecting any value matching node_id */
    CHONK_GF_STR,           /* inside "..." (esc/uhex substate)     */
    CHONK_GF_ENUM_STR,      /* inside enum literal "..."            */
    CHONK_GF_NUM,           /* inside JSON number / integer         */
    CHONK_GF_LIT,           /* inside literal true/false/null       */
    CHONK_GF_OBJ_START,     /* just saw '{', expect key or '}'      */
    CHONK_GF_OBJ_KEY,       /* reading object property key string   */
    CHONK_GF_OBJ_COLON,     /* expect ':'                           */
    CHONK_GF_OBJ_AFTER_VAL, /* expect ',' or '}'                    */
    CHONK_GF_ARR_START,     /* just saw '[', expect elem or ']'     */
    CHONK_GF_ARR_AFTER_VAL, /* expect ',' or ']'                    */
} chonk_gram_frame_kind_t;

typedef struct chonk_gram_frame {
    uint16_t node_id;
    uint8_t  kind;
    uint8_t  sub;        /* substate (escape/num phase/lit pos)     */
    uint16_t key_len;    /* matched key buffer length               */
    uint16_t enum_idx;   /* active enum candidate index             */
    uint64_t seen_mask;  /* bitmask of seen properties (<=64 props) */
    char     key_buf[64];/* current object key being parsed         */
} chonk_gram_frame_t;

typedef struct chonk_gram_branch {
    uint8_t            depth;
    uint8_t            ws_run;   /* consecutive whitespace bytes (depth-aware cap) */
    bool               accepted; /* root value fully parsed                        */
    chonk_gram_frame_t stack[CHONK_GRAM_MAX_DEPTH];
} chonk_gram_branch_t;

/* Full snapshot-able FSM state (multi-branch frontier handles anyOf collisions). */
typedef struct chonk_gram_state {
    uint8_t             n_branches;
    chonk_gram_branch_t branches[CHONK_GRAM_MAX_BRANCHES];
} chonk_gram_state_t;

/* Compile a JSON Schema (json_object *) into an immutable grammar table.
 * NULL schema compiles to generic valid JSON (object or array). */
chonk_grammar_t *chonk_grammar_compile(json_object *schema);
void             chonk_grammar_free(chonk_grammar_t *g);

/* Initialize state to the start of the grammar. */
void chonk_grammar_init_state(const chonk_grammar_t *g, chonk_gram_state_t *st);

/* Test / advance state by one byte or byte slice. Returns true if at least one
 * branch remains alive; on false, *st is left unchanged. */
bool chonk_grammar_advance_bytes(const chonk_grammar_t *g, chonk_gram_state_t *st,
                                 const uint8_t *bytes, size_t len);

/* True if any active branch has reached a complete valid JSON document. */
bool chonk_grammar_is_complete(const chonk_gram_state_t *st);

/* Fast token-vocabulary mask builder: given decoded token byte pieces
 * (piece_ptrs[i], piece_lens[i]) and eos_id, sets mask[i] = 1 iff token i can
 * validly advance the grammar (and mask[eos_id] = is_complete).
 * Returns number of allowed tokens (always >= 1 if grammar is alive). */
uint32_t chonk_grammar_build_mask(const chonk_grammar_t *g,
                                  const chonk_gram_state_t *st,
                                  const uint8_t *const *piece_ptrs,
                                  const uint16_t *piece_lens,
                                  uint32_t vocab_size,
                                  int32_t eos_id,
                                  uint8_t *out_mask);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_GRAMMAR_H */
