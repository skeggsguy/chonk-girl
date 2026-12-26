/*
 * chonk_chat.h — Mistral Tekken v15 chat template renderer + streaming
 * reasoning/tool-call output parser for chonky-girl.
 */
#ifndef CHONK_CHAT_H
#define CHONK_CHAT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include <json-c/json.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct chonk_chat_render_opts {
    const char  *reasoning_effort; /* NULL => "high"; valid: "low", "high", "max" */
    json_object *json_schema;      /* optional schema for MODEL_SETTINGS          */
    bool         add_bos;          /* false when tokenizer prepends BOS           */
} chonk_chat_render_opts_t;

/*
 * Render an OpenAI-format messages JSON array + optional tools JSON array into
 * a newly malloc'd Tekken v15 prompt string (caller frees).
 * Matches goldens/chat_templates.json byte-for-byte.
 * Returns 0 on success, -1 on error.
 */
int chonk_chat_render_openai(json_object                    *messages,
                             json_object                    *tools,
                             const chonk_chat_render_opts_t *opts,
                             char                          **out_prompt,
                             size_t                         *out_len);

/*
 * Resolve Anthropic `/v1/messages` thinking + reasoning effort parameters.
 *
 * Priority for `out_effort`:
 *   1. `thinking.type == "disabled"` => "low" (thinking_enabled=false, budget=0)
 *   2. Explicit effort string: `output_config.effort` ->
 *      `chat_template_kwargs.reasoning_effort` -> `reasoning_effort` ->
 *      `reasoning.effort`
 *   3. Fallback when `thinking.type == "enabled"` and `budget_tokens > 0`:
 *      <= 2048 => "low", >= 16384 => "max", else "high"
 *   4. Default: "high"
 *
 * `*out_effort` points either to a static literal or a string owned by `req_obj`.
 */
void chonk_chat_resolve_anthropic_thinking(json_object *req_obj,
                                           const char **out_effort,
                                           bool        *out_thinking_enabled,
                                           uint32_t    *out_thinking_budget);

/*
 * Convert an Anthropic /v1/messages request (system + messages + tools) into
 * an OpenAI-normalized messages+tools pair and render to Tekken v15 prompt.
 * Resolves Anthropic `thinking` and explicit effort fields via
 * chonk_chat_resolve_anthropic_thinking(). Returns 0 on success, -1 on error.
 */
int chonk_chat_render_anthropic(json_object *req_obj,
                                char       **out_prompt,
                                size_t      *out_len,
                                bool        *out_thinking_enabled,
                                uint32_t    *out_thinking_budget);

/* ------------------------------------------------------------------ */
/* Streaming output parser: splits raw model text into:                */
/*   - CHONK_EVT_THINKING        (inside THINK..[/THINK])              */
/*   - CHONK_EVT_TEXT            (assistant visible content)           */
/*   - CHONK_EVT_TOOL_START      (new tool call name + generated id)   */
/*   - CHONK_EVT_TOOL_ARGS_DELTA (incremental JSON argument bytes)     */
/* Handles control tags split across arbitrary token boundaries!       */
/* ------------------------------------------------------------------ */

typedef enum {
    CHONK_EVT_THINKING        = 0,
    CHONK_EVT_TEXT            = 1,
    CHONK_EVT_TOOL_START      = 2,
    CHONK_EVT_TOOL_ARGS_DELTA = 3,
} chonk_chat_evt_type_t;

typedef void (*chonk_chat_evt_cb)(chonk_chat_evt_type_t type,
                                  uint32_t              tool_index,
                                  const char           *tool_id,
                                  const char           *tool_name,
                                  const char           *data,
                                  size_t                len,
                                  void                 *user);

typedef enum {
    CHONK_PSTATE_TEXT      = 0,
    CHONK_PSTATE_THINK     = 1,
    CHONK_PSTATE_TOOL_NAME = 2,
    CHONK_PSTATE_TOOL_ARGS = 3,
} chonk_chat_pstate_t;

typedef struct chonk_chat_stream {
    chonk_chat_pstate_t state;
    char                pend[32];    /* tag lookahead buffer */
    size_t              pend_len;
    char                tool_name[256];
    size_t              tool_name_len;
    char                tool_id[64];
    uint32_t            tool_count;
    bool                has_tool_calls;
    chonk_chat_evt_cb   cb;
    void               *user;
} chonk_chat_stream_t;

void chonk_chat_stream_init(chonk_chat_stream_t *st, chonk_chat_evt_cb cb, void *user);
void chonk_chat_stream_push(chonk_chat_stream_t *st, const char *utf8, size_t len);
void chonk_chat_stream_flush(chonk_chat_stream_t *st);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_CHAT_H */
