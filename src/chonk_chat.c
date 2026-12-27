/*
 * chonk_chat.c — Mistral Tekken v15 chat template renderer + streaming
 * reasoning/tool-call parser for chonky-girl.
 */

#include "chonk_chat.h"
#include "chonk_chat_tokens.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* Dynamic string builder                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    char  *data;
    size_t len;
    size_t cap;
    bool   oom;
} sbuf_t;

static void sb_reserve(sbuf_t *b, size_t extra) {
    if (b->oom) return;
    if (b->len + extra + 1u <= b->cap) return;
    size_t ncap = b->cap ? b->cap * 2u : 1024u;
    while (ncap < b->len + extra + 1u) ncap *= 2u;
    char *nd = (char *)realloc(b->data, ncap);
    if (!nd) { b->oom = true; return; }
    b->data = nd;
    b->cap  = ncap;
}

static void sb_put(sbuf_t *b, const char *s, size_t n) {
    if (b->oom || n == 0) return;
    sb_reserve(b, n);
    if (b->oom) return;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
}

static void sb_puts(sbuf_t *b, const char *s) {
    if (s) sb_put(b, s, strlen(s));
}

static void sb_putc(sbuf_t *b, char c) {
    sb_put(b, &c, 1u);
}

/* Python/Jinja `tojson` style serializer: `", "` and `": "` separators,
 * preserving key insertion order of json-c objects. */
static void sb_json_escaped(sbuf_t *b, const char *s) {
    sb_putc(b, '"');
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        unsigned char c = *p;
        switch (c) {
            case '"':  sb_puts(b, "\\\""); break;
            case '\\': sb_puts(b, "\\\\"); break;
            case '\b': sb_puts(b, "\\b");  break;
            case '\f': sb_puts(b, "\\f");  break;
            case '\n': sb_puts(b, "\\n");  break;
            case '\r': sb_puts(b, "\\r");  break;
            case '\t': sb_puts(b, "\\t");  break;
            default:
                if (c < 0x20u) {
                    char tmp[8];
                    snprintf(tmp, sizeof(tmp), "\\u%04x", c);
                    sb_puts(b, tmp);
                } else {
                    sb_putc(b, (char)c);
                }
        }
    }
    sb_putc(b, '"');
}

static void sb_tojson(sbuf_t *b, json_object *obj) {
    if (!obj || json_object_is_type(obj, json_type_null)) {
        sb_puts(b, "null");
        return;
    }
    switch (json_object_get_type(obj)) {
        case json_type_boolean:
            sb_puts(b, json_object_get_boolean(obj) ? "true" : "false");
            break;
        case json_type_int: {
            char tmp[32];
            snprintf(tmp, sizeof(tmp), "%lld", (long long)json_object_get_int64(obj));
            sb_puts(b, tmp);
            break;
        }
        case json_type_double: {
            const char *s = json_object_to_json_string_ext(obj, JSON_C_TO_STRING_PLAIN);
            sb_puts(b, s ? s : "0");
            break;
        }
        case json_type_string:
            sb_json_escaped(b, json_object_get_string(obj));
            break;
        case json_type_array: {
            sb_putc(b, '[');
            size_t n = json_object_array_length(obj);
            for (size_t i = 0; i < n; i++) {
                if (i > 0) sb_puts(b, ", ");
                sb_tojson(b, json_object_array_get_idx(obj, i));
            }
            sb_putc(b, ']');
            break;
        }
        case json_type_object: {
            sb_putc(b, '{');
            bool first = true;
            json_object_object_foreach(obj, k, v) {
                if (!first) sb_puts(b, ", ");
                first = false;
                sb_json_escaped(b, k);
                sb_puts(b, ": ");
                sb_tojson(b, v);
            }
            sb_putc(b, '}');
            break;
        }
        default:
            sb_puts(b, "null");
            break;
    }
}

static const char *obj_str(json_object *o, const char *key) {
    json_object *v = NULL;
    if (!o || !json_object_object_get_ex(o, key, &v) || !v) return NULL;
    if (!json_object_is_type(v, json_type_string)) return NULL;
    return json_object_get_string(v);
}

static const char *nested_obj_str(json_object *o, const char *parent, const char *key) {
    json_object *sub = NULL;
    if (!o || !json_object_object_get_ex(o, parent, &sub) || !sub ||
        !json_object_is_type(sub, json_type_object)) {
        return NULL;
    }
    return obj_str(sub, key);
}

void chonk_chat_resolve_anthropic_thinking(json_object *req_obj,
                                           const char **out_effort,
                                           bool        *out_thinking_enabled,
                                           uint32_t    *out_thinking_budget) {
    bool think_on = true;
    uint32_t budget = 0;
    const char *effort = "high";
    bool explicit_enabled = false;

    json_object *th = NULL;
    if (req_obj && json_object_object_get_ex(req_obj, "thinking", &th) && th &&
        json_object_is_type(th, json_type_object)) {
        const char *tt = obj_str(th, "type");
        if (tt && strcmp(tt, "disabled") == 0) {
            think_on = false;
            effort = "low";
        } else if (tt && strcmp(tt, "enabled") == 0) {
            think_on = true;
            explicit_enabled = true;
            json_object *bt = NULL;
            if (json_object_object_get_ex(th, "budget_tokens", &bt) && bt) {
                int64_t bv = json_object_get_int64(bt);
                if (bv > 0) budget = (uint32_t)bv;
            }
        }
    }

    if (think_on && req_obj) {
        const char *explicit_effort = nested_obj_str(req_obj, "output_config", "effort");
        if (!explicit_effort || !explicit_effort[0]) {
            explicit_effort = nested_obj_str(req_obj, "chat_template_kwargs", "reasoning_effort");
        }
        if (!explicit_effort || !explicit_effort[0]) {
            explicit_effort = obj_str(req_obj, "reasoning_effort");
        }
        if (!explicit_effort || !explicit_effort[0]) {
            explicit_effort = nested_obj_str(req_obj, "reasoning", "effort");
        }
        if (explicit_effort && explicit_effort[0]) {
            effort = explicit_effort;
        } else if (explicit_enabled && budget > 0) {
            effort = (budget <= 2048u) ? "low"
                     : (budget >= 16384u) ? "max"
                                          : "high";
        }
    }

    if (out_effort)           *out_effort           = effort;
    if (out_thinking_enabled) *out_thinking_enabled = think_on;
    if (out_thinking_budget)  *out_thinking_budget  = budget;
}

static size_t rstrip_spaces_len(const char *s, size_t n) {
    while (n > 0 && s[n - 1u] == ' ') n--;
    return n;
}

typedef struct {
    bool        text;
    bool        img_first;
    const char *img_marker;
} render_ns_t;

static void render_content(sbuf_t *b, json_object *msg, const char *role,
                           render_ns_t *ns, bool strip) {
    json_object *c = NULL;
    if (!json_object_object_get_ex(msg, "content", &c) || !c ||
        json_object_is_type(c, json_type_null)) {
        return;
    }
    const char *sep = ns->text ? "\n\n" : "";

    if (json_object_is_type(c, json_type_string)) {
        const char *s = json_object_get_string(c);
        size_t slen = s ? strlen(s) : 0;
        if (slen == 0) return;
        bool is_ut = (strcmp(role, "user") == 0 || strcmp(role, "tool") == 0);
        if (is_ut && strstr(s, "<__media_") != NULL) {
            if (ns->img_first && slen >= 3 && strcmp(s + slen - 3, "__>") == 0) {
                const char *mpos = strstr(s, "<__media_");
                slen = (size_t)(mpos - s);
            }
            if (slen >= 9 && strncmp(s, "<__media_", 9) == 0) sep = "";
            if (slen > 0) {
                sb_puts(b, sep);
                sb_put(b, s, slen);
                ns->text = !(slen >= 3 && strncmp(s + slen - 3, "__>", 3) == 0);
            }
        } else {
            sb_puts(b, sep);
            sb_put(b, s, strip ? rstrip_spaces_len(s, slen) : slen);
            ns->text = true;
        }
        return;
    }

    if (json_object_is_type(c, json_type_array)) {
        size_t n = json_object_array_length(c);
        int last_txt = -1;
        if (strip) {
            for (size_t i = 0; i < n; i++) {
                json_object *p = json_object_array_get_idx(c, i);
                const char *pt = obj_str(p, "type");
                const char *tx = obj_str(p, "text");
                if (pt && strcmp(pt, "text") == 0 && tx && tx[0]) last_txt = (int)i;
            }
        }
        bool is_ut = (strcmp(role, "user") == 0 || strcmp(role, "tool") == 0);
        for (size_t i = 0; i < n; i++) {
            json_object *p = json_object_array_get_idx(c, i);
            const char *pt = obj_str(p, "type");
            if (!pt) continue;
            if (strcmp(pt, "text") == 0) {
                const char *tx = obj_str(p, "text");
                if (tx && tx[0]) {
                    size_t tl = strlen(tx);
                    sb_puts(b, sep);
                    sb_put(b, tx, ((int)i == last_txt) ? rstrip_spaces_len(tx, tl) : tl);
                    sep = "";
                    ns->text = true;
                }
            } else if (is_ut && (strcmp(pt, "image") == 0 ||
                                 strcmp(pt, "image_url") == 0 ||
                                 strcmp(pt, "media_marker") == 0)) {
                if (!ns->img_first) {
                    const char *mk = (strcmp(pt, "media_marker") == 0)
                                         ? obj_str(p, "text")
                                         : CHONK_TOK_IMG;
                    sb_puts(b, mk ? mk : CHONK_TOK_IMG);
                    sep = "";
                    ns->text = false;
                }
            } else if (strcmp(pt, "thinking") == 0 && strcmp(role, "assistant") == 0) {
                const char *th = obj_str(p, "thinking");
                sb_puts(b, CHONK_TOK_THINK_OPEN);
                if (th) sb_puts(b, th);
                sep = "";
                ns->text = false;
                json_object *cl = NULL;
                bool closed = true;
                if (json_object_object_get_ex(p, "closed", &cl) && cl) {
                    closed = json_object_get_boolean(cl);
                }
                if (closed) sb_puts(b, CHONK_TOK_THINK_CLOSE);
            }
        }
    }
}

/* Emit tool definition in exact golden key order:
 * {"type": "function", "function": {"name": ..., "description": ..., "parameters": ...}} */
static void render_tools(sbuf_t *b, json_object *tools) {
    if (!tools || !json_object_is_type(tools, json_type_array)) return;
    size_t n = json_object_array_length(tools);
    if (n == 0) return;

    sb_puts(b, CHONK_TOK_TOOLS_OPEN);
    sb_putc(b, '[');
    for (size_t i = 0; i < n; i++) {
        if (i > 0) sb_puts(b, ", ");
        json_object *t = json_object_array_get_idx(tools, i);
        json_object *fn = NULL;
        if (!json_object_object_get_ex(t, "function", &fn) || !fn) fn = t;
        const char *name = obj_str(fn, "name");
        const char *desc = obj_str(fn, "description");
        json_object *params = NULL;
        json_object_object_get_ex(fn, "parameters", &params);

        sb_puts(b, "{\"type\": \"function\", \"function\": {\"name\": ");
        sb_json_escaped(b, name ? name : "");
        sb_puts(b, ", \"description\": ");
        sb_json_escaped(b, desc ? desc : "");
        sb_puts(b, ", \"parameters\": ");
        if (params && !json_object_is_type(params, json_type_null)) {
            sb_tojson(b, params);
        } else {
            sb_puts(b, "{}");
        }
        sb_puts(b, "}}");
    }
    sb_putc(b, ']');
    sb_puts(b, CHONK_TOK_TOOLS_CLOSE);
}

int chonk_chat_render_openai(json_object                    *messages,
                             json_object                    *tools,
                             const chonk_chat_render_opts_t *opts,
                             char                          **out_prompt,
                             size_t                         *out_len) {
    if (!messages || !json_object_is_type(messages, json_type_array) || !out_prompt) {
        return -1;
    }
    const char *effort = (opts && opts->reasoning_effort && opts->reasoning_effort[0])
                             ? opts->reasoning_effort
                             : "high";
    if (strcmp(effort, "off") == 0 || strcmp(effort, "none") == 0 ||
        strcmp(effort, "minimal") == 0) {
        effort = "low";
    } else if (strcmp(effort, "xhigh") == 0) {
        effort = "max";
    } else if (strcmp(effort, "low") != 0 && strcmp(effort, "high") != 0 &&
               strcmp(effort, "max") != 0) {
        effort = "high";
    }

    sbuf_t b = {0};
    if (opts && opts->add_bos) sb_puts(&b, CHONK_TOK_BOS);

    size_t n_msg = json_object_array_length(messages);
    bool first_user = true;
    render_ns_t ns = { false, false, CHONK_TOK_IMG };
    int strip_idx = -1;

    /* Track tool call IDs from the most recent assistant run for tool-result ordering. */
    json_object *pending_calls[256];
    size_t n_pending_calls = 0;
    json_object *pending_results[256];
    size_t n_pending_results = 0;

    for (size_t idx = 0; idx < n_msg; idx++) {
        json_object *msg = json_object_array_get_idx(messages, idx);
        const char *role = obj_str(msg, "role");
        if (!role) { free(b.data); return -1; }
        if (strcmp(role, "developer") == 0) role = "system";

        const char *prev_role = (idx > 0) ? obj_str(json_object_array_get_idx(messages, idx - 1u), "role") : NULL;
        const char *next_role = (idx + 1u < n_msg) ? obj_str(json_object_array_get_idx(messages, idx + 1u), "role") : NULL;
        if (prev_role && strcmp(prev_role, "developer") == 0) prev_role = "system";
        if (next_role && strcmp(next_role, "developer") == 0) next_role = "system";

        bool is_first = (idx == 0) || (prev_role && strcmp(prev_role, role) != 0);
        bool is_last  = (idx + 1u == n_msg) || (next_role && strcmp(next_role, role) != 0);

        if (is_first || strcmp(role, "system") == 0) ns.text = false;

        /* Scan consecutive run for user/assistant image-move & trailing-space strip rules. */
        if (is_first && (strcmp(role, "user") == 0 || strcmp(role, "assistant") == 0)) {
            size_t n_img = 0, n_text = 0;
            bool last_img = false, has_think = false;
            int run_strip = -1;
            const char *img_mk = CHONK_TOK_IMG;

            for (size_t mi = idx; mi < n_msg; mi++) {
                json_object *m = json_object_array_get_idx(messages, mi);
                const char *mr = obj_str(m, "role");
                if (!mr || strcmp(mr, role) != 0) break;
                if (obj_str(m, "reasoning_content") || obj_str(m, "reasoning")) has_think = true;
                json_object *mc = NULL;
                if (json_object_object_get_ex(m, "content", &mc) && mc) {
                    if (json_object_is_type(mc, json_type_string)) {
                        const char *s = json_object_get_string(mc);
                        if (s && s[0]) {
                            n_text++;
                            run_strip = (int)mi;
                            last_img = false;
                        }
                    } else if (json_object_is_type(mc, json_type_array)) {
                        size_t np = json_object_array_length(mc);
                        for (size_t pi = 0; pi < np; pi++) {
                            json_object *p = json_object_array_get_idx(mc, pi);
                            const char *pt = obj_str(p, "type");
                            if (!pt) continue;
                            if (strcmp(pt, "text") == 0) {
                                const char *tx = obj_str(p, "text");
                                if (tx && tx[0]) { n_text++; last_img = false; run_strip = (int)mi; }
                            } else if (strcmp(pt, "image") == 0 || strcmp(pt, "image_url") == 0 ||
                                       strcmp(pt, "media_marker") == 0) {
                                n_img++;
                                last_img = true;
                                img_mk = (strcmp(pt, "media_marker") == 0 && obj_str(p, "text"))
                                             ? obj_str(p, "text")
                                             : CHONK_TOK_IMG;
                            } else if (strcmp(pt, "thinking") == 0) {
                                has_think = true;
                            }
                        }
                    }
                }
            }
            ns.img_first  = (strcmp(role, "user") == 0 && n_img == 1u && last_img && n_text > 0);
            ns.img_marker = img_mk;
            strip_idx     = (strcmp(role, "assistant") == 0 && !has_think) ? run_strip : -1;
        }

        if (strcmp(role, "system") == 0) {
            sb_puts(&b, CHONK_TOK_SYS_OPEN);
            render_content(&b, msg, role, &ns, false);
            sb_puts(&b, CHONK_TOK_SYS_CLOSE);
        } else if (strcmp(role, "user") == 0) {
            if (first_user) {
                first_user = false;
                render_tools(&b, tools);
                sb_puts(&b, CHONK_TOK_SETTINGS_OPEN);
                if (opts && opts->json_schema) {
                    sb_puts(&b, "{\"json_schema\": ");
                    sb_tojson(&b, opts->json_schema);
                    sb_puts(&b, ", \"reasoning_effort\": ");
                    sb_json_escaped(&b, effort);
                    sb_putc(&b, '}');
                } else {
                    sb_puts(&b, "{\"reasoning_effort\": ");
                    sb_json_escaped(&b, effort);
                    sb_putc(&b, '}');
                }
                sb_puts(&b, CHONK_TOK_SETTINGS_CLOSE);
            }
            if (is_first) {
                sb_puts(&b, CHONK_TOK_INST_OPEN);
                if (ns.img_first) sb_puts(&b, ns.img_marker);
            }
            render_content(&b, msg, role, &ns, false);
            if (is_last) sb_puts(&b, CHONK_TOK_INST_CLOSE);
        } else if (strcmp(role, "assistant") == 0) {
            const char *reas = obj_str(msg, "reasoning_content");
            if (!reas) reas = obj_str(msg, "reasoning");
            if (reas && reas[0]) {
                sb_puts(&b, CHONK_TOK_THINK_OPEN);
                sb_puts(&b, reas);
                sb_puts(&b, CHONK_TOK_THINK_CLOSE);
                ns.text = false;
            }
            render_content(&b, msg, role, &ns, ((int)idx == strip_idx));
            if (is_first) n_pending_calls = 0;
            json_object *tcs = NULL;
            if (json_object_object_get_ex(msg, "tool_calls", &tcs) &&
                tcs && json_object_is_type(tcs, json_type_array)) {
                size_t nt = json_object_array_length(tcs);
                for (size_t ti = 0; ti < nt && n_pending_calls < 256u; ti++) {
                    pending_calls[n_pending_calls++] = json_object_array_get_idx(tcs, ti);
                }
            }
            if (is_last) {
                for (size_t ci = 0; ci < n_pending_calls; ci++) {
                    json_object *call = pending_calls[ci];
                    json_object *fn = NULL;
                    if (!json_object_object_get_ex(call, "function", &fn) || !fn) fn = call;
                    const char *cname = obj_str(fn, "name");
                    json_object *cargs = NULL;
                    json_object_object_get_ex(fn, "arguments", &cargs);
                    sb_puts(&b, CHONK_TOK_TOOL_CALLS);
                    sb_puts(&b, cname ? cname : "");
                    sb_puts(&b, CHONK_TOK_ARGS);
                    if (cargs && json_object_is_type(cargs, json_type_string)) {
                        sb_puts(&b, json_object_get_string(cargs));
                    } else if (cargs && !json_object_is_type(cargs, json_type_null)) {
                        sb_tojson(&b, cargs);
                    } else {
                        sb_puts(&b, "{}");
                    }
                }
                json_object *pfx = NULL;
                bool is_prefix = (json_object_object_get_ex(msg, "prefix", &pfx) &&
                                  pfx && json_object_get_boolean(pfx));
                if (!is_prefix) sb_puts(&b, CHONK_TOK_EOS);
            }
        } else if (strcmp(role, "tool") == 0) {
            if (n_pending_results < 256u) pending_results[n_pending_results++] = msg;
            if (is_last) {
                bool used[256] = {0};
                for (size_t ci = 0; ci < n_pending_calls; ci++) {
                    const char *cid = obj_str(pending_calls[ci], "id");
                    if (!cid || !cid[0]) continue;
                    for (size_t ri = 0; ri < n_pending_results; ri++) {
                        const char *rid = obj_str(pending_results[ri], "tool_call_id");
                        if (rid && strcmp(rid, cid) == 0) {
                            render_ns_t rns = { false, false, CHONK_TOK_IMG };
                            sb_puts(&b, CHONK_TOK_TRES_OPEN);
                            render_content(&b, pending_results[ri], "tool", &rns, false);
                            sb_puts(&b, CHONK_TOK_TRES_CLOSE);
                            used[ri] = true;
                        }
                    }
                }
                for (size_t ri = 0; ri < n_pending_results; ri++) {
                    if (used[ri]) continue;
                    render_ns_t rns = { false, false, CHONK_TOK_IMG };
                    sb_puts(&b, CHONK_TOK_TRES_OPEN);
                    render_content(&b, pending_results[ri], "tool", &rns, false);
                    sb_puts(&b, CHONK_TOK_TRES_CLOSE);
                }
                n_pending_results = 0;
                n_pending_calls = 0;
            }
        } else {
            free(b.data);
            return -1;
        }
    }

    if (b.oom) { free(b.data); return -1; }
    if (!b.data) { b.data = strdup(""); b.len = 0; }
    *out_prompt = b.data;
    if (out_len) *out_len = b.len;
    return 0;
}

/* ------------------------------------------------------------------ */
/* Anthropic /v1/messages -> OpenAI-normalized -> Tekken v15 render    */
/* ------------------------------------------------------------------ */

int chonk_chat_render_anthropic(json_object *req_obj,
                                char       **out_prompt,
                                size_t      *out_len,
                                bool        *out_thinking_enabled,
                                uint32_t    *out_thinking_budget) {
    if (!req_obj || !out_prompt) return -1;

    json_object *oai_msgs  = json_object_new_array();
    json_object *oai_tools = NULL;

    /* 1) Top-level `system` (string or array of {type:"text", text:"..."}). */
    json_object *sys = NULL;
    if (json_object_object_get_ex(req_obj, "system", &sys) && sys &&
        !json_object_is_type(sys, json_type_null)) {
        json_object *sm = json_object_new_object();
        json_object_object_add(sm, "role", json_object_new_string("system"));
        if (json_object_is_type(sys, json_type_string)) {
            json_object_object_add(sm, "content", json_object_get(sys));
        } else if (json_object_is_type(sys, json_type_array)) {
            sbuf_t sb = {0};
            size_t ns = json_object_array_length(sys);
            for (size_t i = 0; i < ns; i++) {
                const char *tx = obj_str(json_object_array_get_idx(sys, i), "text");
                if (tx && tx[0]) {
                    if (sb.len > 0) sb_puts(&sb, "\n\n");
                    sb_puts(&sb, tx);
                }
            }
            json_object_object_add(sm, "content", json_object_new_string(sb.data ? sb.data : ""));
            free(sb.data);
        }
        json_object_array_add(oai_msgs, sm);
    }

    /* 2) Anthropic `tools` ([{name, description, input_schema}]) -> OpenAI format. */
    json_object *atools = NULL;
    if (json_object_object_get_ex(req_obj, "tools", &atools) &&
        atools && json_object_is_type(atools, json_type_array) &&
        json_object_array_length(atools) > 0) {
        oai_tools = json_object_new_array();
        size_t nt = json_object_array_length(atools);
        for (size_t i = 0; i < nt; i++) {
            json_object *at = json_object_array_get_idx(atools, i);
            json_object *ot = json_object_new_object();
            json_object *fn = json_object_new_object();
            const char *name = obj_str(at, "name");
            const char *desc = obj_str(at, "description");
            json_object *inp = NULL;
            json_object_object_get_ex(at, "input_schema", &inp);
            json_object_object_add(fn, "name", json_object_new_string(name ? name : ""));
            json_object_object_add(fn, "description", json_object_new_string(desc ? desc : ""));
            json_object *params_copy = NULL;
            if (inp) (void)json_object_deep_copy(inp, &params_copy, NULL);
            json_object_object_add(fn, "parameters",
                                   params_copy ? params_copy : json_object_new_object());
            json_object_object_add(ot, "type", json_object_new_string("function"));
            json_object_object_add(ot, "function", fn);
            json_object_array_add(oai_tools, ot);
        }
    }

    /* 3) Anthropic `messages`: convert content blocks (text, image, thinking,
     *    tool_use, tool_result) into OpenAI turns cleanly. */
    json_object *amsgs = NULL;
    if (!json_object_object_get_ex(req_obj, "messages", &amsgs) ||
        !amsgs || !json_object_is_type(amsgs, json_type_array)) {
        chonk_json_put(oai_msgs);
        if (oai_tools) chonk_json_put(oai_tools);
        return -1;
    }

    size_t nm = json_object_array_length(amsgs);
    for (size_t i = 0; i < nm; i++) {
        json_object *am = json_object_array_get_idx(amsgs, i);
        const char *role = obj_str(am, "role");
        json_object *c = NULL;
        json_object_object_get_ex(am, "content", &c);
        if (!role) continue;

        if (!c || json_object_is_type(c, json_type_string)) {
            json_object *om = json_object_new_object();
            json_object_object_add(om, "role", json_object_new_string(role));
            json_object_object_add(om, "content", c ? json_object_get(c) : json_object_new_string(""));
            json_object_array_add(oai_msgs, om);
            continue;
        }
        if (!json_object_is_type(c, json_type_array)) continue;

        /* Split user `tool_result` blocks into role:"tool" messages before any user text/image. */
        size_t nb = json_object_array_length(c);
        json_object *parts = json_object_new_array();
        json_object *tcalls = NULL;
        sbuf_t think_sb = {0};

        for (size_t bi = 0; bi < nb; bi++) {
            json_object *blk = json_object_array_get_idx(c, bi);
            const char *bt = obj_str(blk, "type");
            if (!bt) continue;
            if (strcmp(bt, "text") == 0) {
                json_object *blk_copy = NULL;
                if (json_object_deep_copy(blk, &blk_copy, NULL) == 0 && blk_copy) {
                    json_object_array_add(parts, blk_copy);
                }
            } else if (strcmp(bt, "image") == 0) {
                json_object *im = json_object_new_object();
                json_object_object_add(im, "type", json_object_new_string("image"));
                json_object_array_add(parts, im);
            } else if (strcmp(bt, "thinking") == 0) {
                const char *th = obj_str(blk, "thinking");
                if (th && th[0]) sb_puts(&think_sb, th);
            } else if (strcmp(bt, "tool_use") == 0) {
                if (!tcalls) tcalls = json_object_new_array();
                json_object *tc = json_object_new_object();
                json_object *fn = json_object_new_object();
                const char *tid = obj_str(blk, "id");
                const char *tn  = obj_str(blk, "name");
                json_object *tin = NULL;
                json_object_object_get_ex(blk, "input", &tin);
                sbuf_t asb = {0};
                sb_tojson(&asb, tin);
                json_object_object_add(tc, "id", json_object_new_string(tid ? tid : ""));
                json_object_object_add(tc, "type", json_object_new_string("function"));
                json_object_object_add(fn, "name", json_object_new_string(tn ? tn : ""));
                json_object_object_add(fn, "arguments", json_object_new_string(asb.data ? asb.data : "{}"));
                free(asb.data);
                json_object_object_add(tc, "function", fn);
                json_object_array_add(tcalls, tc);
            } else if (strcmp(bt, "tool_result") == 0) {
                json_object *tm = json_object_new_object();
                const char *tuid = obj_str(blk, "tool_use_id");
                json_object *trc = NULL;
                json_object_object_get_ex(blk, "content", &trc);
                json_object_object_add(tm, "role", json_object_new_string("tool"));
                if (tuid) json_object_object_add(tm, "tool_call_id", json_object_new_string(tuid));
                if (trc && json_object_is_type(trc, json_type_string)) {
                    json_object_object_add(tm, "content", json_object_get(trc));
                } else if (trc && json_object_is_type(trc, json_type_array)) {
                    sbuf_t rsb = {0};
                    size_t rn = json_object_array_length(trc);
                    for (size_t ri = 0; ri < rn; ri++) {
                        const char *tx = obj_str(json_object_array_get_idx(trc, ri), "text");
                        if (tx) sb_puts(&rsb, tx);
                    }
                    json_object_object_add(tm, "content", json_object_new_string(rsb.data ? rsb.data : ""));
                    free(rsb.data);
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
                chonk_json_put(parts);
                json_object_object_add(om, "content", NULL);
            }
            if (think_sb.len > 0) {
                json_object_object_add(om, "reasoning_content", json_object_new_string(think_sb.data));
            }
            if (tcalls) json_object_object_add(om, "tool_calls", tcalls);
            json_object_array_add(oai_msgs, om);
        } else {
            chonk_json_put(parts);
        }
        free(think_sb.data);
    }

    /* 4) Resolve Anthropic `thinking` + explicit effort -> reasoning_effort + budget. */
    bool think_on = true;
    uint32_t budget = 0;
    const char *effort = "high";
    chonk_chat_resolve_anthropic_thinking(req_obj, &effort, &think_on, &budget);
    if (out_thinking_enabled) *out_thinking_enabled = think_on;
    if (out_thinking_budget)  *out_thinking_budget  = budget;

    chonk_chat_render_opts_t ropts = {
        .reasoning_effort = effort,
        .json_schema      = NULL,
        .add_bos          = false,
    };
    int rc = chonk_chat_render_openai(oai_msgs, oai_tools, &ropts, out_prompt, out_len);
    chonk_json_put(oai_msgs);
    if (oai_tools) chonk_json_put(oai_tools);
    return rc;
}

/* ------------------------------------------------------------------ */
/* Streaming output parser (handles arbitrary split control tags)      */
/* ------------------------------------------------------------------ */

static const char *const k_tags[] = {
    CHONK_TOK_THINK_OPEN,
    CHONK_TOK_THINK_CLOSE,
    CHONK_TOK_TOOL_CALLS,
    CHONK_TOK_ARGS,
};
#define K_NUM_TAGS 4u

void chonk_chat_stream_init(chonk_chat_stream_t *st, chonk_chat_evt_cb cb, void *user) {
    memset(st, 0, sizeof(*st));
    st->state = CHONK_PSTATE_TEXT;
    st->cb    = cb;
    st->user  = user;
}

static void emit_chunk(chonk_chat_stream_t *st, const char *data, size_t len) {
    if (len == 0) return;
    switch (st->state) {
        case CHONK_PSTATE_TEXT:
            if (st->cb) st->cb(CHONK_EVT_TEXT, 0, NULL, NULL, data, len, st->user);
            break;
        case CHONK_PSTATE_THINK:
            if (st->cb) st->cb(CHONK_EVT_THINKING, 0, NULL, NULL, data, len, st->user);
            break;
        case CHONK_PSTATE_TOOL_NAME:
            for (size_t i = 0; i < len && st->tool_name_len + 1u < sizeof(st->tool_name); i++) {
                st->tool_name[st->tool_name_len++] = data[i];
            }
            st->tool_name[st->tool_name_len] = '\0';
            break;
        case CHONK_PSTATE_TOOL_ARGS:
            if (st->cb) {
                st->cb(CHONK_EVT_TOOL_ARGS_DELTA, st->tool_count - 1u,
                       st->tool_id, st->tool_name, data, len, st->user);
            }
            break;
    }
}

static void handle_tag(chonk_chat_stream_t *st, uint32_t tag_idx) {
    if (tag_idx == 0u) { /* THINK_OPEN */
        st->state = CHONK_PSTATE_THINK;
    } else if (tag_idx == 1u) { /* THINK_CLOSE */
        st->state = CHONK_PSTATE_TEXT;
    } else if (tag_idx == 2u) { /* TOOL_CALLS */
        st->state = CHONK_PSTATE_TOOL_NAME;
        st->tool_name_len = 0;
        st->tool_name[0]  = '\0';
        st->has_tool_calls = true;
    } else if (tag_idx == 3u) { /* ARGS */
        if (st->state == CHONK_PSTATE_TOOL_NAME) {
            uint8_t random_id[6];
            arc4random_buf(random_id, sizeof(random_id));
            static const char hex[] = "0123456789abcdef";
            char encoded[13];
            for (size_t i = 0; i < sizeof(random_id); i++) {
                encoded[i * 2u] = hex[random_id[i] >> 4];
                encoded[i * 2u + 1u] = hex[random_id[i] & 0x0fu];
            }
            encoded[12] = '\0';
            snprintf(st->tool_id, sizeof(st->tool_id), "call_%s", encoded);
            uint32_t idx = st->tool_count++;
            st->state = CHONK_PSTATE_TOOL_ARGS;
            if (st->cb) {
                st->cb(CHONK_EVT_TOOL_START, idx, st->tool_id, st->tool_name, "", 0, st->user);
            }
        }
    }
}

void chonk_chat_stream_push(chonk_chat_stream_t *st, const char *utf8, size_t len) {
    if (!st || !utf8 || len == 0) return;

    size_t i = 0;
    while (i < len) {
        if (st->pend_len > 0 || utf8[i] == '[') {
            st->pend[st->pend_len++] = utf8[i++];
            st->pend[st->pend_len]   = '\0';

            bool any_prefix = false;
            int exact_tag = -1;
            for (uint32_t t = 0; t < K_NUM_TAGS; t++) {
                size_t tl = strlen(k_tags[t]);
                if (st->pend_len <= tl && memcmp(st->pend, k_tags[t], st->pend_len) == 0) {
                    any_prefix = true;
                    if (st->pend_len == tl) exact_tag = (int)t;
                }
            }
            if (exact_tag >= 0) {
                st->pend_len = 0;
                handle_tag(st, (uint32_t)exact_tag);
            } else if (!any_prefix) {
                /* Emit pend[0] and re-check pend[1..pend_len-1] in case a '[' started inside. */
                char copy[32];
                size_t clen = st->pend_len;
                memcpy(copy, st->pend, clen);
                st->pend_len = 0;
                emit_chunk(st, &copy[0], 1u);
                if (clen > 1u) chonk_chat_stream_push(st, copy + 1u, clen - 1u);
            }
        } else {
            size_t start = i;
            while (i < len && utf8[i] != '[') i++;
            emit_chunk(st, utf8 + start, i - start);
        }
    }
}

void chonk_chat_stream_flush(chonk_chat_stream_t *st) {
    if (!st) return;
    if (st->pend_len > 0) {
        emit_chunk(st, st->pend, st->pend_len);
        st->pend_len = 0;
    }
}
