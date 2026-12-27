/*
 * chonk_grammar.c — Compact JSON-Schema Grammar FSM for chonky-girl.
 */

#include "chonk_grammar.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_NODES      512u
#define MAX_PROPS      256u
#define MAX_ENUMS      32u
#define MAX_ANYOF      8u
#define WS_SAW_NL      0x80u
#define WS_RUN_MASK    0x7fu

typedef enum {
    NODE_ANY     = 0,
    NODE_OBJECT  = 1,
    NODE_ARRAY   = 2,
    NODE_STRING  = 3,
    NODE_INTEGER = 4,
    NODE_NUMBER  = 5,
    NODE_BOOLEAN = 6,
    NODE_NULL    = 7,
    NODE_ANYOF   = 8,
    NODE_LITERAL_ENUM = 9,
} node_kind_t;

typedef struct {
    char     name[128];
    uint16_t val_node;
    bool     required;
} prop_def_t;

typedef struct {
    node_kind_t kind;
    /* OBJECT */
    prop_def_t *props;
    uint16_t    n_props;
    uint64_t    req_mask[MAX_PROPS / 64u];
    bool        allow_additional;
    uint16_t    additional_node;
    /* ARRAY */
    uint16_t    item_node;
    /* STRING enum */
    char      **enums;
    uint16_t    n_enums;
    /* ANYOF / ONEOF */
    uint16_t    anyof[MAX_ANYOF];
    uint8_t     n_anyof;
} gram_node_t;

struct chonk_grammar {
    gram_node_t nodes[MAX_NODES];
    uint16_t    n_nodes;
    uint16_t    root_node;
    bool        failed;
};

static uint16_t alloc_node(chonk_grammar_t *g, node_kind_t kind) {
    if (g->failed || g->n_nodes >= MAX_NODES) {
        g->failed = true;
        return 0;
    }
    uint16_t id = g->n_nodes++;
    memset(&g->nodes[id], 0, sizeof(g->nodes[id]));
    g->nodes[id].kind = kind;
    g->nodes[id].allow_additional = true;
    return id;
}

static json_object *resolve_ref(json_object *root, const char *ref) {
    if (!root || !ref || strncmp(ref, "#/", 2) != 0) return NULL;
    json_object *cur = root;
    const char *p = ref + 2;
    while (*p && cur) {
        const char *slash = strchr(p, '/');
        size_t len = slash ? (size_t)(slash - p) : strlen(p);
        char key[128];
        if (len >= sizeof(key)) return NULL;
        memcpy(key, p, len);
        key[len] = '\0';
        json_object *next = NULL;
        if (!json_object_object_get_ex(cur, key, &next)) return NULL;
        cur = next;
        p = slash ? (slash + 1) : (p + len);
    }
    return cur;
}

static uint16_t compile_enum_node(chonk_grammar_t *g, json_object *enum_o) {
    size_t ne = json_object_array_length(enum_o);
    if (ne == 0) return 0;
    if (ne > MAX_ENUMS) ne = MAX_ENUMS;

    bool all_strings = true;
    for (size_t i = 0; i < ne; i++) {
        json_object *ev = json_object_array_get_idx(enum_o, i);
        if (!ev || !json_object_is_type(ev, json_type_string)) {
            all_strings = false;
            break;
        }
    }

    node_kind_t kind = all_strings ? NODE_STRING : NODE_LITERAL_ENUM;
    uint16_t id = alloc_node(g, kind);
    if (g->failed || id == 0) return 0;
    char **values = (char **)calloc(ne, sizeof(char *));
    if (!values) { g->failed = true; return 0; }
    for (size_t i = 0; i < ne; i++) {
        json_object *ev = json_object_array_get_idx(enum_o, i);
        const char *val_str = NULL;
        if (all_strings) {
            val_str = json_object_get_string(ev);
        } else if (!ev) {
            val_str = "null";
        } else {
            val_str = json_object_to_json_string(ev);
            if (!val_str || json_object_get_type(ev) == json_type_object ||
                json_object_get_type(ev) == json_type_array) {
                for (size_t j = 0; j < i; j++) free(values[j]);
                free(values);
                return 0;
            }
        }
        if (!val_str || strlen(val_str) > 255u) {
            for (size_t j = 0; j < i; j++) free(values[j]);
            free(values);
            g->failed = true;
            return 0;
        }
        values[i] = strdup(val_str);
        if (!values[i]) {
            for (size_t j = 0; j < i; j++) free(values[j]);
            free(values);
            g->failed = true;
            return 0;
        }
    }
    g->nodes[id].enums = values;
    g->nodes[id].n_enums = (uint16_t)ne;
    return id;
}

static uint16_t compile_node(chonk_grammar_t *g, json_object *root,
                             json_object *sch, int depth) {
    if (g->failed || !sch || !json_object_is_type(sch, json_type_object) || depth > 16) {
        return 0; /* NODE_ANY */
    }
    /* Follow $ref if present. */
    json_object *ref_o = NULL;
    if (json_object_object_get_ex(sch, "$ref", &ref_o) && ref_o &&
        json_object_is_type(ref_o, json_type_string)) {
        json_object *target = resolve_ref(root, json_object_get_string(ref_o));
        if (target) return compile_node(g, root, target, depth + 1);
    }

    /* Handle anyOf / oneOf. */
    json_object *ao = NULL;
    if ((json_object_object_get_ex(sch, "anyOf", &ao) ||
         json_object_object_get_ex(sch, "oneOf", &ao)) &&
        ao && json_object_is_type(ao, json_type_array)) {
        uint16_t id = alloc_node(g, NODE_ANYOF);
        if (g->failed || id == 0) return 0;
        size_t n = json_object_array_length(ao);
        if (n > MAX_ANYOF) n = MAX_ANYOF;
        for (size_t i = 0; i < n; i++) {
            uint16_t child = compile_node(g, root, json_object_array_get_idx(ao, i), depth + 1);
            if (g->failed) return 0;
            if (g->nodes[id].n_anyof < MAX_ANYOF) {
                g->nodes[id].anyof[g->nodes[id].n_anyof++] = child;
            }
        }
        return id;
    }

    /* Handle type array e.g. ["string", "null"]. */
    json_object *type_o = NULL;
    if (json_object_object_get_ex(sch, "type", &type_o) && type_o &&
        json_object_is_type(type_o, json_type_array)) {
        uint16_t id = alloc_node(g, NODE_ANYOF);
        if (g->failed || id == 0) return 0;
        size_t n = json_object_array_length(type_o);
        if (n > MAX_ANYOF) n = MAX_ANYOF;
        for (size_t i = 0; i < n; i++) {
            const char *ts = json_object_get_string(json_object_array_get_idx(type_o, i));
            node_kind_t k = NODE_ANY;
            if (ts) {
                if (strcmp(ts, "object") == 0) k = NODE_OBJECT;
                else if (strcmp(ts, "array") == 0) k = NODE_ARRAY;
                else if (strcmp(ts, "string") == 0) k = NODE_STRING;
                else if (strcmp(ts, "integer") == 0) k = NODE_INTEGER;
                else if (strcmp(ts, "number") == 0) k = NODE_NUMBER;
                else if (strcmp(ts, "boolean") == 0) k = NODE_BOOLEAN;
                else if (strcmp(ts, "null") == 0) k = NODE_NULL;
            }
            uint16_t child = alloc_node(g, k);
            if (g->failed) return 0;
            if (g->nodes[id].n_anyof < MAX_ANYOF) {
                g->nodes[id].anyof[g->nodes[id].n_anyof++] = child;
            }
        }
        return id;
    }

    const char *ts = (type_o && json_object_is_type(type_o, json_type_string))
                         ? json_object_get_string(type_o)
                         : NULL;

    /* Enums constrain the value even when no explicit type is present. */
    json_object *enum_o = NULL;
    json_object_object_get_ex(sch, "enum", &enum_o);
    if (enum_o && json_object_is_type(enum_o, json_type_array) &&
        json_object_array_length(enum_o) > 0) {
        return compile_enum_node(g, enum_o);
    }
    json_object *props_o = NULL;
    if (!ts && json_object_object_get_ex(sch, "properties", &props_o)) ts = "object";

    if (!ts) return 0; /* NODE_ANY */

    if (strcmp(ts, "string") == 0) {
        uint16_t id = alloc_node(g, NODE_STRING);
        if (g->failed || id == 0) return 0;
        if (enum_o && json_object_is_type(enum_o, json_type_array)) {
            size_t ne = json_object_array_length(enum_o);
            if (ne > MAX_ENUMS) ne = MAX_ENUMS;
            if (ne > 0) {
                g->nodes[id].enums = (char **)calloc(ne, sizeof(char *));
                if (!g->nodes[id].enums) { g->failed = true; return 0; }
                for (size_t i = 0; i < ne; i++) {
                    json_object *ev = json_object_array_get_idx(enum_o, i);
                    if (ev && json_object_is_type(ev, json_type_string)) {
                        const char *s = json_object_get_string(ev);
                        if (!s || strlen(s) > 255u) { g->failed = true; return 0; }
                        char *dup = strdup(s);
                        if (!dup) { g->failed = true; return 0; }
                        g->nodes[id].enums[g->nodes[id].n_enums++] = dup;
                    }
                }
            }
        }
        return id;
    }
    if (strcmp(ts, "integer") == 0) return alloc_node(g, NODE_INTEGER);
    if (strcmp(ts, "number") == 0)  return alloc_node(g, NODE_NUMBER);
    if (strcmp(ts, "boolean") == 0) return alloc_node(g, NODE_BOOLEAN);
    if (strcmp(ts, "null") == 0)    return alloc_node(g, NODE_NULL);

    if (strcmp(ts, "array") == 0) {
        uint16_t id = alloc_node(g, NODE_ARRAY);
        if (g->failed || id == 0) return 0;
        json_object *items_o = NULL;
        if (json_object_object_get_ex(sch, "items", &items_o) && items_o) {
            g->nodes[id].item_node = compile_node(g, root, items_o, depth + 1);
        }
        return id;
    }

    if (strcmp(ts, "object") == 0) {
        uint16_t id = alloc_node(g, NODE_OBJECT);
        if (g->failed || id == 0) return 0;
        json_object *addp = NULL;
        if (json_object_object_get_ex(sch, "additionalProperties", &addp) && addp) {
            if (json_object_is_type(addp, json_type_boolean)) {
                g->nodes[id].allow_additional = json_object_get_boolean(addp);
            } else if (json_object_is_type(addp, json_type_object)) {
                g->nodes[id].allow_additional = true;
                g->nodes[id].additional_node = compile_node(g, root, addp, depth + 1);
                if (g->failed) return 0;
            }
        }
        if (json_object_object_get_ex(sch, "properties", &props_o) &&
            props_o && json_object_is_type(props_o, json_type_object)) {
            g->nodes[id].props = (prop_def_t *)calloc(MAX_PROPS, sizeof(prop_def_t));
            if (!g->nodes[id].props) { g->failed = true; return 0; }
            json_object_object_foreach(props_o, k, v) {
                if (g->failed || g->nodes[id].n_props >= MAX_PROPS) break;
                prop_def_t *pd = &g->nodes[id].props[g->nodes[id].n_props++];
                snprintf(pd->name, sizeof(pd->name), "%s", k);
                pd->val_node = compile_node(g, root, v, depth + 1);
            }
            if (g->failed) return 0;
            /* Mark required properties. */
            json_object *req_o = NULL;
            if (json_object_object_get_ex(sch, "required", &req_o) &&
                req_o && json_object_is_type(req_o, json_type_array)) {
                size_t nr = json_object_array_length(req_o);
                for (size_t i = 0; i < nr; i++) {
                    const char *rn = json_object_get_string(json_object_array_get_idx(req_o, i));
                    if (!rn) continue;
                    for (uint16_t pi = 0; pi < g->nodes[id].n_props; pi++) {
                        if (strcmp(g->nodes[id].props[pi].name, rn) == 0) {
                            g->nodes[id].props[pi].required = true;
                            g->nodes[id].req_mask[pi / 64u] |= (1ULL << (pi % 64u));
                        }
                    }
                }
            }
        }
        return id;
    }
    return 0;
}

chonk_grammar_t *chonk_grammar_compile(json_object *schema) {
    chonk_grammar_t *g = (chonk_grammar_t *)calloc(1, sizeof(*g));
    if (!g) return NULL;
    /* Node 0 is always NODE_ANY. */
    (void)alloc_node(g, NODE_ANY);
    if (!schema) {
        g->root_node = 0;
    } else {
        g->root_node = compile_node(g, schema, schema, 0);
    }
    if (g->failed) {
        chonk_grammar_free(g);
        return NULL;
    }
    return g;
}

void chonk_grammar_free(chonk_grammar_t *g) {
    if (!g) return;
    for (uint16_t i = 0; i < g->n_nodes; i++) {
        free(g->nodes[i].props);
        if (g->nodes[i].enums) {
            for (uint16_t e = 0; e < g->nodes[i].n_enums; e++) free(g->nodes[i].enums[e]);
            free(g->nodes[i].enums);
        }
    }
    free(g);
}

/* ------------------------------------------------------------------ */
/* Multi-branch FSM execution                                          */
/* ------------------------------------------------------------------ */

static bool is_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

/* ws_run's high bit records a newline in the current inter-token gap. */
static bool consume_ws(chonk_gram_branch_t *br, uint8_t c) {
    uint8_t run = br->ws_run & WS_RUN_MASK;
    bool saw_nl = (br->ws_run & WS_SAW_NL) != 0;
    if (c == '\n') {
        if (saw_nl) return false;
        saw_nl = true;
    }
    uint32_t depth = br->depth ? br->depth : 1u;
    uint32_t cap = saw_nl ? (1u + 4u * depth) : 2u;
    if (cap > 65u) cap = 65u;
    if (run >= cap) return false;
    br->ws_run = (uint8_t)(run + 1u) | (saw_nl ? WS_SAW_NL : 0u);
    return true;
}

#define KEY_SEEN_BYTES 24u /* upper 192 property bits while a key is open */

static uint8_t *key_overflow_byte(chonk_gram_branch_t *br, size_t index) {
    if (br->depth >= CHONK_GRAM_MAX_DEPTH) return NULL;
    size_t overflow_bytes = (size_t)(CHONK_GRAM_MAX_DEPTH - br->depth) *
                            sizeof(chonk_gram_frame_t);
    if (index >= overflow_bytes) return NULL;
    size_t frame_index = (size_t)br->depth + index / sizeof(chonk_gram_frame_t);
    size_t byte_index = index % sizeof(chonk_gram_frame_t);
    return (uint8_t *)&br->stack[frame_index] + byte_index;
}

static bool key_uses_overflow(const chonk_gram_branch_t *br) {
    return br->depth < CHONK_GRAM_MAX_DEPTH &&
           (size_t)(CHONK_GRAM_MAX_DEPTH - br->depth) * sizeof(chonk_gram_frame_t) >= KEY_SEEN_BYTES;
}

static void key_begin(chonk_gram_branch_t *br) {
    chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    if (key_uses_overflow(br)) {
        for (size_t i = 0; i < KEY_SEEN_BYTES; i++) {
            uint8_t *dst = key_overflow_byte(br, i);
            if (dst) *dst = f->key_buf[i];
        }
        memset(f->key_buf, 0, sizeof(f->key_buf));
    } else {
        memset(f->key_buf + KEY_SEEN_BYTES, 0, sizeof(f->key_buf) - KEY_SEEN_BYTES);
    }
    f->key_len = 0;
}

static uint8_t key_byte(const chonk_gram_branch_t *br, size_t index) {
    const chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    if (key_uses_overflow(br)) {
        if (index < sizeof(f->key_buf)) return f->key_buf[index];
        chonk_gram_branch_t *mutable_br = (chonk_gram_branch_t *)br;
        uint8_t *p = key_overflow_byte(mutable_br, KEY_SEEN_BYTES + index - sizeof(f->key_buf));
        return p ? *p : 0;
    }
    if (index < sizeof(f->key_buf) - KEY_SEEN_BYTES) return f->key_buf[KEY_SEEN_BYTES + index];
    return 0;
}

static bool key_append(chonk_gram_branch_t *br, uint8_t c) {
    chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    size_t index = f->key_len;
    if (key_uses_overflow(br)) {
        if (index < sizeof(f->key_buf)) {
            f->key_buf[index] = (char)c;
        } else {
            uint8_t *p = key_overflow_byte(br, KEY_SEEN_BYTES + index - sizeof(f->key_buf));
            if (!p) return false;
            *p = c;
        }
    } else {
        if (index >= sizeof(f->key_buf) - KEY_SEEN_BYTES) return false;
        f->key_buf[KEY_SEEN_BYTES + index] = (char)c;
    }
    f->key_len++;
    return true;
}

static void key_end(chonk_gram_branch_t *br) {
    chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    if (key_uses_overflow(br)) {
        for (size_t i = 0; i < KEY_SEEN_BYTES; i++) {
            uint8_t *p = key_overflow_byte(br, i);
            if (p) f->key_buf[i] = (char)*p;
        }
        size_t overflow_bytes = (size_t)(CHONK_GRAM_MAX_DEPTH - br->depth) *
                                sizeof(chonk_gram_frame_t);
        for (size_t i = 0; i < overflow_bytes; i++) {
            uint8_t *p = key_overflow_byte(br, i);
            if (p) *p = 0;
        }
    }
}

static bool key_equals(const chonk_gram_branch_t *br, const char *name) {
    const chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    size_t len = strlen(name);
    if (f->key_len != len) return false;
    for (size_t i = 0; i < len; i++) {
        if (key_byte(br, i) != (uint8_t)name[i]) return false;
    }
    return true;
}

static bool key_prefix_matches(const chonk_gram_branch_t *br, const char *name) {
    const chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    size_t len = strlen(name);
    if (f->key_len > len) return false;
    for (size_t i = 0; i < f->key_len; i++) {
        if (key_byte(br, i) != (uint8_t)name[i]) return false;
    }
    return true;
}

static bool seen_get(const chonk_gram_branch_t *br, uint16_t index) {
    const chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    if (index < 64u) return (f->seen_mask & (1ULL << index)) != 0;
    size_t high = (size_t)index - 64u;
    if (high >= KEY_SEEN_BYTES * 8u) return false;
    uint8_t byte = 0;
    if (f->kind == CHONK_GF_OBJ_KEY && key_uses_overflow(br)) {
        chonk_gram_branch_t *mutable_br = (chonk_gram_branch_t *)br;
        uint8_t *p = key_overflow_byte(mutable_br, high / 8u);
        if (p) byte = *p;
    } else {
        byte = (uint8_t)f->key_buf[high / 8u];
    }
    return (byte & (uint8_t)(1u << (high % 8u))) != 0;
}

static void seen_set(chonk_gram_branch_t *br, uint16_t index) {
    chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    if (index < 64u) {
        f->seen_mask |= 1ULL << index;
        return;
    }
    size_t high = (size_t)index - 64u;
    if (high >= KEY_SEEN_BYTES * 8u) return;
    uint8_t *p = NULL;
    if (f->kind == CHONK_GF_OBJ_KEY && key_uses_overflow(br)) {
        p = key_overflow_byte(br, high / 8u);
    } else {
        p = (uint8_t *)&f->key_buf[high / 8u];
    }
    if (p) *p |= (uint8_t)(1u << (high % 8u));
}

static bool object_ready(const chonk_grammar_t *g, const chonk_gram_branch_t *br) {
    const chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
    const gram_node_t *nd = &g->nodes[f->node_id];
    for (uint16_t pi = 0; pi < nd->n_props; pi++) {
        if ((nd->req_mask[pi / 64u] & (1ULL << (pi % 64u))) && !seen_get(br, pi)) return false;
    }
    return true;
}

static void add_branch_dedup(chonk_gram_state_t *dst, const chonk_gram_branch_t *br) {
    if (dst->n_branches >= CHONK_GRAM_MAX_BRANCHES) return;
    size_t stack_bytes = (size_t)br->depth * sizeof(chonk_gram_frame_t);
    if (br->depth > 0 && br->stack[br->depth - 1u].kind == CHONK_GF_OBJ_KEY &&
        key_uses_overflow(br)) {
        const chonk_gram_frame_t *f = &br->stack[br->depth - 1u];
        stack_bytes += KEY_SEEN_BYTES;
        if (f->key_len > sizeof(f->key_buf)) stack_bytes += f->key_len - sizeof(f->key_buf);
    }
    for (uint8_t i = 0; i < dst->n_branches; i++) {
        if (dst->branches[i].depth == br->depth &&
            dst->branches[i].accepted == br->accepted &&
            dst->branches[i].ws_run == br->ws_run &&
            memcmp(dst->branches[i].stack, br->stack, stack_bytes) == 0) {
            return;
        }
    }
    dst->branches[dst->n_branches++] = *br;
}

/* Expand NODE_ANYOF on top of branch stack into concrete candidate branches. */
static void expand_anyof(const chonk_grammar_t *g, const chonk_gram_branch_t *br,
                         chonk_gram_state_t *out, int depth_guard) {
    if (br->depth == 0 || depth_guard > 8) {
        add_branch_dedup(out, br);
        return;
    }
    const chonk_gram_frame_t *top = &br->stack[br->depth - 1u];
    if (top->kind == CHONK_GF_VALUE && g->nodes[top->node_id].kind == NODE_ANYOF) {
        const gram_node_t *nd = &g->nodes[top->node_id];
        for (uint8_t i = 0; i < nd->n_anyof; i++) {
            chonk_gram_branch_t b2 = *br;
            b2.stack[b2.depth - 1u].node_id = nd->anyof[i];
            expand_anyof(g, &b2, out, depth_guard + 1);
        }
    } else {
        add_branch_dedup(out, br);
    }
}

void chonk_grammar_init_state(const chonk_grammar_t *g, chonk_gram_state_t *st) {
    memset(st, 0, sizeof(*st));
    if (!g) return;
    chonk_gram_branch_t root = {0};
    root.depth = 1u;
    root.stack[0].node_id = g->root_node;
    root.stack[0].kind    = CHONK_GF_VALUE;
    expand_anyof(g, &root, st, 0);
}

/* Pop completed value frame and transition parent container (or mark accepted). */
static void finish_value(chonk_gram_branch_t *br) {
    if (br->depth > 0) br->depth--;
    if (br->depth == 0) {
        br->accepted = true;
    } else {
        chonk_gram_frame_t *p = &br->stack[br->depth - 1u];
        if (p->kind == CHONK_GF_OBJ_COLON) p->kind = CHONK_GF_OBJ_AFTER_VAL;
        else if (p->kind == CHONK_GF_ARR_START) p->kind = CHONK_GF_ARR_AFTER_VAL;
    }
}

/* Forward declaration for re-dispatching delimiter byte that terminates a number. */
static void step_branch_byte(const chonk_grammar_t *g, const chonk_gram_branch_t *br_in,
                             uint8_t c, chonk_gram_state_t *out);

static void step_value_start(const chonk_grammar_t *g, chonk_gram_branch_t br,
                             uint8_t c, chonk_gram_state_t *out) {
    chonk_gram_frame_t *f = &br.stack[br.depth - 1u];
    const gram_node_t *nd = &g->nodes[f->node_id];
    node_kind_t k = nd->kind;

    if (is_ws(c)) {
        if (consume_ws(&br, c)) add_branch_dedup(out, &br);
        return;
    }
    br.ws_run = 0;

    if (k == NODE_LITERAL_ENUM) {
        for (uint16_t ei = 0; ei < nd->n_enums; ei++) {
            chonk_gram_branch_t b2 = br;
            b2.stack[b2.depth - 1u].kind = CHONK_GF_ENUM_STR;
            b2.stack[b2.depth - 1u].enum_idx = ei;
            b2.stack[b2.depth - 1u].sub = 0;
            step_branch_byte(g, &b2, c, out);
        }
        return;
    }

    if (c == '{' && (k == NODE_ANY || k == NODE_OBJECT)) {
        f->kind = CHONK_GF_OBJ_START;
        f->seen_mask = 0;
        memset(f->key_buf, 0, sizeof(f->key_buf));
        add_branch_dedup(out, &br);
    } else if (c == '[' && (k == NODE_ANY || k == NODE_ARRAY)) {
        f->kind = CHONK_GF_ARR_START;
        add_branch_dedup(out, &br);
    } else if (c == '"' && (k == NODE_ANY || k == NODE_STRING)) {
        if (k == NODE_STRING && nd->n_enums > 0) {
            for (uint16_t ei = 0; ei < nd->n_enums; ei++) {
                chonk_gram_branch_t b2 = br;
                b2.stack[b2.depth - 1u].kind = CHONK_GF_ENUM_STR;
                b2.stack[b2.depth - 1u].enum_idx = ei;
                b2.stack[b2.depth - 1u].sub = 0;
                add_branch_dedup(out, &b2);
            }
        } else {
            f->kind = CHONK_GF_STR;
            f->sub  = 0;
            add_branch_dedup(out, &br);
        }
    } else if ((c == '-' || (c >= '0' && c <= '9')) &&
               (k == NODE_ANY || k == NODE_INTEGER || k == NODE_NUMBER)) {
        f->kind = CHONK_GF_NUM;
        /* sub: 0=after '-', 1=leading '0', 2=int digits, 3=after '.', 4=frac digits, 5=after 'e', 6=exp sign, 7=exp digits */
        f->sub = (c == '-') ? 0u : (c == '0' ? 1u : 2u);
        add_branch_dedup(out, &br);
    } else if ((c == 't' || c == 'f') && (k == NODE_ANY || k == NODE_BOOLEAN)) {
        f->kind = CHONK_GF_LIT;
        f->enum_idx = (c == 't') ? 0u : 1u; /* 0=true, 1=false, 2=null */
        f->sub = 1u;
        add_branch_dedup(out, &br);
    } else if (c == 'n' && (k == NODE_ANY || k == NODE_NULL)) {
        f->kind = CHONK_GF_LIT;
        f->enum_idx = 2u;
        f->sub = 1u;
        add_branch_dedup(out, &br);
    }
}

static void step_branch_byte(const chonk_grammar_t *g, const chonk_gram_branch_t *br_in,
                             uint8_t c, chonk_gram_state_t *out) {
    chonk_gram_branch_t br = *br_in;
    if (br.accepted || br.depth == 0) {
        if (is_ws(c) && consume_ws(&br, c)) {
            add_branch_dedup(out, &br);
        }
        return;
    }

    chonk_gram_frame_t *f = &br.stack[br.depth - 1u];
    const gram_node_t *nd = &g->nodes[f->node_id];

    switch (f->kind) {
        case CHONK_GF_VALUE:
            step_value_start(g, br, c, out);
            return;

        case CHONK_GF_STR:
            br.ws_run = 0;
            if (f->sub == 0u) {
                if (c == '"') { finish_value(&br); add_branch_dedup(out, &br); }
                else if (c == '\\') { f->sub = 1u; add_branch_dedup(out, &br); }
                else if (c >= 0x20u) { add_branch_dedup(out, &br); }
            } else if (f->sub == 1u) {
                if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' ||
                    c == 'n' || c == 'r' || c == 't') {
                    f->sub = 0u; add_branch_dedup(out, &br);
                } else if (c == 'u') {
                    f->sub = 2u; add_branch_dedup(out, &br);
                }
            } else { /* \uXXXX hex digits (sub = 2,3,4,5) */
                if (isxdigit(c)) {
                    f->sub = (f->sub == 5u) ? 0u : (uint8_t)(f->sub + 1u);
                    add_branch_dedup(out, &br);
                }
            }
            return;

        case CHONK_GF_ENUM_STR: {
            br.ws_run = 0;
            const char *ev = nd->enums[f->enum_idx];
            size_t elen = strlen(ev);
            if (nd->kind == NODE_LITERAL_ENUM) {
                if (f->sub < elen && c == (uint8_t)ev[f->sub]) {
                    f->sub++;
                    if (f->sub == elen) finish_value(&br);
                    add_branch_dedup(out, &br);
                }
            } else if (f->sub < elen) {
                if (c == (uint8_t)ev[f->sub]) {
                    f->sub++;
                    add_branch_dedup(out, &br);
                }
            } else if (c == '"') {
                finish_value(&br);
                add_branch_dedup(out, &br);
            }
            return;
        }

        case CHONK_GF_LIT: {
            br.ws_run = 0;
            static const char *const lits[3] = { "true", "false", "null" };
            const char *lit = lits[f->enum_idx];
            if (c == (uint8_t)lit[f->sub]) {
                f->sub++;
                if (lit[f->sub] == '\0') finish_value(&br);
                add_branch_dedup(out, &br);
            }
            return;
        }

        case CHONK_GF_NUM: {
            bool is_int = (nd->kind == NODE_INTEGER);
            bool valid_end = (f->sub == 1u || f->sub == 2u || f->sub == 4u || f->sub == 7u);
            if (f->sub == 0u) {
                if (c == '0') { f->sub = 1u; add_branch_dedup(out, &br); }
                else if (c >= '1' && c <= '9') { f->sub = 2u; add_branch_dedup(out, &br); }
                return;
            }
            if (f->sub == 2u && c >= '0' && c <= '9') { add_branch_dedup(out, &br); return; }
            if (!is_int && (f->sub == 1u || f->sub == 2u) && c == '.') { f->sub = 3u; add_branch_dedup(out, &br); return; }
            if (f->sub == 3u && c >= '0' && c <= '9') { f->sub = 4u; add_branch_dedup(out, &br); return; }
            if (f->sub == 4u && c >= '0' && c <= '9') { add_branch_dedup(out, &br); return; }
            if (!is_int && (f->sub == 1u || f->sub == 2u || f->sub == 4u) && (c == 'e' || c == 'E')) {
                f->sub = 5u; add_branch_dedup(out, &br); return;
            }
            if (f->sub == 5u && (c == '+' || c == '-')) { f->sub = 6u; add_branch_dedup(out, &br); return; }
            if ((f->sub == 5u || f->sub == 6u || f->sub == 7u) && c >= '0' && c <= '9') {
                f->sub = 7u; add_branch_dedup(out, &br); return;
            }
            if (valid_end) {
                finish_value(&br);
                step_branch_byte(g, &br, c, out);
            }
            return;
        }

        case CHONK_GF_OBJ_START:
            if (is_ws(c)) {
                if (consume_ws(&br, c)) add_branch_dedup(out, &br);
                return;
            }
            br.ws_run = 0;
            if (c == '}') {
                if (object_ready(g, &br)) {
                    finish_value(&br);
                    add_branch_dedup(out, &br);
                }
            } else if (c == '"') {
                f->kind = CHONK_GF_OBJ_KEY;
                f->sub = 0;
                key_begin(&br);
                add_branch_dedup(out, &br);
            }
            return;

        case CHONK_GF_OBJ_KEY:
            br.ws_run = 0;
            if (f->sub == 0u) {
                if (c == '"') {
                    int found = -1;
                    for (uint16_t pi = 0; pi < nd->n_props; pi++) {
                        if (key_equals(&br, nd->props[pi].name)) { found = (int)pi; break; }
                    }
                    if (found >= 0) {
                        if (seen_get(&br, (uint16_t)found)) return; /* duplicate key */
                        seen_set(&br, (uint16_t)found);
                        f->enum_idx = nd->props[found].val_node;
                    } else if (nd->kind == NODE_ANY || nd->allow_additional) {
                        f->enum_idx = (nd->kind == NODE_OBJECT) ? nd->additional_node : 0u;
                    } else {
                        return;
                    }
                    key_end(&br);
                    f->kind = CHONK_GF_OBJ_COLON;
                    add_branch_dedup(out, &br);
                } else if (c == '\\') {
                    f->sub = 1u; add_branch_dedup(out, &br);
                } else if (c >= 0x20u) {
                    if (!key_append(&br, c)) return;
                    /* Early-prune key prefix if !allow_additional! */
                    if (nd->kind == NODE_OBJECT && !nd->allow_additional) {
                        bool any_ok = false;
                        for (uint16_t pi = 0; pi < nd->n_props; pi++) {
                            if (seen_get(&br, pi)) continue;
                            if (key_prefix_matches(&br, nd->props[pi].name)) {
                                any_ok = true; break;
                            }
                        }
                        if (!any_ok) return;
                    }
                    add_branch_dedup(out, &br);
                }
            } else {
                /* Escaped char inside key. */
                f->sub = 0u;
                if (!key_append(&br, c)) return;
                add_branch_dedup(out, &br);
            }
            return;

        case CHONK_GF_OBJ_COLON:
            if (is_ws(c)) {
                if (consume_ws(&br, c)) add_branch_dedup(out, &br);
                return;
            }
            br.ws_run = 0;
            if (c == ':' && br.depth < CHONK_GRAM_MAX_DEPTH) {
                uint16_t val_node = f->enum_idx;
                chonk_gram_frame_t *child = &br.stack[br.depth++];
                memset(child, 0, sizeof(*child));
                child->node_id = val_node;
                child->kind    = CHONK_GF_VALUE;
                expand_anyof(g, &br, out, 0);
            }
            return;

        case CHONK_GF_OBJ_AFTER_VAL:
            if (is_ws(c)) {
                if (consume_ws(&br, c)) add_branch_dedup(out, &br);
                return;
            }
            br.ws_run = 0;
            if (c == ',') {
                f->kind = CHONK_GF_OBJ_START;
                /* After comma, '}' is NOT allowed (must see '"'), reuse sub=1 to disallow '}'. */
                f->kind = CHONK_GF_OBJ_START;
                /* Even simpler: require next non-ws to be '"' by checking in OBJ_START?
                 * Let's keep a dedicated rule: only allow '}' if seen_mask==0 or wait:
                 * OBJ_START allows '}' when req_mask satisfied, which would allow trailing comma!
                 * Prevent trailing comma cleanly: handle '"' directly right here? Wait: whitespace
                 * can appear between ',' and '"'! Use f->sub = 1 on OBJ_START to forbid '}'! */
                f->sub = 1u;
                add_branch_dedup(out, &br);
            } else if (c == '}') {
                if (object_ready(g, &br)) {
                    finish_value(&br);
                    add_branch_dedup(out, &br);
                }
            }
            return;

        case CHONK_GF_ARR_START:
            if (is_ws(c)) {
                if (consume_ws(&br, c)) add_branch_dedup(out, &br);
                return;
            }
            br.ws_run = 0;
            if (c == ']' && f->sub == 0u) {
                finish_value(&br);
                add_branch_dedup(out, &br);
            } else if (br.depth < CHONK_GRAM_MAX_DEPTH) {
                uint16_t item_node = (nd->kind == NODE_ARRAY) ? nd->item_node : 0u;
                chonk_gram_frame_t *child = &br.stack[br.depth++];
                memset(child, 0, sizeof(*child));
                child->node_id = item_node;
                child->kind    = CHONK_GF_VALUE;
                chonk_gram_state_t tmp = {0};
                expand_anyof(g, &br, &tmp, 0);
                for (uint8_t i = 0; i < tmp.n_branches; i++) {
                    step_branch_byte(g, &tmp.branches[i], c, out);
                }
            }
            return;

        case CHONK_GF_ARR_AFTER_VAL:
            if (is_ws(c)) {
                if (consume_ws(&br, c)) add_branch_dedup(out, &br);
                return;
            }
            br.ws_run = 0;
            if (c == ',') {
                f->kind = CHONK_GF_ARR_START;
                f->sub  = 1u; /* forbid ']' immediately after ',' */
                add_branch_dedup(out, &br);
            } else if (c == ']') {
                finish_value(&br);
                add_branch_dedup(out, &br);
            }
            return;
    }
}

bool chonk_grammar_advance_bytes(const chonk_grammar_t *g, chonk_gram_state_t *st,
                                 const uint8_t *bytes, size_t len) {
    if (!g || !st) return false;
    chonk_gram_state_t cur = *st;
    for (size_t i = 0; i < len; i++) {
        chonk_gram_state_t next = {0};
        for (uint8_t b = 0; b < cur.n_branches; b++) {
            /* Enforce no trailing comma in OBJ_START (sub == 1 forbids '}'). */
            if (cur.branches[b].depth > 0) {
                chonk_gram_frame_t *top = &cur.branches[b].stack[cur.branches[b].depth - 1u];
                if (top->kind == CHONK_GF_OBJ_START && top->sub == 1u && bytes[i] == '}') {
                    continue;
                }
            }
            step_branch_byte(g, &cur.branches[b], bytes[i], &next);
        }
        if (next.n_branches == 0) return false;
        cur = next;
    }
    *st = cur;
    return true;
}

bool chonk_grammar_is_complete(const chonk_gram_state_t *st) {
    if (!st) return false;
    for (uint8_t b = 0; b < st->n_branches; b++) {
        if (st->branches[b].accepted) return true;
        /* Root-level number (depth==1, GF_NUM in valid end state) is complete at EOF! */
        if (st->branches[b].depth == 1u) {
            const chonk_gram_frame_t *f = &st->branches[b].stack[0];
            if (f->kind == CHONK_GF_NUM &&
                (f->sub == 1u || f->sub == 2u || f->sub == 4u || f->sub == 7u)) {
                return true;
            }
        }
    }
    return false;
}

uint32_t chonk_grammar_build_mask(const chonk_grammar_t *g,
                                  const chonk_gram_state_t *st,
                                  const uint8_t *const *piece_ptrs,
                                  const uint16_t *piece_lens,
                                  uint32_t vocab_size,
                                  int32_t eos_id,
                                  uint8_t *out_mask) {
    if (!g || !st || !out_mask) return 0;
    memset(out_mask, 0, vocab_size);
    uint32_t allowed = 0;

    /* Fast path: single branch inside free JSON string (non-escape):
     * any printable token with no '"' or '\\' is immediately valid! */
    bool fast_str = (st->n_branches == 1u && st->branches[0].depth > 0 &&
                     st->branches[0].stack[st->branches[0].depth - 1u].kind == CHONK_GF_STR &&
                     st->branches[0].stack[st->branches[0].depth - 1u].sub == 0u);

    for (uint32_t i = 0; i < vocab_size; i++) {
        if ((int32_t)i == eos_id) {
            if (chonk_grammar_is_complete(st)) { out_mask[i] = 1; allowed++; }
            continue;
        }
        uint16_t len = piece_lens[i];
        if (len == 0 || !piece_ptrs[i]) continue;
        if (fast_str) {
            bool simple = true;
            for (uint16_t j = 0; j < len; j++) {
                uint8_t c = piece_ptrs[i][j];
                if (c < 0x20u || c == '"' || c == '\\') { simple = false; break; }
            }
            if (simple) { out_mask[i] = 1; allowed++; continue; }
        }
        chonk_gram_state_t probe = *st;
        if (chonk_grammar_advance_bytes(g, &probe, piece_ptrs[i], len)) {
            out_mask[i] = 1;
            allowed++;
        }
    }
    return allowed;
}
