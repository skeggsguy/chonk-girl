/*
 * chonk_json.h — Safe json-c destruction workaround for upstream json-c 0.19.
 *
 * Upstream json-c 0.19 (libjson-c.5.5.0) has a bug in its iterative
 * json_object_put() destructor: any non-empty json_type_object or
 * json_type_array frees its leaf values, then restores ref_count to 1 and
 * returns 1 without freeing the container or its lh_table / array_list.
 *
 * Empty containers (length == 0) and scalar leaves DO free cleanly, so
 * chonk_json_put() detaches and drains containers bottom-up before calling
 * json_object_put() on the now-empty shell. This is also completely safe on
 * fixed/older json-c versions.
 *
 * Precondition: containers inside `obj` must form a uniquely-owned tree
 * (do not alias containers via json_object_get(); deep-copy or construct
 * owned containers instead; leaf scalars may still be shared safely).
 */
#ifndef CHONK_JSON_H
#define CHONK_JSON_H

#include <json-c/json.h>

static inline void chonk_json_put(json_object *obj) {
    if (!obj) return;
    enum json_type ty = json_object_get_type(obj);
    if (ty == json_type_object) {
        struct lh_table *tbl = json_object_get_object(obj);
        while (tbl) {
            struct lh_entry *e = lh_table_head(tbl);
            if (!e) break;
            json_object *v = (json_object *)lh_entry_v(e);
            if (v) (void)json_object_get(v);
            (void)lh_table_delete_entry(tbl, e);
            if (v) chonk_json_put(v);
        }
    } else if (ty == json_type_array) {
        for (size_t n = json_object_array_length(obj); n > 0; n--) {
            json_object *v = json_object_array_get_idx(obj, n - 1);
            if (v) (void)json_object_get(v);
            (void)json_object_array_del_idx(obj, n - 1, 1);
            if (v) chonk_json_put(v);
        }
    }
    (void)json_object_put(obj);
}

static inline int chonk_json_object_set(json_object *obj, const char *key,
                                        json_object *val) {
    if (!obj || !key) {
        chonk_json_put(val);
        return -1;
    }
    json_object *prev = NULL;
    if (json_object_object_get_ex(obj, key, &prev) && prev) {
        (void)json_object_get(prev);
        json_object_object_del(obj, key);
        chonk_json_put(prev);
    }
    return json_object_object_add(obj, key, val);
}

#endif /* CHONK_JSON_H */
