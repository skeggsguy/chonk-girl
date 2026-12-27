/*
 * chonky_cli.c — CLI driver & Step 2 full-model golden parity verifier.
 *
 * Modes:
 *   --verify-tokenizer <goldens_dir>   (Tier 1 header-only: exact token IDs)
 *   --verify-goldens   <goldens_dir>   (Tier 2 full model: 15 surgical tensors
 *                                       + 65 teacher-forced logit rows
 *                                       + 64 free-running greedy tokens)
 *   --prompt <text> [-n N] [--temp T]  (interactive text generation)
 *   --profile                          (print per-stage GPU/IO breakdown)
 */

#define _DARWIN_C_SOURCE

#include "chonk_model.h"
#include "chonk_sampler.h"
#include "chonk_tokenizer.h"

#include <json-c/json.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void print_profile(const char *label, const chonk_model_profile_t *p) {
    double tok_s = p->total_ms > 0.0 ? ((double)p->n_tokens / (p->total_ms / 1000.0)) : 0.0;
    uint64_t total_lookups = p->desk_hits + p->desk_misses;
    double hit_pct = total_lookups ? (100.0 * (double)p->desk_hits / (double)total_lookups) : 0.0;
    printf("[profile:%s] %llu tok in %.1f ms (%.2f tok/s) | "
           "emb=%.1f gdp=%.1f mqa=%.1f dense=%.1f route=%.1f hit_gpu=%.1f desk_io=%.1f moe_exp=%.1f lm_head=%.1f ms | "
           "desk hits=%llu misses=%llu (%.1f%%)\n",
           label, (unsigned long long)p->n_tokens, p->total_ms, tok_s,
           p->embed_ms, p->gdp_ms, p->mqa_ms, p->dense_ffn_ms,
           p->moe_route_ms, p->moe_shared_ms, p->moe_desk_io_ms, p->moe_exps_ms, p->lm_head_ms,
           (unsigned long long)p->desk_hits, (unsigned long long)p->desk_misses,
           hit_pct);
}

/* ------------------------------------------------------------------ */
/* Tier 1 tokenizer golden verification                                */
/* ------------------------------------------------------------------ */

static int verify_tokenizer(const char *model_path, const char *goldens_dir) {
    chonk_tokenizer_t *tok = chonk_tok_load_gguf(model_path);
    if (!tok) {
        fprintf(stderr, "verify_tokenizer: failed to load tokenizer from %s\n", model_path);
        return 1;
    }

    char path[1024];
    snprintf(path, sizeof(path), "%s/tokenizer_probes.json", goldens_dir);
    struct json_object *root = json_object_from_file(path);
    if (!root) {
        fprintf(stderr, "verify_tokenizer: failed to parse %s\n", path);
        chonk_tok_destroy(tok);
        return 1;
    }

    struct json_object *probes = NULL;
    int failures = 0;
    if (json_object_object_get_ex(root, "probes", &probes)) {
        size_t n = json_object_array_length(probes);
        for (size_t i = 0; i < n; i++) {
            struct json_object *p = json_object_array_get_idx(probes, i);
            struct json_object *jid, *jtxt, *jadd, *jps, *jtoks;
            json_object_object_get_ex(p, "id", &jid);
            json_object_object_get_ex(p, "text", &jtxt);
            json_object_object_get_ex(p, "add_special", &jadd);
            json_object_object_get_ex(p, "parse_special", &jps);
            json_object_object_get_ex(p, "tokens", &jtoks);

            const char *pid = json_object_get_string(jid);
            const char *txt = json_object_get_string(jtxt);
            size_t txt_len = (size_t)json_object_get_string_len(jtxt);
            bool add_bos = json_object_get_boolean(jadd);
            bool parse_sp = json_object_get_boolean(jps);
            size_t ref_n = json_object_array_length(jtoks);

            int32_t got[4096];
            size_t got_n = 0;
            int rc = chonk_tok_encode(tok, txt, txt_len, add_bos, parse_sp,
                                      got, 4096, &got_n);
            bool match = (rc == 0 && got_n == ref_n);
            size_t first_diff = ref_n;
            if (rc == 0) {
                size_t m = got_n < ref_n ? got_n : ref_n;
                for (size_t k = 0; k < m; k++) {
                    struct json_object *t = json_object_array_get_idx(jtoks, k);
                    struct json_object *tid;
                    json_object_object_get_ex(t, "id", &tid);
                    if (got[k] != json_object_get_int(tid)) {
                        match = false;
                        first_diff = k;
                        break;
                    }
                }
            }
            if (match) {
                printf("  [PASS] probe %-20s (%zu tokens exact)\n", pid, ref_n);
            } else {
                printf("  [FAIL] probe %-20s got_n=%zu ref_n=%zu first_diff=%zu\n",
                       pid, got_n, ref_n, first_diff);
                failures++;
            }
        }
    }
    json_object_put(root);

    /* Also check prompt_tokens.json. */
    snprintf(path, sizeof(path), "%s/prompt_tokens.json", goldens_dir);
    root = json_object_from_file(path);
    if (root) {
        struct json_object *jtxt, *jtoks;
        json_object_object_get_ex(root, "prompt_text", &jtxt);
        json_object_object_get_ex(root, "tokens", &jtoks);
        const char *txt = json_object_get_string(jtxt);
        size_t txt_len = (size_t)json_object_get_string_len(jtxt);
        size_t ref_n = json_object_array_length(jtoks);
        int32_t got[4096];
        size_t got_n = 0;
        int rc = chonk_tok_encode(tok, txt, txt_len, true, false, got, 4096, &got_n);
        bool match = (rc == 0 && got_n == ref_n);
        if (match) {
            for (size_t k = 0; k < ref_n; k++) {
                struct json_object *t = json_object_array_get_idx(jtoks, k);
                struct json_object *tid;
                json_object_object_get_ex(t, "id", &tid);
                if (got[k] != json_object_get_int(tid)) {
                    printf("    diff at idx %zu: got=%d ref=%d\n", k, got[k], json_object_get_int(tid));
                    match = false;
                }
            }
        }
        printf("  [%s] prompt_tokens.json     (got=%zu ref=%zu)\n",
               match ? "PASS" : "FAIL", got_n, ref_n);
        if (!match) failures++;
        json_object_put(root);
    }

    chonk_tok_destroy(tok);
    return failures ? 1 : 0;
}

/* ------------------------------------------------------------------ */
/* Tier 2 full-model golden verification                               */
/* ------------------------------------------------------------------ */

typedef struct {
    char     name[64];
    int32_t  ggml_type;
    int64_t  ne[4];
    uint64_t nbytes;
    void    *data;
} golden_tensor_t;

typedef struct {
    golden_tensor_t *items;
    uint32_t         count;
    uint32_t         n_tokens;
    uint32_t         n_embd;
    int              failures;
    int              checked;
} golden_ctx_t;

static int load_tensors_bin(const char *path, golden_ctx_t *gc) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "cannot open %s\n", path);
        return -1;
    }
    char magic[4];
    uint32_t count = 0;
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "CHKG", 4) != 0 ||
        fread(&count, 4, 1, f) != 1 || count > 1024) {
        fclose(f);
        return -1;
    }
    gc->items = (golden_tensor_t *)calloc(count, sizeof(*gc->items));
    gc->count = count;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t nlen = 0;
        if (fread(&nlen, 4, 1, f) != 1 || nlen >= sizeof(gc->items[i].name)) {
            fclose(f);
            return -1;
        }
        if (fread(gc->items[i].name, 1, nlen, f) != nlen) { fclose(f); return -1; }
        gc->items[i].name[nlen] = '\0';
        if (fread(&gc->items[i].ggml_type, 4, 1, f) != 1 ||
            fread(gc->items[i].ne, 8, 4, f) != 4 ||
            fread(&gc->items[i].nbytes, 8, 1, f) != 1) {
            fclose(f);
            return -1;
        }
        gc->items[i].data = malloc((size_t)gc->items[i].nbytes);
        if (!gc->items[i].data ||
            fread(gc->items[i].data, 1, (size_t)gc->items[i].nbytes, f) != gc->items[i].nbytes) {
            fclose(f);
            return -1;
        }
    }
    fclose(f);
    return 0;
}

static void free_golden_ctx(golden_ctx_t *gc) {
    for (uint32_t i = 0; i < gc->count; i++) free(gc->items[i].data);
    free(gc->items);
}

static double vec_cos_sim(const float *a, const float *b, uint32_t n,
                          float *out_max_abs) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float m = 0.0f;
    for (uint32_t i = 0; i < n; i++) {
        double av = a[i], bv = b[i];
        dot += av * bv;
        na += av * av;
        nb += bv * bv;
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    if (out_max_abs) *out_max_abs = m;
    double denom = sqrt(na) * sqrt(nb);
    return denom > 0.0 ? (dot / denom) : 0.0;
}

static int32_t argmax_f32(const float *v, uint32_t n) {
    int32_t best = 0;
    float bv = v[0];
    for (uint32_t i = 1; i < n; i++) {
        if (v[i] > bv) { bv = v[i]; best = (int32_t)i; }
    }
    return best;
}

static void golden_probe_cb(const char *name, const float *f32_data,
                            const int32_t *i32_data, uint32_t n_elems,
                            void *user) {
    golden_ctx_t *gc = (golden_ctx_t *)user;
    const golden_tensor_t *gt = NULL;
    for (uint32_t i = 0; i < gc->count; i++) {
        if (strcmp(gc->items[i].name, name) == 0) { gt = &gc->items[i]; break; }
    }
    if (!gt) return;
    gc->checked++;

    if (strcmp(name, "ffn_moe_topk-3") == 0 && i32_data) {
        /* ggml_top_k view has row stride 512 ints in tensors.bin. */
        const int32_t *ref = (const int32_t *)gt->data;
        uint32_t T = gc->n_tokens;
        uint32_t k = 10;
        uint32_t stride = (gt->nbytes == (uint64_t)(T - 1) * 512u * 4u + k * 4u) ? 512u : k;
        uint32_t set_match = 0, exact_match = 0;
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t j = 0; j < k; j++) {
                int32_t g = i32_data[t * k + j];
                if (g == ref[t * stride + j]) exact_match++;
                for (uint32_t r = 0; r < k; r++) {
                    if (g == ref[t * stride + r]) { set_match++; break; }
                }
            }
        }
        double pct = 100.0 * (double)set_match / (double)(T * k);
        printf("  [probe] %-18s topk set-match=%.2f%% (order-exact=%.2f%%)\n",
               name, pct, 100.0 * (double)exact_match / (double)(T * k));
        if (pct < 99.0) gc->failures++;
        return;
    }

    if (!f32_data) return;

    if (strncmp(name, "l_out-", 6) == 0) {
        /* Transpose our [T, 3, D] to ggml [T, D, 3] for comparison. */
        const float *ref = (const float *)gt->data;
        uint32_t T = gc->n_tokens, D = gc->n_embd;
        double dot = 0.0, na = 0.0, nb = 0.0;
        float max_abs = 0.0f;
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t s = 0; s < 3; s++) {
                for (uint32_t d = 0; d < D; d++) {
                    float a = f32_data[(t * 3u + s) * D + d];
                    float b = ref[(t * D + d) * 3u + s];
                    dot += (double)a * (double)b;
                    na += (double)a * (double)a;
                    nb += (double)b * (double)b;
                    float diff = fabsf(a - b);
                    if (diff > max_abs) max_abs = diff;
                }
            }
        }
        double cos = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
        const bool is_deep = (strcmp(name, "l_out-39") == 0);
        double tok0_cos = 0.0, toklast_cos = 0.0;
        if (is_deep) {
            uint32_t check_ts[2] = { 0u, T - 1u };
            for (int ci = 0; ci < 2; ci++) {
                uint32_t t = check_ts[ci];
                double td = 0, tna = 0, tnb = 0;
                for (uint32_t s = 0; s < 3; s++)
                    for (uint32_t d = 0; d < D; d++) {
                        float a = f32_data[(t * 3u + s) * D + d];
                        float b = ref[(t * D + d) * 3u + s];
                        td += (double)a * b; tna += (double)a * a; tnb += (double)b * b;
                    }
                double tc = (tna > 0.0 && tnb > 0.0) ? (td / (sqrt(tna) * sqrt(tnb))) : 0.0;
                if (ci == 0) tok0_cos = tc; else toklast_cos = tc;
            }
        }
        bool ok = is_deep ? (cos >= 0.95 && tok0_cos >= 0.9999 && toklast_cos >= 0.999)
                          : (cos >= 0.9999);
        if (is_deep) {
            printf("  [probe] %-18s cos_sim=%.8f (tok0=%.8f last=%.8f) max_abs=%.4e %s\n",
                   name, cos, tok0_cos, toklast_cos, max_abs, ok ? "PASS" : "FAIL");
        } else {
            printf("  [probe] %-18s cos_sim=%.8f max_abs=%.4e %s\n",
                   name, cos, max_abs, ok ? "PASS" : "FAIL");
        }
        if (!ok) gc->failures++;
        return;
    }

    const float *ref = (const float *)gt->data;
    float max_abs = 0.0f;
    double cos = vec_cos_sim(f32_data, ref, n_elems, &max_abs);
    const bool is_final = (strcmp(name, "result_norm") == 0 ||
                           strcmp(name, "result_output") == 0);
    bool ok = is_final ? (cos >= 0.999) : (cos >= 0.9999);
    printf("  [probe] %-18s cos_sim=%.8f max_abs=%.4e %s\n",
           name, cos, max_abs, ok ? "PASS" : "FAIL");
    if (!ok) gc->failures++;
}

static int load_json_token_ids(const char *path, int32_t **out_ids, uint32_t *out_n) {
    struct json_object *root = json_object_from_file(path);
    if (!root) return -1;
    struct json_object *jtoks = NULL;
    if (!json_object_object_get_ex(root, "tokens", &jtoks)) {
        json_object_put(root);
        return -1;
    }
    size_t n = json_object_array_length(jtoks);
    int32_t *ids = (int32_t *)malloc(n * sizeof(int32_t));
    for (size_t i = 0; i < n; i++) {
        struct json_object *t = json_object_array_get_idx(jtoks, i);
        struct json_object *tid;
        json_object_object_get_ex(t, "id", &tid);
        ids[i] = json_object_get_int(tid);
    }
    json_object_put(root);
    *out_ids = ids;
    *out_n = (uint32_t)n;
    return 0;
}

static int verify_goldens(chonk_model_t *m, const char *goldens_dir, bool show_prof) {
    const chonk_hparams_t *hp = chonk_model_hparams(m);
    const uint32_t V = hp->vocab_size;

    int32_t *prompt_ids = NULL, *greedy_ids = NULL;
    uint32_t n_prompt = 0, n_greedy = 0;
    char pbuf[1024];

    snprintf(pbuf, sizeof(pbuf), "%s/prompt_tokens.json", goldens_dir);
    if (load_json_token_ids(pbuf, &prompt_ids, &n_prompt) != 0) {
        fprintf(stderr, "failed to load %s\n", pbuf);
        return 1;
    }
    snprintf(pbuf, sizeof(pbuf), "%s/greedy_tokens.json", goldens_dir);
    if (load_json_token_ids(pbuf, &greedy_ids, &n_greedy) != 0) {
        fprintf(stderr, "failed to load %s\n", pbuf);
        free(prompt_ids);
        return 1;
    }

    golden_ctx_t gc = {0};
    gc.n_tokens = n_prompt;
    gc.n_embd = hp->n_embd;
    snprintf(pbuf, sizeof(pbuf), "%s/tensors.bin", goldens_dir);
    if (load_tensors_bin(pbuf, &gc) != 0) {
        fprintf(stderr, "failed to load %s\n", pbuf);
        free(prompt_ids);
        free(greedy_ids);
        return 1;
    }

    float *logits = (float *)malloc((size_t)V * sizeof(float));
    float *ref_logits = (float *)malloc((size_t)V * sizeof(float));
    if (!logits || !ref_logits) return 1;

    printf("=== Phase 1: Surgical 15-checkpoint prefill parity (%u tokens) ===\n", n_prompt);
    chonk_model_reset_state(m);
    chonk_model_profile_t pp = {0};
    if (chonk_model_forward(m, prompt_ids, n_prompt, logits,
                            golden_probe_cb, &gc, show_prof ? &pp : NULL) != 0) {
        fprintf(stderr, "prefill forward failed\n");
        return 1;
    }
    if (show_prof) print_profile("prefill-probed", &pp);

    /* Phase 2: Teacher-forced 65-row logit parity against logits_pos_last.bin. */
    printf("\n=== Phase 2: Teacher-forced logit parity (prompt + %u decode steps) ===\n", n_greedy);
    snprintf(pbuf, sizeof(pbuf), "%s/logits_pos_last.bin", goldens_dir);
    FILE *lf = fopen(pbuf, "rb");
    if (!lf) {
        fprintf(stderr, "failed to open %s\n", pbuf);
        return 1;
    }

    double min_cos = 1.0, sum_cos = 0.0;
    uint32_t top1_matches = 0;
    float worst_abs = 0.0f;
    chonk_model_profile_t dp = {0};

    for (uint32_t step = 0; step <= n_greedy; step++) {
        if (step > 0) {
            int32_t tok = greedy_ids[step - 1];
            if (chonk_model_forward(m, &tok, 1, logits, NULL, NULL, &dp) != 0) {
                fprintf(stderr, "decode step %u failed\n", step);
                fclose(lf);
                return 1;
            }
        }
        if (fread(ref_logits, sizeof(float), V, lf) != V) {
            fprintf(stderr, "short read on logits_pos_last.bin at step %u\n", step);
            fclose(lf);
            return 1;
        }
        float ma = 0.0f;
        double cs = vec_cos_sim(logits, ref_logits, V, &ma);
        int32_t g_top = argmax_f32(logits, V);
        int32_t r_top = argmax_f32(ref_logits, V);
        if (cs < min_cos) min_cos = cs;
        sum_cos += cs;
        if (ma > worst_abs) worst_abs = ma;
        if (g_top == r_top) top1_matches++;
        if (step < 5 || g_top != r_top || cs < 0.9999) {
            printf("  step %2u: cos_sim=%.8f max_abs=%.4e top1=%d (ref=%d) %s\n",
                   step, cs, ma, g_top, r_top, g_top == r_top ? "OK" : "DIFF");
        }
    }
    fclose(lf);
    double top1_pct = 100.0 * (double)top1_matches / (double)(n_greedy + 1);
    printf("  SUMMARY: %u/%u top-1 exact (%.2f%%), mean_cos=%.8f, min_cos=%.8f, worst_abs=%.4e\n",
           top1_matches, n_greedy + 1, top1_pct, sum_cos / (double)(n_greedy + 1),
           min_cos, worst_abs);
    print_profile("decode-64", &dp);

    /* Phase 3: Free-running greedy generation (64 tokens, unprobed prefill + decode). */
    printf("\n=== Phase 3: Free-running greedy generation (%u tokens) ===\n", n_greedy);
    chonk_model_reset_state(m);
    chonk_model_profile_t pf_clean = {0}, dec_clean = {0};
    if (chonk_model_forward(m, prompt_ids, n_prompt, logits, NULL, NULL, &pf_clean) != 0)
        return 1;
    uint32_t free_exact = 0;
    int32_t first_div = -1;
    for (uint32_t i = 0; i < n_greedy; i++) {
        int32_t tok = argmax_f32(logits, V);
        if (tok == greedy_ids[i]) {
            free_exact++;
        } else if (first_div < 0) {
            first_div = (int32_t)i;
            printf("  first greedy divergence at token %u: got=%d ref=%d\n",
                   i, tok, greedy_ids[i]);
        }
        if (i + 1 < n_greedy) {
            if (chonk_model_forward(m, &tok, 1, logits, NULL, NULL, &dec_clean) != 0)
                return 1;
        }
    }
    printf("  FREE-RUNNING GREEDY: %u/%u exact matches (first_div=%d)\n",
           free_exact, n_greedy, first_div);
    print_profile("prefill-warm", &pf_clean);
    print_profile("decode-warm", &dec_clean);

    uint64_t sb = 0, db = 0, kb = 0, scb = 0;
    chonk_model_mem_bytes(m, &sb, &db, &kb, &scb);
    printf("\n[memory] staff=%.2f GiB, desk=%.2f GiB, kv+state=%.1f MiB, scratch=%.1f MiB, total=%.2f GiB\n",
           (double)sb / (1024.0 * 1024.0 * 1024.0),
           (double)db / (1024.0 * 1024.0 * 1024.0),
           (double)kb / (1024.0 * 1024.0),
           (double)scb / (1024.0 * 1024.0),
           (double)(sb + db + kb + scb) / (1024.0 * 1024.0 * 1024.0));

    double mean_cos = sum_cos / (double)(n_greedy + 1);
    int pass = (gc.failures == 0 && gc.checked >= 15 &&
                mean_cos >= 0.999 && min_cos >= 0.995 && top1_pct >= 98.0);
    printf("\n=== GOLDEN VERIFICATION: %s (probes_checked=%d failures=%d) ===\n",
           pass ? "PASSED" : "FAILED", gc.checked, gc.failures);

    free(logits);
    free(ref_logits);
    free_golden_ctx(&gc);
    free(prompt_ids);
    free(greedy_ids);
    return pass ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* Native MTP Layer 40 verification & K=1..4 sweep                     */
/* ------------------------------------------------------------------ */

static int verify_mtp(chonk_model_t *m, const char *gdir, uint32_t n_gen, float p_min) {
    if (!chonk_model_has_mtp(m)) {
        fprintf(stderr, "verify_mtp requires --mtp <path>\n");
        return 1;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/prompt_tokens.json", gdir);
    int32_t *prompt_ids = NULL;
    uint32_t n_prompt = 0;
    if (load_json_token_ids(path, &prompt_ids, &n_prompt) != 0) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }

    const uint32_t V = chonk_model_hparams(m)->vocab_size;
    float *logits = (float *)malloc((size_t)(CHONK_MTP_MAX_K + 1u) * V * sizeof(float));
    int32_t *base_ids = (int32_t *)malloc((size_t)n_gen * sizeof(int32_t));
    int32_t *mtp_ids  = (int32_t *)malloc((size_t)n_gen * sizeof(int32_t));
    if (!logits || !base_ids || !mtp_ids) {
        free(logits); free(base_ids); free(mtp_ids); free(prompt_ids);
        return 1;
    }

    /* Warmup + baseline greedy decode (no MTP). */
    printf("=== MTP Verification: Baseline greedy (%u tokens) ===\n", n_gen);
    chonk_model_reset_state(m);
    if (chonk_model_forward(m, prompt_ids, n_prompt, logits, NULL, NULL, NULL) != 0) goto fail;
    /* One warmup pass so desk is warm for both base and MTP apples-to-apples. */
    for (uint32_t i = 0; i < n_gen; i++) {
        base_ids[i] = argmax_f32(logits, V);
        if (i + 1 < n_gen) {
            if (chonk_model_forward(m, &base_ids[i], 1, logits, NULL, NULL, NULL) != 0) goto fail;
        }
    }
    chonk_model_reset_state(m);
    if (chonk_model_forward(m, prompt_ids, n_prompt, logits, NULL, NULL, NULL) != 0) goto fail;
    double base_t0 = now_ms();
    for (uint32_t i = 0; i < n_gen; i++) {
        int32_t tok = argmax_f32(logits, V);
        if (tok != base_ids[i]) {
            fprintf(stderr, "baseline non-deterministic at %u\n", i);
            goto fail;
        }
        if (i + 1 < n_gen) {
            if (chonk_model_forward(m, &tok, 1, logits, NULL, NULL, NULL) != 0) goto fail;
        }
    }
    double base_ms = now_ms() - base_t0;
    double base_tps = (double)(n_gen - 1u) / (base_ms / 1000.0);
    printf("  [base warm] %u tok in %.1f ms (%.2f tok/s)\n", n_gen - 1u, base_ms, base_tps);

    int all_pass = 1;
    for (uint32_t K = 1u; K <= CHONK_MTP_MAX_K; K++) {
        chonk_model_reset_state(m);
        double pf0 = now_ms();
        if (chonk_model_forward_mtp_prefill(m, prompt_ids, n_prompt, logits, NULL) != 0) goto fail;
        double pf_ms = now_ms() - pf0;

        uint32_t out_n = 0;
        int32_t id_last = argmax_f32(logits, V);
        mtp_ids[out_n++] = id_last;

        uint64_t total_drafted = 0, total_accepted = 0, rounds = 0;
        double draft_ms_acc = 0.0, verify_ms_acc = 0.0, commit_ms_acc = 0.0;
        double dec0 = now_ms();

        while (out_n < n_gen) {
            uint32_t rem = n_gen - out_n;
            uint32_t k_req = K;
            if (k_req >= rem) k_req = rem - 1u;
            int32_t draft[CHONK_MTP_MAX_K];
            int nd = 0;
            if (k_req > 0) {
                double t0 = now_ms();
                nd = chonk_model_mtp_draft(m, id_last, k_req, 0.0f, p_min, NULL, draft, NULL, NULL);
                draft_ms_acc += now_ms() - t0;
                if (nd < 0) goto fail;
            }
            double tv0 = now_ms();
            if (chonk_model_mtp_verify(m, id_last, draft, (uint32_t)nd, logits, NULL) != 0) goto fail;
            verify_ms_acc += now_ms() - tv0;

            uint32_t n_acc = 0;
            int32_t bonus = 0;
            for (int j = 0; j < nd; j++) {
                int32_t tgt = argmax_f32(logits + (size_t)j * V, V);
                if (tgt == draft[j]) {
                    n_acc++;
                } else {
                    bonus = tgt;
                    break;
                }
            }
            if ((int)n_acc == nd) {
                bonus = argmax_f32(logits + (size_t)nd * V, V);
            }

            double tc0 = now_ms();
            if (chonk_model_mtp_commit(m, n_acc, draft, NULL) != 0) goto fail;
            commit_ms_acc += now_ms() - tc0;

            for (uint32_t j = 0; j < n_acc && out_n < n_gen; j++) {
                mtp_ids[out_n++] = draft[j];
            }
            if (out_n < n_gen) {
                mtp_ids[out_n++] = bonus;
            }
            id_last = bonus;
            total_drafted += (uint64_t)nd;
            total_accepted += (uint64_t)n_acc;
            rounds++;
        }
        double dec_ms = now_ms() - dec0;
        double tps = (double)(n_gen - 1u) / (dec_ms / 1000.0);

        uint32_t exact = 0;
        int32_t first_diff = -1;
        for (uint32_t i = 0; i < n_gen; i++) {
            if (mtp_ids[i] == base_ids[i]) exact++;
            else if (first_diff < 0) first_diff = (int32_t)i;
        }
        double acc_pct = total_drafted ? (100.0 * (double)total_accepted / (double)total_drafted) : 0.0;
        printf("  [MTP K=%u] exact=%u/%u (first_diff=%d) | %.2f tok/s (%.2fx base) | "
               "acc=%.1f%% (%llu/%llu, %.2f tok/rnd) | pf=%.1fms draft=%.1fms verify=%.1fms commit=%.1fms\n",
               K, exact, n_gen, first_diff, tps, tps / base_tps, acc_pct,
               (unsigned long long)total_accepted, (unsigned long long)total_drafted,
               rounds ? (double)(n_gen - 1u) / (double)rounds : 0.0,
               pf_ms, draft_ms_acc, verify_ms_acc, commit_ms_acc);
        if (exact != n_gen) all_pass = 0;
    }

    uint64_t sb = 0, db = 0, kb = 0, scb = 0;
    chonk_model_mem_bytes(m, &sb, &db, &kb, &scb);
    printf("[memory+mtp] staff+mtp=%.2f GiB, desk=%.2f GiB, kv+state+snaps=%.1f MiB, scratch=%.1f MiB, total=%.2f GiB\n",
           (double)sb / (1024.0 * 1024.0 * 1024.0),
           (double)db / (1024.0 * 1024.0 * 1024.0),
           (double)kb / (1024.0 * 1024.0),
           (double)scb / (1024.0 * 1024.0),
           (double)(sb + db + kb + scb) / (1024.0 * 1024.0 * 1024.0));
    printf("=== MTP VERIFICATION: %s ===\n", all_pass ? "PASSED" : "FAILED");

    free(logits); free(base_ids); free(mtp_ids); free(prompt_ids);
    return all_pass ? 0 : 1;

fail:
    free(logits); free(base_ids); free(mtp_ids); free(prompt_ids);
    return 1;
}

/* ------------------------------------------------------------------ */
/* Step 5: Multi-Session Ragged Batch Parity (Tier-A memcmp==0) + C1-4 */
/* ------------------------------------------------------------------ */

static int verify_batch(chonk_model_t *m, const char *gdir, uint32_t n_steps, bool show_prof) {
    if (chonk_model_n_slots(m) < 5u) {
        fprintf(stderr, "verify_batch requires --n-slots 5\n");
        return 1;
    }
    char path[1024];
    snprintf(path, sizeof(path), "%s/prompt_tokens.json", gdir);
    int32_t *prompt_ids = NULL;
    uint32_t n_prompt = 0;
    if (load_json_token_ids(path, &prompt_ids, &n_prompt) != 0 || n_prompt < 80) {
        fprintf(stderr, "failed to load %s\n", path);
        return 1;
    }

    const uint32_t V = chonk_model_hparams(m)->vocab_size;
    /* 4 distinct prompt lengths (ragged!) */
    const uint32_t lens[4] = { 64u, 73u, 85u, n_prompt };
    float *solo_logits = (float *)malloc((size_t)4u * V * sizeof(float));
    float *bat_logits  = (float *)malloc((size_t)4u * V * sizeof(float));
    float *rev_logits  = (float *)malloc((size_t)4u * V * sizeof(float));
    int32_t first_toks[4];
    if (!solo_logits || !bat_logits || !rev_logits) return 1;

    /* 1) Solo B=1 reference for 4 distinct slots. */
    printf("=== Step 5 Wave 5B: Full 40-Layer Tier-A Multi-Session Determinism ===\n");
    chonk_model_reset_state(m);
    for (uint32_t s = 0; s < 4u; s++) {
        if (chonk_model_slot_forward_prefill(m, s, prompt_ids, lens[s], true,
                                             solo_logits + (size_t)s * V, NULL) != 0)
            return 1;
        first_toks[s] = argmax_f32(solo_logits + (size_t)s * V, V);
    }
    /* Step each slot 1 token solo. */
    for (uint32_t s = 0; s < 4u; s++) {
        if (chonk_model_decode_batch(m, &s, &first_toks[s], 1u,
                                     solo_logits + (size_t)s * V, NULL) != 0)
            return 1;
    }

    /* 2) Ragged B=4 [0, 1, 2, 3] vs solo => MUST BE BIT-IDENTICAL (memcmp==0)! */
    chonk_model_reset_state(m);
    for (uint32_t s = 0; s < 4u; s++) {
        if (chonk_model_slot_forward_prefill(m, s, prompt_ids, lens[s], false, NULL, NULL) != 0)
            return 1;
    }
    uint32_t order_fwd[4] = { 0u, 1u, 2u, 3u };
    if (chonk_model_decode_batch(m, order_fwd, first_toks, 4u, bat_logits, NULL) != 0) return 1;

    /* 3) Reversed B=4 [3, 2, 1, 0] vs solo => MUST BE BIT-IDENTICAL (memcmp==0)! */
    chonk_model_reset_state(m);
    for (uint32_t s = 0; s < 4u; s++) {
        if (chonk_model_slot_forward_prefill(m, s, prompt_ids, lens[s], false, NULL, NULL) != 0)
            return 1;
    }
    uint32_t order_rev[4] = { 3u, 2u, 1u, 0u };
    int32_t toks_rev[4] = { first_toks[3], first_toks[2], first_toks[1], first_toks[0] };
    if (chonk_model_decode_batch(m, order_rev, toks_rev, 4u, rev_logits, NULL) != 0) return 1;

    int pass = 1;
    for (uint32_t s = 0; s < 4u; s++) {
        int eq_fwd = (memcmp(solo_logits + (size_t)s * V, bat_logits + (size_t)s * V, (size_t)V * sizeof(float)) == 0);
        int eq_rev = (memcmp(solo_logits + (size_t)s * V, rev_logits + (size_t)(3u - s) * V, (size_t)V * sizeof(float)) == 0);
        float max_d_fwd = 0.0f, max_d_rev = 0.0f;
        for (uint32_t i = 0; i < V; i++) {
            float df = fabsf(solo_logits[(size_t)s * V + i] - bat_logits[(size_t)s * V + i]);
            float dr = fabsf(solo_logits[(size_t)s * V + i] - rev_logits[(size_t)(3u - s) * V + i]);
            if (df > max_d_fwd) max_d_fwd = df;
            if (dr > max_d_rev) max_d_rev = dr;
        }
        printf("  slot %u (len=%u): B=4_fwd memcmp=%s (max_diff=%.2e) | B=4_rev memcmp=%s (max_diff=%.2e)\n",
               s, lens[s], eq_fwd ? "0(EXACT)" : "DIFF", max_d_fwd,
               eq_rev ? "0(EXACT)" : "DIFF", max_d_rev);
        if (!eq_fwd || !eq_rev) pass = 0;
    }

    /* 4) Checkpoint Export/Import exact parity (slot 0 -> slot 4 at page boundary 64). */
    chonk_model_reset_state(m);
    if (chonk_model_slot_forward_prefill(m, 0u, prompt_ids, 64u, false, NULL, NULL) != 0) return 1;
    size_t gdp_sz = chonk_model_gdp_state_size(m);
    size_t kv_sz  = chonk_model_kv_page_bytes(m);
    void *gdp_buf = malloc(gdp_sz);
    void *kv_buf  = malloc(kv_sz);
    if (!gdp_buf || !kv_buf) return 1;
    if (chonk_model_slot_export_gdp(m, 0u, gdp_buf) != 0 ||
        chonk_model_slot_export_kv(m, 0u, 1u, kv_buf) != 0) return 1;
    if (chonk_model_slot_import_kv(m, 4u, 1u, kv_buf) != 0 ||
        chonk_model_slot_import_gdp(m, 4u, gdp_buf) != 0) return 1;
    uint32_t s0 = 0u, s4 = 4u;
    int32_t next_t = prompt_ids[64];
    if (chonk_model_decode_batch(m, &s0, &next_t, 1u, solo_logits, NULL) != 0 ||
        chonk_model_decode_batch(m, &s4, &next_t, 1u, bat_logits, NULL) != 0) return 1;
    int ckpt_eq = (memcmp(solo_logits, bat_logits, (size_t)V * sizeof(float)) == 0);
    printf("  checkpoint export/import (slot 0 -> slot 4, 64 tok): memcmp=%s\n",
           ckpt_eq ? "0(EXACT)" : "DIFF");
    if (!ckpt_eq) pass = 0;

    /* 5) CoW Prefix Attach parity (slot 0 shares page with slot 4). */
    chonk_model_reset_state(m);
    if (chonk_model_slot_forward_prefill(m, 0u, prompt_ids, 64u, false, NULL, NULL) != 0) return 1;
    uint32_t ppages[4], n_full = 0;
    if (chonk_model_slot_export_gdp(m, 0u, gdp_buf) != 0 ||
        chonk_model_slot_get_pages(m, 0u, ppages, 4u, &n_full) != 0 || n_full != 1u) return 1;
    if (chonk_model_slot_attach_pages(m, 4u, ppages, n_full, gdp_buf) != 0) return 1;
    if (chonk_model_decode_batch(m, &s0, &next_t, 1u, solo_logits, NULL) != 0 ||
        chonk_model_decode_batch(m, &s4, &next_t, 1u, bat_logits, NULL) != 0) return 1;
    int cow_eq = (memcmp(solo_logits, bat_logits, (size_t)V * sizeof(float)) == 0);
    printf("  CoW prefix attach (slot 0 <-> slot 4, 64 tok): memcmp=%s\n",
           cow_eq ? "0(EXACT)" : "DIFF");
    if (!cow_eq) pass = 0;

    /* 5b) Layer-preemptible prefill interleaved with another slot's decode => memcmp==0! */
    chonk_model_reset_state(m);
    if (chonk_model_slot_forward_prefill(m, 0u, prompt_ids, 64u, true, solo_logits, NULL) != 0) return 1;
    chonk_model_reset_state(m);
    if (chonk_model_slot_forward_prefill(m, 1u, prompt_ids, 32u, false, NULL, NULL) != 0) return 1;
    uint32_t slices = 0;
    for (;;) {
        int s1_id = 1;
        int32_t dtok = prompt_ids[32u + (slices % 16u)];
        int prc = chonk_model_slot_prefill_slice(m, 0u, prompt_ids, 64u, true, false,
                                                 0.001 /* force yield every layer */,
                                                 bat_logits, NULL);
        if (prc < 0) return 1;
        slices++;
        if (prc == 0) break;
        /* Interleave a real decode step on slot 1 while slot 0 is paused mid-layer-stack! */
        uint32_t sid1 = (uint32_t)s1_id;
        if (chonk_model_decode_batch(m, &sid1, &dtok, 1u, rev_logits, NULL) != 0) return 1;
    }
    int pf_eq = (memcmp(solo_logits, bat_logits, (size_t)V * sizeof(float)) == 0);
    printf("  layer-preemptible prefill (%u slices interleaved w/ slot 1 decode): memcmp=%s\n",
           slices, pf_eq ? "0(EXACT)" : "DIFF");
    if (!pf_eq || slices < 2u) pass = 0;

    /* 5c) R3-6 Ragged multi-slot concurrent prefill (3 slots [64, 73, 85] packed + yielded + decode) */
    {
        chonk_model_reset_state(m);
        for (uint32_t s = 0; s < 3u; s++) {
            if (chonk_model_slot_forward_prefill(m, s, prompt_ids, lens[s], true,
                                                 solo_logits + (size_t)s * V, NULL) != 0) return 1;
        }
        chonk_model_reset_state(m);
        if (chonk_model_slot_forward_prefill(m, 3u, prompt_ids, 32u, false, NULL, NULL) != 0) return 1;
        uint32_t pf_sids[3] = { 0u, 1u, 2u };
        uint32_t pf_rcnt[3] = { lens[0], lens[1], lens[2] };
        uint8_t  pf_clg[3]  = { 1u, 1u, 1u };
        uint8_t  pf_mtp[3]  = { 0u, 0u, 0u };
        uint32_t t_pack = lens[0] + lens[1] + lens[2];
        int32_t *pf_toks = (int32_t *)malloc((size_t)t_pack * sizeof(int32_t));
        if (!pf_toks) return 1;
        memcpy(pf_toks, prompt_ids, lens[0] * sizeof(int32_t));
        memcpy(pf_toks + lens[0], prompt_ids, lens[1] * sizeof(int32_t));
        memcpy(pf_toks + lens[0] + lens[1], prompt_ids, lens[2] * sizeof(int32_t));
        uint32_t bslices = 0;
        for (;;) {
            int prc = chonk_model_prefill_batch_slice(m, pf_sids, pf_toks, pf_rcnt, 3u,
                                                      pf_clg, pf_mtp, 5.0 /* yield mid-stack */,
                                                      bat_logits, NULL);
            if (prc < 0) { free(pf_toks); return 1; }
            bslices++;
            if (prc == 0) break;
            uint32_t sid3 = 3u;
            int32_t dtok = prompt_ids[32u + (bslices % 16u)];
            if (chonk_model_decode_batch(m, &sid3, &dtok, 1u, rev_logits, NULL) != 0) { free(pf_toks); return 1; }
        }
        free(pf_toks);
        float max_d_rpf = 0.0f;
        uint32_t argmax_ok = 0;
        for (uint32_t s = 0; s < 3u; s++) {
            if (argmax_f32(solo_logits + (size_t)s * V, V) == argmax_f32(bat_logits + (size_t)s * V, V)) {
                argmax_ok++;
            }
            for (uint32_t i = 0; i < V; i++) {
                float d = fabsf(solo_logits[(size_t)s * V + i] - bat_logits[(size_t)s * V + i]);
                if (d > max_d_rpf) max_d_rpf = d;
            }
        }
        printf("  ragged concurrent prefill B=3 [%u,%u,%u] (%u slices): argmax=%u/3 max_diff=%.2e\n",
               lens[0], lens[1], lens[2], bslices, argmax_ok, max_d_rpf);
        if (argmax_ok != 3u || max_d_rpf > 5e-2f) pass = 0;
    }
    free(gdp_buf);
    free(kv_buf);

    /* 6) Live C1..C4 Multi-Session Throughput Benchmark (warm desk). */
    printf("\n=== Live Multi-Session Throughput (C1..C4, %u steps each) ===\n", n_steps);
    for (uint32_t B = 1u; B <= 4u; B++) {
        chonk_model_reset_state(m);
        uint32_t sids[4];
        int32_t cur_toks[4];
        for (uint32_t b = 0; b < B; b++) {
            sids[b] = b;
            if (chonk_model_slot_forward_prefill(m, b, prompt_ids, lens[b], true,
                                                 bat_logits + (size_t)b * V, NULL) != 0)
                return 1;
            cur_toks[b] = argmax_f32(bat_logits + (size_t)b * V, V);
        }
        /* 4 warmup steps to warm active slots. */
        for (uint32_t w = 0; w < 4u; w++) {
            if (chonk_model_decode_batch(m, sids, cur_toks, B, bat_logits, NULL) != 0) return 1;
            for (uint32_t b = 0; b < B; b++) cur_toks[b] = argmax_f32(bat_logits + (size_t)b * V, V);
        }
        chonk_model_profile_t bp = {0};
        double t0 = now_ms();
        for (uint32_t st = 0; st < n_steps; st++) {
            if (chonk_model_decode_batch(m, sids, cur_toks, B, bat_logits,
                                         show_prof ? &bp : NULL) != 0) return 1;
            for (uint32_t b = 0; b < B; b++) cur_toks[b] = argmax_f32(bat_logits + (size_t)b * V, V);
        }
        double ms = now_ms() - t0;
        double agg_tps = (double)(B * n_steps) / (ms / 1000.0);
        double user_tps = agg_tps / (double)B;
        printf("  [C%u B=%u] %u tok in %.1f ms => %.2f tok/s agg (%.2f tok/s per user, %.1f ms/step)\n",
               B, B, B * n_steps, ms, agg_tps, user_tps, ms / (double)n_steps);
        if (show_prof) {
            char lbl[32];
            snprintf(lbl, sizeof(lbl), "C%u-B%u", B, B);
            print_profile(lbl, &bp);
        }
    }

    /* 7) R3-3 Batched Multi-Slot MTP Greedy Parity & Throughput (when --mtp loaded). */
    if (chonk_model_has_mtp(m)) {
        printf("\n=== R3-3 Batched Multi-Slot MTP Parity & Throughput ===\n");
        const uint32_t N_CHECK = 24u;
        int32_t ref_seq[4][32];
        float *mtp_lg = (float *)malloc((size_t)CHONK_MTP_BATCH_MAX_T * V * sizeof(float));
        if (!mtp_lg) { free(solo_logits); free(bat_logits); free(rev_logits); free(prompt_ids); return 1; }

        /* 7a) Generate exact base greedy reference for 4 slots (24 tokens each). */
        chonk_model_reset_state(m);
        uint32_t sids4[4] = { 0u, 1u, 2u, 3u };
        int32_t cur4[4];
        for (uint32_t b = 0; b < 4u; b++) {
            if (chonk_model_slot_forward_prefill(m, b, prompt_ids, lens[b], true,
                                                 bat_logits + (size_t)b * V, NULL) != 0)
                { free(mtp_lg); return 1; }
            cur4[b] = argmax_f32(bat_logits + (size_t)b * V, V);
            ref_seq[b][0] = cur4[b];
        }
        for (uint32_t step = 1u; step < N_CHECK; step++) {
            if (chonk_model_decode_batch(m, sids4, cur4, 4u, bat_logits, NULL) != 0)
                { free(mtp_lg); return 1; }
            for (uint32_t b = 0; b < 4u; b++) {
                cur4[b] = argmax_f32(bat_logits + (size_t)b * V, V);
                ref_seq[b][step] = cur4[b];
            }
        }

        /* 7b) Run batched MTP configs: (B=2, K=1/1), (B=2, K=2/2), (B=2 main+util K=2/0), (B=4, K=1/1/1/1) */
        const struct { const char *name; uint32_t B; uint32_t k[4]; } cfgs[] = {
            { "B=2 main+util (2,0)", 2u, { 2u, 0u, 0u, 0u } },
            { "B=2 K=1 (1,1)",       2u, { 1u, 1u, 0u, 0u } },
            { "B=2 K=2 (2,2)",       2u, { 2u, 2u, 0u, 0u } },
            { "B=4 K=1 (1,1,1,1)",   4u, { 1u, 1u, 1u, 1u } },
        };
        for (size_t ci = 0; ci < sizeof(cfgs) / sizeof(cfgs[0]); ci++) {
            uint32_t B = cfgs[ci].B;
            chonk_model_reset_state(m);
            uint32_t sids[4];
            int32_t  id_last[4];
            int32_t  got_seq[4][64];
            uint32_t got_n[4] = {0};
            uint8_t  sync_m[4] = {0};
            for (uint32_t b = 0; b < B; b++) {
                sids[b] = b;
                sync_m[b] = (cfgs[ci].k[b] > 0u) ? 1u : 0u;
                if (sync_m[b]) {
                    if (chonk_model_slot_mtp_prefill(m, b, prompt_ids, lens[b],
                                                     mtp_lg + (size_t)b * V, NULL) != 0)
                        { free(mtp_lg); return 1; }
                } else {
                    if (chonk_model_slot_forward_prefill(m, b, prompt_ids, lens[b], true,
                                                         mtp_lg + (size_t)b * V, NULL) != 0)
                        { free(mtp_lg); return 1; }
                }
                id_last[b] = argmax_f32(mtp_lg + (size_t)b * V, V);
                got_seq[b][got_n[b]++] = id_last[b];
            }

            uint32_t tot_draft = 0, tot_acc = 0, tot_toks = 0, rounds = 0;
            double t0 = now_ms();
            for (;;) {
                bool all_done = true;
                uint32_t k_req[4] = {0};
                float temps[4] = {0};
                uint64_t rngs[4] = { 42, 43, 44, 45 };
                for (uint32_t b = 0; b < B; b++) {
                    if (got_n[b] < N_CHECK) all_done = false;
                    uint32_t rem = (got_n[b] < N_CHECK) ? (N_CHECK - got_n[b]) : 0u;
                    k_req[b] = (rem > 1u) ? (cfgs[ci].k[b] < rem - 1u ? cfgs[ci].k[b] : rem - 1u) : 0u;
                }
                if (all_done) break;
                int32_t  drafts[4 * CHONK_MTP_MAX_K];
                uint32_t nd[4] = {0}, poff[4] = {0}, roff[4] = {0}, n_acc[4] = {0};
                uint8_t  step0[4] = {0};
                if (chonk_model_mtp_draft_batch(m, sids, id_last, k_req, temps, 0.0f, rngs, B,
                                                drafts, nd, step0, NULL, poff, NULL) != 0)
                    { free(mtp_lg); return 1; }
                if (chonk_model_mtp_verify_batch(m, sids, id_last, drafts, nd, B,
                                                 mtp_lg, roff, NULL) != 0)
                    { free(mtp_lg); return 1; }
                int32_t bonus[4] = {0};
                for (uint32_t b = 0; b < B; b++) {
                    uint32_t acc_b = 0;
                    for (uint32_t j = 0; j < nd[b]; j++) {
                        int32_t tgt = argmax_f32(mtp_lg + (size_t)(roff[b] + j) * V, V);
                        if (tgt == drafts[(size_t)b * CHONK_MTP_MAX_K + j]) acc_b++;
                        else { bonus[b] = tgt; break; }
                    }
                    if (acc_b == nd[b]) {
                        bonus[b] = argmax_f32(mtp_lg + (size_t)(roff[b] + nd[b]) * V, V);
                    }
                    n_acc[b] = acc_b;
                    tot_draft += nd[b];
                    tot_acc   += acc_b;
                }
                if (chonk_model_mtp_commit_batch(m, sids, id_last, drafts, n_acc, step0, sync_m, B, NULL) != 0)
                    { free(mtp_lg); return 1; }
                for (uint32_t b = 0; b < B; b++) {
                    for (uint32_t j = 0; j < n_acc[b]; j++) {
                        int32_t tk = drafts[(size_t)b * CHONK_MTP_MAX_K + j];
                        if (got_n[b] < N_CHECK) got_seq[b][got_n[b]++] = tk;
                        tot_toks++;
                    }
                    if (got_n[b] < N_CHECK) got_seq[b][got_n[b]++] = bonus[b];
                    id_last[b] = bonus[b];
                    tot_toks++;
                }
                rounds++;
            }
            double ms = now_ms() - t0;
            uint32_t match = 0, total_chk = B * N_CHECK;
            for (uint32_t b = 0; b < B; b++) {
                for (uint32_t j = 0; j < N_CHECK; j++) {
                    if (got_seq[b][j] == ref_seq[b][j]) match++;
                }
            }
            double agg_tps = (double)tot_toks / (ms / 1000.0);
            double acc_pct = tot_draft ? (100.0 * (double)tot_acc / (double)tot_draft) : 0.0;
            printf("  [%-20s] parity=%u/%u %s | %u tok in %.1f ms (%u rnds, acc=%.1f%%) => %.2f tok/s agg (%.2f/user)\n",
                   cfgs[ci].name, match, total_chk, match == total_chk ? "EXACT" : "DIFF",
                   tot_toks, ms, rounds, acc_pct, agg_tps, agg_tps / (double)B);
            if (match != total_chk) pass = 0;
        }
        free(mtp_lg);
    }

    printf("=== MULTI-SESSION BATCH VERIFICATION: %s ===\n", pass ? "PASSED" : "FAILED");
    free(solo_logits); free(bat_logits); free(rev_logits); free(prompt_ids);
    return pass ? 0 : 1;
}

/* ------------------------------------------------------------------ */
/* Main                                                                */
/* ------------------------------------------------------------------ */

static void usage(const char *prog) {
    fprintf(stderr,
            "Usage: %s --model <gguf> [options]\n"
            "  --mirror <gguf>             Optional 2nd SSD mirror shard-1 path\n"
            "  --mtp <gguf>                Optional native MTP Layer 40 GGUF path\n"
            "  --mtp-k <1..4>              MTP draft length K (default: 2)\n"
            "  --mtp-p-min <F>             MTP early-stop min prob (default: 0.4)\n"
            "  --n-slots <N>               Number of KV/GDP slots (default: 1, max: 8)\n"
            "  --desk-mib <N>              Expert desk pool MiB (default: 32768)\n"
            "  --max-seq <N>               Max sequence length (default: 409600)\n"
            "  --max-batch <N>             Max batch tokens (default: 512)\n"
            "  --verify-tokenizer <dir>    Verify Tekken v15 probes (Tier 1)\n"
            "  --verify-goldens <dir>      Verify full-model goldens (Tier 2)\n"
            "  --verify-mtp <dir>          Verify MTP greedy parity + K=1..4 sweep\n"
            "  --verify-batch <dir>        Verify Tier-A B=4 memcmp==0 + C1..C4 bench\n"
            "  --prompt <text>             Run prompt generation\n"
            "  --prompt-file <path>        Read prompt text from file (supports >4K tokens)\n"
            "  -n <N>                      Tokens to generate (default: 64)\n"
            "  --temp <F>                  Sampling temp (default: 0.0 greedy)\n"
            "  --seed <U>                  RNG seed (default: 42)\n"
            "  --profile                   Print per-stage GPU/IO timings\n",
            prog);
}

int main(int argc, char **argv) {
    chonk_model_cfg_t cfg = {0};
    cfg.verbose = true;
    const char *verify_tok_dir = NULL;
    const char *verify_gold_dir = NULL;
    const char *verify_mtp_dir = NULL;
    const char *verify_batch_dir = NULL;
    const char *prompt = NULL;
    const char *prompt_file = NULL;
    char *prompt_buf = NULL;
    uint32_t n_gen = 64;
    uint32_t mtp_k = 2;
    float mtp_p_min = 0.4f;
    float temp = 0.0f;
    uint64_t seed = 42;
    bool profile = false;

#define REQUIRE_VAL(flag_name)                                                  \
    do {                                                                        \
        if (i + 1 >= argc) {                                                    \
            fprintf(stderr, "chonky-cli: missing value for '%s'\n", flag_name); \
            return 2;                                                           \
        }                                                                       \
    } while (0)

    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) { usage(argv[0]); return 0; }
        else if (strcmp(arg, "--model") == 0) { REQUIRE_VAL(arg); cfg.model_path = argv[++i]; }
        else if (strcmp(arg, "--mirror") == 0) { REQUIRE_VAL(arg); cfg.mirror_path = argv[++i]; }
        else if (strcmp(arg, "--mtp") == 0) { REQUIRE_VAL(arg); cfg.mtp_path = argv[++i]; }
        else if (strcmp(arg, "--mtp-k") == 0) { REQUIRE_VAL(arg); mtp_k = (uint32_t)atoi(argv[++i]); }
        else if (strcmp(arg, "--mtp-p-min") == 0) { REQUIRE_VAL(arg); mtp_p_min = (float)atof(argv[++i]); }
        else if (strcmp(arg, "--n-slots") == 0) { REQUIRE_VAL(arg); cfg.n_slots = (uint32_t)atoi(argv[++i]); }
        else if (strcmp(arg, "--desk-mib") == 0) { REQUIRE_VAL(arg); cfg.desk_mib = (uint32_t)atoi(argv[++i]); }
        else if (strcmp(arg, "--max-seq") == 0) { REQUIRE_VAL(arg); cfg.max_seq_len = (uint32_t)atoi(argv[++i]); }
        else if (strcmp(arg, "--max-batch") == 0) { REQUIRE_VAL(arg); cfg.max_batch_tokens = (uint32_t)atoi(argv[++i]); }
        else if (strcmp(arg, "--verify-tokenizer") == 0) { REQUIRE_VAL(arg); verify_tok_dir = argv[++i]; }
        else if (strcmp(arg, "--verify-goldens") == 0) { REQUIRE_VAL(arg); verify_gold_dir = argv[++i]; }
        else if (strcmp(arg, "--verify-mtp") == 0) { REQUIRE_VAL(arg); verify_mtp_dir = argv[++i]; }
        else if (strcmp(arg, "--verify-batch") == 0) { REQUIRE_VAL(arg); verify_batch_dir = argv[++i]; }
        else if (strcmp(arg, "--prompt") == 0) { REQUIRE_VAL(arg); prompt = argv[++i]; }
        else if (strcmp(arg, "--prompt-file") == 0) { REQUIRE_VAL(arg); prompt_file = argv[++i]; }
        else if (strcmp(arg, "-n") == 0) { REQUIRE_VAL(arg); n_gen = (uint32_t)atoi(argv[++i]); }
        else if (strcmp(arg, "--temp") == 0) { REQUIRE_VAL(arg); temp = (float)atof(argv[++i]); }
        else if (strcmp(arg, "--seed") == 0) { REQUIRE_VAL(arg); seed = (uint64_t)strtoull(argv[++i], NULL, 10); }
        else if (strcmp(arg, "--profile") == 0) profile = true;
        else { fprintf(stderr, "chonky-cli: unknown arg '%s'\n", arg); usage(argv[0]); return 2; }
    }
#undef REQUIRE_VAL
    (void)mtp_k; (void)mtp_p_min;

    if (!cfg.model_path) {
        usage(argv[0]);
        return 2;
    }

    if (verify_tok_dir) {
        return verify_tokenizer(cfg.model_path, verify_tok_dir);
    }

    chonk_model_t *m = chonk_model_load(&cfg);
    if (!m) return 1;

    int rc = 0;
    if (verify_gold_dir) {
        rc = verify_goldens(m, verify_gold_dir, profile);
    } else if (verify_mtp_dir) {
        rc = verify_mtp(m, verify_mtp_dir, n_gen, mtp_p_min);
    } else if (verify_batch_dir) {
        rc = verify_batch(m, verify_batch_dir, n_gen, profile);
    } else if (prompt || prompt_file) {
        if (prompt_file) {
            FILE *pf = fopen(prompt_file, "rb");
            if (!pf) { fprintf(stderr, "cannot open prompt file: %s\n", prompt_file); chonk_model_free(m); return 1; }
            fseek(pf, 0, SEEK_END);
            long fsz = ftell(pf);
            fseek(pf, 0, SEEK_SET);
            if (fsz < 0) { fclose(pf); chonk_model_free(m); return 1; }
            prompt_buf = (char *)malloc((size_t)fsz + 1u);
            if (!prompt_buf) { fclose(pf); chonk_model_free(m); return 1; }
            size_t nr = fread(prompt_buf, 1, (size_t)fsz, pf);
            prompt_buf[nr] = '\0';
            fclose(pf);
            prompt = prompt_buf;
        }
        chonk_tokenizer_t *tok = chonk_tok_load_gguf(cfg.model_path);
        if (!tok) { free(prompt_buf); chonk_model_free(m); return 1; }
        const size_t max_ptoks = 131072u;
        int32_t *ptoks = (int32_t *)malloc(max_ptoks * sizeof(int32_t));
        size_t n_ptoks = 0;
        if (!ptoks || chonk_tok_encode(tok, prompt, strlen(prompt), true, false,
                                       ptoks, max_ptoks, &n_ptoks) != 0) {
            fprintf(stderr, "tokenize failed\n");
            free(ptoks);
            free(prompt_buf);
            chonk_tok_destroy(tok);
            chonk_model_free(m);
            return 1;
        }
        const uint32_t V = chonk_model_hparams(m)->vocab_size;
        const bool use_mtp = chonk_model_has_mtp(m) && mtp_k > 0;
        float *logits = (float *)malloc((size_t)(use_mtp ? (CHONK_MTP_MAX_K + 1u) : 1u) * V * sizeof(float));
        float *draft_probs = (use_mtp && temp > 0.0f)
                                 ? (float *)malloc((size_t)CHONK_MTP_MAX_K * V * sizeof(float))
                                 : NULL;
        float *tgt_probs   = (use_mtp && temp > 0.0f)
                                 ? (float *)malloc((size_t)V * sizeof(float))
                                 : NULL;
        chonk_sampler_params_t sp = chonk_sampler_params_default();
        sp.temp = temp;
        sp.seed = seed;
        chonk_rng_t rng = chonk_rng_init(seed);
        uint64_t mtp_rng = seed ^ 0xA5A5A5A55A5A5A5AULL;

        chonk_model_profile_t pp = {0}, dp = {0};
        double t0 = now_ms();
        rc = use_mtp
                 ? chonk_model_forward_mtp_prefill(m, ptoks, (uint32_t)n_ptoks, logits, &pp)
                 : chonk_model_forward(m, ptoks, (uint32_t)n_ptoks, logits, NULL, NULL, &pp);
        double t_pf = now_ms() - t0;

        chonk_utf8_carry_t carry = {0};
        int32_t hist[64];
        int32_t n_hist = 0;
        uint32_t emitted = 0;
        double dec0 = now_ms();
        if (!use_mtp) {
            for (uint32_t i = 0; i < n_gen && rc == 0; i++) {
                int32_t id = chonk_sampler_sample(logits, (int32_t)V, &sp, hist, n_hist, NULL, &rng);
                if (id == chonk_tok_eos_id(tok)) break;
                emitted++;
                uint8_t raw[256];
                size_t rlen = 0;
                if (chonk_tok_decode_piece(tok, id, false, raw, sizeof(raw), &rlen) == 0 && rlen > 0) {
                    char out[512];
                    size_t olen = chonk_tok_utf8_stream_push(&carry, raw, rlen, out, sizeof(out));
                    if (olen > 0) { fwrite(out, 1, olen, stdout); fflush(stdout); }
                }
                if (n_hist < 64) hist[n_hist++] = id;
                else { memmove(hist, hist + 1, 63 * sizeof(int32_t)); hist[63] = id; }
                if (i + 1 < n_gen) {
                    rc = chonk_model_forward(m, &id, 1, logits, NULL, NULL, &dp);
                }
            }
        } else if (rc == 0) {
            int32_t id_last = chonk_sampler_sample(logits, (int32_t)V, &sp, hist, n_hist, NULL, &rng);
            while (emitted < n_gen && rc == 0) {
                if (id_last == chonk_tok_eos_id(tok)) break;
                uint8_t raw[256]; size_t rlen = 0;
                if (chonk_tok_decode_piece(tok, id_last, false, raw, sizeof(raw), &rlen) == 0 && rlen > 0) {
                    char out[512];
                    size_t olen = chonk_tok_utf8_stream_push(&carry, raw, rlen, out, sizeof(out));
                    if (olen > 0) { fwrite(out, 1, olen, stdout); fflush(stdout); }
                }
                if (n_hist < 64) hist[n_hist++] = id_last;
                else { memmove(hist, hist + 1, 63 * sizeof(int32_t)); hist[63] = id_last; }
                emitted++;
                if (emitted >= n_gen) break;

                uint32_t rem = n_gen - emitted;
                uint32_t k_req = mtp_k > CHONK_MTP_MAX_K ? CHONK_MTP_MAX_K : mtp_k;
                if (k_req >= rem) k_req = rem - 1u;
                int32_t draft[CHONK_MTP_MAX_K];
                int nd = 0;
                if (k_req > 0) {
                    nd = chonk_model_mtp_draft(m, id_last, k_req, temp, mtp_p_min,
                                               &mtp_rng, draft, draft_probs, &dp);
                    if (nd < 0) { rc = -1; break; }
                }
                if (chonk_model_mtp_verify(m, id_last, draft, (uint32_t)nd, logits, &dp) != 0) {
                    rc = -1; break;
                }
                uint32_t n_acc = 0;
                int32_t bonus = 0;
                for (int j = 0; j < nd; j++) {
                    if (temp <= 0.0f) {
                        int32_t tgt = argmax_f32(logits + (size_t)j * V, V);
                        if (tgt == draft[j]) { n_acc++; }
                        else { bonus = tgt; break; }
                    } else {
                        chonk_sampler_probs(logits + (size_t)j * V, (int32_t)V, &sp,
                                            hist, n_hist, NULL, tgt_probs);
                        int32_t corr = 0;
                        int acc = chonk_sampler_spec_verify(tgt_probs,
                                                            draft_probs + (size_t)j * V,
                                                            (int32_t)V, draft[j], &rng, &corr);
                        if (acc == 1) { n_acc++; }
                        else { bonus = corr; break; }
                    }
                }
                if ((int)n_acc == nd) {
                    bonus = chonk_sampler_sample(logits + (size_t)nd * V, (int32_t)V,
                                                 &sp, hist, n_hist, NULL, &rng);
                }
                if (chonk_model_mtp_commit(m, n_acc, draft, &dp) != 0) { rc = -1; break; }
                bool hit_eos = false;
                for (uint32_t j = 0; j < n_acc && emitted < n_gen; j++) {
                    if (draft[j] == chonk_tok_eos_id(tok)) { hit_eos = true; break; }
                    rlen = 0;
                    if (chonk_tok_decode_piece(tok, draft[j], false, raw, sizeof(raw), &rlen) == 0 && rlen > 0) {
                        char out[512];
                        size_t olen = chonk_tok_utf8_stream_push(&carry, raw, rlen, out, sizeof(out));
                        if (olen > 0) { fwrite(out, 1, olen, stdout); fflush(stdout); }
                    }
                    if (n_hist < 64) hist[n_hist++] = draft[j];
                    else { memmove(hist, hist + 1, 63 * sizeof(int32_t)); hist[63] = draft[j]; }
                    emitted++;
                }
                if (hit_eos) break;
                id_last = bonus;
            }
        }
        double t_dec = now_ms() - dec0;
        char tail[16];
        size_t tlen = chonk_tok_utf8_stream_flush(&carry, tail, sizeof(tail));
        if (tlen > 0) fwrite(tail, 1, tlen, stdout);
        printf("\n");
        if (profile) {
            printf("[timing] prefill %zu tok in %.1f ms (%.2f tok/s) | decode %u tok in %.1f ms (%.2f tok/s)%s\n",
                   n_ptoks, t_pf, t_pf > 0 ? (double)n_ptoks / (t_pf / 1000.0) : 0.0,
                   emitted, t_dec, t_dec > 0 ? (double)emitted / (t_dec / 1000.0) : 0.0,
                   use_mtp ? " [MTP]" : "");
            print_profile("prefill", &pp);
            print_profile("decode", &dp);
        }
        free(ptoks);
        free(prompt_buf);
        free(logits);
        free(draft_probs);
        free(tgt_probs);
        chonk_tok_destroy(tok);
    }

    chonk_model_free(m);
    return rc;
}
