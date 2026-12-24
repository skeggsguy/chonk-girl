/*
 * chonk_model.c — NemoChonk-Nano 40-layer exact unfused forward pass (Step 2).
 *
 * Uses chonk_gguf (header-only multi-split parse), chonk_metal (Metal 4
 * runtime, permanent residency set), chonk_ops (all 20 exact kernels), and
 * chonk_desk (global pure-LRU MXFP4 routed-expert desk, 1-2x F_NOCACHE SSD).
 */

#define _DARWIN_C_SOURCE

#include "chonk_model.h"
#include "chonk_kv_pool.h"
#include "chonk_metal.h"
#include "chonk_ops.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>

#define CHONK_MAX_LAYERS     64
#define CHONK_MAX_STAFF_BUFS 8
#define CHONK_STAFF_CHUNK_MAX ((size_t)3584u * 1024u * 1024u) /* 3.5 GiB */
#define CHONK_ALIGN_UP(x, a)  (((size_t)(x) + ((size_t)(a) - 1u)) & ~((size_t)(a) - 1u))

/* Reference to one dense staff weight residing inside staff_bufs[buf_idx]. */
typedef struct {
    chonk_metal_buf_arg_t arg;
    uint32_t              type; /* CHONK_TYPE_F32 or CHONK_TYPE_Q8_0 */
    uint64_t              nbytes;
} chonk_weight_t;

typedef struct {
    bool is_recr; /* true = GDP, false = Sparse MQA */
    bool has_ffn;
    bool is_moe;
    int  recr_idx; /* 0..31 if is_recr else -1 */
    int  mqa_idx;  /* 0..7 if !is_recr else -1 */

    chonk_weight_t attn_norm;
    chonk_weight_t hc_attn_read;
    chonk_weight_t hc_attn_write;
    chonk_weight_t hc_attn_mix;

    /* Common Q/K/V/O */
    chonk_weight_t wq;
    chonk_weight_t wk;
    chonk_weight_t wv;
    chonk_weight_t wo;

    /* GDP-only */
    chonk_weight_t wg;
    chonk_weight_t ssm_conv1d;
    chonk_weight_t ssm_alpha;
    chonk_weight_t ssm_beta;
    chonk_weight_t ssm_a;
    chonk_weight_t ssm_dt_b;
    chonk_weight_t ssm_norm;

    /* MQA-only */
    chonk_weight_t idx_q_norm;
    chonk_weight_t idx_q_norm_b;
    chonk_weight_t idx_k_norm;
    chonk_weight_t idx_k_norm_b;
    chonk_weight_t idx_attn_q_b;
    chonk_weight_t idx_attn_k;
    chonk_weight_t idx_proj;

    /* FFN / MoE common */
    chonk_weight_t ffn_norm;
    chonk_weight_t hc_ffn_read;
    chonk_weight_t hc_ffn_write;
    chonk_weight_t hc_ffn_mix;

    /* Dense FFN */
    chonk_weight_t ffn_up;
    chonk_weight_t ffn_down;

    /* Shortcut Latent MoE */
    chonk_weight_t hc_moe_read;
    chonk_weight_t ffn_pre_exp_norm;
    chonk_weight_t ffn_gate_inp;
    chonk_weight_t exp_probs_b;
    chonk_weight_t ffn_latent_down;
    chonk_weight_t ffn_latent_up;
    chonk_weight_t ffn_routed_norm;
    chonk_weight_t ffn_up_shexp;
    chonk_weight_t ffn_down_shexp;
} chonk_layer_w_t;

typedef struct {
    chonk_metal_buf_arg_t tok_ids;
    chonk_metal_buf_arg_t embd;
    chonk_metal_buf_arg_t streams;
    chonk_metal_buf_arg_t cur;
    chonk_metal_buf_arg_t routed_in;
    chonk_metal_buf_arg_t attn_out;
    chonk_metal_buf_arg_t ffn_out;

    chonk_metal_buf_arg_t q_buf;
    chonk_metal_buf_arg_t k_buf;
    chonk_metal_buf_arg_t v_buf;
    chonk_metal_buf_arg_t gate_buf;
    chonk_metal_buf_arg_t alpha_buf;
    chonk_metal_buf_arg_t beta_buf;
    chonk_metal_buf_arg_t mixed_buf;
    chonk_metal_buf_arg_t gdp_out;
    chonk_metal_buf_arg_t mqa_out;

    chonk_metal_buf_arg_t idx_k0;
    chonk_metal_buf_arg_t idx_k;
    chonk_metal_buf_arg_t idx_q_ln;
    chonk_metal_buf_arg_t idx_q;
    chonk_metal_buf_arg_t idx_w;
    chonk_metal_buf_arg_t idx_scores;
    chonk_metal_buf_arg_t idx_topk;

    chonk_metal_buf_arg_t dense_mid;
    chonk_metal_buf_arg_t router_logits;
    chonk_metal_buf_arg_t topk_ids;
    chonk_metal_buf_arg_t topk_w;
    chonk_metal_buf_arg_t x_lat;
    chonk_metal_buf_arg_t lat_out;
    chonk_metal_buf_arg_t moe_mid;
    chonk_metal_buf_arg_t pair_lat;
    chonk_metal_buf_arg_t sh_mid;
    chonk_metal_buf_arg_t sh_out;
    chonk_metal_buf_arg_t routed_out;
    chonk_metal_buf_arg_t exp_offsets;
    chonk_metal_buf_arg_t exp_offsets_hit;
    chonk_metal_buf_arg_t exp_offsets_miss;
    chonk_metal_buf_arg_t grp_exp;
    chonk_metal_buf_arg_t grp_start;
    chonk_metal_buf_arg_t grp_count;
    chonk_metal_buf_arg_t grp_pairs;

    chonk_metal_buf_arg_t result_norm;
    chonk_metal_buf_arg_t logits_out;
} chonk_scratch_t;

#define CHONK_IDX_SCORES_CAP_FLOATS (4u * 1024u * 1024u) /* 16 MiB fixed cap */

struct chonk_model {
    chonk_hparams_t    hp;
    chonk_metal_ctx   *metal;
    chonk_ops_ctx     *ops;

    uint32_t max_seq_len;
    uint32_t max_batch_tokens;
    uint32_t seq_pos;
    uint32_t n_recr_layers;
    uint32_t n_mqa_layers;
    uint32_t n_moe_layers;
    uint32_t up_bytes;
    uint32_t down_bytes;
    size_t   slot_stride;

    /* Dense staff GPU buffers (<= 3.5 GiB chunks). */
    chonk_metal_buffer *staff_bufs[CHONK_MAX_STAFF_BUFS];
    uint32_t            n_staff_bufs;
    uint64_t            staff_bytes;

    chonk_weight_t  token_embd;
    chonk_weight_t  output_weight;
    chonk_weight_t  output_norm;
    chonk_weight_t  hc_head_read;
    chonk_layer_w_t layers[CHONK_MAX_LAYERS];

    /* Expert desk pool (mmap + nocopy MTLBuffer). */
    void               *desk_mmap;
    size_t              desk_bytes;
    uint32_t            desk_max_slots;
    chonk_metal_buffer *desk_buf;
    chonk_desk_t       *desk;
    int                 drive_fds[2][CHONK_DESK_MAX_SPLITS];
    uint32_t            n_splits;
    bool                shutting_down;

    /* Lazy-slab paged Q8_0 KV pool + GDP recurrent state. */
    chonk_kv_pool_t      *kv_pool;
    chonk_metal_buffer   *kv_slabs[CHONK_KV_MAX_SLABS];
    chonk_metal_buffer   *kv_slab_ptrs_buf;  /* uint64_t[32] GPU addresses */
    chonk_metal_buffer   *kv_page_table_buf; /* uint32_t[max_pages]        */
    uint32_t              kv_max_pages;
    uint32_t              seq_pages_alloc;
    uint64_t              kv_slab_bytes;
    uint64_t              kv_layer_stride;
    uint64_t              kv_k_bytes_per_layer;
    uint64_t              kv_v_bytes_per_layer;

    chonk_metal_buffer   *gdp_state_buf;
    size_t                gdp_state_bytes;
    chonk_metal_buf_arg_t gdp_conv[CHONK_MAX_LAYERS];
    chonk_metal_buf_arg_t gdp_state[CHONK_MAX_LAYERS];

    /* Aliased scratch buffer (< 300 MiB @ ubatch=1024). */
    chonk_metal_buffer *scratch_buf;
    size_t              scratch_bytes;
    chonk_scratch_t     sc;
};

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint64_t host_mem_bytes(void) {
    uint64_t mem = 0;
    size_t sz = sizeof(mem);
    if (sysctlbyname("hw.memsize", &mem, &sz, NULL, 0) != 0) {
        return (uint64_t)64u * 1024u * 1024u * 1024u;
    }
    return mem;
}

static int pread_full_fd(int fd, void *buf, size_t n, uint64_t off) {
    size_t done = 0;
    while (done < n) {
        ssize_t r = pread(fd, (char *)buf + done, n - done, (off_t)(off + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (r == 0) return -1;
        done += (size_t)r;
    }
    return 0;
}

static bool is_routed_expert_tensor(const char *name) {
    size_t len = strlen(name);
    const char *s1 = ".ffn_up_exps.weight";
    const char *s2 = ".ffn_down_exps.weight";
    size_t l1 = strlen(s1), l2 = strlen(s2);
    if (len >= l1 && strcmp(name + len - l1, s1) == 0) return true;
    if (len >= l2 && strcmp(name + len - l2, s2) == 0) return true;
    return false;
}

static bool linear_auto(chonk_ops_ctx *ops, chonk_metal_cmd *cmd,
                        chonk_metal_buf_arg_t x, const chonk_weight_t *w,
                        chonk_metal_buf_arg_t y,
                        uint32_t T, uint32_t N, uint32_t K) {
    if (w->type == CHONK_TYPE_Q8_0) {
        return chonk_ops_linear_q8_0(ops, cmd, x, w->arg, y, T, N, K);
    }
    if (w->type == CHONK_TYPE_F32) {
        return chonk_ops_linear_f32(ops, cmd, x, w->arg, y, T, N, K);
    }
    fprintf(stderr, "chonk_model: unsupported linear weight type %u\n", w->type);
    return false;
}

static void *arg_host_ptr(chonk_metal_buf_arg_t a) {
    return (uint8_t *)chonk_buf_ptr(a.buf) + a.offset;
}

/* ------------------------------------------------------------------ */
/* Weight directory binding                                            */
/* ------------------------------------------------------------------ */

typedef struct {
    const chonk_tensor_t *t;
    chonk_weight_t       *dst;
    uint32_t              buf_idx;
    size_t                buf_off;
} staff_plan_entry_t;

typedef struct {
    staff_plan_entry_t *entries;
    size_t              count;
    size_t              cap;
    size_t              chunk_sizes[CHONK_MAX_STAFF_BUFS];
    uint32_t            n_chunks;
    bool                failed;
} staff_planner_t;

static void plan_add(staff_planner_t *p, const chonk_gguf_t *g,
                     const char *name, chonk_weight_t *dst) {
    if (p->failed) return;
    const chonk_tensor_t *t = chonk_gguf_find_tensor(g, name);
    if (!t) {
        fprintf(stderr, "chonk_model: missing required tensor '%s'\n", name);
        p->failed = true;
        return;
    }
    if (t->type != CHONK_TYPE_F32 && t->type != CHONK_TYPE_Q8_0) {
        fprintf(stderr, "chonk_model: tensor '%s' has unexpected type %u\n",
                name, t->type);
        p->failed = true;
        return;
    }
    if (p->count == p->cap) {
        size_t ncap = p->cap ? p->cap * 2 : 256;
        staff_plan_entry_t *ne = (staff_plan_entry_t *)realloc(
            p->entries, ncap * sizeof(*ne));
        if (!ne) {
            p->failed = true;
            return;
        }
        p->entries = ne;
        p->cap = ncap;
    }
    if (p->n_chunks == 0) p->n_chunks = 1;
    uint32_t ci = p->n_chunks - 1;
    size_t aligned = CHONK_ALIGN_UP(p->chunk_sizes[ci], 256u);
    if (aligned > 0 && aligned + (size_t)t->nbytes > CHONK_STAFF_CHUNK_MAX) {
        if (p->n_chunks >= CHONK_MAX_STAFF_BUFS) {
            fprintf(stderr, "chonk_model: exceeded max staff buffer chunks\n");
            p->failed = true;
            return;
        }
        ci = p->n_chunks++;
        p->chunk_sizes[ci] = 0;
        aligned = 0;
    }
    p->entries[p->count].t = t;
    p->entries[p->count].dst = dst;
    p->entries[p->count].buf_idx = ci;
    p->entries[p->count].buf_off = aligned;
    p->count++;
    p->chunk_sizes[ci] = aligned + (size_t)t->nbytes;
}

static void plan_add_blk(staff_planner_t *p, const chonk_gguf_t *g,
                         uint32_t il, const char *suffix, chonk_weight_t *dst) {
    char name[128];
    snprintf(name, sizeof(name), "blk.%u.%s", il, suffix);
    plan_add(p, g, name, dst);
}

/* ------------------------------------------------------------------ */
/* Scratch & KV/State layout                                           */
/* ------------------------------------------------------------------ */

static chonk_metal_buf_arg_t bump_alloc(chonk_metal_buffer *buf, size_t *cursor,
                                        size_t bytes) {
    size_t off = CHONK_ALIGN_UP(*cursor, 256u);
    *cursor = off + bytes;
    chonk_metal_buf_arg_t a = { buf, off };
    return a;
}

static void kv_update_desk_lending(chonk_model_t *m) {
    if (!m || !m->desk || m->shutting_down || m->slot_stride == 0) return;
    uint32_t n_slabs = m->kv_pool ? chonk_kv_pool_n_slabs(m->kv_pool) : 0u;
    uint64_t kv_live = (uint64_t)n_slabs * m->kv_slab_bytes;
    uint64_t total_mem = host_mem_bytes();
    uint64_t reserve = (uint64_t)18u * 1024u * 1024u * 1024u;
    uint64_t fixed = m->staff_bytes + m->gdp_state_bytes + m->scratch_bytes + kv_live;
    uint64_t avail = (total_mem > reserve + fixed) ? (total_mem - reserve - fixed) : 0u;
    uint32_t active = (uint32_t)(avail / m->slot_stride);
    if (active < m->hp.n_expert) active = m->hp.n_expert;
    if (active > m->desk_max_slots) active = m->desk_max_slots;
    (void)chonk_desk_set_active_slots(m->desk, active);
}

static int kv_slab_alloc_cb(uint32_t slab_idx, void *ctx) {
    chonk_model_t *m = (chonk_model_t *)ctx;
    if (!m || slab_idx >= CHONK_KV_MAX_SLABS || m->kv_slabs[slab_idx] != NULL) {
        return CHONK_KV_EINVAL;
    }
    /* Shrink desk FIRST if needed so peak wired stays <= total_mem - 18 GiB. */
    uint32_t cur_slabs = m->kv_pool ? chonk_kv_pool_n_slabs(m->kv_pool) : 0u;
    uint64_t next_kv = (uint64_t)(cur_slabs + 1u) * m->kv_slab_bytes;
    uint64_t total_mem = host_mem_bytes();
    uint64_t reserve = (uint64_t)18u * 1024u * 1024u * 1024u;
    uint64_t fixed = m->staff_bytes + m->gdp_state_bytes + m->scratch_bytes + next_kv;
    if (m->desk && m->slot_stride > 0) {
        uint64_t avail = (total_mem > reserve + fixed) ? (total_mem - reserve - fixed) : 0u;
        uint32_t active = (uint32_t)(avail / m->slot_stride);
        if (active < m->hp.n_expert) active = m->hp.n_expert;
        if (active > m->desk_max_slots) active = m->desk_max_slots;
        (void)chonk_desk_set_active_slots(m->desk, active);
    }

    chonk_metal_buffer *buf = chonk_buf_new(m->metal, (size_t)m->kv_slab_bytes);
    if (!buf) return CHONK_KV_ENOMEM;
    if (!chonk_metal_residency_add(m->metal, buf) ||
        !chonk_metal_residency_commit(m->metal)) {
        chonk_buf_free(buf);
        return CHONK_KV_ENOMEM;
    }
    m->kv_slabs[slab_idx] = buf;
    uint64_t *ptrs = (uint64_t *)chonk_buf_ptr(m->kv_slab_ptrs_buf);
    ptrs[slab_idx] = chonk_buf_gpu_addr(buf);
    return CHONK_KV_OK;
}

static void kv_slab_free_cb(uint32_t slab_idx, void *ctx) {
    chonk_model_t *m = (chonk_model_t *)ctx;
    if (!m || slab_idx >= CHONK_KV_MAX_SLABS) return;
    if (m->kv_slab_ptrs_buf) {
        uint64_t *ptrs = (uint64_t *)chonk_buf_ptr(m->kv_slab_ptrs_buf);
        ptrs[slab_idx] = 0;
    }
    if (m->kv_slabs[slab_idx]) {
        chonk_buf_free(m->kv_slabs[slab_idx]); /* remove -> commit -> free */
        m->kv_slabs[slab_idx] = NULL;
    }
    kv_update_desk_lending(m);
}

static int alloc_kv_and_state(chonk_model_t *m) {
    const chonk_hparams_t *hp = &m->hp;
    const uint64_t slab_tokens = (uint64_t)CHONK_KV_SLAB_PAGES * CHONK_KV_PAGE_TOKENS; /* 65536 */
    const uint64_t k_row   = (uint64_t)(hp->key_length / 32u) * 34u;        /* 272 B */
    const uint64_t v_row   = (uint64_t)(hp->value_length / 32u) * 34u;      /* 272 B */
    const uint64_t idx_row = (uint64_t)(hp->indexer_head_size / 32u) * 34u; /* 136 B */

    m->kv_k_bytes_per_layer = slab_tokens * k_row;
    m->kv_v_bytes_per_layer = slab_tokens * v_row;
    m->kv_layer_stride      = CHONK_ALIGN_UP(
        m->kv_k_bytes_per_layer + m->kv_v_bytes_per_layer + slab_tokens * idx_row, 16384u);
    m->kv_slab_bytes = (uint64_t)m->n_mqa_layers * m->kv_layer_stride;
    m->kv_max_pages  = (m->max_seq_len + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
    if (m->kv_max_pages == 0) m->kv_max_pages = 1;

    m->kv_slab_ptrs_buf = chonk_buf_new(m->metal, CHONK_KV_MAX_SLABS * sizeof(uint64_t));
    m->kv_page_table_buf = chonk_buf_new(m->metal,
                                         CHONK_ALIGN_UP((size_t)m->kv_max_pages * sizeof(uint32_t), 256u));
    if (!m->kv_slab_ptrs_buf || !m->kv_page_table_buf) return -1;
    if (!chonk_metal_residency_add(m->metal, m->kv_slab_ptrs_buf) ||
        !chonk_metal_residency_add(m->metal, m->kv_page_table_buf)) return -1;
    memset(chonk_buf_ptr(m->kv_slab_ptrs_buf), 0, CHONK_KV_MAX_SLABS * sizeof(uint64_t));
    memset(chonk_buf_ptr(m->kv_page_table_buf), 0, (size_t)m->kv_max_pages * sizeof(uint32_t));

    chonk_kv_slab_callbacks_t cbs = {
        .slab_alloc = kv_slab_alloc_cb,
        .slab_free  = kv_slab_free_cb,
        .ctx        = m,
    };
    m->kv_pool = chonk_kv_pool_create(&cbs, CHONK_KV_MIN_WARM_SLABS);
    if (!m->kv_pool) return -1;
    /* Cap at 19 slabs = 1,245,184 tokens (1.2M unified pool). */
    chonk_kv_pool_set_max_slabs(m->kv_pool, 19u);

    /* GDP recurrent state buffer (FP32 exact: 30.2 MiB for 32 layers). */
    const size_t H = hp->ssm_group_count;
    const size_t D = hp->ssm_state_size;
    const size_t V = hp->ssm_inner_size / H;
    const size_t R = 3u;
    const size_t C = H * (D + R * (D + V));
    const size_t conv_bytes = 3u * C * sizeof(float);
    const size_t state_bytes = H * V * D * sizeof(float);

    size_t total = 0;
    for (uint32_t i = 0; i < m->n_recr_layers; i++) {
        (void)bump_alloc(NULL, &total, conv_bytes);
        (void)bump_alloc(NULL, &total, state_bytes);
    }
    total = CHONK_ALIGN_UP(total, 16384u);
    m->gdp_state_buf = chonk_buf_new(m->metal, total);
    if (!m->gdp_state_buf) return -1;
    if (!chonk_metal_residency_add(m->metal, m->gdp_state_buf)) return -1;
    m->gdp_state_bytes = total;
    memset(chonk_buf_ptr(m->gdp_state_buf), 0, total);

    size_t cur = 0;
    for (uint32_t i = 0; i < m->n_recr_layers; i++) {
        m->gdp_conv[i]  = bump_alloc(m->gdp_state_buf, &cur, conv_bytes);
        m->gdp_state[i] = bump_alloc(m->gdp_state_buf, &cur, state_bytes);
    }
    return 0;
}

/* Aliased scratch arena: persistent core + disjoint per-sublayer overlays
 * (GDP / MQA / Dense FFN / MoE). Keeps ubatch=1024 under 300 MiB even at
 * 1.2M context (idx_scores capped at 16 MiB with sub-chunked indexer). */
static int alloc_scratch(chonk_model_t *m) {
    const chonk_hparams_t *hp = &m->hp;
    const size_t T = m->max_batch_tokens;
    const size_t D = hp->n_embd;
    const size_t H_gdp = hp->ssm_group_count;
    const size_t D_gdp = hp->ssm_state_size;
    const size_t V_gdp = hp->ssm_inner_size / H_gdp;
    const size_t R = 3u;
    const size_t C_gdp = H_gdp * (D_gdp + R * (D_gdp + V_gdp));
    const size_t H_q = hp->n_head;
    const size_t D_kv = hp->key_length;
    const size_t H_idx = hp->indexer_n_head;
    const size_t D_idx = hp->indexer_head_size;
    const size_t n_exp = hp->n_expert;
    const size_t k_exp = hp->n_expert_used;
    const size_t D_lat = hp->moe_latent_size;

    uint32_t max_dense_ff = 0, max_exp_ff = 0;
    for (uint32_t il = 0; il < hp->block_count; il++) {
        if (hp->ffn_length[il] > max_dense_ff) max_dense_ff = hp->ffn_length[il];
        if (hp->exp_ffn_length[il] > max_exp_ff) max_exp_ff = hp->exp_ffn_length[il];
    }

    for (int pass = 0; pass < 2; pass++) {
        chonk_metal_buffer *b = (pass == 0) ? NULL : m->scratch_buf;
        size_t base = 0;

        /* Persistent across the forward chunk. */
        m->sc.tok_ids          = bump_alloc(b, &base, T * sizeof(int32_t));
        m->sc.streams          = bump_alloc(b, &base, T * 3u * D * sizeof(float));
        m->sc.cur              = bump_alloc(b, &base, T * D * sizeof(float));
        m->sc.embd             = m->sc.cur; /* only live before hc_init */
        m->sc.routed_in        = bump_alloc(b, &base, T * D * sizeof(float));
        m->sc.exp_offsets      = bump_alloc(b, &base, n_exp * sizeof(uint64_t));
        m->sc.exp_offsets_hit  = bump_alloc(b, &base, n_exp * sizeof(uint64_t));
        m->sc.exp_offsets_miss = bump_alloc(b, &base, n_exp * sizeof(uint64_t));
        m->sc.grp_exp          = bump_alloc(b, &base, n_exp * sizeof(uint32_t));
        m->sc.grp_start        = bump_alloc(b, &base, n_exp * sizeof(uint32_t));
        m->sc.grp_count        = bump_alloc(b, &base, n_exp * sizeof(uint32_t));
        m->sc.grp_pairs        = bump_alloc(b, &base, T * k_exp * sizeof(uint32_t));
        m->sc.result_norm      = bump_alloc(b, &base, D * sizeof(float));
        m->sc.logits_out       = bump_alloc(b, &base, (size_t)hp->vocab_size * sizeof(float));

        /* Overlay A: GDP sublayer. */
        size_t ov_gdp = base;
        m->sc.q_buf     = bump_alloc(b, &ov_gdp, T * H_gdp * D_gdp * sizeof(float));
        m->sc.k_buf     = bump_alloc(b, &ov_gdp, T * H_gdp * D_gdp * R * sizeof(float));
        m->sc.v_buf     = bump_alloc(b, &ov_gdp, T * H_gdp * V_gdp * R * sizeof(float));
        m->sc.gate_buf  = bump_alloc(b, &ov_gdp, T * H_gdp * V_gdp * sizeof(float));
        m->sc.alpha_buf = bump_alloc(b, &ov_gdp, T * H_gdp * sizeof(float));
        m->sc.beta_buf  = bump_alloc(b, &ov_gdp, T * H_gdp * R * sizeof(float));
        m->sc.mixed_buf = bump_alloc(b, &ov_gdp, T * C_gdp * sizeof(float));
        m->sc.gdp_out   = bump_alloc(b, &ov_gdp, T * H_gdp * V_gdp * sizeof(float));
        m->sc.attn_out  = bump_alloc(b, &ov_gdp, T * D * sizeof(float));

        /* Overlay B: MQA + Lightning Indexer sublayer. */
        size_t ov_mqa = base;
        chonk_metal_buf_arg_t mqa_q = bump_alloc(b, &ov_mqa, T * H_q * D_kv * sizeof(float));
        chonk_metal_buf_arg_t mqa_k = bump_alloc(b, &ov_mqa, T * D_kv * sizeof(float));
        chonk_metal_buf_arg_t mqa_v = bump_alloc(b, &ov_mqa, T * D_kv * sizeof(float));
        m->sc.idx_k0     = bump_alloc(b, &ov_mqa, T * D_idx * sizeof(float));
        m->sc.idx_k      = bump_alloc(b, &ov_mqa, T * D_idx * sizeof(float));
        m->sc.idx_q_ln   = bump_alloc(b, &ov_mqa, T * D * sizeof(float));
        m->sc.idx_q      = bump_alloc(b, &ov_mqa, T * H_idx * D_idx * sizeof(float));
        m->sc.idx_w      = bump_alloc(b, &ov_mqa, T * H_idx * sizeof(float));
        m->sc.idx_scores = bump_alloc(b, &ov_mqa, (size_t)CHONK_IDX_SCORES_CAP_FLOATS * sizeof(float));
        m->sc.idx_topk   = bump_alloc(b, &ov_mqa, T * (size_t)hp->indexer_top_k * sizeof(int32_t));
        m->sc.mqa_out    = bump_alloc(b, &ov_mqa, T * H_q * D_kv * sizeof(float));
        /* Share q_buf/k_buf/v_buf only when MQA uses dedicated offsets? Wait:
         * q_buf/k_buf/v_buf are used by BOTH GDP and MQA, and GDP's q_buf is
         * [3072] while MQA's q is [4096] — place q/k/v at base with max dims! */
        (void)mqa_q; (void)mqa_k; (void)mqa_v;

        /* Re-layout GDP & MQA cleanly with shared q/k/v at overlay start. */
        size_t q_dim = H_q * D_kv > H_gdp * D_gdp ? H_q * D_kv : H_gdp * D_gdp;
        size_t k_dim = H_gdp * D_gdp * R > D_kv ? H_gdp * D_gdp * R : D_kv;
        size_t v_dim = H_gdp * V_gdp * R > D_kv ? H_gdp * V_gdp * R : D_kv;
        size_t ov_attn = base;
        m->sc.q_buf    = bump_alloc(b, &ov_attn, T * q_dim * sizeof(float));
        m->sc.k_buf    = bump_alloc(b, &ov_attn, T * k_dim * sizeof(float));
        m->sc.v_buf    = bump_alloc(b, &ov_attn, T * v_dim * sizeof(float));
        m->sc.attn_out = bump_alloc(b, &ov_attn, T * D * sizeof(float));

        ov_gdp = ov_attn;
        m->sc.gate_buf  = bump_alloc(b, &ov_gdp, T * H_gdp * V_gdp * sizeof(float));
        m->sc.alpha_buf = bump_alloc(b, &ov_gdp, T * H_gdp * sizeof(float));
        m->sc.beta_buf  = bump_alloc(b, &ov_gdp, T * H_gdp * R * sizeof(float));
        m->sc.mixed_buf = bump_alloc(b, &ov_gdp, T * C_gdp * sizeof(float));
        m->sc.gdp_out   = bump_alloc(b, &ov_gdp, T * H_gdp * V_gdp * sizeof(float));

        ov_mqa = ov_attn;
        m->sc.idx_k0     = bump_alloc(b, &ov_mqa, T * D_idx * sizeof(float));
        m->sc.idx_k      = bump_alloc(b, &ov_mqa, T * D_idx * sizeof(float));
        m->sc.idx_q_ln   = bump_alloc(b, &ov_mqa, T * D * sizeof(float));
        m->sc.idx_q      = bump_alloc(b, &ov_mqa, T * H_idx * D_idx * sizeof(float));
        m->sc.idx_w      = bump_alloc(b, &ov_mqa, T * H_idx * sizeof(float));
        m->sc.idx_scores = bump_alloc(b, &ov_mqa, (size_t)CHONK_IDX_SCORES_CAP_FLOATS * sizeof(float));
        m->sc.idx_topk   = bump_alloc(b, &ov_mqa, T * (size_t)hp->indexer_top_k * sizeof(int32_t));
        m->sc.mqa_out    = bump_alloc(b, &ov_mqa, T * H_q * D_kv * sizeof(float));

        /* Overlay C: Dense FFN sublayer. */
        size_t ov_dense = base;
        m->sc.dense_mid = bump_alloc(b, &ov_dense, T * (size_t)max_dense_ff * sizeof(float));
        m->sc.ffn_out   = bump_alloc(b, &ov_dense, T * D * sizeof(float));

        /* Overlay D: MoE sublayer (sh_mid finishes before pair_lat is written!). */
        size_t ov_moe = base;
        m->sc.router_logits = bump_alloc(b, &ov_moe, T * n_exp * sizeof(float));
        m->sc.topk_ids      = bump_alloc(b, &ov_moe, T * k_exp * sizeof(int32_t));
        m->sc.topk_w        = bump_alloc(b, &ov_moe, T * k_exp * sizeof(float));
        m->sc.x_lat         = bump_alloc(b, &ov_moe, T * D_lat * sizeof(float));
        m->sc.lat_out       = bump_alloc(b, &ov_moe, T * D_lat * sizeof(float));
        m->sc.sh_out        = bump_alloc(b, &ov_moe, T * D * sizeof(float));
        m->sc.routed_out    = bump_alloc(b, &ov_moe, T * D * sizeof(float));
        m->sc.moe_mid       = bump_alloc(b, &ov_moe, T * k_exp * (size_t)max_exp_ff * sizeof(float));
        /* sh_mid (T*4096) and pair_lat (T*10*768) never overlap in time! */
        size_t ov_sh = ov_moe;
        m->sc.sh_mid   = bump_alloc(b, &ov_sh, T * (size_t)max_exp_ff * sizeof(float));
        size_t ov_pl = ov_moe;
        m->sc.pair_lat = bump_alloc(b, &ov_pl, T * k_exp * D_lat * sizeof(float));
        ov_moe = ov_sh > ov_pl ? ov_sh : ov_pl;

        size_t peak = ov_gdp;
        if (ov_mqa > peak) peak = ov_mqa;
        if (ov_dense > peak) peak = ov_dense;
        if (ov_moe > peak) peak = ov_moe;

        if (pass == 0) {
            size_t total = CHONK_ALIGN_UP(peak, 16384u);
            m->scratch_buf = chonk_buf_new(m->metal, total);
            if (!m->scratch_buf) return -1;
            if (!chonk_metal_residency_add(m->metal, m->scratch_buf)) return -1;
            m->scratch_bytes = total;
        }
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Lifecycle: load & free                                              */
/* ------------------------------------------------------------------ */

chonk_model_t *chonk_model_load(const chonk_model_cfg_t *cfg) {
    if (!cfg || !cfg->model_path) {
        fprintf(stderr, "chonk_model_load: NULL model_path\n");
        return NULL;
    }
    double t0 = now_ms();

    chonk_gguf_t *g = NULL;
    chonk_gguf_t *g_mirror = NULL;
    staff_planner_t plan = {0};

    if (chonk_gguf_open(cfg->model_path, &g) != 0) {
        fprintf(stderr, "chonk_model_load: gguf open failed: %s\n",
                chonk_gguf_last_error());
        return NULL;
    }
    if (cfg->mirror_path) {
        if (chonk_gguf_open(cfg->mirror_path, &g_mirror) != 0) {
            fprintf(stderr, "chonk_model_load: mirror gguf open failed: %s\n",
                    chonk_gguf_last_error());
            chonk_gguf_free(g);
            return NULL;
        }
        if (g_mirror->n_splits != g->n_splits) {
            fprintf(stderr, "chonk_model_load: mirror split count mismatch\n");
            chonk_gguf_free(g_mirror);
            chonk_gguf_free(g);
            return NULL;
        }
    }

    chonk_model_t *m = (chonk_model_t *)calloc(1, sizeof(*m));
    if (!m) {
        chonk_gguf_free(g_mirror);
        chonk_gguf_free(g);
        return NULL;
    }
    for (int d = 0; d < 2; d++) {
        for (int s = 0; s < CHONK_DESK_MAX_SPLITS; s++) {
            m->drive_fds[d][s] = -1;
        }
    }
    m->hp = g->hparams;
    m->max_seq_len = cfg->max_seq_len ? cfg->max_seq_len : 409600u;
    m->max_batch_tokens = cfg->max_batch_tokens ? cfg->max_batch_tokens : 512u;
    m->n_splits = (uint32_t)g->n_splits;
    if (m->hp.block_count == 0 || m->hp.block_count > CHONK_MAX_LAYERS) {
        fprintf(stderr, "chonk_model_load: unsupported block_count %u\n",
                m->hp.block_count);
        goto fail;
    }
    if (m->n_splits == 0 || m->n_splits > CHONK_DESK_MAX_SPLITS) {
        fprintf(stderr, "chonk_model_load: unsupported n_splits %u\n",
                m->n_splits);
        goto fail;
    }

    /* Open split fds with F_NOCACHE. */
    for (uint32_t s = 0; s < m->n_splits; s++) {
        if (s >= g->n_split_geo || !g->split_paths[s]) {
            fprintf(stderr, "chonk_model_load: missing split %u path\n", s);
            goto fail;
        }
        int fd = open(g->split_paths[s], O_RDONLY);
        if (fd < 0) {
            fprintf(stderr, "chonk_model_load: open(%s): %s\n",
                    g->split_paths[s], strerror(errno));
            goto fail;
        }
        (void)fcntl(fd, F_NOCACHE, 1);
        m->drive_fds[0][s] = fd;

        if (g_mirror) {
            int mfd = open(g_mirror->split_paths[s], O_RDONLY);
            if (mfd < 0) {
                fprintf(stderr, "chonk_model_load: open mirror(%s): %s\n",
                        g_mirror->split_paths[s], strerror(errno));
                goto fail;
            }
            (void)fcntl(mfd, F_NOCACHE, 1);
            m->drive_fds[1][s] = mfd;
        }
    }

    /* Initialize Metal + ops. */
    m->metal = chonk_metal_init();
    if (!m->metal) goto fail;
    m->ops = chonk_ops_init(m->metal);
    if (!m->ops) goto fail;

    /* Build dense staff tensor plan. */
    plan_add(&plan, g, "token_embd.weight",   &m->token_embd);
    plan_add(&plan, g, "output.weight",       &m->output_weight);
    plan_add(&plan, g, "output_norm.weight",  &m->output_norm);
    plan_add(&plan, g, "hc_head_read.weight", &m->hc_head_read);

    uint32_t first_moe_ff = 0;
    for (uint32_t il = 0; il < m->hp.block_count; il++) {
        chonk_layer_w_t *l = &m->layers[il];
        l->is_recr = (m->hp.head_count_kv[il] == 0);
        l->is_moe  = (m->hp.exp_ffn_length[il] > 0);
        l->has_ffn = (m->hp.ffn_length[il] > 0 || l->is_moe);
        l->recr_idx = l->is_recr ? (int)(m->n_recr_layers++) : -1;
        l->mqa_idx  = !l->is_recr ? (int)(m->n_mqa_layers++) : -1;
        if (l->is_moe) {
            m->n_moe_layers++;
            if (first_moe_ff == 0) first_moe_ff = m->hp.exp_ffn_length[il];
        }

        plan_add_blk(&plan, g, il, "attn_norm.weight",     &l->attn_norm);
        plan_add_blk(&plan, g, il, "hc_attn_read.weight",  &l->hc_attn_read);
        plan_add_blk(&plan, g, il, "hc_attn_write.weight", &l->hc_attn_write);
        plan_add_blk(&plan, g, il, "hc_attn_mix.weight",   &l->hc_attn_mix);
        plan_add_blk(&plan, g, il, "attn_q.weight",        &l->wq);
        plan_add_blk(&plan, g, il, "attn_k.weight",        &l->wk);
        plan_add_blk(&plan, g, il, "attn_v.weight",        &l->wv);
        plan_add_blk(&plan, g, il, "attn_output.weight",   &l->wo);

        if (l->is_recr) {
            plan_add_blk(&plan, g, il, "attn_gate.weight",  &l->wg);
            plan_add_blk(&plan, g, il, "ssm_conv1d.weight", &l->ssm_conv1d);
            plan_add_blk(&plan, g, il, "ssm_alpha.weight",  &l->ssm_alpha);
            plan_add_blk(&plan, g, il, "ssm_beta.weight",   &l->ssm_beta);
            plan_add_blk(&plan, g, il, "ssm_a.weight",      &l->ssm_a);
            plan_add_blk(&plan, g, il, "ssm_dt.bias",       &l->ssm_dt_b);
            plan_add_blk(&plan, g, il, "ssm_norm.weight",   &l->ssm_norm);
        } else {
            plan_add_blk(&plan, g, il, "indexer.q_norm.weight",   &l->idx_q_norm);
            plan_add_blk(&plan, g, il, "indexer.q_norm.bias",     &l->idx_q_norm_b);
            plan_add_blk(&plan, g, il, "indexer.k_norm.weight",   &l->idx_k_norm);
            plan_add_blk(&plan, g, il, "indexer.k_norm.bias",     &l->idx_k_norm_b);
            plan_add_blk(&plan, g, il, "indexer.attn_q_b.weight", &l->idx_attn_q_b);
            plan_add_blk(&plan, g, il, "indexer.attn_k.weight",   &l->idx_attn_k);
            plan_add_blk(&plan, g, il, "indexer.proj.weight",     &l->idx_proj);
        }

        if (l->has_ffn) {
            plan_add_blk(&plan, g, il, "ffn_norm.weight",     &l->ffn_norm);
            plan_add_blk(&plan, g, il, "hc_ffn_read.weight",  &l->hc_ffn_read);
            plan_add_blk(&plan, g, il, "hc_ffn_write.weight", &l->hc_ffn_write);
            plan_add_blk(&plan, g, il, "hc_ffn_mix.weight",   &l->hc_ffn_mix);
            if (!l->is_moe) {
                plan_add_blk(&plan, g, il, "ffn_up.weight",   &l->ffn_up);
                plan_add_blk(&plan, g, il, "ffn_down.weight", &l->ffn_down);
            } else {
                plan_add_blk(&plan, g, il, "hc_moe_read.weight",      &l->hc_moe_read);
                plan_add_blk(&plan, g, il, "ffn_pre_exp_norm.weight", &l->ffn_pre_exp_norm);
                plan_add_blk(&plan, g, il, "ffn_gate_inp.weight",     &l->ffn_gate_inp);
                plan_add_blk(&plan, g, il, "exp_probs_b.bias",        &l->exp_probs_b);
                plan_add_blk(&plan, g, il, "ffn_latent_down.weight",  &l->ffn_latent_down);
                plan_add_blk(&plan, g, il, "ffn_latent_up.weight",    &l->ffn_latent_up);
                plan_add_blk(&plan, g, il, "ffn_routed_norm.weight",  &l->ffn_routed_norm);
                plan_add_blk(&plan, g, il, "ffn_up_shexp.weight",     &l->ffn_up_shexp);
                plan_add_blk(&plan, g, il, "ffn_down_shexp.weight",   &l->ffn_down_shexp);
            }
        }
    }
    if (plan.failed) goto fail;

    /* Allocate staff GPU buffers in <= 3.5 GiB chunks (500 ms pause between). */
    m->n_staff_bufs = plan.n_chunks;
    for (uint32_t ci = 0; ci < plan.n_chunks; ci++) {
        size_t sz = CHONK_ALIGN_UP(plan.chunk_sizes[ci], 16384u);
        if (ci > 0) usleep(500000);
        m->staff_bufs[ci] = chonk_buf_new(m->metal, sz);
        if (!m->staff_bufs[ci]) {
            fprintf(stderr, "chonk_model_load: failed staff chunk %u (%zu B)\n",
                    ci, sz);
            goto fail;
        }
        if (!chonk_metal_residency_add(m->metal, m->staff_bufs[ci])) goto fail;
        m->staff_bytes += sz;
    }

    /* Stream dense staff payloads via F_NOCACHE pread. */
    for (size_t i = 0; i < plan.count; i++) {
        const staff_plan_entry_t *e = &plan.entries[i];
        int fd = m->drive_fds[0][e->t->split_idx];
        uint8_t *dst_ptr = (uint8_t *)chonk_buf_ptr(m->staff_bufs[e->buf_idx]) + e->buf_off;
        if (pread_full_fd(fd, dst_ptr, (size_t)e->t->nbytes, e->t->file_offset) != 0) {
            fprintf(stderr, "chonk_model_load: pread '%s' failed: %s\n",
                    e->t->name, strerror(errno));
            goto fail;
        }
        e->dst->arg.buf = m->staff_bufs[e->buf_idx];
        e->dst->arg.offset = e->buf_off;
        e->dst->type = e->t->type;
        e->dst->nbytes = e->t->nbytes;
    }
    free(plan.entries);
    plan.entries = NULL;

    /* Allocate KV + GDP state and scratch buffers. */
    if (alloc_kv_and_state(m) != 0) {
        fprintf(stderr, "chonk_model_load: KV/state allocation failed\n");
        goto fail;
    }
    if (alloc_scratch(m) != 0) {
        fprintf(stderr, "chonk_model_load: scratch allocation failed\n");
        goto fail;
    }

    /* Configure and initialize MXFP4 routed-expert desk. */
    if (m->n_moe_layers > 0) {
        m->up_bytes = first_moe_ff * (m->hp.moe_latent_size / 32u) * 17u;
        m->down_bytes = m->hp.moe_latent_size * (first_moe_ff / 32u) * 17u;
        m->slot_stride = CHONK_ALIGN_UP((size_t)m->up_bytes + (size_t)m->down_bytes, 16384u);

        uint64_t total_mem = host_mem_bytes();
        uint64_t reserve = (uint64_t)18u * 1024u * 1024u * 1024u; /* >=16 GiB free + 2 GiB headroom */
        uint64_t used_already = m->staff_bytes + m->gdp_state_bytes + m->scratch_bytes;
        uint64_t max_safe_desk = (total_mem > reserve + used_already)
                                     ? (total_mem - reserve - used_already)
                                     : ((uint64_t)4u * 1024u * 1024u * 1024u);
        uint64_t req_desk = cfg->desk_mib
                                ? ((uint64_t)cfg->desk_mib * 1024u * 1024u)
                                : ((uint64_t)32u * 1024u * 1024u * 1024u);
        if (req_desk > max_safe_desk) req_desk = max_safe_desk;
        /* Cap at total routed expert footprint (44.6 GiB) so we never over-allocate. */
        uint64_t all_exps_bytes = (uint64_t)m->n_moe_layers * m->hp.n_expert * m->slot_stride;
        if (req_desk > all_exps_bytes) req_desk = all_exps_bytes;

        uint32_t max_slots = (uint32_t)(req_desk / m->slot_stride);
        if (max_slots < m->hp.n_expert) {
            /* Need at least n_expert (512 = 1.6 GiB) to pin worst-case prefill batch. */
            max_slots = m->hp.n_expert;
        }
        m->desk_max_slots = max_slots;
        m->desk_bytes = CHONK_ALIGN_UP((size_t)max_slots * m->slot_stride, 16384u);
        m->desk_mmap = mmap(NULL, m->desk_bytes, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANON, -1, 0);
        if (m->desk_mmap == MAP_FAILED) {
            m->desk_mmap = NULL;
            fprintf(stderr, "chonk_model_load: mmap desk (%zu B) failed\n",
                    m->desk_bytes);
            goto fail;
        }
        m->desk_buf = chonk_buf_new_nocopy(m->metal, m->desk_mmap, m->desk_bytes);
        if (!m->desk_buf) {
            fprintf(stderr, "chonk_model_load: desk nocopy MTLBuffer failed\n");
            goto fail;
        }
        if (!chonk_metal_residency_add(m->metal, m->desk_buf)) goto fail;

        uint32_t n_workers = cfg->io_workers ? cfg->io_workers : 8u;
        m->desk = chonk_desk_init((uint8_t *)m->desk_mmap, max_slots,
                                  m->slot_stride, m->hp.block_count,
                                  m->hp.n_expert, n_workers);
        if (!m->desk) {
            fprintf(stderr, "chonk_model_load: chonk_desk_init failed\n");
            goto fail;
        }
        for (uint32_t s = 0; s < m->n_splits; s++) {
            if (chonk_desk_add_drive_split(m->desk, 0, s, m->drive_fds[0][s]) != 0)
                goto fail;
            if (m->drive_fds[1][s] >= 0) {
                if (chonk_desk_add_drive_split(m->desk, 1, s, m->drive_fds[1][s]) != 0)
                    goto fail;
            }
        }

        /* Map all 28 MoE layers x 512 MXFP4 experts. */
        for (uint32_t il = 0; il < m->hp.block_count; il++) {
            if (!m->layers[il].is_moe) continue;
            char up_name[96], dn_name[96];
            snprintf(up_name, sizeof(up_name), "blk.%u.ffn_up_exps.weight", il);
            snprintf(dn_name, sizeof(dn_name), "blk.%u.ffn_down_exps.weight", il);
            const chonk_tensor_t *t_up = chonk_gguf_find_tensor(g, up_name);
            const chonk_tensor_t *t_dn = chonk_gguf_find_tensor(g, dn_name);
            if (!t_up || !t_dn ||
                t_up->type != CHONK_TYPE_MXFP4 || t_dn->type != CHONK_TYPE_MXFP4) {
                fprintf(stderr, "chonk_model_load: missing/bad MXFP4 experts at layer %u\n", il);
                goto fail;
            }
            for (uint32_t e = 0; e < m->hp.n_expert; e++) {
                chonk_expert_loc_t loc = {
                    .up_split    = (uint32_t)t_up->split_idx,
                    .up_offset   = t_up->file_offset + (uint64_t)e * m->up_bytes,
                    .up_bytes    = m->up_bytes,
                    .down_split  = (uint32_t)t_dn->split_idx,
                    .down_offset = t_dn->file_offset + (uint64_t)e * m->down_bytes,
                    .down_bytes  = m->down_bytes,
                };
                if (chonk_desk_map_expert(m->desk, il, e, &loc) != 0) goto fail;
            }
        }
    }

    /* Sanity check: make sure we accounted for every tensor (quiet unused fn warning). */
    (void)is_routed_expert_tensor;

    if (!chonk_metal_residency_commit(m->metal)) {
        fprintf(stderr, "chonk_model_load: residency commit failed\n");
        goto fail;
    }

    if (cfg->verbose) {
        printf("[chonk_model] loaded in %.1f ms: staff=%.2f GiB (%u chunks), "
               "desk=%.2f GiB (%u slots), gdp_state=%.1f MiB, kv_slabs=%u (lazy %.0f MiB/slab), "
               "scratch=%.1f MiB (ub=%u), drives=%u\n",
               now_ms() - t0,
               (double)m->staff_bytes / (1024.0 * 1024.0 * 1024.0),
               m->n_staff_bufs,
               (double)m->desk_bytes / (1024.0 * 1024.0 * 1024.0),
               m->desk_max_slots,
               (double)m->gdp_state_bytes / (1024.0 * 1024.0),
               m->kv_pool ? chonk_kv_pool_n_slabs(m->kv_pool) : 0u,
               (double)m->kv_slab_bytes / (1024.0 * 1024.0),
               (double)m->scratch_bytes / (1024.0 * 1024.0),
               m->max_batch_tokens,
               g_mirror ? 2u : 1u);
    }

    chonk_gguf_free(g_mirror);
    chonk_gguf_free(g);
    return m;

fail:
    free(plan.entries);
    chonk_gguf_free(g_mirror);
    chonk_gguf_free(g);
    chonk_model_free(m);
    return NULL;
}

void chonk_model_free(chonk_model_t *m) {
    if (!m) return;
    m->shutting_down = true;
    if (m->kv_pool) chonk_kv_pool_destroy(m->kv_pool);
    if (m->kv_page_table_buf) chonk_buf_free(m->kv_page_table_buf);
    if (m->kv_slab_ptrs_buf) chonk_buf_free(m->kv_slab_ptrs_buf);
    if (m->gdp_state_buf) chonk_buf_free(m->gdp_state_buf);
    if (m->desk) chonk_desk_destroy(m->desk);
    if (m->desk_buf) chonk_buf_free(m->desk_buf);
    if (m->desk_mmap) munmap(m->desk_mmap, m->desk_bytes);
    if (m->scratch_buf) chonk_buf_free(m->scratch_buf);
    for (uint32_t i = 0; i < CHONK_MAX_STAFF_BUFS; i++) {
        if (m->staff_bufs[i]) chonk_buf_free(m->staff_bufs[i]);
    }
    if (m->ops) chonk_ops_free(m->ops);
    if (m->metal) chonk_metal_free(m->metal);
    for (int d = 0; d < 2; d++) {
        for (int s = 0; s < CHONK_DESK_MAX_SPLITS; s++) {
            if (m->drive_fds[d][s] >= 0) close(m->drive_fds[d][s]);
        }
    }
    free(m);
}

void chonk_model_reset_state(chonk_model_t *m) {
    if (!m) return;
    if (m->kv_pool && m->kv_page_table_buf && m->seq_pages_alloc > 0) {
        const uint32_t *ptab = (const uint32_t *)chonk_buf_ptr(m->kv_page_table_buf);
        for (uint32_t p = 0; p < m->seq_pages_alloc; p++) {
            chonk_kv_pool_release(m->kv_pool, ptab[p]);
        }
        m->seq_pages_alloc = 0;
        (void)chonk_kv_pool_shrink_idle_slabs(m->kv_pool);
    }
    m->seq_pos = 0;
    if (m->gdp_state_buf) {
        memset(chonk_buf_ptr(m->gdp_state_buf), 0, m->gdp_state_bytes);
    }
}

/* ------------------------------------------------------------------ */
/* Forward pass (one chunk of <= max_batch_tokens)                     */
/* ------------------------------------------------------------------ */

static bool sync_and_reset_cmd(chonk_model_t *m, chonk_metal_cmd **cmd_p,
                               double *gpu_ms_acc) {
    if (!*cmd_p) return true;
    double ms = 0.0;
    bool ok = chonk_metal_cmd_commit_sync(*cmd_p, &ms);
    chonk_metal_cmd_free(*cmd_p);
    *cmd_p = NULL;
    if (gpu_ms_acc) *gpu_ms_acc += ms;
    if (!ok) return false;
    *cmd_p = chonk_metal_cmd_begin(m->metal, false);
    return *cmd_p != NULL;
}

static int forward_chunk(chonk_model_t         *m,
                         const int32_t         *tokens,
                         uint32_t               T,
                         bool                   compute_logits,
                         float                 *out_logits_last,
                         chonk_model_probe_fn   probe,
                         void                  *probe_user,
                         chonk_model_profile_t *prof) {
    const chonk_hparams_t *hp = &m->hp;
    const uint32_t D     = hp->n_embd;
    const uint32_t H_gdp = hp->ssm_group_count;
    const uint32_t D_gdp = hp->ssm_state_size;
    const uint32_t V_gdp = hp->ssm_inner_size / H_gdp;
    const uint32_t R_gdp = 3u;
    const uint32_t H_q   = hp->n_head;
    const uint32_t D_kv  = hp->key_length;
    const uint32_t H_idx = hp->indexer_n_head;
    const uint32_t D_idx = hp->indexer_head_size;
    const uint32_t topk  = hp->indexer_top_k;
    const uint32_t n_exp = hp->n_expert;
    const uint32_t k_exp = hp->n_expert_used;
    const uint32_t D_lat = hp->moe_latent_size;
    const uint32_t pos0  = m->seq_pos;
    const uint32_t n_kv  = pos0 + T;

    if (n_kv > m->max_seq_len) {
        fprintf(stderr, "chonk_model_forward: seq_pos+T (%u) > max_seq_len (%u)\n",
                n_kv, m->max_seq_len);
        return -1;
    }

    /* Lazily allocate any new 64-token KV pages needed for [0..n_kv-1]. */
    const uint32_t need_pages = (n_kv + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
    if (need_pages > m->seq_pages_alloc) {
        uint32_t add = need_pages - m->seq_pages_alloc;
        uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->kv_page_table_buf);
        if (chonk_kv_pool_alloc_pages(m->kv_pool, add, ptab + m->seq_pages_alloc) != CHONK_KV_OK) {
            fprintf(stderr, "chonk_model_forward: KV pool exhausted at %u pages\n", need_pages);
            return -1;
        }
        m->seq_pages_alloc = need_pages;
    }

    double t_chunk0 = now_ms();
    memcpy(arg_host_ptr(m->sc.tok_ids), tokens, (size_t)T * sizeof(int32_t));

    chonk_metal_buf_arg_t slab_ptrs_arg = { m->kv_slab_ptrs_buf, 0 };
    chonk_metal_buf_arg_t page_tab_arg  = { m->kv_page_table_buf, 0 };
    chonk_desk_plan_t prev_plan;
    bool has_prev_plan = false;

    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(m->metal, false);
    if (!cmd) return -1;

    /* Embedding + HC 3-stream init. */
    if (!chonk_ops_embed_q8_0(m->ops, cmd, m->sc.tok_ids, m->token_embd.arg,
                              m->sc.embd, T, D))
        goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (probe) {
        if (!sync_and_reset_cmd(m, &cmd, prof ? &prof->embed_ms : NULL)) goto fail;
        probe("embd", (const float *)arg_host_ptr(m->sc.embd), NULL, T * D, probe_user);
    }
    if (!chonk_ops_hc_init(m->ops, cmd, m->sc.embd, m->sc.streams, T, D)) goto fail;
    chonk_metal_cmd_barrier(cmd);

    for (uint32_t il = 0; il < hp->block_count; il++) {
        const chonk_layer_w_t *l = &m->layers[il];

        /* 1) Attention/GDP input read + optional MoE shortcut read BEFORE attn. */
        if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, m->sc.streams,
                                       l->hc_attn_read.arg, l->attn_norm.arg,
                                       m->sc.cur, T, D, hp->rms_eps))
            goto fail;
        if (l->is_moe) {
            if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, m->sc.streams,
                                           l->hc_moe_read.arg,
                                           l->ffn_pre_exp_norm.arg,
                                           m->sc.routed_in, T, D, hp->rms_eps))
                goto fail;
        }
        chonk_metal_cmd_barrier(cmd);

        if (probe && il <= 3) {
            if (!sync_and_reset_cmd(m, &cmd, NULL)) goto fail;
            char pname[32];
            snprintf(pname, sizeof(pname), "attn_norm-%u", il);
            probe(pname, (const float *)arg_host_ptr(m->sc.cur), NULL, T * D, probe_user);
        }

        /* 2) Attention or Gated DeltaProduct sublayer. */
        if (l->is_recr) {
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wq,        m->sc.q_buf,     T, H_gdp * D_gdp,         D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wk,        m->sc.k_buf,     T, H_gdp * D_gdp * R_gdp, D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wv,        m->sc.v_buf,     T, H_gdp * V_gdp * R_gdp, D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wg,        m->sc.gate_buf,  T, H_gdp * V_gdp,         D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->ssm_alpha, m->sc.alpha_buf, T, H_gdp,                 D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->ssm_beta,  m->sc.beta_buf,  T, H_gdp * R_gdp,         D)) goto fail;
            chonk_metal_cmd_barrier(cmd);

            if (!chonk_ops_gdp_conv1d_silu(m->ops, cmd,
                                           m->sc.q_buf, m->sc.k_buf, m->sc.v_buf,
                                           m->gdp_conv[l->recr_idx], l->ssm_conv1d.arg,
                                           m->sc.mixed_buf, T, H_gdp, D_gdp, V_gdp, R_gdp))
                goto fail;
            chonk_metal_cmd_barrier(cmd);

            if (!chonk_ops_gdp_step(m->ops, cmd,
                                    m->sc.mixed_buf, m->sc.alpha_buf,
                                    m->sc.beta_buf, m->sc.gate_buf,
                                    l->ssm_a.arg, l->ssm_dt_b.arg, l->ssm_norm.arg,
                                    m->gdp_state[l->recr_idx], m->sc.gdp_out,
                                    T, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps))
                goto fail;
            chonk_metal_cmd_barrier(cmd);

            if (!linear_auto(m->ops, cmd, m->sc.gdp_out, &l->wo, m->sc.attn_out,
                             T, D, H_gdp * V_gdp))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_hc_write_mix(m->ops, cmd, m->sc.streams,
                                        l->hc_attn_mix.arg, l->hc_attn_write.arg,
                                        m->sc.attn_out, T, D))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
        } else {
            const int mi = l->mqa_idx;
            const uint64_t k_off = (uint64_t)mi * m->kv_layer_stride;
            const uint64_t v_off = k_off + m->kv_k_bytes_per_layer;
            const uint64_t i_off = v_off + m->kv_v_bytes_per_layer;

            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wq,         m->sc.q_buf,  T, H_q * D_kv, D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wk,         m->sc.k_buf,  T, D_kv,       D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wv,         m->sc.v_buf,  T, D_kv,       D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_attn_k, m->sc.idx_k0, T, D_idx,      D)) goto fail;
            chonk_metal_cmd_barrier(cmd);

            if (!chonk_ops_layernorm(m->ops, cmd, m->sc.idx_k0,
                                     l->idx_k_norm.arg, l->idx_k_norm_b.arg,
                                     m->sc.idx_k, T, D_idx, hp->norm_eps))
                goto fail;
            chonk_metal_cmd_barrier(cmd);

            if (!chonk_ops_kv_store_q8_paged(m->ops, cmd,
                                             m->sc.k_buf, m->sc.v_buf, m->sc.idx_k,
                                             slab_ptrs_arg, page_tab_arg,
                                             k_off, v_off, i_off,
                                             pos0, T, D_kv, D_idx))
                goto fail;

            const uint32_t use_topk = (n_kv > topk) ? 1u : 0u;
            if (use_topk) {
                if (!chonk_ops_layernorm(m->ops, cmd, m->sc.cur,
                                         l->idx_q_norm.arg, l->idx_q_norm_b.arg,
                                         m->sc.idx_q_ln, T, D, hp->norm_eps))
                    goto fail;
                if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_proj, m->sc.idx_w,
                                 T, H_idx, D))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (!linear_auto(m->ops, cmd, m->sc.idx_q_ln, &l->idx_attn_q_b,
                                 m->sc.idx_q, T, H_idx * D_idx, D))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);

                /* Sub-chunk indexer to keep idx_scores <= 16 MiB even at 1.2M ctx. */
                uint32_t t_step = CHONK_IDX_SCORES_CAP_FLOATS / n_kv;
                if (t_step == 0) t_step = 1;
                if (t_step > T) t_step = T;
                for (uint32_t ts = 0; ts < T; ts += t_step) {
                    uint32_t tn = (T - ts < t_step) ? (T - ts) : t_step;
                    chonk_metal_buf_arg_t q_sub = m->sc.idx_q;
                    q_sub.offset += (size_t)ts * H_idx * D_idx * sizeof(float);
                    chonk_metal_buf_arg_t w_sub = m->sc.idx_w;
                    w_sub.offset += (size_t)ts * H_idx * sizeof(float);
                    chonk_metal_buf_arg_t tk_sub = m->sc.idx_topk;
                    tk_sub.offset += (size_t)ts * topk * sizeof(int32_t);
                    if (!chonk_ops_lightning_indexer_paged(m->ops, cmd,
                                                           q_sub, slab_ptrs_arg, page_tab_arg,
                                                           w_sub, m->sc.idx_scores, tk_sub,
                                                           i_off, pos0 + ts, tn, n_kv,
                                                           H_idx, D_idx, topk))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                }
            }
            chonk_metal_cmd_barrier(cmd);

            if (!chonk_ops_mqa_attn_paged(m->ops, cmd,
                                          m->sc.q_buf, slab_ptrs_arg, page_tab_arg,
                                          m->sc.idx_topk, m->sc.mqa_out,
                                          k_off, v_off,
                                          pos0, T, n_kv, H_q, D_kv, topk, use_topk))
                goto fail;
            chonk_metal_cmd_barrier(cmd);

            if (!linear_auto(m->ops, cmd, m->sc.mqa_out, &l->wo, m->sc.attn_out,
                             T, D, H_q * D_kv))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_hc_write_mix(m->ops, cmd, m->sc.streams,
                                        l->hc_attn_mix.arg, l->hc_attn_write.arg,
                                        m->sc.attn_out, T, D))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
        }

        /* 3) FFN or Shortcut Latent MoE sublayer. */
        if (l->has_ffn) {
            if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, m->sc.streams,
                                           l->hc_ffn_read.arg, l->ffn_norm.arg,
                                           m->sc.cur, T, D, hp->rms_eps))
                goto fail;
            chonk_metal_cmd_barrier(cmd);

            if (!l->is_moe) {
                const uint32_t d_ff = hp->ffn_length[il];
                if (!linear_auto(m->ops, cmd, m->sc.cur, &l->ffn_up,
                                 m->sc.dense_mid, T, d_ff, D))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (!chonk_ops_relu_sqr_clamp(m->ops, cmd, m->sc.dense_mid,
                                              m->sc.dense_mid, T * d_ff, 16.0f))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (!linear_auto(m->ops, cmd, m->sc.dense_mid, &l->ffn_down,
                                 m->sc.ffn_out, T, D, d_ff))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (!chonk_ops_hc_write_mix(m->ops, cmd, m->sc.streams,
                                            l->hc_ffn_mix.arg, l->hc_ffn_write.arg,
                                            m->sc.ffn_out, T, D))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
            } else {
                const uint32_t d_ff_exp = hp->exp_ffn_length[il];

                /* Desk-first Phase 0: compute router + latent_down ONLY, sync
                 * immediately so SSD workers start fetching misses ASAP. */
                if (!linear_auto(m->ops, cmd, m->sc.routed_in, &l->ffn_gate_inp,
                                 m->sc.router_logits, T, n_exp, D))
                    goto fail;
                if (!linear_auto(m->ops, cmd, m->sc.routed_in, &l->ffn_latent_down,
                                 m->sc.x_lat, T, D_lat, D))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);

                if (!chonk_ops_moe_route(m->ops, cmd, m->sc.router_logits,
                                         l->exp_probs_b.arg, m->sc.topk_ids,
                                         m->sc.topk_w, T, n_exp, k_exp,
                                         hp->expert_weights_scale))
                    goto fail;

                double route_ms = 0.0;
                if (!chonk_metal_cmd_commit_sync(cmd, &route_ms)) goto fail;
                chonk_metal_cmd_free(cmd);
                cmd = NULL;
                if (prof) prof->moe_route_ms += route_ms;

                /* Previous MoE layer's GPU work is now 100% done; safe to unpin! */
                if (has_prev_plan) {
                    chonk_desk_unpin(m->desk, &prev_plan);
                    has_prev_plan = false;
                }

                const int32_t *ids = (const int32_t *)arg_host_ptr(m->sc.topk_ids);
                if (probe && il == 3) {
                    const float *rlog = (const float *)arg_host_ptr(m->sc.router_logits);
                    float *probs_tmp = (float *)malloc((size_t)T * n_exp * sizeof(float));
                    float *wraw_tmp  = (float *)malloc((size_t)T * k_exp * sizeof(float));
                    if (!probs_tmp || !wraw_tmp) { free(probs_tmp); free(wraw_tmp); goto fail; }
                    for (uint32_t i = 0; i < T * n_exp; i++) {
                        probs_tmp[i] = 1.0f / (1.0f + expf(-rlog[i]));
                    }
                    for (uint32_t t = 0; t < T; t++) {
                        for (uint32_t j = 0; j < k_exp; j++) {
                            int32_t e = ids[t * k_exp + j];
                            wraw_tmp[t * k_exp + j] = (e >= 0 && (uint32_t)e < n_exp)
                                                          ? probs_tmp[t * n_exp + (uint32_t)e]
                                                          : 0.0f;
                        }
                    }
                    probe("ffn_moe_probs-3", probs_tmp, NULL, T * n_exp, probe_user);
                    probe("ffn_moe_topk-3", NULL, ids, T * k_exp, probe_user);
                    probe("ffn_moe_weights-3", wraw_tmp, NULL, T * k_exp, probe_user);
                    free(probs_tmp);
                    free(wraw_tmp);
                }

                /* Deduplicate unique experts (and bucket-sort pairs for prefill T > 16). */
                uint32_t exp_cnt[512];
                memset(exp_cnt, 0, sizeof(exp_cnt));
                uint32_t uniq[CHONK_DESK_MAX_BATCH];
                uint32_t n_uniq = 0;
                for (uint32_t i = 0; i < T * k_exp; i++) {
                    uint32_t e = (uint32_t)ids[i];
                    if (e >= n_exp) {
                        fprintf(stderr, "chonk_model: OOB expert id %u\n", e);
                        goto fail;
                    }
                    if (exp_cnt[e] == 0) uniq[n_uniq++] = e;
                    exp_cnt[e]++;
                }

                const bool use_grouped = (T > 16u);
                if (use_grouped) {
                    uint32_t *g_exp   = (uint32_t *)arg_host_ptr(m->sc.grp_exp);
                    uint32_t *g_start = (uint32_t *)arg_host_ptr(m->sc.grp_start);
                    uint32_t *g_count = (uint32_t *)arg_host_ptr(m->sc.grp_count);
                    uint32_t *g_pairs = (uint32_t *)arg_host_ptr(m->sc.grp_pairs);
                    uint32_t cur_off[512];
                    uint32_t run = 0;
                    for (uint32_t a = 0; a < n_uniq; a++) {
                        uint32_t e = uniq[a];
                        g_exp[a] = e;
                        g_start[a] = run;
                        g_count[a] = exp_cnt[e];
                        cur_off[e] = run;
                        run += exp_cnt[e];
                    }
                    for (uint32_t t = 0; t < T; t++) {
                        for (uint32_t j = 0; j < k_exp; j++) {
                            uint32_t e = (uint32_t)ids[t * k_exp + j];
                            g_pairs[cur_off[e]++] = (t << 4) | j;
                        }
                    }
                }

                /* Kick off non-blocking SSD miss fetches immediately. */
                double io0 = now_ms();
                chonk_desk_plan_t dplan;
                if (chonk_desk_lookup_and_fetch(m->desk, il, uniq, n_uniq, &dplan) != 0) {
                    fprintf(stderr, "chonk_model: desk lookup failed at layer %u\n", il);
                    goto fail;
                }
                if (prof) {
                    prof->desk_hits += dplan.n_hits;
                    prof->desk_misses += dplan.n_misses;
                }

                uint64_t *offs_hit  = (uint64_t *)arg_host_ptr(m->sc.exp_offsets_hit);
                uint64_t *offs_miss = (uint64_t *)arg_host_ptr(m->sc.exp_offsets_miss);
                uint64_t *offs_all  = (uint64_t *)arg_host_ptr(m->sc.exp_offsets);
                for (uint32_t i = 0; i < n_uniq; i++) {
                    uint32_t e = uniq[i];
                    offs_hit[e] = UINT64_MAX;
                    offs_miss[e] = UINT64_MAX;
                }
                for (uint32_t i = 0; i < dplan.n_hits; i++) {
                    uint64_t off = (uint64_t)dplan.hit_slots[i] * m->slot_stride;
                    offs_hit[dplan.hit_experts[i]] = off;
                    offs_all[dplan.hit_experts[i]] = off;
                }
                for (uint32_t i = 0; i < dplan.n_misses; i++) {
                    uint64_t off = (uint64_t)dplan.miss_slots[i] * m->slot_stride;
                    offs_miss[dplan.miss_experts[i]] = off;
                    offs_all[dplan.miss_experts[i]] = off;
                }

                chonk_metal_buf_arg_t pool_arg = { m->desk_buf, 0 };

                if (dplan.n_misses == 0) {
                    /* Fast path: 100% RAM hits — encode directly into cmd and
                     * DEFER unpin until the next layer's router sync (0 extra stops!). */
                    cmd = chonk_metal_cmd_begin(m->metal, false);
                    if (!cmd) { chonk_desk_unpin(m->desk, &dplan); goto fail; }

                    /* Shared expert MUST complete before down_grouped writes pair_lat
                     * (sh_mid aliases pair_lat). */
                    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->ffn_up_shexp,
                                     m->sc.sh_mid, T, d_ff_exp, D))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!chonk_ops_relu_sqr_clamp(m->ops, cmd, m->sc.sh_mid,
                                                  m->sc.sh_mid, T * d_ff_exp, 16.0f))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!linear_auto(m->ops, cmd, m->sc.sh_mid, &l->ffn_down_shexp,
                                     m->sc.sh_out, T, D, d_ff_exp))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }

                    if (use_grouped) {
                        if (!chonk_ops_moe_mxfp4_up_grouped(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                            m->sc.exp_offsets, m->sc.grp_exp,
                                                            m->sc.grp_start, m->sc.grp_count,
                                                            m->sc.grp_pairs, m->sc.moe_mid,
                                                            n_uniq, k_exp, D_lat, d_ff_exp, 16.0f))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                        if (!chonk_ops_moe_mxfp4_down_grouped(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                              m->sc.exp_offsets, m->sc.grp_exp,
                                                              m->sc.grp_start, m->sc.grp_count,
                                                              m->sc.grp_pairs, m->sc.pair_lat,
                                                              n_uniq, k_exp, D_lat, d_ff_exp, m->up_bytes))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                        if (!chonk_ops_moe_weighted_reduce(m->ops, cmd, m->sc.pair_lat,
                                                           m->sc.topk_w, m->sc.lat_out,
                                                           T, k_exp, D_lat))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    } else {
                        if (!chonk_ops_moe_mxfp4_up(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                    m->sc.exp_offsets, m->sc.topk_ids,
                                                    m->sc.moe_mid, T, k_exp, D_lat,
                                                    d_ff_exp, 16.0f))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                        if (!chonk_ops_moe_mxfp4_down_acc(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                          m->sc.exp_offsets, m->sc.topk_ids,
                                                          m->sc.topk_w, m->sc.lat_out,
                                                          T, k_exp, D_lat, d_ff_exp, m->up_bytes))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    }

                    if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.lat_out,
                                           l->ffn_routed_norm.arg, m->sc.lat_out,
                                           T, D_lat, hp->rms_eps))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!linear_auto(m->ops, cmd, m->sc.lat_out, &l->ffn_latent_up,
                                     m->sc.routed_out, T, D, D_lat))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!chonk_ops_add(m->ops, cmd, m->sc.sh_out, m->sc.routed_out,
                                       m->sc.routed_out, T * D))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!chonk_ops_hc_write_mix(m->ops, cmd, m->sc.streams,
                                                l->hc_ffn_mix.arg, l->hc_ffn_write.arg,
                                                m->sc.routed_out, T, D))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }

                    prev_plan = dplan;
                    has_prev_plan = true;
                } else {
                    /* Desk-first GPU/SSD overlap: run shared expert + RAM hit
                     * moe_up ASYNCHRONOUSLY while SSD workers fetch misses! */
                    chonk_metal_cmd *hit_cmd = chonk_metal_cmd_begin(m->metal, false);
                    if (!hit_cmd) { chonk_desk_unpin(m->desk, &dplan); goto fail; }

                    if (!linear_auto(m->ops, hit_cmd, m->sc.cur, &l->ffn_up_shexp,
                                     m->sc.sh_mid, T, d_ff_exp, D))
                        { chonk_metal_cmd_free(hit_cmd); chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!chonk_ops_relu_sqr_clamp(m->ops, hit_cmd, m->sc.sh_mid,
                                                  m->sc.sh_mid, T * d_ff_exp, 16.0f))
                        { chonk_metal_cmd_free(hit_cmd); chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!linear_auto(m->ops, hit_cmd, m->sc.sh_mid, &l->ffn_down_shexp,
                                     m->sc.sh_out, T, D, d_ff_exp))
                        { chonk_metal_cmd_free(hit_cmd); chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (dplan.n_hits > 0) {
                        bool ok_hit = use_grouped
                            ? chonk_ops_moe_mxfp4_up_grouped(m->ops, hit_cmd, m->sc.x_lat, pool_arg,
                                                             m->sc.exp_offsets_hit, m->sc.grp_exp,
                                                             m->sc.grp_start, m->sc.grp_count,
                                                             m->sc.grp_pairs, m->sc.moe_mid,
                                                             n_uniq, k_exp, D_lat, d_ff_exp, 16.0f)
                            : chonk_ops_moe_mxfp4_up(m->ops, hit_cmd, m->sc.x_lat, pool_arg,
                                                     m->sc.exp_offsets_hit, m->sc.topk_ids,
                                                     m->sc.moe_mid, T, k_exp, D_lat,
                                                     d_ff_exp, 16.0f);
                        if (!ok_hit) { chonk_metal_cmd_free(hit_cmd); chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    }
                    if (!chonk_metal_cmd_commit_async(hit_cmd))
                        { chonk_metal_cmd_free(hit_cmd); chonk_desk_unpin(m->desk, &dplan); goto fail; }

                    int wrc = chonk_desk_wait(m->desk, &dplan);
                    double hit_gpu_ms = 0.0;
                    bool hok = chonk_metal_cmd_wait(hit_cmd, &hit_gpu_ms);
                    chonk_metal_cmd_free(hit_cmd);
                    if (prof) {
                        double wall_ov = now_ms() - io0;
                        prof->moe_shared_ms += hit_gpu_ms;
                        if (wall_ov > hit_gpu_ms) prof->moe_desk_io_ms += (wall_ov - hit_gpu_ms);
                    }
                    if (wrc != 0 || !hok) {
                        chonk_desk_unpin(m->desk, &dplan);
                        fprintf(stderr, "chonk_model: desk/overlap error at layer %u\n", il);
                        goto fail;
                    }

                    /* Phase 2: encode miss moe_up + down + tail and DEFER unpin! */
                    cmd = chonk_metal_cmd_begin(m->metal, false);
                    if (!cmd) { chonk_desk_unpin(m->desk, &dplan); goto fail; }

                    if (use_grouped) {
                        if (!chonk_ops_moe_mxfp4_up_grouped(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                            m->sc.exp_offsets_miss, m->sc.grp_exp,
                                                            m->sc.grp_start, m->sc.grp_count,
                                                            m->sc.grp_pairs, m->sc.moe_mid,
                                                            n_uniq, k_exp, D_lat, d_ff_exp, 16.0f))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                        if (!chonk_ops_moe_mxfp4_down_grouped(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                              m->sc.exp_offsets, m->sc.grp_exp,
                                                              m->sc.grp_start, m->sc.grp_count,
                                                              m->sc.grp_pairs, m->sc.pair_lat,
                                                              n_uniq, k_exp, D_lat, d_ff_exp, m->up_bytes))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                        if (!chonk_ops_moe_weighted_reduce(m->ops, cmd, m->sc.pair_lat,
                                                           m->sc.topk_w, m->sc.lat_out,
                                                           T, k_exp, D_lat))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    } else {
                        if (!chonk_ops_moe_mxfp4_up(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                    m->sc.exp_offsets_miss, m->sc.topk_ids,
                                                    m->sc.moe_mid, T, k_exp, D_lat,
                                                    d_ff_exp, 16.0f))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                        if (!chonk_ops_moe_mxfp4_down_acc(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                          m->sc.exp_offsets, m->sc.topk_ids,
                                                          m->sc.topk_w, m->sc.lat_out,
                                                          T, k_exp, D_lat, d_ff_exp, m->up_bytes))
                            { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    }
                    if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.lat_out,
                                           l->ffn_routed_norm.arg, m->sc.lat_out,
                                           T, D_lat, hp->rms_eps))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!linear_auto(m->ops, cmd, m->sc.lat_out, &l->ffn_latent_up,
                                     m->sc.routed_out, T, D, D_lat))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!chonk_ops_add(m->ops, cmd, m->sc.sh_out, m->sc.routed_out,
                                       m->sc.routed_out, T * D))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }
                    if (!chonk_ops_hc_write_mix(m->ops, cmd, m->sc.streams,
                                                l->hc_ffn_mix.arg, l->hc_ffn_write.arg,
                                                m->sc.routed_out, T, D))
                        { chonk_desk_unpin(m->desk, &dplan); goto fail; }

                    prev_plan = dplan;
                    has_prev_plan = true;
                }
            }
        }

        if (probe && (il <= 3 || il == hp->block_count - 1)) {
            if (!sync_and_reset_cmd(m, &cmd, NULL)) goto fail;
            char pname[32];
            snprintf(pname, sizeof(pname), "l_out-%u", il);
            probe(pname, (const float *)arg_host_ptr(m->sc.streams), NULL,
                  T * 3u * D, probe_user);
        }
    }

    if (compute_logits) {
        chonk_metal_buf_arg_t last_streams = m->sc.streams;
        last_streams.offset += (size_t)(T - 1u) * 3u * D * sizeof(float);
        if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, last_streams,
                                       m->hc_head_read.arg, m->output_norm.arg,
                                       m->sc.result_norm, 1, D, hp->rms_eps))
            goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (!linear_auto(m->ops, cmd, m->sc.result_norm, &m->output_weight,
                         m->sc.logits_out, 1, hp->vocab_size, D))
            goto fail;
    }

    double tail_ms = 0.0;
    if (!chonk_metal_cmd_commit_sync(cmd, &tail_ms)) goto fail;
    chonk_metal_cmd_free(cmd);
    cmd = NULL;
    if (has_prev_plan) {
        chonk_desk_unpin(m->desk, &prev_plan);
        has_prev_plan = false;
    }
    if (prof && compute_logits) prof->lm_head_ms += tail_ms;

    if (compute_logits) {
        const float *rn = (const float *)arg_host_ptr(m->sc.result_norm);
        const float *lg = (const float *)arg_host_ptr(m->sc.logits_out);
        for (uint32_t i = 0; i < hp->vocab_size; i++) {
            if (!isfinite(lg[i])) {
                fprintf(stderr, "chonk_model_forward: NaN/Inf at logit[%u] (pos=%u)\n",
                        i, pos0 + T - 1u);
                return -1;
            }
        }
        if (probe) {
            probe("result_norm", rn, NULL, D, probe_user);
            probe("result_output", lg, NULL, hp->vocab_size, probe_user);
        }
        if (out_logits_last) {
            memcpy(out_logits_last, lg, (size_t)hp->vocab_size * sizeof(float));
        }
    }

    m->seq_pos += T;
    if (prof) {
        prof->n_tokens += T;
        prof->total_ms += (now_ms() - t_chunk0);
    }
    return 0;

fail:
    if (cmd) chonk_metal_cmd_free(cmd);
    if (has_prev_plan) chonk_desk_unpin(m->desk, &prev_plan);
    return -1;
}

int chonk_model_forward(chonk_model_t         *m,
                        const int32_t         *tokens,
                        uint32_t               n_tokens,
                        float                 *out_logits_last,
                        chonk_model_probe_fn   probe,
                        void                  *probe_user,
                        chonk_model_profile_t *prof) {
    if (!m || !tokens || n_tokens == 0) return -1;
    uint32_t off = 0;
    while (off < n_tokens) {
        uint32_t chunk = n_tokens - off;
        if (chunk > m->max_batch_tokens) chunk = m->max_batch_tokens;
        bool is_last = (off + chunk == n_tokens);
        if (forward_chunk(m, tokens + off, chunk, is_last,
                          is_last ? out_logits_last : NULL,
                          probe, probe_user, prof) != 0) {
            return -1;
        }
        off += chunk;
    }
    return 0;
}

const chonk_hparams_t *chonk_model_hparams(const chonk_model_t *m) {
    return m ? &m->hp : NULL;
}

uint32_t chonk_model_seq_pos(const chonk_model_t *m) {
    return m ? m->seq_pos : 0;
}

int chonk_model_desk_stats(const chonk_model_t *m, chonk_desk_stats_t *out) {
    if (!m || !m->desk || !out) return -1;
    return chonk_desk_get_stats(m->desk, out);
}

void chonk_model_mem_bytes(const chonk_model_t *m,
                           uint64_t            *staff_bytes,
                           uint64_t            *desk_bytes,
                           uint64_t            *kv_state_bytes,
                           uint64_t            *scratch_bytes) {
    if (!m) return;
    uint32_t n_slabs = m->kv_pool ? chonk_kv_pool_n_slabs(m->kv_pool) : 0u;
    if (staff_bytes) *staff_bytes = m->staff_bytes;
    if (desk_bytes) *desk_bytes = m->desk_bytes;
    if (kv_state_bytes) *kv_state_bytes = m->gdp_state_bytes + (uint64_t)n_slabs * m->kv_slab_bytes;
    if (scratch_bytes) *scratch_bytes = m->scratch_bytes;
}
