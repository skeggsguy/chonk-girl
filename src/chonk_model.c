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
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif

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
    chonk_metal_buf_arg_t slot_ids;
    chonk_metal_buf_arg_t slot_pos;
    chonk_metal_buf_arg_t gdp_slot_ids;
    chonk_metal_buf_arg_t gdp_row_off;
    chonk_metal_buf_arg_t gdp_row_cnt;
    chonk_metal_buf_arg_t gdp_snap_off;

    chonk_metal_buf_arg_t result_norm;
    chonk_metal_buf_arg_t logits_out;
    chonk_metal_buf_arg_t logit_stats_partials;
    chonk_metal_buf_arg_t logit_stats;
    chonk_metal_buf_arg_t ind_meta;     /* uint32[2]: [0]=miss_layer, [1]=zero_to_idx */
    chonk_metal_buf_arg_t all_topk_ids; /* int32[CHONK_MAX_LAYERS * 8 * k_exp] */
} chonk_scratch_t;

#define CHONK_IND_MAX_DISPATCHES 2048u

#define CHONK_IDX_SCORES_CAP_FLOATS (4u * 1024u * 1024u) /* 16 MiB fixed cap */

struct chonk_model {
    chonk_hparams_t    hp;
    chonk_metal_ctx   *metal;
    chonk_ops_ctx     *ops;

    uint32_t n_slots;
    uint32_t max_seq_len;
    uint32_t max_batch_tokens;
    uint32_t slot_seq_pos[CHONK_MAX_SLOTS];
    uint32_t slot_pages_alloc[CHONK_MAX_SLOTS];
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
    chonk_metal_buffer *desk_gpu_offs_buf; /* uint64[block_count * n_expert] */
    chonk_metal_buffer *ind_args_buf;      /* uint32[CHONK_IND_MAX_DISPATCHES * 3] */
    double              gpu_direct_miss_ema; /* adaptive window EMA of miss layers/step */
    chonk_desk_t       *desk;
    int                 drive_fds[2][CHONK_DESK_MAX_SPLITS];
    uint32_t            n_splits;
    bool                shutting_down;

    /* Lazy-slab paged Q8_0 KV pool + slot-major GDP recurrent state. */
    chonk_kv_pool_t      *kv_pool;
    chonk_metal_buffer   *kv_slabs[CHONK_KV_MAX_SLABS];
    chonk_metal_buffer   *kv_slab_ptrs_buf;  /* uint64_t[32] GPU addresses */
    chonk_metal_buffer   *kv_page_table_buf; /* uint32_t[n_slots * max_pages] */
    uint32_t              kv_max_pages;
    uint64_t              kv_slab_bytes;
    uint64_t              kv_layer_stride;
    uint64_t              kv_k_bytes_per_layer;
    uint64_t              kv_v_bytes_per_layer;
    uint64_t              kv_k_row_bytes;
    uint64_t              kv_v_row_bytes;
    uint64_t              kv_idx_row_bytes;

    chonk_metal_buffer   *gdp_state_buf;
    size_t                gdp_state_bytes;
    size_t                gdp_slot_stride_bytes; /* per-slot contiguous FP32 GDP bytes */
    chonk_metal_buf_arg_t gdp_conv[CHONK_MAX_LAYERS];
    chonk_metal_buf_arg_t gdp_state[CHONK_MAX_LAYERS];

    /* Aliased scratch buffer (< 300 MiB @ ubatch=1024). */
    chonk_metal_buffer *scratch_buf;
    size_t              scratch_bytes;
    chonk_scratch_t     sc;

    /* Dedicated persistent streams buffer for layer-preemptible prefill (multi-slot). */
    chonk_metal_buffer *pf_streams_buf;
    size_t              pf_streams_bytes;
    struct {
        bool     active;
        uint32_t n_slots;
        uint32_t slots[CHONK_MAX_SLOTS];
        uint32_t row_cnt[CHONK_MAX_SLOTS];
        uint32_t pos0[CHONK_MAX_SLOTS];
        uint32_t T;
        uint32_t next_layer;
        uint8_t  compute_logits[CHONK_MAX_SLOTS];
        uint8_t  with_mtp[CHONK_MAX_SLOTS];
    } pf;

    /* Native MTP Layer 40 (optional; 0 bytes when cfg->mtp_path == NULL). */
    struct {
        bool                  enabled;
        uint32_t              layer_idx;
        uint32_t              d_ff_exp;
        uint32_t              up_bytes;
        chonk_metal_buffer   *staff_buf;
        size_t                staff_bytes;
        chonk_metal_buffer   *exps_buf;
        size_t                exps_bytes;
        chonk_metal_buffer   *exp_offsets_buf;

        chonk_weight_t        enorm;
        chonk_weight_t        hnorm;
        chonk_weight_t        eh_proj;
        chonk_weight_t        shared_head_norm;
        chonk_layer_w_t       layer;

        /* 1-layer lazy-slab Q8_0 KV pool for blk.40 (~42.5 MiB/slab, per-slot page table). */
        chonk_kv_pool_t      *kv_pool;
        chonk_metal_buffer   *kv_slabs[CHONK_KV_MAX_SLABS];
        chonk_metal_buffer   *kv_slab_ptrs_buf;
        chonk_metal_buffer   *kv_page_table_buf; /* uint32_t[n_slots * kv_max_pages] */
        uint32_t              kv_pages_alloc[CHONK_MAX_SLOTS];
        uint64_t              kv_slab_bytes;

        /* Zero-replay GDP snapshots (CHONK_MTP_MAX_K * 30.2 MiB = 121 MiB). */
        chonk_metal_buffer   *gdp_snap_buf;
        size_t                gdp_snap_bytes;
        size_t                conv_layer_bytes;
        size_t                state_layer_bytes;
        chonk_metal_buf_arg_t gdp_conv_snaps[CHONK_MAX_LAYERS];
        chonk_metal_buf_arg_t gdp_state_snaps[CHONK_MAX_LAYERS];

        /* MTP-specific scratch tensors (h_in, eh_cat, x, res). */
        chonk_metal_buffer   *scratch_buf;
        size_t                scratch_bytes;
        chonk_metal_buf_arg_t sc_h_in;
        chonk_metal_buf_arg_t sc_eh_cat;
        chonk_metal_buf_arg_t sc_x;
        chonk_metal_buf_arg_t sc_res;

        /* Host hidden-state handoff between trunk and Layer 40 (per-slot pending_h!). */
        float                *pending_h; /* [n_slots * D] */
        float                *verify_h;  /* [CHONK_MTP_BATCH_MAX_T * D] */
        uint32_t              verify_slot;
        uint32_t              verify_pos0;
        uint32_t              verify_n_draft;
        /* Ragged batched verify metadata (B <= CHONK_MAX_SLOTS, T <= 8, sum(nd) <= 4). */
        uint32_t              verify_b_count;
        uint32_t              verify_b_slots[CHONK_MAX_SLOTS];
        uint32_t              verify_b_pos0[CHONK_MAX_SLOTS];
        uint32_t              verify_b_row_off[CHONK_MAX_SLOTS];
        uint32_t              verify_b_n_draft[CHONK_MAX_SLOTS];
        uint32_t              verify_b_snap_off[CHONK_MAX_SLOTS];
    } mtp;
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

static bool linear_auto_relu_sqr(chonk_ops_ctx *ops, chonk_metal_cmd *cmd,
                                 chonk_metal_buf_arg_t x, const chonk_weight_t *w,
                                 chonk_metal_buf_arg_t y,
                                 uint32_t T, uint32_t N, uint32_t K,
                                 float relu_clamp) {
    if (w->type == CHONK_TYPE_Q8_0) {
        return chonk_ops_linear_q8_0_act(ops, cmd, x, w->arg, y, T, N, K, relu_clamp);
    }
    if (!linear_auto(ops, cmd, x, w, y, T, N, K)) return false;
    chonk_metal_cmd_barrier(cmd);
    return chonk_ops_relu_sqr_clamp(ops, cmd, y, y, T * N, relu_clamp);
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

static uint64_t mtp_fixed_bytes(const chonk_model_t *m) {
    if (!m || !m->mtp.enabled) return 0;
    uint32_t mtp_slabs = m->mtp.kv_pool ? chonk_kv_pool_n_slabs(m->mtp.kv_pool) : 0u;
    return (uint64_t)m->mtp.staff_bytes + (uint64_t)m->mtp.exps_bytes +
           (uint64_t)m->mtp.gdp_snap_bytes + (uint64_t)m->mtp.scratch_bytes +
           (uint64_t)mtp_slabs * m->mtp.kv_slab_bytes;
}

/* Host RAM reserved for macOS + user apps (keeps footprint <= total_mem - 22 GiB;
 * on a 64 GiB Mac this caps the server at 42 GiB so desk lends cleanly past ~11 KV slabs). */
#define CHONK_HOST_MEM_RESERVE_BYTES ((uint64_t)22u * 1024u * 1024u * 1024u)

static void kv_update_desk_lending(chonk_model_t *m) {
    if (!m || !m->desk || m->shutting_down || m->slot_stride == 0) return;
    uint32_t n_slabs = m->kv_pool ? chonk_kv_pool_n_slabs(m->kv_pool) : 0u;
    uint64_t kv_live = (uint64_t)n_slabs * m->kv_slab_bytes;
    uint64_t total_mem = host_mem_bytes();
    uint64_t reserve = CHONK_HOST_MEM_RESERVE_BYTES;
    uint64_t fixed = m->staff_bytes + m->gdp_state_bytes + m->scratch_bytes +
                     kv_live + mtp_fixed_bytes(m);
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
    /* Shrink desk FIRST if needed so peak footprint stays <= total_mem - reserve. */
    uint32_t cur_slabs = m->kv_pool ? chonk_kv_pool_n_slabs(m->kv_pool) : 0u;
    uint64_t next_kv = (uint64_t)(cur_slabs + 1u) * m->kv_slab_bytes;
    uint64_t total_mem = host_mem_bytes();
    uint64_t reserve = CHONK_HOST_MEM_RESERVE_BYTES;
    uint64_t fixed = m->staff_bytes + m->gdp_state_bytes + m->scratch_bytes +
                     next_kv + mtp_fixed_bytes(m);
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

    m->kv_k_row_bytes       = k_row;
    m->kv_v_row_bytes       = v_row;
    m->kv_idx_row_bytes     = idx_row;
    m->kv_k_bytes_per_layer = slab_tokens * k_row;
    m->kv_v_bytes_per_layer = slab_tokens * v_row;
    m->kv_layer_stride      = CHONK_ALIGN_UP(
        m->kv_k_bytes_per_layer + m->kv_v_bytes_per_layer + slab_tokens * idx_row, 16384u);
    m->kv_slab_bytes = (uint64_t)m->n_mqa_layers * m->kv_layer_stride;
    m->kv_max_pages  = (m->max_seq_len + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
    if (m->kv_max_pages == 0) m->kv_max_pages = 1;

    size_t pt_bytes = CHONK_ALIGN_UP((size_t)m->n_slots * m->kv_max_pages * sizeof(uint32_t), 256u);
    m->kv_slab_ptrs_buf = chonk_buf_new(m->metal, CHONK_KV_MAX_SLABS * sizeof(uint64_t));
    m->kv_page_table_buf = chonk_buf_new(m->metal, pt_bytes);
    if (!m->kv_slab_ptrs_buf || !m->kv_page_table_buf) return -1;
    if (!chonk_metal_residency_add(m->metal, m->kv_slab_ptrs_buf) ||
        !chonk_metal_residency_add(m->metal, m->kv_page_table_buf)) return -1;
    memset(chonk_buf_ptr(m->kv_slab_ptrs_buf), 0, CHONK_KV_MAX_SLABS * sizeof(uint64_t));
    memset(chonk_buf_ptr(m->kv_page_table_buf), 0, pt_bytes);

    chonk_kv_slab_callbacks_t cbs = {
        .slab_alloc = kv_slab_alloc_cb,
        .slab_free  = kv_slab_free_cb,
        .ctx        = m,
    };
    m->kv_pool = chonk_kv_pool_create(&cbs, CHONK_KV_MIN_WARM_SLABS);
    if (!m->kv_pool) return -1;
    /* Cap at 22 slabs = 1,441,792 tokens (1.4M unified pool). */
    chonk_kv_pool_set_max_slabs(m->kv_pool, CHONK_KV_DEFAULT_MAX_SLABS);

    /* Slot-major GDP recurrent state buffer (30.2 MiB/slot x n_slots). */
    const size_t H = hp->ssm_group_count;
    const size_t D = hp->ssm_state_size;
    const size_t V = hp->ssm_inner_size / H;
    const size_t R = 3u;
    const size_t C = H * (D + R * (D + V));
    const size_t conv_bytes = 3u * C * sizeof(float);
    const size_t state_bytes = H * V * D * sizeof(float);

    size_t per_slot = 0;
    for (uint32_t i = 0; i < m->n_recr_layers; i++) {
        (void)bump_alloc(NULL, &per_slot, conv_bytes);
        (void)bump_alloc(NULL, &per_slot, state_bytes);
    }
    m->gdp_slot_stride_bytes = CHONK_ALIGN_UP(per_slot, 256u);
    size_t total = CHONK_ALIGN_UP((size_t)m->n_slots * m->gdp_slot_stride_bytes, 16384u);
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
 * 1.4M context (idx_scores capped at 16 MiB with sub-chunked indexer). */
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
        /* Persistent across GDP/MQA so Shortcut-MoE pre-attention routing (R3-12)
         * can kick off NVMe SSD fetches BEFORE GDP/MQA runs! (+8.16 MiB @ T=2048). */
        m->sc.topk_ids         = bump_alloc(b, &base, T * k_exp * sizeof(int32_t));
        m->sc.topk_w           = bump_alloc(b, &base, T * k_exp * sizeof(float));
        m->sc.x_lat            = bump_alloc(b, &base, T * D_lat * sizeof(float));
        m->sc.exp_offsets      = bump_alloc(b, &base, n_exp * sizeof(uint64_t));
        m->sc.exp_offsets_hit  = bump_alloc(b, &base, n_exp * sizeof(uint64_t));
        m->sc.exp_offsets_miss = bump_alloc(b, &base, n_exp * sizeof(uint64_t));
        const size_t max_tiles = n_exp + (T * k_exp + 63u) / 64u;
        m->sc.grp_exp          = bump_alloc(b, &base, max_tiles * sizeof(uint32_t));
        m->sc.grp_start        = bump_alloc(b, &base, max_tiles * sizeof(uint32_t));
        m->sc.grp_count        = bump_alloc(b, &base, max_tiles * sizeof(uint32_t));
        m->sc.grp_pairs        = bump_alloc(b, &base, T * k_exp * sizeof(uint32_t));
        m->sc.slot_ids         = bump_alloc(b, &base, CHONK_MAX_SLOTS * sizeof(uint32_t));
        m->sc.slot_pos         = bump_alloc(b, &base, CHONK_MAX_SLOTS * sizeof(uint32_t));
        m->sc.gdp_slot_ids     = bump_alloc(b, &base, CHONK_MAX_SLOTS * sizeof(uint32_t));
        m->sc.gdp_row_off      = bump_alloc(b, &base, CHONK_MAX_SLOTS * sizeof(uint32_t));
        m->sc.gdp_row_cnt      = bump_alloc(b, &base, CHONK_MAX_SLOTS * sizeof(uint32_t));
        m->sc.gdp_snap_off     = bump_alloc(b, &base, CHONK_MAX_SLOTS * sizeof(uint32_t));
        size_t rn_rows         = m->mtp.enabled ? T : (m->n_slots > 1u ? m->n_slots : 1u);
        size_t lg_rows         = m->mtp.enabled ? CHONK_MTP_BATCH_MAX_T : 1u;
        if (m->n_slots > lg_rows) lg_rows = m->n_slots;
        m->sc.result_norm          = bump_alloc(b, &base, rn_rows * D * sizeof(float));
        m->sc.logits_out           = bump_alloc(b, &base, lg_rows * (size_t)hp->vocab_size * sizeof(float));
        m->sc.logit_stats_partials = bump_alloc(b, &base, lg_rows * CHONK_LOGIT_STATS_P * sizeof(chonk_logit_stat_t));
        m->sc.logit_stats          = bump_alloc(b, &base, lg_rows * sizeof(chonk_logit_stat_t));
        m->sc.ind_meta             = bump_alloc(b, &base, 4u * sizeof(uint32_t));
        m->sc.all_topk_ids         = bump_alloc(b, &base, (size_t)hp->block_count * CHONK_MTP_BATCH_MAX_T * k_exp * sizeof(int32_t));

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
        m->sc.lat_out       = bump_alloc(b, &ov_moe, T * D_lat * sizeof(float));
        m->sc.sh_out        = bump_alloc(b, &ov_moe, T * D * sizeof(float));
        m->sc.routed_out    = bump_alloc(b, &ov_moe, T * D * sizeof(float));
        /* R4-5: T>=16 MoE GEMM stores moe_mid in FP16 (2x less DRAM & -110 MiB scratch!),
         * while T<=15 decode keeps FP32 moe_mid (<=1.6 MiB). */
        size_t moe_mid_fp16 = T * k_exp * (size_t)max_exp_ff * sizeof(uint16_t);
        size_t moe_mid_dec  = 16u * k_exp * (size_t)max_exp_ff * sizeof(float);
        size_t moe_mid_sz   = (moe_mid_fp16 > moe_mid_dec) ? moe_mid_fp16 : moe_mid_dec;
        m->sc.moe_mid       = bump_alloc(b, &ov_moe, moe_mid_sz);
        /* Keep sh_mid and pair_lat disjoint so shared FFN & routed MoE run concurrently! */
        m->sc.sh_mid   = bump_alloc(b, &ov_moe, T * (size_t)max_exp_ff * sizeof(float));
        m->sc.pair_lat = bump_alloc(b, &ov_moe, T * k_exp * D_lat * sizeof(float));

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
    if (m->n_slots > 1u) {
        size_t pf_sz = CHONK_ALIGN_UP(T * 3u * D * sizeof(float), 16384u);
        m->pf_streams_buf = chonk_buf_new(m->metal, pf_sz);
        if (!m->pf_streams_buf) return -1;
        if (!chonk_metal_residency_add(m->metal, m->pf_streams_buf)) return -1;
        m->pf_streams_bytes = pf_sz;
        m->scratch_bytes += pf_sz;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Native MTP Layer 40 loader & 1-layer lazy-slab KV pool              */
/* ------------------------------------------------------------------ */

static int mtp_kv_slab_alloc_cb(uint32_t slab_idx, void *ctx) {
    chonk_model_t *m = (chonk_model_t *)ctx;
    if (!m || slab_idx >= CHONK_KV_MAX_SLABS || m->mtp.kv_slabs[slab_idx] != NULL) {
        return CHONK_KV_EINVAL;
    }
    /* Shrink desk FIRST if needed to preserve host RAM reserve. */
    uint32_t trunk_slabs = m->kv_pool ? chonk_kv_pool_n_slabs(m->kv_pool) : 0u;
    uint32_t mtp_slabs   = m->mtp.kv_pool ? chonk_kv_pool_n_slabs(m->mtp.kv_pool) : 0u;
    uint64_t total_mem   = host_mem_bytes();
    uint64_t reserve     = CHONK_HOST_MEM_RESERVE_BYTES;
    uint64_t fixed       = m->staff_bytes + m->gdp_state_bytes + m->scratch_bytes +
                           (uint64_t)trunk_slabs * m->kv_slab_bytes +
                           (uint64_t)m->mtp.staff_bytes + (uint64_t)m->mtp.exps_bytes +
                           (uint64_t)m->mtp.gdp_snap_bytes + (uint64_t)m->mtp.scratch_bytes +
                           (uint64_t)(mtp_slabs + 1u) * m->mtp.kv_slab_bytes;
    if (m->desk && m->slot_stride > 0) {
        uint64_t avail = (total_mem > reserve + fixed) ? (total_mem - reserve - fixed) : 0u;
        uint32_t active = (uint32_t)(avail / m->slot_stride);
        if (active < m->hp.n_expert) active = m->hp.n_expert;
        if (active > m->desk_max_slots) active = m->desk_max_slots;
        (void)chonk_desk_set_active_slots(m->desk, active);
    }

    chonk_metal_buffer *buf = chonk_buf_new(m->metal, (size_t)m->mtp.kv_slab_bytes);
    if (!buf) return CHONK_KV_ENOMEM;
    if (!chonk_metal_residency_add(m->metal, buf) ||
        !chonk_metal_residency_commit(m->metal)) {
        chonk_buf_free(buf);
        return CHONK_KV_ENOMEM;
    }
    m->mtp.kv_slabs[slab_idx] = buf;
    uint64_t *ptrs = (uint64_t *)chonk_buf_ptr(m->mtp.kv_slab_ptrs_buf);
    ptrs[slab_idx] = chonk_buf_gpu_addr(buf);
    return CHONK_KV_OK;
}

static void mtp_kv_slab_free_cb(uint32_t slab_idx, void *ctx) {
    chonk_model_t *m = (chonk_model_t *)ctx;
    if (!m || slab_idx >= CHONK_KV_MAX_SLABS) return;
    if (m->mtp.kv_slab_ptrs_buf) {
        uint64_t *ptrs = (uint64_t *)chonk_buf_ptr(m->mtp.kv_slab_ptrs_buf);
        ptrs[slab_idx] = 0;
    }
    if (m->mtp.kv_slabs[slab_idx]) {
        chonk_buf_free(m->mtp.kv_slabs[slab_idx]);
        m->mtp.kv_slabs[slab_idx] = NULL;
    }
    kv_update_desk_lending(m);
}

static int load_mtp_layer(chonk_model_t *m, const char *mtp_path) {
    chonk_gguf_t *gm = NULL;
    staff_planner_t plan = {0};
    int fd = -1;

    if (chonk_gguf_open(mtp_path, &gm) != 0) {
        fprintf(stderr, "chonk_model_load: mtp gguf open failed: %s\n",
                chonk_gguf_last_error());
        return -1;
    }
    const uint32_t il = m->hp.block_count; /* 40 */
    if (gm->hparams.block_count <= il ||
        gm->hparams.n_embd != m->hp.n_embd ||
        gm->hparams.vocab_size != m->hp.vocab_size) {
        fprintf(stderr, "chonk_model_load: incompatible MTP GGUF (blocks=%u embd=%u vocab=%u)\n",
                gm->hparams.block_count, gm->hparams.n_embd, gm->hparams.vocab_size);
        goto fail;
    }
    m->mtp.layer_idx = il;
    m->mtp.d_ff_exp  = gm->hparams.exp_ffn_length[il];
    if (m->mtp.d_ff_exp == 0) m->mtp.d_ff_exp = 4096u;

    fd = open(gm->split_paths[0], O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "chonk_model_load: open MTP '%s': %s\n",
                gm->split_paths[0], strerror(errno));
        goto fail;
    }
    (void)fcntl(fd, F_NOCACHE, 1);

    /* Plan blk.40 dense staff (~98 MiB). Reuses trunk's token_embd & output.weight! */
    chonk_layer_w_t *l = &m->mtp.layer;
    l->is_recr = false;
    l->has_ffn = true;
    l->is_moe  = true;
    l->recr_idx = -1;
    l->mqa_idx  = 0;

    plan_add_blk(&plan, gm, il, "nextn.enorm.weight",            &m->mtp.enorm);
    plan_add_blk(&plan, gm, il, "nextn.hnorm.weight",            &m->mtp.hnorm);
    plan_add_blk(&plan, gm, il, "nextn.eh_proj.weight",          &m->mtp.eh_proj);
    plan_add_blk(&plan, gm, il, "nextn.shared_head_norm.weight", &m->mtp.shared_head_norm);

    plan_add_blk(&plan, gm, il, "attn_norm.weight",       &l->attn_norm);
    plan_add_blk(&plan, gm, il, "attn_q.weight",          &l->wq);
    plan_add_blk(&plan, gm, il, "attn_k.weight",          &l->wk);
    plan_add_blk(&plan, gm, il, "attn_v.weight",          &l->wv);
    plan_add_blk(&plan, gm, il, "attn_output.weight",     &l->wo);
    plan_add_blk(&plan, gm, il, "indexer.q_norm.weight",  &l->idx_q_norm);
    plan_add_blk(&plan, gm, il, "indexer.q_norm.bias",    &l->idx_q_norm_b);
    plan_add_blk(&plan, gm, il, "indexer.k_norm.weight",  &l->idx_k_norm);
    plan_add_blk(&plan, gm, il, "indexer.k_norm.bias",    &l->idx_k_norm_b);
    plan_add_blk(&plan, gm, il, "indexer.attn_q_b.weight",&l->idx_attn_q_b);
    plan_add_blk(&plan, gm, il, "indexer.attn_k.weight",  &l->idx_attn_k);
    plan_add_blk(&plan, gm, il, "indexer.proj.weight",    &l->idx_proj);

    plan_add_blk(&plan, gm, il, "ffn_norm.weight",        &l->ffn_norm);
    plan_add_blk(&plan, gm, il, "ffn_pre_exp_norm.weight",&l->ffn_pre_exp_norm);
    plan_add_blk(&plan, gm, il, "ffn_gate_inp.weight",    &l->ffn_gate_inp);
    plan_add_blk(&plan, gm, il, "exp_probs_b.bias",       &l->exp_probs_b);
    plan_add_blk(&plan, gm, il, "ffn_latent_down.weight", &l->ffn_latent_down);
    plan_add_blk(&plan, gm, il, "ffn_latent_up.weight",   &l->ffn_latent_up);
    plan_add_blk(&plan, gm, il, "ffn_routed_norm.weight", &l->ffn_routed_norm);
    plan_add_blk(&plan, gm, il, "ffn_up_shexp.weight",    &l->ffn_up_shexp);
    plan_add_blk(&plan, gm, il, "ffn_down_shexp.weight",  &l->ffn_down_shexp);
    if (plan.failed || plan.n_chunks != 1u) {
        fprintf(stderr, "chonk_model_load: MTP dense staff plan failed\n");
        goto fail;
    }

    size_t staff_sz = CHONK_ALIGN_UP(plan.chunk_sizes[0], 16384u);
    m->mtp.staff_buf = chonk_buf_new(m->metal, staff_sz);
    if (!m->mtp.staff_buf || !chonk_metal_residency_add(m->metal, m->mtp.staff_buf)) goto fail;
    m->mtp.staff_bytes = staff_sz;
    for (size_t i = 0; i < plan.count; i++) {
        const staff_plan_entry_t *e = &plan.entries[i];
        uint8_t *dst_ptr = (uint8_t *)chonk_buf_ptr(m->mtp.staff_buf) + e->buf_off;
        if (pread_full_fd(fd, dst_ptr, (size_t)e->t->nbytes, e->t->file_offset) != 0) {
            fprintf(stderr, "chonk_model_load: MTP pread '%s' failed\n", e->t->name);
            goto fail;
        }
        e->dst->arg.buf    = m->mtp.staff_buf;
        e->dst->arg.offset = e->buf_off;
        e->dst->type       = e->t->type;
        e->dst->nbytes     = e->t->nbytes;
    }
    free(plan.entries);
    plan.entries = NULL;

    /* Pin all 512 blk.40 MXFP4 routed experts in RAM interleaved [up | down]
     * per slot_stride (1.59 GiB total => ZERO SSD I/O and ZERO CPU sync!). */
    char up_name[96], dn_name[96];
    snprintf(up_name, sizeof(up_name), "blk.%u.ffn_up_exps.weight", il);
    snprintf(dn_name, sizeof(dn_name), "blk.%u.ffn_down_exps.weight", il);
    const chonk_tensor_t *t_up = chonk_gguf_find_tensor(gm, up_name);
    const chonk_tensor_t *t_dn = chonk_gguf_find_tensor(gm, dn_name);
    if (!t_up || !t_dn || t_up->type != CHONK_TYPE_MXFP4 || t_dn->type != CHONK_TYPE_MXFP4) {
        fprintf(stderr, "chonk_model_load: missing/bad MTP MXFP4 experts\n");
        goto fail;
    }
    uint32_t up_b = m->mtp.d_ff_exp * (m->hp.moe_latent_size / 32u) * 17u;
    uint32_t dn_b = m->hp.moe_latent_size * (m->mtp.d_ff_exp / 32u) * 17u;
    m->mtp.up_bytes = up_b;
    size_t stride = CHONK_ALIGN_UP((size_t)up_b + (size_t)dn_b, 16384u);
    size_t exps_sz = CHONK_ALIGN_UP((size_t)m->hp.n_expert * stride, 16384u);

    m->mtp.exps_buf = chonk_buf_new(m->metal, exps_sz);
    if (!m->mtp.exps_buf || !chonk_metal_residency_add(m->metal, m->mtp.exps_buf)) goto fail;
    m->mtp.exps_bytes = exps_sz;

    uint8_t *ebase = (uint8_t *)chonk_buf_ptr(m->mtp.exps_buf);
    for (uint32_t e = 0; e < m->hp.n_expert; e++) {
        uint8_t *slot = ebase + (size_t)e * stride;
        if (pread_full_fd(fd, slot, up_b, t_up->file_offset + (uint64_t)e * up_b) != 0 ||
            pread_full_fd(fd, slot + up_b, dn_b, t_dn->file_offset + (uint64_t)e * dn_b) != 0) {
            fprintf(stderr, "chonk_model_load: MTP expert %u pread failed\n", e);
            goto fail;
        }
    }

    m->mtp.exp_offsets_buf = chonk_buf_new(m->metal,
                                           CHONK_ALIGN_UP((size_t)m->hp.n_expert * sizeof(uint64_t), 256u));
    if (!m->mtp.exp_offsets_buf ||
        !chonk_metal_residency_add(m->metal, m->mtp.exp_offsets_buf)) goto fail;
    uint64_t *eoffs = (uint64_t *)chonk_buf_ptr(m->mtp.exp_offsets_buf);
    for (uint32_t e = 0; e < m->hp.n_expert; e++) {
        eoffs[e] = (uint64_t)e * (uint64_t)stride;
    }

    /* 1-layer lazy-slab Q8_0 KV pool for blk.40 (~42.5 MiB/slab, 0 MiB at load, per-slot page table). */
    m->mtp.kv_slab_bytes = m->kv_layer_stride;
    m->mtp.kv_slab_ptrs_buf = chonk_buf_new(m->metal, CHONK_KV_MAX_SLABS * sizeof(uint64_t));
    size_t mtp_ptab_bytes = (size_t)m->n_slots * (size_t)m->kv_max_pages * sizeof(uint32_t);
    m->mtp.kv_page_table_buf = chonk_buf_new(m->metal, CHONK_ALIGN_UP(mtp_ptab_bytes, 256u));
    if (!m->mtp.kv_slab_ptrs_buf || !m->mtp.kv_page_table_buf ||
        !chonk_metal_residency_add(m->metal, m->mtp.kv_slab_ptrs_buf) ||
        !chonk_metal_residency_add(m->metal, m->mtp.kv_page_table_buf)) goto fail;
    memset(chonk_buf_ptr(m->mtp.kv_slab_ptrs_buf), 0, CHONK_KV_MAX_SLABS * sizeof(uint64_t));
    memset(chonk_buf_ptr(m->mtp.kv_page_table_buf), 0, mtp_ptab_bytes);

    chonk_kv_slab_callbacks_t mtp_cbs = {
        .slab_alloc = mtp_kv_slab_alloc_cb,
        .slab_free  = mtp_kv_slab_free_cb,
        .ctx        = m,
    };
    m->mtp.kv_pool = chonk_kv_pool_create(&mtp_cbs, 0u);
    if (!m->mtp.kv_pool) goto fail;
    /* Cap at 22 slabs = 1,441,792 tokens (1.4M unified pool). */
    chonk_kv_pool_set_max_slabs(m->mtp.kv_pool, CHONK_KV_DEFAULT_MAX_SLABS);

    /* Zero-replay GDP snapshots (CHONK_MTP_MAX_K * 30.2 MiB = 121 MiB). */
    const size_t H = m->hp.ssm_group_count;
    const size_t D_s = m->hp.ssm_state_size;
    const size_t V = m->hp.ssm_inner_size / H;
    const size_t R = 3u;
    const size_t C = H * (D_s + R * (D_s + V));
    m->mtp.conv_layer_bytes  = 3u * C * sizeof(float);
    m->mtp.state_layer_bytes = H * V * D_s * sizeof(float);
    size_t snap_tot = 0;
    for (uint32_t i = 0; i < m->n_recr_layers; i++) {
        (void)bump_alloc(NULL, &snap_tot, (size_t)CHONK_MTP_MAX_K * m->mtp.conv_layer_bytes);
        (void)bump_alloc(NULL, &snap_tot, (size_t)CHONK_MTP_MAX_K * m->mtp.state_layer_bytes);
    }
    snap_tot = CHONK_ALIGN_UP(snap_tot, 16384u);
    m->mtp.gdp_snap_buf = chonk_buf_new(m->metal, snap_tot);
    if (!m->mtp.gdp_snap_buf || !chonk_metal_residency_add(m->metal, m->mtp.gdp_snap_buf)) goto fail;
    m->mtp.gdp_snap_bytes = snap_tot;
    size_t scur = 0;
    for (uint32_t i = 0; i < m->n_recr_layers; i++) {
        m->mtp.gdp_conv_snaps[i]  = bump_alloc(m->mtp.gdp_snap_buf, &scur,
                                               (size_t)CHONK_MTP_MAX_K * m->mtp.conv_layer_bytes);
        m->mtp.gdp_state_snaps[i] = bump_alloc(m->mtp.gdp_snap_buf, &scur,
                                               (size_t)CHONK_MTP_MAX_K * m->mtp.state_layer_bytes);
    }

    /* MTP-specific scratch tensors (h_in [T,D], eh_cat [T,2D], x [T,D], res [T,D]). */
    const size_t T = m->max_batch_tokens;
    const size_t D = m->hp.n_embd;
    size_t msc_tot = 0;
    (void)bump_alloc(NULL, &msc_tot, T * D * sizeof(float));
    (void)bump_alloc(NULL, &msc_tot, T * 2u * D * sizeof(float));
    (void)bump_alloc(NULL, &msc_tot, T * D * sizeof(float));
    (void)bump_alloc(NULL, &msc_tot, T * D * sizeof(float));
    msc_tot = CHONK_ALIGN_UP(msc_tot, 16384u);
    m->mtp.scratch_buf = chonk_buf_new(m->metal, msc_tot);
    if (!m->mtp.scratch_buf || !chonk_metal_residency_add(m->metal, m->mtp.scratch_buf)) goto fail;
    m->mtp.scratch_bytes = msc_tot;
    size_t mcur = 0;
    m->mtp.sc_h_in   = bump_alloc(m->mtp.scratch_buf, &mcur, T * D * sizeof(float));
    m->mtp.sc_eh_cat = bump_alloc(m->mtp.scratch_buf, &mcur, T * 2u * D * sizeof(float));
    m->mtp.sc_x      = bump_alloc(m->mtp.scratch_buf, &mcur, T * D * sizeof(float));
    m->mtp.sc_res    = bump_alloc(m->mtp.scratch_buf, &mcur, T * D * sizeof(float));

    m->mtp.pending_h = (float *)calloc((size_t)m->n_slots * D, sizeof(float));
    m->mtp.verify_h  = (float *)calloc((size_t)CHONK_MTP_BATCH_MAX_T * D, sizeof(float));
    if (!m->mtp.pending_h || !m->mtp.verify_h) goto fail;

    close(fd);
    chonk_gguf_free(gm);
    return 0;

fail:
    free(plan.entries);
    if (fd >= 0) close(fd);
    chonk_gguf_free(gm);
    return -1;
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
        if (g_mirror->n_splits != g->n_splits ||
            g_mirror->n_split_geo != g->n_split_geo ||
            g_mirror->n_tensors != g->n_tensors) {
            fprintf(stderr,
                    "chonk_model_load: mirror mismatch (splits %zu vs %zu, tensors %zu vs %zu)\n",
                    g_mirror->n_splits, g->n_splits, g_mirror->n_tensors, g->n_tensors);
            chonk_gguf_free(g_mirror);
            chonk_gguf_free(g);
            return NULL;
        }
        for (size_t s = 0; s < g->n_splits; s++) {
            if (!g_mirror->split_paths[s] ||
                g_mirror->split_file_sizes[s] != g->split_file_sizes[s] ||
                g_mirror->split_data_offsets[s] != g->split_data_offsets[s]) {
                fprintf(stderr,
                        "chonk_model_load: mirror shard %zu size/layout mismatch "
                        "(%llu B @ %llu vs %llu B @ %llu) — mirror must be a byte-identical copy\n",
                        s,
                        (unsigned long long)g_mirror->split_file_sizes[s],
                        (unsigned long long)g_mirror->split_data_offsets[s],
                        (unsigned long long)g->split_file_sizes[s],
                        (unsigned long long)g->split_data_offsets[s]);
                chonk_gguf_free(g_mirror);
                chonk_gguf_free(g);
                return NULL;
            }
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
    m->n_slots = cfg->n_slots ? cfg->n_slots : 1u;
    if (m->n_slots > CHONK_MAX_SLOTS) m->n_slots = CHONK_MAX_SLOTS;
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
    m->mtp.enabled = (cfg->mtp_path != NULL);
    if (alloc_kv_and_state(m) != 0) {
        fprintf(stderr, "chonk_model_load: KV/state allocation failed\n");
        goto fail;
    }
    if (alloc_scratch(m) != 0) {
        fprintf(stderr, "chonk_model_load: scratch allocation failed\n");
        goto fail;
    }

    /* Load optional Native MTP Layer 40 BEFORE sizing expert desk so desk
     * respects >= 16 GiB free RAM ceiling cleanly. */
    if (m->mtp.enabled) {
        if (load_mtp_layer(m, cfg->mtp_path) != 0) {
            fprintf(stderr, "chonk_model_load: MTP Layer 40 load failed\n");
            goto fail;
        }
    }

    /* Configure and initialize MXFP4 routed-expert desk. */
    if (m->n_moe_layers > 0) {
        m->up_bytes = first_moe_ff * (m->hp.moe_latent_size / 32u) * 17u;
        m->down_bytes = m->hp.moe_latent_size * (first_moe_ff / 32u) * 17u;
        m->slot_stride = CHONK_ALIGN_UP((size_t)m->up_bytes + (size_t)m->down_bytes, 16384u);

        uint64_t total_mem = host_mem_bytes();
        uint64_t reserve = CHONK_HOST_MEM_RESERVE_BYTES; /* >=22 GiB host RAM reserve */
        uint64_t used_already = m->staff_bytes + m->gdp_state_bytes +
                                m->scratch_bytes + mtp_fixed_bytes(m);
        uint64_t max_safe_desk = (total_mem > reserve + used_already)
                                     ? (total_mem - reserve - used_already)
                                     : ((uint64_t)4u * 1024u * 1024u * 1024u);
        uint64_t req_desk = cfg->desk_mib
                                ? ((uint64_t)cfg->desk_mib * 1024u * 1024u)
                                : ((uint64_t)30u * 1024u * 1024u * 1024u);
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
        /* Gentle cold-start first-fault pacing so initial desk fill doesn't
         * spike macOS VM into swap (default 768 MiB/s; override via
         * CHONK_DESK_COLD_MBPS=0..N). Zero overhead once slots are faulted. */
        uint32_t cold_mbps = 768u;
        const char *env_cold = getenv("CHONK_DESK_COLD_MBPS");
        if (env_cold && env_cold[0] != '\0') {
            char *ep = NULL;
            unsigned long v = strtoul(env_cold, &ep, 10);
            if (ep && *ep == '\0' && v <= 65536ul) {
                cold_mbps = (uint32_t)v;
            }
        }
        chonk_desk_set_cold_fault_mbps(m->desk, cold_mbps);
        /* R3-11: Persistent unified-memory GPU desk offset table + indirect dispatch buffer. */
        size_t goff_sz = CHONK_ALIGN_UP((size_t)m->hp.block_count * m->hp.n_expert * sizeof(uint64_t), 4096u);
        size_t ind_sz  = CHONK_ALIGN_UP((size_t)CHONK_IND_MAX_DISPATCHES * 3u * sizeof(uint32_t), 4096u);
        m->desk_gpu_offs_buf = chonk_buf_new(m->metal, goff_sz);
        m->ind_args_buf      = chonk_buf_new(m->metal, ind_sz);
        if (!m->desk_gpu_offs_buf || !m->ind_args_buf ||
            !chonk_metal_residency_add(m->metal, m->desk_gpu_offs_buf) ||
            !chonk_metal_residency_add(m->metal, m->ind_args_buf)) {
            goto fail;
        }
        chonk_desk_set_gpu_offs(m->desk, (uint64_t *)chonk_buf_ptr(m->desk_gpu_offs_buf));
        m->gpu_direct_miss_ema = 12.0; /* cold desk starts in per-layer mode, promotes once warm */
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
               "scratch=%.1f MiB (ub=%u), mtp=%.2f GiB (%s), drives=%u\n",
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
               (double)mtp_fixed_bytes(m) / (1024.0 * 1024.0 * 1024.0),
               m->mtp.enabled ? "pinned blk.40" : "off",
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
    /* Teardown MTP resources first. */
    if (m->mtp.kv_pool) chonk_kv_pool_destroy(m->mtp.kv_pool);
    if (m->mtp.kv_page_table_buf) chonk_buf_free(m->mtp.kv_page_table_buf);
    if (m->mtp.kv_slab_ptrs_buf) chonk_buf_free(m->mtp.kv_slab_ptrs_buf);
    if (m->mtp.gdp_snap_buf) chonk_buf_free(m->mtp.gdp_snap_buf);
    if (m->mtp.scratch_buf) chonk_buf_free(m->mtp.scratch_buf);
    if (m->mtp.exp_offsets_buf) chonk_buf_free(m->mtp.exp_offsets_buf);
    if (m->mtp.exps_buf) chonk_buf_free(m->mtp.exps_buf);
    if (m->mtp.staff_buf) chonk_buf_free(m->mtp.staff_buf);
    free(m->mtp.pending_h);
    free(m->mtp.verify_h);

    if (m->kv_pool) chonk_kv_pool_destroy(m->kv_pool);
    if (m->kv_page_table_buf) chonk_buf_free(m->kv_page_table_buf);
    if (m->kv_slab_ptrs_buf) chonk_buf_free(m->kv_slab_ptrs_buf);
    if (m->gdp_state_buf) chonk_buf_free(m->gdp_state_buf);
    if (m->desk) {
        chonk_desk_set_gpu_offs(m->desk, NULL);
        chonk_desk_destroy(m->desk);
    }
    if (m->ind_args_buf) chonk_buf_free(m->ind_args_buf);
    if (m->desk_gpu_offs_buf) chonk_buf_free(m->desk_gpu_offs_buf);
    if (m->desk_buf) chonk_buf_free(m->desk_buf);
    if (m->desk_mmap) munmap(m->desk_mmap, m->desk_bytes);
    if (m->pf_streams_buf) chonk_buf_free(m->pf_streams_buf);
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

void chonk_model_slot_reset(chonk_model_t *m, uint32_t slot) {
    if (!m || slot >= m->n_slots) return;
    if (m->pf.active) {
        for (uint32_t i = 0; i < m->pf.n_slots; i++) {
            if (m->pf.slots[i] == slot) {
                m->pf.active = false;
                break;
            }
        }
    }
    if (m->kv_pool && m->kv_page_table_buf && m->slot_pages_alloc[slot] > 0) {
        const uint32_t *ptab = (const uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                               (size_t)slot * m->kv_max_pages;
        for (uint32_t p = 0; p < m->slot_pages_alloc[slot]; p++) {
            chonk_kv_pool_release(m->kv_pool, ptab[p]);
        }
        m->slot_pages_alloc[slot] = 0;
        (void)chonk_kv_pool_shrink_idle_slabs(m->kv_pool);
    }
    m->slot_seq_pos[slot] = 0;
    if (m->gdp_state_buf) {
        memset((uint8_t *)chonk_buf_ptr(m->gdp_state_buf) +
                   (size_t)slot * m->gdp_slot_stride_bytes,
               0, m->gdp_slot_stride_bytes);
    }
    if (m->mtp.enabled) {
        if (m->mtp.kv_pool && m->mtp.kv_page_table_buf && m->mtp.kv_pages_alloc[slot] > 0) {
            const uint32_t *ptab = (const uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                                   (size_t)slot * m->kv_max_pages;
            for (uint32_t p = 0; p < m->mtp.kv_pages_alloc[slot]; p++) {
                chonk_kv_pool_release(m->mtp.kv_pool, ptab[p]);
            }
            m->mtp.kv_pages_alloc[slot] = 0;
            (void)chonk_kv_pool_shrink_idle_slabs(m->mtp.kv_pool);
        }
        if (m->mtp.pending_h) {
            memset(m->mtp.pending_h + (size_t)slot * m->hp.n_embd, 0,
                   (size_t)m->hp.n_embd * sizeof(float));
        }
        if (m->mtp.verify_slot == slot) {
            m->mtp.verify_pos0 = 0;
            m->mtp.verify_n_draft = 0;
        }
    }
}

void chonk_model_reset_state(chonk_model_t *m) {
    if (!m) return;
    for (uint32_t s = 0; s < m->n_slots; s++) {
        chonk_model_slot_reset(m, s);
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
    *cmd_p = chonk_metal_cmd_begin(m->metal, true);
    return *cmd_p != NULL;
}

typedef struct {
    uint32_t n_hit_m64;
    uint32_t n_hit_m32;
    uint32_t n_hit_m16;
    uint32_t n_miss_m64;
    uint32_t n_miss_m32;
    uint32_t n_miss_m16;
    uint32_t n_hit_tiles;
    uint32_t n_miss_tiles;
    uint32_t n_tiles;
} moe_tile_plan_t;

static bool dispatch_moe_up_gemm_split(chonk_model_t        *m,
                                       chonk_metal_cmd      *cmd,
                                       chonk_metal_buf_arg_t pool_arg,
                                       uint32_t              tile_off,
                                       uint32_t              n_m64,
                                       uint32_t              n_m32,
                                       uint32_t              n_m16,
                                       uint32_t              k_exp,
                                       uint32_t              D_lat,
                                       uint32_t              d_ff_exp) {
    if (n_m64 > 0u) {
        chonk_metal_buf_arg_t ge = m->sc.grp_exp, gs = m->sc.grp_start, gc = m->sc.grp_count;
        ge.offset += (size_t)tile_off * sizeof(uint32_t);
        gs.offset += (size_t)tile_off * sizeof(uint32_t);
        gc.offset += (size_t)tile_off * sizeof(uint32_t);
        if (!chonk_ops_moe_mxfp4_up_gemm(m->ops, cmd, m->sc.x_lat, pool_arg,
                                         m->sc.exp_offsets, ge, gs, gc,
                                         m->sc.grp_pairs, m->sc.moe_mid,
                                         n_m64, k_exp, D_lat, d_ff_exp, 16.0f))
            return false;
    }
    if (n_m32 > 0u) {
        const uint32_t off32 = tile_off + n_m64;
        chonk_metal_buf_arg_t ge = m->sc.grp_exp, gs = m->sc.grp_start, gc = m->sc.grp_count;
        ge.offset += (size_t)off32 * sizeof(uint32_t);
        gs.offset += (size_t)off32 * sizeof(uint32_t);
        gc.offset += (size_t)off32 * sizeof(uint32_t);
        if (!chonk_ops_moe_mxfp4_up_gemm_m32(m->ops, cmd, m->sc.x_lat, pool_arg,
                                             m->sc.exp_offsets, ge, gs, gc,
                                             m->sc.grp_pairs, m->sc.moe_mid,
                                             n_m32, k_exp, D_lat, d_ff_exp, 16.0f))
            return false;
    }
    if (n_m16 > 0u) {
        const uint32_t off16 = tile_off + n_m64 + n_m32;
        chonk_metal_buf_arg_t ge = m->sc.grp_exp, gs = m->sc.grp_start, gc = m->sc.grp_count;
        ge.offset += (size_t)off16 * sizeof(uint32_t);
        gs.offset += (size_t)off16 * sizeof(uint32_t);
        gc.offset += (size_t)off16 * sizeof(uint32_t);
        if (!chonk_ops_moe_mxfp4_up_gemm_m16(m->ops, cmd, m->sc.x_lat, pool_arg,
                                             m->sc.exp_offsets, ge, gs, gc,
                                             m->sc.grp_pairs, m->sc.moe_mid,
                                             n_m16, k_exp, D_lat, d_ff_exp, 16.0f))
            return false;
    }
    return true;
}

static bool dispatch_moe_down_gemm_split(chonk_model_t        *m,
                                         chonk_metal_cmd      *cmd,
                                         chonk_metal_buf_arg_t pool_arg,
                                         uint32_t              tile_off,
                                         uint32_t              n_m64,
                                         uint32_t              n_m32,
                                         uint32_t              n_m16,
                                         uint32_t              k_exp,
                                         uint32_t              D_lat,
                                         uint32_t              d_ff_exp) {
    if (n_m64 > 0u) {
        chonk_metal_buf_arg_t ge = m->sc.grp_exp, gs = m->sc.grp_start, gc = m->sc.grp_count;
        ge.offset += (size_t)tile_off * sizeof(uint32_t);
        gs.offset += (size_t)tile_off * sizeof(uint32_t);
        gc.offset += (size_t)tile_off * sizeof(uint32_t);
        if (!chonk_ops_moe_mxfp4_down_gemm(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                           m->sc.exp_offsets, ge, gs, gc,
                                           m->sc.grp_pairs, m->sc.pair_lat,
                                           n_m64, k_exp, D_lat, d_ff_exp, m->up_bytes))
            return false;
    }
    if (n_m32 > 0u) {
        const uint32_t off32 = tile_off + n_m64;
        chonk_metal_buf_arg_t ge = m->sc.grp_exp, gs = m->sc.grp_start, gc = m->sc.grp_count;
        ge.offset += (size_t)off32 * sizeof(uint32_t);
        gs.offset += (size_t)off32 * sizeof(uint32_t);
        gc.offset += (size_t)off32 * sizeof(uint32_t);
        if (!chonk_ops_moe_mxfp4_down_gemm_m32(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                               m->sc.exp_offsets, ge, gs, gc,
                                               m->sc.grp_pairs, m->sc.pair_lat,
                                               n_m32, k_exp, D_lat, d_ff_exp, m->up_bytes))
            return false;
    }
    if (n_m16 > 0u) {
        const uint32_t off16 = tile_off + n_m64 + n_m32;
        chonk_metal_buf_arg_t ge = m->sc.grp_exp, gs = m->sc.grp_start, gc = m->sc.grp_count;
        ge.offset += (size_t)off16 * sizeof(uint32_t);
        gs.offset += (size_t)off16 * sizeof(uint32_t);
        gc.offset += (size_t)off16 * sizeof(uint32_t);
        if (!chonk_ops_moe_mxfp4_down_gemm_m16(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                               m->sc.exp_offsets, ge, gs, gc,
                                               m->sc.grp_pairs, m->sc.pair_lat,
                                               n_m16, k_exp, D_lat, d_ff_exp, m->up_bytes))
            return false;
    }
    return true;
}

/* Deduplicate routed expert IDs, launch non-blocking NVMe SSD miss fetches,
 * and build compact HIT/MISS grouped tile tables on CPU (overlapping with I/O).
 * R3-15: For T >= 16 (use_moe_gemm), partitions both HIT and MISS tiles into
 * [BM=64 (count > 32) | BM=32 (count <= 32)] for concurrent dual-bucket dispatch! */
static int prepare_moe_desk_plan(chonk_model_t         *m,
                                 uint32_t               il,
                                 uint32_t               T,
                                 chonk_model_probe_fn   probe,
                                 void                  *probe_user,
                                 chonk_model_profile_t *prof,
                                 chonk_desk_plan_t     *out_dplan,
                                 uint32_t              *io_step_miss_layers,
                                 moe_tile_plan_t       *out_tp,
                                 double                *out_io0) {
    const uint32_t n_exp = m->hp.n_expert;
    const uint32_t k_exp = m->hp.n_expert_used;
    const int32_t *ids = (const int32_t *)arg_host_ptr(m->sc.topk_ids);

    if (probe && il == 3) {
        const float *rlog = (const float *)arg_host_ptr(m->sc.router_logits);
        float *probs_tmp = (float *)malloc((size_t)T * n_exp * sizeof(float));
        float *wraw_tmp  = (float *)malloc((size_t)T * k_exp * sizeof(float));
        if (!probs_tmp || !wraw_tmp) { free(probs_tmp); free(wraw_tmp); return -1; }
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

    uint32_t exp_cnt[512];
    memset(exp_cnt, 0, sizeof(exp_cnt));
    uint32_t uniq[CHONK_DESK_MAX_BATCH];
    uint32_t n_uniq = 0;
    for (uint32_t i = 0; i < T * k_exp; i++) {
        uint32_t e = (uint32_t)ids[i];
        if (e >= n_exp) {
            fprintf(stderr, "chonk_model: OOB expert id %u\n", e);
            return -1;
        }
        if (exp_cnt[e] == 0) uniq[n_uniq++] = e;
        exp_cnt[e]++;
    }

    *out_io0 = now_ms();
    if (chonk_desk_lookup_and_fetch(m->desk, il, uniq, n_uniq, out_dplan) != 0) {
        fprintf(stderr, "chonk_model: desk lookup failed at layer %u\n", il);
        return -1;
    }
    if (out_dplan->n_misses > 0) (*io_step_miss_layers)++;
    if (prof) {
        prof->desk_hits   += out_dplan->n_hits;
        prof->desk_misses += out_dplan->n_misses;
    }

    uint64_t *offs_hit  = (uint64_t *)arg_host_ptr(m->sc.exp_offsets_hit);
    uint64_t *offs_miss = (uint64_t *)arg_host_ptr(m->sc.exp_offsets_miss);
    uint64_t *offs_all  = (uint64_t *)arg_host_ptr(m->sc.exp_offsets);
    for (uint32_t i = 0; i < n_uniq; i++) {
        uint32_t e = uniq[i];
        offs_hit[e] = UINT64_MAX;
        offs_miss[e] = UINT64_MAX;
    }
    for (uint32_t i = 0; i < out_dplan->n_hits; i++) {
        uint64_t off = (uint64_t)out_dplan->hit_slots[i] * m->slot_stride;
        offs_hit[out_dplan->hit_experts[i]] = off;
        offs_all[out_dplan->hit_experts[i]] = off;
    }
    for (uint32_t i = 0; i < out_dplan->n_misses; i++) {
        uint64_t off = (uint64_t)out_dplan->miss_slots[i] * m->slot_stride;
        offs_miss[out_dplan->miss_experts[i]] = off;
        offs_all[out_dplan->miss_experts[i]] = off;
    }

    const bool use_grouped  = (T > 1u);
    const bool use_moe_gemm = (T >= 16u);
    memset(out_tp, 0, sizeof(*out_tp));
    out_tp->n_tiles = n_uniq;
    if (use_grouped) {
        uint32_t *g_exp   = (uint32_t *)arg_host_ptr(m->sc.grp_exp);
        uint32_t *g_start = (uint32_t *)arg_host_ptr(m->sc.grp_start);
        uint32_t *g_count = (uint32_t *)arg_host_ptr(m->sc.grp_count);
        uint32_t *g_pairs = (uint32_t *)arg_host_ptr(m->sc.grp_pairs);
        uint32_t base_off[512];
        uint32_t cur_off[512];
        uint32_t run = 0;
        uint32_t n_tiles = 0;

        for (uint32_t a = 0; a < out_dplan->n_hits; a++) {
            uint32_t e = out_dplan->hit_experts[a];
            base_off[e] = cur_off[e] = run;
            run += exp_cnt[e];
        }
        for (uint32_t a = 0; a < out_dplan->n_misses; a++) {
            uint32_t e = out_dplan->miss_experts[a];
            base_off[e] = cur_off[e] = run;
            run += exp_cnt[e];
        }

        if (use_moe_gemm) {
            /* R4-5: 3-tier BM=64 (>32) | BM=32 (17..32) | BM=16 (1..16) for HIT & MISS! */
            for (uint32_t a = 0; a < out_dplan->n_hits; a++) {
                uint32_t e = out_dplan->hit_experts[a], cnt = exp_cnt[e], bo = base_off[e];
                for (uint32_t off = 0; off < cnt; off += 64u) {
                    uint32_t tc = (cnt - off < 64u) ? (cnt - off) : 64u;
                    if (tc > 32u) {
                        g_exp[n_tiles] = e; g_start[n_tiles] = bo + off; g_count[n_tiles] = tc;
                        n_tiles++;
                    }
                }
            }
            out_tp->n_hit_m64 = n_tiles;
            for (uint32_t a = 0; a < out_dplan->n_hits; a++) {
                uint32_t e = out_dplan->hit_experts[a], cnt = exp_cnt[e], bo = base_off[e];
                uint32_t rem = cnt & 63u;
                if (rem > 16u && rem <= 32u) {
                    uint32_t off = cnt - rem;
                    g_exp[n_tiles] = e; g_start[n_tiles] = bo + off; g_count[n_tiles] = rem;
                    n_tiles++;
                }
            }
            out_tp->n_hit_m32 = n_tiles - out_tp->n_hit_m64;
            for (uint32_t a = 0; a < out_dplan->n_hits; a++) {
                uint32_t e = out_dplan->hit_experts[a], cnt = exp_cnt[e], bo = base_off[e];
                uint32_t rem = cnt & 63u;
                if (rem > 0u && rem <= 16u) {
                    uint32_t off = cnt - rem;
                    g_exp[n_tiles] = e; g_start[n_tiles] = bo + off; g_count[n_tiles] = rem;
                    n_tiles++;
                }
            }
            out_tp->n_hit_m16   = n_tiles - out_tp->n_hit_m64 - out_tp->n_hit_m32;
            out_tp->n_hit_tiles = n_tiles;

            for (uint32_t a = 0; a < out_dplan->n_misses; a++) {
                uint32_t e = out_dplan->miss_experts[a], cnt = exp_cnt[e], bo = base_off[e];
                for (uint32_t off = 0; off < cnt; off += 64u) {
                    uint32_t tc = (cnt - off < 64u) ? (cnt - off) : 64u;
                    if (tc > 32u) {
                        g_exp[n_tiles] = e; g_start[n_tiles] = bo + off; g_count[n_tiles] = tc;
                        n_tiles++;
                    }
                }
            }
            out_tp->n_miss_m64 = n_tiles - out_tp->n_hit_tiles;
            for (uint32_t a = 0; a < out_dplan->n_misses; a++) {
                uint32_t e = out_dplan->miss_experts[a], cnt = exp_cnt[e], bo = base_off[e];
                uint32_t rem = cnt & 63u;
                if (rem > 16u && rem <= 32u) {
                    uint32_t off = cnt - rem;
                    g_exp[n_tiles] = e; g_start[n_tiles] = bo + off; g_count[n_tiles] = rem;
                    n_tiles++;
                }
            }
            out_tp->n_miss_m32 = n_tiles - out_tp->n_hit_tiles - out_tp->n_miss_m64;
            for (uint32_t a = 0; a < out_dplan->n_misses; a++) {
                uint32_t e = out_dplan->miss_experts[a], cnt = exp_cnt[e], bo = base_off[e];
                uint32_t rem = cnt & 63u;
                if (rem > 0u && rem <= 16u) {
                    uint32_t off = cnt - rem;
                    g_exp[n_tiles] = e; g_start[n_tiles] = bo + off; g_count[n_tiles] = rem;
                    n_tiles++;
                }
            }
            out_tp->n_miss_m16   = n_tiles - out_tp->n_hit_tiles - out_tp->n_miss_m64 - out_tp->n_miss_m32;
            out_tp->n_miss_tiles = out_tp->n_miss_m64 + out_tp->n_miss_m32 + out_tp->n_miss_m16;
            out_tp->n_tiles      = n_tiles;
        } else {
            for (uint32_t a = 0; a < out_dplan->n_hits; a++) {
                uint32_t e = out_dplan->hit_experts[a];
                g_exp[n_tiles] = e; g_start[n_tiles] = base_off[e]; g_count[n_tiles] = exp_cnt[e];
                n_tiles++;
            }
            out_tp->n_hit_tiles = n_tiles;
            for (uint32_t a = 0; a < out_dplan->n_misses; a++) {
                uint32_t e = out_dplan->miss_experts[a];
                g_exp[n_tiles] = e; g_start[n_tiles] = base_off[e]; g_count[n_tiles] = exp_cnt[e];
                n_tiles++;
            }
            out_tp->n_miss_tiles = n_tiles - out_tp->n_hit_tiles;
            out_tp->n_tiles      = n_tiles;
        }
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t j = 0; j < k_exp; j++) {
                uint32_t e = (uint32_t)ids[t * k_exp + j];
                g_pairs[cur_off[e]++] = (t << 4) | j;
            }
        }
    }
    return 0;
}

/* Roll back pages successfully allocated by earlier slots in a multi-slot
 * batch. The failing allocation has already rolled itself back, so only the
 * preceding slots need their allocation counts restored. */
static void rollback_batch_kv_pages(chonk_model_t *m, const uint32_t *slot_ids,
                                    const uint32_t *prev_alloc, uint32_t n,
                                    bool mtp) {
    chonk_kv_pool_t *pool = mtp ? m->mtp.kv_pool : m->kv_pool;
    uint32_t *alloc = mtp ? m->mtp.kv_pages_alloc : m->slot_pages_alloc;
    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(mtp ? m->mtp.kv_page_table_buf
                                                   : m->kv_page_table_buf);
    for (uint32_t j = 0; j < n; j++) {
        uint32_t s = slot_ids[j];
        if (s >= m->n_slots) continue;
        uint32_t *slot_ptab = ptab + (size_t)s * m->kv_max_pages;
        for (uint32_t p = prev_alloc[j]; p < alloc[s]; p++) {
            chonk_kv_pool_release(pool, slot_ptab[p]);
        }
        alloc[s] = prev_alloc[j];
    }
}

static int forward_chunk_ex(chonk_model_t               *m,
                            uint32_t                     slot,
                            const uint32_t              *ragged_slot_ids, /* NULL => single-slot T; non-NULL => ragged */
                            uint32_t                     ragged_n_slots,  /* 0 => B=T (1 row/slot); >0 => multi-row ragged */
                            const uint32_t              *ragged_row_cnt,  /* optional [ragged_n_slots], sum == T */
                            const uint8_t               *ragged_logits_mask, /* non-NULL => ragged multi-slot prefill */
                            const int32_t               *tokens,
                            const float                 *embd_override,   /* optional [T, D] for multimodal vision */
                            uint32_t                     T,
                            bool                         compute_logits,
                            bool                         all_rows_hidden,
                            bool                         all_rows_logits,
                            bool                         save_gdp_snaps,
                            float                       *out_logits,
                            float                       *out_hidden_all,
                            chonk_model_probe_fn         probe,
                            void                        *probe_user,
                            chonk_model_profile_t       *prof,
                            const chonk_metal_buf_arg_t *streams_override,
                            uint32_t                     start_layer,
                            double                       budget_ms,
                            uint32_t                    *out_next_layer) {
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
    const bool     is_ragged         = (ragged_slot_ids != NULL);
    const bool     is_ragged_prefill = (is_ragged && ragged_row_cnt != NULL && ragged_logits_mask != NULL);
    const chonk_metal_buf_arg_t streams_arg = streams_override ? *streams_override : m->sc.streams;
    uint32_t       pos0  = 0;
    uint32_t       n_kv  = 0;
    uint32_t       max_n_kv = 0;
    uint32_t       ragged_total_snaps = 0;
    uint32_t       pf_r_off[CHONK_MAX_SLOTS] = {0};
    uint32_t       pf_pos0[CHONK_MAX_SLOTS]  = {0};

    if (is_ragged_prefill) {
        if (ragged_n_slots == 0 || ragged_n_slots > m->n_slots ||
            ragged_n_slots > CHONK_MAX_SLOTS || T == 0 || T > m->max_batch_tokens) {
            return -1;
        }
        uint32_t prev_alloc[CHONK_MAX_SLOTS] = {0};
        uint32_t r_acc = 0;
        for (uint32_t b = 0; b < ragged_n_slots; b++) {
            uint32_t s   = ragged_slot_ids[b];
            uint32_t cnt = ragged_row_cnt[b];
            if (s >= m->n_slots || cnt == 0 || r_acc + cnt > T) {
                if (start_layer == 0u) rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                return -1;
            }
            prev_alloc[b] = m->slot_pages_alloc[s];
            uint32_t p  = m->slot_seq_pos[s];
            uint32_t nk = p + cnt;
            if (nk > m->max_seq_len) {
                fprintf(stderr, "chonk_model_prefill_batch: slot %u pos %u > max_seq_len %u\n",
                        s, nk, m->max_seq_len);
                if (start_layer == 0u) rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                return -1;
            }
            if (start_layer == 0u) {
                const uint32_t need_pages = (nk + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
                if (need_pages > m->slot_pages_alloc[s]) {
                    uint32_t add = need_pages - m->slot_pages_alloc[s];
                    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                                     (size_t)s * m->kv_max_pages;
                    if (chonk_kv_pool_alloc_pages(m->kv_pool, add, ptab + m->slot_pages_alloc[s]) != CHONK_KV_OK) {
                        fprintf(stderr, "chonk_model_prefill_batch: KV pool exhausted on slot %u\n", s);
                        rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                        return -1;
                    }
                    m->slot_pages_alloc[s] = need_pages;
                }
            }
            pf_r_off[b] = r_acc;
            pf_pos0[b]  = p;
            r_acc += cnt;
            if (nk > max_n_kv) max_n_kv = nk;
        }
        if (r_acc != T) {
            if (start_layer == 0u) rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, ragged_n_slots, false);
            return -1;
        }
    } else if (is_ragged) {
        uint32_t *sid_dst = (uint32_t *)arg_host_ptr(m->sc.slot_ids);
        uint32_t *pos_dst = (uint32_t *)arg_host_ptr(m->sc.slot_pos);
        if (ragged_row_cnt != NULL) {
            if (ragged_n_slots == 0 || ragged_n_slots > m->n_slots ||
                ragged_n_slots > CHONK_MAX_SLOTS || T == 0 || T > CHONK_MTP_BATCH_MAX_T) {
                return -1;
            }
            uint32_t *g_sid  = (uint32_t *)arg_host_ptr(m->sc.gdp_slot_ids);
            uint32_t *g_roff = (uint32_t *)arg_host_ptr(m->sc.gdp_row_off);
            uint32_t *g_rcnt = (uint32_t *)arg_host_ptr(m->sc.gdp_row_cnt);
            uint32_t *g_soff = (uint32_t *)arg_host_ptr(m->sc.gdp_snap_off);
            uint32_t prev_alloc[CHONK_MAX_SLOTS] = {0};
            uint32_t r_acc = 0, s_acc = 0;
            for (uint32_t b = 0; b < ragged_n_slots; b++) {
                uint32_t s   = ragged_slot_ids[b];
                uint32_t cnt = ragged_row_cnt[b];
                if (s >= m->n_slots || cnt == 0 || r_acc + cnt > T) {
                    rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                    return -1;
                }
                prev_alloc[b] = m->slot_pages_alloc[s];
                uint32_t p  = m->slot_seq_pos[s];
                uint32_t nk = p + cnt;
                if (nk > m->max_seq_len) {
                    fprintf(stderr, "chonk_model_mtp_verify_batch: slot %u pos %u > max_seq_len %u\n",
                            s, nk, m->max_seq_len);
                    rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                    return -1;
                }
                const uint32_t need_pages = (nk + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
                if (need_pages > m->slot_pages_alloc[s]) {
                    uint32_t add = need_pages - m->slot_pages_alloc[s];
                    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                                     (size_t)s * m->kv_max_pages;
                    if (chonk_kv_pool_alloc_pages(m->kv_pool, add, ptab + m->slot_pages_alloc[s]) != CHONK_KV_OK) {
                        fprintf(stderr, "chonk_model_mtp_verify_batch: KV pool exhausted on slot %u\n", s);
                        rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                        return -1;
                    }
                    m->slot_pages_alloc[s] = need_pages;
                }
                g_sid[b]  = s;
                g_roff[b] = r_acc;
                g_rcnt[b] = cnt;
                g_soff[b] = s_acc;
                for (uint32_t dt = 0; dt < cnt; dt++) {
                    sid_dst[r_acc + dt] = s;
                    pos_dst[r_acc + dt] = p + dt;
                }
                r_acc += cnt;
                s_acc += (cnt - 1u);
                if (nk > max_n_kv) max_n_kv = nk;
            }
            if (r_acc != T || s_acc > CHONK_MTP_MAX_K) {
                rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, ragged_n_slots, false);
                return -1;
            }
            ragged_total_snaps = s_acc;
        } else {
            if (T == 0 || T > m->n_slots || T > CHONK_MAX_SLOTS) return -1;
            uint32_t prev_alloc[CHONK_MAX_SLOTS] = {0};
            for (uint32_t b = 0; b < T; b++) {
                uint32_t s = ragged_slot_ids[b];
                if (s >= m->n_slots) {
                    rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                    return -1;
                }
                prev_alloc[b] = m->slot_pages_alloc[s];
                uint32_t p = m->slot_seq_pos[s];
                uint32_t nk = p + 1u;
                if (nk > m->max_seq_len) {
                    fprintf(stderr, "chonk_model_decode_batch: slot %u pos %u > max_seq_len %u\n",
                            s, nk, m->max_seq_len);
                    rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                    return -1;
                }
                const uint32_t need_pages = (nk + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
                if (need_pages > m->slot_pages_alloc[s]) {
                    uint32_t add = need_pages - m->slot_pages_alloc[s];
                    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                                     (size_t)s * m->kv_max_pages;
                    if (chonk_kv_pool_alloc_pages(m->kv_pool, add, ptab + m->slot_pages_alloc[s]) != CHONK_KV_OK) {
                        fprintf(stderr, "chonk_model_decode_batch: KV pool exhausted on slot %u\n", s);
                        rollback_batch_kv_pages(m, ragged_slot_ids, prev_alloc, b, false);
                        return -1;
                    }
                    m->slot_pages_alloc[s] = need_pages;
                }
                sid_dst[b] = s;
                pos_dst[b] = p;
                if (nk > max_n_kv) max_n_kv = nk;
            }
        }
    } else {
        if (slot >= m->n_slots) return -1;
        pos0 = m->slot_seq_pos[slot];
        n_kv = pos0 + T;
        if (n_kv > m->max_seq_len) {
            fprintf(stderr, "chonk_model_forward: seq_pos+T (%u) > max_seq_len (%u)\n",
                    n_kv, m->max_seq_len);
            return -1;
        }
        if (start_layer == 0u) {
            const uint32_t need_pages = (n_kv + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
            if (need_pages > m->slot_pages_alloc[slot]) {
                uint32_t add = need_pages - m->slot_pages_alloc[slot];
                uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                                 (size_t)slot * m->kv_max_pages;
                if (chonk_kv_pool_alloc_pages(m->kv_pool, add, ptab + m->slot_pages_alloc[slot]) != CHONK_KV_OK) {
                    fprintf(stderr, "chonk_model_forward: KV pool exhausted at %u pages\n", need_pages);
                    return -1;
                }
                m->slot_pages_alloc[slot] = need_pages;
            }
        }
    }

    double t_chunk0 = now_ms();
    if (start_layer == 0u) {
        if (embd_override) {
            memcpy(arg_host_ptr(m->sc.embd), embd_override, (size_t)T * D * sizeof(float));
        } else {
            memcpy(arg_host_ptr(m->sc.tok_ids), tokens, (size_t)T * sizeof(int32_t));
        }
    }

    chonk_metal_buf_arg_t slab_ptrs_arg = { m->kv_slab_ptrs_buf, 0 };
    chonk_metal_buf_arg_t all_ptabs_arg = { m->kv_page_table_buf, 0 };
    chonk_metal_buf_arg_t page_tab_arg  = {
        m->kv_page_table_buf, (size_t)slot * m->kv_max_pages * sizeof(uint32_t)
    };
    const size_t gdp_slot_off = (size_t)slot * m->gdp_slot_stride_bytes;
    const uint64_t gdp_slot_stride_floats = (uint64_t)(m->gdp_slot_stride_bytes / sizeof(float));
    chonk_desk_plan_t prev_plan;
    bool has_prev_plan = false;
    chonk_desk_plan_t pre_dplan;
    bool has_pre_dplan = false;
    bool pre_dplan_waited = false;
    double pre_io0 = 0.0;
    moe_tile_plan_t pre_tp = {0};
    const bool detail_prof = (prof != NULL && getenv("CHONK_PROFILE_DETAIL") != NULL);
    const bool gpu_direct_eligible = (T <= CHONK_MTP_BATCH_MAX_T &&
                                      !is_ragged_prefill &&
                                      !probe && !detail_prof &&
                                      budget_ms <= 0.0 &&
                                      m->desk_gpu_offs_buf != NULL &&
                                      m->ind_args_buf != NULL);
    /* Adaptive window: avoids quadratic re-encoding on cold-desk steps while running
     * all 40 layers in ONE single MTLCommandBuffer when desk is warm (ema <= 3.0)! */
    uint32_t win_layers = 0u;
    if (gpu_direct_eligible) {
        if (m->gpu_direct_miss_ema <= 3.5)      win_layers = hp->block_count;
        else if (m->gpu_direct_miss_ema <= 7.5) win_layers = 10u;
        else                                    win_layers = 0u;
    }
    bool use_gpu_direct = (win_layers > 0u);
    uint32_t step_miss_layers = 0u;

    uint32_t  cur_layer        = start_layer;
    uint32_t  resume_moe_layer = UINT32_MAX;
    uint32_t  gpu_touch_start  = start_layer;
    uint32_t  ind_cursor       = 0u;
    uint32_t *ind_meta         = (uint32_t *)arg_host_ptr(m->sc.ind_meta);
    chonk_metal_buf_arg_t ind_args_arg = { m->ind_args_buf, 0 };
    chonk_metal_cmd *cmd       = NULL;
    uint32_t pf_lg_idx[CHONK_MAX_SLOTS];
    uint32_t pf_n_lg = 0;

    if (m->desk) {
        chonk_desk_set_decode_protect(m->desk, (budget_ms > 0.0) ? 1 : 0);
    }

    for (;;) {
        uint32_t layer_end = hp->block_count;
        if (use_gpu_direct && win_layers < hp->block_count) {
            uint32_t wbase = (resume_moe_layer != UINT32_MAX) ? (resume_moe_layer + 1u) : cur_layer;
            uint32_t wend  = wbase + win_layers;
            if (wend < hp->block_count) layer_end = wend;
        }
        if (resume_moe_layer == UINT32_MAX) {
            cmd = chonk_metal_cmd_begin(m->metal, true);
            if (!cmd) goto fail;
            if (use_gpu_direct) {
                gpu_touch_start = cur_layer;
                ind_meta[0] = 0xFFFFFFFFu;
                ind_cursor  = 0u;
                chonk_metal_cmd_set_indirect(cmd, m->ind_args_buf, &ind_cursor,
                                             CHONK_IND_MAX_DISPATCHES);
            }
        }

        /* Embedding (skipped when multimodal embd_override provided or resuming mid-stack) + HC 3-stream init. */
        if (cur_layer == 0u && resume_moe_layer == UINT32_MAX) {
            if (!embd_override) {
                if (!chonk_ops_embed_q8_0(m->ops, cmd, m->sc.tok_ids, m->token_embd.arg,
                                          m->sc.embd, T, D))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
            }
            if (probe) {
                if (!sync_and_reset_cmd(m, &cmd, prof ? &prof->embed_ms : NULL)) goto fail;
                probe("embd", (const float *)arg_host_ptr(m->sc.embd), NULL, T * D, probe_user);
            }
            if (!chonk_ops_hc_init(m->ops, cmd, m->sc.embd, streams_arg, T, D)) goto fail;
            chonk_metal_cmd_barrier(cmd);
        }

        for (uint32_t il = cur_layer; il < layer_end; il++) {
            const chonk_layer_w_t *l = &m->layers[il];
            const bool skip_pre_moe  = (il == resume_moe_layer);
            const bool pre_route_moe = (l->has_ffn && l->is_moe && !use_gpu_direct && !skip_pre_moe);

            /* 1) Attention/GDP input read + optional MoE shortcut read BEFORE attn. */
            if (!skip_pre_moe) {
                if (l->is_moe) {
                    if (!chonk_ops_hc_read_rmsnorm_dual(m->ops, cmd, streams_arg,
                                                        l->hc_attn_read.arg,
                                                        l->attn_norm.arg,
                                                        m->sc.cur,
                                                        l->hc_moe_read.arg,
                                                        l->ffn_pre_exp_norm.arg,
                                                        m->sc.routed_in,
                                                        T, D, hp->rms_eps))
                        goto fail;
                } else {
                    if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, streams_arg,
                                                   l->hc_attn_read.arg, l->attn_norm.arg,
                                                   m->sc.cur, T, D, hp->rms_eps))
                        goto fail;
                }
        chonk_metal_cmd_barrier(cmd);

        if (probe && il <= 3) {
            if (!sync_and_reset_cmd(m, &cmd, NULL)) goto fail;
            char pname[32];
            snprintf(pname, sizeof(pname), "attn_norm-%u", il);
            probe(pname, (const float *)arg_host_ptr(m->sc.cur), NULL, T * D, probe_user);
        }

        /* R3-12: Shortcut-MoE Pre-Attention Routing + Full-Layer SSD/GPU Overlap!
         * NemoChonk's routed MoE depends ONLY on sc.routed_in (computed BEFORE attn).
         * Launching router + latent_down + desk SSD fetches BEFORE GDP/MQA overlaps
         * the ENTIRE GDP/MQA sublayer + shared expert + RAM-hit MoE with NVMe I/O! */
        if (pre_route_moe) {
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

            if (has_prev_plan) {
                chonk_desk_unpin(m->desk, &prev_plan);
                has_prev_plan = false;
            }

            /* Zero-overshoot pre-layer MoE yield: if >= half of budget_ms is already
             * spent after prior layer(s), yield BEFORE launching another MoE layer so
             * we never stack a 2nd MoE layer past budget_ms! */
            if (budget_ms > 0.0 && out_next_layer && il > cur_layer &&
                (now_ms() - t_chunk0) >= budget_ms * 0.5) {
                if (prof) prof->total_ms += (now_ms() - t_chunk0);
                *out_next_layer = il;
                return 1;
            }

            if (prepare_moe_desk_plan(m, il, T, probe, probe_user, prof,
                                      &pre_dplan, &step_miss_layers,
                                      &pre_tp, &pre_io0) != 0) {
                goto fail;
            }
            has_pre_dplan = true;
            pre_dplan_waited = (pre_dplan.n_misses == 0);

            cmd = chonk_metal_cmd_begin(m->metal, true);
            if (!cmd) goto fail;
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

            if (is_ragged_prefill) {
                const size_t q_row_b  = (size_t)H_gdp * D_gdp * sizeof(float);
                const size_t k_row_b  = (size_t)H_gdp * D_gdp * R_gdp * sizeof(float);
                const size_t v_row_b  = (size_t)H_gdp * V_gdp * R_gdp * sizeof(float);
                const size_t c_row_b  = (size_t)H_gdp * (D_gdp + R_gdp * (D_gdp + V_gdp)) * sizeof(float);
                const size_t a_row_b  = (size_t)H_gdp * sizeof(float);
                const size_t b_row_b  = (size_t)H_gdp * R_gdp * sizeof(float);
                const size_t g_row_b  = (size_t)H_gdp * V_gdp * sizeof(float);
                const bool tc_dims    = (D_gdp == 128u && V_gdp == 64u && R_gdp == 3u);
                const size_t bpc      = (size_t)H_gdp * (size_t)CHONK_GDP_CHUNK_BYTES_PER_HEAD;

                /* R6-1: Single-super-block fused conv1d+TC GDP across all eligible
                 * slots concurrently (Wave 1: S1, Wave 2: S2, Wave 3: post_norm). */
                bool slot_tc1[CHONK_MAX_SLOTS];
                bool any_tc1 = false, all_tc1 = true;
                for (uint32_t b = 0; b < ragged_n_slots; b++) {
                    uint32_t rc = ragged_row_cnt[b];
                    uint32_t nc = (rc + 15u) / 16u;
                    bool ok = tc_dims && rc >= 32u &&
                              ((size_t)nc * bpc <= (size_t)rc * c_row_b);
                    slot_tc1[b] = ok;
                    if (ok) any_tc1 = true; else all_tc1 = false;
                }

                for (uint32_t b = 0; b < ragged_n_slots; b++) {
                    uint32_t s = ragged_slot_ids[b], r0 = pf_r_off[b], rc = ragged_row_cnt[b];
                    chonk_metal_buf_arg_t qb = m->sc.q_buf;     qb.offset += (size_t)r0 * q_row_b;
                    chonk_metal_buf_arg_t kb = m->sc.k_buf;     kb.offset += (size_t)r0 * k_row_b;
                    chonk_metal_buf_arg_t vb = m->sc.v_buf;     vb.offset += (size_t)r0 * v_row_b;
                    chonk_metal_buf_arg_t mb = m->sc.mixed_buf; mb.offset += (size_t)r0 * c_row_b;
                    chonk_metal_buf_arg_t sc_conv = m->gdp_conv[l->recr_idx];
                    sc_conv.offset += (size_t)s * m->gdp_slot_stride_bytes;
                    if (slot_tc1[b]) {
                        chonk_metal_buf_arg_t ab = m->sc.alpha_buf; ab.offset += (size_t)r0 * a_row_b;
                        chonk_metal_buf_arg_t bb = m->sc.beta_buf;  bb.offset += (size_t)r0 * b_row_b;
                        uint32_t nc = (rc + 15u) / 16u;
                        if (!chonk_ops_gdp_chunk_s1(m->ops, cmd, qb, kb, vb, sc_conv, l->ssm_conv1d.arg,
                                                    ab, bb, l->ssm_a.arg, l->ssm_dt_b.arg, mb,
                                                    rc, H_gdp, D_gdp, V_gdp, R_gdp, 0u, nc))
                            goto fail;
                    } else {
                        if (!chonk_ops_gdp_conv1d_silu(m->ops, cmd, qb, kb, vb, sc_conv, l->ssm_conv1d.arg,
                                                       mb, rc, H_gdp, D_gdp, V_gdp, R_gdp))
                            goto fail;
                    }
                }
                chonk_metal_cmd_barrier(cmd);
                if (any_tc1) {
                    for (uint32_t b = 0; b < ragged_n_slots; b++) {
                        if (!slot_tc1[b]) continue;
                        uint32_t s = ragged_slot_ids[b], r0 = pf_r_off[b], rc = ragged_row_cnt[b];
                        chonk_metal_buf_arg_t qb = m->sc.q_buf;     qb.offset += (size_t)r0 * q_row_b;
                        chonk_metal_buf_arg_t kb = m->sc.k_buf;     kb.offset += (size_t)r0 * k_row_b;
                        chonk_metal_buf_arg_t vb = m->sc.v_buf;     vb.offset += (size_t)r0 * v_row_b;
                        chonk_metal_buf_arg_t mb = m->sc.mixed_buf; mb.offset += (size_t)r0 * c_row_b;
                        chonk_metal_buf_arg_t gb = m->sc.gate_buf;  gb.offset += (size_t)r0 * g_row_b;
                        chonk_metal_buf_arg_t ob = m->sc.gdp_out;   ob.offset += (size_t)r0 * g_row_b;
                        chonk_metal_buf_arg_t sc_conv = m->gdp_conv[l->recr_idx];
                        chonk_metal_buf_arg_t sc_st   = m->gdp_state[l->recr_idx];
                        sc_conv.offset += (size_t)s * m->gdp_slot_stride_bytes;
                        sc_st.offset   += (size_t)s * m->gdp_slot_stride_bytes;
                        uint32_t nc = (rc + 15u) / 16u;
                        if (!chonk_ops_gdp_chunk_s2(m->ops, cmd, mb, gb, sc_st, ob,
                                                    qb, kb, vb, sc_conv,
                                                    rc, H_gdp, D_gdp, V_gdp, R_gdp, 0u, nc, 1u))
                            goto fail;
                    }
                    chonk_metal_cmd_barrier(cmd);
                    if (all_tc1) {
                        if (!chonk_ops_gdp_post_norm(m->ops, cmd, m->sc.gdp_out, l->ssm_norm.arg,
                                                     T, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps))
                            goto fail;
                    } else {
                        for (uint32_t b = 0; b < ragged_n_slots; b++) {
                            if (!slot_tc1[b]) continue;
                            uint32_t r0 = pf_r_off[b], rc = ragged_row_cnt[b];
                            chonk_metal_buf_arg_t ob = m->sc.gdp_out; ob.offset += (size_t)r0 * g_row_b;
                            if (!chonk_ops_gdp_post_norm(m->ops, cmd, ob, l->ssm_norm.arg,
                                                         rc, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps))
                                goto fail;
                        }
                    }
                }
                if (!all_tc1) {
                    for (uint32_t b = 0; b < ragged_n_slots; b++) {
                        if (slot_tc1[b]) continue;
                        uint32_t s = ragged_slot_ids[b], r0 = pf_r_off[b], rc = ragged_row_cnt[b];
                        chonk_metal_buf_arg_t mb = m->sc.mixed_buf; mb.offset += (size_t)r0 * c_row_b;
                        chonk_metal_buf_arg_t ab = m->sc.alpha_buf; ab.offset += (size_t)r0 * a_row_b;
                        chonk_metal_buf_arg_t bb = m->sc.beta_buf;  bb.offset += (size_t)r0 * b_row_b;
                        chonk_metal_buf_arg_t gb = m->sc.gate_buf;  gb.offset += (size_t)r0 * g_row_b;
                        chonk_metal_buf_arg_t ob = m->sc.gdp_out;   ob.offset += (size_t)r0 * g_row_b;
                        chonk_metal_buf_arg_t sc_st = m->gdp_state[l->recr_idx];
                        sc_st.offset += (size_t)s * m->gdp_slot_stride_bytes;
                        if (!chonk_ops_gdp_step(m->ops, cmd, mb, ab, bb, gb,
                                                l->ssm_a.arg, l->ssm_dt_b.arg, l->ssm_norm.arg,
                                                sc_st, ob, rc, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps))
                            goto fail;
                    }
                }
            } else if (is_ragged) {
                if (ragged_row_cnt != NULL && save_gdp_snaps && ragged_total_snaps > 0u) {
                    if (!chonk_ops_gdp_conv1d_silu_ragged_snap(
                            m->ops, cmd,
                            m->sc.q_buf, m->sc.k_buf, m->sc.v_buf,
                            m->gdp_conv[l->recr_idx], l->ssm_conv1d.arg,
                            m->sc.mixed_buf, m->mtp.gdp_conv_snaps[l->recr_idx],
                            m->sc.gdp_slot_ids, m->sc.gdp_row_off,
                            m->sc.gdp_row_cnt, m->sc.gdp_snap_off,
                            ragged_n_slots, H_gdp, D_gdp, V_gdp, R_gdp,
                            gdp_slot_stride_floats))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                    if (!chonk_ops_gdp_step_ragged_snap(
                            m->ops, cmd,
                            m->sc.mixed_buf, m->sc.alpha_buf,
                            m->sc.beta_buf, m->sc.gate_buf,
                            l->ssm_a.arg, l->ssm_dt_b.arg, l->ssm_norm.arg,
                            m->gdp_state[l->recr_idx], m->sc.gdp_out,
                            m->mtp.gdp_state_snaps[l->recr_idx],
                            m->sc.gdp_slot_ids, m->sc.gdp_row_off,
                            m->sc.gdp_row_cnt, m->sc.gdp_snap_off,
                            ragged_n_slots, T, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps,
                            gdp_slot_stride_floats))
                        goto fail;
                } else {
                    if (!chonk_ops_gdp_conv1d_silu_slots(m->ops, cmd,
                                                         m->sc.q_buf, m->sc.k_buf, m->sc.v_buf,
                                                         m->gdp_conv[l->recr_idx], l->ssm_conv1d.arg,
                                                         m->sc.mixed_buf, m->sc.slot_ids,
                                                         T, H_gdp, D_gdp, V_gdp, R_gdp,
                                                         gdp_slot_stride_floats))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                    if (!chonk_ops_gdp_step_slots(m->ops, cmd,
                                                  m->sc.mixed_buf, m->sc.alpha_buf,
                                                  m->sc.beta_buf, m->sc.gate_buf,
                                                  l->ssm_a.arg, l->ssm_dt_b.arg, l->ssm_norm.arg,
                                                  m->gdp_state[l->recr_idx], m->sc.gdp_out,
                                                  m->sc.slot_ids,
                                                  T, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps,
                                                  gdp_slot_stride_floats))
                        goto fail;
                }
            } else {
                chonk_metal_buf_arg_t slot_conv  = m->gdp_conv[l->recr_idx];
                chonk_metal_buf_arg_t slot_state = m->gdp_state[l->recr_idx];
                slot_conv.offset  += gdp_slot_off;
                slot_state.offset += gdp_slot_off;
                if (save_gdp_snaps && T > 1u) {
                    if (!chonk_ops_gdp_conv1d_silu_snap(m->ops, cmd,
                                                        m->sc.q_buf, m->sc.k_buf, m->sc.v_buf,
                                                        slot_conv, l->ssm_conv1d.arg,
                                                        m->sc.mixed_buf, m->mtp.gdp_conv_snaps[l->recr_idx],
                                                        T, H_gdp, D_gdp, V_gdp, R_gdp))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                    if (!chonk_ops_gdp_step_snap(m->ops, cmd,
                                                 m->sc.mixed_buf, m->sc.alpha_buf,
                                                 m->sc.beta_buf, m->sc.gate_buf,
                                                 l->ssm_a.arg, l->ssm_dt_b.arg, l->ssm_norm.arg,
                                                 slot_state, m->sc.gdp_out,
                                                 m->mtp.gdp_state_snaps[l->recr_idx],
                                                 T, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps))
                        goto fail;
                } else if (T >= 32u && D_gdp == 128u && V_gdp == 64u && R_gdp == 3u) {
                    const size_t ws_bytes = (size_t)T * (size_t)H_gdp *
                        (size_t)(D_gdp + R_gdp * (D_gdp + V_gdp)) * sizeof(float);
                    if (!chonk_ops_gdp_fused_prefill_tc(
                            m->ops, cmd,
                            m->sc.q_buf, m->sc.k_buf, m->sc.v_buf,
                            slot_conv, l->ssm_conv1d.arg,
                            m->sc.alpha_buf, m->sc.beta_buf, m->sc.gate_buf,
                            l->ssm_a.arg, l->ssm_dt_b.arg, l->ssm_norm.arg,
                            slot_state, m->sc.gdp_out,
                            m->sc.mixed_buf, ws_bytes,
                            T, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps))
                        goto fail;
                } else {
                    if (!chonk_ops_gdp_conv1d_silu(m->ops, cmd,
                                                   m->sc.q_buf, m->sc.k_buf, m->sc.v_buf,
                                                   slot_conv, l->ssm_conv1d.arg,
                                                   m->sc.mixed_buf, T, H_gdp, D_gdp, V_gdp, R_gdp))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                    if (!chonk_ops_gdp_step(m->ops, cmd,
                                            m->sc.mixed_buf, m->sc.alpha_buf,
                                            m->sc.beta_buf, m->sc.gate_buf,
                                            l->ssm_a.arg, l->ssm_dt_b.arg, l->ssm_norm.arg,
                                            slot_state, m->sc.gdp_out,
                                            T, H_gdp, D_gdp, V_gdp, R_gdp, hp->rms_eps))
                        goto fail;
                }
            }
            chonk_metal_cmd_barrier(cmd);

            if (!linear_auto(m->ops, cmd, m->sc.gdp_out, &l->wo, m->sc.attn_out,
                             T, D, H_gdp * V_gdp))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_hc_write_mix(m->ops, cmd, streams_arg,
                                        l->hc_attn_mix.arg, l->hc_attn_write.arg,
                                        m->sc.attn_out, T, D))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (detail_prof && !(has_pre_dplan && pre_dplan.n_misses > 0) &&
                !sync_and_reset_cmd(m, &cmd, &prof->gdp_ms)) goto fail;
        } else {
            const int mi = l->mqa_idx;
            const uint64_t k_off = (uint64_t)mi * m->kv_layer_stride;
            const uint64_t v_off = k_off + m->kv_k_bytes_per_layer;
            const uint64_t i_off = v_off + m->kv_v_bytes_per_layer;

            const bool need_topk = is_ragged ? (max_n_kv > topk) : (n_kv > topk);
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wq,         m->sc.q_buf,  T, H_q * D_kv, D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wk,         m->sc.k_buf,  T, D_kv,       D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wv,         m->sc.v_buf,  T, D_kv,       D)) goto fail;
            if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_attn_k, m->sc.idx_k0, T, D_idx,      D)) goto fail;
            if (need_topk) {
                if (!chonk_ops_layernorm(m->ops, cmd, m->sc.cur,
                                         l->idx_q_norm.arg, l->idx_q_norm_b.arg,
                                         m->sc.idx_q_ln, T, D, hp->norm_eps))
                    goto fail;
                if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_proj, m->sc.idx_w,
                                 T, H_idx, D))
                    goto fail;
            }
            chonk_metal_cmd_barrier(cmd);

            if (!chonk_ops_layernorm(m->ops, cmd, m->sc.idx_k0,
                                     l->idx_k_norm.arg, l->idx_k_norm_b.arg,
                                     m->sc.idx_k, T, D_idx, hp->norm_eps))
                goto fail;
            if (need_topk) {
                if (!linear_auto(m->ops, cmd, m->sc.idx_q_ln, &l->idx_attn_q_b,
                                 m->sc.idx_q, T, H_idx * D_idx, D))
                    goto fail;
            }
            chonk_metal_cmd_barrier(cmd);

            if (is_ragged_prefill) {
                /* Concurrent KV store across all prefilling slots. */
                for (uint32_t b = 0; b < ragged_n_slots; b++) {
                    uint32_t s = ragged_slot_ids[b], r0 = pf_r_off[b], rc = ragged_row_cnt[b];
                    chonk_metal_buf_arg_t ptab_b = {
                        m->kv_page_table_buf, (size_t)s * m->kv_max_pages * sizeof(uint32_t)
                    };
                    chonk_metal_buf_arg_t kb = m->sc.k_buf; kb.offset += (size_t)r0 * D_kv * sizeof(float);
                    chonk_metal_buf_arg_t vb = m->sc.v_buf; vb.offset += (size_t)r0 * D_kv * sizeof(float);
                    chonk_metal_buf_arg_t ib = m->sc.idx_k; ib.offset += (size_t)r0 * D_idx * sizeof(float);
                    if (!chonk_ops_kv_store_q8_paged(m->ops, cmd, kb, vb, ib,
                                                     slab_ptrs_arg, ptab_b,
                                                     k_off, v_off, i_off,
                                                     pf_pos0[b], rc, D_kv, D_idx))
                        goto fail;
                }
                chonk_metal_cmd_barrier(cmd);

                /* Tensor Core matmul2d Lightning Indexer per long-context slot (shares 16 MiB idx_scores). */
                for (uint32_t b = 0; b < ragged_n_slots; b++) {
                    uint32_t s = ragged_slot_ids[b], r0 = pf_r_off[b], rc = ragged_row_cnt[b];
                    uint32_t n_kv_b = pf_pos0[b] + rc;
                    if (n_kv_b <= topk) continue;
                    chonk_metal_buf_arg_t ptab_b = {
                        m->kv_page_table_buf, (size_t)s * m->kv_max_pages * sizeof(uint32_t)
                    };
                    uint32_t t_step = CHONK_IDX_SCORES_CAP_FLOATS / n_kv_b;
                    if (t_step == 0) t_step = 1;
                    if (t_step > rc) t_step = rc;
                    for (uint32_t ts = 0; ts < rc; ts += t_step) {
                        uint32_t tn = (rc - ts < t_step) ? (rc - ts) : t_step;
                        chonk_metal_buf_arg_t q_sub = m->sc.idx_q;
                        q_sub.offset += (size_t)(r0 + ts) * H_idx * D_idx * sizeof(float);
                        chonk_metal_buf_arg_t w_sub = m->sc.idx_w;
                        w_sub.offset += (size_t)(r0 + ts) * H_idx * sizeof(float);
                        chonk_metal_buf_arg_t tk_sub = m->sc.idx_topk;
                        tk_sub.offset += (size_t)(r0 + ts) * topk * sizeof(int32_t);
                        if (!chonk_ops_lightning_indexer_paged(m->ops, cmd,
                                                               q_sub, slab_ptrs_arg, ptab_b,
                                                               w_sub, m->sc.idx_scores, tk_sub,
                                                               i_off, pf_pos0[b] + ts, tn, n_kv_b,
                                                               H_idx, D_idx, topk))
                            goto fail;
                        chonk_metal_cmd_barrier(cmd);
                    }
                }

                /* Concurrent 8-head Shared-KV cooperative MQA across all prefilling slots! */
                for (uint32_t b = 0; b < ragged_n_slots; b++) {
                    uint32_t s = ragged_slot_ids[b], r0 = pf_r_off[b], rc = ragged_row_cnt[b];
                    uint32_t n_kv_b = pf_pos0[b] + rc;
                    uint32_t use_tk_b = (n_kv_b > topk) ? 1u : 0u;
                    chonk_metal_buf_arg_t ptab_b = {
                        m->kv_page_table_buf, (size_t)s * m->kv_max_pages * sizeof(uint32_t)
                    };
                    chonk_metal_buf_arg_t qb = m->sc.q_buf;    qb.offset += (size_t)r0 * H_q * D_kv * sizeof(float);
                    chonk_metal_buf_arg_t tb = m->sc.idx_topk; tb.offset += (size_t)r0 * topk * sizeof(int32_t);
                    chonk_metal_buf_arg_t ob = m->sc.mqa_out;  ob.offset += (size_t)r0 * H_q * D_kv * sizeof(float);
                    if (!chonk_ops_mqa_attn_paged(m->ops, cmd, qb, slab_ptrs_arg, ptab_b,
                                                  tb, ob, k_off, v_off,
                                                  pf_pos0[b], rc, n_kv_b, H_q, D_kv, topk, use_tk_b))
                        goto fail;
                }
            } else if (is_ragged) {
                if (!chonk_ops_kv_store_q8_slots(m->ops, cmd,
                                                 m->sc.k_buf, m->sc.v_buf, m->sc.idx_k,
                                                 slab_ptrs_arg, all_ptabs_arg,
                                                 m->sc.slot_ids, m->sc.slot_pos,
                                                 k_off, v_off, i_off,
                                                 T, m->kv_max_pages, D_kv, D_idx))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (need_topk) {
                    /* Sub-chunk over B if B*max_n_kv > 4M floats (16 MiB cap). */
                    uint32_t b_step = CHONK_IDX_SCORES_CAP_FLOATS / max_n_kv;
                    if (b_step == 0) b_step = 1;
                    if (b_step > T) b_step = T;
                    for (uint32_t bs = 0; bs < T; bs += b_step) {
                        uint32_t bn = (T - bs < b_step) ? (T - bs) : b_step;
                        chonk_metal_buf_arg_t q_sub = m->sc.idx_q;
                        q_sub.offset += (size_t)bs * H_idx * D_idx * sizeof(float);
                        chonk_metal_buf_arg_t w_sub = m->sc.idx_w;
                        w_sub.offset += (size_t)bs * H_idx * sizeof(float);
                        chonk_metal_buf_arg_t sid_sub = m->sc.slot_ids;
                        sid_sub.offset += (size_t)bs * sizeof(uint32_t);
                        chonk_metal_buf_arg_t pos_sub = m->sc.slot_pos;
                        pos_sub.offset += (size_t)bs * sizeof(uint32_t);
                        chonk_metal_buf_arg_t tk_sub = m->sc.idx_topk;
                        tk_sub.offset += (size_t)bs * topk * sizeof(int32_t);
                        if (!chonk_ops_lightning_indexer_slots(m->ops, cmd,
                                                               q_sub, slab_ptrs_arg, all_ptabs_arg,
                                                               sid_sub, pos_sub, w_sub,
                                                               m->sc.idx_scores, tk_sub, i_off,
                                                               bn, m->kv_max_pages, max_n_kv,
                                                               H_idx, D_idx, topk))
                            goto fail;
                        chonk_metal_cmd_barrier(cmd);
                    }
                }
                if (!chonk_ops_mqa_attn_slots(m->ops, cmd,
                                              m->sc.q_buf, slab_ptrs_arg, all_ptabs_arg,
                                              m->sc.slot_ids, m->sc.slot_pos,
                                              m->sc.idx_topk, m->sc.mqa_out,
                                              k_off, v_off,
                                              T, m->kv_max_pages, H_q, D_kv, topk))
                    goto fail;
            } else {
                if (!chonk_ops_kv_store_q8_paged(m->ops, cmd,
                                                 m->sc.k_buf, m->sc.v_buf, m->sc.idx_k,
                                                 slab_ptrs_arg, page_tab_arg,
                                                 k_off, v_off, i_off,
                                                 pos0, T, D_kv, D_idx))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);

                const uint32_t use_topk = need_topk ? 1u : 0u;
                if (use_topk) {
                    /* Sub-chunk indexer to keep idx_scores <= 16 MiB even at 1.4M ctx. */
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

                if (!chonk_ops_mqa_attn_paged(m->ops, cmd,
                                              m->sc.q_buf, slab_ptrs_arg, page_tab_arg,
                                              m->sc.idx_topk, m->sc.mqa_out,
                                              k_off, v_off,
                                              pos0, T, n_kv, H_q, D_kv, topk, use_topk))
                    goto fail;
            }
            chonk_metal_cmd_barrier(cmd);

            if (!linear_auto(m->ops, cmd, m->sc.mqa_out, &l->wo, m->sc.attn_out,
                             T, D, H_q * D_kv))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_hc_write_mix(m->ops, cmd, streams_arg,
                                        l->hc_attn_mix.arg, l->hc_attn_write.arg,
                                        m->sc.attn_out, T, D))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (detail_prof && !(has_pre_dplan && pre_dplan.n_misses > 0) &&
                !sync_and_reset_cmd(m, &cmd, &prof->mqa_ms)) goto fail;
        }
            } /* end if (!skip_pre_moe) */

        /* 3) FFN or Shortcut Latent MoE sublayer. */
        if (l->has_ffn) {
            if (!skip_pre_moe) {
                if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, streams_arg,
                                               l->hc_ffn_read.arg, l->ffn_norm.arg,
                                               m->sc.cur, T, D, hp->rms_eps))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
            }

            if (!l->is_moe) {
                const uint32_t d_ff = hp->ffn_length[il];
                if (!linear_auto_relu_sqr(m->ops, cmd, m->sc.cur, &l->ffn_up,
                                          m->sc.dense_mid, T, d_ff, D, 16.0f))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (!linear_auto(m->ops, cmd, m->sc.dense_mid, &l->ffn_down,
                                 m->sc.ffn_out, T, D, d_ff))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (!chonk_ops_hc_write_mix(m->ops, cmd, streams_arg,
                                            l->hc_ffn_mix.arg, l->hc_ffn_write.arg,
                                            m->sc.ffn_out, T, D))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (detail_prof && !sync_and_reset_cmd(m, &cmd, &prof->dense_ffn_ms)) goto fail;
            } else if (use_gpu_direct && !skip_pre_moe) {
                /* R3-11: Zero-sync GPU-direct desk fast path! All 34 MoE layers execute
                 * inside ONE single MTLCommandBuffer with hardware indirect miss-abort. */
                const uint32_t d_ff_exp = hp->exp_ffn_length[il];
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
                chonk_metal_cmd_barrier(cmd);

                const uint32_t pack_idx    = ind_cursor;
                const uint32_t sh_up_disps = (l->ffn_up_shexp.type == CHONK_TYPE_Q8_0) ? 1u : 2u;
                const uint32_t up_ind_idx  = (T > 1u) ? (pack_idx + 1u) : 0xFFFFFFFFu;
                const uint32_t dn_ind_idx  = (T > 1u) ? (pack_idx + 2u + sh_up_disps) : 0xFFFFFFFFu;
                chonk_metal_buf_arg_t desk_offs_il = {
                    m->desk_gpu_offs_buf, (size_t)il * n_exp * sizeof(uint64_t)
                };
                if (!chonk_ops_moe_pack_indirect(m->ops, cmd, m->sc.topk_ids, desk_offs_il,
                                                 m->sc.ind_meta, ind_args_arg,
                                                 m->sc.grp_exp, m->sc.grp_start,
                                                 m->sc.grp_count, m->sc.grp_pairs,
                                                 m->sc.all_topk_ids,
                                                 il, T, k_exp, n_exp,
                                                 up_ind_idx, dn_ind_idx, pack_idx + 1u))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);

                chonk_metal_buf_arg_t pool_arg = { m->desk_buf, 0 };
                /* Wave 1 (concurrent): routed moe_up (slot pack_idx+1) + shared ffn_up! */
                if (T > 1u) {
                    if (ind_cursor != up_ind_idx) goto fail;
                    if (!chonk_ops_moe_mxfp4_up_grouped(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                        desk_offs_il, m->sc.grp_exp,
                                                        m->sc.grp_start, m->sc.grp_count,
                                                        m->sc.grp_pairs, m->sc.moe_mid,
                                                        1u /* patched to n_uniq by GPU */,
                                                        k_exp, D_lat, d_ff_exp, 16.0f))
                        goto fail;
                } else {
                    if (!chonk_ops_moe_mxfp4_up(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                desk_offs_il, m->sc.topk_ids,
                                                m->sc.moe_mid, T, k_exp, D_lat,
                                                d_ff_exp, 16.0f))
                        goto fail;
                }
                if (!linear_auto_relu_sqr(m->ops, cmd, m->sc.cur, &l->ffn_up_shexp,
                                          m->sc.sh_mid, T, d_ff_exp, D, 16.0f))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);

                /* Wave 2 (concurrent): routed moe_down (slot dn_ind_idx) + shared ffn_down! */
                if (T > 1u) {
                    if (ind_cursor != dn_ind_idx) goto fail;
                    if (!chonk_ops_moe_mxfp4_down_grouped(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                          desk_offs_il, m->sc.grp_exp,
                                                          m->sc.grp_start, m->sc.grp_count,
                                                          m->sc.grp_pairs, m->sc.pair_lat,
                                                          1u /* patched to n_uniq by GPU */,
                                                          k_exp, D_lat, d_ff_exp, m->up_bytes))
                        goto fail;
                } else {
                    if (!chonk_ops_moe_mxfp4_down_acc(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                      desk_offs_il, m->sc.topk_ids,
                                                      m->sc.topk_w, m->sc.lat_out,
                                                      T, k_exp, D_lat, d_ff_exp, m->up_bytes))
                        goto fail;
                }
                if (!linear_auto(m->ops, cmd, m->sc.sh_mid, &l->ffn_down_shexp,
                                 m->sc.sh_out, T, D, d_ff_exp))
                    goto fail;
                if (T > 1u) {
                    chonk_metal_cmd_barrier(cmd);
                    if (!chonk_ops_moe_weighted_reduce_rmsnorm(m->ops, cmd, m->sc.pair_lat,
                                                               m->sc.topk_w,
                                                               l->ffn_routed_norm.arg,
                                                               m->sc.lat_out,
                                                               T, k_exp, D_lat, hp->rms_eps))
                        goto fail;
                } else {
                    chonk_metal_cmd_barrier(cmd);
                    if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.lat_out,
                                           l->ffn_routed_norm.arg, m->sc.lat_out,
                                           T, D_lat, hp->rms_eps))
                        goto fail;
                }
                chonk_metal_cmd_barrier(cmd);
                if (!linear_auto(m->ops, cmd, m->sc.lat_out, &l->ffn_latent_up,
                                 m->sc.routed_out, T, D, D_lat))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
                if (!chonk_ops_add_hc_write_mix(m->ops, cmd, streams_arg,
                                                l->hc_ffn_mix.arg, l->hc_ffn_write.arg,
                                                m->sc.sh_out, m->sc.routed_out, T, D))
                    goto fail;
                chonk_metal_cmd_barrier(cmd);
            } else {
                const uint32_t d_ff_exp = hp->exp_ffn_length[il];

                if (!has_pre_dplan) {
                    /* Only reached when skip_pre_moe==true (R3-11 GPU-direct miss recovery). */
                    if (prepare_moe_desk_plan(m, il, T, probe, probe_user, prof,
                                              &pre_dplan, &step_miss_layers,
                                              &pre_tp, &pre_io0) != 0) {
                        goto fail;
                    }
                    has_pre_dplan    = true;
                    pre_dplan_waited = (pre_dplan.n_misses == 0);
                }

                const bool use_grouped  = (T > 1u);
                const bool use_moe_gemm = (T >= 16u);
                const uint32_t n_hit_tiles  = pre_tp.n_hit_tiles;
                const uint32_t n_miss_tiles = pre_tp.n_miss_tiles;
                const uint32_t n_tiles      = pre_tp.n_tiles;
                chonk_metal_buf_arg_t pool_arg = { m->desk_buf, 0 };

                if (pre_dplan.n_misses == 0) {
                    /* Fast path: 100% RAM hits — continue encoding into cmd (which already
                     * holds GDP/MQA when pre_route_moe==true!) and DEFER unpin! */
                    if (!cmd) {
                        cmd = chonk_metal_cmd_begin(m->metal, true);
                        if (!cmd) goto fail;
                    }

                    /* Wave 1 (concurrent): shared ffn_up + routed moe_up (disjoint buffers!). */
                    if (!linear_auto_relu_sqr(m->ops, cmd, m->sc.cur, &l->ffn_up_shexp,
                                              m->sc.sh_mid, T, d_ff_exp, D, 16.0f))
                        goto fail;
                    if (use_grouped) {
                        bool ok_up = use_moe_gemm
                            ? dispatch_moe_up_gemm_split(m, cmd, pool_arg, 0u,
                                                         pre_tp.n_hit_m64, pre_tp.n_hit_m32,
                                                         pre_tp.n_hit_m16,
                                                         k_exp, D_lat, d_ff_exp)
                            : chonk_ops_moe_mxfp4_up_grouped(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                             m->sc.exp_offsets, m->sc.grp_exp,
                                                             m->sc.grp_start, m->sc.grp_count,
                                                             m->sc.grp_pairs, m->sc.moe_mid,
                                                             n_tiles, k_exp, D_lat, d_ff_exp, 16.0f);
                        if (!ok_up) goto fail;
                    } else {
                        if (!chonk_ops_moe_mxfp4_up(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                    m->sc.exp_offsets, m->sc.topk_ids,
                                                    m->sc.moe_mid, T, k_exp, D_lat,
                                                    d_ff_exp, 16.0f))
                            goto fail;
                    }
                    chonk_metal_cmd_barrier(cmd);

                    /* Wave 2 (concurrent): shared ffn_down + routed moe_down (sh_mid != pair_lat!). */
                    if (!linear_auto(m->ops, cmd, m->sc.sh_mid, &l->ffn_down_shexp,
                                     m->sc.sh_out, T, D, d_ff_exp))
                        goto fail;
                    if (use_grouped) {
                        bool ok_dn = use_moe_gemm
                            ? dispatch_moe_down_gemm_split(m, cmd, pool_arg, 0u,
                                                           pre_tp.n_hit_m64, pre_tp.n_hit_m32,
                                                           pre_tp.n_hit_m16,
                                                           k_exp, D_lat, d_ff_exp)
                            : chonk_ops_moe_mxfp4_down_grouped(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                               m->sc.exp_offsets, m->sc.grp_exp,
                                                               m->sc.grp_start, m->sc.grp_count,
                                                               m->sc.grp_pairs, m->sc.pair_lat,
                                                               n_tiles, k_exp, D_lat, d_ff_exp, m->up_bytes);
                        if (!ok_dn) goto fail;
                        chonk_metal_cmd_barrier(cmd);
                        if (!chonk_ops_moe_weighted_reduce_rmsnorm(m->ops, cmd, m->sc.pair_lat,
                                                                   m->sc.topk_w,
                                                                   l->ffn_routed_norm.arg,
                                                                   m->sc.lat_out,
                                                                   T, k_exp, D_lat, hp->rms_eps))
                            goto fail;
                    } else {
                        if (!chonk_ops_moe_mxfp4_down_acc(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                          m->sc.exp_offsets, m->sc.topk_ids,
                                                          m->sc.topk_w, m->sc.lat_out,
                                                          T, k_exp, D_lat, d_ff_exp, m->up_bytes))
                            goto fail;
                        chonk_metal_cmd_barrier(cmd);
                        if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.lat_out,
                                               l->ffn_routed_norm.arg, m->sc.lat_out,
                                               T, D_lat, hp->rms_eps))
                            goto fail;
                    }
                    chonk_metal_cmd_barrier(cmd);
                    if (!linear_auto(m->ops, cmd, m->sc.lat_out, &l->ffn_latent_up,
                                     m->sc.routed_out, T, D, D_lat))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                    if (!chonk_ops_add_hc_write_mix(m->ops, cmd, streams_arg,
                                                    l->hc_ffn_mix.arg, l->hc_ffn_write.arg,
                                                    m->sc.sh_out, m->sc.routed_out, T, D))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                    if (detail_prof && !sync_and_reset_cmd(m, &cmd, &prof->moe_exps_ms))
                        goto fail;

                    prev_plan = pre_dplan;
                    has_prev_plan = true;
                    has_pre_dplan = false;
                } else {
                    /* Full-layer GPU/SSD overlap (R3-12): cmd ALREADY contains GDP/MQA +
                     * ffn_norm (when pre_route_moe==true); append shared expert + RAM-hit
                     * moe_up/down and run ALL of it concurrently with NVMe SSD miss fetches! */
                    if (!cmd) {
                        cmd = chonk_metal_cmd_begin(m->metal, true);
                        if (!cmd) goto fail;
                    }

                    if (!linear_auto_relu_sqr(m->ops, cmd, m->sc.cur, &l->ffn_up_shexp,
                                              m->sc.sh_mid, T, d_ff_exp, D, 16.0f))
                        goto fail;
                    if (pre_dplan.n_hits > 0) {
                        bool ok_hit = use_moe_gemm
                            ? dispatch_moe_up_gemm_split(m, cmd, pool_arg, 0u,
                                                         pre_tp.n_hit_m64, pre_tp.n_hit_m32,
                                                         pre_tp.n_hit_m16,
                                                         k_exp, D_lat, d_ff_exp)
                            : (use_grouped
                                ? chonk_ops_moe_mxfp4_up_grouped(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                                 m->sc.exp_offsets, m->sc.grp_exp,
                                                                 m->sc.grp_start, m->sc.grp_count,
                                                                 m->sc.grp_pairs, m->sc.moe_mid,
                                                                 n_hit_tiles, k_exp, D_lat, d_ff_exp, 16.0f)
                                : chonk_ops_moe_mxfp4_up(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                         m->sc.exp_offsets_hit, m->sc.topk_ids,
                                                         m->sc.moe_mid, T, k_exp, D_lat,
                                                         d_ff_exp, 16.0f));
                        if (!ok_hit) goto fail;
                    }
                    chonk_metal_cmd_barrier(cmd);
                    if (!linear_auto(m->ops, cmd, m->sc.sh_mid, &l->ffn_down_shexp,
                                     m->sc.sh_out, T, D, d_ff_exp))
                        goto fail;
                    if (pre_dplan.n_hits > 0 && use_grouped) {
                        bool ok_hdn = use_moe_gemm
                            ? dispatch_moe_down_gemm_split(m, cmd, pool_arg, 0u,
                                                           pre_tp.n_hit_m64, pre_tp.n_hit_m32,
                                                           pre_tp.n_hit_m16,
                                                           k_exp, D_lat, d_ff_exp)
                            : chonk_ops_moe_mxfp4_down_grouped(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                               m->sc.exp_offsets, m->sc.grp_exp,
                                                               m->sc.grp_start, m->sc.grp_count,
                                                               m->sc.grp_pairs, m->sc.pair_lat,
                                                               n_hit_tiles, k_exp, D_lat, d_ff_exp, m->up_bytes);
                        if (!ok_hdn) goto fail;
                    }
                    if (!chonk_metal_cmd_commit_async(cmd))
                        goto fail;

                    int wrc = chonk_desk_wait(m->desk, &pre_dplan);
                    pre_dplan_waited = true;
                    double hit_gpu_ms = 0.0;
                    bool hok = chonk_metal_cmd_wait(cmd, &hit_gpu_ms);
                    chonk_metal_cmd_free(cmd);
                    cmd = NULL;
                    if (prof) {
                        double wall_ov = now_ms() - pre_io0;
                        prof->moe_shared_ms += hit_gpu_ms;
                        if (wall_ov > hit_gpu_ms) prof->moe_desk_io_ms += (wall_ov - hit_gpu_ms);
                    }
                    if (wrc != 0 || !hok) {
                        fprintf(stderr, "chonk_model: desk/overlap error at layer %u\n", il);
                        goto fail;
                    }

                    /* Phase 2: encode compact miss-only moe_up + moe_down + reduce and DEFER unpin! */
                    cmd = chonk_metal_cmd_begin(m->metal, true);
                    if (!cmd) goto fail;

                    if (use_grouped) {
                        chonk_metal_buf_arg_t miss_exp = m->sc.grp_exp;
                        chonk_metal_buf_arg_t miss_st  = m->sc.grp_start;
                        chonk_metal_buf_arg_t miss_cnt = m->sc.grp_count;
                        miss_exp.offset += (size_t)n_hit_tiles * sizeof(uint32_t);
                        miss_st.offset  += (size_t)n_hit_tiles * sizeof(uint32_t);
                        miss_cnt.offset += (size_t)n_hit_tiles * sizeof(uint32_t);
                        bool ok_up = use_moe_gemm
                            ? dispatch_moe_up_gemm_split(m, cmd, pool_arg, n_hit_tiles,
                                                         pre_tp.n_miss_m64, pre_tp.n_miss_m32,
                                                         pre_tp.n_miss_m16,
                                                         k_exp, D_lat, d_ff_exp)
                            : chonk_ops_moe_mxfp4_up_grouped(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                             m->sc.exp_offsets, miss_exp,
                                                             miss_st, miss_cnt,
                                                             m->sc.grp_pairs, m->sc.moe_mid,
                                                             n_miss_tiles, k_exp, D_lat, d_ff_exp, 16.0f);
                        if (!ok_up) goto fail;
                        chonk_metal_cmd_barrier(cmd);
                        bool ok_dn = use_moe_gemm
                            ? dispatch_moe_down_gemm_split(m, cmd, pool_arg, n_hit_tiles,
                                                           pre_tp.n_miss_m64, pre_tp.n_miss_m32,
                                                           pre_tp.n_miss_m16,
                                                           k_exp, D_lat, d_ff_exp)
                            : chonk_ops_moe_mxfp4_down_grouped(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                               m->sc.exp_offsets, miss_exp,
                                                               miss_st, miss_cnt,
                                                               m->sc.grp_pairs, m->sc.pair_lat,
                                                               n_miss_tiles, k_exp, D_lat, d_ff_exp, m->up_bytes);
                        if (!ok_dn) goto fail;
                        chonk_metal_cmd_barrier(cmd);
                        if (!chonk_ops_moe_weighted_reduce_rmsnorm(m->ops, cmd, m->sc.pair_lat,
                                                                   m->sc.topk_w,
                                                                   l->ffn_routed_norm.arg,
                                                                   m->sc.lat_out,
                                                                   T, k_exp, D_lat, hp->rms_eps))
                            goto fail;
                    } else {
                        if (!chonk_ops_moe_mxfp4_up(m->ops, cmd, m->sc.x_lat, pool_arg,
                                                    m->sc.exp_offsets_miss, m->sc.topk_ids,
                                                    m->sc.moe_mid, T, k_exp, D_lat,
                                                    d_ff_exp, 16.0f))
                            goto fail;
                        chonk_metal_cmd_barrier(cmd);
                        if (!chonk_ops_moe_mxfp4_down_acc(m->ops, cmd, m->sc.moe_mid, pool_arg,
                                                          m->sc.exp_offsets, m->sc.topk_ids,
                                                          m->sc.topk_w, m->sc.lat_out,
                                                          T, k_exp, D_lat, d_ff_exp, m->up_bytes))
                            goto fail;
                        chonk_metal_cmd_barrier(cmd);
                        if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.lat_out,
                                               l->ffn_routed_norm.arg, m->sc.lat_out,
                                               T, D_lat, hp->rms_eps))
                            goto fail;
                    }
                    chonk_metal_cmd_barrier(cmd);
                    if (!linear_auto(m->ops, cmd, m->sc.lat_out, &l->ffn_latent_up,
                                     m->sc.routed_out, T, D, D_lat))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                    if (!chonk_ops_add_hc_write_mix(m->ops, cmd, streams_arg,
                                                    l->hc_ffn_mix.arg, l->hc_ffn_write.arg,
                                                    m->sc.sh_out, m->sc.routed_out, T, D))
                        goto fail;
                    chonk_metal_cmd_barrier(cmd);
                    if (detail_prof && !sync_and_reset_cmd(m, &cmd, &prof->moe_exps_ms))
                        goto fail;

                    prev_plan = pre_dplan;
                    has_prev_plan = true;
                    has_pre_dplan = false;
                }
                if (skip_pre_moe) {
                    /* Recovered miss at layer il! Circuit breaker: if this step has already
                     * hit >= 3 miss layers (sudden topic shift), finish this step in direct
                     * per-layer mode (0 wasted re-encodes!); else switch THIS SAME cmd right
                     * back to GPU-direct indirect mode for remaining layers! */
                    resume_moe_layer = UINT32_MAX;
                    gpu_touch_start  = il + 1u;
                    if (step_miss_layers >= 3u) {
                        use_gpu_direct = false;
                        layer_end      = hp->block_count;
                    } else {
                        ind_meta[0] = 0xFFFFFFFFu;
                        ind_cursor  = 0u;
                        chonk_metal_cmd_set_indirect(cmd, m->ind_args_buf, &ind_cursor,
                                                     CHONK_IND_MAX_DISPATCHES);
                    }
                }
            }
        }

        if (probe && (il <= 3 || il == hp->block_count - 1)) {
            if (!sync_and_reset_cmd(m, &cmd, NULL)) goto fail;
            char pname[32];
            snprintf(pname, sizeof(pname), "l_out-%u", il);
            probe(pname, (const float *)arg_host_ptr(streams_arg), NULL,
                  T * 3u * D, probe_user);
        }

        /* Layer-preemptible yield: commit current layer, release desk pins,
         * and yield cleanly at layer boundary (or before chunk-end Layer-40 MTP)
         * so active decoders never stall behind stacked layers or chunk-end MTP! */
        if (budget_ms > 0.0 && out_next_layer) {
            const double elapsed_ms = now_ms() - t_chunk0;
            const bool yield_mid = ((il + 1u) < hp->block_count && elapsed_ms >= budget_ms);
            const bool yield_mtp = ((il + 1u) == hp->block_count && all_rows_hidden &&
                                    elapsed_ms >= budget_ms * 0.5);
            if (yield_mid || yield_mtp) {
                double y_ms = 0.0;
                if (!chonk_metal_cmd_commit_sync(cmd, &y_ms)) goto fail;
                chonk_metal_cmd_free(cmd);
                cmd = NULL;
                if (has_prev_plan) {
                    chonk_desk_unpin(m->desk, &prev_plan);
                    has_prev_plan = false;
                }
                if (prof) prof->total_ms += (now_ms() - t_chunk0);
                *out_next_layer = il + 1u;
                return 1;
            }
        }
    }

        if (layer_end == hp->block_count) {
            if (is_ragged_prefill) {
                pf_n_lg = 0;
        if (all_rows_hidden) {
            if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, streams_arg,
                                           m->hc_head_read.arg, m->output_norm.arg,
                                           m->sc.result_norm, T, D, hp->rms_eps))
                goto fail;
        }
        for (uint32_t b = 0; b < ragged_n_slots; b++) {
            if (!ragged_logits_mask[b]) continue;
            uint32_t last_row = pf_r_off[b] + ragged_row_cnt[b] - 1u;
            chonk_metal_buf_arg_t sr = streams_arg;
            sr.offset += (size_t)last_row * 3u * D * sizeof(float);
            chonk_metal_buf_arg_t dst = m->sc.cur;
            dst.offset += (size_t)pf_n_lg * D * sizeof(float);
            if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, sr,
                                           m->hc_head_read.arg, m->output_norm.arg,
                                           dst, 1u, D, hp->rms_eps))
                goto fail;
            pf_lg_idx[pf_n_lg++] = b;
        }
        if (pf_n_lg > 0u) {
            chonk_metal_cmd_barrier(cmd);
            if (!linear_auto(m->ops, cmd, m->sc.cur, &m->output_weight,
                             m->sc.logits_out, pf_n_lg, hp->vocab_size, D))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_logits_stats(m->ops, cmd, m->sc.logits_out,
                                        m->sc.logit_stats_partials, m->sc.logit_stats,
                                        pf_n_lg, hp->vocab_size))
                goto fail;
        }
    } else if (all_rows_hidden) {
        if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, streams_arg,
                                       m->hc_head_read.arg, m->output_norm.arg,
                                       m->sc.result_norm, T, D, hp->rms_eps))
            goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (all_rows_logits) {
            if (!linear_auto(m->ops, cmd, m->sc.result_norm, &m->output_weight,
                             m->sc.logits_out, T, hp->vocab_size, D))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_logits_stats(m->ops, cmd, m->sc.logits_out,
                                        m->sc.logit_stats_partials, m->sc.logit_stats,
                                        T, hp->vocab_size))
                goto fail;
        } else if (compute_logits) {
            chonk_metal_buf_arg_t last_rn = m->sc.result_norm;
            last_rn.offset += (size_t)(T - 1u) * D * sizeof(float);
            if (!linear_auto(m->ops, cmd, last_rn, &m->output_weight,
                             m->sc.logits_out, 1, hp->vocab_size, D))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_logits_stats(m->ops, cmd, m->sc.logits_out,
                                        m->sc.logit_stats_partials, m->sc.logit_stats,
                                        1u, hp->vocab_size))
                goto fail;
        }
    } else if (compute_logits) {
        chonk_metal_buf_arg_t last_streams = streams_arg;
        last_streams.offset += (size_t)(T - 1u) * 3u * D * sizeof(float);
        if (!chonk_ops_hc_read_rmsnorm(m->ops, cmd, last_streams,
                                       m->hc_head_read.arg, m->output_norm.arg,
                                       m->sc.result_norm, 1, D, hp->rms_eps))
            goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (!linear_auto(m->ops, cmd, m->sc.result_norm, &m->output_weight,
                         m->sc.logits_out, 1, hp->vocab_size, D))
            goto fail;
        chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_logits_stats(m->ops, cmd, m->sc.logits_out,
                                        m->sc.logit_stats_partials, m->sc.logit_stats,
                                        1u, hp->vocab_size))
                goto fail;
        }
        } /* end if (layer_end == hp->block_count) */

        if (use_gpu_direct) {
            ind_meta[1] = ind_cursor;
        }
        double tail_ms = 0.0;
        if (!chonk_metal_cmd_commit_sync(cmd, &tail_ms)) goto fail;
        chonk_metal_cmd_free(cmd);
        cmd = NULL;
        if (has_prev_plan) {
            chonk_desk_unpin(m->desk, &prev_plan);
            has_prev_plan = false;
        }
        if (use_gpu_direct) {
            const uint32_t miss_il   = ind_meta[0];
            const uint32_t touch_end = (miss_il == 0xFFFFFFFFu) ? layer_end : miss_il;
            uint32_t hit_layers[CHONK_MAX_LAYERS];
            uint32_t n_hl = 0;
            for (uint32_t il = gpu_touch_start; il < touch_end; il++) {
                if (m->layers[il].has_ffn && m->layers[il].is_moe) {
                    hit_layers[n_hl++] = il;
                }
            }
            if (n_hl > 0u) {
                const int32_t *all_ids = (const int32_t *)arg_host_ptr(m->sc.all_topk_ids);
                uint32_t nh = chonk_desk_touch_gpu_hits(m->desk, hit_layers, n_hl,
                                                        all_ids, T * k_exp);
                if (prof) prof->desk_hits += nh;
            }
            if (prof) prof->moe_route_ms += tail_ms;
            if (miss_il == 0xFFFFFFFFu) {
                if (layer_end < hp->block_count) {
                    cur_layer        = layer_end;
                    resume_moe_layer = UINT32_MAX;
                    continue; /* advance to next GPU-direct window! */
                }
                break; /* ALL 40 layers + lm_head completed in zero-sync GPU-direct path! */
            }
            if (miss_il >= hp->block_count) goto fail;
            cur_layer        = miss_il;
            resume_moe_layer = miss_il;
            continue; /* Recover miss at layer miss_il and resume! */
        }
        if (prof && (compute_logits || all_rows_logits || pf_n_lg > 0u)) prof->lm_head_ms += tail_ms;
        break;
    }
    if (gpu_direct_eligible) {
        m->gpu_direct_miss_ema = 0.5 * m->gpu_direct_miss_ema + 0.5 * (double)step_miss_layers;
    }

    if (all_rows_hidden && out_hidden_all) {
        memcpy(out_hidden_all, arg_host_ptr(m->sc.result_norm),
               (size_t)T * D * sizeof(float));
    }
    const chonk_logit_stat_t *lstats = (const chonk_logit_stat_t *)arg_host_ptr(m->sc.logit_stats);
    if (is_ragged_prefill) {
        if (pf_n_lg > 0u) {
            for (uint32_t i = 0; i < pf_n_lg; i++) {
                if (lstats[i].has_nan_inf) {
                    fprintf(stderr, "chonk_model_prefill_batch: NaN/Inf at row %u\n", i);
                    return -1;
                }
            }
            if (out_logits) {
                const float *lg = (const float *)arg_host_ptr(m->sc.logits_out);
                for (uint32_t i = 0; i < pf_n_lg; i++) {
                    memcpy(out_logits + (size_t)pf_lg_idx[i] * hp->vocab_size,
                           lg + (size_t)i * hp->vocab_size,
                           (size_t)hp->vocab_size * sizeof(float));
                }
            }
        }
    } else if (all_rows_logits) {
        for (uint32_t r = 0; r < T; r++) {
            if (lstats[r].has_nan_inf) {
                fprintf(stderr, "chonk_model_forward: NaN/Inf at verify row %u\n", r);
                return -1;
            }
        }
        if (out_logits) {
            memcpy(out_logits, arg_host_ptr(m->sc.logits_out),
                   (size_t)T * hp->vocab_size * sizeof(float));
        }
    } else if (compute_logits) {
        if (lstats[0].has_nan_inf) {
            fprintf(stderr, "chonk_model_forward: NaN/Inf at logit (pos=%u)\n",
                    pos0 + T - 1u);
            return -1;
        }
        const float *rn = (const float *)arg_host_ptr(m->sc.result_norm);
        const float *lg = (const float *)arg_host_ptr(m->sc.logits_out);
        if (probe) {
            const float *rn_last = all_rows_hidden ? (rn + (size_t)(T - 1u) * D) : rn;
            probe("result_norm", rn_last, NULL, D, probe_user);
            probe("result_output", lg, NULL, hp->vocab_size, probe_user);
        }
        if (out_logits) {
            memcpy(out_logits, lg, (size_t)hp->vocab_size * sizeof(float));
        }
    }

    if (is_ragged) {
        if (ragged_row_cnt != NULL) {
            for (uint32_t b = 0; b < ragged_n_slots; b++) {
                m->slot_seq_pos[ragged_slot_ids[b]] += ragged_row_cnt[b];
            }
        } else {
            for (uint32_t b = 0; b < T; b++) {
                m->slot_seq_pos[ragged_slot_ids[b]]++;
            }
        }
    } else {
        m->slot_seq_pos[slot] += T;
    }
    if (prof) {
        prof->n_tokens += T;
        prof->total_ms += (now_ms() - t_chunk0);
    }
    return 0;

fail:
    if (cmd) chonk_metal_cmd_free(cmd);
    if (has_pre_dplan) {
        if (!pre_dplan_waited && pre_dplan.n_misses > 0) chonk_desk_wait(m->desk, &pre_dplan);
        chonk_desk_unpin(m->desk, &pre_dplan);
    }
    if (has_prev_plan) chonk_desk_unpin(m->desk, &prev_plan);
    return -1;
}

static int forward_chunk(chonk_model_t         *m,
                         uint32_t               slot,
                         const uint32_t        *ragged_slot_ids,
                         const int32_t         *tokens,
                         const float           *embd_override,
                         uint32_t               T,
                         bool                   compute_logits,
                         bool                   all_rows_hidden,
                         bool                   all_rows_logits,
                         bool                   save_gdp_snaps,
                         float                 *out_logits,
                         float                 *out_hidden_all,
                         chonk_model_probe_fn   probe,
                         void                  *probe_user,
                         chonk_model_profile_t *prof) {
    return forward_chunk_ex(m, slot, ragged_slot_ids, 0u, NULL, NULL, tokens, embd_override, T,
                            compute_logits, all_rows_hidden, all_rows_logits,
                            save_gdp_snaps, out_logits, out_hidden_all,
                            probe, probe_user, prof, NULL, 0u, 0.0, NULL);
}

int chonk_model_slot_forward_prefill(chonk_model_t         *m,
                                     uint32_t               slot,
                                     const int32_t         *tokens,
                                     uint32_t               n_tokens,
                                     bool                   compute_logits,
                                     float                 *out_logits_last,
                                     chonk_model_profile_t *prof) {
    if (!m || slot >= m->n_slots || !tokens || n_tokens == 0) return -1;
    uint32_t off = 0;
    while (off < n_tokens) {
        uint32_t chunk = n_tokens - off;
        if (chunk > m->max_batch_tokens) chunk = m->max_batch_tokens;
        bool is_last = (off + chunk == n_tokens);
        if (forward_chunk(m, slot, NULL, tokens + off, NULL, chunk,
                          is_last && compute_logits,
                          false, false, false,
                          (is_last && compute_logits) ? out_logits_last : NULL, NULL,
                          NULL, NULL, prof) != 0) {
            return -1;
        }
        off += chunk;
    }
    return 0;
}

int chonk_model_embed_tokens(const chonk_model_t *m,
                             const int32_t       *tokens,
                             uint32_t             n_tokens,
                             float               *out_embds) {
    if (!m || !tokens || !out_embds || n_tokens == 0u) return -1;
    if (m->token_embd.type != CHONK_TYPE_Q8_0) return -1;
    const uint32_t D = m->hp.n_embd;
    const uint32_t V = m->hp.vocab_size;
    if (D == 0u || (D % 32u) != 0u) return -1;
    const uint8_t *base = (const uint8_t *)arg_host_ptr(m->token_embd.arg);
    if (!base) return -1;
    const size_t row_bytes = (size_t)(D / 32u) * 34u;
    for (uint32_t t = 0u; t < n_tokens; t++) {
        int32_t tid = tokens[t];
        if (tid < 0 || (uint32_t)tid >= V) return -1;
        chonk_dequant_q8_0(base + (size_t)(uint32_t)tid * row_bytes,
                           out_embds + (size_t)t * D, D);
    }
    return 0;
}

int chonk_model_slot_forward_prefill_embd(chonk_model_t         *m,
                                          uint32_t               slot,
                                          const float           *embds,
                                          uint32_t               n_tokens,
                                          bool                   compute_logits,
                                          float                 *out_logits_last,
                                          chonk_model_profile_t *prof) {
    if (!m || slot >= m->n_slots || !embds || n_tokens == 0) return -1;
    const uint32_t D = m->hp.n_embd;
    uint32_t off = 0;
    while (off < n_tokens) {
        uint32_t chunk = n_tokens - off;
        if (chunk > m->max_batch_tokens) chunk = m->max_batch_tokens;
        bool is_last = (off + chunk == n_tokens);
        if (forward_chunk(m, slot, NULL, NULL, embds + (size_t)off * D, chunk,
                          is_last && compute_logits,
                          false, false, false,
                          (is_last && compute_logits) ? out_logits_last : NULL, NULL,
                          NULL, NULL, prof) != 0) {
            return -1;
        }
        off += chunk;
    }
    return 0;
}

int chonk_model_decode_batch(chonk_model_t         *m,
                             const uint32_t        *slot_ids,
                             const int32_t         *tokens,
                             uint32_t               B,
                             float                 *out_logits_flat,
                             chonk_model_profile_t *prof) {
    if (!m || !slot_ids || !tokens || B == 0 || B > m->n_slots) return -1;
    if (B == 1u) {
        return forward_chunk(m, slot_ids[0], NULL, tokens, NULL, 1u,
                             true, false, false, false,
                             out_logits_flat, NULL, NULL, NULL, prof);
    }
    return forward_chunk(m, slot_ids[0], slot_ids, tokens, NULL, B,
                         true, true /* all_rows_hidden */, true /* all_rows_logits */,
                         false, out_logits_flat, NULL, NULL, NULL, prof);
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
        if (forward_chunk(m, 0u, NULL, tokens + off, NULL, chunk, is_last,
                          false, false, false,
                          is_last ? out_logits_last : NULL, NULL,
                          probe, probe_user, prof) != 0) {
            return -1;
        }
        off += chunk;
    }
    return 0;
}

/* ------------------------------------------------------------------ */
/* Native MTP Layer 40 forward pass & speculative decoding API         */
/* ------------------------------------------------------------------ */

static int mtp_forward_chunk_ex(chonk_model_t         *m,
                                uint32_t               slot,
                                const int32_t         *tokens,
                                const float           *embds, /* optional [T, D] when tokens==NULL */
                                const float           *h_in,  /* [T, D] */
                                uint32_t               pos0,
                                uint32_t               T,
                                bool                   compute_logits,
                                float                 *out_h_last,      /* [D] or NULL */
                                float                 *out_logits_last, /* [V] or NULL */
                                chonk_model_profile_t *prof) {
    if (slot >= m->n_slots) return -1;
    const chonk_hparams_t *hp = &m->hp;
    const chonk_layer_w_t *l  = &m->mtp.layer;
    const uint32_t D        = hp->n_embd;
    const uint32_t H_q      = hp->n_head;
    const uint32_t D_kv     = hp->key_length;
    const uint32_t H_idx    = hp->indexer_n_head;
    const uint32_t D_idx    = hp->indexer_head_size;
    const uint32_t topk     = hp->indexer_top_k;
    const uint32_t n_exp    = hp->n_expert;
    const uint32_t k_exp    = hp->n_expert_used;
    const uint32_t D_lat    = hp->moe_latent_size;
    const uint32_t d_ff_exp = m->mtp.d_ff_exp;
    const uint32_t n_kv     = pos0 + T;
    const bool     kv_only  = (!compute_logits && out_h_last == NULL);

    if (n_kv > m->max_seq_len) return -1;

    const uint32_t need_pages = (n_kv + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
    if (need_pages > m->mtp.kv_pages_alloc[slot]) {
        uint32_t add = need_pages - m->mtp.kv_pages_alloc[slot];
        uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                         (size_t)slot * m->kv_max_pages;
        if (chonk_kv_pool_alloc_pages(m->mtp.kv_pool, add,
                                      ptab + m->mtp.kv_pages_alloc[slot]) != CHONK_KV_OK) {
            fprintf(stderr, "chonk_model_mtp: KV pool exhausted on slot %u at %u pages\n",
                    slot, need_pages);
            return -1;
        }
        m->mtp.kv_pages_alloc[slot] = need_pages;
    }

    if (embds) {
        memcpy(arg_host_ptr(m->sc.cur), embds, (size_t)T * D * sizeof(float));
    } else {
        memcpy(arg_host_ptr(m->sc.tok_ids), tokens, (size_t)T * sizeof(int32_t));
    }
    memcpy(arg_host_ptr(m->mtp.sc_h_in), h_in, (size_t)T * D * sizeof(float));

    chonk_metal_buf_arg_t slab_ptrs_arg = { m->mtp.kv_slab_ptrs_buf, 0 };
    chonk_metal_buf_arg_t page_tab_arg  = {
        m->mtp.kv_page_table_buf, (size_t)slot * m->kv_max_pages * sizeof(uint32_t)
    };
    chonk_metal_buf_arg_t exps_pool_arg = { m->mtp.exps_buf, 0 };
    chonk_metal_buf_arg_t exps_offs_arg = { m->mtp.exp_offsets_buf, 0 };

    /* Single concurrent command buffer — ZERO mid-layer CPU sync (all 512 experts pinned)! */
    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(m->metal, true);
    if (!cmd) return -1;

    /* 1) eh_proj(concat(rmsnorm(embed(tok), enorm), rmsnorm(h_in, hnorm))) -> x */
    if (!embds) {
        if (!chonk_ops_embed_q8_0(m->ops, cmd, m->sc.tok_ids, m->token_embd.arg, m->sc.cur, T, D)) goto fail;
    }
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_h_in, m->mtp.hnorm.arg, m->mtp.sc_h_in, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.cur, m->mtp.enorm.arg, m->sc.cur, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_concat2(m->ops, cmd, m->sc.cur, m->mtp.sc_h_in, m->mtp.sc_eh_cat, T, D)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->mtp.sc_eh_cat, &m->mtp.eh_proj, m->mtp.sc_x, T, D, 2u * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);

    /* 2) Sparse MQA + Lightning Indexer on blk.40's dedicated KV pool. */
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_x, l->attn_norm.arg, m->sc.cur, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    const uint64_t k_off = 0u;
    const uint64_t v_off = m->kv_k_bytes_per_layer;
    const uint64_t i_off = v_off + m->kv_v_bytes_per_layer;
    const uint32_t use_topk = (!kv_only && n_kv > topk) ? 1u : 0u;

    if (!kv_only) {
        if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wq,     m->sc.q_buf,  T, H_q * D_kv, D)) goto fail;
    }
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wk,         m->sc.k_buf,  T, D_kv,       D)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wv,         m->sc.v_buf,  T, D_kv,       D)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_attn_k, m->sc.idx_k0, T, D_idx,      D)) goto fail;
    if (use_topk) {
        if (!chonk_ops_layernorm(m->ops, cmd, m->sc.cur, l->idx_q_norm.arg, l->idx_q_norm_b.arg,
                                 m->sc.idx_q_ln, T, D, hp->norm_eps)) goto fail;
        if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_proj, m->sc.idx_w, T, H_idx, D)) goto fail;
    }
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_layernorm(m->ops, cmd, m->sc.idx_k0, l->idx_k_norm.arg, l->idx_k_norm_b.arg,
                             m->sc.idx_k, T, D_idx, hp->norm_eps)) goto fail;
    if (use_topk) {
        if (!linear_auto(m->ops, cmd, m->sc.idx_q_ln, &l->idx_attn_q_b, m->sc.idx_q, T, H_idx * D_idx, D)) goto fail;
    }
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_kv_store_q8_paged(m->ops, cmd, m->sc.k_buf, m->sc.v_buf, m->sc.idx_k,
                                     slab_ptrs_arg, page_tab_arg, k_off, v_off, i_off,
                                     pos0, T, D_kv, D_idx)) goto fail;

    /* Skip dead attention/MoE work during prefill & catch-up (only KV persists!). */
    if (kv_only) {
        double gpu_ms = 0.0;
        if (!chonk_metal_cmd_commit_sync(cmd, &gpu_ms)) goto fail;
        chonk_metal_cmd_free(cmd);
        cmd = NULL;
        if (prof) prof->moe_exps_ms += gpu_ms;
        return 0;
    }

    chonk_metal_cmd_barrier(cmd);
    if (use_topk) {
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
            if (!chonk_ops_lightning_indexer_paged(m->ops, cmd, q_sub, slab_ptrs_arg, page_tab_arg,
                                                   w_sub, m->sc.idx_scores, tk_sub, i_off,
                                                   pos0 + ts, tn, n_kv, H_idx, D_idx, topk))
                goto fail;
            chonk_metal_cmd_barrier(cmd);
        }
    }
    if (!chonk_ops_mqa_attn_paged(m->ops, cmd, m->sc.q_buf, slab_ptrs_arg, page_tab_arg,
                                  m->sc.idx_topk, m->sc.mqa_out, k_off, v_off,
                                  pos0, T, n_kv, H_q, D_kv, topk, use_topk)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->sc.mqa_out, &l->wo, m->sc.attn_out, T, D, H_q * D_kv)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_add(m->ops, cmd, m->mtp.sc_x, m->sc.attn_out, m->mtp.sc_res, T * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);

    /* 3) Shortcut Latent MoE (shared from residual, routed from pre-attn x!). */
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_res, l->ffn_norm.arg, m->sc.cur, T, D, hp->rms_eps)) goto fail;
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_x, l->ffn_pre_exp_norm.arg, m->sc.routed_in, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->sc.routed_in, &l->ffn_gate_inp, m->sc.router_logits, T, n_exp, D)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.routed_in, &l->ffn_latent_down, m->sc.x_lat, T, D_lat, D)) goto fail;
    if (!linear_auto_relu_sqr(m->ops, cmd, m->sc.cur, &l->ffn_up_shexp, m->sc.sh_mid, T, d_ff_exp, D, 16.0f)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_moe_route(m->ops, cmd, m->sc.router_logits, l->exp_probs_b.arg,
                             m->sc.topk_ids, m->sc.topk_w, T, n_exp, k_exp,
                             hp->expert_weights_scale)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.sh_mid, &l->ffn_down_shexp, m->sc.sh_out, T, D, d_ff_exp)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (T >= 16u) {
        double tmp_ms = 0.0;
        if (!chonk_metal_cmd_commit_sync(cmd, &tmp_ms)) goto fail;
        chonk_metal_cmd_free(cmd);
        cmd = NULL;
        if (prof) prof->moe_exps_ms += tmp_ms;

        const int32_t *ids = (const int32_t *)arg_host_ptr(m->sc.topk_ids);
        uint32_t exp_cnt[512];
        memset(exp_cnt, 0, sizeof(exp_cnt));
        uint32_t uniq[512];
        uint32_t n_uniq = 0;
        for (uint32_t i = 0; i < T * k_exp; i++) {
            uint32_t e = (uint32_t)ids[i];
            if (exp_cnt[e] == 0) uniq[n_uniq++] = e;
            exp_cnt[e]++;
        }
        uint32_t *g_exp   = (uint32_t *)arg_host_ptr(m->sc.grp_exp);
        uint32_t *g_start = (uint32_t *)arg_host_ptr(m->sc.grp_start);
        uint32_t *g_count = (uint32_t *)arg_host_ptr(m->sc.grp_count);
        uint32_t *g_pairs = (uint32_t *)arg_host_ptr(m->sc.grp_pairs);
        uint32_t cur_off[512];
        uint32_t run = 0;
        uint32_t n_tiles = 0;
        for (uint32_t a = 0; a < n_uniq; a++) {
            uint32_t e = uniq[a];
            uint32_t cnt = exp_cnt[e];
            cur_off[e] = run;
            for (uint32_t off = 0; off < cnt; off += 64u) {
                uint32_t tc = (cnt - off < 64u) ? (cnt - off) : 64u;
                g_exp[n_tiles] = e; g_start[n_tiles] = run + off; g_count[n_tiles] = tc;
                n_tiles++;
            }
            run += cnt;
        }
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t j = 0; j < k_exp; j++) {
                uint32_t e = (uint32_t)ids[t * k_exp + j];
                g_pairs[cur_off[e]++] = (t << 4) | j;
            }
        }
        cmd = chonk_metal_cmd_begin(m->metal, true);
        if (!cmd) goto fail;
        if (!chonk_ops_moe_mxfp4_up_gemm(m->ops, cmd, m->sc.x_lat, exps_pool_arg, exps_offs_arg,
                                         m->sc.grp_exp, m->sc.grp_start, m->sc.grp_count, m->sc.grp_pairs,
                                         m->sc.moe_mid, n_tiles, k_exp, D_lat, d_ff_exp, 16.0f)) goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (!chonk_ops_moe_mxfp4_down_gemm(m->ops, cmd, m->sc.moe_mid, exps_pool_arg, exps_offs_arg,
                                           m->sc.grp_exp, m->sc.grp_start, m->sc.grp_count, m->sc.grp_pairs,
                                           m->sc.pair_lat, n_tiles, k_exp, D_lat, d_ff_exp, m->mtp.up_bytes)) goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (!chonk_ops_moe_weighted_reduce_rmsnorm(m->ops, cmd, m->sc.pair_lat, m->sc.topk_w,
                                                   l->ffn_routed_norm.arg, m->sc.lat_out,
                                                   T, k_exp, D_lat, hp->rms_eps)) goto fail;
    } else {
        if (!chonk_ops_moe_mxfp4_up(m->ops, cmd, m->sc.x_lat, exps_pool_arg, exps_offs_arg,
                                    m->sc.topk_ids, m->sc.moe_mid, T, k_exp, D_lat, d_ff_exp, 16.0f)) goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (!chonk_ops_moe_mxfp4_down_acc(m->ops, cmd, m->sc.moe_mid, exps_pool_arg, exps_offs_arg,
                                          m->sc.topk_ids, m->sc.topk_w, m->sc.lat_out,
                                          T, k_exp, D_lat, d_ff_exp, m->mtp.up_bytes)) goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.lat_out, l->ffn_routed_norm.arg, m->sc.lat_out, T, D_lat, hp->rms_eps)) goto fail;
    }
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->sc.lat_out, &l->ffn_latent_up, m->sc.routed_out, T, D, D_lat)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_add(m->ops, cmd, m->sc.sh_out, m->sc.routed_out, m->sc.routed_out, T * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_add(m->ops, cmd, m->mtp.sc_res, m->sc.routed_out, m->mtp.sc_res, T * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);

    /* 4) shared_head_norm (+ optional output.weight on last token). */
    if (compute_logits || out_h_last) {
        chonk_metal_buf_arg_t last_res = m->mtp.sc_res;
        last_res.offset += (size_t)(T - 1u) * D * sizeof(float);
        if (!chonk_ops_rmsnorm(m->ops, cmd, last_res, m->mtp.shared_head_norm.arg,
                               m->sc.result_norm, 1, D, hp->rms_eps)) goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (compute_logits) {
            if (!linear_auto(m->ops, cmd, m->sc.result_norm, &m->output_weight,
                             m->sc.logits_out, 1, hp->vocab_size, D)) goto fail;
            chonk_metal_cmd_barrier(cmd);
            if (!chonk_ops_logits_stats(m->ops, cmd, m->sc.logits_out,
                                        m->sc.logit_stats_partials, m->sc.logit_stats,
                                        1u, hp->vocab_size)) goto fail;
        }
    }

    double gpu_ms = 0.0;
    if (!chonk_metal_cmd_commit_sync(cmd, &gpu_ms)) goto fail;
    chonk_metal_cmd_free(cmd);
    cmd = NULL;
    if (prof) prof->moe_exps_ms += gpu_ms;

    if (out_h_last) {
        memcpy(out_h_last, arg_host_ptr(m->sc.result_norm), (size_t)D * sizeof(float));
    }
    if (compute_logits && out_logits_last) {
        memcpy(out_logits_last, arg_host_ptr(m->sc.logits_out),
               (size_t)hp->vocab_size * sizeof(float));
    }
    return 0;

fail:
    if (cmd) chonk_metal_cmd_free(cmd);
    return -1;
}

bool chonk_model_has_mtp(const chonk_model_t *m) {
    return m && m->mtp.enabled;
}

static int mtp_forward_chunk(chonk_model_t         *m,
                             uint32_t               slot,
                             const int32_t         *tokens,
                             const float           *h_in,
                             uint32_t               pos0,
                             uint32_t               T,
                             bool                   compute_logits,
                             float                 *out_h_last,
                             float                 *out_logits_last,
                             chonk_model_profile_t *prof) {
    return mtp_forward_chunk_ex(m, slot, tokens, NULL, h_in, pos0, T,
                                compute_logits, out_h_last, out_logits_last, prof);
}

chonk_kv_pool_t *chonk_model_mtp_kv_pool(chonk_model_t *m) {
    return (m && m->mtp.enabled) ? m->mtp.kv_pool : NULL;
}

int chonk_model_slot_mtp_prefill(chonk_model_t         *m,
                                 uint32_t               slot,
                                 const int32_t         *tokens,
                                 uint32_t               n_tokens,
                                 float                 *out_logits_last,
                                 chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || !tokens || n_tokens == 0) return -1;
    const uint32_t D = m->hp.n_embd;
    float *h_chunk = (float *)malloc((size_t)m->max_batch_tokens * D * sizeof(float));
    float *h_shift = (float *)malloc((size_t)m->max_batch_tokens * D * sizeof(float));
    if (!h_chunk || !h_shift) { free(h_chunk); free(h_shift); return -1; }
    float *slot_ph = m->mtp.pending_h + (size_t)slot * D;

    uint32_t off = 0;
    while (off < n_tokens) {
        uint32_t chunk = n_tokens - off;
        if (chunk > m->max_batch_tokens) chunk = m->max_batch_tokens;
        bool is_last = (off + chunk == n_tokens);
        bool need_logits = is_last && (out_logits_last != NULL);
        uint32_t pos0 = m->slot_seq_pos[slot];

        if (forward_chunk(m, slot, NULL, tokens + off, NULL, chunk, need_logits,
                          true /* all_rows_hidden */, false, false,
                          need_logits ? out_logits_last : NULL, h_chunk,
                          NULL, NULL, prof) != 0) {
            free(h_chunk); free(h_shift);
            return -1;
        }
        /* Shift right by 1: row 0 uses previous pending_h (zeros at pos 0),
         * row k>0 uses h_chunk[k-1]. Matches llama.cpp draft-mtp exact contract. */
        memcpy(h_shift, slot_ph, (size_t)D * sizeof(float));
        if (chunk > 1u) {
            memcpy(h_shift + D, h_chunk, (size_t)(chunk - 1u) * D * sizeof(float));
        }
        if (mtp_forward_chunk(m, slot, tokens + off, h_shift, pos0, chunk,
                              false, NULL, NULL, prof) != 0) {
            free(h_chunk); free(h_shift);
            return -1;
        }
        memcpy(slot_ph, h_chunk + (size_t)(chunk - 1u) * D, (size_t)D * sizeof(float));
        off += chunk;
    }

    free(h_chunk);
    free(h_shift);
    return 0;
}

int chonk_model_slot_mtp_prefill_embd(chonk_model_t         *m,
                                      uint32_t               slot,
                                      const float           *embds,
                                      uint32_t               n_tokens,
                                      float                 *out_logits_last,
                                      chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || !embds || n_tokens == 0) return -1;
    const uint32_t D = m->hp.n_embd;
    float *h_chunk = (float *)malloc((size_t)m->max_batch_tokens * D * sizeof(float));
    float *h_shift = (float *)malloc((size_t)m->max_batch_tokens * D * sizeof(float));
    if (!h_chunk || !h_shift) { free(h_chunk); free(h_shift); return -1; }
    float *slot_ph = m->mtp.pending_h + (size_t)slot * D;

    uint32_t off = 0;
    while (off < n_tokens) {
        uint32_t chunk = n_tokens - off;
        if (chunk > m->max_batch_tokens) chunk = m->max_batch_tokens;
        bool is_last = (off + chunk == n_tokens);
        bool need_logits = is_last && (out_logits_last != NULL);
        uint32_t pos0 = m->slot_seq_pos[slot];
        const float *e_ptr = embds + (size_t)off * D;

        if (forward_chunk(m, slot, NULL, NULL, e_ptr, chunk, need_logits,
                          true /* all_rows_hidden */, false, false,
                          need_logits ? out_logits_last : NULL, h_chunk,
                          NULL, NULL, prof) != 0) {
            free(h_chunk); free(h_shift);
            return -1;
        }
        memcpy(h_shift, slot_ph, (size_t)D * sizeof(float));
        if (chunk > 1u) {
            memcpy(h_shift + D, h_chunk, (size_t)(chunk - 1u) * D * sizeof(float));
        }
        if (mtp_forward_chunk_ex(m, slot, NULL, e_ptr, h_shift, pos0, chunk,
                                 false, NULL, NULL, prof) != 0) {
            free(h_chunk); free(h_shift);
            return -1;
        }
        memcpy(slot_ph, h_chunk + (size_t)(chunk - 1u) * D, (size_t)D * sizeof(float));
        off += chunk;
    }

    free(h_chunk);
    free(h_shift);
    return 0;
}

int chonk_model_forward_mtp_prefill(chonk_model_t         *m,
                                    const int32_t         *tokens,
                                    uint32_t               n_tokens,
                                    float                 *out_logits_last,
                                    chonk_model_profile_t *prof) {
    return chonk_model_slot_mtp_prefill(m, 0u, tokens, n_tokens, out_logits_last, prof);
}

int chonk_model_slot_prefill_slice(chonk_model_t         *m,
                                   uint32_t               slot,
                                   const int32_t         *tokens,
                                   uint32_t               n_tokens,
                                   bool                   compute_logits,
                                   bool                   with_mtp,
                                   double                 budget_ms,
                                   float                 *out_logits_last,
                                   chonk_model_profile_t *prof) {
    if (!m || slot >= m->n_slots || !tokens || n_tokens == 0 ||
        n_tokens > m->max_batch_tokens) {
        return -1;
    }
    const bool do_mtp = (with_mtp && m->mtp.enabled);
    if (!m->pf_streams_buf) {
        /* Single-slot model: run non-preemptibly. */
        if (do_mtp) {
            return chonk_model_slot_mtp_prefill(m, slot, tokens, n_tokens,
                                                compute_logits ? out_logits_last : NULL,
                                                prof);
        }
        return chonk_model_slot_forward_prefill(m, slot, tokens, n_tokens,
                                                compute_logits, out_logits_last, prof);
    }

    uint32_t start_layer = 0u;
    uint32_t pos0 = m->slot_seq_pos[slot];
    if (m->pf.active) {
        if (m->pf.n_slots != 1u || m->pf.slots[0] != slot ||
            m->pf.T != n_tokens || m->pf.pos0[0] != pos0) {
            fprintf(stderr, "chonk_model_slot_prefill_slice: conflicting in-flight prefill (active n=%u slot=%u T=%u vs req slot=%u T=%u)\n",
                    m->pf.n_slots, m->pf.slots[0], m->pf.T, slot, n_tokens);
            return -1;
        }
        start_layer = m->pf.next_layer;
    } else {
        m->pf.active            = true;
        m->pf.n_slots           = 1u;
        m->pf.slots[0]          = slot;
        m->pf.row_cnt[0]        = n_tokens;
        m->pf.pos0[0]           = pos0;
        m->pf.T                 = n_tokens;
        m->pf.next_layer        = 0u;
        m->pf.compute_logits[0] = compute_logits ? 1u : 0u;
        m->pf.with_mtp[0]       = do_mtp ? 1u : 0u;
    }

    chonk_metal_buf_arg_t pf_streams = { m->pf_streams_buf, 0 };
    uint32_t next_layer = 0u;
    int rc = forward_chunk_ex(m, slot, NULL, 0u, NULL, NULL, tokens, NULL, n_tokens,
                              compute_logits,
                              do_mtp /* all_rows_hidden */,
                              false  /* all_rows_logits */,
                              false  /* save_gdp_snaps */,
                              compute_logits ? out_logits_last : NULL,
                              NULL   /* out_hidden_all: read directly from sc.result_norm on rc==0 */,
                              NULL, NULL, prof,
                              &pf_streams, start_layer, budget_ms, &next_layer);
    if (rc == 1) {
        m->pf.next_layer = next_layer;
        return 1; /* yielded cleanly at layer boundary */
    }
    m->pf.active = false;
    if (rc != 0) return -1;

    if (do_mtp) {
        const uint32_t D = m->hp.n_embd;
        const float *h_chunk = (const float *)arg_host_ptr(m->sc.result_norm);
        float *slot_ph = m->mtp.pending_h + (size_t)slot * D;
        float *h_shift = (float *)malloc((size_t)n_tokens * D * sizeof(float));
        if (!h_shift) return -1;
        memcpy(h_shift, slot_ph, (size_t)D * sizeof(float));
        if (n_tokens > 1u) {
            memcpy(h_shift + D, h_chunk, (size_t)(n_tokens - 1u) * D * sizeof(float));
        }
        int mrc = mtp_forward_chunk(m, slot, tokens, h_shift, pos0, n_tokens,
                                    false, NULL, NULL, prof);
        if (mrc == 0) {
            memcpy(slot_ph, h_chunk + (size_t)(n_tokens - 1u) * D, (size_t)D * sizeof(float));
        }
        free(h_shift);
        if (mrc != 0) return -1;
    }
    return 0;
}

int chonk_model_prefill_batch_slice(chonk_model_t         *m,
                                    const uint32_t        *slot_ids,
                                    const int32_t         *tokens_flat,
                                    const uint32_t        *row_cnt,
                                    uint32_t               B,
                                    const uint8_t         *compute_logits,
                                    const uint8_t         *with_mtp,
                                    double                 budget_ms,
                                    float                 *out_logits_flat,
                                    chonk_model_profile_t *prof) {
    if (!m || !slot_ids || !tokens_flat || !row_cnt || !compute_logits || !with_mtp ||
        B == 0 || B > m->n_slots || B > CHONK_MAX_SLOTS) {
        return -1;
    }
    if (B == 1u) {
        return chonk_model_slot_prefill_slice(m, slot_ids[0], tokens_flat, row_cnt[0],
                                              compute_logits[0] != 0, with_mtp[0] != 0,
                                              budget_ms, out_logits_flat, prof);
    }

    uint32_t T_tot = 0;
    uint32_t pos0_arr[CHONK_MAX_SLOTS];
    uint32_t r_off[CHONK_MAX_SLOTS];
    bool     any_mtp = false;
    for (uint32_t b = 0; b < B; b++) {
        uint32_t s = slot_ids[b];
        if (s >= m->n_slots || row_cnt[b] == 0) return -1;
        r_off[b]    = T_tot;
        pos0_arr[b] = m->slot_seq_pos[s];
        T_tot      += row_cnt[b];
        if (with_mtp[b] && m->mtp.enabled) any_mtp = true;
    }
    if (T_tot == 0 || T_tot > m->max_batch_tokens) return -1;

    uint32_t start_layer = 0u;
    if (m->pf.active) {
        if (m->pf.n_slots != B || m->pf.T != T_tot) {
            fprintf(stderr, "chonk_model_prefill_batch_slice: conflicting in-flight prefill\n");
            return -1;
        }
        for (uint32_t b = 0; b < B; b++) {
            if (m->pf.slots[b] != slot_ids[b] || m->pf.row_cnt[b] != row_cnt[b] ||
                m->pf.pos0[b] != pos0_arr[b]) {
                fprintf(stderr, "chonk_model_prefill_batch_slice: mismatched in-flight slot %u\n", b);
                return -1;
            }
        }
        start_layer = m->pf.next_layer;
    } else {
        m->pf.active     = true;
        m->pf.n_slots    = B;
        m->pf.T          = T_tot;
        m->pf.next_layer = 0u;
        for (uint32_t b = 0; b < B; b++) {
            m->pf.slots[b]          = slot_ids[b];
            m->pf.row_cnt[b]        = row_cnt[b];
            m->pf.pos0[b]           = pos0_arr[b];
            m->pf.compute_logits[b] = compute_logits[b];
            m->pf.with_mtp[b]       = (with_mtp[b] && m->mtp.enabled) ? 1u : 0u;
        }
    }

    chonk_metal_buf_arg_t pf_streams = { m->pf_streams_buf ? m->pf_streams_buf : m->sc.streams.buf,
                                         m->pf_streams_buf ? 0 : m->sc.streams.offset };
    uint32_t next_layer = 0u;
    int rc = forward_chunk_ex(m, slot_ids[0], slot_ids, B, row_cnt, compute_logits,
                              tokens_flat, NULL, T_tot,
                              false /* compute_logits (mask used instead) */,
                              any_mtp /* all_rows_hidden */,
                              false /* all_rows_logits */,
                              false /* save_gdp_snaps */,
                              out_logits_flat, NULL, NULL, NULL, prof,
                              m->pf_streams_buf ? &pf_streams : NULL,
                              start_layer, m->pf_streams_buf ? budget_ms : 0.0, &next_layer);
    if (rc == 1) {
        m->pf.next_layer = next_layer;
        return 1;
    }
    m->pf.active = false;
    if (rc != 0) return -1;

    if (any_mtp) {
        const uint32_t D = m->hp.n_embd;
        const float *h_all = (const float *)arg_host_ptr(m->sc.result_norm);
        uint32_t max_rc = 0;
        for (uint32_t b = 0; b < B; b++) {
            if (with_mtp[b] && row_cnt[b] > max_rc) max_rc = row_cnt[b];
        }
        float *h_shift = (float *)malloc((size_t)max_rc * D * sizeof(float));
        if (!h_shift) return -1;
        for (uint32_t b = 0; b < B; b++) {
            if (!with_mtp[b]) continue;
            uint32_t s = slot_ids[b], r0 = r_off[b], rc_b = row_cnt[b];
            const float *hb = h_all + (size_t)r0 * D;
            float *slot_ph  = m->mtp.pending_h + (size_t)s * D;
            memcpy(h_shift, slot_ph, (size_t)D * sizeof(float));
            if (rc_b > 1u) {
                memcpy(h_shift + D, hb, (size_t)(rc_b - 1u) * D * sizeof(float));
            }
            int mrc = mtp_forward_chunk(m, s, tokens_flat + r0, h_shift, pos0_arr[b], rc_b,
                                        false, NULL, NULL, prof);
            if (mrc != 0) {
                free(h_shift);
                return -1;
            }
            memcpy(slot_ph, hb + (size_t)(rc_b - 1u) * D, (size_t)D * sizeof(float));
        }
        free(h_shift);
    }
    return 0;
}

static uint64_t mtp_rng_next(uint64_t *s) {
    uint64_t x = *s;
    if (x == 0) x = 0x9E3779B97F4A7C15ULL;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* R6-6: Sparse O(V) single-pass temp > 0 draft sampler: only touches the
 * ~10-500 tokens with (lg[i] - max_l)/temp > -30 instead of 3x 262K dense passes!
 * Returns 1 if token picked (stored in *out_tok), 0 if pruned by p_min. */
static int mtp_sample_temp_sparse(const float *lg, uint32_t V, float max_l,
                                  float temp, float p_min, uint64_t *rng_state,
                                  chonk_sparse_dist_t *out_sparse,
                                  float *probs, int32_t *out_tok) {
    const float inv_t  = 1.0f / temp;
    /* Speculative draft proposal q(x): truncating at exp(-12) = 6.1e-6 keeps
     * >99.99% of draft mass, fits in sparse buffer (zero memset / zero 262K expf),
     * and stays 100% mathematically lossless under rejection verification! */
    const float cutoff = max_l - 12.0f * temp;
    uint32_t s_id[CHONK_SPARSE_PROB_CAP];
    float    s_e[CHONK_SPARSE_PROB_CAP];
    uint32_t ns = 0u;
    int overflow = 0;
    double sum = 0.0;

    uint32_t i = 0u;
#if defined(__ARM_NEON) || defined(__aarch64__)
    const float32x4_t vc = vdupq_n_f32(cutoff);
    for (; i + 16u <= V; i += 16u) {
        const uint32x4_t m0 = vcgtq_f32(vld1q_f32(lg + i),      vc);
        const uint32x4_t m1 = vcgtq_f32(vld1q_f32(lg + i + 4),  vc);
        const uint32x4_t m2 = vcgtq_f32(vld1q_f32(lg + i + 8),  vc);
        const uint32x4_t m3 = vcgtq_f32(vld1q_f32(lg + i + 12), vc);
        const uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
        if (__builtin_expect(vmaxvq_u32(any) != 0u, 0)) {
            for (uint32_t j = i; j < i + 16u; j++) {
                if (lg[j] > cutoff) {
                    float e = expf((lg[j] - max_l) * inv_t);
                    sum += (double)e;
                    if (!overflow) {
                        if (ns < CHONK_SPARSE_PROB_CAP) { s_id[ns] = j; s_e[ns] = e; ns++; }
                        else overflow = 1;
                    }
                }
            }
        }
    }
#endif
    for (; i < V; i++) {
        if (lg[i] > cutoff) {
            float e = expf((lg[i] - max_l) * inv_t);
            sum += (double)e;
            if (!overflow) {
                if (ns < CHONK_SPARSE_PROB_CAP) { s_id[ns] = i; s_e[ns] = e; ns++; }
                else overflow = 1;
            }
        }
    }
    const float inv_sum = (sum > 0.0) ? (float)(1.0 / sum) : 0.0f;
    if (p_min > 0.0f && inv_sum < p_min) return 0;

    const double u = (double)(mtp_rng_next(rng_state) >> 11) * (1.0 / 9007199254740992.0);
    double cdf = 0.0;
    int32_t picked = (int32_t)(V - 1u);
    if (!overflow) {
        if (out_sparse) {
            out_sparse->n = (int32_t)ns;
            int found = 0;
            for (uint32_t j = 0; j < ns; j++) {
                float p_j = s_e[j] * inv_sum;
                out_sparse->items[j].id   = (int32_t)s_id[j];
                out_sparse->items[j].prob = p_j;
                if (!found) {
                    cdf += (double)p_j;
                    if (cdf >= u) { picked = (int32_t)s_id[j]; found = 1; }
                }
            }
            if (!found && ns > 0u) picked = (int32_t)s_id[ns - 1u];
        } else {
            if (probs) memset(probs, 0, (size_t)V * sizeof(float));
            int found = 0;
            for (uint32_t j = 0; j < ns; j++) {
                float p_j = s_e[j] * inv_sum;
                if (probs) probs[s_id[j]] = p_j;
                if (!found) {
                    cdf += (double)p_j;
                    if (cdf >= u) { picked = (int32_t)s_id[j]; found = 1; }
                }
            }
            if (!found && ns > 0u) picked = (int32_t)s_id[ns - 1u];
        }
    } else {
        if (out_sparse) out_sparse->n = -1; /* signal dense fallback */
        int found = 0;
        for (uint32_t j = 0; j < V; j++) {
            float p_i = (lg[j] > cutoff) ? (expf((lg[j] - max_l) * inv_t) * inv_sum) : 0.0f;
            if (probs) probs[j] = p_i;
            if (!found) {
                cdf += (double)p_i;
                if (cdf >= u) { picked = (int32_t)j; found = 1; }
            }
        }
    }
    *out_tok = picked;
    return 1;
}

int chonk_model_slot_mtp_draft_sparse(chonk_model_t         *m,
                                      uint32_t               slot,
                                      int32_t                id_last,
                                      uint32_t               K,
                                      float                  temp,
                                      float                  p_min,
                                      uint64_t              *rng_state,
                                      int32_t               *out_draft_ids,
                                      chonk_sparse_dist_t   *out_draft_sparse,
                                      float                 *out_draft_probs_flat,
                                      chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || !out_draft_ids) return -1;
    if (K == 0) return 0;
    if (K > CHONK_MTP_MAX_K) K = CHONK_MTP_MAX_K;

    const uint32_t D = m->hp.n_embd;
    const uint32_t V = m->hp.vocab_size;
    const uint32_t pos0 = m->slot_seq_pos[slot];

    float *cur_h = (float *)malloc((size_t)D * sizeof(float));
    float *nxt_h = (float *)malloc((size_t)D * sizeof(float));
    if (!cur_h || !nxt_h) { free(cur_h); free(nxt_h); return -1; }
    memcpy(cur_h, m->mtp.pending_h + (size_t)slot * D, (size_t)D * sizeof(float));

    int32_t cur_tok = id_last;
    int n_draft = 0;

    for (uint32_t k = 0; k < K; k++) {
        if (pos0 + k >= m->max_seq_len) break;
        if (mtp_forward_chunk(m, slot, &cur_tok, cur_h, pos0 + k, 1u,
                              true, nxt_h, NULL, prof) != 0) {
            free(cur_h); free(nxt_h);
            return -1;
        }
        const chonk_logit_stat_t *st = (const chonk_logit_stat_t *)arg_host_ptr(m->sc.logit_stats);
        const uint32_t best = st[0].argmax;
        const float max_l   = st[0].max_val;

        int32_t picked = (int32_t)best;
        if (temp > 0.0f) {
            const float *lg = (const float *)arg_host_ptr(m->sc.logits_out);
            float *probs = out_draft_probs_flat ? (out_draft_probs_flat + (size_t)k * V) : NULL;
            chonk_sparse_dist_t *sp = out_draft_sparse ? &out_draft_sparse[k] : NULL;
            if (!mtp_sample_temp_sparse(lg, V, max_l, temp, p_min, rng_state, sp, probs, &picked)) {
                break;
            }
        } else if (p_min > 0.0f) {
            float top_p = (st[0].exp_sum > 0.0f) ? (1.0f / st[0].exp_sum) : 0.0f;
            if (top_p < p_min) break;
        }

        out_draft_ids[n_draft++] = picked;
        cur_tok = picked;
        memcpy(cur_h, nxt_h, (size_t)D * sizeof(float));
    }

    free(cur_h);
    free(nxt_h);
    return n_draft;
}

int chonk_model_slot_mtp_draft(chonk_model_t         *m,
                               uint32_t               slot,
                               int32_t                id_last,
                               uint32_t               K,
                               float                  temp,
                               float                  p_min,
                               uint64_t              *rng_state,
                               int32_t               *out_draft_ids,
                               float                 *out_draft_probs_flat,
                               chonk_model_profile_t *prof) {
    return chonk_model_slot_mtp_draft_sparse(m, slot, id_last, K, temp, p_min, rng_state,
                                             out_draft_ids, NULL, out_draft_probs_flat, prof);
}

int chonk_model_mtp_draft(chonk_model_t         *m,
                          int32_t                id_last,
                          uint32_t               K,
                          float                  temp,
                          float                  p_min,
                          uint64_t              *rng_state,
                          int32_t               *out_draft_ids,
                          float                 *out_draft_probs_flat,
                          chonk_model_profile_t *prof) {
    return chonk_model_slot_mtp_draft(m, 0u, id_last, K, temp, p_min, rng_state,
                                      out_draft_ids, out_draft_probs_flat, prof);
}

int chonk_model_slot_mtp_verify(chonk_model_t         *m,
                                uint32_t               slot,
                                int32_t                id_last,
                                const int32_t         *draft_ids,
                                uint32_t               n_draft,
                                float                 *out_logits_all,
                                chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || n_draft > CHONK_MTP_MAX_K) return -1;
    int32_t toks[CHONK_MTP_MAX_K + 1u];
    toks[0] = id_last;
    for (uint32_t i = 0; i < n_draft; i++) toks[i + 1u] = draft_ids[i];

    m->mtp.verify_slot    = slot;
    m->mtp.verify_pos0    = m->slot_seq_pos[slot];
    m->mtp.verify_n_draft = n_draft;
    const uint32_t T = n_draft + 1u;

    return forward_chunk(m, slot, NULL, toks, NULL, T,
                         true  /* compute_logits */,
                         true  /* all_rows_hidden */,
                         true  /* all_rows_logits */,
                         (T > 1u) /* save_gdp_snaps */,
                         out_logits_all,
                         m->mtp.verify_h,
                         NULL, NULL, prof);
}

int chonk_model_mtp_verify(chonk_model_t         *m,
                           int32_t                id_last,
                           const int32_t         *draft_ids,
                           uint32_t               n_draft,
                           float                 *out_logits_all,
                           chonk_model_profile_t *prof) {
    return chonk_model_slot_mtp_verify(m, 0u, id_last, draft_ids, n_draft, out_logits_all, prof);
}

int chonk_model_slot_mtp_commit(chonk_model_t         *m,
                                uint32_t               slot,
                                uint32_t               n_acc,
                                const int32_t         *draft_ids,
                                chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots ||
        slot != m->mtp.verify_slot || n_acc > m->mtp.verify_n_draft) return -1;
    const uint32_t D = m->hp.n_embd;
    const size_t gdp_slot_off = (size_t)slot * m->gdp_slot_stride_bytes;

    /* Zero-replay rollback if any draft was rejected (n_acc < verify_n_draft). */
    if (n_acc < m->mtp.verify_n_draft) {
        for (uint32_t i = 0; i < m->n_recr_layers; i++) {
            const uint8_t *src_c = (const uint8_t *)arg_host_ptr(m->mtp.gdp_conv_snaps[i]) +
                                   (size_t)n_acc * m->mtp.conv_layer_bytes;
            const uint8_t *src_s = (const uint8_t *)arg_host_ptr(m->mtp.gdp_state_snaps[i]) +
                                   (size_t)n_acc * m->mtp.state_layer_bytes;
            memcpy((uint8_t *)arg_host_ptr(m->gdp_conv[i]) + gdp_slot_off,
                   src_c, m->mtp.conv_layer_bytes);
            memcpy((uint8_t *)arg_host_ptr(m->gdp_state[i]) + gdp_slot_off,
                   src_s, m->mtp.state_layer_bytes);
        }
    }
    m->slot_seq_pos[slot] = m->mtp.verify_pos0 + n_acc + 1u;

    /* Refresh MTP Layer 40 KV for accepted drafts [pos0+1 .. pos0+n_acc] using
     * true trunk hidden states verify_h[0 .. n_acc-1] (pos0 already exact!). */
    if (n_acc > 0u) {
        if (mtp_forward_chunk(m, slot, draft_ids, m->mtp.verify_h,
                              m->mtp.verify_pos0 + 1u, n_acc,
                              false, NULL, NULL, prof) != 0) {
            return -1;
        }
    }

    /* Next round starts from (bonus, verify_h[n_acc]) at seq_pos = pos0 + n_acc + 1. */
    memcpy(m->mtp.pending_h + (size_t)slot * D,
           m->mtp.verify_h + (size_t)n_acc * D, (size_t)D * sizeof(float));
    return 0;
}

int chonk_model_mtp_commit(chonk_model_t         *m,
                           uint32_t               n_acc,
                           const int32_t         *draft_ids,
                           chonk_model_profile_t *prof) {
    return chonk_model_slot_mtp_commit(m, 0u, n_acc, draft_ids, prof);
}

int chonk_model_mtp_sync_after_batch(chonk_model_t  *m,
                                     const uint32_t *slot_ids,
                                     const int32_t  *tokens,
                                     const uint8_t  *sync_mask,
                                     uint32_t        B) {
    if (!m || !m->mtp.enabled || !slot_ids || !tokens || !sync_mask || B == 0 || B > m->n_slots) {
        return -1;
    }
    const chonk_hparams_t *hp = &m->hp;
    const chonk_layer_w_t *l  = &m->mtp.layer;
    const uint32_t D     = hp->n_embd;
    const uint32_t D_kv  = hp->key_length;
    const uint32_t D_idx = hp->indexer_head_size;

    uint32_t n_sync = 0;
    uint32_t sync_slots[CHONK_MAX_SLOTS];
    uint32_t sync_prev_alloc[CHONK_MAX_SLOTS];
    uint32_t *sid_dst = (uint32_t *)arg_host_ptr(m->sc.slot_ids);
    uint32_t *pos_dst = (uint32_t *)arg_host_ptr(m->sc.slot_pos);
    int32_t  *tok_dst = (int32_t *)arg_host_ptr(m->sc.tok_ids);
    float    *hin_dst = (float *)arg_host_ptr(m->mtp.sc_h_in);
    const float *rn_all = (const float *)arg_host_ptr(m->sc.result_norm);

    for (uint32_t b = 0; b < B; b++) {
        if (!sync_mask[b]) continue;
        uint32_t s = slot_ids[b];
        if (s >= m->n_slots || m->slot_seq_pos[s] == 0) {
            rollback_batch_kv_pages(m, sync_slots, sync_prev_alloc, n_sync, true);
            return -1;
        }
        uint32_t pos = m->slot_seq_pos[s] - 1u; /* position just processed by decode_batch */
        uint32_t n_kv = pos + 1u;
        const uint32_t need_pages = (n_kv + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
        uint32_t prev_p = m->mtp.kv_pages_alloc[s];
        if (need_pages > prev_p) {
            uint32_t add = need_pages - prev_p;
            uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                             (size_t)s * m->kv_max_pages;
            if (chonk_kv_pool_alloc_pages(m->mtp.kv_pool, add,
                                          ptab + prev_p) != CHONK_KV_OK) {
                rollback_batch_kv_pages(m, sync_slots, sync_prev_alloc, n_sync, true);
                return -1;
            }
            m->mtp.kv_pages_alloc[s] = need_pages;
        }
        sync_slots[n_sync]      = s;
        sync_prev_alloc[n_sync] = prev_p;
        sid_dst[n_sync] = s;
        pos_dst[n_sync] = pos;
        tok_dst[n_sync] = tokens[b];
        memcpy(hin_dst + (size_t)n_sync * D, m->mtp.pending_h + (size_t)s * D,
               (size_t)D * sizeof(float));
        /* Save new trunk hidden state into pending_h[s] right now (result_norm is untouched by KV-only). */
        memcpy(m->mtp.pending_h + (size_t)s * D, rn_all + (size_t)b * D,
               (size_t)D * sizeof(float));
        n_sync++;
    }
    if (n_sync == 0u) return 0;

    chonk_metal_buf_arg_t slab_ptrs_arg = { m->mtp.kv_slab_ptrs_buf, 0 };
    chonk_metal_buf_arg_t all_ptabs_arg = { m->mtp.kv_page_table_buf, 0 };
    const uint64_t k_off = 0u;
    const uint64_t v_off = m->kv_k_bytes_per_layer;
    const uint64_t i_off = v_off + m->kv_v_bytes_per_layer;

    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(m->metal, true);
    if (!cmd) return -1;
    if (!chonk_ops_embed_q8_0(m->ops, cmd, m->sc.tok_ids, m->token_embd.arg, m->sc.cur, n_sync, D)) goto fail;
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_h_in, m->mtp.hnorm.arg, m->mtp.sc_h_in, n_sync, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.cur, m->mtp.enorm.arg, m->sc.cur, n_sync, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_concat2(m->ops, cmd, m->sc.cur, m->mtp.sc_h_in, m->mtp.sc_eh_cat, n_sync, D)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->mtp.sc_eh_cat, &m->mtp.eh_proj, m->mtp.sc_x, n_sync, D, 2u * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_x, l->attn_norm.arg, m->sc.cur, n_sync, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wk,         m->sc.k_buf,  n_sync, D_kv,  D)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wv,         m->sc.v_buf,  n_sync, D_kv,  D)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_attn_k, m->sc.idx_k0, n_sync, D_idx, D)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_layernorm(m->ops, cmd, m->sc.idx_k0, l->idx_k_norm.arg, l->idx_k_norm_b.arg,
                             m->sc.idx_k, n_sync, D_idx, hp->norm_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_kv_store_q8_slots(m->ops, cmd, m->sc.k_buf, m->sc.v_buf, m->sc.idx_k,
                                     slab_ptrs_arg, all_ptabs_arg, m->sc.slot_ids, m->sc.slot_pos,
                                     k_off, v_off, i_off, n_sync, m->kv_max_pages, D_kv, D_idx)) goto fail;

    if (!chonk_metal_cmd_commit_sync(cmd, NULL)) goto fail;
    chonk_metal_cmd_free(cmd);
    return 0;
fail:
    if (cmd) chonk_metal_cmd_free(cmd);
    return -1;
}

static int mtp_forward_slots(chonk_model_t         *m,
                             const uint32_t        *slot_ids,
                             const uint32_t        *pos,
                             const int32_t         *tokens,
                             const float           *h_in, /* [T, D] */
                             uint32_t               T,
                             bool                   kv_only,
                             bool                   compute_logits,
                             float                 *out_h, /* [T, D] or NULL */
                             chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || !slot_ids || !pos || !tokens || !h_in ||
        T == 0 || T > CHONK_MTP_BATCH_MAX_T) {
        return -1;
    }
    const chonk_hparams_t *hp = &m->hp;
    const chonk_layer_w_t *l  = &m->mtp.layer;
    const uint32_t D        = hp->n_embd;
    const uint32_t H_q      = hp->n_head;
    const uint32_t D_kv     = hp->key_length;
    const uint32_t H_idx    = hp->indexer_n_head;
    const uint32_t D_idx    = hp->indexer_head_size;
    const uint32_t topk     = hp->indexer_top_k;
    const uint32_t n_exp    = hp->n_expert;
    const uint32_t k_exp    = hp->n_expert_used;
    const uint32_t D_lat    = hp->moe_latent_size;
    const uint32_t d_ff_exp = m->mtp.d_ff_exp;

    uint32_t max_n_kv = 0;
    uint32_t prev_alloc[CHONK_MTP_BATCH_MAX_T] = {0};
    uint32_t *sid_dst = (uint32_t *)arg_host_ptr(m->sc.slot_ids);
    uint32_t *pos_dst = (uint32_t *)arg_host_ptr(m->sc.slot_pos);
    for (uint32_t t = 0; t < T; t++) {
        uint32_t s = slot_ids[t];
        uint32_t p = pos[t];
        uint32_t nk = p + 1u;
        if (s >= m->n_slots || nk > m->max_seq_len) {
            rollback_batch_kv_pages(m, slot_ids, prev_alloc, t, true);
            return -1;
        }
        prev_alloc[t] = m->mtp.kv_pages_alloc[s];
        const uint32_t need_pages = (nk + CHONK_KV_PAGE_TOKENS - 1u) / CHONK_KV_PAGE_TOKENS;
        if (need_pages > m->mtp.kv_pages_alloc[s]) {
            uint32_t add = need_pages - m->mtp.kv_pages_alloc[s];
            uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                             (size_t)s * m->kv_max_pages;
            if (chonk_kv_pool_alloc_pages(m->mtp.kv_pool, add,
                                          ptab + m->mtp.kv_pages_alloc[s]) != CHONK_KV_OK) {
                fprintf(stderr, "chonk_model_mtp: KV pool exhausted on slot %u at %u pages\n",
                        s, need_pages);
                rollback_batch_kv_pages(m, slot_ids, prev_alloc, t, true);
                return -1;
            }
            m->mtp.kv_pages_alloc[s] = need_pages;
        }
        sid_dst[t] = s;
        pos_dst[t] = p;
        if (nk > max_n_kv) max_n_kv = nk;
    }

    memcpy(arg_host_ptr(m->sc.tok_ids), tokens, (size_t)T * sizeof(int32_t));
    memcpy(arg_host_ptr(m->mtp.sc_h_in), h_in, (size_t)T * D * sizeof(float));

    chonk_metal_buf_arg_t slab_ptrs_arg = { m->mtp.kv_slab_ptrs_buf, 0 };
    chonk_metal_buf_arg_t all_ptabs_arg = { m->mtp.kv_page_table_buf, 0 };
    chonk_metal_buf_arg_t exps_pool_arg = { m->mtp.exps_buf, 0 };
    chonk_metal_buf_arg_t exps_offs_arg = { m->mtp.exp_offsets_buf, 0 };

    const uint64_t k_off = 0u;
    const uint64_t v_off = m->kv_k_bytes_per_layer;
    const uint64_t i_off = v_off + m->kv_v_bytes_per_layer;

    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(m->metal, true);
    if (!cmd) return -1;

    /* 1) eh_proj(concat(rmsnorm(embed(tok), enorm), rmsnorm(h_in, hnorm))) -> x */
    if (!chonk_ops_embed_q8_0(m->ops, cmd, m->sc.tok_ids, m->token_embd.arg, m->sc.cur, T, D)) goto fail;
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_h_in, m->mtp.hnorm.arg, m->mtp.sc_h_in, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.cur, m->mtp.enorm.arg, m->sc.cur, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_concat2(m->ops, cmd, m->sc.cur, m->mtp.sc_h_in, m->mtp.sc_eh_cat, T, D)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->mtp.sc_eh_cat, &m->mtp.eh_proj, m->mtp.sc_x, T, D, 2u * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);

    /* 2) Sparse MQA + Lightning Indexer on blk.40's dedicated KV pool. */
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_x, l->attn_norm.arg, m->sc.cur, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    const bool need_topk = (!kv_only && max_n_kv > topk);
    if (!kv_only) {
        if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wq, m->sc.q_buf, T, H_q * D_kv, D)) goto fail;
    }
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wk,         m->sc.k_buf,  T, D_kv,  D)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->wv,         m->sc.v_buf,  T, D_kv,  D)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_attn_k, m->sc.idx_k0, T, D_idx, D)) goto fail;
    if (need_topk) {
        if (!chonk_ops_layernorm(m->ops, cmd, m->sc.cur, l->idx_q_norm.arg, l->idx_q_norm_b.arg,
                                 m->sc.idx_q_ln, T, D, hp->norm_eps)) goto fail;
        if (!linear_auto(m->ops, cmd, m->sc.cur, &l->idx_proj, m->sc.idx_w, T, H_idx, D)) goto fail;
    }
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_layernorm(m->ops, cmd, m->sc.idx_k0, l->idx_k_norm.arg, l->idx_k_norm_b.arg,
                             m->sc.idx_k, T, D_idx, hp->norm_eps)) goto fail;
    if (need_topk) {
        if (!linear_auto(m->ops, cmd, m->sc.idx_q_ln, &l->idx_attn_q_b, m->sc.idx_q, T, H_idx * D_idx, D)) goto fail;
    }
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_kv_store_q8_slots(m->ops, cmd, m->sc.k_buf, m->sc.v_buf, m->sc.idx_k,
                                     slab_ptrs_arg, all_ptabs_arg, m->sc.slot_ids, m->sc.slot_pos,
                                     k_off, v_off, i_off, T, m->kv_max_pages, D_kv, D_idx)) goto fail;

    if (kv_only) {
        double gpu_ms = 0.0;
        if (!chonk_metal_cmd_commit_sync(cmd, &gpu_ms)) goto fail;
        chonk_metal_cmd_free(cmd);
        if (prof) prof->moe_exps_ms += gpu_ms;
        return 0;
    }

    chonk_metal_cmd_barrier(cmd);
    if (need_topk) {
        uint32_t b_step = CHONK_IDX_SCORES_CAP_FLOATS / max_n_kv;
        if (b_step == 0) b_step = 1;
        if (b_step > T) b_step = T;
        for (uint32_t bs = 0; bs < T; bs += b_step) {
            uint32_t bn = (T - bs < b_step) ? (T - bs) : b_step;
            chonk_metal_buf_arg_t q_sub = m->sc.idx_q;
            q_sub.offset += (size_t)bs * H_idx * D_idx * sizeof(float);
            chonk_metal_buf_arg_t w_sub = m->sc.idx_w;
            w_sub.offset += (size_t)bs * H_idx * sizeof(float);
            chonk_metal_buf_arg_t sid_sub = m->sc.slot_ids;
            sid_sub.offset += (size_t)bs * sizeof(uint32_t);
            chonk_metal_buf_arg_t pos_sub = m->sc.slot_pos;
            pos_sub.offset += (size_t)bs * sizeof(uint32_t);
            chonk_metal_buf_arg_t tk_sub = m->sc.idx_topk;
            tk_sub.offset += (size_t)bs * topk * sizeof(int32_t);
            if (!chonk_ops_lightning_indexer_slots(m->ops, cmd, q_sub, slab_ptrs_arg, all_ptabs_arg,
                                                   sid_sub, pos_sub, w_sub, m->sc.idx_scores, tk_sub,
                                                   i_off, bn, m->kv_max_pages, max_n_kv,
                                                   H_idx, D_idx, topk)) goto fail;
            chonk_metal_cmd_barrier(cmd);
        }
    }
    if (!chonk_ops_mqa_attn_slots(m->ops, cmd, m->sc.q_buf, slab_ptrs_arg, all_ptabs_arg,
                                  m->sc.slot_ids, m->sc.slot_pos, m->sc.idx_topk, m->sc.mqa_out,
                                  k_off, v_off, T, m->kv_max_pages, H_q, D_kv, topk)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->sc.mqa_out, &l->wo, m->sc.attn_out, T, D, H_q * D_kv)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_add(m->ops, cmd, m->mtp.sc_x, m->sc.attn_out, m->mtp.sc_res, T * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);

    /* 3) Shortcut Latent MoE (all 512 experts pinned => ZERO CPU sync!). */
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_res, l->ffn_norm.arg, m->sc.cur, T, D, hp->rms_eps)) goto fail;
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_x, l->ffn_pre_exp_norm.arg, m->sc.routed_in, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->sc.routed_in, &l->ffn_gate_inp, m->sc.router_logits, T, n_exp, D)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.routed_in, &l->ffn_latent_down, m->sc.x_lat, T, D_lat, D)) goto fail;
    if (!linear_auto_relu_sqr(m->ops, cmd, m->sc.cur, &l->ffn_up_shexp, m->sc.sh_mid, T, d_ff_exp, D, 16.0f)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_moe_route(m->ops, cmd, m->sc.router_logits, l->exp_probs_b.arg,
                             m->sc.topk_ids, m->sc.topk_w, T, n_exp, k_exp,
                             hp->expert_weights_scale)) goto fail;
    if (!linear_auto(m->ops, cmd, m->sc.sh_mid, &l->ffn_down_shexp, m->sc.sh_out, T, D, d_ff_exp)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_moe_mxfp4_up(m->ops, cmd, m->sc.x_lat, exps_pool_arg, exps_offs_arg,
                                m->sc.topk_ids, m->sc.moe_mid, T, k_exp, D_lat, d_ff_exp, 16.0f)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_moe_mxfp4_down_acc(m->ops, cmd, m->sc.moe_mid, exps_pool_arg, exps_offs_arg,
                                      m->sc.topk_ids, m->sc.topk_w, m->sc.lat_out,
                                      T, k_exp, D_lat, d_ff_exp, m->mtp.up_bytes)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->sc.lat_out, l->ffn_routed_norm.arg, m->sc.lat_out, T, D_lat, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!linear_auto(m->ops, cmd, m->sc.lat_out, &l->ffn_latent_up, m->sc.routed_out, T, D, D_lat)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_add(m->ops, cmd, m->sc.sh_out, m->sc.routed_out, m->sc.routed_out, T * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (!chonk_ops_add(m->ops, cmd, m->mtp.sc_res, m->sc.routed_out, m->mtp.sc_res, T * D)) goto fail;
    chonk_metal_cmd_barrier(cmd);

    /* 4) shared_head_norm + single output.weight read across all T slots! */
    if (!chonk_ops_rmsnorm(m->ops, cmd, m->mtp.sc_res, m->mtp.shared_head_norm.arg,
                           m->sc.result_norm, T, D, hp->rms_eps)) goto fail;
    chonk_metal_cmd_barrier(cmd);
    if (compute_logits) {
        if (!linear_auto(m->ops, cmd, m->sc.result_norm, &m->output_weight,
                         m->sc.logits_out, T, hp->vocab_size, D)) goto fail;
        chonk_metal_cmd_barrier(cmd);
        if (!chonk_ops_logits_stats(m->ops, cmd, m->sc.logits_out,
                                    m->sc.logit_stats_partials, m->sc.logit_stats,
                                    T, hp->vocab_size)) goto fail;
    }

    double gpu_ms = 0.0;
    if (!chonk_metal_cmd_commit_sync(cmd, &gpu_ms)) goto fail;
    chonk_metal_cmd_free(cmd);
    if (prof) prof->moe_exps_ms += gpu_ms;

    if (out_h) {
        memcpy(out_h, arg_host_ptr(m->sc.result_norm), (size_t)T * D * sizeof(float));
    }
    return 0;
fail:
    if (cmd) chonk_metal_cmd_free(cmd);
    return -1;
}

int chonk_model_mtp_draft_batch_sparse(chonk_model_t         *m,
                                       const uint32_t        *slot_ids,
                                       const int32_t         *id_last,
                                       const uint32_t        *k_req,
                                       const float           *temp,
                                       float                  p_min,
                                       uint64_t              *rng_states,
                                       uint32_t               B,
                                       int32_t               *out_draft_ids,
                                       uint32_t              *out_n_draft,
                                       uint8_t               *out_did_step0,
                                       chonk_sparse_dist_t   *out_draft_sparse,
                                       float                 *out_draft_probs_flat,
                                       uint32_t              *out_prob_off,
                                       chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || !slot_ids || !id_last || !k_req || !temp ||
        !out_draft_ids || !out_n_draft || !out_did_step0 ||
        B == 0 || B > CHONK_MAX_SLOTS) {
        return -1;
    }
    const uint32_t D = m->hp.n_embd;
    const uint32_t V = m->hp.vocab_size;

    uint32_t sum_k = 0, max_k = 0;
    uint32_t prob_off_local[CHONK_MAX_SLOTS];
    uint32_t pos0_arr[CHONK_MAX_SLOTS];
    int32_t  cur_tok[CHONK_MAX_SLOTS];
    bool     active[CHONK_MAX_SLOTS];

    for (uint32_t b = 0; b < B; b++) {
        uint32_t s = slot_ids[b];
        if (s >= m->n_slots || k_req[b] > CHONK_MTP_MAX_K) return -1;
        prob_off_local[b] = sum_k;
        if (out_prob_off) out_prob_off[b] = sum_k;
        sum_k += k_req[b];
        if (k_req[b] > max_k) max_k = k_req[b];
        pos0_arr[b]      = m->slot_seq_pos[s];
        cur_tok[b]       = id_last[b];
        out_n_draft[b]   = 0u;
        out_did_step0[b] = 0u;
        active[b]        = (k_req[b] > 0u);
    }
    if (sum_k > CHONK_MTP_MAX_K || B + sum_k > CHONK_MTP_BATCH_MAX_T) return -1;
    if (max_k == 0u) return 0;

    float *cur_h = (float *)malloc((size_t)B * D * sizeof(float));
    float *bat_h = (float *)malloc((size_t)B * D * sizeof(float));
    float *nxt_h = (float *)malloc((size_t)B * D * sizeof(float));
    if (!cur_h || !bat_h || !nxt_h) { free(cur_h); free(bat_h); free(nxt_h); return -1; }
    for (uint32_t b = 0; b < B; b++) {
        if (active[b]) {
            memcpy(cur_h + (size_t)b * D, m->mtp.pending_h + (size_t)slot_ids[b] * D,
                   (size_t)D * sizeof(float));
        }
    }

    for (uint32_t k = 0; k < max_k; k++) {
        uint32_t act_idx[CHONK_MAX_SLOTS];
        uint32_t act_sids[CHONK_MAX_SLOTS];
        uint32_t act_pos[CHONK_MAX_SLOTS];
        int32_t  act_toks[CHONK_MAX_SLOTS];
        uint32_t n_act = 0;

        for (uint32_t b = 0; b < B; b++) {
            if (!active[b] || k >= k_req[b]) continue;
            if (pos0_arr[b] + k >= m->max_seq_len) { active[b] = false; continue; }
            act_idx[n_act]  = b;
            act_sids[n_act] = slot_ids[b];
            act_pos[n_act]  = pos0_arr[b] + k;
            act_toks[n_act] = cur_tok[b];
            memcpy(bat_h + (size_t)n_act * D, cur_h + (size_t)b * D, (size_t)D * sizeof(float));
            n_act++;
        }
        if (n_act == 0u) break;

        if (mtp_forward_slots(m, act_sids, act_pos, act_toks, bat_h, n_act,
                              false /* kv_only */, true /* compute_logits */,
                              nxt_h, prof) != 0) {
            free(cur_h); free(bat_h); free(nxt_h);
            return -1;
        }
        const float *lg_all = (const float *)arg_host_ptr(m->sc.logits_out);
        const chonk_logit_stat_t *st_all = (const chonk_logit_stat_t *)arg_host_ptr(m->sc.logit_stats);

        for (uint32_t a = 0; a < n_act; a++) {
            uint32_t b = act_idx[a];
            if (k == 0u) out_did_step0[b] = 1u;
            float t_b = temp[b];
            const uint32_t best = st_all[a].argmax;
            const float max_l   = st_all[a].max_val;

            int32_t picked = (int32_t)best;
            if (t_b > 0.0f) {
                const float *lg = lg_all + (size_t)a * V;
                float *probs = out_draft_probs_flat
                                   ? (out_draft_probs_flat + (size_t)(prob_off_local[b] + k) * V)
                                   : NULL;
                chonk_sparse_dist_t *sp = out_draft_sparse
                                              ? &out_draft_sparse[prob_off_local[b] + k]
                                              : NULL;
                if (!mtp_sample_temp_sparse(lg, V, max_l, t_b, p_min, &rng_states[b], sp, probs, &picked)) {
                    active[b] = false;
                    continue;
                }
            } else if (p_min > 0.0f) {
                float top_p = (st_all[a].exp_sum > 0.0f) ? (1.0f / st_all[a].exp_sum) : 0.0f;
                if (top_p < p_min) { active[b] = false; continue; }
            }

            out_draft_ids[(size_t)b * CHONK_MTP_MAX_K + out_n_draft[b]] = picked;
            out_n_draft[b]++;
            cur_tok[b] = picked;
            memcpy(cur_h + (size_t)b * D, nxt_h + (size_t)a * D, (size_t)D * sizeof(float));
        }
    }

    free(cur_h);
    free(bat_h);
    free(nxt_h);
    return 0;
}

int chonk_model_mtp_draft_batch(chonk_model_t         *m,
                                const uint32_t        *slot_ids,
                                const int32_t         *id_last,
                                const uint32_t        *k_req,
                                const float           *temp,
                                float                  p_min,
                                uint64_t              *rng_states,
                                uint32_t               B,
                                int32_t               *out_draft_ids,
                                uint32_t              *out_n_draft,
                                uint8_t               *out_did_step0,
                                float                 *out_draft_probs_flat,
                                uint32_t              *out_prob_off,
                                chonk_model_profile_t *prof) {
    return chonk_model_mtp_draft_batch_sparse(m, slot_ids, id_last, k_req, temp, p_min,
                                              rng_states, B, out_draft_ids, out_n_draft,
                                              out_did_step0, NULL, out_draft_probs_flat,
                                              out_prob_off, prof);
}

int chonk_model_mtp_verify_batch(chonk_model_t         *m,
                                 const uint32_t        *slot_ids,
                                 const int32_t         *id_last,
                                 const int32_t         *draft_ids_flat,
                                 const uint32_t        *n_draft,
                                 uint32_t               B,
                                 float                 *out_logits_all,
                                 uint32_t              *out_row_off,
                                 chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || !slot_ids || !id_last || !n_draft ||
        B == 0 || B > CHONK_MAX_SLOTS) {
        return -1;
    }
    int32_t  toks[CHONK_MTP_BATCH_MAX_T];
    uint32_t row_cnt[CHONK_MAX_SLOTS];
    uint32_t r_acc = 0, s_acc = 0;

    m->mtp.verify_b_count = B;
    for (uint32_t b = 0; b < B; b++) {
        uint32_t s  = slot_ids[b];
        uint32_t nd = n_draft[b];
        if (s >= m->n_slots || nd > CHONK_MTP_MAX_K) return -1;
        uint32_t cnt = nd + 1u;
        if (r_acc + cnt > CHONK_MTP_BATCH_MAX_T || s_acc + nd > CHONK_MTP_MAX_K) return -1;

        m->mtp.verify_b_slots[b]    = s;
        m->mtp.verify_b_pos0[b]     = m->slot_seq_pos[s];
        m->mtp.verify_b_row_off[b]  = r_acc;
        m->mtp.verify_b_n_draft[b]  = nd;
        m->mtp.verify_b_snap_off[b] = s_acc;
        if (out_row_off) out_row_off[b] = r_acc;
        row_cnt[b] = cnt;

        toks[r_acc] = id_last[b];
        for (uint32_t j = 0; j < nd; j++) {
            toks[r_acc + 1u + j] = draft_ids_flat[(size_t)b * CHONK_MTP_MAX_K + j];
        }
        r_acc += cnt;
        s_acc += nd;
    }

    return forward_chunk_ex(m, slot_ids[0], slot_ids, B, row_cnt, NULL, toks, NULL, r_acc,
                            true /* compute_logits */,
                            true /* all_rows_hidden */,
                            true /* all_rows_logits */,
                            (s_acc > 0u) /* save_gdp_snaps */,
                            out_logits_all,
                            m->mtp.verify_h,
                            NULL, NULL, prof, NULL, 0u, 0.0, NULL);
}

int chonk_model_mtp_commit_batch(chonk_model_t         *m,
                                 const uint32_t        *slot_ids,
                                 const int32_t         *id_last,
                                 const int32_t         *draft_ids_flat,
                                 const uint32_t        *n_acc,
                                 const uint8_t         *did_step0,
                                 const uint8_t         *sync_mask,
                                 uint32_t               B,
                                 chonk_model_profile_t *prof) {
    if (!m || !m->mtp.enabled || !slot_ids || !id_last || !n_acc || !did_step0 ||
        !sync_mask || B == 0 || B != m->mtp.verify_b_count) {
        return -1;
    }
    const uint32_t D = m->hp.n_embd;

    uint32_t kv_sids[CHONK_MTP_BATCH_MAX_T];
    uint32_t kv_pos[CHONK_MTP_BATCH_MAX_T];
    int32_t  kv_toks[CHONK_MTP_BATCH_MAX_T];
    float   *kv_h = (float *)malloc((size_t)CHONK_MTP_BATCH_MAX_T * D * sizeof(float));
    if (!kv_h) return -1;
    uint32_t n_kv_rows = 0;

    for (uint32_t b = 0; b < B; b++) {
        uint32_t s = slot_ids[b];
        if (s != m->mtp.verify_b_slots[b] || n_acc[b] > m->mtp.verify_b_n_draft[b]) {
            free(kv_h);
            return -1;
        }
        /* Zero-replay GDP rollback for any slot with rejected draft(s). */
        if (n_acc[b] < m->mtp.verify_b_n_draft[b]) {
            const size_t gdp_slot_off = (size_t)s * m->gdp_slot_stride_bytes;
            const size_t snap_idx     = (size_t)m->mtp.verify_b_snap_off[b] + n_acc[b];
            for (uint32_t i = 0; i < m->n_recr_layers; i++) {
                const uint8_t *src_c = (const uint8_t *)arg_host_ptr(m->mtp.gdp_conv_snaps[i]) +
                                       snap_idx * m->mtp.conv_layer_bytes;
                const uint8_t *src_s = (const uint8_t *)arg_host_ptr(m->mtp.gdp_state_snaps[i]) +
                                       snap_idx * m->mtp.state_layer_bytes;
                memcpy((uint8_t *)arg_host_ptr(m->gdp_conv[i]) + gdp_slot_off,
                       src_c, m->mtp.conv_layer_bytes);
                memcpy((uint8_t *)arg_host_ptr(m->gdp_state[i]) + gdp_slot_off,
                       src_s, m->mtp.state_layer_bytes);
            }
        }
        m->slot_seq_pos[s] = m->mtp.verify_b_pos0[b] + n_acc[b] + 1u;

        if (sync_mask[b]) {
            uint32_t r0 = m->mtp.verify_b_row_off[b];
            if (!did_step0[b]) {
                /* Slot piggybacked without Layer-40 step 0: write exact KV at pos0 now! */
                kv_sids[n_kv_rows] = s;
                kv_pos[n_kv_rows]  = m->mtp.verify_b_pos0[b];
                kv_toks[n_kv_rows] = id_last[b];
                memcpy(kv_h + (size_t)n_kv_rows * D, m->mtp.pending_h + (size_t)s * D,
                       (size_t)D * sizeof(float));
                n_kv_rows++;
            } else if (n_acc[b] > 0u) {
                /* Refresh Layer-40 KV at pos0+1..pos0+n_acc with exact trunk verify_h! */
                for (uint32_t j = 0; j < n_acc[b]; j++) {
                    kv_sids[n_kv_rows] = s;
                    kv_pos[n_kv_rows]  = m->mtp.verify_b_pos0[b] + 1u + j;
                    kv_toks[n_kv_rows] = draft_ids_flat[(size_t)b * CHONK_MTP_MAX_K + j];
                    memcpy(kv_h + (size_t)n_kv_rows * D,
                           m->mtp.verify_h + (size_t)(r0 + j) * D, (size_t)D * sizeof(float));
                    n_kv_rows++;
                }
            }
            /* Next round starts from (bonus, verify_h[r0 + n_acc[b]]). */
            memcpy(m->mtp.pending_h + (size_t)s * D,
                   m->mtp.verify_h + (size_t)(r0 + n_acc[b]) * D, (size_t)D * sizeof(float));
        }
    }

    int rc = 0;
    if (n_kv_rows > 0u) {
        rc = mtp_forward_slots(m, kv_sids, kv_pos, kv_toks, kv_h, n_kv_rows,
                               true /* kv_only */, false, NULL, prof);
    }
    free(kv_h);
    return rc;
}

int chonk_model_slot_get_mtp_ckpt(const chonk_model_t *m, uint32_t slot,
                                  uint32_t *out_ppages, uint32_t max_pages,
                                  uint32_t *out_n_full, float *out_pending_h) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || !out_n_full) return -1;
    uint32_t n_full = m->slot_seq_pos[slot] / CHONK_KV_PAGE_TOKENS;
    if (n_full > m->mtp.kv_pages_alloc[slot]) n_full = m->mtp.kv_pages_alloc[slot];
    if (out_ppages && n_full > max_pages) n_full = max_pages;
    *out_n_full = n_full;
    if (out_ppages && n_full > 0) {
        const uint32_t *ptab = (const uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                               (size_t)slot * m->kv_max_pages;
        memcpy(out_ppages, ptab, (size_t)n_full * sizeof(uint32_t));
    }
    if (out_pending_h && m->mtp.pending_h) {
        memcpy(out_pending_h, m->mtp.pending_h + (size_t)slot * m->hp.n_embd,
               (size_t)m->hp.n_embd * sizeof(float));
    }
    return 0;
}

int chonk_model_slot_attach_mtp_ckpt(chonk_model_t *m, uint32_t slot,
                                     const uint32_t *ppages, uint32_t n_pages,
                                     const float *pending_h) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || !ppages || !pending_h ||
        n_pages > m->kv_max_pages) {
        return -1;
    }
    /* Release any prior MTP pages on this slot first. */
    if (m->mtp.kv_pages_alloc[slot] > 0) {
        const uint32_t *old = (const uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                              (size_t)slot * m->kv_max_pages;
        for (uint32_t p = 0; p < m->mtp.kv_pages_alloc[slot]; p++) {
            chonk_kv_pool_release(m->mtp.kv_pool, old[p]);
        }
        m->mtp.kv_pages_alloc[slot] = 0;
    }
    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                     (size_t)slot * m->kv_max_pages;
    /* Pages 0..n_pages-2 are completely full & immutable (zero-copy CoW share).
     * Layer-40 KV is 1 token behind main seq_pos, so slot 63 of page n_pages-1
     * will be written on the next prefill/decode step — CoW-copy ONLY that one
     * ~43 KB page into a private page so shared checkpoints & background L2
     * spills can never be mutated! */
    for (uint32_t p = 0; p + 1u < n_pages; p++) {
        chonk_kv_pool_retain(m->mtp.kv_pool, ppages[p]);
        ptab[p] = ppages[p];
    }
    if (n_pages > 0) {
        uint32_t last = n_pages - 1u;
        uint32_t src_pg = ppages[last];
        uint32_t dst_pg = 0;
        if (chonk_kv_pool_alloc_pages(m->mtp.kv_pool, 1u, &dst_pg) != CHONK_KV_OK) {
            for (uint32_t p = 0; p < last; p++) {
                chonk_kv_pool_release(m->mtp.kv_pool, ptab[p]);
            }
            return -1;
        }
        uint32_t s_slab = src_pg >> 10, s_loc = src_pg & 1023u;
        uint32_t d_slab = dst_pg >> 10, d_loc = dst_pg & 1023u;
        if (s_slab >= CHONK_KV_MAX_SLABS || d_slab >= CHONK_KV_MAX_SLABS ||
            !m->mtp.kv_slabs[s_slab] || !m->mtp.kv_slabs[d_slab]) {
            chonk_kv_pool_release(m->mtp.kv_pool, dst_pg);
            for (uint32_t p = 0; p < last; p++) {
                chonk_kv_pool_release(m->mtp.kv_pool, ptab[p]);
            }
            return -1;
        }
        const size_t k_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_k_row_bytes;
        const size_t v_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_v_row_bytes;
        const size_t idx_pg = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_idx_row_bytes;
        const uint8_t *sbase = (const uint8_t *)chonk_buf_ptr(m->mtp.kv_slabs[s_slab]);
        uint8_t       *dbase = (uint8_t *)chonk_buf_ptr(m->mtp.kv_slabs[d_slab]);
        memcpy(dbase + (size_t)d_loc * k_pg, sbase + (size_t)s_loc * k_pg, k_pg);
        memcpy(dbase + (size_t)m->kv_k_bytes_per_layer + (size_t)d_loc * v_pg,
               sbase + (size_t)m->kv_k_bytes_per_layer + (size_t)s_loc * v_pg, v_pg);
        memcpy(dbase + (size_t)(m->kv_k_bytes_per_layer + m->kv_v_bytes_per_layer) + (size_t)d_loc * idx_pg,
               sbase + (size_t)(m->kv_k_bytes_per_layer + m->kv_v_bytes_per_layer) + (size_t)s_loc * idx_pg, idx_pg);
        ptab[last] = dst_pg;
    }
    m->mtp.kv_pages_alloc[slot] = n_pages;
    memcpy(m->mtp.pending_h + (size_t)slot * m->hp.n_embd, pending_h,
           (size_t)m->hp.n_embd * sizeof(float));
    return 0;
}

/* ------------------------------------------------------------------ */
/* Step 5: Multi-Slot Accessors & Checkpoint Export/Import/CoW Attach  */
/* ------------------------------------------------------------------ */

uint32_t chonk_model_n_slots(const chonk_model_t *m) {
    return m ? m->n_slots : 0u;
}

uint32_t chonk_model_slot_seq_pos(const chonk_model_t *m, uint32_t slot) {
    return (m && slot < m->n_slots) ? m->slot_seq_pos[slot] : 0u;
}

chonk_kv_pool_t *chonk_model_kv_pool(chonk_model_t *m) {
    return m ? m->kv_pool : NULL;
}

size_t chonk_model_gdp_state_size(const chonk_model_t *m) {
    return m ? m->gdp_slot_stride_bytes : 0u;
}

size_t chonk_model_kv_page_bytes(const chonk_model_t *m) {
    if (!m) return 0u;
    size_t per_layer = (size_t)CHONK_KV_PAGE_TOKENS *
                       (size_t)(m->kv_k_row_bytes + m->kv_v_row_bytes + m->kv_idx_row_bytes);
    return (size_t)m->n_mqa_layers * per_layer;
}

int chonk_model_slot_export_gdp(const chonk_model_t *m, uint32_t slot, void *out_gdp) {
    if (!m || slot >= m->n_slots || !out_gdp || !m->gdp_state_buf) return -1;
    const uint8_t *src = (const uint8_t *)chonk_buf_ptr(m->gdp_state_buf) +
                         (size_t)slot * m->gdp_slot_stride_bytes;
    memcpy(out_gdp, src, m->gdp_slot_stride_bytes);
    return 0;
}

int chonk_model_slot_import_gdp(chonk_model_t *m, uint32_t slot, const void *gdp_buf) {
    if (!m || slot >= m->n_slots || !gdp_buf || !m->gdp_state_buf) return -1;
    uint8_t *dst = (uint8_t *)chonk_buf_ptr(m->gdp_state_buf) +
                   (size_t)slot * m->gdp_slot_stride_bytes;
    memcpy(dst, gdp_buf, m->gdp_slot_stride_bytes);
    return 0;
}

int chonk_model_slot_get_pages(const chonk_model_t *m, uint32_t slot,
                               uint32_t *out_ppages, uint32_t max_pages,
                               uint32_t *out_n_full_pages) {
    if (!m || slot >= m->n_slots || !out_n_full_pages) return -1;
    uint32_t n_full = m->slot_seq_pos[slot] / CHONK_KV_PAGE_TOKENS;
    if (n_full > m->slot_pages_alloc[slot]) n_full = m->slot_pages_alloc[slot];
    if (out_ppages && n_full > max_pages) n_full = max_pages;
    *out_n_full_pages = n_full;
    if (out_ppages && n_full > 0) {
        const uint32_t *ptab = (const uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                               (size_t)slot * m->kv_max_pages;
        memcpy(out_ppages, ptab, (size_t)n_full * sizeof(uint32_t));
    }
    return 0;
}

int chonk_model_slot_attach_pages(chonk_model_t *m, uint32_t slot,
                                  const uint32_t *ppages, uint32_t n_pages,
                                  const void *gdp_ckpt) {
    if (!m || slot >= m->n_slots || n_pages > m->kv_max_pages) return -1;
    if (n_pages > 0 && (!ppages || !gdp_ckpt)) return -1;
    chonk_model_slot_reset(m, slot);
    if (n_pages == 0) return 0;

    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                     (size_t)slot * m->kv_max_pages;
    for (uint32_t p = 0; p < n_pages; p++) {
        chonk_kv_pool_retain(m->kv_pool, ppages[p]);
        ptab[p] = ppages[p];
    }
    m->slot_pages_alloc[slot] = n_pages;
    m->slot_seq_pos[slot]     = n_pages * CHONK_KV_PAGE_TOKENS;
    return chonk_model_slot_import_gdp(m, slot, gdp_ckpt);
}

int chonk_model_export_kv_pages(const chonk_model_t *m,
                                const uint32_t *ppages, uint32_t n_pages,
                                void *out_kv) {
    if (!m || (n_pages > 0 && (!ppages || !out_kv))) return -1;
    const size_t k_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_k_row_bytes;
    const size_t v_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_v_row_bytes;
    const size_t idx_pg = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_idx_row_bytes;
    uint8_t *dst = (uint8_t *)out_kv;

    for (uint32_t p = 0; p < n_pages; p++) {
        uint32_t ppage = ppages[p];
        uint32_t slab  = ppage >> 10;
        uint32_t local = ppage & 1023u;
        if (slab >= CHONK_KV_MAX_SLABS || !m->kv_slabs[slab]) return -1;
        const uint8_t *sbase = (const uint8_t *)chonk_buf_ptr(m->kv_slabs[slab]);
        for (uint32_t mi = 0; mi < m->n_mqa_layers; mi++) {
            const uint8_t *lbase = sbase + (size_t)mi * (size_t)m->kv_layer_stride;
            memcpy(dst, lbase + (size_t)local * k_pg, k_pg);
            dst += k_pg;
            memcpy(dst, lbase + (size_t)m->kv_k_bytes_per_layer + (size_t)local * v_pg, v_pg);
            dst += v_pg;
            memcpy(dst, lbase + (size_t)(m->kv_k_bytes_per_layer + m->kv_v_bytes_per_layer) +
                        (size_t)local * idx_pg, idx_pg);
            dst += idx_pg;
        }
    }
    return 0;
}

int chonk_model_slot_export_kv(const chonk_model_t *m, uint32_t slot,
                               uint32_t n_pages, void *out_kv) {
    if (!m || slot >= m->n_slots || n_pages > m->slot_pages_alloc[slot] ||
        (n_pages > 0 && !out_kv)) return -1;
    const uint32_t *ptab = (const uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                           (size_t)slot * m->kv_max_pages;
    return chonk_model_export_kv_pages(m, ptab, n_pages, out_kv);
}

size_t chonk_model_mtp_kv_page_bytes(const chonk_model_t *m) {
    if (!m || !m->mtp.enabled) return 0;
    return (size_t)CHONK_KV_PAGE_TOKENS *
           ((size_t)m->kv_k_row_bytes + (size_t)m->kv_v_row_bytes + (size_t)m->kv_idx_row_bytes);
}

int chonk_model_export_mtp_kv_pages(const chonk_model_t *m,
                                    const uint32_t *ppages, uint32_t n_pages,
                                    void *out_kv) {
    if (!m || !m->mtp.enabled || (n_pages > 0 && (!ppages || !out_kv))) return -1;
    const size_t k_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_k_row_bytes;
    const size_t v_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_v_row_bytes;
    const size_t idx_pg = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_idx_row_bytes;
    uint8_t *dst = (uint8_t *)out_kv;

    for (uint32_t p = 0; p < n_pages; p++) {
        uint32_t ppage = ppages[p];
        uint32_t slab  = ppage >> 10;
        uint32_t local = ppage & 1023u;
        if (slab >= CHONK_KV_MAX_SLABS || !m->mtp.kv_slabs[slab]) return -1;
        const uint8_t *lbase = (const uint8_t *)chonk_buf_ptr(m->mtp.kv_slabs[slab]);
        memcpy(dst, lbase + (size_t)local * k_pg, k_pg);
        dst += k_pg;
        memcpy(dst, lbase + (size_t)m->kv_k_bytes_per_layer + (size_t)local * v_pg, v_pg);
        dst += v_pg;
        memcpy(dst, lbase + (size_t)(m->kv_k_bytes_per_layer + m->kv_v_bytes_per_layer) +
                    (size_t)local * idx_pg, idx_pg);
        dst += idx_pg;
    }
    return 0;
}

int chonk_model_slot_alloc_kv(chonk_model_t *m, uint32_t slot, uint32_t n_pages) {
    if (!m || slot >= m->n_slots || n_pages > m->kv_max_pages ||
        !m->kv_pool || !m->kv_page_table_buf)
        return -1;
    chonk_model_slot_reset(m, slot);
    if (n_pages == 0)
        return 0;
    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                     (size_t)slot * m->kv_max_pages;
    if (chonk_kv_pool_alloc_pages(m->kv_pool, n_pages, ptab) != CHONK_KV_OK)
        return -1;
    m->slot_pages_alloc[slot] = n_pages;
    m->slot_seq_pos[slot] = n_pages * CHONK_KV_PAGE_TOKENS;
    return 0;
}

int chonk_model_slot_write_kv_pages(chonk_model_t *m, uint32_t slot,
                                    uint32_t start_page, uint32_t n_pages,
                                    const void *kv_buf) {
    if (!m || slot >= m->n_slots || start_page > m->slot_pages_alloc[slot] ||
        n_pages > m->slot_pages_alloc[slot] - start_page ||
        (n_pages > 0 && !kv_buf))
        return -1;
    if (n_pages == 0)
        return 0;
    const size_t page_bytes = (size_t)CHONK_KV_PAGE_TOKENS *
                              (size_t)(m->kv_k_row_bytes + m->kv_v_row_bytes +
                                       m->kv_idx_row_bytes) * m->n_mqa_layers;
    if (page_bytes == 0)
        return -1;
    const size_t k_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_k_row_bytes;
    const size_t v_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_v_row_bytes;
    const size_t idx_pg = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_idx_row_bytes;
    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->kv_page_table_buf) +
                     (size_t)slot * m->kv_max_pages;

    for (uint32_t p = start_page; p < start_page + n_pages; p++) {
        const uint8_t *src = (const uint8_t *)kv_buf +
                             (size_t)(p - start_page) * page_bytes;
        uint32_t ppage = ptab[p];
        uint32_t slab  = ppage >> 10;
        uint32_t local = ppage & 1023u;
        if (slab >= CHONK_KV_MAX_SLABS || !m->kv_slabs[slab]) {
            chonk_model_slot_reset(m, slot);
            return -1;
        }
        uint8_t *sbase = (uint8_t *)chonk_buf_ptr(m->kv_slabs[slab]);
        for (uint32_t mi = 0; mi < m->n_mqa_layers; mi++) {
            uint8_t *lbase = sbase + (size_t)mi * (size_t)m->kv_layer_stride;
            memcpy(lbase + (size_t)local * k_pg, src, k_pg);
            src += k_pg;
            memcpy(lbase + (size_t)m->kv_k_bytes_per_layer + (size_t)local * v_pg, src, v_pg);
            src += v_pg;
            memcpy(lbase + (size_t)(m->kv_k_bytes_per_layer + m->kv_v_bytes_per_layer) +
                   (size_t)local * idx_pg, src, idx_pg);
            src += idx_pg;
        }
    }
    return 0;
}

int chonk_model_slot_alloc_mtp_kv(chonk_model_t *m, uint32_t slot, uint32_t n_pages) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || n_pages > m->kv_max_pages ||
        !m->mtp.kv_pool || !m->mtp.kv_page_table_buf)
        return -1;
    if (m->mtp.kv_pages_alloc[slot] > 0) {
        const uint32_t *old = (const uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                              (size_t)slot * m->kv_max_pages;
        for (uint32_t p = 0; p < m->mtp.kv_pages_alloc[slot]; p++)
            chonk_kv_pool_release(m->mtp.kv_pool, old[p]);
        m->mtp.kv_pages_alloc[slot] = 0;
    }
    if (n_pages == 0)
        return 0;
    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                     (size_t)slot * m->kv_max_pages;
    if (chonk_kv_pool_alloc_pages(m->mtp.kv_pool, n_pages, ptab) != CHONK_KV_OK)
        return -1;
    m->mtp.kv_pages_alloc[slot] = n_pages;
    return 0;
}

int chonk_model_slot_write_mtp_kv_pages(chonk_model_t *m, uint32_t slot,
                                        uint32_t start_page, uint32_t n_pages,
                                        const void *kv_buf) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots ||
        start_page > m->mtp.kv_pages_alloc[slot] ||
        n_pages > m->mtp.kv_pages_alloc[slot] - start_page ||
        (n_pages > 0 && !kv_buf))
        return -1;
    if (n_pages == 0)
        return 0;
    const size_t page_bytes = (size_t)CHONK_KV_PAGE_TOKENS *
                              (size_t)(m->kv_k_row_bytes + m->kv_v_row_bytes +
                                       m->kv_idx_row_bytes);
    if (page_bytes == 0)
        return -1;
    const size_t k_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_k_row_bytes;
    const size_t v_pg   = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_v_row_bytes;
    const size_t idx_pg = (size_t)CHONK_KV_PAGE_TOKENS * (size_t)m->kv_idx_row_bytes;
    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(m->mtp.kv_page_table_buf) +
                     (size_t)slot * m->kv_max_pages;

    for (uint32_t p = start_page; p < start_page + n_pages; p++) {
        const uint8_t *src = (const uint8_t *)kv_buf +
                             (size_t)(p - start_page) * page_bytes;
        uint32_t ppage = ptab[p];
        uint32_t slab  = ppage >> 10;
        uint32_t local = ppage & 1023u;
        if (slab >= CHONK_KV_MAX_SLABS || !m->mtp.kv_slabs[slab]) {
            for (uint32_t q = 0; q < m->mtp.kv_pages_alloc[slot]; q++)
                chonk_kv_pool_release(m->mtp.kv_pool, ptab[q]);
            m->mtp.kv_pages_alloc[slot] = 0;
            return -1;
        }
        uint8_t *lbase = (uint8_t *)chonk_buf_ptr(m->mtp.kv_slabs[slab]);
        memcpy(lbase + (size_t)local * k_pg, src, k_pg);
        src += k_pg;
        memcpy(lbase + (size_t)m->kv_k_bytes_per_layer + (size_t)local * v_pg, src, v_pg);
        src += v_pg;
        memcpy(lbase + (size_t)(m->kv_k_bytes_per_layer + m->kv_v_bytes_per_layer) +
               (size_t)local * idx_pg, src, idx_pg);
        src += idx_pg;
    }
    return 0;
}

int chonk_model_slot_set_mtp_pending_h(chonk_model_t *m, uint32_t slot,
                                       const float *pending_h) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || !pending_h || !m->mtp.pending_h)
        return -1;
    memcpy(m->mtp.pending_h + (size_t)slot * m->hp.n_embd, pending_h,
           (size_t)m->hp.n_embd * sizeof(float));
    return 0;
}

int chonk_model_slot_import_mtp_ckpt(chonk_model_t *m, uint32_t slot,
                                     uint32_t n_pages, const void *kv_buf,
                                     const float *pending_h) {
    if (!m || !m->mtp.enabled || slot >= m->n_slots || n_pages > m->kv_max_pages ||
        !pending_h || (n_pages > 0 && !kv_buf))
        return -1;
    if (chonk_model_slot_alloc_mtp_kv(m, slot, n_pages) != 0)
        return -1;
    if (chonk_model_slot_write_mtp_kv_pages(m, slot, 0, n_pages, kv_buf) != 0)
        return -1;
    return chonk_model_slot_set_mtp_pending_h(m, slot, pending_h);
}

int chonk_model_slot_import_kv(chonk_model_t *m, uint32_t slot,
                               uint32_t n_pages, const void *kv_buf) {
    if (!m || slot >= m->n_slots || n_pages > m->kv_max_pages ||
        (n_pages > 0 && !kv_buf))
        return -1;
    if (chonk_model_slot_alloc_kv(m, slot, n_pages) != 0)
        return -1;
    return chonk_model_slot_write_kv_pages(m, slot, 0, n_pages, kv_buf);
}

const chonk_hparams_t *chonk_model_hparams(const chonk_model_t *m) {
    return m ? &m->hp : NULL;
}

uint32_t chonk_model_seq_pos(const chonk_model_t *m) {
    return m ? m->slot_seq_pos[0] : 0u;
}

int chonk_model_desk_stats(const chonk_model_t *m, chonk_desk_stats_t *out) {
    if (!m || !m->desk || !out) return -1;
    return chonk_desk_get_stats(m->desk, out);
}

const float *chonk_model_logits_ptr(const chonk_model_t *m) {
    if (!m || !m->sc.logits_out.buf) return NULL;
    return (const float *)arg_host_ptr(m->sc.logits_out);
}

int32_t chonk_model_logit_argmax(const chonk_model_t *m, uint32_t row) {
    if (!m || !m->sc.logit_stats.buf) return -1;
    const chonk_logit_stat_t *st = (const chonk_logit_stat_t *)arg_host_ptr(m->sc.logit_stats);
    return (int32_t)st[row].argmax;
}

int chonk_model_logit_stats(const chonk_model_t *m,
                            uint32_t             row,
                            chonk_logit_hint_t  *out_hint) {
    if (!m || !m->sc.logit_stats.buf || !out_hint) return -1;
    const chonk_logit_stat_t *st = (const chonk_logit_stat_t *)arg_host_ptr(m->sc.logit_stats);
    out_hint->max_val     = st[row].max_val;
    out_hint->exp_sum     = st[row].exp_sum;
    out_hint->has_nan_inf = (int)st[row].has_nan_inf;
    return 0;
}

void chonk_model_mem_bytes(const chonk_model_t *m,
                           uint64_t            *staff_bytes,
                           uint64_t            *desk_bytes,
                           uint64_t            *kv_state_bytes,
                           uint64_t            *scratch_bytes) {
    if (!m) return;
    uint32_t n_slabs = m->kv_pool ? chonk_kv_pool_n_slabs(m->kv_pool) : 0u;
    uint32_t mtp_slabs = (m->mtp.enabled && m->mtp.kv_pool)
                             ? chonk_kv_pool_n_slabs(m->mtp.kv_pool)
                             : 0u;
    if (staff_bytes) {
        *staff_bytes = m->staff_bytes +
                       (m->mtp.enabled ? (uint64_t)(m->mtp.staff_bytes + m->mtp.exps_bytes) : 0u);
    }
    if (desk_bytes) *desk_bytes = m->desk_bytes;
    if (kv_state_bytes) {
        *kv_state_bytes = m->gdp_state_bytes + (uint64_t)n_slabs * m->kv_slab_bytes +
                          (m->mtp.enabled
                               ? ((uint64_t)m->mtp.gdp_snap_bytes +
                                  (uint64_t)mtp_slabs * m->mtp.kv_slab_bytes)
                               : 0u);
    }
    if (scratch_bytes) {
        *scratch_bytes = m->scratch_bytes + (m->mtp.enabled ? (uint64_t)m->mtp.scratch_bytes : 0u);
    }
}
