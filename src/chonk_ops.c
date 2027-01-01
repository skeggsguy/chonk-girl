/*
 * chonk_ops.c — chonky-girl Step 2 Chunk 1: basic NemoChonk kernels (Part 1).
 *
 * Pure C11 over the chonk_metal.h bridge. chonk_ops_init() compiles
 * shaders/chonk_ops.metal at runtime and caches one PSO per kernel; every
 * chonk_ops_* function encodes exactly one dispatch into the caller's
 * command buffer (no host sync here — the caller commits). All threadgroups
 * are (128, 1, 1); reductions in the shader assume exactly 4 simdgroups.
 */

#include <stdlib.h>

#include "chonk_metal.h"
#include "chonk_ops.h"

/* Kernel ids — order matches k_names below and the MSL function names. */
enum {
    K_EMBED_Q8_0,
    K_RMSNORM,
    K_LAYERNORM,
    K_HC_INIT,
    K_HC_READ_RMSNORM,
    K_HC_READ_RMSNORM_DUAL,
    K_HC_WRITE_MIX,
    K_ADD_HC_WRITE_MIX,
    K_LINEAR_Q8_0,
    K_LINEAR_Q8_0_BATCH,
    K_LINEAR_Q8_0_GEMM,
    K_LINEAR_Q8_0_GEMM_M32,
    K_LINEAR_Q8_0_GEMM_RELU,
    K_LINEAR_Q8_0_GEMM_M32_RELU,
    K_LINEAR_F32,
    K_LINEAR_F32_BATCH,
    K_LINEAR_F32_GEMM,
    K_RELU_SQR_CLAMP,
    K_ADD,
    K_CONCAT2,
    K_MOE_ROUTE,
    K_MOE_MXFP4_UP,
    K_MOE_MXFP4_DOWN_ACC,
    K_GDP_CONV,
    K_GDP_CONV_SNAP,
    K_GDP_STEP,
    K_GDP_STEP_QUAD,
    K_GDP_STEP_OCT,
    K_GDP_STEP_SNAP,
    K_GDP_CHUNK_S1,
    K_GDP_CHUNK_S2,
    K_KV_STORE_Q8,
    K_INDEXER_SCORE,
    K_INDEXER_TOPK,
    K_IDX_TOPK_INIT,
    K_IDX_TOPK_HIST,
    K_IDX_TOPK_REDUCE,
    K_IDX_TOPK_COUNT,
    K_IDX_TOPK_SCAN,
    K_IDX_TOPK_COMPACT,
    K_MQA_ATTN,
    K_MOE_MXFP4_UP_GRP,
    K_MOE_MXFP4_DOWN_GRP,
    K_MOE_MXFP4_UP_GEMM,
    K_MOE_MXFP4_UP_GEMM_M32,
    K_MOE_MXFP4_UP_GEMM_M16,
    K_MOE_MXFP4_DOWN_GEMM,
    K_MOE_MXFP4_DOWN_GEMM_M32,
    K_MOE_MXFP4_DOWN_GEMM_M16,
    K_MOE_WEIGHTED_RED,
    K_MOE_WEIGHTED_RED_NORM,
    K_KV_STORE_Q8_PAGED,
    K_INDEXER_SCORE_PAGED,
    K_INDEXER_SCORE_PAGED_GEMM,
    K_MQA_ATTN_PAGED,
    K_MQA_ATTN_PAGED_PREFILL,
    K_MQA_ATTN_PAGED_PREFILL_TC,
    K_GDP_CONV_SLOTS,
    K_GDP_STEP_SLOTS,
    K_GDP_CONV_RAGGED_SNAP,
    K_GDP_STEP_RAGGED_SNAP,
    K_GDP_POST_NORM,
    K_GDP_POST_NORM_V64,
    K_KV_STORE_Q8_SLOTS,
    K_INDEXER_SCORE_SLOTS,
    K_MQA_ATTN_SLOTS,
    K_LOGITS_STATS_P1,
    K_LOGITS_STATS_P2,
    K_MOE_PACK_IND,
    K_COUNT
};

static const char *const k_names[K_COUNT] = {
    "chonk_ops_embed_q8_0",
    "chonk_ops_rmsnorm",
    "chonk_ops_layernorm",
    "chonk_ops_hc_init",
    "chonk_ops_hc_read_rmsnorm",
    "chonk_ops_hc_read_rmsnorm_dual",
    "chonk_ops_hc_write_mix",
    "chonk_ops_add_hc_write_mix",
    "chonk_ops_linear_q8_0",
    "chonk_ops_linear_q8_0_batch",
    "chonk_ops_linear_q8_0_gemm",
    "chonk_ops_linear_q8_0_gemm_m32",
    "chonk_ops_linear_q8_0_gemm_relu",
    "chonk_ops_linear_q8_0_gemm_m32_relu",
    "chonk_ops_linear_f32",
    "chonk_ops_linear_f32_batch",
    "chonk_ops_linear_f32_gemm",
    "chonk_ops_relu_sqr_clamp",
    "chonk_ops_add",
    "chonk_ops_concat2",
    "chonk_ops_moe_route",
    "chonk_ops_moe_mxfp4_up",
    "chonk_ops_moe_mxfp4_down_acc",
    "chonk_ops_gdp_conv1d_silu",
    "chonk_ops_gdp_conv1d_silu_snap",
    "chonk_ops_gdp_step",
    "chonk_ops_gdp_step_quad",
    "chonk_ops_gdp_step_oct",
    "chonk_ops_gdp_step_snap",
    "chonk_ops_gdp_chunk_s1",
    "chonk_ops_gdp_chunk_s2",
    "chonk_ops_kv_store_q8",
    "chonk_ops_indexer_score",
    "chonk_ops_indexer_topk",
    "chonk_ops_idx_topk_init",
    "chonk_ops_idx_topk_hist",
    "chonk_ops_idx_topk_reduce",
    "chonk_ops_idx_topk_count",
    "chonk_ops_idx_topk_scan",
    "chonk_ops_idx_topk_compact",
    "chonk_ops_mqa_attn",
    "chonk_ops_moe_mxfp4_up_grouped",
    "chonk_ops_moe_mxfp4_down_grouped",
    "chonk_ops_moe_mxfp4_up_gemm",
    "chonk_ops_moe_mxfp4_up_gemm_m32",
    "chonk_ops_moe_mxfp4_up_gemm_m16",
    "chonk_ops_moe_mxfp4_down_gemm",
    "chonk_ops_moe_mxfp4_down_gemm_m32",
    "chonk_ops_moe_mxfp4_down_gemm_m16",
    "chonk_ops_moe_weighted_reduce",
    "chonk_ops_moe_weighted_reduce_rmsnorm",
    "chonk_ops_kv_store_q8_paged",
    "chonk_ops_indexer_score_paged",
    "chonk_ops_indexer_score_paged_gemm",
    "chonk_ops_mqa_attn_paged",
    "chonk_ops_mqa_attn_paged_prefill",
    "chonk_ops_mqa_attn_paged_prefill_tc",
    "chonk_ops_gdp_conv1d_silu_slots",
    "chonk_ops_gdp_step_slots",
    "chonk_ops_gdp_conv1d_silu_ragged_snap",
    "chonk_ops_gdp_step_ragged_snap",
    "chonk_ops_gdp_post_norm",
    "chonk_ops_gdp_post_norm_v64",
    "chonk_ops_kv_store_q8_slots",
    "chonk_ops_indexer_score_slots",
    "chonk_ops_mqa_attn_slots",
    "chonk_ops_logits_stats_p1",
    "chonk_ops_logits_stats_p2",
    "chonk_ops_moe_pack_indirect",
};

#define CHONK_TOPK_PAR_MAX_T  256u
#define CHONK_TOPK_PAR_MAX_P   64u
#define CHONK_TOPK_PAR_STRIDE 2368u /* uint32s/row = 9,472 B */

struct chonk_ops_ctx {
    chonk_metal_lib    *lib;
    chonk_metal_kernel *kern[K_COUNT];
    chonk_metal_buffer *topk_scratch; /* 256 * 9,472 B = 2.31 MiB reusable Split-K scratch */
};

chonk_ops_ctx *chonk_ops_init(chonk_metal_ctx *ctx) {
    if (!ctx) return NULL;
    chonk_ops_ctx *ops = (chonk_ops_ctx *)calloc(1, sizeof(*ops));
    if (!ops) return NULL;

    ops->lib = chonk_metal_lib_open(ctx, CHONK_OPS_SHADER);
    if (!ops->lib) {
        free(ops);
        return NULL;
    }
    for (int i = 0; i < K_COUNT; i++) {
        ops->kern[i] = chonk_metal_kernel_new(ctx, ops->lib, k_names[i]);
        if (!ops->kern[i]) {
            chonk_ops_free(ops); /* closes partial PSOs + lib */
            return NULL;
        }
    }
    const size_t sc_bytes = (size_t)CHONK_TOPK_PAR_MAX_T * CHONK_TOPK_PAR_STRIDE * sizeof(uint32_t);
    ops->topk_scratch = chonk_buf_new(ctx, sc_bytes);
    if (!ops->topk_scratch ||
        !chonk_metal_residency_add(ctx, ops->topk_scratch) ||
        !chonk_metal_residency_commit(ctx)) {
        chonk_ops_free(ops);
        return NULL;
    }
    return ops;
}

void chonk_ops_free(chonk_ops_ctx *ops) {
    if (!ops) return;
    if (ops->topk_scratch) chonk_buf_free(ops->topk_scratch);
    for (int i = 0; i < K_COUNT; i++) {
        if (ops->kern[i]) chonk_metal_kernel_close(ops->kern[i]);
    }
    if (ops->lib) chonk_metal_lib_close(ops->lib);
    free(ops);
}

/* Single dispatch helper: TG is always (128, 1, 1); every arg struct is
 * 16 bytes (layout-locked on both sides). */
static bool dispatch(chonk_ops_ctx               *ops,
                     int                          k,
                     chonk_metal_cmd             *cmd,
                     const chonk_metal_buf_arg_t *bufs,
                     size_t                       n_bufs,
                     const void                  *args,
                     size_t                       args_len,
                     uint32_t                     grid_x,
                     uint32_t                     grid_y) {
    if (!ops || !cmd || !ops->kern[k]) return false;
    return chonk_metal_cmd_dispatch(cmd, ops->kern[k], bufs, n_bufs,
                                    args, args_len, grid_x, grid_y, 1,
                                    128, 1, 1);
}

#define GRID_DIV(n) (((n) + 127u) / 128u)

bool chonk_ops_embed_q8_0(chonk_ops_ctx       *ops,
                          chonk_metal_cmd      *cmd,
                          chonk_metal_buf_arg_t tok_ids,
                          chonk_metal_buf_arg_t tok_embd_q8,
                          chonk_metal_buf_arg_t out,
                          uint32_t T, uint32_t D) {
    chonk_args_td_t args = { T, D, 0, 0 };
    const chonk_metal_buf_arg_t bufs[3] = { tok_ids, tok_embd_q8, out };
    return dispatch(ops, K_EMBED_Q8_0, cmd, bufs, 3, &args, sizeof(args),
                    GRID_DIV(D), T);
}

bool chonk_ops_rmsnorm(chonk_ops_ctx       *ops,
                       chonk_metal_cmd      *cmd,
                       chonk_metal_buf_arg_t x,
                       chonk_metal_buf_arg_t w,
                       chonk_metal_buf_arg_t out,
                       uint32_t T, uint32_t D, float eps) {
    chonk_args_norm_t args = { T, D, eps, 0 };
    const chonk_metal_buf_arg_t bufs[3] = { x, w, out };
    return dispatch(ops, K_RMSNORM, cmd, bufs, 3, &args, sizeof(args), T, 1);
}

bool chonk_ops_layernorm(chonk_ops_ctx       *ops,
                         chonk_metal_cmd      *cmd,
                         chonk_metal_buf_arg_t x,
                         chonk_metal_buf_arg_t w,
                         chonk_metal_buf_arg_t b,
                         chonk_metal_buf_arg_t out,
                         uint32_t T, uint32_t D, float eps) {
    chonk_args_norm_t args = { T, D, eps, 0 };
    const chonk_metal_buf_arg_t bufs[4] = { x, w, b, out };
    return dispatch(ops, K_LAYERNORM, cmd, bufs, 4, &args, sizeof(args), T, 1);
}

bool chonk_ops_hc_init(chonk_ops_ctx       *ops,
                       chonk_metal_cmd      *cmd,
                       chonk_metal_buf_arg_t x,
                       chonk_metal_buf_arg_t streams,
                       uint32_t T, uint32_t D) {
    chonk_args_td_t args = { T, D, 0, 0 };
    const chonk_metal_buf_arg_t bufs[2] = { x, streams };
    return dispatch(ops, K_HC_INIT, cmd, bufs, 2, &args, sizeof(args),
                    GRID_DIV((uint32_t)T * D), 1);
}

bool chonk_ops_hc_read_rmsnorm(chonk_ops_ctx       *ops,
                               chonk_metal_cmd      *cmd,
                               chonk_metal_buf_arg_t streams,
                               chonk_metal_buf_arg_t w_read,
                               chonk_metal_buf_arg_t norm_w,
                               chonk_metal_buf_arg_t out,
                               uint32_t T, uint32_t D, float eps) {
    chonk_args_norm_t args = { T, D, eps, 0 };
    const chonk_metal_buf_arg_t bufs[4] = { streams, w_read, norm_w, out };
    return dispatch(ops, K_HC_READ_RMSNORM, cmd, bufs, 4, &args,
                    sizeof(args), T, 1);
}

bool chonk_ops_hc_read_rmsnorm_dual(chonk_ops_ctx       *ops,
                                    chonk_metal_cmd      *cmd,
                                    chonk_metal_buf_arg_t streams,
                                    chonk_metal_buf_arg_t w_read0,
                                    chonk_metal_buf_arg_t norm_w0,
                                    chonk_metal_buf_arg_t out0,
                                    chonk_metal_buf_arg_t w_read1,
                                    chonk_metal_buf_arg_t norm_w1,
                                    chonk_metal_buf_arg_t out1,
                                    uint32_t T, uint32_t D, float eps) {
    chonk_args_norm_t args = { T, D, eps, 0 };
    const chonk_metal_buf_arg_t bufs[7] = {
        streams, w_read0, norm_w0, out0, w_read1, norm_w1, out1
    };
    return dispatch(ops, K_HC_READ_RMSNORM_DUAL, cmd, bufs, 7, &args,
                    sizeof(args), T, 1);
}

bool chonk_ops_hc_write_mix(chonk_ops_ctx       *ops,
                            chonk_metal_cmd      *cmd,
                            chonk_metal_buf_arg_t streams,
                            chonk_metal_buf_arg_t mix,
                            chonk_metal_buf_arg_t w_write,
                            chonk_metal_buf_arg_t upd,
                            uint32_t T, uint32_t D) {
    const bool vec4 = ((D & 3u) == 0u);
    chonk_args_td_t args = { T, D, vec4 ? 1u : 0u, 0u };
    const chonk_metal_buf_arg_t bufs[4] = { streams, mix, w_write, upd };
    return dispatch(ops, K_HC_WRITE_MIX, cmd, bufs, 4, &args, sizeof(args),
                    vec4 ? GRID_DIV(D / 4u) : GRID_DIV((uint32_t)T * D),
                    vec4 ? T : 1u);
}

bool chonk_ops_add_hc_write_mix(chonk_ops_ctx       *ops,
                                chonk_metal_cmd      *cmd,
                                chonk_metal_buf_arg_t streams,
                                chonk_metal_buf_arg_t mix,
                                chonk_metal_buf_arg_t w_write,
                                chonk_metal_buf_arg_t a,
                                chonk_metal_buf_arg_t b,
                                uint32_t T, uint32_t D) {
    const bool vec4 = ((D & 3u) == 0u);
    chonk_args_td_t args = { T, D, vec4 ? 1u : 0u, 0u };
    const chonk_metal_buf_arg_t bufs[5] = { streams, mix, w_write, a, b };
    return dispatch(ops, K_ADD_HC_WRITE_MIX, cmd, bufs, 5, &args, sizeof(args),
                    vec4 ? GRID_DIV(D / 4u) : GRID_DIV((uint32_t)T * D),
                    vec4 ? T : 1u);
}

bool chonk_ops_linear_q8_0_act(chonk_ops_ctx       *ops,
                               chonk_metal_cmd      *cmd,
                               chonk_metal_buf_arg_t x,
                               chonk_metal_buf_arg_t w_q8,
                               chonk_metal_buf_arg_t y,
                               uint32_t T, uint32_t N, uint32_t K,
                               float relu_clamp) {
    chonk_args_linear_t args = { T, N, K, relu_clamp };
    const chonk_metal_buf_arg_t bufs[3] = { x, w_q8, y };
    if (T == 1u) {
        return dispatch(ops, K_LINEAR_Q8_0, cmd, bufs, 3, &args, sizeof(args),
                        (N + 7u) / 8u, 1u);
    }
    if (T <= 8u) {
        return dispatch(ops, K_LINEAR_Q8_0_BATCH, cmd, bufs, 3, &args,
                        sizeof(args), (N + 7u) / 8u, 1u);
    }
    const bool has_relu = (relu_clamp > 0.0f);
    if (T <= 32u) {
        return dispatch(ops, has_relu ? K_LINEAR_Q8_0_GEMM_M32_RELU : K_LINEAR_Q8_0_GEMM_M32,
                        cmd, bufs, 3, &args, sizeof(args), (N + 127u) / 128u, 1u);
    }
    return dispatch(ops, has_relu ? K_LINEAR_Q8_0_GEMM_RELU : K_LINEAR_Q8_0_GEMM,
                    cmd, bufs, 3, &args, sizeof(args),
                    (N + 127u) / 128u, (T + 63u) / 64u);
}

bool chonk_ops_linear_q8_0(chonk_ops_ctx       *ops,
                           chonk_metal_cmd      *cmd,
                           chonk_metal_buf_arg_t x,
                           chonk_metal_buf_arg_t w_q8,
                           chonk_metal_buf_arg_t y,
                           uint32_t T, uint32_t N, uint32_t K) {
    return chonk_ops_linear_q8_0_act(ops, cmd, x, w_q8, y, T, N, K, 0.0f);
}

bool chonk_ops_linear_f32(chonk_ops_ctx       *ops,
                          chonk_metal_cmd      *cmd,
                          chonk_metal_buf_arg_t x,
                          chonk_metal_buf_arg_t w_f32,
                          chonk_metal_buf_arg_t y,
                          uint32_t T, uint32_t N, uint32_t K) {
    chonk_args_linear_t args = { T, N, K, 0.0f };
    const chonk_metal_buf_arg_t bufs[3] = { x, w_f32, y };
    if (T > 8u) {
        return dispatch(ops, K_LINEAR_F32_GEMM, cmd, bufs, 3, &args,
                        sizeof(args), (N + 31u) / 32u, (T + 63u) / 64u);
    }
    if (T <= 4u) {
        return dispatch(ops, K_LINEAR_F32_BATCH, cmd, bufs, 3, &args,
                        sizeof(args), (N + 7u) / 8u, 1u);
    }
    return dispatch(ops, K_LINEAR_F32_BATCH, cmd, bufs, 3, &args,
                    sizeof(args), (N + 3u) / 4u, (T + 7u) / 8u);
}

bool chonk_ops_relu_sqr_clamp(chonk_ops_ctx       *ops,
                              chonk_metal_cmd      *cmd,
                              chonk_metal_buf_arg_t x,
                              chonk_metal_buf_arg_t out,
                              uint32_t n, float limit) {
    chonk_args_act_t args = { n, 0, limit, 0 };
    const chonk_metal_buf_arg_t bufs[2] = { x, out };
    return dispatch(ops, K_RELU_SQR_CLAMP, cmd, bufs, 2, &args, sizeof(args),
                    GRID_DIV(n), 1);
}

bool chonk_ops_add(chonk_ops_ctx       *ops,
                   chonk_metal_cmd      *cmd,
                   chonk_metal_buf_arg_t a,
                   chonk_metal_buf_arg_t b,
                   chonk_metal_buf_arg_t out,
                   uint32_t n) {
    chonk_args_n_t args = { n, 0, 0, 0 };
    const chonk_metal_buf_arg_t bufs[3] = { a, b, out };
    return dispatch(ops, K_ADD, cmd, bufs, 3, &args, sizeof(args), GRID_DIV(n),
                    1);
}

bool chonk_ops_concat2(chonk_ops_ctx       *ops,
                       chonk_metal_cmd      *cmd,
                       chonk_metal_buf_arg_t a,
                       chonk_metal_buf_arg_t b,
                       chonk_metal_buf_arg_t out,
                       uint32_t T, uint32_t D) {
    chonk_args_td_t args = { T, D, 0, 0 };
    const chonk_metal_buf_arg_t bufs[3] = { a, b, out };
    return dispatch(ops, K_CONCAT2, cmd, bufs, 3, &args, sizeof(args),
                    GRID_DIV((uint32_t)T * D), 1);
}

/* ------------------------------------------------------------------ */
/* Step 2 Chunk 2A: MoE router + MXFP4 routed-expert kernels.         */
/* ------------------------------------------------------------------ */

bool chonk_ops_moe_route(chonk_ops_ctx       *ops,
                         chonk_metal_cmd      *cmd,
                         chonk_metal_buf_arg_t logits,
                         chonk_metal_buf_arg_t exp_probs_b,
                         chonk_metal_buf_arg_t out_ids,
                         chonk_metal_buf_arg_t out_w,
                         uint32_t T, uint32_t n_expert, uint32_t k,
                         float w_scale) {
    chonk_args_moe_route_t args = { n_expert, k, w_scale, 0 };
    const chonk_metal_buf_arg_t bufs[4] = { logits, exp_probs_b, out_ids,
                                            out_w };
    return dispatch(ops, K_MOE_ROUTE, cmd, bufs, 4, &args, sizeof(args), T, 1);
}

bool chonk_ops_moe_mxfp4_up(chonk_ops_ctx       *ops,
                            chonk_metal_cmd      *cmd,
                            chonk_metal_buf_arg_t x_lat,
                            chonk_metal_buf_arg_t pool_buf,
                            chonk_metal_buf_arg_t expert_byte_offsets,
                            chonk_metal_buf_arg_t topk_ids,
                            chonk_metal_buf_arg_t out_mid,
                            uint32_t T, uint32_t k, uint32_t D_lat,
                            uint32_t D_ff, float relu_clamp) {
    chonk_args_moe_up_t args = { k, D_lat, D_ff, relu_clamp };
    const chonk_metal_buf_arg_t bufs[5] = { x_lat, pool_buf,
                                            expert_byte_offsets, topk_ids,
                                            out_mid };
    return dispatch(ops, K_MOE_MXFP4_UP, cmd, bufs, 5, &args, sizeof(args),
                    (D_ff + 7u) / 8u, T * k);
}

bool chonk_ops_moe_mxfp4_down_acc(chonk_ops_ctx       *ops,
                                  chonk_metal_cmd      *cmd,
                                  chonk_metal_buf_arg_t mid,
                                  chonk_metal_buf_arg_t pool_buf,
                                  chonk_metal_buf_arg_t expert_byte_offsets,
                                  chonk_metal_buf_arg_t topk_ids,
                                  chonk_metal_buf_arg_t topk_w,
                                  chonk_metal_buf_arg_t out_lat,
                                  uint32_t T, uint32_t k, uint32_t D_lat,
                                  uint32_t D_ff, uint32_t up_bytes) {
    chonk_args_moe_down_t args = { k, D_lat, D_ff, up_bytes };
    const chonk_metal_buf_arg_t bufs[6] = { mid, pool_buf,
                                            expert_byte_offsets, topk_ids,
                                            topk_w, out_lat };
    return dispatch(ops, K_MOE_MXFP4_DOWN_ACC, cmd, bufs, 6, &args,
                    sizeof(args), (D_lat + 7u) / 8u, T);
}

/* ------------------------------------------------------------------ */
/* Step 2 Chunk 2B: Gated DeltaProduct (GDP) kernels.                  */
/* ------------------------------------------------------------------ */

bool chonk_ops_gdp_conv1d_silu(chonk_ops_ctx       *ops,
                               chonk_metal_cmd      *cmd,
                               chonk_metal_buf_arg_t q,
                               chonk_metal_buf_arg_t k,
                               chonk_metal_buf_arg_t v,
                               chonk_metal_buf_arg_t conv_state,
                               chonk_metal_buf_arg_t conv_w,
                               chonk_metal_buf_arg_t out_mixed,
                               uint32_t T, uint32_t H, uint32_t D,
                               uint32_t V, uint32_t R) {
    chonk_args_gdp_t args = { T, H, D, V, R, 0.0f };
    const chonk_metal_buf_arg_t bufs[6] = { q, k, v, conv_state, conv_w,
                                            out_mixed };
    const uint32_t C = H * (D + R * (D + V));
    return dispatch(ops, K_GDP_CONV, cmd, bufs, 6, &args, sizeof(args),
                    GRID_DIV(C), 1);
}

bool chonk_ops_gdp_conv1d_silu_snap(chonk_ops_ctx       *ops,
                                    chonk_metal_cmd      *cmd,
                                    chonk_metal_buf_arg_t q,
                                    chonk_metal_buf_arg_t k,
                                    chonk_metal_buf_arg_t v,
                                    chonk_metal_buf_arg_t conv_state,
                                    chonk_metal_buf_arg_t conv_w,
                                    chonk_metal_buf_arg_t out_mixed,
                                    chonk_metal_buf_arg_t snaps,
                                    uint32_t T, uint32_t H, uint32_t D,
                                    uint32_t V, uint32_t R) {
    chonk_args_gdp_t args = { T, H, D, V, R, 0.0f };
    const chonk_metal_buf_arg_t bufs[7] = { q, k, v, conv_state, conv_w,
                                            out_mixed, snaps };
    const uint32_t C = H * (D + R * (D + V));
    return dispatch(ops, K_GDP_CONV_SNAP, cmd, bufs, 7, &args, sizeof(args),
                    GRID_DIV(C), 1);
}

bool chonk_ops_gdp_step(chonk_ops_ctx       *ops,
                        chonk_metal_cmd      *cmd,
                        chonk_metal_buf_arg_t mixed,
                        chonk_metal_buf_arg_t alpha_raw,
                        chonk_metal_buf_arg_t beta_raw,
                        chonk_metal_buf_arg_t gate_raw,
                        chonk_metal_buf_arg_t ssm_a,
                        chonk_metal_buf_arg_t ssm_dt_b,
                        chonk_metal_buf_arg_t ssm_norm,
                        chonk_metal_buf_arg_t state,
                        chonk_metal_buf_arg_t out,
                        uint32_t T, uint32_t H, uint32_t D, uint32_t V,
                        uint32_t R, float rms_eps) {
    chonk_args_gdp_t args = { T, H, D, V, R, rms_eps };
    const chonk_metal_buf_arg_t bufs[9] = { mixed, alpha_raw, beta_raw,
                                            gate_raw, ssm_a, ssm_dt_b,
                                            ssm_norm, state, out };
    if (T >= 16u && (V & 7u) == 0u && (D & 3u) == 0u) {
        if (!dispatch(ops, K_GDP_STEP_OCT, cmd, bufs, 9, &args, sizeof(args),
                      (V + 31u) / 32u, H))
            return false;
    } else if (T >= 16u && (V & 3u) == 0u && (D & 3u) == 0u) {
        if (!dispatch(ops, K_GDP_STEP_QUAD, cmd, bufs, 9, &args, sizeof(args),
                      (V + 15u) / 16u, H))
            return false;
    } else {
        if (!dispatch(ops, K_GDP_STEP, cmd, bufs, 9, &args, sizeof(args),
                      (V + 3u) / 4u, H))
            return false;
    }
    chonk_metal_cmd_barrier(cmd);
    return chonk_ops_gdp_post_norm(ops, cmd, out, ssm_norm, T, H, D, V, R, rms_eps);
}

bool chonk_ops_gdp_step_snap(chonk_ops_ctx       *ops,
                             chonk_metal_cmd      *cmd,
                             chonk_metal_buf_arg_t mixed,
                             chonk_metal_buf_arg_t alpha_raw,
                             chonk_metal_buf_arg_t beta_raw,
                             chonk_metal_buf_arg_t gate_raw,
                             chonk_metal_buf_arg_t ssm_a,
                             chonk_metal_buf_arg_t ssm_dt_b,
                             chonk_metal_buf_arg_t ssm_norm,
                             chonk_metal_buf_arg_t state,
                             chonk_metal_buf_arg_t out,
                             chonk_metal_buf_arg_t snaps,
                             uint32_t T, uint32_t H, uint32_t D, uint32_t V,
                             uint32_t R, float rms_eps) {
    chonk_args_gdp_t args = { T, H, D, V, R, rms_eps };
    const chonk_metal_buf_arg_t bufs[10] = { mixed, alpha_raw, beta_raw,
                                             gate_raw, ssm_a, ssm_dt_b,
                                             ssm_norm, state, out, snaps };
    if (!dispatch(ops, K_GDP_STEP_SNAP, cmd, bufs, 10, &args, sizeof(args),
                  (V + 3u) / 4u, H))
        return false;
    chonk_metal_cmd_barrier(cmd);
    return chonk_ops_gdp_post_norm(ops, cmd, out, ssm_norm, T, H, D, V, R, rms_eps);
}

static void gdp_chunk_ws_slices(chonk_metal_buf_arg_t ws,
                                uint32_t H,
                                uint32_t n_chunks,
                                chonk_metal_buf_arg_t out_slices[6]) {
    const size_t nh = (size_t)n_chunks * (size_t)H;
    const size_t sz_W  = nh * 48u * 128u * 2u;
    const size_t sz_U  = nh * 48u * 64u  * 2u;
    const size_t sz_Ks = nh * 48u * 128u * 2u;
    const size_t sz_Qn = nh * 16u * 128u * 2u;
    const size_t sz_M  = nh * 16u * 48u  * 2u;
    size_t off = 0u;
    out_slices[0] = ws; out_slices[0].offset += off; off += sz_W;
    out_slices[1] = ws; out_slices[1].offset += off; off += sz_U;
    out_slices[2] = ws; out_slices[2].offset += off; off += sz_Ks;
    out_slices[3] = ws; out_slices[3].offset += off; off += sz_Qn;
    out_slices[4] = ws; out_slices[4].offset += off; off += sz_M;
    out_slices[5] = ws; out_slices[5].offset += off;
}

bool chonk_ops_gdp_chunk_s1(chonk_ops_ctx       *ops,
                            chonk_metal_cmd      *cmd,
                            chonk_metal_buf_arg_t q,
                            chonk_metal_buf_arg_t k,
                            chonk_metal_buf_arg_t v,
                            chonk_metal_buf_arg_t conv_state,
                            chonk_metal_buf_arg_t conv_w,
                            chonk_metal_buf_arg_t alpha_raw,
                            chonk_metal_buf_arg_t beta_raw,
                            chonk_metal_buf_arg_t ssm_a,
                            chonk_metal_buf_arg_t ssm_dt_b,
                            chonk_metal_buf_arg_t workspace,
                            uint32_t T, uint32_t H, uint32_t D,
                            uint32_t V, uint32_t R,
                            uint32_t t_base, uint32_t n_chunks) {
    chonk_metal_buf_arg_t ws[6];
    gdp_chunk_ws_slices(workspace, H, n_chunks, ws);
    chonk_args_gdp_chunk_t args = { T, H, D, V, R, t_base, n_chunks, 0u };
    const chonk_metal_buf_arg_t bufs[15] = {
        q, k, v, conv_state, conv_w, alpha_raw, beta_raw, ssm_a, ssm_dt_b,
        ws[0], ws[1], ws[2], ws[3], ws[4], ws[5]
    };
    return dispatch(ops, K_GDP_CHUNK_S1, cmd, bufs, 15, &args, sizeof(args),
                    n_chunks, H);
}

bool chonk_ops_gdp_chunk_s2(chonk_ops_ctx       *ops,
                            chonk_metal_cmd      *cmd,
                            chonk_metal_buf_arg_t workspace,
                            chonk_metal_buf_arg_t gate_raw,
                            chonk_metal_buf_arg_t state,
                            chonk_metal_buf_arg_t out,
                            chonk_metal_buf_arg_t q,
                            chonk_metal_buf_arg_t k,
                            chonk_metal_buf_arg_t v,
                            chonk_metal_buf_arg_t conv_state,
                            uint32_t T, uint32_t H, uint32_t D,
                            uint32_t V, uint32_t R,
                            uint32_t t_base, uint32_t n_chunks,
                            uint32_t is_last_sb) {
    chonk_metal_buf_arg_t ws[6];
    gdp_chunk_ws_slices(workspace, H, n_chunks, ws);
    chonk_args_gdp_chunk_t args = { T, H, D, V, R, t_base, n_chunks, is_last_sb };
    const chonk_metal_buf_arg_t bufs[13] = {
        ws[0], ws[1], ws[2], ws[3], ws[4], ws[5],
        gate_raw, state, out, q, k, v, conv_state
    };
    return dispatch(ops, K_GDP_CHUNK_S2, cmd, bufs, 13, &args, sizeof(args),
                    V / 16u, H);
}

bool chonk_ops_gdp_post_norm(chonk_ops_ctx       *ops,
                             chonk_metal_cmd      *cmd,
                             chonk_metal_buf_arg_t out,
                             chonk_metal_buf_arg_t ssm_norm,
                             uint32_t T, uint32_t H, uint32_t D,
                             uint32_t V, uint32_t R, float rms_eps) {
    chonk_args_gdp_t args = { T, H, D, V, R, rms_eps };
    const chonk_metal_buf_arg_t nbufs[2] = { out, ssm_norm };
    if (V == 64u) {
        return dispatch(ops, K_GDP_POST_NORM_V64, cmd, nbufs, 2, &args, sizeof(args),
                        (H + 3u) / 4u, T);
    }
    return dispatch(ops, K_GDP_POST_NORM, cmd, nbufs, 2, &args, sizeof(args), H, T);
}

bool chonk_ops_gdp_fused_prefill_tc(chonk_ops_ctx       *ops,
                                    chonk_metal_cmd      *cmd,
                                    chonk_metal_buf_arg_t q,
                                    chonk_metal_buf_arg_t k,
                                    chonk_metal_buf_arg_t v,
                                    chonk_metal_buf_arg_t conv_state,
                                    chonk_metal_buf_arg_t conv_w,
                                    chonk_metal_buf_arg_t alpha_raw,
                                    chonk_metal_buf_arg_t beta_raw,
                                    chonk_metal_buf_arg_t gate_raw,
                                    chonk_metal_buf_arg_t ssm_a,
                                    chonk_metal_buf_arg_t ssm_dt_b,
                                    chonk_metal_buf_arg_t ssm_norm,
                                    chonk_metal_buf_arg_t state,
                                    chonk_metal_buf_arg_t out,
                                    chonk_metal_buf_arg_t workspace,
                                    size_t                workspace_bytes,
                                    uint32_t T, uint32_t H, uint32_t D,
                                    uint32_t V, uint32_t R, float rms_eps) {
    if (D != 128u || V != 64u || R != 3u || T < 3u) return false;
    const size_t bytes_per_chunk = (size_t)H * (size_t)CHONK_GDP_CHUNK_BYTES_PER_HEAD;
    const uint32_t sb_cap = (uint32_t)(workspace_bytes / bytes_per_chunk);
    if (sb_cap == 0u) return false;
    for (uint32_t tb = 0u; tb < T; tb += sb_cap * 16u) {
        const uint32_t rem = T - tb;
        uint32_t nc = (rem + 15u) / 16u;
        if (nc > sb_cap) nc = sb_cap;
        const uint32_t is_last = (tb + nc * 16u >= T) ? 1u : 0u;
        if (!chonk_ops_gdp_chunk_s1(ops, cmd, q, k, v, conv_state, conv_w,
                                    alpha_raw, beta_raw, ssm_a, ssm_dt_b,
                                    workspace, T, H, D, V, R, tb, nc))
            return false;
        chonk_metal_cmd_barrier(cmd);
        if (!chonk_ops_gdp_chunk_s2(ops, cmd, workspace, gate_raw, state, out,
                                    q, k, v, conv_state,
                                    T, H, D, V, R, tb, nc, is_last))
            return false;
        chonk_metal_cmd_barrier(cmd);
    }
    return chonk_ops_gdp_post_norm(ops, cmd, out, ssm_norm, T, H, D, V, R, rms_eps);
}

/* ------------------------------------------------------------------ */
/* Step 2 Chunk 2C: Sparse MQA + Lightning Indexer + Q8_0 KV store.    */
/* ------------------------------------------------------------------ */

#include <math.h>

bool chonk_ops_kv_store_q8(chonk_ops_ctx       *ops,
                           chonk_metal_cmd      *cmd,
                           chonk_metal_buf_arg_t k,
                           chonk_metal_buf_arg_t v,
                           chonk_metal_buf_arg_t k_idx,
                           chonk_metal_buf_arg_t kv_k_q8,
                           chonk_metal_buf_arg_t kv_v_q8,
                           chonk_metal_buf_arg_t kv_idx_q8,
                           uint32_t pos0, uint32_t T,
                           uint32_t D_kv, uint32_t D_idx) {
    chonk_args_kv_store_t args = { pos0, T, D_kv, D_idx };
    const chonk_metal_buf_arg_t bufs[6] = { k, v, k_idx, kv_k_q8, kv_v_q8, kv_idx_q8 };
    const uint32_t total_blocks = (D_kv / 32u) * 2u + (D_idx / 32u);
    return dispatch(ops, K_KV_STORE_Q8, cmd, bufs, 6, &args, sizeof(args),
                    GRID_DIV(total_blocks), T);
}

bool chonk_ops_lightning_indexer(chonk_ops_ctx       *ops,
                                 chonk_metal_cmd      *cmd,
                                 chonk_metal_buf_arg_t q_idx,
                                 chonk_metal_buf_arg_t k_idx_q8,
                                 chonk_metal_buf_arg_t w_idx,
                                 chonk_metal_buf_arg_t scores_scratch,
                                 chonk_metal_buf_arg_t out_topk,
                                 uint32_t pos0, uint32_t T, uint32_t n_kv,
                                 uint32_t H_idx, uint32_t D_idx, uint32_t topk) {
    chonk_args_indexer_t args = {
        pos0, T, n_kv, H_idx, D_idx, topk,
        1.0f / sqrtf((float)(H_idx * D_idx)), 0u
    };
    const chonk_metal_buf_arg_t sbufs[4] = { q_idx, k_idx_q8, w_idx, scores_scratch };
    if (!dispatch(ops, K_INDEXER_SCORE, cmd, sbufs, 4, &args, sizeof(args),
                  GRID_DIV(n_kv), T)) {
        return false;
    }
    chonk_metal_cmd_barrier(cmd);
    const chonk_metal_buf_arg_t tbufs[2] = { scores_scratch, out_topk };
    return dispatch(ops, K_INDEXER_TOPK, cmd, tbufs, 2, &args, sizeof(args), T, 1);
}

static uint32_t choose_topk_par_P(uint32_t T, uint32_t n_kv) {
    uint32_t P = (n_kv + 1023u) / 1024u;
    if (P < 1u) P = 1u;
    if (P > CHONK_TOPK_PAR_MAX_P) P = CHONK_TOPK_PAR_MAX_P;
    while (P > 1u && P * T > 512u) P >>= 1;
    return P;
}

bool chonk_ops_indexer_topk_ref(chonk_ops_ctx        *ops,
                                chonk_metal_cmd       *cmd,
                                chonk_metal_buf_arg_t  scores,
                                chonk_metal_buf_arg_t  out_topk,
                                uint32_t pos0, uint32_t T, uint32_t n_kv,
                                uint32_t topk) {
    chonk_args_indexer_t targs = { pos0, T, n_kv, 0u, 0u, topk, 0.0f, 0u };
    const chonk_metal_buf_arg_t tbufs[2] = { scores, out_topk };
    return dispatch(ops, K_INDEXER_TOPK, cmd, tbufs, 2, &targs, sizeof(targs), T, 1);
}

bool chonk_ops_indexer_topk_par(chonk_ops_ctx        *ops,
                                chonk_metal_cmd       *cmd,
                                chonk_metal_buf_arg_t  scores,
                                chonk_metal_buf_arg_t  out_topk,
                                const chonk_metal_buf_arg_t *slot_pos_opt,
                                uint32_t pos0, uint32_t T, uint32_t n_kv,
                                uint32_t topk, uint32_t P) {
    if (!ops || !cmd || !ops->topk_scratch || T == 0u || T > CHONK_TOPK_PAR_MAX_T) {
        return false;
    }
    if (P == 0u) P = choose_topk_par_P(T, n_kv);
    if (P > CHONK_TOPK_PAR_MAX_P) P = CHONK_TOPK_PAR_MAX_P;

    const chonk_metal_buf_arg_t sc_arg = { ops->topk_scratch, 0u };
    const chonk_metal_buf_arg_t sp_arg = slot_pos_opt ? *slot_pos_opt : sc_arg;
    const uint32_t use_sp = slot_pos_opt ? 1u : 0u;

    chonk_args_idx_topk_par_t args = { pos0, T, n_kv, topk, P, 0u, use_sp, 0u };

    const chonk_metal_buf_arg_t init_b[3] = { sp_arg, sc_arg, out_topk };
    if (!dispatch(ops, K_IDX_TOPK_INIT, cmd, init_b, 3, &args, sizeof(args), T, 1)) {
        return false;
    }
    chonk_metal_cmd_barrier(cmd);

    const chonk_metal_buf_arg_t hist_b[3] = { scores, sp_arg, sc_arg };
    const chonk_metal_buf_arg_t red_b[2]  = { sp_arg, sc_arg };
    for (uint32_t pass = 0u; pass < 3u; pass++) {
        args.pass = pass;
        if (!dispatch(ops, K_IDX_TOPK_HIST, cmd, hist_b, 3, &args, sizeof(args), P, T)) {
            return false;
        }
        chonk_metal_cmd_barrier(cmd);
        if (!dispatch(ops, K_IDX_TOPK_REDUCE, cmd, red_b, 2, &args, sizeof(args), T, 1)) {
            return false;
        }
        chonk_metal_cmd_barrier(cmd);
    }

    args.pass = 0u;
    if (!dispatch(ops, K_IDX_TOPK_COUNT, cmd, hist_b, 3, &args, sizeof(args), P, T)) {
        return false;
    }
    chonk_metal_cmd_barrier(cmd);
    if (!dispatch(ops, K_IDX_TOPK_SCAN, cmd, red_b, 2, &args, sizeof(args), T, 1)) {
        return false;
    }
    chonk_metal_cmd_barrier(cmd);
    const chonk_metal_buf_arg_t cmp_b[4] = { scores, sp_arg, sc_arg, out_topk };
    return dispatch(ops, K_IDX_TOPK_COMPACT, cmd, cmp_b, 4, &args, sizeof(args), P, T);
}

bool chonk_ops_mqa_attn(chonk_ops_ctx       *ops,
                        chonk_metal_cmd      *cmd,
                        chonk_metal_buf_arg_t q,
                        chonk_metal_buf_arg_t k_q8,
                        chonk_metal_buf_arg_t v_q8,
                        chonk_metal_buf_arg_t topk_ids,
                        chonk_metal_buf_arg_t out,
                        uint32_t pos0, uint32_t T, uint32_t n_kv,
                        uint32_t H_q, uint32_t D_kv,
                        uint32_t topk, uint32_t use_topk) {
    chonk_args_mqa_t args = {
        pos0, T, n_kv, H_q, D_kv, topk, use_topk,
        1.0f / sqrtf((float)D_kv)
    };
    const chonk_metal_buf_arg_t bufs[5] = { q, k_q8, v_q8, topk_ids, out };
    return dispatch(ops, K_MQA_ATTN, cmd, bufs, 5, &args, sizeof(args),
                    H_q, T);
}

/* ------------------------------------------------------------------ */
/* Step 3 Wave 3B: Grouped prefill MXFP4 MoE + Paged Lazy-Slab KV.     */
/* ------------------------------------------------------------------ */

#include <string.h>

bool chonk_ops_moe_mxfp4_up_grouped(chonk_ops_ctx        *ops,
                                    chonk_metal_cmd       *cmd,
                                    chonk_metal_buf_arg_t  x_lat,
                                    chonk_metal_buf_arg_t  pool_buf,
                                    chonk_metal_buf_arg_t  expert_byte_offsets,
                                    chonk_metal_buf_arg_t  grp_exp_id,
                                    chonk_metal_buf_arg_t  grp_start,
                                    chonk_metal_buf_arg_t  grp_count,
                                    chonk_metal_buf_arg_t  grp_pairs,
                                    chonk_metal_buf_arg_t  out_mid,
                                    uint32_t n_active, uint32_t k,
                                    uint32_t D_lat, uint32_t D_ff,
                                    float relu_clamp) {
    if (n_active == 0) return true;
    chonk_args_moe_grp_t args = { k, D_lat, D_ff, relu_clamp };
    const chonk_metal_buf_arg_t bufs[8] = {
        x_lat, pool_buf, expert_byte_offsets,
        grp_exp_id, grp_start, grp_count, grp_pairs, out_mid
    };
    return dispatch(ops, K_MOE_MXFP4_UP_GRP, cmd, bufs, 8, &args, sizeof(args),
                    (D_ff + 7u) / 8u, n_active);
}

bool chonk_ops_moe_mxfp4_down_grouped(chonk_ops_ctx        *ops,
                                      chonk_metal_cmd       *cmd,
                                      chonk_metal_buf_arg_t  mid,
                                      chonk_metal_buf_arg_t  pool_buf,
                                      chonk_metal_buf_arg_t  expert_byte_offsets,
                                      chonk_metal_buf_arg_t  grp_exp_id,
                                      chonk_metal_buf_arg_t  grp_start,
                                      chonk_metal_buf_arg_t  grp_count,
                                      chonk_metal_buf_arg_t  grp_pairs,
                                      chonk_metal_buf_arg_t  out_pair_lat,
                                      uint32_t n_active, uint32_t k,
                                      uint32_t D_lat, uint32_t D_ff,
                                      uint32_t up_bytes) {
    if (n_active == 0) return true;
    float up_bits = 0.0f;
    memcpy(&up_bits, &up_bytes, sizeof(up_bits));
    chonk_args_moe_grp_t args = { k, D_lat, D_ff, up_bits };
    const chonk_metal_buf_arg_t bufs[8] = {
        mid, pool_buf, expert_byte_offsets,
        grp_exp_id, grp_start, grp_count, grp_pairs, out_pair_lat
    };
    return dispatch(ops, K_MOE_MXFP4_DOWN_GRP, cmd, bufs, 8, &args, sizeof(args),
                    (D_lat + 7u) / 8u, n_active);
}

bool chonk_ops_moe_mxfp4_up_gemm(chonk_ops_ctx        *ops,
                                 chonk_metal_cmd       *cmd,
                                 chonk_metal_buf_arg_t  x_lat,
                                 chonk_metal_buf_arg_t  pool_buf,
                                 chonk_metal_buf_arg_t  expert_byte_offsets,
                                 chonk_metal_buf_arg_t  grp_exp_id,
                                 chonk_metal_buf_arg_t  grp_start,
                                 chonk_metal_buf_arg_t  grp_count,
                                 chonk_metal_buf_arg_t  grp_pairs,
                                 chonk_metal_buf_arg_t  out_mid,
                                 uint32_t n_active, uint32_t k,
                                 uint32_t D_lat, uint32_t D_ff,
                                 float relu_clamp) {
    if (n_active == 0u) return true;
    chonk_args_moe_grp_t args = { k, D_lat, D_ff, relu_clamp };
    const chonk_metal_buf_arg_t bufs[8] = {
        x_lat, pool_buf, expert_byte_offsets, grp_exp_id,
        grp_start, grp_count, grp_pairs, out_mid
    };
    return dispatch(ops, K_MOE_MXFP4_UP_GEMM, cmd, bufs, 8, &args, sizeof(args),
                    (D_ff + 63u) / 64u, n_active);
}

bool chonk_ops_moe_mxfp4_up_gemm_m32(chonk_ops_ctx        *ops,
                                     chonk_metal_cmd       *cmd,
                                     chonk_metal_buf_arg_t  x_lat,
                                     chonk_metal_buf_arg_t  pool_buf,
                                     chonk_metal_buf_arg_t  expert_byte_offsets,
                                     chonk_metal_buf_arg_t  grp_exp_id,
                                     chonk_metal_buf_arg_t  grp_start,
                                     chonk_metal_buf_arg_t  grp_count,
                                     chonk_metal_buf_arg_t  grp_pairs,
                                     chonk_metal_buf_arg_t  out_mid,
                                     uint32_t n_active, uint32_t k,
                                     uint32_t D_lat, uint32_t D_ff,
                                     float relu_clamp) {
    if (n_active == 0u) return true;
    chonk_args_moe_grp_t args = { k, D_lat, D_ff, relu_clamp };
    const chonk_metal_buf_arg_t bufs[8] = {
        x_lat, pool_buf, expert_byte_offsets, grp_exp_id,
        grp_start, grp_count, grp_pairs, out_mid
    };
    return dispatch(ops, K_MOE_MXFP4_UP_GEMM_M32, cmd, bufs, 8, &args, sizeof(args),
                    (D_ff + 63u) / 64u, n_active);
}

bool chonk_ops_moe_mxfp4_up_gemm_m16(chonk_ops_ctx        *ops,
                                     chonk_metal_cmd       *cmd,
                                     chonk_metal_buf_arg_t  x_lat,
                                     chonk_metal_buf_arg_t  pool_buf,
                                     chonk_metal_buf_arg_t  expert_byte_offsets,
                                     chonk_metal_buf_arg_t  grp_exp_id,
                                     chonk_metal_buf_arg_t  grp_start,
                                     chonk_metal_buf_arg_t  grp_count,
                                     chonk_metal_buf_arg_t  grp_pairs,
                                     chonk_metal_buf_arg_t  out_mid,
                                     uint32_t n_active, uint32_t k,
                                     uint32_t D_lat, uint32_t D_ff,
                                     float relu_clamp) {
    if (n_active == 0u) return true;
    chonk_args_moe_grp_t args = { k, D_lat, D_ff, relu_clamp };
    const chonk_metal_buf_arg_t bufs[8] = {
        x_lat, pool_buf, expert_byte_offsets, grp_exp_id,
        grp_start, grp_count, grp_pairs, out_mid
    };
    return dispatch(ops, K_MOE_MXFP4_UP_GEMM_M16, cmd, bufs, 8, &args, sizeof(args),
                    (D_ff + 63u) / 64u, n_active);
}

bool chonk_ops_moe_mxfp4_down_gemm(chonk_ops_ctx        *ops,
                                   chonk_metal_cmd       *cmd,
                                   chonk_metal_buf_arg_t  mid,
                                   chonk_metal_buf_arg_t  pool_buf,
                                   chonk_metal_buf_arg_t  expert_byte_offsets,
                                   chonk_metal_buf_arg_t  grp_exp_id,
                                   chonk_metal_buf_arg_t  grp_start,
                                   chonk_metal_buf_arg_t  grp_count,
                                   chonk_metal_buf_arg_t  grp_pairs,
                                   chonk_metal_buf_arg_t  out_pair_lat,
                                   uint32_t n_active, uint32_t k,
                                   uint32_t D_lat, uint32_t D_ff,
                                   uint32_t up_bytes) {
    if (n_active == 0u) return true;
    float ub_bits;
    memcpy(&ub_bits, &up_bytes, sizeof(ub_bits));
    chonk_args_moe_grp_t args = { k, D_lat, D_ff, ub_bits };
    const chonk_metal_buf_arg_t bufs[8] = {
        mid, pool_buf, expert_byte_offsets, grp_exp_id,
        grp_start, grp_count, grp_pairs, out_pair_lat
    };
    return dispatch(ops, K_MOE_MXFP4_DOWN_GEMM, cmd, bufs, 8, &args, sizeof(args),
                    (D_lat + 127u) / 128u, n_active);
}

bool chonk_ops_moe_mxfp4_down_gemm_m32(chonk_ops_ctx        *ops,
                                       chonk_metal_cmd       *cmd,
                                       chonk_metal_buf_arg_t  mid,
                                       chonk_metal_buf_arg_t  pool_buf,
                                       chonk_metal_buf_arg_t  expert_byte_offsets,
                                       chonk_metal_buf_arg_t  grp_exp_id,
                                       chonk_metal_buf_arg_t  grp_start,
                                       chonk_metal_buf_arg_t  grp_count,
                                       chonk_metal_buf_arg_t  grp_pairs,
                                       chonk_metal_buf_arg_t  out_pair_lat,
                                       uint32_t n_active, uint32_t k,
                                       uint32_t D_lat, uint32_t D_ff,
                                       uint32_t up_bytes) {
    if (n_active == 0u) return true;
    float ub_bits;
    memcpy(&ub_bits, &up_bytes, sizeof(ub_bits));
    chonk_args_moe_grp_t args = { k, D_lat, D_ff, ub_bits };
    const chonk_metal_buf_arg_t bufs[8] = {
        mid, pool_buf, expert_byte_offsets, grp_exp_id,
        grp_start, grp_count, grp_pairs, out_pair_lat
    };
    return dispatch(ops, K_MOE_MXFP4_DOWN_GEMM_M32, cmd, bufs, 8, &args, sizeof(args),
                    (D_lat + 127u) / 128u, n_active);
}

bool chonk_ops_moe_mxfp4_down_gemm_m16(chonk_ops_ctx        *ops,
                                       chonk_metal_cmd       *cmd,
                                       chonk_metal_buf_arg_t  mid,
                                       chonk_metal_buf_arg_t  pool_buf,
                                       chonk_metal_buf_arg_t  expert_byte_offsets,
                                       chonk_metal_buf_arg_t  grp_exp_id,
                                       chonk_metal_buf_arg_t  grp_start,
                                       chonk_metal_buf_arg_t  grp_count,
                                       chonk_metal_buf_arg_t  grp_pairs,
                                       chonk_metal_buf_arg_t  out_pair_lat,
                                       uint32_t n_active, uint32_t k,
                                       uint32_t D_lat, uint32_t D_ff,
                                       uint32_t up_bytes) {
    if (n_active == 0u) return true;
    float ub_bits;
    memcpy(&ub_bits, &up_bytes, sizeof(ub_bits));
    chonk_args_moe_grp_t args = { k, D_lat, D_ff, ub_bits };
    const chonk_metal_buf_arg_t bufs[8] = {
        mid, pool_buf, expert_byte_offsets, grp_exp_id,
        grp_start, grp_count, grp_pairs, out_pair_lat
    };
    return dispatch(ops, K_MOE_MXFP4_DOWN_GEMM_M16, cmd, bufs, 8, &args, sizeof(args),
                    (D_lat + 127u) / 128u, n_active);
}

bool chonk_ops_moe_weighted_reduce(chonk_ops_ctx        *ops,
                                   chonk_metal_cmd       *cmd,
                                   chonk_metal_buf_arg_t  pair_lat,
                                   chonk_metal_buf_arg_t  topk_w,
                                   chonk_metal_buf_arg_t  out_lat,
                                   uint32_t T, uint32_t k, uint32_t D_lat) {
    chonk_args_moe_red_t args = { T, k, D_lat, 0 };
    const chonk_metal_buf_arg_t bufs[3] = { pair_lat, topk_w, out_lat };
    return dispatch(ops, K_MOE_WEIGHTED_RED, cmd, bufs, 3, &args, sizeof(args),
                    GRID_DIV(D_lat), T);
}

bool chonk_ops_moe_weighted_reduce_rmsnorm(chonk_ops_ctx        *ops,
                                           chonk_metal_cmd       *cmd,
                                           chonk_metal_buf_arg_t  pair_lat,
                                           chonk_metal_buf_arg_t  topk_w,
                                           chonk_metal_buf_arg_t  norm_w,
                                           chonk_metal_buf_arg_t  out_lat,
                                           uint32_t T, uint32_t k, uint32_t D_lat,
                                           float eps) {
    if (D_lat == 1024u && k <= 16u) {
        chonk_args_moe_red_norm_t args = { T, k, D_lat, eps };
        const chonk_metal_buf_arg_t bufs[4] = { pair_lat, topk_w, norm_w, out_lat };
        return dispatch(ops, K_MOE_WEIGHTED_RED_NORM, cmd, bufs, 4, &args,
                        sizeof(args), T, 1u);
    }
    if (!chonk_ops_moe_weighted_reduce(ops, cmd, pair_lat, topk_w, out_lat, T, k, D_lat))
        return false;
    chonk_metal_cmd_barrier(cmd);
    return chonk_ops_rmsnorm(ops, cmd, out_lat, norm_w, out_lat, T, D_lat, eps);
}

bool chonk_ops_kv_store_q8_paged(chonk_ops_ctx        *ops,
                                 chonk_metal_cmd       *cmd,
                                 chonk_metal_buf_arg_t  k,
                                 chonk_metal_buf_arg_t  v,
                                 chonk_metal_buf_arg_t  k_idx,
                                 chonk_metal_buf_arg_t  slab_ptrs,
                                 chonk_metal_buf_arg_t  page_table,
                                 uint64_t k_layer_off, uint64_t v_layer_off,
                                 uint64_t idx_layer_off,
                                 uint32_t pos0, uint32_t T,
                                 uint32_t D_kv, uint32_t D_idx) {
    chonk_args_kv_paged_t args = {
        k_layer_off, v_layer_off, idx_layer_off, pos0, T, D_kv, D_idx
    };
    const chonk_metal_buf_arg_t bufs[5] = { k, v, k_idx, slab_ptrs, page_table };
    const uint32_t total_blocks = (D_kv / 32u) * 2u + (D_idx / 32u);
    return dispatch(ops, K_KV_STORE_Q8_PAGED, cmd, bufs, 5, &args, sizeof(args),
                    GRID_DIV(total_blocks), T);
}

bool chonk_ops_lightning_indexer_paged(chonk_ops_ctx        *ops,
                                       chonk_metal_cmd       *cmd,
                                       chonk_metal_buf_arg_t  q_idx,
                                       chonk_metal_buf_arg_t  slab_ptrs,
                                       chonk_metal_buf_arg_t  page_table,
                                       chonk_metal_buf_arg_t  w_idx,
                                       chonk_metal_buf_arg_t  scores_scratch,
                                       chonk_metal_buf_arg_t  out_topk,
                                       uint64_t idx_layer_off,
                                       uint32_t pos0, uint32_t T, uint32_t n_kv,
                                       uint32_t H_idx, uint32_t D_idx,
                                       uint32_t topk) {
    chonk_args_idx_paged_t sargs = {
        idx_layer_off, pos0, T, n_kv, H_idx, D_idx, topk,
        1.0f / sqrtf((float)(H_idx * D_idx)), 0u
    };
    const chonk_metal_buf_arg_t sbufs[5] = {
        q_idx, slab_ptrs, page_table, w_idx, scores_scratch
    };
    if (T >= 16u && D_idx == 128u) {
        if (!dispatch(ops, K_INDEXER_SCORE_PAGED_GEMM, cmd, sbufs, 5, &sargs, sizeof(sargs),
                      (n_kv + 31u) / 32u, (T + 31u) / 32u)) {
            return false;
        }
    } else {
        if (!dispatch(ops, K_INDEXER_SCORE_PAGED, cmd, sbufs, 5, &sargs, sizeof(sargs),
                      (n_kv + 63u) / 64u, (T + 3u) / 4u)) {
            return false;
        }
    }
    chonk_metal_cmd_barrier(cmd);
    if (T <= CHONK_TOPK_PAR_MAX_T && n_kv > topk && n_kv >= 4096u) {
        return chonk_ops_indexer_topk_par(ops, cmd, scores_scratch, out_topk,
                                          NULL, pos0, T, n_kv, topk, 0u);
    }
    chonk_args_indexer_t targs = {
        pos0, T, n_kv, H_idx, D_idx, topk,
        1.0f / sqrtf((float)(H_idx * D_idx)), 0u
    };
    const chonk_metal_buf_arg_t tbufs[2] = { scores_scratch, out_topk };
    return dispatch(ops, K_INDEXER_TOPK, cmd, tbufs, 2, &targs, sizeof(targs), T, 1);
}

bool chonk_ops_mqa_attn_paged(chonk_ops_ctx        *ops,
                              chonk_metal_cmd       *cmd,
                              chonk_metal_buf_arg_t  q,
                              chonk_metal_buf_arg_t  slab_ptrs,
                              chonk_metal_buf_arg_t  page_table,
                              chonk_metal_buf_arg_t  topk_ids,
                              chonk_metal_buf_arg_t  out,
                              uint64_t k_layer_off, uint64_t v_layer_off,
                              uint32_t pos0, uint32_t T, uint32_t n_kv,
                              uint32_t H_q, uint32_t D_kv,
                              uint32_t topk, uint32_t use_topk) {
    chonk_args_mqa_paged_t args = {
        k_layer_off, v_layer_off, pos0, T, n_kv, H_q, D_kv, topk, use_topk,
        1.0f / sqrtf((float)D_kv)
    };
    const chonk_metal_buf_arg_t bufs[5] = { q, slab_ptrs, page_table, topk_ids, out };
    if (T >= 16u && D_kv == 256u && H_q == 16u) {
        return dispatch(ops, K_MQA_ATTN_PAGED_PREFILL_TC, cmd, bufs, 5, &args, sizeof(args),
                        1u, T);
    }
    if (T >= 16u && D_kv == 256u && (H_q & 7u) == 0u) {
        return dispatch(ops, K_MQA_ATTN_PAGED_PREFILL, cmd, bufs, 5, &args, sizeof(args),
                        H_q / 8u, T);
    }
    return dispatch(ops, K_MQA_ATTN_PAGED, cmd, bufs, 5, &args, sizeof(args),
                    H_q, T);
}

/* ------------------------------------------------------------------ */
/* Step 5 Wave 5A: Ragged Multi-Slot Batched Decode Kernels (B <= 8).  */
/* ------------------------------------------------------------------ */

bool chonk_ops_gdp_conv1d_silu_slots(chonk_ops_ctx        *ops,
                                     chonk_metal_cmd       *cmd,
                                     chonk_metal_buf_arg_t  q,
                                     chonk_metal_buf_arg_t  k,
                                     chonk_metal_buf_arg_t  v,
                                     chonk_metal_buf_arg_t  conv_base,
                                     chonk_metal_buf_arg_t  conv_w,
                                     chonk_metal_buf_arg_t  out_mixed,
                                     chonk_metal_buf_arg_t  slot_ids,
                                     uint32_t B, uint32_t H, uint32_t D,
                                     uint32_t V, uint32_t R,
                                     uint64_t slot_stride_floats) {
    chonk_args_gdp_slots_t args = { B, H, D, V, R, 0.0f, slot_stride_floats };
    const chonk_metal_buf_arg_t bufs[7] = {
        q, k, v, conv_base, conv_w, out_mixed, slot_ids
    };
    const uint32_t C = H * (D + R * (D + V));
    return dispatch(ops, K_GDP_CONV_SLOTS, cmd, bufs, 7, &args, sizeof(args),
                    GRID_DIV(C), B);
}

bool chonk_ops_gdp_step_slots(chonk_ops_ctx        *ops,
                              chonk_metal_cmd       *cmd,
                              chonk_metal_buf_arg_t  mixed,
                              chonk_metal_buf_arg_t  alpha_raw,
                              chonk_metal_buf_arg_t  beta_raw,
                              chonk_metal_buf_arg_t  gate_raw,
                              chonk_metal_buf_arg_t  ssm_a,
                              chonk_metal_buf_arg_t  ssm_dt_b,
                              chonk_metal_buf_arg_t  ssm_norm,
                              chonk_metal_buf_arg_t  state_base,
                              chonk_metal_buf_arg_t  out,
                              chonk_metal_buf_arg_t  slot_ids,
                              uint32_t B, uint32_t H, uint32_t D,
                              uint32_t V, uint32_t R, float rms_eps,
                              uint64_t slot_stride_floats) {
    chonk_args_gdp_slots_t args = { B, H, D, V, R, rms_eps, slot_stride_floats };
    const chonk_metal_buf_arg_t bufs[10] = {
        mixed, alpha_raw, beta_raw, gate_raw, ssm_a, ssm_dt_b, ssm_norm,
        state_base, out, slot_ids
    };
    if (!dispatch(ops, K_GDP_STEP_SLOTS, cmd, bufs, 10, &args, sizeof(args),
                  (V + 3u) / 4u, H * B))
        return false;
    chonk_metal_cmd_barrier(cmd);
    return chonk_ops_gdp_post_norm(ops, cmd, out, ssm_norm, B, H, D, V, R, rms_eps);
}

bool chonk_ops_gdp_conv1d_silu_ragged_snap(chonk_ops_ctx        *ops,
                                           chonk_metal_cmd       *cmd,
                                           chonk_metal_buf_arg_t  q,
                                           chonk_metal_buf_arg_t  k,
                                           chonk_metal_buf_arg_t  v,
                                           chonk_metal_buf_arg_t  conv_base,
                                           chonk_metal_buf_arg_t  conv_w,
                                           chonk_metal_buf_arg_t  out_mixed,
                                           chonk_metal_buf_arg_t  snaps,
                                           chonk_metal_buf_arg_t  slot_ids,
                                           chonk_metal_buf_arg_t  row_off,
                                           chonk_metal_buf_arg_t  row_cnt,
                                           chonk_metal_buf_arg_t  snap_off,
                                           uint32_t B, uint32_t H, uint32_t D,
                                           uint32_t V, uint32_t R,
                                           uint64_t slot_stride_floats) {
    chonk_args_gdp_slots_t args = { B, H, D, V, R, 0.0f, slot_stride_floats };
    const chonk_metal_buf_arg_t bufs[11] = {
        q, k, v, conv_base, conv_w, out_mixed, snaps,
        slot_ids, row_off, row_cnt, snap_off
    };
    const uint32_t C = H * (D + R * (D + V));
    return dispatch(ops, K_GDP_CONV_RAGGED_SNAP, cmd, bufs, 11, &args, sizeof(args),
                    GRID_DIV(C), B);
}

bool chonk_ops_gdp_step_ragged_snap(chonk_ops_ctx        *ops,
                                    chonk_metal_cmd       *cmd,
                                    chonk_metal_buf_arg_t  mixed,
                                    chonk_metal_buf_arg_t  alpha_raw,
                                    chonk_metal_buf_arg_t  beta_raw,
                                    chonk_metal_buf_arg_t  gate_raw,
                                    chonk_metal_buf_arg_t  ssm_a,
                                    chonk_metal_buf_arg_t  ssm_dt_b,
                                    chonk_metal_buf_arg_t  ssm_norm,
                                    chonk_metal_buf_arg_t  state_base,
                                    chonk_metal_buf_arg_t  out,
                                    chonk_metal_buf_arg_t  snaps,
                                    chonk_metal_buf_arg_t  slot_ids,
                                    chonk_metal_buf_arg_t  row_off,
                                    chonk_metal_buf_arg_t  row_cnt,
                                    chonk_metal_buf_arg_t  snap_off,
                                    uint32_t B, uint32_t T_total,
                                    uint32_t H, uint32_t D, uint32_t V,
                                    uint32_t R, float rms_eps,
                                    uint64_t slot_stride_floats) {
    chonk_args_gdp_slots_t args = { B, H, D, V, R, rms_eps, slot_stride_floats };
    const chonk_metal_buf_arg_t bufs[14] = {
        mixed, alpha_raw, beta_raw, gate_raw, ssm_a, ssm_dt_b, ssm_norm,
        state_base, out, snaps, slot_ids, row_off, row_cnt, snap_off
    };
    if (!dispatch(ops, K_GDP_STEP_RAGGED_SNAP, cmd, bufs, 14, &args, sizeof(args),
                  (V + 3u) / 4u, H * B))
        return false;
    chonk_metal_cmd_barrier(cmd);
    return chonk_ops_gdp_post_norm(ops, cmd, out, ssm_norm, T_total, H, D, V, R, rms_eps);
}

bool chonk_ops_kv_store_q8_slots(chonk_ops_ctx        *ops,
                                 chonk_metal_cmd       *cmd,
                                 chonk_metal_buf_arg_t  k,
                                 chonk_metal_buf_arg_t  v,
                                 chonk_metal_buf_arg_t  k_idx,
                                 chonk_metal_buf_arg_t  slab_ptrs,
                                 chonk_metal_buf_arg_t  page_tables,
                                 chonk_metal_buf_arg_t  slot_ids,
                                 chonk_metal_buf_arg_t  slot_pos,
                                 uint64_t k_layer_off, uint64_t v_layer_off,
                                 uint64_t idx_layer_off,
                                 uint32_t B, uint32_t max_pages,
                                 uint32_t D_kv, uint32_t D_idx) {
    chonk_args_kv_slots_t args = {
        k_layer_off, v_layer_off, idx_layer_off, B, max_pages, D_kv, D_idx
    };
    const chonk_metal_buf_arg_t bufs[7] = {
        k, v, k_idx, slab_ptrs, page_tables, slot_ids, slot_pos
    };
    const uint32_t total_blocks = (D_kv / 32u) * 2u + (D_idx / 32u);
    return dispatch(ops, K_KV_STORE_Q8_SLOTS, cmd, bufs, 7, &args, sizeof(args),
                    GRID_DIV(total_blocks), B);
}

bool chonk_ops_lightning_indexer_slots(chonk_ops_ctx        *ops,
                                       chonk_metal_cmd       *cmd,
                                       chonk_metal_buf_arg_t  q_idx,
                                       chonk_metal_buf_arg_t  slab_ptrs,
                                       chonk_metal_buf_arg_t  page_tables,
                                       chonk_metal_buf_arg_t  slot_ids,
                                       chonk_metal_buf_arg_t  slot_pos,
                                       chonk_metal_buf_arg_t  w_idx,
                                       chonk_metal_buf_arg_t  scores_scratch,
                                       chonk_metal_buf_arg_t  out_topk,
                                       uint64_t idx_layer_off,
                                       uint32_t B, uint32_t max_pages,
                                       uint32_t max_n_kv,
                                       uint32_t H_idx, uint32_t D_idx,
                                       uint32_t topk) {
    chonk_args_idx_slots_t sargs = {
        idx_layer_off, B, max_pages, max_n_kv, H_idx, D_idx, topk,
        1.0f / sqrtf((float)(H_idx * D_idx)), 0u
    };
    const chonk_metal_buf_arg_t sbufs[7] = {
        q_idx, slab_ptrs, page_tables, slot_ids, slot_pos, w_idx, scores_scratch
    };
    if (!dispatch(ops, K_INDEXER_SCORE_SLOTS, cmd, sbufs, 7, &sargs, sizeof(sargs),
                  (max_n_kv + 63u) / 64u, B)) {
        return false;
    }
    chonk_metal_cmd_barrier(cmd);
    return chonk_ops_indexer_topk_par(ops, cmd, scores_scratch, out_topk,
                                      &slot_pos, 0u, B, max_n_kv, topk, 0u);
}

bool chonk_ops_mqa_attn_slots(chonk_ops_ctx        *ops,
                              chonk_metal_cmd       *cmd,
                              chonk_metal_buf_arg_t  q,
                              chonk_metal_buf_arg_t  slab_ptrs,
                              chonk_metal_buf_arg_t  page_tables,
                              chonk_metal_buf_arg_t  slot_ids,
                              chonk_metal_buf_arg_t  slot_pos,
                              chonk_metal_buf_arg_t  topk_ids,
                              chonk_metal_buf_arg_t  out,
                              uint64_t k_layer_off, uint64_t v_layer_off,
                              uint32_t B, uint32_t max_pages,
                              uint32_t H_q, uint32_t D_kv, uint32_t topk) {
    chonk_args_mqa_slots_t args = {
        k_layer_off, v_layer_off, B, max_pages, H_q, D_kv, topk, 0u,
        1.0f / sqrtf((float)D_kv), 0u
    };
    const chonk_metal_buf_arg_t bufs[7] = {
        q, slab_ptrs, page_tables, slot_ids, slot_pos, topk_ids, out
    };
    return dispatch(ops, K_MQA_ATTN_SLOTS, cmd, bufs, 7, &args, sizeof(args),
                    H_q, B);
}

bool chonk_ops_logits_stats(chonk_ops_ctx        *ops,
                            chonk_metal_cmd       *cmd,
                            chonk_metal_buf_arg_t  logits,
                            chonk_metal_buf_arg_t  partials_scratch,
                            chonk_metal_buf_arg_t  out_stats,
                            uint32_t R, uint32_t V) {
    if (!ops || !cmd || R == 0 || V == 0) return false;
    chonk_args_logits_stats_t args = { R, V, CHONK_LOGIT_STATS_P, 0u };
    const chonk_metal_buf_arg_t b1[2] = { logits, partials_scratch };
    if (!chonk_metal_cmd_dispatch(cmd, ops->kern[K_LOGITS_STATS_P1], b1, 2,
                                  &args, sizeof(args),
                                  CHONK_LOGIT_STATS_P, R, 1u, 256u, 1u, 1u)) {
        return false;
    }
    chonk_metal_cmd_barrier(cmd);
    const chonk_metal_buf_arg_t b2[2] = { partials_scratch, out_stats };
    return chonk_metal_cmd_dispatch(cmd, ops->kern[K_LOGITS_STATS_P2], b2, 2,
                                    &args, sizeof(args),
                                    1u, R, 1u, 32u, 1u, 1u);
}

bool chonk_ops_moe_pack_indirect(chonk_ops_ctx        *ops,
                                 chonk_metal_cmd       *cmd,
                                 chonk_metal_buf_arg_t  topk_ids,
                                 chonk_metal_buf_arg_t  desk_offs_layer,
                                 chonk_metal_buf_arg_t  meta,
                                 chonk_metal_buf_arg_t  ind_args,
                                 chonk_metal_buf_arg_t  grp_exp,
                                 chonk_metal_buf_arg_t  grp_start,
                                 chonk_metal_buf_arg_t  grp_count,
                                 chonk_metal_buf_arg_t  grp_pairs,
                                 chonk_metal_buf_arg_t  all_topk_ids,
                                 uint32_t               layer,
                                 uint32_t               T,
                                 uint32_t               k,
                                 uint32_t               n_exp,
                                 uint32_t               up_ind_idx,
                                 uint32_t               dn_ind_idx,
                                 uint32_t               zero_from_idx) {
    if (!ops || !cmd || T == 0 || k == 0) return false;
    chonk_args_moe_pack_ind_t args = {
        layer, T, k, n_exp, up_ind_idx, dn_ind_idx, zero_from_idx, 0u
    };
    const chonk_metal_buf_arg_t bufs[9] = {
        topk_ids, desk_offs_layer, meta, ind_args,
        grp_exp, grp_start, grp_count, grp_pairs, all_topk_ids
    };
    return chonk_metal_cmd_dispatch(cmd, ops->kern[K_MOE_PACK_IND], bufs, 9,
                                    &args, sizeof(args),
                                    1u, 1u, 1u, 32u, 1u, 1u);
}