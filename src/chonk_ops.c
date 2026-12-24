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
    K_HC_WRITE_MIX,
    K_LINEAR_Q8_0,
    K_LINEAR_Q8_0_GEMM,
    K_LINEAR_F32,
    K_RELU_SQR_CLAMP,
    K_ADD,
    K_CONCAT2,
    K_MOE_ROUTE,
    K_MOE_MXFP4_UP,
    K_MOE_MXFP4_DOWN_ACC,
    K_GDP_CONV,
    K_GDP_STEP,
    K_KV_STORE_Q8,
    K_INDEXER_SCORE,
    K_INDEXER_TOPK,
    K_MQA_ATTN,
    K_COUNT
};

static const char *const k_names[K_COUNT] = {
    "chonk_ops_embed_q8_0",
    "chonk_ops_rmsnorm",
    "chonk_ops_layernorm",
    "chonk_ops_hc_init",
    "chonk_ops_hc_read_rmsnorm",
    "chonk_ops_hc_write_mix",
    "chonk_ops_linear_q8_0",
    "chonk_ops_linear_q8_0_gemm",
    "chonk_ops_linear_f32",
    "chonk_ops_relu_sqr_clamp",
    "chonk_ops_add",
    "chonk_ops_concat2",
    "chonk_ops_moe_route",
    "chonk_ops_moe_mxfp4_up",
    "chonk_ops_moe_mxfp4_down_acc",
    "chonk_ops_gdp_conv1d_silu",
    "chonk_ops_gdp_step",
    "chonk_ops_kv_store_q8",
    "chonk_ops_indexer_score",
    "chonk_ops_indexer_topk",
    "chonk_ops_mqa_attn",
};

struct chonk_ops_ctx {
    chonk_metal_lib    *lib;
    chonk_metal_kernel *kern[K_COUNT];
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
    return ops;
}

void chonk_ops_free(chonk_ops_ctx *ops) {
    if (!ops) return;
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

bool chonk_ops_hc_write_mix(chonk_ops_ctx       *ops,
                            chonk_metal_cmd      *cmd,
                            chonk_metal_buf_arg_t streams,
                            chonk_metal_buf_arg_t mix,
                            chonk_metal_buf_arg_t w_write,
                            chonk_metal_buf_arg_t upd,
                            uint32_t T, uint32_t D) {
    chonk_args_td_t args = { T, D, 0, 0 };
    const chonk_metal_buf_arg_t bufs[4] = { streams, mix, w_write, upd };
    return dispatch(ops, K_HC_WRITE_MIX, cmd, bufs, 4, &args, sizeof(args),
                    GRID_DIV((uint32_t)T * D), 1);
}

bool chonk_ops_linear_q8_0(chonk_ops_ctx       *ops,
                           chonk_metal_cmd      *cmd,
                           chonk_metal_buf_arg_t x,
                           chonk_metal_buf_arg_t w_q8,
                           chonk_metal_buf_arg_t y,
                           uint32_t T, uint32_t N, uint32_t K) {
    chonk_args_linear_t args = { T, N, K, 0 };
    const chonk_metal_buf_arg_t bufs[3] = { x, w_q8, y };
    if (T > 16u) {
        return dispatch(ops, K_LINEAR_Q8_0_GEMM, cmd, bufs, 3, &args,
                        sizeof(args), (N + 63u) / 64u, (T + 31u) / 32u);
    }
    return dispatch(ops, K_LINEAR_Q8_0, cmd, bufs, 3, &args, sizeof(args),
                    (N + 3u) / 4u, T);
}

bool chonk_ops_linear_f32(chonk_ops_ctx       *ops,
                          chonk_metal_cmd      *cmd,
                          chonk_metal_buf_arg_t x,
                          chonk_metal_buf_arg_t w_f32,
                          chonk_metal_buf_arg_t y,
                          uint32_t T, uint32_t N, uint32_t K) {
    chonk_args_linear_t args = { T, N, K, 0 };
    const chonk_metal_buf_arg_t bufs[3] = { x, w_f32, y };
    return dispatch(ops, K_LINEAR_F32, cmd, bufs, 3, &args, sizeof(args),
                    (N + 3u) / 4u, T);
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
                    (D_ff + 3u) / 4u, T * k);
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
                    sizeof(args), (D_lat + 3u) / 4u, T);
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
    return dispatch(ops, K_GDP_STEP, cmd, bufs, 9, &args, sizeof(args), H, 1);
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
    return dispatch(ops, K_MQA_ATTN, cmd, bufs, 5, &args, sizeof(args), H_q, T);
}