/*
 * chonk_ops.h — chonky-girl Step 2 Chunk 1: basic NemoChonk kernels (Part 1).
 *
 * chonk_ops_init() compiles shaders/chonk_ops.metal at RUNTIME (Metal 4
 * language version, via chonk_metal_lib_open) and caches one PSO per kernel.
 * Every chonk_ops_* function encodes exactly one dispatch into the caller's
 * command buffer; cross-dispatch ordering (barriers) is the caller's job.
 *
 * All buffer arguments are chonk_metal_buf_arg_t so callers can pass byte
 * offsets into shared weight/scratch buffers. All arg structs are 16 bytes,
 * lock-step with the MSL mirrors in shaders/chonk_ops.metal.
 *
 * Pure C11 API; the Metal runtime lives in src/chonk_metal.m.
 */

#ifndef CHONK_OPS_H
#define CHONK_OPS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "chonk_metal.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ------------------------------------------------------------------ */
/* Host/MSL argument structs (mirror shaders/chonk_ops.metal).        */
/* ------------------------------------------------------------------ */

/* (T, D): embed_q8_0, hc_init, hc_write_mix, concat2. */
typedef struct chonk_args_td {
    uint32_t T;
    uint32_t D;
    uint32_t _pad0;
    uint32_t _pad1;
} chonk_args_td_t;

_Static_assert(sizeof(chonk_args_td_t) == 16,
               "chonk_args_td_t must be 16 bytes (host/MSL layout lock)");

/* (T, D, eps): rmsnorm, layernorm, hc_read_rmsnorm. */
typedef struct chonk_args_norm {
    uint32_t T;
    uint32_t D;
    float    eps;
    uint32_t _pad;
} chonk_args_norm_t;

_Static_assert(sizeof(chonk_args_norm_t) == 16,
               "chonk_args_norm_t must be 16 bytes (host/MSL layout lock)");

/* (T, N, K): linear_q8_0, linear_f32. */
typedef struct chonk_args_linear {
    uint32_t T;
    uint32_t N;
    uint32_t K;
    float    relu_clamp; /* 0.0f = none; >0 = fused relu_sqr_clamp(y, limit) */
} chonk_args_linear_t;

_Static_assert(sizeof(chonk_args_linear_t) == 16,
               "chonk_args_linear_t must be 16 bytes (host/MSL layout lock)");

/* (n, limit): relu_sqr_clamp. */
typedef struct chonk_args_act {
    uint32_t n;
    uint32_t _pad0;
    float    limit;
    uint32_t _pad1;
} chonk_args_act_t;

_Static_assert(sizeof(chonk_args_act_t) == 16,
               "chonk_args_act_t must be 16 bytes (host/MSL layout lock)");

/* (n): add. */
typedef struct chonk_args_n {
    uint32_t n;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
} chonk_args_n_t;

_Static_assert(sizeof(chonk_args_n_t) == 16,
               "chonk_args_n_t must be 16 bytes (host/MSL layout lock)");

/* ------------------------------------------------------------------ */
/* Opaque context + lifecycle.                                        */
/* ------------------------------------------------------------------ */

typedef struct chonk_ops_ctx chonk_ops_ctx;

#ifndef CHONK_OPS_SHADER
#define CHONK_OPS_SHADER "shaders/chonk_ops.metal"
#endif

/* Compiles the shader (CHONK_OPS_SHADER overridable) + builds every PSO.
 * Returns NULL (leaking nothing) on any failure. */
chonk_ops_ctx *chonk_ops_init(chonk_metal_ctx *ctx);

/* Closes all PSOs + the library, then frees the ctx. NULL-safe. */
void chonk_ops_free(chonk_ops_ctx *ops);

/* ------------------------------------------------------------------ */
/* Kernels. All return false on NULL ops/cmd or dispatch failure.     */
/* ------------------------------------------------------------------ */

/* out[t, :] = dequant(tok_embd_q8 row tok_ids[t]); rows are Q8_0 blocks,
 * D floats each. tok_ids is int32[T]. */
bool chonk_ops_embed_q8_0(chonk_ops_ctx        *ops,
                          chonk_metal_cmd       *cmd,
                          chonk_metal_buf_arg_t  tok_ids,
                          chonk_metal_buf_arg_t  tok_embd_q8,
                          chonk_metal_buf_arg_t  out,
                          uint32_t               T,
                          uint32_t               D);

/* out[t, :] = x[t, :] * rsqrt(mean(x[t, :]^2) + eps) * w[:] */
bool chonk_ops_rmsnorm(chonk_ops_ctx        *ops,
                       chonk_metal_cmd       *cmd,
                       chonk_metal_buf_arg_t  x,
                       chonk_metal_buf_arg_t  w,
                       chonk_metal_buf_arg_t  out,
                       uint32_t               T,
                       uint32_t               D,
                       float                  eps);

/* out[t, :] = (x[t, :] - mean) * rsqrt(var + eps) * w[:] + b[:]
 * (bias variant for the indexer q_norm / k_norm). */
bool chonk_ops_layernorm(chonk_ops_ctx        *ops,
                         chonk_metal_cmd       *cmd,
                         chonk_metal_buf_arg_t  x,
                         chonk_metal_buf_arg_t  w,
                         chonk_metal_buf_arg_t  b,
                         chonk_metal_buf_arg_t  out,
                         uint32_t               T,
                         uint32_t               D,
                         float                  eps);

/* streams[t, s, d] = x[t, d] for s = 0..2 (streams is [T, 3, D]). */
bool chonk_ops_hc_init(chonk_ops_ctx        *ops,
                       chonk_metal_cmd       *cmd,
                       chonk_metal_buf_arg_t  x,
                       chonk_metal_buf_arg_t  streams,
                       uint32_t               T,
                       uint32_t               D);

/* sum[t, d] = sum_s w_read[s] * streams[t, s, d] (w_read is [3]);
 * out[t, :] = RMSNorm(sum[t, :]) * norm_w[:] */
bool chonk_ops_hc_read_rmsnorm(chonk_ops_ctx        *ops,
                               chonk_metal_cmd       *cmd,
                               chonk_metal_buf_arg_t  streams,
                               chonk_metal_buf_arg_t  w_read,
                               chonk_metal_buf_arg_t  norm_w,
                               chonk_metal_buf_arg_t  out,
                               uint32_t               T,
                               uint32_t               D,
                               float                  eps);

/* Dual-output single-read HC read + RMSNorm: reads streams [T, 3, D] ONCE
 * and emits both out0 (attn_norm) and out1 (ffn_pre_exp_norm) on MoE layers. */
bool chonk_ops_hc_read_rmsnorm_dual(chonk_ops_ctx        *ops,
                                    chonk_metal_cmd       *cmd,
                                    chonk_metal_buf_arg_t  streams,
                                    chonk_metal_buf_arg_t  w_read0,
                                    chonk_metal_buf_arg_t  norm_w0,
                                    chonk_metal_buf_arg_t  out0,
                                    chonk_metal_buf_arg_t  w_read1,
                                    chonk_metal_buf_arg_t  norm_w1,
                                    chonk_metal_buf_arg_t  out1,
                                    uint32_t               T,
                                    uint32_t               D,
                                    float                  eps);

/* In-place per (t, d) over streams [T, 3, D]:
 *   new[i] = sum_j mix[i*3+j] * s[j] + w_write[i] * upd[t, d]
 * (mix is [3, 3] row-major, w_write is [3], upd is [T, D]). All three old
 * stream values are read before any is written, so the update is race-free. */
bool chonk_ops_hc_write_mix(chonk_ops_ctx        *ops,
                            chonk_metal_cmd       *cmd,
                            chonk_metal_buf_arg_t  streams,
                            chonk_metal_buf_arg_t  mix,
                            chonk_metal_buf_arg_t  w_write,
                            chonk_metal_buf_arg_t  upd,
                            uint32_t               T,
                            uint32_t               D);

/* Fused upd = a + b + hc_write_mix into streams [T, 3, D]. */
bool chonk_ops_add_hc_write_mix(chonk_ops_ctx        *ops,
                                chonk_metal_cmd       *cmd,
                                chonk_metal_buf_arg_t  streams,
                                chonk_metal_buf_arg_t  mix,
                                chonk_metal_buf_arg_t  w_write,
                                chonk_metal_buf_arg_t  a,
                                chonk_metal_buf_arg_t  b,
                                uint32_t               T,
                                uint32_t               D);

/* y[t, n] = dot(x[t, :], dequant(w_q8 row n)); each row is (K / 32)
 * consecutive 34-byte Q8_0 blocks. */
bool chonk_ops_linear_q8_0(chonk_ops_ctx        *ops,
                           chonk_metal_cmd       *cmd,
                           chonk_metal_buf_arg_t  x,
                           chonk_metal_buf_arg_t  w_q8,
                           chonk_metal_buf_arg_t  y,
                           uint32_t               T,
                           uint32_t               N,
                           uint32_t               K);

/* Same as linear_q8_0 with fused relu_sqr_clamp(y, relu_clamp) when > 0. */
bool chonk_ops_linear_q8_0_act(chonk_ops_ctx        *ops,
                               chonk_metal_cmd       *cmd,
                               chonk_metal_buf_arg_t  x,
                               chonk_metal_buf_arg_t  w_q8,
                               chonk_metal_buf_arg_t  y,
                               uint32_t               T,
                               uint32_t               N,
                               uint32_t               K,
                               float                  relu_clamp);

/* y[t, n] = dot(x[t, :], w_f32[n, :]); w_f32 is [N, K] row-major fp32. */
bool chonk_ops_linear_f32(chonk_ops_ctx        *ops,
                          chonk_metal_cmd       *cmd,
                          chonk_metal_buf_arg_t  x,
                          chonk_metal_buf_arg_t  w_f32,
                          chonk_metal_buf_arg_t  y,
                          uint32_t               T,
                          uint32_t               N,
                          uint32_t               K);

/* out[i] = r * r with r = max(0.0f, limit * tanh(x[i] / limit)) */
bool chonk_ops_relu_sqr_clamp(chonk_ops_ctx        *ops,
                              chonk_metal_cmd       *cmd,
                              chonk_metal_buf_arg_t  x,
                              chonk_metal_buf_arg_t  out,
                              uint32_t               n,
                              float                  limit);

/* out[i] = a[i] + b[i] */
bool chonk_ops_add(chonk_ops_ctx        *ops,
                   chonk_metal_cmd       *cmd,
                   chonk_metal_buf_arg_t  a,
                   chonk_metal_buf_arg_t  b,
                   chonk_metal_buf_arg_t  out,
                   uint32_t               n);

/* out[t, 0:D] = a[t, :], out[t, D:2D] = b[t, :] (a/b are [T, D], out [T, 2D]) */
bool chonk_ops_concat2(chonk_ops_ctx        *ops,
                       chonk_metal_cmd       *cmd,
                       chonk_metal_buf_arg_t  a,
                       chonk_metal_buf_arg_t  b,
                       chonk_metal_buf_arg_t  out,
                       uint32_t               T,
                       uint32_t               D);

/* ------------------------------------------------------------------ */
/* Step 2 Chunk 2A: MoE router + MXFP4 routed-expert kernels.         */
/* ------------------------------------------------------------------ */

/* (n_expert, k, w_scale): moe_route. */
typedef struct chonk_args_moe_route {
    uint32_t n_expert;
    uint32_t k;
    float    w_scale;
    uint32_t _pad;
} chonk_args_moe_route_t;

_Static_assert(sizeof(chonk_args_moe_route_t) == 16,
               "chonk_args_moe_route_t must be 16 bytes (host/MSL layout lock)");

/* (k, D_lat, D_ff, relu_clamp): moe_mxfp4_up. */
typedef struct chonk_args_moe_up {
    uint32_t k;
    uint32_t D_lat;
    uint32_t D_ff;
    float    relu_clamp;
} chonk_args_moe_up_t;

_Static_assert(sizeof(chonk_args_moe_up_t) == 16,
               "chonk_args_moe_up_t must be 16 bytes (host/MSL layout lock)");

/* (k, D_lat, D_ff, up_bytes): moe_mxfp4_down_acc. up_bytes is the byte size
 * of an expert's up matrix within its (up, down) pool bundle (uint32; e.g.
 * 1,671,168 B for NemoChonk's 4096x768 MXFP4 up). */
typedef struct chonk_args_moe_down {
    uint32_t k;
    uint32_t D_lat;
    uint32_t D_ff;
    uint32_t up_bytes;
} chonk_args_moe_down_t;

_Static_assert(sizeof(chonk_args_moe_down_t) == 16,
               "chonk_args_moe_down_t must be 16 bytes (host/MSL layout lock)");

/* Exact deterministic top-k routing per token:
 *   p[e] = 1/(1+exp(-logits[e])); sel[e] = p[e] + exp_probs_b[e].
 * top-k over sel (ties: lowest e wins) -> out_ids[t, 0:k] (int32);
 * out_w[t, j] = (p[ids[j]] / max(sum_j p[ids[j]], 6.103515625e-5f)) * w_scale.
 * logits is [T, n_expert] fp32; exp_probs_b is [n_expert] fp32; out_w [T, k]. */
bool chonk_ops_moe_route(chonk_ops_ctx        *ops,
                         chonk_metal_cmd       *cmd,
                         chonk_metal_buf_arg_t  logits,
                         chonk_metal_buf_arg_t  exp_probs_b,
                         chonk_metal_buf_arg_t  out_ids,
                         chonk_metal_buf_arg_t  out_w,
                         uint32_t               T,
                         uint32_t               n_expert,
                         uint32_t               k,
                         float                  w_scale);

/* mid[t, j, f] = relu_sqr_clamp(dot(x_lat[t], dequant_mxfp4(W_up[id][f])),
 * relu_clamp), id = topk_ids[t, j]. pool_buf holds every expert's
 * (up, down) bundle; expert_byte_offsets[e] is expert e's uint64 byte offset
 * in pool_buf (up starts at offset 0). W_up[id] is [D_ff, D_lat] row-major
 * MXFP4 (17-byte blocks). x_lat [T, D_lat] fp32; out_mid [T, k, D_ff] fp32. */
bool chonk_ops_moe_mxfp4_up(chonk_ops_ctx        *ops,
                            chonk_metal_cmd       *cmd,
                            chonk_metal_buf_arg_t  x_lat,
                            chonk_metal_buf_arg_t  pool_buf,
                            chonk_metal_buf_arg_t  expert_byte_offsets,
                            chonk_metal_buf_arg_t  topk_ids,
                            chonk_metal_buf_arg_t  out_mid,
                            uint32_t               T,
                            uint32_t               k,
                            uint32_t               D_lat,
                            uint32_t               D_ff,
                            float                  relu_clamp);

/* out_lat[t, d] = sum_{j=0..k-1} topk_w[t, j] *
 * dot(mid[t, j], dequant_mxfp4(W_down[id][d])), summed in FIXED j order.
 * down starts at expert_byte_offsets[id] + up_bytes; W_down[id] is
 * [D_lat, D_ff] row-major MXFP4. mid [T, k, D_ff]; topk_ids/topk_w [T, k];
 * out_lat [T, D_lat] fp32. */
bool chonk_ops_moe_mxfp4_down_acc(chonk_ops_ctx        *ops,
                                  chonk_metal_cmd       *cmd,
                                  chonk_metal_buf_arg_t  mid,
                                  chonk_metal_buf_arg_t  pool_buf,
                                  chonk_metal_buf_arg_t  expert_byte_offsets,
                                  chonk_metal_buf_arg_t  topk_ids,
                                  chonk_metal_buf_arg_t  topk_w,
                                  chonk_metal_buf_arg_t  out_lat,
                                  uint32_t               T,
                                  uint32_t               k,
                                  uint32_t               D_lat,
                                  uint32_t               D_ff,
                                  uint32_t               up_bytes);

/* ------------------------------------------------------------------ */
/* Step 2 Chunk 2B: Gated DeltaProduct (GDP) kernels.                  */
/* ------------------------------------------------------------------ */

/* (T, H, D, V, R, rms_eps) — shared by both GDP kernels (rms_eps is used by
 * gdp_step only; conv1d_silu ignores it). 24 bytes, all 4-byte fields. */
typedef struct chonk_args_gdp {
    uint32_t T;
    uint32_t H;
    uint32_t D;
    uint32_t V;
    uint32_t R;
    float    rms_eps;
} chonk_args_gdp_t;

_Static_assert(sizeof(chonk_args_gdp_t) == 24,
               "chonk_args_gdp_t must be 24 bytes (host/MSL layout lock)");

/* Chunk-wise parallel Metal 4 Tensor Core GDP (BC=32, M=64, D=128, V=96, R=2).
 * 32 bytes, all 4-byte fields. */
typedef struct chonk_args_gdp_chunk {
    uint32_t T;
    uint32_t H;
    uint32_t D;
    uint32_t V;
    uint32_t R;
    uint32_t t_base;
    uint32_t n_chunks;
    uint32_t is_last_sb;
} chonk_args_gdp_chunk_t;

_Static_assert(sizeof(chonk_args_gdp_chunk_t) == 32,
               "chonk_args_gdp_chunk_t must be 32 bytes (host/MSL layout lock)");

/* Causal depthwise conv1d (k=4) + silu over the per-token concatenation
 * [q[t, H*D] | k[t, H*D*R] | v[t, H*V*R]] => out_mixed[t, C], where
 * C = H*(D + R*(D+V)). conv_w is [C, 4] (index 0=oldest .. 3=current);
 * conv_state is [3, C] holding each channel's last 3 raw inputs, updated
 * IN PLACE (row 0 = oldest). q/k/v are [T, H*D], [T, H*D*R], [T, H*V*R].
 * One thread per channel steps t sequentially. Requires conv_state
 * pre-zeroed by the caller for the first step of a sequence. */
bool chonk_ops_gdp_conv1d_silu(chonk_ops_ctx        *ops,
                               chonk_metal_cmd       *cmd,
                               chonk_metal_buf_arg_t  q,
                               chonk_metal_buf_arg_t  k,
                               chonk_metal_buf_arg_t  v,
                               chonk_metal_buf_arg_t  conv_state,
                               chonk_metal_buf_arg_t  conv_w,
                               chonk_metal_buf_arg_t  out_mixed,
                               uint32_t               T,
                               uint32_t               H,
                               uint32_t               D,
                               uint32_t               V,
                               uint32_t               R);

/* Same as gdp_conv1d_silu, plus writes post-step conv_state after t=0..T-2
 * into snaps[t, 3, C] for zero-replay MTP verification rollback. */
bool chonk_ops_gdp_conv1d_silu_snap(chonk_ops_ctx        *ops,
                                    chonk_metal_cmd       *cmd,
                                    chonk_metal_buf_arg_t  q,
                                    chonk_metal_buf_arg_t  k,
                                    chonk_metal_buf_arg_t  v,
                                    chonk_metal_buf_arg_t  conv_state,
                                    chonk_metal_buf_arg_t  conv_w,
                                    chonk_metal_buf_arg_t  out_mixed,
                                    chonk_metal_buf_arg_t  snaps,
                                    uint32_t               T,
                                    uint32_t               H,
                                    uint32_t               D,
                                    uint32_t               V,
                                    uint32_t               R);

/* One threadgroup per head h, stepping t = 0..T-1 over FP32 state
 * [H, V, D] (updated in place). Per token: q = L2_norm(mixed[t, h*D..],
 * 1e-6); g = softplus(alpha_raw[t,h] + ssm_dt_b[h]) * ssm_a[h]; for each
 * Householder step r: k = L2_norm(mixed[t, H*D+(r*H+h)*D..], 1e-6),
 * v = mixed[t, H*D*(1+R)+(r*H+h)*V..], beta = sigmoid(beta_raw[t, r*H+h]),
 * decay S *= exp(g) at r==0, delta-rule update S += (v - S k) beta k, and
 * y = (S q)/sqrt(D) at r==R-1. Then y *= silu(gate_raw[t, h*V+j]), per-head
 * RMSNorm (rms_eps) * ssm_norm[h*V+j] => out[t, h*V+j]. mixed is [T, C];
 * alpha_raw/beta_raw/gate_raw are [T, H], [T, R*H], [T, H*V]; ssm_a/ssm_dt_b
 * are [H]; ssm_norm is [H*V]. Requires V <= 128 (one row per thread). */
bool chonk_ops_gdp_step(chonk_ops_ctx        *ops,
                        chonk_metal_cmd       *cmd,
                        chonk_metal_buf_arg_t  mixed,
                        chonk_metal_buf_arg_t  alpha_raw,
                        chonk_metal_buf_arg_t  beta_raw,
                        chonk_metal_buf_arg_t  gate_raw,
                        chonk_metal_buf_arg_t  ssm_a,
                        chonk_metal_buf_arg_t  ssm_dt_b,
                        chonk_metal_buf_arg_t  ssm_norm,
                        chonk_metal_buf_arg_t  state,
                        chonk_metal_buf_arg_t  out,
                        uint32_t               T,
                        uint32_t               H,
                        uint32_t               D,
                        uint32_t               V,
                        uint32_t               R,
                        float                  rms_eps);

/* Same as gdp_step, plus writes post-step state S after t=0..T-2 into
 * snaps[t, H, V, D] for zero-replay MTP verification rollback. */
bool chonk_ops_gdp_step_snap(chonk_ops_ctx        *ops,
                             chonk_metal_cmd       *cmd,
                             chonk_metal_buf_arg_t  mixed,
                             chonk_metal_buf_arg_t  alpha_raw,
                             chonk_metal_buf_arg_t  beta_raw,
                             chonk_metal_buf_arg_t  gate_raw,
                             chonk_metal_buf_arg_t  ssm_a,
                             chonk_metal_buf_arg_t  ssm_dt_b,
                             chonk_metal_buf_arg_t  ssm_norm,
                             chonk_metal_buf_arg_t  state,
                             chonk_metal_buf_arg_t  out,
                             chonk_metal_buf_arg_t  snaps,
                             uint32_t               T,
                             uint32_t               H,
                             uint32_t               D,
                             uint32_t               V,
                             uint32_t               R,
                             float                  rms_eps);

/* Workspace bytes per BC=16 chunk per head for fused chunk-wise TC GDP
 * (D=128, V=64, R=3, M=48):
 * W(48x128 f16) + U(48x64 f16) + Ks(48x128 f16) + Qn(16x128 f16) +
 * M(16x48 f16) + Ge(1 f32) = 36,356 bytes. */
#define CHONK_GDP_CHUNK_BYTES_PER_HEAD 36356u

/* Stage 1 of fused chunk-wise Metal 4 TC GDP (D=128, V=96, R=2, BC=32, M=64):
 * Fuses causal conv1d+silu (reading conv_state read-only) + L2-norm + 4x16
 * block triangular inversion + WY representation (W, U, Ks, Qn, M, Ge) into
 * caller-supplied `workspace` (reuses `mixed_buf` at zero extra RAM!). */
bool chonk_ops_gdp_chunk_s1(chonk_ops_ctx        *ops,
                            chonk_metal_cmd       *cmd,
                            chonk_metal_buf_arg_t  q,
                            chonk_metal_buf_arg_t  k,
                            chonk_metal_buf_arg_t  v,
                            chonk_metal_buf_arg_t  conv_state,
                            chonk_metal_buf_arg_t  conv_w,
                            chonk_metal_buf_arg_t  alpha_raw,
                            chonk_metal_buf_arg_t  beta_raw,
                            chonk_metal_buf_arg_t  ssm_a,
                            chonk_metal_buf_arg_t  ssm_dt_b,
                            chonk_metal_buf_arg_t  workspace,
                            uint32_t               T,
                            uint32_t               H,
                            uint32_t               D,
                            uint32_t               V,
                            uint32_t               R,
                            uint32_t               t_base,
                            uint32_t               n_chunks);

/* Stage 2 of fused chunk-wise Metal 4 TC GDP: register-resident FP32 state S
 * recurrence across n_chunks, writing out[t, H*V] (pre-RMSNorm) and updating
 * state[H, V, D] in place. When is_last_sb != 0 (and T >= 3), also updates
 * conv_state[3, C] in place from raw q/k/v tokens T-3..T-1 (memcmp==0). */
bool chonk_ops_gdp_chunk_s2(chonk_ops_ctx        *ops,
                            chonk_metal_cmd       *cmd,
                            chonk_metal_buf_arg_t  workspace,
                            chonk_metal_buf_arg_t  gate_raw,
                            chonk_metal_buf_arg_t  state,
                            chonk_metal_buf_arg_t  out,
                            chonk_metal_buf_arg_t  q,
                            chonk_metal_buf_arg_t  k,
                            chonk_metal_buf_arg_t  v,
                            chonk_metal_buf_arg_t  conv_state,
                            uint32_t               T,
                            uint32_t               H,
                            uint32_t               D,
                            uint32_t               V,
                            uint32_t               R,
                            uint32_t               t_base,
                            uint32_t               n_chunks,
                            uint32_t               is_last_sb);

/* Standalone per-head RMSNorm * ssm_norm over out[T, H*V]. */
bool chonk_ops_gdp_post_norm(chonk_ops_ctx        *ops,
                             chonk_metal_cmd       *cmd,
                             chonk_metal_buf_arg_t  out,
                             chonk_metal_buf_arg_t  ssm_norm,
                             uint32_t               T,
                             uint32_t               H,
                             uint32_t               D,
                             uint32_t               V,
                             uint32_t               R,
                             float                  rms_eps);

/* Full single-slot fused conv1d+silu + chunk-wise Metal 4 TC GDP prefill
 * (handles multi-super-block tiling automatically inside workspace_bytes). */
bool chonk_ops_gdp_fused_prefill_tc(chonk_ops_ctx        *ops,
                                    chonk_metal_cmd       *cmd,
                                    chonk_metal_buf_arg_t  q,
                                    chonk_metal_buf_arg_t  k,
                                    chonk_metal_buf_arg_t  v,
                                    chonk_metal_buf_arg_t  conv_state,
                                    chonk_metal_buf_arg_t  conv_w,
                                    chonk_metal_buf_arg_t  alpha_raw,
                                    chonk_metal_buf_arg_t  beta_raw,
                                    chonk_metal_buf_arg_t  gate_raw,
                                    chonk_metal_buf_arg_t  ssm_a,
                                    chonk_metal_buf_arg_t  ssm_dt_b,
                                    chonk_metal_buf_arg_t  ssm_norm,
                                    chonk_metal_buf_arg_t  state,
                                    chonk_metal_buf_arg_t  out,
                                    chonk_metal_buf_arg_t  workspace,
                                    size_t                 workspace_bytes,
                                    uint32_t               T,
                                    uint32_t               H,
                                    uint32_t               D,
                                    uint32_t               V,
                                    uint32_t               R,
                                    float                  rms_eps);

/* ------------------------------------------------------------------ */
/* Step 2 Chunk 2C: Sparse MQA + Lightning Indexer + Q8_0 KV store.    */
/* ------------------------------------------------------------------ */

typedef struct chonk_args_kv_store {
    uint32_t pos0;
    uint32_t T;
    uint32_t D_kv;
    uint32_t D_idx;
} chonk_args_kv_store_t;

_Static_assert(sizeof(chonk_args_kv_store_t) == 16,
               "chonk_args_kv_store_t must be 16 bytes (host/MSL layout lock)");

typedef struct chonk_args_indexer {
    uint32_t pos0;
    uint32_t T;
    uint32_t n_kv;
    uint32_t H_idx;
    uint32_t D_idx;
    uint32_t topk;
    float    w_scale;
    uint32_t _pad;
} chonk_args_indexer_t;

_Static_assert(sizeof(chonk_args_indexer_t) == 32,
               "chonk_args_indexer_t must be 32 bytes (host/MSL layout lock)");

/* Parallel Split-K exact Top-K arguments (3-pass 11/11/10-bit radix + parallel
 * deterministic compaction; 100% memcmp == 0 vs single-TG chonk_ops_indexer_topk). */
typedef struct chonk_args_idx_topk_par {
    uint32_t pos0;         /* ignored when use_slot_pos != 0 */
    uint32_t T;            /* number of rows (<= 256)        */
    uint32_t n_kv;         /* row stride of scores [T, n_kv] */
    uint32_t topk;         /* K (e.g. 2048)                  */
    uint32_t P;            /* threadgroups per row (1..64)   */
    uint32_t pass;         /* 0: 31..21, 1: 20..10, 2: 9..0  */
    uint32_t use_slot_pos; /* 0 = paged pos0+t+1, 1 = slot_pos[t]+1 */
    uint32_t _pad;
} chonk_args_idx_topk_par_t;

_Static_assert(sizeof(chonk_args_idx_topk_par_t) == 32,
               "chonk_args_idx_topk_par_t must be 32 bytes (host/MSL layout lock)");

typedef struct chonk_args_mqa {
    uint32_t pos0;
    uint32_t T;
    uint32_t n_kv;
    uint32_t H_q;
    uint32_t D_kv;
    uint32_t topk;
    uint32_t use_topk;
    float    scale;
} chonk_args_mqa_t;

_Static_assert(sizeof(chonk_args_mqa_t) == 32,
               "chonk_args_mqa_t must be 32 bytes (host/MSL layout lock)");

bool chonk_ops_kv_store_q8(chonk_ops_ctx        *ops,
                           chonk_metal_cmd       *cmd,
                           chonk_metal_buf_arg_t  k,
                           chonk_metal_buf_arg_t  v,
                           chonk_metal_buf_arg_t  k_idx,
                           chonk_metal_buf_arg_t  kv_k_q8,
                           chonk_metal_buf_arg_t  kv_v_q8,
                           chonk_metal_buf_arg_t  kv_idx_q8,
                           uint32_t               pos0,
                           uint32_t               T,
                           uint32_t               D_kv,
                           uint32_t               D_idx);

bool chonk_ops_lightning_indexer(chonk_ops_ctx        *ops,
                                 chonk_metal_cmd       *cmd,
                                 chonk_metal_buf_arg_t  q_idx,
                                 chonk_metal_buf_arg_t  k_idx_q8,
                                 chonk_metal_buf_arg_t  w_idx,
                                 chonk_metal_buf_arg_t  scores_scratch,
                                 chonk_metal_buf_arg_t  out_topk,
                                 uint32_t               pos0,
                                 uint32_t               T,
                                 uint32_t               n_kv,
                                 uint32_t               H_idx,
                                 uint32_t               D_idx,
                                 uint32_t               topk);

/* Direct Top-K entry points (reference single-TG vs parallel Split-K;
 * exposed for Tier-1 bit-exactness verification in tests/test_ops.c). */
bool chonk_ops_indexer_topk_ref(chonk_ops_ctx        *ops,
                                chonk_metal_cmd       *cmd,
                                chonk_metal_buf_arg_t  scores,
                                chonk_metal_buf_arg_t  out_topk,
                                uint32_t               pos0,
                                uint32_t               T,
                                uint32_t               n_kv,
                                uint32_t               topk);

bool chonk_ops_indexer_topk_par(chonk_ops_ctx        *ops,
                                chonk_metal_cmd       *cmd,
                                chonk_metal_buf_arg_t  scores,
                                chonk_metal_buf_arg_t  out_topk,
                                const chonk_metal_buf_arg_t *slot_pos_opt,
                                uint32_t               pos0,
                                uint32_t               T,
                                uint32_t               n_kv,
                                uint32_t               topk,
                                uint32_t               P);

bool chonk_ops_mqa_attn(chonk_ops_ctx        *ops,
                        chonk_metal_cmd       *cmd,
                        chonk_metal_buf_arg_t  q,
                        chonk_metal_buf_arg_t  k_q8,
                        chonk_metal_buf_arg_t  v_q8,
                        chonk_metal_buf_arg_t  topk_ids,
                        chonk_metal_buf_arg_t  out,
                        uint32_t               pos0,
                        uint32_t               T,
                        uint32_t               n_kv,
                        uint32_t               H_q,
                        uint32_t               D_kv,
                        uint32_t               topk,
                        uint32_t               use_topk);

/* Grouped prefill MXFP4 MoE (T > 16): reads each active expert ONCE per
 * micro-batch of up to 8 tokens instead of once per (token, slot). */
typedef struct chonk_args_moe_grp {
    uint32_t k;
    uint32_t D_lat;
    uint32_t D_ff;
    float    relu_clamp; /* up_grouped: relu_clamp; down_grouped: as_uint up_bytes */
} chonk_args_moe_grp_t;

_Static_assert(sizeof(chonk_args_moe_grp_t) == 16,
               "chonk_args_moe_grp_t must be 16 bytes (host/MSL layout lock)");

typedef struct chonk_args_moe_red {
    uint32_t T;
    uint32_t k;
    uint32_t D_lat;
    uint32_t _pad;
} chonk_args_moe_red_t;

_Static_assert(sizeof(chonk_args_moe_red_t) == 16,
               "chonk_args_moe_red_t must be 16 bytes (host/MSL layout lock)");

typedef struct chonk_args_moe_red_norm {
    uint32_t T;
    uint32_t k;
    uint32_t D_lat;
    float    eps;
} chonk_args_moe_red_norm_t;

_Static_assert(sizeof(chonk_args_moe_red_norm_t) == 16,
               "chonk_args_moe_red_norm_t must be 16 bytes (host/MSL layout lock)");

/* Paged lazy-slab KV geometry (CHONK_KV_PAGE_TOKENS=64, SLAB_PAGES=1024). */
typedef struct chonk_args_kv_paged {
    uint64_t k_layer_off;
    uint64_t v_layer_off;
    uint64_t idx_layer_off;
    uint32_t pos0;
    uint32_t T;
    uint32_t D_kv;
    uint32_t D_idx;
} chonk_args_kv_paged_t;

_Static_assert(sizeof(chonk_args_kv_paged_t) == 40,
               "chonk_args_kv_paged_t must be 40 bytes (host/MSL layout lock)");

typedef struct chonk_args_idx_paged {
    uint64_t idx_layer_off;
    uint32_t pos0;
    uint32_t T;
    uint32_t n_kv;
    uint32_t H_idx;
    uint32_t D_idx;
    uint32_t topk;
    float    w_scale;
    uint32_t _pad;
} chonk_args_idx_paged_t;

_Static_assert(sizeof(chonk_args_idx_paged_t) == 40,
               "chonk_args_idx_paged_t must be 40 bytes (host/MSL layout lock)");

typedef struct chonk_args_mqa_paged {
    uint64_t k_layer_off;
    uint64_t v_layer_off;
    uint32_t pos0;
    uint32_t T;
    uint32_t n_kv;
    uint32_t H_q;
    uint32_t D_kv;
    uint32_t topk;
    uint32_t use_topk;
    float    scale;
} chonk_args_mqa_paged_t;

_Static_assert(sizeof(chonk_args_mqa_paged_t) == 48,
               "chonk_args_mqa_paged_t must be 48 bytes (host/MSL layout lock)");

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
                                    uint32_t               n_active,
                                    uint32_t               k,
                                    uint32_t               D_lat,
                                    uint32_t               D_ff,
                                    float                  relu_clamp);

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
                                      uint32_t               n_active,
                                      uint32_t               k,
                                      uint32_t               D_lat,
                                      uint32_t               D_ff,
                                      uint32_t               up_bytes);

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
                                 uint32_t               n_active,
                                 uint32_t               k,
                                 uint32_t               D_lat,
                                 uint32_t               D_ff,
                                 float                  relu_clamp);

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
                                     uint32_t               n_active,
                                     uint32_t               k,
                                     uint32_t               D_lat,
                                     uint32_t               D_ff,
                                     float                  relu_clamp);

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
                                     uint32_t               n_active,
                                     uint32_t               k,
                                     uint32_t               D_lat,
                                     uint32_t               D_ff,
                                     float                  relu_clamp);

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
                                   uint32_t               n_active,
                                   uint32_t               k,
                                   uint32_t               D_lat,
                                   uint32_t               D_ff,
                                   uint32_t               up_bytes);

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
                                       uint32_t               n_active,
                                       uint32_t               k,
                                       uint32_t               D_lat,
                                       uint32_t               D_ff,
                                       uint32_t               up_bytes);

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
                                       uint32_t               n_active,
                                       uint32_t               k,
                                       uint32_t               D_lat,
                                       uint32_t               D_ff,
                                       uint32_t               up_bytes);

bool chonk_ops_moe_weighted_reduce(chonk_ops_ctx        *ops,
                                   chonk_metal_cmd       *cmd,
                                   chonk_metal_buf_arg_t  pair_lat,
                                   chonk_metal_buf_arg_t  topk_w,
                                   chonk_metal_buf_arg_t  out_lat,
                                   uint32_t               T,
                                   uint32_t               k,
                                   uint32_t               D_lat);

/* Fused deterministic weighted reduce + RMSNorm(norm_w, eps) over pair_lat
 * [T, k, D_lat] -> out_lat [T, D_lat] (eliminates intermediate DRAM round-trip
 * and barrier on all 37 MoE layers). */
bool chonk_ops_moe_weighted_reduce_rmsnorm(chonk_ops_ctx        *ops,
                                           chonk_metal_cmd       *cmd,
                                           chonk_metal_buf_arg_t  pair_lat,
                                           chonk_metal_buf_arg_t  topk_w,
                                           chonk_metal_buf_arg_t  norm_w,
                                           chonk_metal_buf_arg_t  out_lat,
                                           uint32_t               T,
                                           uint32_t               k,
                                           uint32_t               D_lat,
                                           float                  eps);

bool chonk_ops_kv_store_q8_paged(chonk_ops_ctx        *ops,
                                 chonk_metal_cmd       *cmd,
                                 chonk_metal_buf_arg_t  k,
                                 chonk_metal_buf_arg_t  v,
                                 chonk_metal_buf_arg_t  k_idx,
                                 chonk_metal_buf_arg_t  slab_ptrs,
                                 chonk_metal_buf_arg_t  page_table,
                                 uint64_t               k_layer_off,
                                 uint64_t               v_layer_off,
                                 uint64_t               idx_layer_off,
                                 uint32_t               pos0,
                                 uint32_t               T,
                                 uint32_t               D_kv,
                                 uint32_t               D_idx);

bool chonk_ops_lightning_indexer_paged(chonk_ops_ctx        *ops,
                                       chonk_metal_cmd       *cmd,
                                       chonk_metal_buf_arg_t  q_idx,
                                       chonk_metal_buf_arg_t  slab_ptrs,
                                       chonk_metal_buf_arg_t  page_table,
                                       chonk_metal_buf_arg_t  w_idx,
                                       chonk_metal_buf_arg_t  scores_scratch,
                                       chonk_metal_buf_arg_t  out_topk,
                                       uint64_t               idx_layer_off,
                                       uint32_t               pos0,
                                       uint32_t               T,
                                       uint32_t               n_kv,
                                       uint32_t               H_idx,
                                       uint32_t               D_idx,
                                       uint32_t               topk);

bool chonk_ops_mqa_attn_paged(chonk_ops_ctx        *ops,
                              chonk_metal_cmd       *cmd,
                              chonk_metal_buf_arg_t  q,
                              chonk_metal_buf_arg_t  slab_ptrs,
                              chonk_metal_buf_arg_t  page_table,
                              chonk_metal_buf_arg_t  topk_ids,
                              chonk_metal_buf_arg_t  out,
                              uint64_t               k_layer_off,
                              uint64_t               v_layer_off,
                              uint32_t               pos0,
                              uint32_t               T,
                              uint32_t               n_kv,
                              uint32_t               H_q,
                              uint32_t               D_kv,
                              uint32_t               topk,
                              uint32_t               use_topk);

/* ------------------------------------------------------------------ */
/* Step 5 Wave 5A: Ragged Multi-Slot Batched Decode Kernels (B <= 8).  */
/* ------------------------------------------------------------------ */

typedef struct chonk_args_gdp_slots {
    uint32_t B, H, D, V, R;
    float    rms_eps;
    uint64_t slot_stride_floats;
} chonk_args_gdp_slots_t;
_Static_assert(sizeof(chonk_args_gdp_slots_t) == 32, "chonk_args_gdp_slots_t == 32 B");

typedef struct chonk_args_kv_slots {
    uint64_t k_layer_off;
    uint64_t v_layer_off;
    uint64_t idx_layer_off;
    uint32_t B, max_pages, D_kv, D_idx;
} chonk_args_kv_slots_t;
_Static_assert(sizeof(chonk_args_kv_slots_t) == 40, "chonk_args_kv_slots_t == 40 B");

typedef struct chonk_args_idx_slots {
    uint64_t idx_layer_off;
    uint32_t B, max_pages, max_n_kv, H_idx, D_idx, topk;
    float    w_scale;
    uint32_t _pad;
} chonk_args_idx_slots_t;
_Static_assert(sizeof(chonk_args_idx_slots_t) == 40, "chonk_args_idx_slots_t == 40 B");

typedef struct chonk_args_mqa_slots {
    uint64_t k_layer_off;
    uint64_t v_layer_off;
    uint32_t B, max_pages, H_q, D_kv, topk, _pad;
    float    scale;
    uint32_t _pad2;
} chonk_args_mqa_slots_t;
_Static_assert(sizeof(chonk_args_mqa_slots_t) == 48, "chonk_args_mqa_slots_t == 48 B");

bool chonk_ops_gdp_conv1d_silu_slots(chonk_ops_ctx        *ops,
                                     chonk_metal_cmd       *cmd,
                                     chonk_metal_buf_arg_t  q,
                                     chonk_metal_buf_arg_t  k,
                                     chonk_metal_buf_arg_t  v,
                                     chonk_metal_buf_arg_t  conv_base,
                                     chonk_metal_buf_arg_t  conv_w,
                                     chonk_metal_buf_arg_t  out_mixed,
                                     chonk_metal_buf_arg_t  slot_ids,
                                     uint32_t               B,
                                     uint32_t               H,
                                     uint32_t               D,
                                     uint32_t               V,
                                     uint32_t               R,
                                     uint64_t               slot_stride_floats);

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
                              uint32_t               B,
                              uint32_t               H,
                              uint32_t               D,
                              uint32_t               V,
                              uint32_t               R,
                              float                  rms_eps,
                              uint64_t               slot_stride_floats);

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
                                           uint32_t               B,
                                           uint32_t               H,
                                           uint32_t               D,
                                           uint32_t               V,
                                           uint32_t               R,
                                           uint64_t               slot_stride_floats);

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
                                    uint32_t               B,
                                    uint32_t               T_total,
                                    uint32_t               H,
                                    uint32_t               D,
                                    uint32_t               V,
                                    uint32_t               R,
                                    float                  rms_eps,
                                    uint64_t               slot_stride_floats);

bool chonk_ops_kv_store_q8_slots(chonk_ops_ctx        *ops,
                                 chonk_metal_cmd       *cmd,
                                 chonk_metal_buf_arg_t  k,
                                 chonk_metal_buf_arg_t  v,
                                 chonk_metal_buf_arg_t  k_idx,
                                 chonk_metal_buf_arg_t  slab_ptrs,
                                 chonk_metal_buf_arg_t  page_tables,
                                 chonk_metal_buf_arg_t  slot_ids,
                                 chonk_metal_buf_arg_t  slot_pos,
                                 uint64_t               k_layer_off,
                                 uint64_t               v_layer_off,
                                 uint64_t               idx_layer_off,
                                 uint32_t               B,
                                 uint32_t               max_pages,
                                 uint32_t               D_kv,
                                 uint32_t               D_idx);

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
                                       uint64_t               idx_layer_off,
                                       uint32_t               B,
                                       uint32_t               max_pages,
                                       uint32_t               max_n_kv,
                                       uint32_t               H_idx,
                                       uint32_t               D_idx,
                                       uint32_t               topk);

bool chonk_ops_mqa_attn_slots(chonk_ops_ctx        *ops,
                              chonk_metal_cmd       *cmd,
                              chonk_metal_buf_arg_t  q,
                              chonk_metal_buf_arg_t  slab_ptrs,
                              chonk_metal_buf_arg_t  page_tables,
                              chonk_metal_buf_arg_t  slot_ids,
                              chonk_metal_buf_arg_t  slot_pos,
                              chonk_metal_buf_arg_t  topk_ids,
                              chonk_metal_buf_arg_t  out,
                              uint64_t               k_layer_off,
                              uint64_t               v_layer_off,
                              uint32_t               B,
                              uint32_t               max_pages,
                              uint32_t               H_q,
                              uint32_t               D_kv,
                              uint32_t               topk);

/* R3-7: Single-pass online-softmax GPU logits stats (argmax, max_val, exp_sum,
 * has_nan_inf) over [R, V]. partials_scratch needs R * 32 * 16 B (4 KiB @ R=8). */
typedef struct chonk_logit_stat {
    uint32_t argmax;
    float    max_val;
    float    exp_sum;
    uint32_t has_nan_inf;
} chonk_logit_stat_t;
_Static_assert(sizeof(chonk_logit_stat_t) == 16, "chonk_logit_stat_t == 16 B");

typedef struct chonk_args_logits_stats {
    uint32_t R;
    uint32_t V;
    uint32_t P;
    uint32_t _pad;
} chonk_args_logits_stats_t;
_Static_assert(sizeof(chonk_args_logits_stats_t) == 16, "chonk_args_logits_stats_t == 16 B");

#define CHONK_LOGIT_STATS_P 32u

bool chonk_ops_logits_stats(chonk_ops_ctx        *ops,
                            chonk_metal_cmd       *cmd,
                            chonk_metal_buf_arg_t  logits,
                            chonk_metal_buf_arg_t  partials_scratch,
                            chonk_metal_buf_arg_t  out_stats,
                            uint32_t               R,
                            uint32_t               V);

/* R3-11: Zero-sync GPU-direct desk check, grouped MoE micro-bucket-sort (T<=8),
 * and indirect dispatch table patch / miss-abort kernel. */
typedef struct chonk_args_moe_pack_ind {
    uint32_t layer;
    uint32_t T;
    uint32_t k;
    uint32_t n_exp;
    uint32_t up_ind_idx;
    uint32_t dn_ind_idx;
    uint32_t zero_from_idx;
    uint32_t _pad;
} chonk_args_moe_pack_ind_t;
_Static_assert(sizeof(chonk_args_moe_pack_ind_t) == 32, "chonk_args_moe_pack_ind_t == 32 B");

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
                                 uint32_t               zero_from_idx);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_OPS_H */