#include "chonk_metal.h"
#include "chonk_ops.h"
#include "chonk_types.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t rng_state = 0x12345678u;
static float frand(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return ((float)(x & 0xFFFFu) / 32768.0f) - 1.0f;
}

static uint16_t f32_to_f16(float f) {
    __fp16 h = (__fp16)f;
    uint16_t bits;
    memcpy(&bits, &h, 2);
    return bits;
}

static void quant_q8(const float *src, chonk_block_q8_0 *dst, size_t n) {
    assert(n % 32 == 0);
    for (size_t b = 0; b < n / 32; b++) {
        float amax = 0.0f;
        for (size_t i = 0; i < 32; i++) {
            float a = fabsf(src[b * 32 + i]);
            if (a > amax) amax = a;
        }
        uint16_t dh = f32_to_f16(amax / 127.0f);
        float d = chonk_fp16_to_f32(dh);
        float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        dst[b].d = dh;
        for (size_t i = 0; i < 32; i++) {
            int q = (int)lrintf(src[b * 32 + i] * id);
            if (q < -127) q = -127;
            if (q > 127) q = 127;
            dst[b].qs[i] = (int8_t)q;
        }
    }
}

static void make_mxfp4(chonk_block_mxfp4 *dst, size_t n_blocks) {
    for (size_t b = 0; b < n_blocks; b++) {
        dst[b].e = (uint8_t)(120 + (b % 5)); /* scales 2^-8 .. 2^-4 -> realistic O(1) outputs */
        for (size_t j = 0; j < 16; j++) {
            uint8_t lo = (uint8_t)((b * 7 + j * 3) & 0x0Fu);
            uint8_t hi = (uint8_t)((b * 11 + j * 5 + 1) & 0x0Fu);
            dst[b].qs[j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

static float max_diff(const float *a, const float *b, size_t n) {
    float md = 0.0f;
    for (size_t i = 0; i < n; i++) {
        assert(isfinite(a[i]) && isfinite(b[i]));
        float d = fabsf(a[i] - b[i]);
        if (d > md) md = d;
    }
    return md;
}

static chonk_metal_buf_arg_t arg(chonk_metal_buffer *b) {
    chonk_metal_buf_arg_t r = { b, 0 };
    return r;
}

static void test_basic_and_hc(chonk_metal_ctx *ctx, chonk_ops_ctx *ops) {
    const uint32_t T = 5, D = 96;
    chonk_metal_buffer *b_ids  = chonk_buf_new(ctx, T * sizeof(int32_t));
    chonk_metal_buffer *b_emb  = chonk_buf_new(ctx, 16 * (D / 32) * sizeof(chonk_block_q8_0));
    chonk_metal_buffer *b_x    = chonk_buf_new(ctx, T * D * sizeof(float));
    chonk_metal_buffer *b_st   = chonk_buf_new(ctx, T * 3 * D * sizeof(float));
    chonk_metal_buffer *b_wr   = chonk_buf_new(ctx, 3 * sizeof(float));
    chonk_metal_buffer *b_ww   = chonk_buf_new(ctx, 3 * sizeof(float));
    chonk_metal_buffer *b_mix  = chonk_buf_new(ctx, 9 * sizeof(float));
    chonk_metal_buffer *b_nw   = chonk_buf_new(ctx, D * sizeof(float));
    chonk_metal_buffer *b_nb   = chonk_buf_new(ctx, D * sizeof(float));
    chonk_metal_buffer *b_out  = chonk_buf_new(ctx, T * D * sizeof(float));
    chonk_metal_buffer *b_ln   = chonk_buf_new(ctx, T * D * sizeof(float));
    chonk_metal_buffer *b_act  = chonk_buf_new(ctx, T * D * sizeof(float));

    int32_t *ids = (int32_t *)chonk_buf_ptr(b_ids);
    for (uint32_t t = 0; t < T; t++) ids[t] = (int32_t)(t * 3);
    float raw_emb[16 * 96];
    for (size_t i = 0; i < 16 * 96; i++) raw_emb[i] = frand() * 2.0f;
    quant_q8(raw_emb, (chonk_block_q8_0 *)chonk_buf_ptr(b_emb), 16 * 96);

    float *wr = (float *)chonk_buf_ptr(b_wr);
    float *ww = (float *)chonk_buf_ptr(b_ww);
    float *mix = (float *)chonk_buf_ptr(b_mix);
    float *nw = (float *)chonk_buf_ptr(b_nw);
    float *nb = (float *)chonk_buf_ptr(b_nb);
    wr[0] = 0.5f; wr[1] = 0.3f; wr[2] = 0.2f;
    ww[0] = 0.4f; ww[1] = -0.2f; ww[2] = 0.7f;
    for (int i = 0; i < 9; i++) mix[i] = (i % 4 == 0) ? 0.9f : 0.05f;
    for (uint32_t i = 0; i < D; i++) { nw[i] = 1.0f + 0.1f * frand(); nb[i] = 0.2f * frand(); }

    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_embed_q8_0(ops, cmd, arg(b_ids), arg(b_emb), arg(b_x), T, D));
    assert(chonk_ops_hc_init(ops, cmd, arg(b_x), arg(b_st), T, D));
    assert(chonk_ops_hc_read_rmsnorm(ops, cmd, arg(b_st), arg(b_wr), arg(b_nw), arg(b_out), T, D, 1e-5f));
    assert(chonk_ops_layernorm(ops, cmd, arg(b_x), arg(b_nw), arg(b_nb), arg(b_ln), T, D, 1e-6f));
    assert(chonk_ops_relu_sqr_clamp(ops, cmd, arg(b_out), arg(b_act), T * D, 16.0f));
    assert(chonk_ops_hc_write_mix(ops, cmd, arg(b_st), arg(b_mix), arg(b_ww), arg(b_act), T, D));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    /* CPU ref check for embed, layernorm, hc_read_rmsnorm, relu_sqr_clamp */
    float x_ref[5 * 96], ln_ref[5 * 96], out_ref[5 * 96], act_ref[5 * 96];
    const chonk_block_q8_0 *eb = (const chonk_block_q8_0 *)chonk_buf_ptr(b_emb);
    for (uint32_t t = 0; t < T; t++) {
        chonk_dequant_q8_0(eb + (size_t)ids[t] * (D / 32), x_ref + t * D, D);
        float sum = 0.0f, ss = 0.0f;
        for (uint32_t d = 0; d < D; d++) { sum += x_ref[t * D + d]; ss += x_ref[t * D + d] * x_ref[t * D + d]; }
        float mean = sum / (float)D, var = 0.0f;
        for (uint32_t d = 0; d < D; d++) { float z = x_ref[t * D + d] - mean; var += z * z; }
        float inv_std = 1.0f / sqrtf(var / (float)D + 1e-6f);
        float rms = 1.0f / sqrtf(ss / (float)D + 1e-5f);
        for (uint32_t d = 0; d < D; d++) {
            ln_ref[t * D + d] = (x_ref[t * D + d] - mean) * inv_std * nw[d] + nb[d];
            out_ref[t * D + d] = x_ref[t * D + d] * rms * nw[d];
            float r = 16.0f * tanhf(out_ref[t * D + d] / 16.0f);
            if (r < 0.0f) r = 0.0f;
            act_ref[t * D + d] = r * r;
        }
    }
    float d_emb = max_diff((const float *)chonk_buf_ptr(b_x), x_ref, T * D);
    float d_ln  = max_diff((const float *)chonk_buf_ptr(b_ln), ln_ref, T * D);
    float d_hc  = max_diff((const float *)chonk_buf_ptr(b_out), out_ref, T * D);
    float d_act = max_diff((const float *)chonk_buf_ptr(b_act), act_ref, T * D);
    printf("  basic+hc: emb=%.2e ln=%.2e hc_rms=%.2e relu_sqr=%.2e\n", d_emb, d_ln, d_hc, d_act);
    assert(d_emb < 1e-6f && d_ln < 1e-5f && d_hc < 1e-5f && d_act < 1e-5f);

    chonk_buf_free(b_ids); chonk_buf_free(b_emb); chonk_buf_free(b_x);
    chonk_buf_free(b_st); chonk_buf_free(b_wr); chonk_buf_free(b_ww);
    chonk_buf_free(b_mix); chonk_buf_free(b_nw); chonk_buf_free(b_nb);
    chonk_buf_free(b_out); chonk_buf_free(b_ln); chonk_buf_free(b_act);
}

static void test_moe(chonk_metal_ctx *ctx, chonk_ops_ctx *ops) {
    const uint32_t T = 3, E = 32, K = 4, D_lat = 64, D_ff = 128;
    const uint32_t up_bytes = D_ff * (D_lat / 32) * 17u;
    const uint32_t dn_bytes = D_lat * (D_ff / 32) * 17u;
    const uint32_t exp_bytes = up_bytes + dn_bytes;

    chonk_metal_buffer *b_log  = chonk_buf_new(ctx, T * E * sizeof(float));
    chonk_metal_buffer *b_bias = chonk_buf_new(ctx, E * sizeof(float));
    chonk_metal_buffer *b_ids  = chonk_buf_new(ctx, T * K * sizeof(int32_t));
    chonk_metal_buffer *b_w    = chonk_buf_new(ctx, T * K * sizeof(float));
    chonk_metal_buffer *b_x    = chonk_buf_new(ctx, T * D_lat * sizeof(float));
    chonk_metal_buffer *b_pool = chonk_buf_new(ctx, (size_t)E * exp_bytes);
    chonk_metal_buffer *b_offs = chonk_buf_new(ctx, E * sizeof(uint64_t));
    chonk_metal_buffer *b_mid  = chonk_buf_new(ctx, T * K * D_ff * sizeof(float));
    chonk_metal_buffer *b_out  = chonk_buf_new(ctx, T * D_lat * sizeof(float));

    float *logits = (float *)chonk_buf_ptr(b_log);
    float *bias   = (float *)chonk_buf_ptr(b_bias);
    float *xlat   = (float *)chonk_buf_ptr(b_x);
    uint64_t *offs = (uint64_t *)chonk_buf_ptr(b_offs);
    uint8_t *pool = (uint8_t *)chonk_buf_ptr(b_pool);
    for (uint32_t i = 0; i < T * E; i++) logits[i] = frand() * 2.0f;
    for (uint32_t i = 0; i < E; i++) {
        bias[i] = frand() * 0.2f;
        offs[i] = (uint64_t)i * exp_bytes;
        make_mxfp4((chonk_block_mxfp4 *)(pool + offs[i]), D_ff * (D_lat / 32));
        make_mxfp4((chonk_block_mxfp4 *)(pool + offs[i] + up_bytes), D_lat * (D_ff / 32));
    }
    for (uint32_t i = 0; i < T * D_lat; i++) xlat[i] = frand() * 0.5f;

    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_moe_route(ops, cmd, arg(b_log), arg(b_bias), arg(b_ids), arg(b_w), T, E, K, 3.16f));
    assert(chonk_ops_moe_mxfp4_up(ops, cmd, arg(b_x), arg(b_pool), arg(b_offs), arg(b_ids), arg(b_mid), T, K, D_lat, D_ff, 16.0f));
    assert(chonk_ops_moe_mxfp4_down_acc(ops, cmd, arg(b_mid), arg(b_pool), arg(b_offs), arg(b_ids), arg(b_w), arg(b_out), T, K, D_lat, D_ff, up_bytes));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    float out_ref[3 * 64];
    const int32_t *g_ids = (const int32_t *)chonk_buf_ptr(b_ids);
    const float   *g_w   = (const float *)chonk_buf_ptr(b_w);
    for (uint32_t t = 0; t < T; t++) {
        float probs[32], sel[32];
        int used[32] = {0};
        int32_t ref_ids[4];
        float ref_w[4], wsum = 0.0f;
        for (uint32_t e = 0; e < E; e++) {
            probs[e] = 1.0f / (1.0f + expf(-logits[t * E + e]));
            sel[e] = probs[e] + bias[e];
        }
        for (uint32_t j = 0; j < K; j++) {
            int best = -1;
            for (uint32_t e = 0; e < E; e++) {
                if (used[e]) continue;
                if (best < 0 || sel[e] > sel[best]) best = (int)e;
            }
            used[best] = 1;
            ref_ids[j] = best;
            ref_w[j] = probs[best];
            wsum += probs[best];
            assert(g_ids[t * K + j] == best);
        }
        if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
        for (uint32_t j = 0; j < K; j++) {
            ref_w[j] = (ref_w[j] / wsum) * 3.16f;
            assert(fabsf(g_w[t * K + j] - ref_w[j]) < 1e-5f);
        }
        for (uint32_t d = 0; d < D_lat; d++) out_ref[t * D_lat + d] = 0.0f;
        for (uint32_t j = 0; j < K; j++) {
            uint64_t base = offs[ref_ids[j]];
            float mid[128], wrow[128];
            for (uint32_t f = 0; f < D_ff; f++) {
                chonk_dequant_mxfp4(pool + base + f * (D_lat / 32) * 17u, wrow, D_lat);
                float dot = 0.0f;
                for (uint32_t d = 0; d < D_lat; d++) dot += xlat[t * D_lat + d] * wrow[d];
                float r = 16.0f * tanhf(dot / 16.0f);
                if (r < 0.0f) r = 0.0f;
                mid[f] = r * r;
            }
            for (uint32_t d = 0; d < D_lat; d++) {
                chonk_dequant_mxfp4(pool + base + up_bytes + d * (D_ff / 32) * 17u, wrow, D_ff);
                float dot = 0.0f;
                for (uint32_t f = 0; f < D_ff; f++) dot += mid[f] * wrow[f];
                out_ref[t * D_lat + d] += ref_w[j] * dot;
            }
        }
    }
    float dm = max_diff((const float *)chonk_buf_ptr(b_out), out_ref, T * D_lat);
    printf("  moe (route+up+down_acc): max_abs_diff=%.2e\n", dm);
    assert(dm < 1e-4f);

    /* Exact 512-expert router check (real NemoChonk E=512, K=10). */
    {
        const uint32_t E5 = 512, K5 = 10, T5 = 8;
        chonk_metal_buffer *bl = chonk_buf_new(ctx, T5 * E5 * sizeof(float));
        chonk_metal_buffer *bb = chonk_buf_new(ctx, E5 * sizeof(float));
        chonk_metal_buffer *bi = chonk_buf_new(ctx, T5 * K5 * sizeof(int32_t));
        chonk_metal_buffer *bw = chonk_buf_new(ctx, T5 * K5 * sizeof(float));
        float *lp = (float *)chonk_buf_ptr(bl);
        float *bp = (float *)chonk_buf_ptr(bb);
        for (uint32_t i = 0; i < T5 * E5; i++) lp[i] = frand() * 4.0f;
        for (uint32_t e = 0; e < E5; e++) bp[e] = frand() * 0.1f;
        /* Inject an exact tie in row 0 */
        lp[100] = lp[250] = 3.5f; bp[100] = bp[250] = 0.05f;
        chonk_metal_cmd *c5 = chonk_metal_cmd_begin(ctx, false);
        assert(chonk_ops_moe_route(ops, c5, arg(bl), arg(bb), arg(bi), arg(bw), T5, E5, K5, 3.16f));
        assert(chonk_metal_cmd_commit_sync(c5, NULL));
        chonk_metal_cmd_free(c5);
        const int32_t *gi5 = (const int32_t *)chonk_buf_ptr(bi);
        const float *gw5 = (const float *)chonk_buf_ptr(bw);
        for (uint32_t t = 0; t < T5; t++) {
            float pr[512], sl[512]; int u5[512] = {0}; float ws = 0.0f;
            for (uint32_t e = 0; e < E5; e++) { pr[e] = 1.0f / (1.0f + expf(-lp[t*E5+e])); sl[e] = pr[e] + bp[e]; }
            for (uint32_t j = 0; j < K5; j++) {
                int best = -1;
                for (uint32_t e = 0; e < E5; e++) if (!u5[e] && (best < 0 || sl[e] > sl[best])) best = (int)e;
                u5[best] = 1; ws += pr[best];
                if (gi5[t*K5+j] != best) {
                    fprintf(stderr, "moe_route 512 FAIL t=%u j=%u got=%d ref=%d\n", t, j, gi5[t*K5+j], best);
                    assert(0);
                }
            }
            if (ws < 6.103515625e-5f) ws = 6.103515625e-5f;
            for (uint32_t j = 0; j < K5; j++) {
                float rw = (pr[gi5[t*K5+j]] / ws) * 3.16f;
                assert(fabsf(gw5[t*K5+j] - rw) < 1e-5f);
            }
        }
        chonk_buf_free(bl); chonk_buf_free(bb); chonk_buf_free(bi); chonk_buf_free(bw);
    }

    chonk_buf_free(b_log); chonk_buf_free(b_bias); chonk_buf_free(b_ids);
    chonk_buf_free(b_w); chonk_buf_free(b_x); chonk_buf_free(b_pool);
    chonk_buf_free(b_offs); chonk_buf_free(b_mid); chonk_buf_free(b_out);
}

static void test_gdp(chonk_metal_ctx *ctx, chonk_ops_ctx *ops) {
    const uint32_t T = 3, H = 4, D = 128, V = 64, R = 3;
    const uint32_t C = H * (D + R * (D + V));
    chonk_metal_buffer *b_q = chonk_buf_new(ctx, T * H * D * sizeof(float));
    chonk_metal_buffer *b_k = chonk_buf_new(ctx, T * H * D * R * sizeof(float));
    chonk_metal_buffer *b_v = chonk_buf_new(ctx, T * H * V * R * sizeof(float));
    chonk_metal_buffer *b_cs = chonk_buf_new(ctx, 3 * C * sizeof(float));
    chonk_metal_buffer *b_cw = chonk_buf_new(ctx, C * 4 * sizeof(float));
    chonk_metal_buffer *b_mx = chonk_buf_new(ctx, T * C * sizeof(float));
    chonk_metal_buffer *b_al = chonk_buf_new(ctx, T * H * sizeof(float));
    chonk_metal_buffer *b_be = chonk_buf_new(ctx, T * H * R * sizeof(float));
    chonk_metal_buffer *b_ga = chonk_buf_new(ctx, T * H * V * sizeof(float));
    chonk_metal_buffer *b_sa = chonk_buf_new(ctx, H * sizeof(float));
    chonk_metal_buffer *b_dt = chonk_buf_new(ctx, H * sizeof(float));
    chonk_metal_buffer *b_sn = chonk_buf_new(ctx, H * V * sizeof(float));
    chonk_metal_buffer *b_st = chonk_buf_new(ctx, H * V * D * sizeof(float));
    chonk_metal_buffer *b_out = chonk_buf_new(ctx, T * H * V * sizeof(float));

    memset(chonk_buf_ptr(b_cs), 0, 3 * C * sizeof(float));
    memset(chonk_buf_ptr(b_st), 0, H * V * D * sizeof(float));
    float *q = (float *)chonk_buf_ptr(b_q), *k = (float *)chonk_buf_ptr(b_k), *v = (float *)chonk_buf_ptr(b_v);
    float *cw = (float *)chonk_buf_ptr(b_cw), *al = (float *)chonk_buf_ptr(b_al), *be = (float *)chonk_buf_ptr(b_be);
    float *ga = (float *)chonk_buf_ptr(b_ga), *sa = (float *)chonk_buf_ptr(b_sa), *dt = (float *)chonk_buf_ptr(b_dt), *sn = (float *)chonk_buf_ptr(b_sn);
    for (uint32_t i = 0; i < T * H * D; i++) q[i] = frand() * 0.5f;
    for (uint32_t i = 0; i < T * H * D * R; i++) k[i] = frand() * 0.5f;
    for (uint32_t i = 0; i < T * H * V * R; i++) v[i] = frand() * 0.5f;
    for (uint32_t i = 0; i < C * 4; i++) cw[i] = frand() * 0.5f;
    for (uint32_t i = 0; i < T * H; i++) al[i] = frand();
    for (uint32_t i = 0; i < T * H * R; i++) be[i] = frand();
    for (uint32_t i = 0; i < T * H * V; i++) ga[i] = frand();
    for (uint32_t i = 0; i < H; i++) { sa[i] = -0.3f - 0.1f * (float)i; dt[i] = 0.2f * frand(); }
    for (uint32_t i = 0; i < H * V; i++) sn[i] = 1.0f + 0.1f * frand();

    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_gdp_conv1d_silu(ops, cmd, arg(b_q), arg(b_k), arg(b_v), arg(b_cs), arg(b_cw), arg(b_mx), T, H, D, V, R));
    assert(chonk_ops_gdp_step(ops, cmd, arg(b_mx), arg(b_al), arg(b_be), arg(b_ga), arg(b_sa), arg(b_dt), arg(b_sn), arg(b_st), arg(b_out), T, H, D, V, R, 1e-5f));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    /* CPU reference */
    float *cs_ref = (float *)calloc(3 * C, sizeof(float));
    float *mx_ref = (float *)calloc(T * C, sizeof(float));
    float *st_ref = (float *)calloc(H * V * D, sizeof(float));
    float *out_ref = (float *)calloc(T * H * V, sizeof(float));
    uint32_t qsz = H * D, ksz = H * D * R, vsz = H * V * R;
    for (uint32_t c = 0; c < C; c++) {
        float w0 = 0, w1 = 0, w2 = 0;
        for (uint32_t t = 0; t < T; t++) {
            float xt = (c < qsz) ? q[t * qsz + c] : (c < qsz + ksz ? k[t * ksz + (c - qsz)] : v[t * vsz + (c - qsz - ksz)]);
            float acc = cw[c * 4] * w0 + cw[c * 4 + 1] * w1 + cw[c * 4 + 2] * w2 + cw[c * 4 + 3] * xt;
            mx_ref[t * C + c] = acc / (1.0f + expf(-acc));
            w0 = w1; w1 = w2; w2 = xt;
        }
        cs_ref[c] = w0; cs_ref[C + c] = w1; cs_ref[2 * C + c] = w2;
    }
    for (uint32_t h = 0; h < H; h++) {
        float *S = st_ref + h * V * D;
        for (uint32_t t = 0; t < T; t++) {
            const float *qr = mx_ref + t * C + h * D;
            float qss = 0; for (uint32_t i = 0; i < D; i++) qss += qr[i] * qr[i];
            float qsc = 1.0f / sqrtf(qss > 1e-6f ? qss : 1e-6f);
            float z = al[t * H + h] + dt[h];
            float g = (z > 20.0f ? z : logf(1.0f + expf(z))) * sa[h];
            float eg = expf(g);
            float y[64];
            for (uint32_t r = 0; r < R; r++) {
                const float *kr = mx_ref + t * C + qsz + (r * H + h) * D;
                const float *vr = mx_ref + t * C + qsz + ksz + (r * H + h) * V;
                float kss = 0; for (uint32_t i = 0; i < D; i++) kss += kr[i] * kr[i];
                float ksc = 1.0f / sqrtf(kss > 1e-6f ? kss : 1e-6f);
                float beta = 1.0f / (1.0f + expf(-be[t * H * R + r * H + h]));
                for (uint32_t j = 0; j < V; j++) {
                    if (r == 0) for (uint32_t i = 0; i < D; i++) S[j * D + i] *= eg;
                    float pred = 0; for (uint32_t i = 0; i < D; i++) pred += S[j * D + i] * (ksc * kr[i]);
                    float dl = (vr[j] - pred) * beta;
                    for (uint32_t i = 0; i < D; i++) S[j * D + i] += dl * (ksc * kr[i]);
                    if (r == R - 1) {
                        float yd = 0; for (uint32_t i = 0; i < D; i++) yd += S[j * D + i] * (qsc * qr[i]);
                        y[j] = yd / sqrtf((float)D);
                    }
                }
            }
            float yss = 0;
            for (uint32_t j = 0; j < V; j++) {
                float gv = ga[t * H * V + h * V + j];
                y[j] *= gv / (1.0f + expf(-gv));
                yss += y[j] * y[j];
            }
            float rms = 1.0f / sqrtf(yss / (float)V + 1e-5f);
            for (uint32_t j = 0; j < V; j++) out_ref[t * H * V + h * V + j] = y[j] * rms * sn[h * V + j];
        }
    }
    float dg = max_diff((const float *)chonk_buf_ptr(b_out), out_ref, T * H * V);
    float ds = max_diff((const float *)chonk_buf_ptr(b_st), st_ref, H * V * D);
    printf("  gdp (conv1d+3-step delta): out=%.2e state=%.2e\n", dg, ds);
    assert(dg < 1e-4f && ds < 1e-4f);

    free(cs_ref); free(mx_ref); free(st_ref); free(out_ref);
    chonk_buf_free(b_q); chonk_buf_free(b_k); chonk_buf_free(b_v);
    chonk_buf_free(b_cs); chonk_buf_free(b_cw); chonk_buf_free(b_mx);
    chonk_buf_free(b_al); chonk_buf_free(b_be); chonk_buf_free(b_ga);
    chonk_buf_free(b_sa); chonk_buf_free(b_dt); chonk_buf_free(b_sn);
    chonk_buf_free(b_st); chonk_buf_free(b_out);
}

static void test_mqa_and_indexer(chonk_metal_ctx *ctx, chonk_ops_ctx *ops) {
    const uint32_t N_KV = 48, T = 4, POS0 = 44, H_Q = 16, D_KV = 256, H_IDX = 4, D_IDX = 128, TOPK = 16;
    chonk_metal_buffer *b_k    = chonk_buf_new(ctx, N_KV * D_KV * sizeof(float));
    chonk_metal_buffer *b_v    = chonk_buf_new(ctx, N_KV * D_KV * sizeof(float));
    chonk_metal_buffer *b_ki   = chonk_buf_new(ctx, N_KV * D_IDX * sizeof(float));
    chonk_metal_buffer *b_kvk  = chonk_buf_new(ctx, N_KV * (D_KV / 32) * sizeof(chonk_block_q8_0));
    chonk_metal_buffer *b_kvv  = chonk_buf_new(ctx, N_KV * (D_KV / 32) * sizeof(chonk_block_q8_0));
    chonk_metal_buffer *b_kvi  = chonk_buf_new(ctx, N_KV * (D_IDX / 32) * sizeof(chonk_block_q8_0));
    chonk_metal_buffer *b_q    = chonk_buf_new(ctx, T * H_Q * D_KV * sizeof(float));
    chonk_metal_buffer *b_qi   = chonk_buf_new(ctx, T * H_IDX * D_IDX * sizeof(float));
    chonk_metal_buffer *b_wi   = chonk_buf_new(ctx, T * H_IDX * sizeof(float));
    chonk_metal_buffer *b_sc   = chonk_buf_new(ctx, T * N_KV * sizeof(float));
    chonk_metal_buffer *b_tk   = chonk_buf_new(ctx, T * TOPK * sizeof(int32_t));
    chonk_metal_buffer *b_out1 = chonk_buf_new(ctx, T * H_Q * D_KV * sizeof(float));
    chonk_metal_buffer *b_out2 = chonk_buf_new(ctx, T * H_Q * D_KV * sizeof(float));

    float *kp = (float *)chonk_buf_ptr(b_k), *vp = (float *)chonk_buf_ptr(b_v), *kip = (float *)chonk_buf_ptr(b_ki);
    float *qp = (float *)chonk_buf_ptr(b_q), *qip = (float *)chonk_buf_ptr(b_qi), *wip = (float *)chonk_buf_ptr(b_wi);
    for (uint32_t i = 0; i < N_KV * D_KV; i++) { kp[i] = frand(); vp[i] = frand(); }
    for (uint32_t i = 0; i < N_KV * D_IDX; i++) kip[i] = frand();
    for (uint32_t i = 0; i < T * H_Q * D_KV; i++) qp[i] = frand();
    for (uint32_t i = 0; i < T * H_IDX * D_IDX; i++) qip[i] = frand();
    for (uint32_t i = 0; i < T * H_IDX; i++) wip[i] = 0.5f + 0.5f * frand();

    /* Run twice and verify bit-identity (memcmp == 0) + CPU parity */
    for (int run = 0; run < 2; run++) {
        chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
        assert(chonk_ops_kv_store_q8(ops, cmd, arg(b_k), arg(b_v), arg(b_ki), arg(b_kvk), arg(b_kvv), arg(b_kvi), 0, N_KV, D_KV, D_IDX));
        assert(chonk_ops_lightning_indexer(ops, cmd, arg(b_qi), arg(b_kvi), arg(b_wi), arg(b_sc), arg(b_tk), POS0, T, N_KV, H_IDX, D_IDX, TOPK));
        assert(chonk_ops_mqa_attn(ops, cmd, arg(b_q), arg(b_kvk), arg(b_kvv), arg(b_tk), arg(run == 0 ? b_out1 : b_out2), POS0, T, N_KV, H_Q, D_KV, TOPK, 1u));
        assert(chonk_metal_cmd_commit_sync(cmd, NULL));
        chonk_metal_cmd_free(cmd);
    }
    assert(memcmp(chonk_buf_ptr(b_out1), chonk_buf_ptr(b_out2), T * H_Q * D_KV * sizeof(float)) == 0);

    /* CPU reference over the exact Q8_0 KV blocks */
    const chonk_block_q8_0 *kvk = (const chonk_block_q8_0 *)chonk_buf_ptr(b_kvk);
    const chonk_block_q8_0 *kvv = (const chonk_block_q8_0 *)chonk_buf_ptr(b_kvv);
    const chonk_block_q8_0 *kvi = (const chonk_block_q8_0 *)chonk_buf_ptr(b_kvi);
    const int32_t *gtk = (const int32_t *)chonk_buf_ptr(b_tk);
    float *out_ref = (float *)calloc(T * H_Q * D_KV, sizeof(float));
    float w_scale = 1.0f / sqrtf((float)(H_IDX * D_IDX));
    for (uint32_t t = 0; t < T; t++) {
        float sc[48];
        int used[48] = {0};
        for (uint32_t ik = 0; ik < N_KV; ik++) {
            if (ik > POS0 + t) { sc[ik] = -INFINITY; continue; }
            float kdec[128]; chonk_dequant_q8_0(kvi + ik * (D_IDX / 32), kdec, D_IDX);
            float tot = 0.0f;
            for (uint32_t h = 0; h < H_IDX; h++) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < D_IDX; d++) dot += qip[(t * H_IDX + h) * D_IDX + d] * kdec[d];
                tot += (dot > 0.0f ? dot : 0.0f) * wip[t * H_IDX + h] * w_scale;
            }
            sc[ik] = tot;
        }
        /* Check GPU selected the exact top-TOPK set */
        int in_ref[48] = {0};
        for (uint32_t j = 0; j < TOPK; j++) {
            int best = -1;
            for (uint32_t ik = 0; ik <= POS0 + t; ik++) {
                if (used[ik]) continue;
                if (best < 0 || sc[ik] > sc[best]) best = (int)ik;
            }
            used[best] = 1;
            in_ref[best] = 1;
        }
        for (uint32_t j = 0; j < TOPK; j++) {
            int ik = gtk[t * TOPK + j];
            assert(ik >= 0 && ik <= (int)(POS0 + t) && in_ref[ik] == 1);
        }
        /* Exact sparse attention reference */
        for (uint32_t h = 0; h < H_Q; h++) {
            float m = -INFINITY, l = 0.0f, o[256] = {0};
            for (uint32_t j = 0; j < TOPK; j++) {
                uint32_t ik = (uint32_t)gtk[t * TOPK + j];
                float kd[256], vd[256];
                chonk_dequant_q8_0(kvk + ik * (D_KV / 32), kd, D_KV);
                chonk_dequant_q8_0(kvv + ik * (D_KV / 32), vd, D_KV);
                float dot = 0.0f;
                for (uint32_t d = 0; d < D_KV; d++) dot += qp[(t * H_Q + h) * D_KV + d] * kd[d];
                dot /= sqrtf((float)D_KV);
                float mn = dot > m ? dot : m;
                float a = (m == -INFINITY) ? 0.0f : expf(m - mn);
                float b = expf(dot - mn);
                l = l * a + b; m = mn;
                for (uint32_t d = 0; d < D_KV; d++) o[d] = o[d] * a + b * vd[d];
            }
            for (uint32_t d = 0; d < D_KV; d++) out_ref[(t * H_Q + h) * D_KV + d] = o[d] / l;
        }
    }
    float dmqa = max_diff((const float *)chonk_buf_ptr(b_out1), out_ref, T * H_Q * D_KV);
    printf("  mqa+indexer (Q8 KV + sparse top-16/48, memcmp==0): max_abs_diff=%.2e\n", dmqa);
    assert(dmqa < 1e-4f);

    free(out_ref);
    chonk_buf_free(b_k); chonk_buf_free(b_v); chonk_buf_free(b_ki);
    chonk_buf_free(b_kvk); chonk_buf_free(b_kvv); chonk_buf_free(b_kvi);
    chonk_buf_free(b_q); chonk_buf_free(b_qi); chonk_buf_free(b_wi);
    chonk_buf_free(b_sc); chonk_buf_free(b_tk); chonk_buf_free(b_out1); chonk_buf_free(b_out2);
}

static void test_linear_gemv_and_gemm(chonk_metal_ctx *ctx, chonk_ops_ctx *ops) {
    const uint32_t T_big = 37, N = 131, K = 128;
    chonk_metal_buffer *b_x  = chonk_buf_new(ctx, T_big * K * sizeof(float));
    chonk_metal_buffer *b_wq = chonk_buf_new(ctx, N * (K / 32) * sizeof(chonk_block_q8_0));
    chonk_metal_buffer *b_wf = chonk_buf_new(ctx, N * K * sizeof(float));
    chonk_metal_buffer *b_y1 = chonk_buf_new(ctx, 1 * N * sizeof(float));
    chonk_metal_buffer *b_y4 = chonk_buf_new(ctx, 4 * N * sizeof(float));
    chonk_metal_buffer *b_y25 = chonk_buf_new(ctx, 25 * N * sizeof(float));
    chonk_metal_buffer *b_yb = chonk_buf_new(ctx, T_big * N * sizeof(float));

    float *xp = (float *)chonk_buf_ptr(b_x);
    float *wf = (float *)chonk_buf_ptr(b_wf);
    for (uint32_t i = 0; i < T_big * K; i++) xp[i] = frand() * 0.5f;
    for (uint32_t i = 0; i < N * K; i++) wf[i] = frand() * 0.25f;
    quant_q8(wf, (chonk_block_q8_0 *)chonk_buf_ptr(b_wq), N * K);

    /* Q8_0 GEMV: M=1 vs M=4 row 0 Tier-A memcmp==0; GEMM m32 (T=25) & m64 (T_big) */
    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_linear_q8_0(ops, cmd, arg(b_x), arg(b_wq), arg(b_y1), 1, N, K));
    assert(chonk_ops_linear_q8_0(ops, cmd, arg(b_x), arg(b_wq), arg(b_y4), 4, N, K));
    assert(chonk_ops_linear_q8_0(ops, cmd, arg(b_x), arg(b_wq), arg(b_y25), 25, N, K));
    assert(chonk_ops_linear_q8_0(ops, cmd, arg(b_x), arg(b_wq), arg(b_yb), T_big, N, K));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    assert(memcmp(chonk_buf_ptr(b_y1), chonk_buf_ptr(b_y4), N * sizeof(float)) == 0);
    assert(memcmp(chonk_buf_ptr(b_y25), chonk_buf_ptr(b_yb), 25 * N * sizeof(float)) == 0);
    chonk_buf_free(b_y25);

    float *ref = (float *)malloc(T_big * N * sizeof(float));
    const chonk_block_q8_0 *wb = (const chonk_block_q8_0 *)chonk_buf_ptr(b_wq);
    for (uint32_t n = 0; n < N; n++) {
        float wrow[128];
        chonk_dequant_q8_0(wb + n * (K / 32), wrow, K);
        for (uint32_t t = 0; t < T_big; t++) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; k++) acc += xp[t * K + k] * wrow[k];
            ref[t * N + n] = acc;
        }
    }
    float d_gemv = max_diff((const float *)chonk_buf_ptr(b_y4), ref, 4 * N);
    float d_gemm = max_diff((const float *)chonk_buf_ptr(b_yb), ref, T_big * N);

    /* F32 GEMV: M=1 vs M=4 row 0 Tier-A memcmp==0 */
    cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_linear_f32(ops, cmd, arg(b_x), arg(b_wf), arg(b_y1), 1, N, K));
    assert(chonk_ops_linear_f32(ops, cmd, arg(b_x), arg(b_wf), arg(b_y4), 4, N, K));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);
    assert(memcmp(chonk_buf_ptr(b_y1), chonk_buf_ptr(b_y4), N * sizeof(float)) == 0);

    printf("  linear (Q8 GEMV=%.2e, M4 matmul2d GEMM=%.2e, M=1/4 memcmp==0)\n",
           d_gemv, d_gemm);
    assert(d_gemv < 1e-4f);
    assert(d_gemm < 5e-3f);

    free(ref);
    chonk_buf_free(b_x); chonk_buf_free(b_wq); chonk_buf_free(b_wf);
    chonk_buf_free(b_y1); chonk_buf_free(b_y4); chonk_buf_free(b_yb);
}

static void test_grouped_moe_and_paged_kv(chonk_metal_ctx *ctx, chonk_ops_ctx *ops) {
    /* 1. Grouped prefill MoE vs ungrouped MoE (T=12, E=8, K=3). */
    const uint32_t T = 12, E = 8, K = 3, D_lat = 64, D_ff = 128;
    const uint32_t up_bytes = D_ff * (D_lat / 32) * 17u;
    const uint32_t dn_bytes = D_lat * (D_ff / 32) * 17u;
    const uint32_t stride = up_bytes + dn_bytes;

    chonk_metal_buffer *b_x     = chonk_buf_new(ctx, T * D_lat * sizeof(float));
    chonk_metal_buffer *b_pool  = chonk_buf_new(ctx, E * stride);
    chonk_metal_buffer *b_offs  = chonk_buf_new(ctx, E * sizeof(uint64_t));
    chonk_metal_buffer *b_ids   = chonk_buf_new(ctx, T * K * sizeof(int32_t));
    chonk_metal_buffer *b_w     = chonk_buf_new(ctx, T * K * sizeof(float));
    chonk_metal_buffer *b_mid1  = chonk_buf_new(ctx, T * K * D_ff * sizeof(float));
    chonk_metal_buffer *b_mid2  = chonk_buf_new(ctx, T * K * D_ff * sizeof(float));
    chonk_metal_buffer *b_out1  = chonk_buf_new(ctx, T * D_lat * sizeof(float));
    chonk_metal_buffer *b_plat  = chonk_buf_new(ctx, T * K * D_lat * sizeof(float));
    chonk_metal_buffer *b_out2  = chonk_buf_new(ctx, T * D_lat * sizeof(float));
    chonk_metal_buffer *b_gexp  = chonk_buf_new(ctx, E * sizeof(uint32_t));
    chonk_metal_buffer *b_gsta  = chonk_buf_new(ctx, E * sizeof(uint32_t));
    chonk_metal_buffer *b_gcnt  = chonk_buf_new(ctx, E * sizeof(uint32_t));
    chonk_metal_buffer *b_gprs  = chonk_buf_new(ctx, T * K * sizeof(uint32_t));

    float *xp = (float *)chonk_buf_ptr(b_x);
    for (uint32_t i = 0; i < T * D_lat; i++) xp[i] = frand() * 0.5f;
    make_mxfp4((chonk_block_mxfp4 *)chonk_buf_ptr(b_pool), (E * stride) / 17u);
    uint64_t *offs = (uint64_t *)chonk_buf_ptr(b_offs);
    for (uint32_t e = 0; e < E; e++) offs[e] = (uint64_t)e * stride;
    int32_t *ids = (int32_t *)chonk_buf_ptr(b_ids);
    float *wk = (float *)chonk_buf_ptr(b_w);
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t j = 0; j < K; j++) {
            ids[t * K + j] = (int32_t)((t * 3 + j * 2) % E);
            wk[t * K + j] = 0.2f + 0.3f * (float)j;
        }
    }

    /* Bucket-sort pairs by expert on CPU. */
    uint32_t cnt[8] = {0}, sta[8] = {0}, cur[8] = {0};
    for (uint32_t i = 0; i < T * K; i++) cnt[ids[i]]++;
    uint32_t *gexp = (uint32_t *)chonk_buf_ptr(b_gexp);
    uint32_t *gsta = (uint32_t *)chonk_buf_ptr(b_gsta);
    uint32_t *gcnt = (uint32_t *)chonk_buf_ptr(b_gcnt);
    uint32_t *gprs = (uint32_t *)chonk_buf_ptr(b_gprs);
    uint32_t n_act = 0, run = 0;
    for (uint32_t e = 0; e < E; e++) {
        if (cnt[e] > 0) {
            gexp[n_act] = e; gsta[n_act] = run; gcnt[n_act] = cnt[e];
            sta[e] = run; cur[e] = run; run += cnt[e]; n_act++;
        }
    }
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t j = 0; j < K; j++)
            gprs[cur[ids[t * K + j]]++] = (t << 4) | j;

    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_moe_mxfp4_up(ops, cmd, arg(b_x), arg(b_pool), arg(b_offs), arg(b_ids), arg(b_mid1), T, K, D_lat, D_ff, 16.0f));
    assert(chonk_ops_moe_mxfp4_down_acc(ops, cmd, arg(b_mid1), arg(b_pool), arg(b_offs), arg(b_ids), arg(b_w), arg(b_out1), T, K, D_lat, D_ff, up_bytes));
    assert(chonk_ops_moe_mxfp4_up_grouped(ops, cmd, arg(b_x), arg(b_pool), arg(b_offs), arg(b_gexp), arg(b_gsta), arg(b_gcnt), arg(b_gprs), arg(b_mid2), n_act, K, D_lat, D_ff, 16.0f));
    assert(chonk_ops_moe_mxfp4_down_grouped(ops, cmd, arg(b_mid2), arg(b_pool), arg(b_offs), arg(b_gexp), arg(b_gsta), arg(b_gcnt), arg(b_gprs), arg(b_plat), n_act, K, D_lat, D_ff, up_bytes));
    assert(chonk_ops_moe_weighted_reduce(ops, cmd, arg(b_plat), arg(b_w), arg(b_out2), T, K, D_lat));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    float dgrp = max_diff((const float *)chonk_buf_ptr(b_out1), (const float *)chonk_buf_ptr(b_out2), T * D_lat);
    assert(dgrp < 1e-6f);

    /* Also verify Metal 4 matmul2d Tensor Core grouped MoE (up_gemm + down_gemm, BM=64 & BM=32). */
    cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_moe_mxfp4_up_gemm(ops, cmd, arg(b_x), arg(b_pool), arg(b_offs), arg(b_gexp), arg(b_gsta), arg(b_gcnt), arg(b_gprs), arg(b_mid2), n_act, K, D_lat, D_ff, 16.0f));
    assert(chonk_ops_moe_mxfp4_down_gemm(ops, cmd, arg(b_mid2), arg(b_pool), arg(b_offs), arg(b_gexp), arg(b_gsta), arg(b_gcnt), arg(b_gprs), arg(b_plat), n_act, K, D_lat, D_ff, up_bytes));
    assert(chonk_ops_moe_weighted_reduce(ops, cmd, arg(b_plat), arg(b_w), arg(b_out2), T, K, D_lat));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);
    float dgemm = max_diff((const float *)chonk_buf_ptr(b_out1), (const float *)chonk_buf_ptr(b_out2), T * D_lat);
    assert(dgemm < 5e-3f);

    memset(chonk_buf_ptr(b_mid2), 0, T * K * D_ff * sizeof(float));
    memset(chonk_buf_ptr(b_out2), 0, T * D_lat * sizeof(float));
    cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_moe_mxfp4_up_gemm_m32(ops, cmd, arg(b_x), arg(b_pool), arg(b_offs), arg(b_gexp), arg(b_gsta), arg(b_gcnt), arg(b_gprs), arg(b_mid2), n_act, K, D_lat, D_ff, 16.0f));
    assert(chonk_ops_moe_mxfp4_down_gemm_m32(ops, cmd, arg(b_mid2), arg(b_pool), arg(b_offs), arg(b_gexp), arg(b_gsta), arg(b_gcnt), arg(b_gprs), arg(b_plat), n_act, K, D_lat, D_ff, up_bytes));
    assert(chonk_ops_moe_weighted_reduce(ops, cmd, arg(b_plat), arg(b_w), arg(b_out2), T, K, D_lat));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);
    float dgemm32 = max_diff((const float *)chonk_buf_ptr(b_out1), (const float *)chonk_buf_ptr(b_out2), T * D_lat);
    assert(dgemm32 < 5e-3f);

    memset(chonk_buf_ptr(b_mid2), 0, T * K * D_ff * sizeof(float));
    memset(chonk_buf_ptr(b_out2), 0, T * D_lat * sizeof(float));
    cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_moe_mxfp4_up_gemm_m16(ops, cmd, arg(b_x), arg(b_pool), arg(b_offs), arg(b_gexp), arg(b_gsta), arg(b_gcnt), arg(b_gprs), arg(b_mid2), n_act, K, D_lat, D_ff, 16.0f));
    assert(chonk_ops_moe_mxfp4_down_gemm_m16(ops, cmd, arg(b_mid2), arg(b_pool), arg(b_offs), arg(b_gexp), arg(b_gsta), arg(b_gcnt), arg(b_gprs), arg(b_plat), n_act, K, D_lat, D_ff, up_bytes));
    assert(chonk_ops_moe_weighted_reduce(ops, cmd, arg(b_plat), arg(b_w), arg(b_out2), T, K, D_lat));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);
    float dgemm16 = max_diff((const float *)chonk_buf_ptr(b_out1), (const float *)chonk_buf_ptr(b_out2), T * D_lat);
    assert(dgemm16 < 5e-3f);

    /* 2. Paged lazy-slab KV across 2 non-contiguous slabs (n_kv=96, 2 pages). */
    const uint32_t N_KV = 96, H_Q = 4, D_KV = 256, H_IDX = 4, D_IDX = 128, TOPK = 32;
    const size_t k_row = (D_KV / 32) * 34u;
    const size_t idx_row = (D_IDX / 32) * 34u;
    const uint64_t k_off = 0, v_off = 256u * k_row, i_off = 512u * k_row;
    const size_t slab_sz = i_off + 256u * idx_row; /* 4 pages per tiny test slab */

    chonk_metal_buffer *s0 = chonk_buf_new(ctx, slab_sz);
    chonk_metal_buffer *s1 = chonk_buf_new(ctx, slab_sz);
    assert(chonk_metal_residency_add(ctx, s0) && chonk_metal_residency_add(ctx, s1));
    assert(chonk_metal_residency_commit(ctx));

    chonk_metal_buffer *b_sptrs = chonk_buf_new(ctx, 32 * sizeof(uint64_t));
    chonk_metal_buffer *b_ptab  = chonk_buf_new(ctx, 4 * sizeof(uint32_t));
    uint64_t *sptrs = (uint64_t *)chonk_buf_ptr(b_sptrs);
    memset(sptrs, 0, 32 * sizeof(uint64_t));
    sptrs[0] = chonk_buf_gpu_addr(s0);
    sptrs[1] = chonk_buf_gpu_addr(s1);
    uint32_t *ptab = (uint32_t *)chonk_buf_ptr(b_ptab);
    ptab[0] = 2u;          /* logical page 0 -> slab 0, local page 2 */
    ptab[1] = 1024u + 1u;  /* logical page 1 -> slab 1, local page 1 */

    chonk_metal_buffer *bk = chonk_buf_new(ctx, N_KV * D_KV * sizeof(float));
    chonk_metal_buffer *bv = chonk_buf_new(ctx, N_KV * D_KV * sizeof(float));
    chonk_metal_buffer *bki = chonk_buf_new(ctx, N_KV * D_IDX * sizeof(float));
    chonk_metal_buffer *bq = chonk_buf_new(ctx, 4 * H_Q * D_KV * sizeof(float));
    chonk_metal_buffer *bqi = chonk_buf_new(ctx, 4 * H_IDX * D_IDX * sizeof(float));
    chonk_metal_buffer *bwi = chonk_buf_new(ctx, 4 * H_IDX * sizeof(float));
    chonk_metal_buffer *bsc = chonk_buf_new(ctx, 4 * N_KV * sizeof(float));
    chonk_metal_buffer *btk1 = chonk_buf_new(ctx, 4 * TOPK * sizeof(int32_t));
    chonk_metal_buffer *btk2 = chonk_buf_new(ctx, 4 * TOPK * sizeof(int32_t));
    chonk_metal_buffer *bo1 = chonk_buf_new(ctx, 4 * H_Q * D_KV * sizeof(float));
    chonk_metal_buffer *bo2 = chonk_buf_new(ctx, 4 * H_Q * D_KV * sizeof(float));
    chonk_metal_buffer *fk = chonk_buf_new(ctx, N_KV * k_row);
    chonk_metal_buffer *fv = chonk_buf_new(ctx, N_KV * k_row);
    chonk_metal_buffer *fi = chonk_buf_new(ctx, N_KV * idx_row);

    for (uint32_t i = 0; i < N_KV * D_KV; i++) { ((float *)chonk_buf_ptr(bk))[i] = frand(); ((float *)chonk_buf_ptr(bv))[i] = frand(); }
    for (uint32_t i = 0; i < N_KV * D_IDX; i++) ((float *)chonk_buf_ptr(bki))[i] = frand();
    for (uint32_t i = 0; i < 4 * H_Q * D_KV; i++) ((float *)chonk_buf_ptr(bq))[i] = frand();
    for (uint32_t i = 0; i < 4 * H_IDX * D_IDX; i++) ((float *)chonk_buf_ptr(bqi))[i] = frand();
    for (uint32_t i = 0; i < 4 * H_IDX; i++) ((float *)chonk_buf_ptr(bwi))[i] = frand();

    cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_kv_store_q8(ops, cmd, arg(bk), arg(bv), arg(bki), arg(fk), arg(fv), arg(fi), 0, N_KV, D_KV, D_IDX));
    assert(chonk_ops_lightning_indexer(ops, cmd, arg(bqi), arg(fi), arg(bwi), arg(bsc), arg(btk1), N_KV - 4, 4, N_KV, H_IDX, D_IDX, TOPK));
    assert(chonk_ops_mqa_attn(ops, cmd, arg(bq), arg(fk), arg(fv), arg(btk1), arg(bo1), N_KV - 4, 4, N_KV, H_Q, D_KV, TOPK, 1));
    assert(chonk_ops_kv_store_q8_paged(ops, cmd, arg(bk), arg(bv), arg(bki), arg(b_sptrs), arg(b_ptab), k_off, v_off, i_off, 0, N_KV, D_KV, D_IDX));
    assert(chonk_ops_lightning_indexer_paged(ops, cmd, arg(bqi), arg(b_sptrs), arg(b_ptab), arg(bwi), arg(bsc), arg(btk2), i_off, N_KV - 4, 4, N_KV, H_IDX, D_IDX, TOPK));
    assert(chonk_ops_mqa_attn_paged(ops, cmd, arg(bq), arg(b_sptrs), arg(b_ptab), arg(btk2), arg(bo2), k_off, v_off, N_KV - 4, 4, N_KV, H_Q, D_KV, TOPK, 1));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    assert(memcmp(chonk_buf_ptr(btk1), chonk_buf_ptr(btk2), 4 * TOPK * sizeof(int32_t)) == 0);
    assert(memcmp(chonk_buf_ptr(bo1), chonk_buf_ptr(bo2), 4 * H_Q * D_KV * sizeof(float)) == 0);
    printf("  step3 (grouped_moe=%.2e, 2-slab paged KV+indexer+mqa memcmp==0)\n", dgrp);

    chonk_buf_free(b_x); chonk_buf_free(b_pool); chonk_buf_free(b_offs); chonk_buf_free(b_ids);
    chonk_buf_free(b_w); chonk_buf_free(b_mid1); chonk_buf_free(b_mid2); chonk_buf_free(b_out1);
    chonk_buf_free(b_plat); chonk_buf_free(b_out2); chonk_buf_free(b_gexp); chonk_buf_free(b_gsta);
    chonk_buf_free(b_gcnt); chonk_buf_free(b_gprs);
    chonk_buf_free(s0); chonk_buf_free(s1); chonk_buf_free(b_sptrs); chonk_buf_free(b_ptab);
    chonk_buf_free(bk); chonk_buf_free(bv); chonk_buf_free(bki); chonk_buf_free(bq);
    chonk_buf_free(bqi); chonk_buf_free(bwi); chonk_buf_free(bsc); chonk_buf_free(btk1);
    chonk_buf_free(btk2); chonk_buf_free(bo1); chonk_buf_free(bo2);
    chonk_buf_free(fk); chonk_buf_free(fv); chonk_buf_free(fi);
}

static void test_step4_fusions_and_gdp_snaps(chonk_metal_ctx *ctx, chonk_ops_ctx *ops) {
    /* 1) add_hc_write_mix bit-identical vs add + hc_write_mix. */
    const uint32_t T = 3, D = 64;
    chonk_metal_buffer *s1 = chonk_buf_new(ctx, T * 3 * D * sizeof(float));
    chonk_metal_buffer *s2 = chonk_buf_new(ctx, T * 3 * D * sizeof(float));
    chonk_metal_buffer *mix = chonk_buf_new(ctx, 9 * sizeof(float));
    chonk_metal_buffer *ww = chonk_buf_new(ctx, 3 * sizeof(float));
    chonk_metal_buffer *a = chonk_buf_new(ctx, T * D * sizeof(float));
    chonk_metal_buffer *b = chonk_buf_new(ctx, T * D * sizeof(float));
    chonk_metal_buffer *ab = chonk_buf_new(ctx, T * D * sizeof(float));
    for (uint32_t i = 0; i < T * 3 * D; i++) { float v = frand(); ((float *)chonk_buf_ptr(s1))[i] = v; ((float *)chonk_buf_ptr(s2))[i] = v; }
    for (uint32_t i = 0; i < 9; i++) ((float *)chonk_buf_ptr(mix))[i] = frand();
    for (uint32_t i = 0; i < 3; i++) ((float *)chonk_buf_ptr(ww))[i] = frand();
    for (uint32_t i = 0; i < T * D; i++) { ((float *)chonk_buf_ptr(a))[i] = frand(); ((float *)chonk_buf_ptr(b))[i] = frand(); }

    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_add(ops, cmd, arg(a), arg(b), arg(ab), T * D));
    assert(chonk_ops_hc_write_mix(ops, cmd, arg(s1), arg(mix), arg(ww), arg(ab), T, D));
    assert(chonk_ops_add_hc_write_mix(ops, cmd, arg(s2), arg(mix), arg(ww), arg(a), arg(b), T, D));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);
    assert(memcmp(chonk_buf_ptr(s1), chonk_buf_ptr(s2), T * 3 * D * sizeof(float)) == 0);

    /* 2) gdp_conv1d_silu_snap + gdp_step_snap: T=4 batch snapshot[t] == T=1 step-by-step state! */
    const uint32_t Tg = 4, H = 4, Dg = 32, V = 16, R = 3;
    const uint32_t qsz = H * Dg, ksz = H * Dg * R, vsz = H * V * R, C = qsz + ksz + vsz;
    chonk_metal_buffer *bq = chonk_buf_new(ctx, Tg * qsz * sizeof(float));
    chonk_metal_buffer *bk = chonk_buf_new(ctx, Tg * ksz * sizeof(float));
    chonk_metal_buffer *bv = chonk_buf_new(ctx, Tg * vsz * sizeof(float));
    chonk_metal_buffer *bg = chonk_buf_new(ctx, Tg * H * V * sizeof(float));
    chonk_metal_buffer *bal = chonk_buf_new(ctx, Tg * H * sizeof(float));
    chonk_metal_buffer *bbe = chonk_buf_new(ctx, Tg * H * R * sizeof(float));
    chonk_metal_buffer *cw = chonk_buf_new(ctx, C * 4 * sizeof(float));
    chonk_metal_buffer *sa = chonk_buf_new(ctx, H * sizeof(float));
    chonk_metal_buffer *dt = chonk_buf_new(ctx, H * sizeof(float));
    chonk_metal_buffer *sn = chonk_buf_new(ctx, H * V * sizeof(float));
    chonk_metal_buffer *cs_b = chonk_buf_new(ctx, 3 * C * sizeof(float));
    chonk_metal_buffer *st_b = chonk_buf_new(ctx, H * V * Dg * sizeof(float));
    chonk_metal_buffer *cs_s = chonk_buf_new(ctx, 3 * C * sizeof(float));
    chonk_metal_buffer *st_s = chonk_buf_new(ctx, H * V * Dg * sizeof(float));
    chonk_metal_buffer *cs_snaps = chonk_buf_new(ctx, (Tg - 1) * 3 * C * sizeof(float));
    chonk_metal_buffer *st_snaps = chonk_buf_new(ctx, (Tg - 1) * H * V * Dg * sizeof(float));
    chonk_metal_buffer *mix_b = chonk_buf_new(ctx, Tg * C * sizeof(float));
    chonk_metal_buffer *out_b = chonk_buf_new(ctx, Tg * H * V * sizeof(float));
    chonk_metal_buffer *mix_s = chonk_buf_new(ctx, C * sizeof(float));
    chonk_metal_buffer *out_s = chonk_buf_new(ctx, H * V * sizeof(float));

    for (uint32_t i = 0; i < Tg * qsz; i++) ((float *)chonk_buf_ptr(bq))[i] = frand();
    for (uint32_t i = 0; i < Tg * ksz; i++) ((float *)chonk_buf_ptr(bk))[i] = frand();
    for (uint32_t i = 0; i < Tg * vsz; i++) ((float *)chonk_buf_ptr(bv))[i] = frand();
    for (uint32_t i = 0; i < Tg * H * V; i++) ((float *)chonk_buf_ptr(bg))[i] = frand();
    for (uint32_t i = 0; i < Tg * H; i++) ((float *)chonk_buf_ptr(bal))[i] = frand();
    for (uint32_t i = 0; i < Tg * H * R; i++) ((float *)chonk_buf_ptr(bbe))[i] = frand();
    for (uint32_t i = 0; i < C * 4; i++) ((float *)chonk_buf_ptr(cw))[i] = frand();
    for (uint32_t i = 0; i < H; i++) { ((float *)chonk_buf_ptr(sa))[i] = -0.5f; ((float *)chonk_buf_ptr(dt))[i] = frand(); }
    for (uint32_t i = 0; i < H * V; i++) ((float *)chonk_buf_ptr(sn))[i] = 1.0f + 0.1f * frand();
    memset(chonk_buf_ptr(cs_b), 0, 3 * C * sizeof(float));
    memset(chonk_buf_ptr(st_b), 0, H * V * Dg * sizeof(float));
    memset(chonk_buf_ptr(cs_s), 0, 3 * C * sizeof(float));
    memset(chonk_buf_ptr(st_s), 0, H * V * Dg * sizeof(float));

    cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_gdp_conv1d_silu_snap(ops, cmd, arg(bq), arg(bk), arg(bv), arg(cs_b), arg(cw), arg(mix_b), arg(cs_snaps), Tg, H, Dg, V, R));
    assert(chonk_ops_gdp_step_snap(ops, cmd, arg(mix_b), arg(bal), arg(bbe), arg(bg), arg(sa), arg(dt), arg(sn), arg(st_b), arg(out_b), arg(st_snaps), Tg, H, Dg, V, R, 1e-5f));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    for (uint32_t t = 0; t < Tg - 1; t++) {
        chonk_metal_buf_arg_t qt = { bq, (size_t)t * qsz * sizeof(float) };
        chonk_metal_buf_arg_t kt = { bk, (size_t)t * ksz * sizeof(float) };
        chonk_metal_buf_arg_t vt = { bv, (size_t)t * vsz * sizeof(float) };
        chonk_metal_buf_arg_t gt = { bg, (size_t)t * H * V * sizeof(float) };
        chonk_metal_buf_arg_t alt = { bal, (size_t)t * H * sizeof(float) };
        chonk_metal_buf_arg_t bet = { bbe, (size_t)t * H * R * sizeof(float) };
        cmd = chonk_metal_cmd_begin(ctx, false);
        assert(chonk_ops_gdp_conv1d_silu(ops, cmd, qt, kt, vt, arg(cs_s), arg(cw), arg(mix_s), 1, H, Dg, V, R));
        assert(chonk_ops_gdp_step(ops, cmd, arg(mix_s), alt, bet, gt, arg(sa), arg(dt), arg(sn), arg(st_s), arg(out_s), 1, H, Dg, V, R, 1e-5f));
        assert(chonk_metal_cmd_commit_sync(cmd, NULL));
        chonk_metal_cmd_free(cmd);
        assert(memcmp(chonk_buf_ptr(cs_s), (const float *)chonk_buf_ptr(cs_snaps) + (size_t)t * 3 * C, 3 * C * sizeof(float)) == 0);
        assert(memcmp(chonk_buf_ptr(st_s), (const float *)chonk_buf_ptr(st_snaps) + (size_t)t * H * V * Dg, H * V * Dg * sizeof(float)) == 0);
    }
    printf("  step4 (add_hc_write_mix memcmp==0, gdp_snap T=4 vs T=1 memcmp==0)\n");

    chonk_buf_free(s1); chonk_buf_free(s2); chonk_buf_free(mix); chonk_buf_free(ww);
    chonk_buf_free(a); chonk_buf_free(b); chonk_buf_free(ab);
    chonk_buf_free(bq); chonk_buf_free(bk); chonk_buf_free(bv); chonk_buf_free(bg);
    chonk_buf_free(bal); chonk_buf_free(bbe); chonk_buf_free(cw); chonk_buf_free(sa);
    chonk_buf_free(dt); chonk_buf_free(sn); chonk_buf_free(cs_b); chonk_buf_free(st_b);
    chonk_buf_free(cs_s); chonk_buf_free(st_s); chonk_buf_free(cs_snaps); chonk_buf_free(st_snaps);
    chonk_buf_free(mix_b); chonk_buf_free(out_b); chonk_buf_free(mix_s); chonk_buf_free(out_s);
}

static void test_step5_ragged_slots(chonk_metal_ctx *ctx, chonk_ops_ctx *ops) {
    /* 1) Ragged GDP slots (B=3, slot_ids=[0, 2, 1]) vs solo B=1 => memcmp==0! */
    const uint32_t B = 3, NS = 4, H = 4, Dg = 32, V = 16, R = 3;
    const uint32_t qsz = H * Dg, ksz = H * Dg * R, vsz = H * V * R, C = qsz + ksz + vsz;
    const size_t c_bytes = 3 * C * sizeof(float);
    const size_t s_bytes = H * V * Dg * sizeof(float);
    const size_t stride_bytes = ((c_bytes + s_bytes + 255u) & ~255u);
    const uint64_t stride_floats = stride_bytes / sizeof(float);

    chonk_metal_buffer *st_batch = chonk_buf_new(ctx, NS * stride_bytes);
    chonk_metal_buffer *st_solo  = chonk_buf_new(ctx, NS * stride_bytes);
    for (size_t i = 0; i < (NS * stride_bytes) / sizeof(float); i++) {
        float v = frand() * 0.1f;
        ((float *)chonk_buf_ptr(st_batch))[i] = v;
        ((float *)chonk_buf_ptr(st_solo))[i]  = v;
    }
    chonk_metal_buffer *bq = chonk_buf_new(ctx, B * qsz * sizeof(float));
    chonk_metal_buffer *bk = chonk_buf_new(ctx, B * ksz * sizeof(float));
    chonk_metal_buffer *bv = chonk_buf_new(ctx, B * vsz * sizeof(float));
    chonk_metal_buffer *bg = chonk_buf_new(ctx, B * H * V * sizeof(float));
    chonk_metal_buffer *bal = chonk_buf_new(ctx, B * H * sizeof(float));
    chonk_metal_buffer *bbe = chonk_buf_new(ctx, B * H * R * sizeof(float));
    chonk_metal_buffer *cw = chonk_buf_new(ctx, C * 4 * sizeof(float));
    chonk_metal_buffer *sa = chonk_buf_new(ctx, H * sizeof(float));
    chonk_metal_buffer *dt = chonk_buf_new(ctx, H * sizeof(float));
    chonk_metal_buffer *sn = chonk_buf_new(ctx, H * V * sizeof(float));
    chonk_metal_buffer *mix_b = chonk_buf_new(ctx, B * C * sizeof(float));
    chonk_metal_buffer *out_b = chonk_buf_new(ctx, B * H * V * sizeof(float));
    chonk_metal_buffer *mix_s = chonk_buf_new(ctx, C * sizeof(float));
    chonk_metal_buffer *out_s = chonk_buf_new(ctx, B * H * V * sizeof(float));
    chonk_metal_buffer *sids = chonk_buf_new(ctx, B * sizeof(uint32_t));
    for (uint32_t i = 0; i < B * qsz; i++) ((float *)chonk_buf_ptr(bq))[i] = frand();
    for (uint32_t i = 0; i < B * ksz; i++) ((float *)chonk_buf_ptr(bk))[i] = frand();
    for (uint32_t i = 0; i < B * vsz; i++) ((float *)chonk_buf_ptr(bv))[i] = frand();
    for (uint32_t i = 0; i < B * H * V; i++) ((float *)chonk_buf_ptr(bg))[i] = frand();
    for (uint32_t i = 0; i < B * H; i++) ((float *)chonk_buf_ptr(bal))[i] = frand();
    for (uint32_t i = 0; i < B * H * R; i++) ((float *)chonk_buf_ptr(bbe))[i] = frand();
    for (uint32_t i = 0; i < C * 4; i++) ((float *)chonk_buf_ptr(cw))[i] = frand();
    for (uint32_t i = 0; i < H; i++) { ((float *)chonk_buf_ptr(sa))[i] = -0.4f; ((float *)chonk_buf_ptr(dt))[i] = frand(); }
    for (uint32_t i = 0; i < H * V; i++) ((float *)chonk_buf_ptr(sn))[i] = 1.0f + 0.1f * frand();
    uint32_t slots[3] = { 0u, 2u, 1u };
    memcpy(chonk_buf_ptr(sids), slots, sizeof(slots));

    chonk_metal_buf_arg_t cbase_b = { st_batch, 0 };
    chonk_metal_buf_arg_t sbase_b = { st_batch, c_bytes };
    chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_gdp_conv1d_silu_slots(ops, cmd, arg(bq), arg(bk), arg(bv), cbase_b, arg(cw), arg(mix_b), arg(sids), B, H, Dg, V, R, stride_floats));
    assert(chonk_ops_gdp_step_slots(ops, cmd, arg(mix_b), arg(bal), arg(bbe), arg(bg), arg(sa), arg(dt), arg(sn), sbase_b, arg(out_b), arg(sids), B, H, Dg, V, R, 1e-5f, stride_floats));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    for (uint32_t b = 0; b < B; b++) {
        uint32_t s = slots[b];
        chonk_metal_buf_arg_t cs_arg = { st_solo, (size_t)s * stride_bytes };
        chonk_metal_buf_arg_t ss_arg = { st_solo, (size_t)s * stride_bytes + c_bytes };
        chonk_metal_buf_arg_t qb = { bq, (size_t)b * qsz * sizeof(float) };
        chonk_metal_buf_arg_t kb = { bk, (size_t)b * ksz * sizeof(float) };
        chonk_metal_buf_arg_t vb = { bv, (size_t)b * vsz * sizeof(float) };
        chonk_metal_buf_arg_t gb = { bg, (size_t)b * H * V * sizeof(float) };
        chonk_metal_buf_arg_t ab = { bal, (size_t)b * H * sizeof(float) };
        chonk_metal_buf_arg_t bb = { bbe, (size_t)b * H * R * sizeof(float) };
        chonk_metal_buf_arg_t ob = { out_s, (size_t)b * H * V * sizeof(float) };
        cmd = chonk_metal_cmd_begin(ctx, false);
        assert(chonk_ops_gdp_conv1d_silu(ops, cmd, qb, kb, vb, cs_arg, arg(cw), arg(mix_s), 1, H, Dg, V, R));
        assert(chonk_ops_gdp_step(ops, cmd, arg(mix_s), ab, bb, gb, arg(sa), arg(dt), arg(sn), ss_arg, ob, 1, H, Dg, V, R, 1e-5f));
        assert(chonk_metal_cmd_commit_sync(cmd, NULL));
        chonk_metal_cmd_free(cmd);
    }
    assert(memcmp(chonk_buf_ptr(out_b), chonk_buf_ptr(out_s), B * H * V * sizeof(float)) == 0);
    assert(memcmp(chonk_buf_ptr(st_batch), chonk_buf_ptr(st_solo), NS * stride_bytes) == 0);

    /* 2) Ragged MQA+Indexer slots (mixed short pos=10 < topk=16 & long pos=72 >= topk)
     *    vs solo paged AND reversed batch order => memcmp == 0! */
    const uint32_t H_Q = 4, D_KV = 64, H_IDX = 2, D_IDX = 64, TOPK = 16, MAXP = 4;
    const uint32_t k_row = (D_KV / 32u) * 34u, idx_row = (D_IDX / 32u) * 34u;
    const uint64_t slab_tok = 65536u;
    const uint64_t k_off = 0, v_off = slab_tok * k_row, i_off = v_off + slab_tok * k_row;
    const size_t slab_sz = (size_t)(i_off + slab_tok * idx_row);
    chonk_metal_buffer *slab = chonk_buf_new(ctx, slab_sz);
    assert(chonk_metal_residency_add(ctx, slab) && chonk_metal_residency_commit(ctx));
    chonk_metal_buffer *sptrs = chonk_buf_new(ctx, 32 * sizeof(uint64_t));
    memset(chonk_buf_ptr(sptrs), 0, 32 * sizeof(uint64_t));
    ((uint64_t *)chonk_buf_ptr(sptrs))[0] = chonk_buf_gpu_addr(slab);

    chonk_metal_buffer *ptabs = chonk_buf_new(ctx, NS * MAXP * sizeof(uint32_t));
    uint32_t *pt = (uint32_t *)chonk_buf_ptr(ptabs);
    for (uint32_t s = 0; s < NS; s++)
        for (uint32_t p = 0; p < MAXP; p++) pt[s * MAXP + p] = s * MAXP + p;

    uint32_t pos_arr[3] = { 10u, 72u, 25u }; /* mixed short + multi-page long! */
    chonk_metal_buffer *fk = chonk_buf_new(ctx, 80 * D_KV * sizeof(float));
    chonk_metal_buffer *fv = chonk_buf_new(ctx, 80 * D_KV * sizeof(float));
    chonk_metal_buffer *fi = chonk_buf_new(ctx, 80 * D_IDX * sizeof(float));
    for (uint32_t i = 0; i < 80 * D_KV; i++) { ((float *)chonk_buf_ptr(fk))[i] = frand(); ((float *)chonk_buf_ptr(fv))[i] = frand(); }
    for (uint32_t i = 0; i < 80 * D_IDX; i++) ((float *)chonk_buf_ptr(fi))[i] = frand();
    /* Prefill each slot's prefix 0..pos-1 via paged kv_store. */
    for (uint32_t b = 0; b < B; b++) {
        chonk_metal_buf_arg_t ptab_s = { ptabs, (size_t)slots[b] * MAXP * sizeof(uint32_t) };
        cmd = chonk_metal_cmd_begin(ctx, false);
        assert(chonk_ops_kv_store_q8_paged(ops, cmd, arg(fk), arg(fv), arg(fi), arg(sptrs), ptab_s, k_off, v_off, i_off, 0, pos_arr[b], D_KV, D_IDX));
        assert(chonk_metal_cmd_commit_sync(cmd, NULL));
        chonk_metal_cmd_free(cmd);
    }

    chonk_metal_buffer *mk = chonk_buf_new(ctx, B * D_KV * sizeof(float));
    chonk_metal_buffer *mv = chonk_buf_new(ctx, B * D_KV * sizeof(float));
    chonk_metal_buffer *mi = chonk_buf_new(ctx, B * D_IDX * sizeof(float));
    chonk_metal_buffer *mq = chonk_buf_new(ctx, B * H_Q * D_KV * sizeof(float));
    chonk_metal_buffer *mqi = chonk_buf_new(ctx, B * H_IDX * D_IDX * sizeof(float));
    chonk_metal_buffer *mwi = chonk_buf_new(ctx, B * H_IDX * sizeof(float));
    chonk_metal_buffer *msc = chonk_buf_new(ctx, B * 80 * sizeof(float));
    chonk_metal_buffer *mtk = chonk_buf_new(ctx, B * TOPK * sizeof(int32_t));
    chonk_metal_buffer *mo_b = chonk_buf_new(ctx, B * H_Q * D_KV * sizeof(float));
    chonk_metal_buffer *mo_s = chonk_buf_new(ctx, B * H_Q * D_KV * sizeof(float));
    chonk_metal_buffer *spos = chonk_buf_new(ctx, B * sizeof(uint32_t));
    for (uint32_t i = 0; i < B * D_KV; i++) { ((float *)chonk_buf_ptr(mk))[i] = frand(); ((float *)chonk_buf_ptr(mv))[i] = frand(); }
    for (uint32_t i = 0; i < B * D_IDX; i++) ((float *)chonk_buf_ptr(mi))[i] = frand();
    for (uint32_t i = 0; i < B * H_Q * D_KV; i++) ((float *)chonk_buf_ptr(mq))[i] = frand();
    for (uint32_t i = 0; i < B * H_IDX * D_IDX; i++) ((float *)chonk_buf_ptr(mqi))[i] = frand();
    for (uint32_t i = 0; i < B * H_IDX; i++) ((float *)chonk_buf_ptr(mwi))[i] = frand();
    memcpy(chonk_buf_ptr(spos), pos_arr, sizeof(pos_arr));

    cmd = chonk_metal_cmd_begin(ctx, false);
    assert(chonk_ops_kv_store_q8_slots(ops, cmd, arg(mk), arg(mv), arg(mi), arg(sptrs), arg(ptabs), arg(sids), arg(spos), k_off, v_off, i_off, B, MAXP, D_KV, D_IDX));
    assert(chonk_ops_lightning_indexer_slots(ops, cmd, arg(mqi), arg(sptrs), arg(ptabs), arg(sids), arg(spos), arg(mwi), arg(msc), arg(mtk), i_off, B, MAXP, 73u, H_IDX, D_IDX, TOPK));
    assert(chonk_ops_mqa_attn_slots(ops, cmd, arg(mq), arg(sptrs), arg(ptabs), arg(sids), arg(spos), arg(mtk), arg(mo_b), k_off, v_off, B, MAXP, H_Q, D_KV, TOPK));
    assert(chonk_metal_cmd_commit_sync(cmd, NULL));
    chonk_metal_cmd_free(cmd);

    for (uint32_t b = 0; b < B; b++) {
        chonk_metal_buf_arg_t ptab_s = { ptabs, (size_t)slots[b] * MAXP * sizeof(uint32_t) };
        chonk_metal_buf_arg_t qb  = { mq,  (size_t)b * H_Q * D_KV * sizeof(float) };
        chonk_metal_buf_arg_t qib = { mqi, (size_t)b * H_IDX * D_IDX * sizeof(float) };
        chonk_metal_buf_arg_t wib = { mwi, (size_t)b * H_IDX * sizeof(float) };
        chonk_metal_buf_arg_t ob  = { mo_s,(size_t)b * H_Q * D_KV * sizeof(float) };
        uint32_t nkv = pos_arr[b] + 1u;
        uint32_t ut = (nkv > TOPK) ? 1u : 0u;
        cmd = chonk_metal_cmd_begin(ctx, false);
        if (ut) assert(chonk_ops_lightning_indexer_paged(ops, cmd, qib, arg(sptrs), ptab_s, wib, arg(msc), arg(mtk), i_off, pos_arr[b], 1, nkv, H_IDX, D_IDX, TOPK));
        assert(chonk_ops_mqa_attn_paged(ops, cmd, qb, arg(sptrs), ptab_s, arg(mtk), ob, k_off, v_off, pos_arr[b], 1, nkv, H_Q, D_KV, TOPK, ut));
        assert(chonk_metal_cmd_commit_sync(cmd, NULL));
        chonk_metal_cmd_free(cmd);
    }
    assert(memcmp(chonk_buf_ptr(mo_b), chonk_buf_ptr(mo_s), B * H_Q * D_KV * sizeof(float)) == 0);
    printf("  step5 (ragged B=3 GDP+KV+indexer+MQA mixed short/long vs solo memcmp==0)\n");

    /* R3-3: Ragged multi-row GDP snap (3 slots: row_cnt=[3, 1, 2], T=6, S=3) vs solo snap memcmp==0! */
    {
        const uint32_t RB = 3, RT = 6, RS = 3;
        const uint32_t r_sids[3] = { 3u, 0u, 2u };
        const uint32_t r_roff[3] = { 0u, 3u, 4u };
        const uint32_t r_rcnt[3] = { 3u, 1u, 2u };
        const uint32_t r_soff[3] = { 0u, 2u, 2u };

        chonk_metal_buffer *rst_bat = chonk_buf_new(ctx, NS * stride_bytes);
        chonk_metal_buffer *rst_sol = chonk_buf_new(ctx, NS * stride_bytes);
        chonk_metal_buffer *rq  = chonk_buf_new(ctx, RT * H * Dg * sizeof(float));
        chonk_metal_buffer *rk  = chonk_buf_new(ctx, RT * H * Dg * R * sizeof(float));
        chonk_metal_buffer *rv  = chonk_buf_new(ctx, RT * H * V * R * sizeof(float));
        chonk_metal_buffer *rg  = chonk_buf_new(ctx, RT * H * V * sizeof(float));
        chonk_metal_buffer *ral = chonk_buf_new(ctx, RT * H * sizeof(float));
        chonk_metal_buffer *rbe = chonk_buf_new(ctx, RT * H * R * sizeof(float));
        chonk_metal_buffer *rmix_b = chonk_buf_new(ctx, RT * C * sizeof(float));
        chonk_metal_buffer *rout_b = chonk_buf_new(ctx, RT * H * V * sizeof(float));
        chonk_metal_buffer *rmix_s = chonk_buf_new(ctx, RT * C * sizeof(float));
        chonk_metal_buffer *rout_s = chonk_buf_new(ctx, RT * H * V * sizeof(float));
        chonk_metal_buffer *rcsn_b = chonk_buf_new(ctx, RS * 3 * C * sizeof(float));
        chonk_metal_buffer *rssn_b = chonk_buf_new(ctx, RS * H * V * Dg * sizeof(float));
        chonk_metal_buffer *rcsn_s = chonk_buf_new(ctx, RS * 3 * C * sizeof(float));
        chonk_metal_buffer *rssn_s = chonk_buf_new(ctx, RS * H * V * Dg * sizeof(float));
        chonk_metal_buffer *b_sid  = chonk_buf_new(ctx, RB * sizeof(uint32_t));
        chonk_metal_buffer *b_roff = chonk_buf_new(ctx, RB * sizeof(uint32_t));
        chonk_metal_buffer *b_rcnt = chonk_buf_new(ctx, RB * sizeof(uint32_t));
        chonk_metal_buffer *b_soff = chonk_buf_new(ctx, RB * sizeof(uint32_t));

        for (size_t i = 0; i < NS * stride_floats; i++) ((float *)chonk_buf_ptr(rst_bat))[i] = frand() * 0.2f;
        memcpy(chonk_buf_ptr(rst_sol), chonk_buf_ptr(rst_bat), NS * stride_bytes);
        for (size_t i = 0; i < RT * H * Dg; i++)     ((float *)chonk_buf_ptr(rq))[i]  = frand() * 0.5f;
        for (size_t i = 0; i < RT * H * Dg * R; i++) ((float *)chonk_buf_ptr(rk))[i]  = frand() * 0.5f;
        for (size_t i = 0; i < RT * H * V * R; i++)  ((float *)chonk_buf_ptr(rv))[i]  = frand() * 0.5f;
        for (size_t i = 0; i < RT * H * V; i++)      ((float *)chonk_buf_ptr(rg))[i]  = frand() * 0.5f;
        for (size_t i = 0; i < RT * H; i++)          ((float *)chonk_buf_ptr(ral))[i] = frand() * 0.5f;
        for (size_t i = 0; i < RT * H * R; i++)      ((float *)chonk_buf_ptr(rbe))[i] = frand() * 0.5f;
        memcpy(chonk_buf_ptr(b_sid),  r_sids, sizeof(r_sids));
        memcpy(chonk_buf_ptr(b_roff), r_roff, sizeof(r_roff));
        memcpy(chonk_buf_ptr(b_rcnt), r_rcnt, sizeof(r_rcnt));
        memcpy(chonk_buf_ptr(b_soff), r_soff, sizeof(r_soff));
        memset(chonk_buf_ptr(rcsn_b), 0, RS * 3 * C * sizeof(float));
        memset(chonk_buf_ptr(rssn_b), 0, RS * H * V * Dg * sizeof(float));
        memset(chonk_buf_ptr(rcsn_s), 0, RS * 3 * C * sizeof(float));
        memset(chonk_buf_ptr(rssn_s), 0, RS * H * V * Dg * sizeof(float));

        chonk_metal_buf_arg_t rcb = { rst_bat, 0 }, rsb = { rst_bat, c_bytes };
        cmd = chonk_metal_cmd_begin(ctx, false);
        assert(chonk_ops_gdp_conv1d_silu_ragged_snap(ops, cmd, arg(rq), arg(rk), arg(rv), rcb, arg(cw),
                                                     arg(rmix_b), arg(rcsn_b),
                                                     arg(b_sid), arg(b_roff), arg(b_rcnt), arg(b_soff),
                                                     RB, H, Dg, V, R, stride_floats));
        chonk_metal_cmd_barrier(cmd);
        assert(chonk_ops_gdp_step_ragged_snap(ops, cmd, arg(rmix_b), arg(ral), arg(rbe), arg(rg),
                                              arg(sa), arg(dt), arg(sn), rsb, arg(rout_b), arg(rssn_b),
                                              arg(b_sid), arg(b_roff), arg(b_rcnt), arg(b_soff),
                                              RB, RT, H, Dg, V, R, 1e-5f, stride_floats));
        assert(chonk_metal_cmd_commit_sync(cmd, NULL));
        chonk_metal_cmd_free(cmd);

        /* Solo reference per slot using gdp_conv1d_silu_snap + gdp_step_snap */
        for (uint32_t b = 0; b < RB; b++) {
            uint32_t sl = r_sids[b], r0 = r_roff[b], rc = r_rcnt[b], s0 = r_soff[b];
            chonk_metal_buf_arg_t qs = { rq,  (size_t)r0 * H * Dg * sizeof(float) };
            chonk_metal_buf_arg_t ks = { rk,  (size_t)r0 * H * Dg * R * sizeof(float) };
            chonk_metal_buf_arg_t vs = { rv,  (size_t)r0 * H * V * R * sizeof(float) };
            chonk_metal_buf_arg_t gs = { rg,  (size_t)r0 * H * V * sizeof(float) };
            chonk_metal_buf_arg_t as = { ral, (size_t)r0 * H * sizeof(float) };
            chonk_metal_buf_arg_t bs = { rbe, (size_t)r0 * H * R * sizeof(float) };
            chonk_metal_buf_arg_t ms = { rmix_s, (size_t)r0 * C * sizeof(float) };
            chonk_metal_buf_arg_t os = { rout_s, (size_t)r0 * H * V * sizeof(float) };
            chonk_metal_buf_arg_t cs = { rst_sol, (size_t)sl * stride_bytes };
            chonk_metal_buf_arg_t ss = { rst_sol, (size_t)sl * stride_bytes + c_bytes };
            chonk_metal_buf_arg_t csnap = { rcsn_s, (size_t)s0 * 3 * C * sizeof(float) };
            chonk_metal_buf_arg_t ssnap = { rssn_s, (size_t)s0 * H * V * Dg * sizeof(float) };
            cmd = chonk_metal_cmd_begin(ctx, false);
            if (rc > 1u) {
                assert(chonk_ops_gdp_conv1d_silu_snap(ops, cmd, qs, ks, vs, cs, arg(cw), ms, csnap, rc, H, Dg, V, R));
                chonk_metal_cmd_barrier(cmd);
                assert(chonk_ops_gdp_step_snap(ops, cmd, ms, as, bs, gs, arg(sa), arg(dt), arg(sn), ss, os, ssnap, rc, H, Dg, V, R, 1e-5f));
            } else {
                assert(chonk_ops_gdp_conv1d_silu(ops, cmd, qs, ks, vs, cs, arg(cw), ms, 1u, H, Dg, V, R));
                chonk_metal_cmd_barrier(cmd);
                assert(chonk_ops_gdp_step(ops, cmd, ms, as, bs, gs, arg(sa), arg(dt), arg(sn), ss, os, 1u, H, Dg, V, R, 1e-5f));
            }
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);
        }

        assert(memcmp(chonk_buf_ptr(rmix_b),  chonk_buf_ptr(rmix_s),  RT * C * sizeof(float)) == 0);
        assert(memcmp(chonk_buf_ptr(rout_b),  chonk_buf_ptr(rout_s),  RT * H * V * sizeof(float)) == 0);
        assert(memcmp(chonk_buf_ptr(rst_bat), chonk_buf_ptr(rst_sol), NS * stride_bytes) == 0);
        assert(memcmp(chonk_buf_ptr(rcsn_b),  chonk_buf_ptr(rcsn_s),  RS * 3 * C * sizeof(float)) == 0);
        assert(memcmp(chonk_buf_ptr(rssn_b),  chonk_buf_ptr(rssn_s),  RS * H * V * Dg * sizeof(float)) == 0);
        printf("  r3-3  (ragged multi-row GDP snap B=3 cnt=[3,1,2] vs solo snap memcmp==0)\n");

        chonk_buf_free(rst_bat); chonk_buf_free(rst_sol); chonk_buf_free(rq); chonk_buf_free(rk);
        chonk_buf_free(rv); chonk_buf_free(rg); chonk_buf_free(ral); chonk_buf_free(rbe);
        chonk_buf_free(rmix_b); chonk_buf_free(rout_b); chonk_buf_free(rmix_s); chonk_buf_free(rout_s);
        chonk_buf_free(rcsn_b); chonk_buf_free(rssn_b); chonk_buf_free(rcsn_s); chonk_buf_free(rssn_s);
        chonk_buf_free(b_sid); chonk_buf_free(b_roff); chonk_buf_free(b_rcnt); chonk_buf_free(b_soff);
    }

    chonk_buf_free(st_batch); chonk_buf_free(st_solo); chonk_buf_free(bq); chonk_buf_free(bk);
    chonk_buf_free(bv); chonk_buf_free(bg); chonk_buf_free(bal); chonk_buf_free(bbe);
    chonk_buf_free(cw); chonk_buf_free(sa); chonk_buf_free(dt); chonk_buf_free(sn);
    chonk_buf_free(mix_b); chonk_buf_free(out_b); chonk_buf_free(mix_s); chonk_buf_free(out_s);
    chonk_buf_free(sids); chonk_buf_free(slab); chonk_buf_free(sptrs); chonk_buf_free(ptabs);
    chonk_buf_free(fk); chonk_buf_free(fv); chonk_buf_free(fi); chonk_buf_free(mk);
    chonk_buf_free(mv); chonk_buf_free(mi); chonk_buf_free(mq); chonk_buf_free(mqi);
    chonk_buf_free(mwi); chonk_buf_free(msc); chonk_buf_free(mtk); chonk_buf_free(mo_b);
    chonk_buf_free(mo_s); chonk_buf_free(spos);
}

int main(void) {
    chonk_metal_ctx *ctx = chonk_metal_init();
    assert(ctx != NULL);
    chonk_ops_ctx *ops = chonk_ops_init(ctx);
    assert(ops != NULL);

    printf("[test_ops] running all 35 NemoChonk Metal 4 ops vs CPU FP32 reference...\n");
    test_basic_and_hc(ctx, ops);
    test_linear_gemv_and_gemm(ctx, ops);
    test_moe(ctx, ops);
    test_gdp(ctx, ops);
    test_mqa_and_indexer(ctx, ops);
    test_grouped_moe_and_paged_kv(ctx, ops);
    test_step4_fusions_and_gdp_snaps(ctx, ops);
    test_step5_ragged_slots(ctx, ops);

    /* R2-3: Metal 4 matmul2d Tensor Core Chunked Lightning Indexer (asymmetric T=37, n_kv=131, D_idx=128) */
    {
        const uint32_t T = 37, N_KV = 131, POS0 = N_KV - T, H_IDX = 4, D_IDX = 128, TOPK = 16;
        const uint32_t K_BYTES = 256u / 32u * 34u;
        const uint32_t I_BYTES = D_IDX / 32u * 34u;
        const uint32_t N_PAGES = (N_KV + 63u) / 64u;
        const uint32_t SLAB_ROWS = N_PAGES * 64u;
        const uint64_t k_off = 0, v_off = (uint64_t)SLAB_ROWS * K_BYTES, i_off = 2u * (uint64_t)SLAB_ROWS * K_BYTES;
        chonk_metal_buffer *slab  = chonk_buf_new(ctx, i_off + (uint64_t)SLAB_ROWS * I_BYTES);
        assert(chonk_metal_residency_add(ctx, slab) && chonk_metal_residency_commit(ctx));
        chonk_metal_buffer *sptrs = chonk_buf_new(ctx, sizeof(uint64_t));
        chonk_metal_buffer *ptab  = chonk_buf_new(ctx, N_PAGES * sizeof(uint32_t));
        chonk_metal_buffer *bk    = chonk_buf_new(ctx, N_KV * 256u * sizeof(float));
        chonk_metal_buffer *bv    = chonk_buf_new(ctx, N_KV * 256u * sizeof(float));
        chonk_metal_buffer *bi    = chonk_buf_new(ctx, N_KV * D_IDX * sizeof(float));
        chonk_metal_buffer *bqi   = chonk_buf_new(ctx, T * H_IDX * D_IDX * sizeof(float));
        chonk_metal_buffer *bwi   = chonk_buf_new(ctx, T * H_IDX * sizeof(float));
        chonk_metal_buffer *bsc   = chonk_buf_new(ctx, T * N_KV * sizeof(float));
        chonk_metal_buffer *btk   = chonk_buf_new(ctx, T * TOPK * sizeof(int32_t));
        ((uint64_t *)chonk_buf_ptr(sptrs))[0] = chonk_buf_gpu_addr(slab);
        for (uint32_t p = 0; p < N_PAGES; p++) ((uint32_t *)chonk_buf_ptr(ptab))[p] = p;
        for (uint32_t i = 0; i < N_KV * 256u; i++) ((float *)chonk_buf_ptr(bk))[i] = frand() * 0.25f;
        for (uint32_t i = 0; i < N_KV * 256u; i++) ((float *)chonk_buf_ptr(bv))[i] = frand() * 0.25f;
        for (uint32_t i = 0; i < N_KV * D_IDX; i++) ((float *)chonk_buf_ptr(bi))[i] = frand() * 0.5f;
        for (uint32_t i = 0; i < T * H_IDX * D_IDX; i++) ((float *)chonk_buf_ptr(bqi))[i] = frand() * 0.5f;
        for (uint32_t i = 0; i < T * H_IDX; i++) ((float *)chonk_buf_ptr(bwi))[i] = frand() * 1.0f;
        chonk_metal_cmd *cmd = chonk_metal_cmd_begin(ctx, false);
        assert(chonk_ops_kv_store_q8_paged(ops, cmd, arg(bk), arg(bv), arg(bi),
                                           arg(sptrs), arg(ptab), k_off, v_off, i_off,
                                           0, N_KV, 256u, D_IDX));
        chonk_metal_cmd_barrier(cmd);
        assert(chonk_ops_lightning_indexer_paged(ops, cmd, arg(bqi), arg(sptrs), arg(ptab),
                                                 arg(bwi), arg(bsc), arg(btk),
                                                 i_off, POS0, T, N_KV, H_IDX, D_IDX, TOPK));
        assert(chonk_metal_cmd_commit_sync(cmd, NULL));
        chonk_metal_cmd_free(cmd);
        /* Verify scores against CPU FP32 reference over quantized Q8_0 keys */
        const float *qip = (const float *)chonk_buf_ptr(bqi);
        const float *wip = (const float *)chonk_buf_ptr(bwi);
        const float *gsc = (const float *)chonk_buf_ptr(bsc);
        const uint8_t *sp = (const uint8_t *)chonk_buf_ptr(slab);
        const float w_scale = 1.0f / sqrtf((float)(H_IDX * D_IDX));
        float max_e = 0.0f;
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t ik = 0; ik < N_KV; ik++) {
                if (ik > POS0 + t) {
                    assert(isinf(gsc[t * N_KV + ik]) && gsc[t * N_KV + ik] < 0.0f);
                    continue;
                }
                const chonk_block_q8_0 *kr = (const chonk_block_q8_0 *)(
                    sp + i_off + (size_t)ik * I_BYTES);
                float kd[128]; chonk_dequant_q8_0(kr, kd, D_IDX);
                float tot = 0.0f;
                for (uint32_t h = 0; h < H_IDX; h++) {
                    float d = 0.0f;
                    for (uint32_t i = 0; i < D_IDX; i++) d += qip[(t * H_IDX + h) * D_IDX + i] * kd[i];
                    tot += (d > 0.0f ? d : 0.0f) * wip[t * H_IDX + h] * w_scale;
                }
                float e = fabsf(gsc[t * N_KV + ik] - tot);
                if (e > max_e) max_e = e;
            }
        }
        printf("  r2-3 (M4 matmul2d tensor indexer T=37 N_KV=131 D=128): max_abs_diff=%.2e\n", max_e);
        assert(max_e < 5e-3f);

        /* R2-5a: Shared-KV Cooperative MQA Prefill (T=37, H_Q=8, D_KV=256) vs solo T=1 _paged */
        const uint32_t HQ_P = 8;
        chonk_metal_buffer *bq_p  = chonk_buf_new(ctx, T * HQ_P * 256u * sizeof(float));
        chonk_metal_buffer *bo_pf = chonk_buf_new(ctx, T * HQ_P * 256u * sizeof(float));
        chonk_metal_buffer *bo_s1 = chonk_buf_new(ctx, T * HQ_P * 256u * sizeof(float));
        for (uint32_t i = 0; i < T * HQ_P * 256u; i++) ((float *)chonk_buf_ptr(bq_p))[i] = frand() * 0.5f;
        cmd = chonk_metal_cmd_begin(ctx, false);
        assert(chonk_ops_mqa_attn_paged(ops, cmd, arg(bq_p), arg(sptrs), arg(ptab), arg(btk), arg(bo_pf),
                                        k_off, v_off, POS0, T, N_KV, HQ_P, 256u, TOPK, 1u));
        assert(chonk_metal_cmd_commit_sync(cmd, NULL));
        chonk_metal_cmd_free(cmd);
        for (uint32_t t = 0; t < T; t++) {
            chonk_metal_buf_arg_t qt = { bq_p,  (size_t)t * HQ_P * 256u * sizeof(float) };
            chonk_metal_buf_arg_t tt = { btk,   (size_t)t * TOPK * sizeof(int32_t) };
            chonk_metal_buf_arg_t ot = { bo_s1, (size_t)t * HQ_P * 256u * sizeof(float) };
            cmd = chonk_metal_cmd_begin(ctx, false);
            assert(chonk_ops_mqa_attn_paged(ops, cmd, qt, arg(sptrs), arg(ptab), tt, ot,
                                            k_off, v_off, POS0 + t, 1u, N_KV, HQ_P, 256u, TOPK, 1u));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);
        }
        float dmqa_pf = max_diff((const float *)chonk_buf_ptr(bo_pf),
                                 (const float *)chonk_buf_ptr(bo_s1), T * HQ_P * 256u);
        printf("  r2-5a (Shared-KV 8-head MQA prefill T=37 H=8 D=256): max_abs_diff=%.2e\n", dmqa_pf);
        assert(dmqa_pf < 1e-3f);
        chonk_buf_free(bq_p); chonk_buf_free(bo_pf); chonk_buf_free(bo_s1);

        /* R5-5: Flash Tensor Core 16-head BKV=64 MQA prefill (T=37, H=16, D=256, N_KV=131) vs solo T=1 _paged */
        {
            const uint32_t HQ_16 = 16u;
            chonk_metal_buffer *bq16  = chonk_buf_new(ctx, T * HQ_16 * 256u * sizeof(float));
            chonk_metal_buffer *bo16  = chonk_buf_new(ctx, T * HQ_16 * 256u * sizeof(float));
            chonk_metal_buffer *bo16r = chonk_buf_new(ctx, T * HQ_16 * 256u * sizeof(float));
            for (uint32_t i = 0; i < T * HQ_16 * 256u; i++) ((float *)chonk_buf_ptr(bq16))[i] = frand() * 0.5f;
            cmd = chonk_metal_cmd_begin(ctx, false);
            assert(chonk_ops_mqa_attn_paged(ops, cmd, arg(bq16), arg(sptrs), arg(ptab), arg(btk), arg(bo16),
                                            k_off, v_off, POS0, T, N_KV, HQ_16, 256u, TOPK, 1u));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);
            for (uint32_t t = 0; t < T; t++) {
                chonk_metal_buf_arg_t qt = { bq16,  (size_t)t * HQ_16 * 256u * sizeof(float) };
                chonk_metal_buf_arg_t tt = { btk,   (size_t)t * TOPK * sizeof(int32_t) };
                chonk_metal_buf_arg_t ot = { bo16r, (size_t)t * HQ_16 * 256u * sizeof(float) };
                cmd = chonk_metal_cmd_begin(ctx, false);
                assert(chonk_ops_mqa_attn_paged(ops, cmd, qt, arg(sptrs), arg(ptab), tt, ot,
                                                k_off, v_off, POS0 + t, 1u, N_KV, HQ_16, 256u, TOPK, 1u));
                assert(chonk_metal_cmd_commit_sync(cmd, NULL));
                chonk_metal_cmd_free(cmd);
            }
            float dmqa_tc = max_diff((const float *)chonk_buf_ptr(bo16),
                                     (const float *)chonk_buf_ptr(bo16r), T * HQ_16 * 256u);
            printf("  r5-5  (Flash TC 16-head BKV=64 MQA prefill T=37 H=16 D=256): max_abs_diff=%.2e\n", dmqa_tc);
            assert(dmqa_tc < 1e-3f);
            chonk_buf_free(bq16); chonk_buf_free(bo16); chonk_buf_free(bo16r);
        }

        /* R3-7: GPU logits_stats (R=4, V=65537 including ties + NaN row) vs CPU exact */
        {
            const uint32_t LR = 4u, LV = 65537u;
            chonk_metal_buffer *blg = chonk_buf_new(ctx, LR * LV * sizeof(float));
            chonk_metal_buffer *bpt = chonk_buf_new(ctx, LR * CHONK_LOGIT_STATS_P * sizeof(chonk_logit_stat_t));
            chonk_metal_buffer *bst = chonk_buf_new(ctx, LR * sizeof(chonk_logit_stat_t));
            float *lp = (float *)chonk_buf_ptr(blg);
            for (size_t i = 0; i < (size_t)LR * LV; i++) lp[i] = frand() * 6.0f;
            /* Plant exact tie on row 1 (lowest index 1234 must win over 54321!) and NaN on row 3 */
            lp[1u * LV + 1234u]  = 12.5f;
            lp[1u * LV + 54321u] = 12.5f;
            lp[3u * LV + 777u]   = NAN;

            cmd = chonk_metal_cmd_begin(ctx, true);
            assert(chonk_ops_logits_stats(ops, cmd, arg(blg), arg(bpt), arg(bst), LR, LV));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);

            const chonk_logit_stat_t *st = (const chonk_logit_stat_t *)chonk_buf_ptr(bst);
            for (uint32_t r = 0; r < LR; r++) {
                uint32_t best = 0; float mv = -INFINITY; uint32_t nf = 0;
                for (uint32_t i = 0; i < LV; i++) {
                    float v = lp[(size_t)r * LV + i];
                    if (!isfinite(v)) { nf = 1u; continue; }
                    if (v > mv) { mv = v; best = i; }
                }
                double es = 0.0;
                for (uint32_t i = 0; i < LV; i++) {
                    float v = lp[(size_t)r * LV + i];
                    if (isfinite(v)) es += (double)expf(v - mv);
                }
                assert(st[r].has_nan_inf == nf);
                assert(st[r].argmax == best);
                assert(st[r].max_val == mv);
                assert(fabs((double)st[r].exp_sum - es) / es < 1e-4);
            }
            assert(st[1].argmax == 1234u && st[3].has_nan_inf == 1u && st[0].has_nan_inf == 0u);
            printf("  r3-7  (GPU logits_stats R=4 V=65537 argmax+tie+exp_sum+nan exact)\n");
            chonk_buf_free(blg); chonk_buf_free(bpt); chonk_buf_free(bst);
        }

        /* R3-11: Hardware test of moe_pack_indirect + indirect dispatch HIT & MISS-ABORT */
        {
            const uint32_t PT = 4u, PK = 4u, PNE = 16u, PN = PT * PK;
            chonk_metal_buffer *bids = chonk_buf_new(ctx, PN * sizeof(int32_t));
            chonk_metal_buffer *boff = chonk_buf_new(ctx, PNE * sizeof(uint64_t));
            chonk_metal_buffer *bmet = chonk_buf_new(ctx, 2u * sizeof(uint32_t));
            chonk_metal_buffer *bind = chonk_buf_new(ctx, 64u * 3u * sizeof(uint32_t));
            chonk_metal_buffer *bge  = chonk_buf_new(ctx, PN * sizeof(uint32_t));
            chonk_metal_buffer *bgs  = chonk_buf_new(ctx, PN * sizeof(uint32_t));
            chonk_metal_buffer *bgc  = chonk_buf_new(ctx, PN * sizeof(uint32_t));
            chonk_metal_buffer *bgp  = chonk_buf_new(ctx, PN * sizeof(uint32_t));
            chonk_metal_buffer *ball = chonk_buf_new(ctx, 40u * PN * sizeof(int32_t));
            chonk_metal_buffer *ba   = chonk_buf_new(ctx, 256u * sizeof(float));
            chonk_metal_buffer *bb   = chonk_buf_new(ctx, 256u * sizeof(float));
            chonk_metal_buffer *bc   = chonk_buf_new(ctx, 256u * sizeof(float));
            assert(bids && boff && bmet && bind && bge && bgs && bgc && bgp && ball && ba && bb && bc);

            int32_t *ip = (int32_t *)chonk_buf_ptr(bids);
            int32_t sample_ids[16] = { 3, 7, 3, 1,  7, 2, 1, 9,  9, 3, 2, 7,  1, 9, 3, 2 }; /* 5 unique: 3,7,1,2,9 */
            memcpy(ip, sample_ids, sizeof(sample_ids));
            uint64_t *op = (uint64_t *)chonk_buf_ptr(boff);
            for (uint32_t e = 0; e < PNE; e++) op[e] = (uint64_t)e * 1024u;
            for (uint32_t i = 0; i < 256u; i++) {
                ((float *)chonk_buf_ptr(ba))[i] = 1.5f;
                ((float *)chonk_buf_ptr(bb))[i] = 2.5f;
            }

            /* Test 1: HIT path — 20x stress of dynamic indirect dispatch + barrier */
            for (int iter = 0; iter < 20; iter++) {
                uint32_t *mp = (uint32_t *)chonk_buf_ptr(bmet);
                mp[0] = 0xFFFFFFFFu;
                memset(chonk_buf_ptr(bc), 0, 256u * sizeof(float));
                uint32_t cursor = 0u;
                cmd = chonk_metal_cmd_begin(ctx, true);
                chonk_metal_cmd_set_indirect(cmd, bind, &cursor, 64u);
                assert(chonk_ops_moe_pack_indirect(ops, cmd, arg(bids), arg(boff), arg(bmet), arg(bind),
                                                   arg(bge), arg(bgs), arg(bgc), arg(bgp), arg(ball),
                                                   7u, PT, PK, PNE, 1u, 0xFFFFFFFFu, 1u));
                chonk_metal_cmd_barrier(cmd);
                assert(chonk_ops_add(ops, cmd, arg(ba), arg(bb), arg(bc), 256u));
                mp[1] = cursor;
                assert(chonk_metal_cmd_commit_sync(cmd, NULL));
                chonk_metal_cmd_free(cmd);
                assert(mp[0] == 0xFFFFFFFFu);
                assert(((uint32_t *)chonk_buf_ptr(bind))[1u * 3u + 1u] == 5u);
                assert(((float *)chonk_buf_ptr(bc))[0] == 4.0f && ((float *)chonk_buf_ptr(bc))[255] == 4.0f);
            }

            /* Test 2: MISS-ABORT path — 20x stress verifying indirect slots 1..4 are ZEROED and skipped! */
            op[9] = UINT64_MAX;
            for (int iter = 0; iter < 20; iter++) {
                uint32_t *mp = (uint32_t *)chonk_buf_ptr(bmet);
                mp[0] = 0xFFFFFFFFu;
                memset(chonk_buf_ptr(bc), 0, 256u * sizeof(float));
                uint32_t cursor = 0u;
                cmd = chonk_metal_cmd_begin(ctx, true);
                chonk_metal_cmd_set_indirect(cmd, bind, &cursor, 64u);
                assert(chonk_ops_moe_pack_indirect(ops, cmd, arg(bids), arg(boff), arg(bmet), arg(bind),
                                                   arg(bge), arg(bgs), arg(bgc), arg(bgp), arg(ball),
                                                   7u, PT, PK, PNE, 1u, 0xFFFFFFFFu, 1u));
                chonk_metal_cmd_barrier(cmd);
                assert(chonk_ops_add(ops, cmd, arg(ba), arg(bb), arg(bc), 256u));
                chonk_metal_cmd_barrier(cmd);
                assert(chonk_ops_add(ops, cmd, arg(ba), arg(bb), arg(bc), 256u));
                mp[1] = cursor;
                assert(chonk_metal_cmd_commit_sync(cmd, NULL));
                chonk_metal_cmd_free(cmd);
                assert(mp[0] == 7u);
                assert(((float *)chonk_buf_ptr(bc))[0] == 0.0f && ((float *)chonk_buf_ptr(bc))[255] == 0.0f);
            }
            printf("  r3-11 (moe_pack_indirect + indirect HIT & MISS-ABORT 20x stress EXACT)\n");

            chonk_buf_free(bids); chonk_buf_free(boff); chonk_buf_free(bmet); chonk_buf_free(bind);
            chonk_buf_free(bge);  chonk_buf_free(bgs);  chonk_buf_free(bgc);  chonk_buf_free(bgp);
            chonk_buf_free(ball); chonk_buf_free(ba);   chonk_buf_free(bb);   chonk_buf_free(bc);
        }

        /* R4-5: Native FP32 linear_f32_gemm (T=37) + gdp_step_oct (T=20, V=96) memcmp==0 */
        {
            const uint32_t FT = 37u, FN = 512u, FK = 256u;
            chonk_metal_buffer *fx = chonk_buf_new(ctx, FT * FK * sizeof(float));
            chonk_metal_buffer *fw = chonk_buf_new(ctx, FN * FK * sizeof(float));
            chonk_metal_buffer *fy = chonk_buf_new(ctx, FT * FN * sizeof(float));
            float *fxp = (float *)chonk_buf_ptr(fx), *fwp = (float *)chonk_buf_ptr(fw);
            for (uint32_t i = 0; i < FT * FK; i++) fxp[i] = frand() * 0.5f;
            for (uint32_t i = 0; i < FN * FK; i++) fwp[i] = frand() * 0.5f;
            cmd = chonk_metal_cmd_begin(ctx, true);
            assert(chonk_ops_linear_f32(ops, cmd, arg(fx), arg(fw), arg(fy), FT, FN, FK));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);
            float fmd = 0.0f;
            const float *fyp = (const float *)chonk_buf_ptr(fy);
            for (uint32_t t = 0; t < FT; t++) {
                for (uint32_t n = 0; n < FN; n++) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < FK; k++) acc += (double)fxp[t * FK + k] * (double)fwp[n * FK + k];
                    float d = fabsf(fyp[t * FN + n] - (float)acc);
                    if (d > fmd) fmd = d;
                }
            }
            assert(fmd < 5e-5f);
            chonk_buf_free(fx); chonk_buf_free(fw); chonk_buf_free(fy);

            const uint32_t OT = 20u, OH = 4u, OD = 128u, OV = 96u, OR = 3u;
            const uint32_t OC = OH * (OD + OR * (OD + OV));
            chonk_metal_buffer *omx = chonk_buf_new(ctx, OT * OC * sizeof(float));
            chonk_metal_buffer *oal = chonk_buf_new(ctx, OT * OH * sizeof(float));
            chonk_metal_buffer *obe = chonk_buf_new(ctx, OT * OH * OR * sizeof(float));
            chonk_metal_buffer *oga = chonk_buf_new(ctx, OT * OH * OV * sizeof(float));
            chonk_metal_buffer *osa = chonk_buf_new(ctx, OH * sizeof(float));
            chonk_metal_buffer *odt = chonk_buf_new(ctx, OH * sizeof(float));
            chonk_metal_buffer *osn = chonk_buf_new(ctx, OH * OV * sizeof(float));
            chonk_metal_buffer *os1 = chonk_buf_new(ctx, OH * OV * OD * sizeof(float));
            chonk_metal_buffer *os2 = chonk_buf_new(ctx, OH * OV * OD * sizeof(float));
            chonk_metal_buffer *oo1 = chonk_buf_new(ctx, OT * OH * OV * sizeof(float));
            chonk_metal_buffer *oo2 = chonk_buf_new(ctx, OT * OH * OV * sizeof(float));
            for (uint32_t i = 0; i < OT * OC; i++) ((float *)chonk_buf_ptr(omx))[i] = frand() * 0.3f;
            for (uint32_t i = 0; i < OT * OH; i++) ((float *)chonk_buf_ptr(oal))[i] = frand();
            for (uint32_t i = 0; i < OT * OH * OR; i++) ((float *)chonk_buf_ptr(obe))[i] = frand();
            for (uint32_t i = 0; i < OT * OH * OV; i++) ((float *)chonk_buf_ptr(oga))[i] = frand();
            for (uint32_t i = 0; i < OH; i++) { ((float *)chonk_buf_ptr(osa))[i] = -0.5f; ((float *)chonk_buf_ptr(odt))[i] = frand(); }
            for (uint32_t i = 0; i < OH * OV; i++) ((float *)chonk_buf_ptr(osn))[i] = 1.0f + 0.1f * frand();
            for (uint32_t i = 0; i < OH * OV * OD; i++) {
                float v = frand() * 0.1f;
                ((float *)chonk_buf_ptr(os1))[i] = v;
                ((float *)chonk_buf_ptr(os2))[i] = v;
            }
            cmd = chonk_metal_cmd_begin(ctx, true);
            assert(chonk_ops_gdp_step(ops, cmd, arg(omx), arg(oal), arg(obe), arg(oga),
                                      arg(osa), arg(odt), arg(osn), arg(os1), arg(oo1),
                                      OT, OH, OD, OV, OR, 1e-5f));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);
            for (uint32_t t = 0; t < OT; t++) {
                chonk_metal_buf_arg_t mt = { omx, (size_t)t * OC * sizeof(float) };
                chonk_metal_buf_arg_t at = { oal, (size_t)t * OH * sizeof(float) };
                chonk_metal_buf_arg_t bt = { obe, (size_t)t * OH * OR * sizeof(float) };
                chonk_metal_buf_arg_t gt = { oga, (size_t)t * OH * OV * sizeof(float) };
                chonk_metal_buf_arg_t ot = { oo2, (size_t)t * OH * OV * sizeof(float) };
                cmd = chonk_metal_cmd_begin(ctx, true);
                assert(chonk_ops_gdp_step(ops, cmd, mt, at, bt, gt,
                                          arg(osa), arg(odt), arg(osn), arg(os2), ot,
                                          1u, OH, OD, OV, OR, 1e-5f));
                assert(chonk_metal_cmd_commit_sync(cmd, NULL));
                chonk_metal_cmd_free(cmd);
            }
            assert(memcmp(chonk_buf_ptr(oo1), chonk_buf_ptr(oo2), OT * OH * OV * sizeof(float)) == 0);
            assert(memcmp(chonk_buf_ptr(os1), chonk_buf_ptr(os2), OH * OV * OD * sizeof(float)) == 0);
            printf("  r4-5  (FP16 moe_mid BM=64/32/16, linear_f32_gemm=%.2e, gdp_step_oct memcmp==0)\n", fmd);
            chonk_buf_free(omx); chonk_buf_free(oal); chonk_buf_free(obe); chonk_buf_free(oga);
            chonk_buf_free(osa); chonk_buf_free(odt); chonk_buf_free(osn);
            chonk_buf_free(os1); chonk_buf_free(os2); chonk_buf_free(oo1); chonk_buf_free(oo2);
        }

        /* R6-1: Fused conv1d_silu + chunk-wise Metal 4 TC GDP (BC=16, R=3, M=48):
         * verify both multi-super-block (T=33) and single-super-block (T=97)
         * against gdp_conv1d_silu + gdp_step with non-zero initial conv_state & S! */
        {
            const uint32_t GH = 4u, GD = 128u, GV = 64u, GR = 3u;
            const uint32_t GC = GH * (GD + GR * (GD + GV));
            const uint32_t test_Ts[2] = { 33u, 97u };
            double worst_cos = 1.0;
            float worst_do = 0.0f, worst_ds = 0.0f;
            for (int ti = 0; ti < 2; ti++) {
                const uint32_t GT = test_Ts[ti];
                const size_t ws_b = (size_t)GT * (size_t)GC * sizeof(float);
                chonk_metal_buffer *gq  = chonk_buf_new(ctx, (size_t)GT * GH * GD * sizeof(float));
                chonk_metal_buffer *gk  = chonk_buf_new(ctx, (size_t)GT * GH * GD * GR * sizeof(float));
                chonk_metal_buffer *gv  = chonk_buf_new(ctx, (size_t)GT * GH * GV * GR * sizeof(float));
                chonk_metal_buffer *gcw = chonk_buf_new(ctx, (size_t)GC * 4u * sizeof(float));
                chonk_metal_buffer *gcs0 = chonk_buf_new(ctx, (size_t)3u * GC * sizeof(float));
                chonk_metal_buffer *gcs1 = chonk_buf_new(ctx, (size_t)3u * GC * sizeof(float));
                chonk_metal_buffer *gmx  = chonk_buf_new(ctx, ws_b);
                chonk_metal_buffer *gws  = chonk_buf_new(ctx, ws_b);
                chonk_metal_buffer *gal  = chonk_buf_new(ctx, (size_t)GT * GH * sizeof(float));
                chonk_metal_buffer *gbe  = chonk_buf_new(ctx, (size_t)GT * GH * GR * sizeof(float));
                chonk_metal_buffer *gga  = chonk_buf_new(ctx, (size_t)GT * GH * GV * sizeof(float));
                chonk_metal_buffer *gsa  = chonk_buf_new(ctx, (size_t)GH * sizeof(float));
                chonk_metal_buffer *gdt  = chonk_buf_new(ctx, (size_t)GH * sizeof(float));
                chonk_metal_buffer *gsn  = chonk_buf_new(ctx, (size_t)GH * GV * sizeof(float));
                chonk_metal_buffer *gst0 = chonk_buf_new(ctx, (size_t)GH * GV * GD * sizeof(float));
                chonk_metal_buffer *gst1 = chonk_buf_new(ctx, (size_t)GH * GV * GD * sizeof(float));
                chonk_metal_buffer *go0  = chonk_buf_new(ctx, (size_t)GT * GH * GV * sizeof(float));
                chonk_metal_buffer *go1  = chonk_buf_new(ctx, (size_t)GT * GH * GV * sizeof(float));
                for (size_t i = 0; i < (size_t)GT * GH * GD; i++) ((float *)chonk_buf_ptr(gq))[i] = frand() * 0.4f;
                for (size_t i = 0; i < (size_t)GT * GH * GD * GR; i++) ((float *)chonk_buf_ptr(gk))[i] = frand() * 0.4f;
                for (size_t i = 0; i < (size_t)GT * GH * GV * GR; i++) ((float *)chonk_buf_ptr(gv))[i] = frand() * 0.4f;
                for (size_t i = 0; i < (size_t)GC * 4u; i++) ((float *)chonk_buf_ptr(gcw))[i] = frand() * 0.5f;
                for (size_t i = 0; i < (size_t)3u * GC; i++) {
                    float v = frand() * 0.3f;
                    ((float *)chonk_buf_ptr(gcs0))[i] = v;
                    ((float *)chonk_buf_ptr(gcs1))[i] = v;
                }
                for (size_t i = 0; i < (size_t)GT * GH; i++) ((float *)chonk_buf_ptr(gal))[i] = frand() - 1.0f;
                for (size_t i = 0; i < (size_t)GT * GH * GR; i++) ((float *)chonk_buf_ptr(gbe))[i] = frand();
                for (size_t i = 0; i < (size_t)GT * GH * GV; i++) ((float *)chonk_buf_ptr(gga))[i] = frand();
                for (uint32_t i = 0; i < GH; i++) {
                    ((float *)chonk_buf_ptr(gsa))[i] = -0.5f - 0.1f * (float)i;
                    ((float *)chonk_buf_ptr(gdt))[i] = -0.8f;
                }
                for (size_t i = 0; i < (size_t)GH * GV; i++) ((float *)chonk_buf_ptr(gsn))[i] = 1.0f + 0.1f * frand();
                for (size_t i = 0; i < (size_t)GH * GV * GD; i++) {
                    float v = frand() * 0.1f;
                    ((float *)chonk_buf_ptr(gst0))[i] = v;
                    ((float *)chonk_buf_ptr(gst1))[i] = v;
                }
                cmd = chonk_metal_cmd_begin(ctx, true);
                assert(chonk_ops_gdp_conv1d_silu(ops, cmd, arg(gq), arg(gk), arg(gv),
                                                 arg(gcs0), arg(gcw), arg(gmx), GT, GH, GD, GV, GR));
                chonk_metal_cmd_barrier(cmd);
                assert(chonk_ops_gdp_step(ops, cmd, arg(gmx), arg(gal), arg(gbe), arg(gga),
                                          arg(gsa), arg(gdt), arg(gsn), arg(gst0), arg(go0),
                                          GT, GH, GD, GV, GR, 1e-5f));
                assert(chonk_metal_cmd_commit_sync(cmd, NULL));
                chonk_metal_cmd_free(cmd);

                cmd = chonk_metal_cmd_begin(ctx, true);
                assert(chonk_ops_gdp_fused_prefill_tc(ops, cmd, arg(gq), arg(gk), arg(gv),
                                                      arg(gcs1), arg(gcw), arg(gal), arg(gbe), arg(gga),
                                                      arg(gsa), arg(gdt), arg(gsn), arg(gst1), arg(go1),
                                                      arg(gws), ws_b, GT, GH, GD, GV, GR, 1e-5f));
                assert(chonk_metal_cmd_commit_sync(cmd, NULL));
                chonk_metal_cmd_free(cmd);

                /* conv_state must be bit-exact (memcmp == 0). */
                assert(memcmp(chonk_buf_ptr(gcs0), chonk_buf_ptr(gcs1), (size_t)3u * GC * sizeof(float)) == 0);

                const float *p0 = (const float *)chonk_buf_ptr(go0);
                const float *p1 = (const float *)chonk_buf_ptr(go1);
                double dp = 0.0, n0 = 0.0, n1 = 0.0;
                float mdo = 0.0f, mds = 0.0f;
                for (size_t i = 0; i < (size_t)GT * GH * GV; i++) {
                    float d = fabsf(p0[i] - p1[i]);
                    if (d > mdo) mdo = d;
                    dp += (double)p0[i] * p1[i];
                    n0 += (double)p0[i] * p0[i];
                    n1 += (double)p1[i] * p1[i];
                }
                const float *s0 = (const float *)chonk_buf_ptr(gst0);
                const float *s1 = (const float *)chonk_buf_ptr(gst1);
                for (size_t i = 0; i < (size_t)GH * GV * GD; i++) {
                    float d = fabsf(s0[i] - s1[i]);
                    if (d > mds) mds = d;
                }
                double cosv = dp / sqrt(n0 * n1);
                if (cosv < worst_cos) worst_cos = cosv;
                if (mdo > worst_do) worst_do = mdo;
                if (mds > worst_ds) worst_ds = mds;
                assert(cosv >= 0.99995);
                assert(mdo < 5e-3f);
                assert(mds < 5e-3f);

                chonk_buf_free(gq); chonk_buf_free(gk); chonk_buf_free(gv); chonk_buf_free(gcw);
                chonk_buf_free(gcs0); chonk_buf_free(gcs1); chonk_buf_free(gmx); chonk_buf_free(gws);
                chonk_buf_free(gal); chonk_buf_free(gbe); chonk_buf_free(gga);
                chonk_buf_free(gsa); chonk_buf_free(gdt); chonk_buf_free(gsn);
                chonk_buf_free(gst0); chonk_buf_free(gst1); chonk_buf_free(go0); chonk_buf_free(go1);
            }
            printf("  r6-1  (fused TC GDP T=33/97: conv_state memcmp==0, cos=%.7f, max_do=%.2e, max_ds=%.2e)\n",
                   worst_cos, worst_do, worst_ds);
        }

        /* R6-4: 1-pass float4 hc_read_rmsnorm + hc_read_rmsnorm_dual (D=3072),
         * 2D float4 hc_write_mix / add_hc_write_mix, compile-time non-ReLU vs ReLU
         * linear_q8_0_act (M=33 & M=65), V=64 zero-barrier gdp_post_norm_v64, and
         * fused moe_weighted_reduce_rmsnorm (D_lat=1024, k=10). */
        {
            const uint32_t TD = 3072u, TT = 17u;
            const float eps = 1e-5f;
            chonk_metal_buffer *bs   = chonk_buf_new(ctx, (size_t)TT * 3u * TD * sizeof(float));
            chonk_metal_buffer *bs2  = chonk_buf_new(ctx, (size_t)TT * 3u * TD * sizeof(float));
            chonk_metal_buffer *bh0  = chonk_buf_new(ctx, 3u * sizeof(float));
            chonk_metal_buffer *bh1  = chonk_buf_new(ctx, 3u * sizeof(float));
            chonk_metal_buffer *bn0  = chonk_buf_new(ctx, TD * sizeof(float));
            chonk_metal_buffer *bn1  = chonk_buf_new(ctx, TD * sizeof(float));
            chonk_metal_buffer *bo0  = chonk_buf_new(ctx, (size_t)TT * TD * sizeof(float));
            chonk_metal_buffer *bo1  = chonk_buf_new(ctx, (size_t)TT * TD * sizeof(float));
            chonk_metal_buffer *bd0  = chonk_buf_new(ctx, (size_t)TT * TD * sizeof(float));
            chonk_metal_buffer *bd1  = chonk_buf_new(ctx, (size_t)TT * TD * sizeof(float));
            chonk_metal_buffer *bmix = chonk_buf_new(ctx, 9u * sizeof(float));
            chonk_metal_buffer *bwr  = chonk_buf_new(ctx, 3u * sizeof(float));

            float *ps = (float *)chonk_buf_ptr(bs);
            float *ps2 = (float *)chonk_buf_ptr(bs2);
            for (size_t i = 0; i < (size_t)TT * 3u * TD; i++) {
                float v = frand();
                ps[i] = v;
                ps2[i] = v;
            }
            for (uint32_t i = 0; i < 3u; i++) {
                ((float *)chonk_buf_ptr(bh0))[i] = 0.25f + 0.1f * frand();
                ((float *)chonk_buf_ptr(bh1))[i] = -0.15f + 0.2f * frand();
                ((float *)chonk_buf_ptr(bwr))[i] = 0.3f + 0.1f * frand();
            }
            for (uint32_t i = 0; i < 9u; i++) ((float *)chonk_buf_ptr(bmix))[i] = 0.2f * frand();
            for (uint32_t i = 0; i < TD; i++) {
                ((float *)chonk_buf_ptr(bn0))[i] = 1.0f + 0.1f * frand();
                ((float *)chonk_buf_ptr(bn1))[i] = 0.9f + 0.15f * frand();
            }

            cmd = chonk_metal_cmd_begin(ctx, true);
            assert(chonk_ops_hc_read_rmsnorm(ops, cmd, arg(bs), arg(bh0), arg(bn0), arg(bo0), TT, TD, eps));
            assert(chonk_ops_hc_read_rmsnorm(ops, cmd, arg(bs), arg(bh1), arg(bn1), arg(bo1), TT, TD, eps));
            assert(chonk_ops_hc_read_rmsnorm_dual(ops, cmd, arg(bs), arg(bh0), arg(bn0), arg(bd0),
                                                  arg(bh1), arg(bn1), arg(bd1), TT, TD, eps));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);

            /* Dual read must match single read bit-for-bit (memcmp == 0)! */
            assert(memcmp(chonk_buf_ptr(bo0), chonk_buf_ptr(bd0), (size_t)TT * TD * sizeof(float)) == 0);
            assert(memcmp(chonk_buf_ptr(bo1), chonk_buf_ptr(bd1), (size_t)TT * TD * sizeof(float)) == 0);

            /* Verify single hc_read_rmsnorm vs CPU FP32 reference. */
            const float *h0p = (const float *)chonk_buf_ptr(bh0);
            const float *n0p = (const float *)chonk_buf_ptr(bn0);
            const float *o0p = (const float *)chonk_buf_ptr(bo0);
            float max_dhc = 0.0f;
            for (uint32_t t = 0; t < TT; t++) {
                double ss = 0.0;
                for (uint32_t d = 0; d < TD; d++) {
                    double v = 0.0;
                    for (uint32_t s = 0; s < 3u; s++) v += (double)h0p[s] * (double)ps[(t * 3u + s) * TD + d];
                    ss += v * v;
                }
                double inv = 1.0 / sqrt(ss / (double)TD + (double)eps);
                for (uint32_t d = 0; d < TD; d++) {
                    double v = 0.0;
                    for (uint32_t s = 0; s < 3u; s++) v += (double)h0p[s] * (double)ps[(t * 3u + s) * TD + d];
                    float ref = (float)(v * inv * (double)n0p[d]);
                    float df = fabsf(o0p[t * TD + d] - ref);
                    if (df > max_dhc) max_dhc = df;
                }
            }
            assert(max_dhc < 1e-5f);

            /* Verify 2D float4 hc_write_mix & add_hc_write_mix vs CPU reference. */
            const float *mixp = (const float *)chonk_buf_ptr(bmix);
            const float *wrp  = (const float *)chonk_buf_ptr(bwr);
            const float *o1p  = (const float *)chonk_buf_ptr(bo1);
            cmd = chonk_metal_cmd_begin(ctx, true);
            assert(chonk_ops_hc_write_mix(ops, cmd, arg(bs), arg(bmix), arg(bwr), arg(bo0), TT, TD));
            chonk_metal_cmd_barrier(cmd);
            assert(chonk_ops_add_hc_write_mix(ops, cmd, arg(bs), arg(bmix), arg(bwr), arg(bo0), arg(bo1), TT, TD));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);

            float max_dwm = 0.0f;
            for (uint32_t t = 0; t < TT; t++) {
                for (uint32_t d = 0; d < TD; d++) {
                    float a[3], b[3], c[3];
                    for (uint32_t s = 0; s < 3u; s++) a[s] = ps2[(t * 3u + s) * TD + d];
                    float sub0 = o0p[t * TD + d];
                    for (uint32_t i = 0; i < 3u; i++) {
                        float v = wrp[i] * sub0;
                        for (uint32_t j = 0; j < 3u; j++) v += mixp[i * 3u + j] * a[j];
                        b[i] = v;
                    }
                    float sub1 = o0p[t * TD + d] + o1p[t * TD + d];
                    for (uint32_t i = 0; i < 3u; i++) {
                        float v = wrp[i] * sub1;
                        for (uint32_t j = 0; j < 3u; j++) v += mixp[i * 3u + j] * b[j];
                        c[i] = v;
                        float df = fabsf(ps[(t * 3u + i) * TD + d] - c[i]);
                        if (df > max_dwm) max_dwm = df;
                    }
                }
            }
            assert(max_dwm < 1e-5f);

            /* Verify V=64 zero-barrier gdp_post_norm_v64 vs CPU reference. */
            const uint32_t GH = 24u, GV = 64u;
            chonk_metal_buffer *bgo = chonk_buf_new(ctx, (size_t)TT * GH * GV * sizeof(float));
            chonk_metal_buffer *bgn = chonk_buf_new(ctx, (size_t)GH * GV * sizeof(float));
            float *go_init = (float *)malloc((size_t)TT * GH * GV * sizeof(float));
            assert(go_init);
            for (size_t i = 0; i < (size_t)TT * GH * GV; i++) {
                go_init[i] = frand();
                ((float *)chonk_buf_ptr(bgo))[i] = go_init[i];
            }
            for (size_t i = 0; i < (size_t)GH * GV; i++) ((float *)chonk_buf_ptr(bgn))[i] = 1.0f + 0.1f * frand();
            cmd = chonk_metal_cmd_begin(ctx, true);
            assert(chonk_ops_gdp_post_norm(ops, cmd, arg(bgo), arg(bgn), TT, GH, 128u, GV, 3u, eps));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);
            float max_dgn = 0.0f;
            const float *gop = (const float *)chonk_buf_ptr(bgo);
            const float *gnp = (const float *)chonk_buf_ptr(bgn);
            for (uint32_t t = 0; t < TT; t++) {
                for (uint32_t h = 0; h < GH; h++) {
                    double ss = 0.0;
                    for (uint32_t v = 0; v < GV; v++) {
                        double x = go_init[(t * GH + h) * GV + v];
                        ss += x * x;
                    }
                    double inv = 1.0 / sqrt(ss / (double)GV + (double)eps);
                    for (uint32_t v = 0; v < GV; v++) {
                        float ref = (float)((double)go_init[(t * GH + h) * GV + v] * inv * (double)gnp[h * GV + v]);
                        float df = fabsf(gop[(t * GH + h) * GV + v] - ref);
                        if (df > max_dgn) max_dgn = df;
                    }
                }
            }
            assert(max_dgn < 1e-5f);
            free(go_init);

            /* Verify fused moe_weighted_reduce_rmsnorm (D_lat=1024, k=10) vs reduce + rmsnorm. */
            const uint32_t DL = 1024u, KK = 10u;
            chonk_metal_buffer *bpl = chonk_buf_new(ctx, (size_t)TT * KK * DL * sizeof(float));
            chonk_metal_buffer *btw = chonk_buf_new(ctx, (size_t)TT * KK * sizeof(float));
            chonk_metal_buffer *bln = chonk_buf_new(ctx, DL * sizeof(float));
            chonk_metal_buffer *bl0 = chonk_buf_new(ctx, (size_t)TT * DL * sizeof(float));
            chonk_metal_buffer *bl1 = chonk_buf_new(ctx, (size_t)TT * DL * sizeof(float));
            for (size_t i = 0; i < (size_t)TT * KK * DL; i++) ((float *)chonk_buf_ptr(bpl))[i] = frand();
            for (size_t i = 0; i < (size_t)TT * KK; i++) ((float *)chonk_buf_ptr(btw))[i] = 0.1f + 0.05f * frand();
            for (uint32_t i = 0; i < DL; i++) ((float *)chonk_buf_ptr(bln))[i] = 1.0f + 0.1f * frand();

            cmd = chonk_metal_cmd_begin(ctx, true);
            assert(chonk_ops_moe_weighted_reduce(ops, cmd, arg(bpl), arg(btw), arg(bl0), TT, KK, DL));
            chonk_metal_cmd_barrier(cmd);
            assert(chonk_ops_rmsnorm(ops, cmd, arg(bl0), arg(bln), arg(bl0), TT, DL, eps));
            assert(chonk_ops_moe_weighted_reduce_rmsnorm(ops, cmd, arg(bpl), arg(btw), arg(bln),
                                                         arg(bl1), TT, KK, DL, eps));
            assert(chonk_metal_cmd_commit_sync(cmd, NULL));
            chonk_metal_cmd_free(cmd);
            float max_dmr = 0.0f;
            const float *pbl0 = (const float *)chonk_buf_ptr(bl0);
            const float *pbl1 = (const float *)chonk_buf_ptr(bl1);
            for (size_t i = 0; i < (size_t)TT * DL; i++) {
                float df = fabsf(pbl0[i] - pbl1[i]);
                if (df > max_dmr) max_dmr = df;
            }
            assert(max_dmr < 1e-5f);

            /* Verify compile-time split linear_q8_0_act (relu=0 vs relu=16, M=33 & M=65). */
            const uint32_t QN = 128u, QK = 128u;
            const uint32_t qMs[2] = { 33u, 65u };
            float max_dq8 = 0.0f, max_dq8_r = 0.0f;
            chonk_metal_buffer *bqw = chonk_buf_new(ctx, (size_t)QN * (QK / 32u) * 34u);
            float *wf = (float *)malloc((size_t)QN * QK * sizeof(float));
            assert(wf);
            for (size_t i = 0; i < (size_t)QN * QK; i++) wf[i] = frand() * 0.5f;
            uint8_t *qw_bytes = (uint8_t *)chonk_buf_ptr(bqw);
            for (uint32_t r = 0; r < QN; r++) {
                for (uint32_t b = 0; b < QK / 32u; b++) {
                    float amax = 0.0f;
                    for (uint32_t j = 0; j < 32u; j++) {
                        float a = fabsf(wf[r * QK + b * 32u + j]);
                        if (a > amax) amax = a;
                    }
                    float sc = amax / 127.0f;
                    uint16_t dh = f32_to_f16(sc);
                    float d = chonk_fp16_to_f32(dh);
                    uint8_t *dst = qw_bytes + ((size_t)r * (QK / 32u) + b) * 34u;
                    memcpy(dst, &dh, 2u);
                    for (uint32_t j = 0; j < 32u; j++) {
                        int q = (d > 0.0f) ? (int)lrintf(wf[r * QK + b * 32u + j] / d) : 0;
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        dst[2u + j] = (uint8_t)(int8_t)q;
                        wf[r * QK + b * 32u + j] = (float)(int8_t)q * d;
                    }
                }
            }
            for (int mi = 0; mi < 2; mi++) {
                const uint32_t QM = qMs[mi];
                chonk_metal_buffer *bqx  = chonk_buf_new(ctx, (size_t)QM * QK * sizeof(float));
                chonk_metal_buffer *bqy0 = chonk_buf_new(ctx, (size_t)QM * QN * sizeof(float));
                chonk_metal_buffer *bqy1 = chonk_buf_new(ctx, (size_t)QM * QN * sizeof(float));
                float *qx = (float *)chonk_buf_ptr(bqx);
                for (size_t i = 0; i < (size_t)QM * QK; i++) qx[i] = frand();
                cmd = chonk_metal_cmd_begin(ctx, true);
                assert(chonk_ops_linear_q8_0_act(ops, cmd, arg(bqx), arg(bqw), arg(bqy0), QM, QN, QK, 0.0f));
                assert(chonk_ops_linear_q8_0_act(ops, cmd, arg(bqx), arg(bqw), arg(bqy1), QM, QN, QK, 16.0f));
                assert(chonk_metal_cmd_commit_sync(cmd, NULL));
                chonk_metal_cmd_free(cmd);
                const float *py0 = (const float *)chonk_buf_ptr(bqy0);
                const float *py1 = (const float *)chonk_buf_ptr(bqy1);
                for (uint32_t m = 0; m < QM; m++) {
                    for (uint32_t n = 0; n < QN; n++) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < QK; k++) acc += qx[m * QK + k] * wf[n * QK + k];
                        float d0 = fabsf(py0[m * QN + n] - acc);
                        float v0 = py0[m * QN + n];
                        float ref1 = 0.0f;
                        if (v0 > 0.0f) {
                            float z = v0 / 16.0f;
                            if (z > 20.0f) z = 20.0f;
                            float r = 16.0f * tanhf(z);
                            ref1 = r * r;
                        }
                        float d1 = fabsf(py1[m * QN + n] - ref1);
                        if (d0 > max_dq8) max_dq8 = d0;
                        if (d1 > max_dq8_r) max_dq8_r = d1;
                    }
                }
                chonk_buf_free(bqx); chonk_buf_free(bqy0); chonk_buf_free(bqy1);
            }
            assert(max_dq8 < 5e-3f);
            assert(max_dq8_r < 5e-5f);
            free(wf);
            chonk_buf_free(bqw);
            chonk_buf_free(bs); chonk_buf_free(bs2); chonk_buf_free(bh0); chonk_buf_free(bh1);
            chonk_buf_free(bn0); chonk_buf_free(bn1); chonk_buf_free(bo0); chonk_buf_free(bo1);
            chonk_buf_free(bd0); chonk_buf_free(bd1); chonk_buf_free(bmix); chonk_buf_free(bwr);
            chonk_buf_free(bgo); chonk_buf_free(bgn);
            chonk_buf_free(bpl); chonk_buf_free(btw); chonk_buf_free(bln); chonk_buf_free(bl0); chonk_buf_free(bl1);
            printf("  r6-4  (HC dual memcmp==0, dhc=%.2e, dwm=%.2e, dgn=%.2e, dmr=%.2e, dq8=%.2e, drelu=%.2e)\n",
                   max_dhc, max_dwm, max_dgn, max_dmr, max_dq8, max_dq8_r);
        }

        chonk_metal_residency_remove(ctx, slab);
        chonk_metal_residency_commit(ctx);
        chonk_buf_free(slab); chonk_buf_free(sptrs); chonk_buf_free(ptab);
        chonk_buf_free(bk); chonk_buf_free(bv); chonk_buf_free(bi);
        chonk_buf_free(bqi); chonk_buf_free(bwi); chonk_buf_free(bsc); chonk_buf_free(btk);
    }

    /* chonk_ops_concat2: [T, D] + [T, D] -> [T, 2D] exact parity vs CPU ref */
    {
        const uint32_t CT = 19u, CD = 73u;
        chonk_metal_buffer *ba = chonk_buf_new(ctx, (size_t)CT * CD * sizeof(float));
        chonk_metal_buffer *bb = chonk_buf_new(ctx, (size_t)CT * CD * sizeof(float));
        chonk_metal_buffer *bo = chonk_buf_new(ctx, (size_t)CT * 2u * CD * sizeof(float));
        assert(ba && bb && bo);
        float *pa = (float *)chonk_buf_ptr(ba);
        float *pb = (float *)chonk_buf_ptr(bb);
        for (size_t i = 0; i < (size_t)CT * CD; i++) {
            pa[i] = frand();
            pb[i] = frand();
        }
        chonk_metal_cmd *ccmd = chonk_metal_cmd_begin(ctx, true);
        assert(chonk_ops_concat2(ops, ccmd, arg(ba), arg(bb), arg(bo), CT, CD));
        assert(chonk_metal_cmd_commit_sync(ccmd, NULL));
        chonk_metal_cmd_free(ccmd);
        const float *po = (const float *)chonk_buf_ptr(bo);
        for (uint32_t t = 0; t < CT; t++) {
            assert(memcmp(po + (size_t)t * (2u * CD),      pa + (size_t)t * CD, CD * sizeof(float)) == 0);
            assert(memcmp(po + (size_t)t * (2u * CD) + CD, pb + (size_t)t * CD, CD * sizeof(float)) == 0);
        }
        chonk_buf_free(ba); chonk_buf_free(bb); chonk_buf_free(bo);
        printf("  concat2 (T=%u D=%u memcmp==0)\n", CT, CD);
    }

    /* Parallel Split-K exact Top-K vs single-TG reference (memcmp==0):
     * covers normal ReLU-like scores, 90% zero ties, 100% identical ties,
     * negative values / -INF, valid_n <= K, and mixed-length slot_pos. */
    {
        const uint32_t PT = 6u, PN = 16384u, PK = 2048u;
        chonk_metal_buffer *bsc   = chonk_buf_new(ctx, (size_t)PT * PN * sizeof(float));
        chonk_metal_buffer *bref  = chonk_buf_new(ctx, (size_t)PT * PK * sizeof(int32_t));
        chonk_metal_buffer *bpar  = chonk_buf_new(ctx, (size_t)PT * PK * sizeof(int32_t));
        chonk_metal_buffer *bspos = chonk_buf_new(ctx, (size_t)PT * sizeof(uint32_t));
        assert(bsc && bref && bpar && bspos);

        float *sc = (float *)chonk_buf_ptr(bsc);
        for (uint32_t i = 0; i < PN; i++) {
            /* Row 0: realistic ReLU-sparse positive scores (60% zeros) */
            float v = frand();
            sc[0u * PN + i] = (v > 0.2f) ? v * 12.0f : 0.0f;
            /* Row 1: 90% exact zero ties + 10% discrete 8-level ties */
            sc[1u * PN + i] = ((i % 10u) == 0u) ? (float)((i * 7u) % 8u) : 0.0f;
            /* Row 2: 100% identical ties (all 0.0f) */
            sc[2u * PN + i] = 0.0f;
            /* Row 3: negative scores, -INF, and positive mix */
            sc[3u * PN + i] = ((i % 17u) == 0u) ? -INFINITY : (frand() * 5.0f);
            /* Row 4: strict ascending ramp (tests top bucket edge) */
            sc[4u * PN + i] = (float)i * 0.001f;
            /* Row 5: valid_n <= K via slot_pos (garbage past slot_pos[5] must be ignored!) */
            sc[5u * PN + i] = (i < 777u) ? (frand() + 1.0f) : 999999.0f;
        }

        /* A) Paged mode (all 6 rows with pos0 = PN - 6 -> valid_n in [PN-5..PN]) */
        const uint32_t test_Ps[3] = { 1u, 16u, 64u };
        for (int pi = 0; pi < 3; pi++) {
            chonk_metal_cmd *tcmd = chonk_metal_cmd_begin(ctx, false);
            assert(chonk_ops_indexer_topk_ref(ops, tcmd, arg(bsc), arg(bref), PN - PT, PT, PN, PK));
            chonk_metal_cmd_barrier(tcmd);
            assert(chonk_ops_indexer_topk_par(ops, tcmd, arg(bsc), arg(bpar), NULL, PN - PT, PT, PN, PK, test_Ps[pi]));
            assert(chonk_metal_cmd_commit_sync(tcmd, NULL));
            chonk_metal_cmd_free(tcmd);
            assert(memcmp(chonk_buf_ptr(bref), chonk_buf_ptr(bpar), (size_t)PT * PK * sizeof(int32_t)) == 0);
        }

        /* B) Ragged slot_pos mode (mixed short/below-K/long with uninitialized tail garbage!) */
        uint32_t spos_vals[6] = { 16383u, 4096u, 2048u, 12000u, 8191u, 776u };
        memcpy(chonk_buf_ptr(bspos), spos_vals, sizeof(spos_vals));
        /* Put huge sentinel values past spos_vals[t] to prove parallel topk never reads past slot_pos[t]! */
        for (uint32_t t = 0; t < PT; t++) {
            for (uint32_t i = spos_vals[t] + 1u; i < PN; i++) {
                sc[t * PN + i] = 1e9f;
            }
        }
        chonk_metal_cmd *scmd = chonk_metal_cmd_begin(ctx, false);
        chonk_metal_buf_arg_t sp_arg = arg(bspos);
        assert(chonk_ops_indexer_topk_par(ops, scmd, arg(bsc), arg(bpar), &sp_arg, 0u, PT, PN, PK, 32u));
        assert(chonk_metal_cmd_commit_sync(scmd, NULL));
        chonk_metal_cmd_free(scmd);
        for (uint32_t t = 0; t < PT; t++) {
            chonk_metal_buf_arg_t row_sc  = { bsc,  (size_t)t * PN * sizeof(float) };
            chonk_metal_buf_arg_t row_ref = { bref, (size_t)t * PK * sizeof(int32_t) };
            chonk_metal_cmd *rcmd = chonk_metal_cmd_begin(ctx, false);
            assert(chonk_ops_indexer_topk_ref(ops, rcmd, row_sc, row_ref, spos_vals[t], 1u, PN, PK));
            assert(chonk_metal_cmd_commit_sync(rcmd, NULL));
            chonk_metal_cmd_free(rcmd);
        }
        assert(memcmp(chonk_buf_ptr(bref), chonk_buf_ptr(bpar), (size_t)PT * PK * sizeof(int32_t)) == 0);

        chonk_buf_free(bsc); chonk_buf_free(bref); chonk_buf_free(bpar); chonk_buf_free(bspos);
        printf("  topk-par (Split-K P=1/16/64 normal+ties+all0+neg+ragged slot_pos memcmp==0)\n");
    }

    printf("test_ops: ALL 44 KERNELS PASSED\n");

    chonk_ops_free(ops);
    chonk_metal_free(ctx);
    return 0;
}
