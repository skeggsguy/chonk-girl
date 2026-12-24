/*
 * chonk_types.h — chonky-girl core type definitions and exact dequantizers.
 *
 * The inline helpers below are bit-exact ports of the reference implementations
 * in llama.cpp (b13598):
 *   - chonk_fp16_to_f32        <- ggml_compute_fp16_to_fp32 (ggml/src/ggml-impl.h)
 *   - chonk_e8m0_to_f32_half   <- ggml_e8m0_to_fp32_half    (ggml/src/ggml-impl.h)
 *   - chonk_dequant_mxfp4      <- dequantize_row_mxfp4      (ggml/src/ggml-quants.c)
 *   - chonk_dequant_q8_0       <- dequantize_row_q8_0       (ggml/src/ggml-quants.c)
 */

#ifndef CHONK_TYPES_H
#define CHONK_TYPES_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef enum chonk_ggml_type {
    CHONK_TYPE_F32   = 0,
    CHONK_TYPE_F16   = 1,
    CHONK_TYPE_Q8_0  = 8,
    CHONK_TYPE_BF16  = 30,
    CHONK_TYPE_MXFP4 = 39,
} chonk_ggml_type;

/* Q8_0: 32 elements per 34-byte block (fp16 scale + 32 int8 quants). */
typedef struct chonk_block_q8_0 {
    uint16_t d;      /* float16 scale */
    int8_t   qs[32]; /* 32 quantized values */
} chonk_block_q8_0;

_Static_assert(sizeof(chonk_block_q8_0) == 34, "chonk_block_q8_0 must be 34 bytes");

/* MXFP4: 32 elements per 17-byte block (E8M0 shared scale + 32 FP4 nibbles,
 * two per byte: low nibble first, then high nibble 16 positions later). */
typedef struct chonk_block_mxfp4 {
    uint8_t e;       /* E8M0 shared exponent */
    uint8_t qs[16];  /* 32 FP4 (E2M1) nibbles packed 2 per byte */
} chonk_block_mxfp4;

_Static_assert(sizeof(chonk_block_mxfp4) == 17, "chonk_block_mxfp4 must be 17 bytes");

static inline float chonk_f32_from_bits(uint32_t w) {
    float f;
    memcpy(&f, &w, sizeof(f));
    return f;
}

static inline uint32_t chonk_f32_to_bits(float f) {
    uint32_t w;
    memcpy(&w, &f, sizeof(w));
    return w;
}

/* Bit-exact port of ggml_compute_fp16_to_fp32 (branchless, handles denormals). */
static inline float chonk_fp16_to_f32(uint16_t h) {
    const uint32_t w = (uint32_t)h << 16;
    const uint32_t sign = w & UINT32_C(0x80000000);
    const uint32_t two_w = w + w;

    const uint32_t exp_offset = UINT32_C(0xE0) << 23;
    const float exp_scale = 0x1.0p-112f;
    const float normalized_value =
        chonk_f32_from_bits((two_w >> 4) + exp_offset) * exp_scale;

    const uint32_t magic_mask = UINT32_C(126) << 23;
    const float magic_bias = 0.5f;
    const float denormalized_value =
        chonk_f32_from_bits((two_w >> 17) | magic_mask) - magic_bias;

    const uint32_t denormalized_cutoff = UINT32_C(1) << 27;
    const uint32_t result = sign |
        (two_w < denormalized_cutoff
            ? chonk_f32_to_bits(denormalized_value)
            : chonk_f32_to_bits(normalized_value));
    return chonk_f32_from_bits(result);
}

/* Bit-exact port of ggml_e8m0_to_fp32_half: returns 0.5 * 2^(x - 127),
 * i.e. the scale that pairs with the doubled E2M1 kvalues table. */
static inline float chonk_e8m0_to_f32_half(uint8_t x) {
    uint32_t bits;

    if (x < 2) {
        /* 0x00200000 = 2^(-128), 0x00400000 = 2^(-127) */
        bits = UINT32_C(0x00200000) << x;
    } else {
        /* 0.5 * 2^(x-127) = 2^(x-128) = normalized with exponent (x-1) */
        bits = (uint32_t)(x - 1) << 23;
    }

    /* Note: NaNs are not handled here (matches upstream). */
    return chonk_f32_from_bits(bits);
}

/* E2M1 values, doubled (shared by MXFP4/NVFP4 in ggml: kvalues_fp4). */
static const int8_t chonk_kvalues_mxfp4[16] = {
     0,  1,  2,  3,  4,  6,  8, 12,
     0, -1, -2, -3, -4, -6, -8,-12,
};

/* Dequantize n MXFP4 elements (n must be a multiple of 32; trailing partial
 * blocks are not processed). Port of dequantize_row_mxfp4. */
static inline void chonk_dequant_mxfp4(const void *src, float *dst, size_t n) {
    const chonk_block_mxfp4 *blocks = (const chonk_block_mxfp4 *)src;
    const size_t nb = n / 32;

    for (size_t i = 0; i < nb; i++) {
        const float d = chonk_e8m0_to_f32_half(blocks[i].e);
        float *out = dst + i * 32;
        for (size_t j = 0; j < 16; j++) {
            const int8_t x0 = chonk_kvalues_mxfp4[blocks[i].qs[j] & 0x0F];
            const int8_t x1 = chonk_kvalues_mxfp4[blocks[i].qs[j] >> 4];
            out[j]      = (float)x0 * d;
            out[j + 16] = (float)x1 * d;
        }
    }
}

/* Dequantize n Q8_0 elements (n must be a multiple of 32; trailing partial
 * blocks are not processed). Port of dequantize_row_q8_0. */
static inline void chonk_dequant_q8_0(const void *src, float *dst, size_t n) {
    const chonk_block_q8_0 *blocks = (const chonk_block_q8_0 *)src;
    const size_t nb = n / 32;

    for (size_t i = 0; i < nb; i++) {
        const float d = chonk_fp16_to_f32(blocks[i].d);
        float *out = dst + i * 32;
        for (int j = 0; j < 32; j++) {
            out[j] = (float)blocks[i].qs[j] * d;
        }
    }
}

#endif /* CHONK_TYPES_H */