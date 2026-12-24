#ifndef CHONK_TOKENIZER_H
#define CHONK_TOKENIZER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct chonk_tokenizer chonk_tokenizer_t;

/* 4-byte streaming UTF-8 carry buffer for byte-level BPE decoders. */
typedef struct {
    uint8_t buf[4];
    uint8_t len;
} chonk_utf8_carry_t;

/*
 * Create a byte-level GPT-2 / Tekken v15 BPE tokenizer.
 *   tokens:      array of n_vocab NUL-terminated UTF-8 token strings (GPT-2 byte-unicode encoded for normal pieces)
 *   token_types: optional array of n_vocab GGML token types (3 = CONTROL, 4 = USER_DEFINED); NULL if none
 *   merges:      optional array of n_merges "left right" strings; if n_merges == 0, uses vocab-order rank fallback
 *   pre_type:    "tekken-num3" (default) or "tekken"
 */
chonk_tokenizer_t *chonk_tok_create(
    const char *const *tokens,
    const int32_t *token_types,
    uint32_t n_vocab,
    const char *const *merges,
    uint32_t n_merges,
    int32_t bos_id,
    int32_t eos_id,
    const char *pre_type);

void chonk_tok_destroy(chonk_tokenizer_t *tok);

/* Load Tekken v15 / GPT-2 BPE tokenizer directly from a GGUF v3 file header.
 * Returns NULL on error. */
chonk_tokenizer_t *chonk_tok_load_gguf(const char *path);

int32_t chonk_tok_bos_id(const chonk_tokenizer_t *tok);
int32_t chonk_tok_eos_id(const chonk_tokenizer_t *tok);

/*
 * Encode UTF-8 text into token IDs.
 *   parse_special == false: NEVER matches special/control tokens (safe for user/tool data).
 *   parse_special == true:  matches control/user_defined tokens first, then regex+BPE on spans between them.
 * Returns 0 on success, -1 on error / buffer too small (still writes needed count to *out_n when possible).
 */
int chonk_tok_encode(
    const chonk_tokenizer_t *tok,
    const char *text,
    size_t len,
    bool add_bos,
    bool parse_special,
    int32_t *out_ids,
    size_t max_out,
    size_t *out_n);

/*
 * Decode one token ID into raw bytes (reversing GPT-2 byte-to-unicode mapping).
 * Control tokens return *out_len = 0 unless include_special is true.
 * Returns 0 on success, -1 on invalid ID or buffer too small.
 */
int chonk_tok_decode_piece(
    const chonk_tokenizer_t *tok,
    int32_t id,
    bool include_special,
    uint8_t *out,
    size_t max_out,
    size_t *out_len);

/*
 * Push raw decoded bytes through a streaming UTF-8 carry buffer, writing ONLY
 * complete valid UTF-8 sequences to out_valid_utf8 (holding 1-3 trailing partial
 * bytes in carry, replacing invalid lead/continuation bytes with U+FFFD).
 * Returns number of bytes written to out_valid_utf8.
 */
size_t chonk_tok_utf8_stream_push(
    chonk_utf8_carry_t *carry,
    const uint8_t *raw,
    size_t raw_len,
    char *out_valid_utf8,
    size_t max_out);

/* Flush any trailing incomplete UTF-8 sequence in carry as U+FFFD. */
size_t chonk_tok_utf8_stream_flush(
    chonk_utf8_carry_t *carry,
    char *out_valid_utf8,
    size_t max_out);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_TOKENIZER_H */
