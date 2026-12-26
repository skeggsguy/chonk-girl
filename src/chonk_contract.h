/* Pure-C11 server finish-reason and error-response contract. */
#ifndef CHONK_CONTRACT_H
#define CHONK_CONTRACT_H

#include "chonk_scheduler.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifndef CHONK_FINISH_CAUSE_DEFINED
#define CHONK_FINISH_CAUSE_DEFINED
typedef enum chonk_finish_cause {
    CHONK_CAUSE_NONE = 0,
    CHONK_CAUSE_PROMPT_TOO_LONG = 1,
    CHONK_CAUSE_KV_EXHAUSTED = 2,
    CHONK_CAUSE_FORWARD_FAILED = 3,
    CHONK_CAUSE_IMAGE_FAILED = 4,
    CHONK_CAUSE_OOM = 5
} chonk_finish_cause_t;
#endif

typedef struct chonk_contract_error_info {
    int http_status;
    const char *http_reason;
    const char *oai_type;
    const char *anth_type;
    const char *code;
    const char *message;
} chonk_contract_error_info_t;

const char *chonk_contract_openai_finish_reason(chonk_finish_reason_t reason,
                                                bool has_tool_calls);
const char *chonk_contract_anthropic_stop_reason(chonk_finish_reason_t reason,
                                                 bool has_tool_use,
                                                 bool matched_stop_seq);

chonk_contract_error_info_t chonk_contract_cause_info(chonk_finish_cause_t cause);

/* Formatters return bytes excluding the NUL, or 0 if buf is NULL or cap is
 * insufficient. On a capacity failure with cap > 0, buf[0] is set to NUL. */
size_t chonk_contract_format_openai_error(char *buf, size_t cap,
                                          const char *type, const char *code,
                                          const char *message);
size_t chonk_contract_format_anthropic_error(char *buf, size_t cap,
                                             const char *type,
                                             const char *message);
size_t chonk_contract_format_openai_ctx_error(char *buf, size_t cap,
                                              uint32_t n_prompt,
                                              uint32_t max_ctx);
size_t chonk_contract_format_anthropic_ctx_error(char *buf, size_t cap,
                                                 uint32_t n_prompt,
                                                 uint32_t max_ctx);
size_t chonk_contract_format_openai_sse_error(char *buf, size_t cap,
                                              chonk_finish_cause_t cause,
                                              const char *detail);
size_t chonk_contract_format_anthropic_sse_error(char *buf, size_t cap,
                                                 chonk_finish_cause_t cause,
                                                 const char *detail);

#ifdef __cplusplus
}
#endif

#endif /* CHONK_CONTRACT_H */
