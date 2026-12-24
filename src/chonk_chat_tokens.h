/*
 * chonk_chat_tokens.h — Isolated escaped control-token constants for
 * Mistral Tekken v15 (NemoChonk-Nano). Kept in one header using hex escapes
 * so no other source/spec file contains raw chat control tokens.
 */
#ifndef CHONK_CHAT_TOKENS_H
#define CHONK_CHAT_TOKENS_H

#define CHONK_TOK_BOS            "\x3c" "s" "\x3e"
#define CHONK_TOK_EOS            "\x3c" "/s" "\x3e"
#define CHONK_TOK_SYS_OPEN       "\x5b" "SYSTEM_PROMPT" "\x5d"
#define CHONK_TOK_SYS_CLOSE      "\x5b" "/SYSTEM_PROMPT" "\x5d"
#define CHONK_TOK_TOOLS_OPEN     "\x5b" "AVAILABLE_TOOLS" "\x5d"
#define CHONK_TOK_TOOLS_CLOSE    "\x5b" "/AVAILABLE_TOOLS" "\x5d"
#define CHONK_TOK_SETTINGS_OPEN  "\x5b" "MODEL_SETTINGS" "\x5d"
#define CHONK_TOK_SETTINGS_CLOSE "\x5b" "/MODEL_SETTINGS" "\x5d"
#define CHONK_TOK_INST_OPEN      "\x5b" "INST" "\x5d"
#define CHONK_TOK_INST_CLOSE     "\x5b" "/INST" "\x5d"
#define CHONK_TOK_THINK_OPEN     "\x5b" "THINK" "\x5d"
#define CHONK_TOK_THINK_CLOSE    "\x5b" "/THINK" "\x5d"
#define CHONK_TOK_TOOL_CALLS     "\x5b" "TOOL_CALLS" "\x5d"
#define CHONK_TOK_ARGS           "\x5b" "ARGS" "\x5d"
#define CHONK_TOK_TRES_OPEN      "\x5b" "TOOL_RESULTS" "\x5d"
#define CHONK_TOK_TRES_CLOSE     "\x5b" "/TOOL_RESULTS" "\x5d"
#define CHONK_TOK_IMG            "\x5b" "IMG" "\x5d"
#define CHONK_TOK_IMG_END        "\x5b" "IMG_END" "\x5d"

#endif /* CHONK_CHAT_TOKENS_H */
