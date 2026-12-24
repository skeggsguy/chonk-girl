// capture_goldens.cpp — surgical golden reference capture for NemoChonk.
//
// Standalone C++17 tool linking against the reference llama.cpp engine
// (libllama, libllama-common, libggml, libggml-base). It loads a NemoChonk
// GGUF, evaluates one golden prompt while observing the compute graph through
// a llama_context_params::cb_eval callback (ggml_backend_sched eval hook), and
// writes compact golden artifacts to an output directory:
//
//   tensors.bin           binary archive of the checkpoint tensors captured
//                         during the FIRST prompt evaluation pass only
//   manifest.json         description of tensors.bin (names, types, shapes)
//   prompt_tokens.json    golden prompt token ids + decoded pieces
//   greedy_tokens.json    greedy (argmax) generated token ids + text
//   logits_pos_last.bin   raw FP32 logits: last prompt token + generated positions
//   logits_top16.json     top-16 candidates per captured logits row
//   tokenizer_probes.json six tokenizer probe strings with ids + pieces
//   chat_templates.json   four OAI-compat requests -> exact rendered prompts
//
// Usage:
//   capture-goldens --help
//   capture-goldens --model <path> --out <dir> [--n-gen <N>] [--moe-cache-mib <N>]

// The upstream jinja headers carry unused static helpers; keep -Werror clean
// for this translation unit by scoping the suppression to the includes only.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#include "chat.h"
#pragma GCC diagnostic pop

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using json = nlohmann::json;

namespace {

// ---------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------

struct options {
    std::string   model_path;
    std::string   out_dir;
    int           n_gen         = 64;   // greedy tokens to generate
    uint64_t      moe_cache_mib = 0;    // 0 = disabled (llama_context_params::moe_cache_size)
    bool          help          = false;
};

void print_usage(FILE * out, const char * prog) {
    std::fprintf(out,
        "%s — surgical golden reference capture for NemoChonk (llama.cpp cb_eval)\n"
        "\n"
        "Usage:\n"
        "  %s --help\n"
        "  %s --model <path> --out <dir> [--n-gen <N>] [--moe-cache-mib <N>]\n"
        "\n"
        "Options:\n"
        "  --help               Print this usage and exit 0 (no model is loaded).\n"
        "  --model <path>       Path to NemoChonk GGUF shard 1 (split models are\n"
        "                       resolved automatically from the shard naming).\n"
        "  --out <dir>          Output directory for the golden files (created if missing).\n"
        "  --n-gen <N>          Number of greedy tokens to generate (default: 64).\n"
        "  --moe-cache-mib <N>  Size in MiB of the device expert cache for MoE experts kept\n"
        "                       in host memory (llama_context_params::moe_cache_size;\n"
        "                       default 0 = disabled). Layers use the default full GPU\n"
        "                       offload (n_gpu_layers = -1, Metal on Apple silicon).\n"
        "\n"
        "Outputs written to <out>:\n"
        "  tensors.bin, manifest.json, prompt_tokens.json, greedy_tokens.json,\n"
        "  logits_pos_last.bin, logits_top16.json, tokenizer_probes.json,\n"
        "  chat_templates.json\n",
        prog, prog, prog);
}

int64_t parse_int_arg(const std::string & text, const char * flag) {
    errno = 0;
    char * end = nullptr;
    const long long v = std::strtoll(text.c_str(), &end, 10);
    if (end == nullptr || *end != '\0' || errno != 0) {
        throw std::runtime_error(std::string("invalid value for ") + flag + ": " + text);
    }
    if (v < 0) {
        throw std::runtime_error(std::string("negative value for ") + flag + ": " + text);
    }
    if (v > INT32_MAX) {
        throw std::runtime_error(std::string("value out of range for ") + flag + ": " + text);
    }
    return static_cast<int64_t>(v);
}

options parse_args(int argc, char ** argv) {
    options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto next_arg = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + flag);
            }
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            opts.help = true;
        } else if (arg == "--model") {
            opts.model_path = next_arg("--model");
        } else if (arg == "--out") {
            opts.out_dir = next_arg("--out");
        } else if (arg == "--n-gen") {
            opts.n_gen = static_cast<int>(parse_int_arg(next_arg("--n-gen"), "--n-gen"));
        } else if (arg == "--moe-cache-mib") {
            opts.moe_cache_mib = static_cast<uint64_t>(parse_int_arg(next_arg("--moe-cache-mib"), "--moe-cache-mib"));
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    return opts;
}

// ---------------------------------------------------------------------------
// Checkpoint tensor names
//
// Exact names emitted by the NemoChonk graph builder: src/models/nemochonk.cpp
// names "attn_norm"/"l_out"/"indexer_score"/"indexer_top_k" per layer index il
// as "<name>-<il>", plus "result_norm", "result_output" and the graph input
// "inp_embd" (llm_graph_context::build_inp_embd); the generic MoE builder in
// src/llama-graph.cpp adds "ffn_moe_probs"/"ffn_moe_topk"/"ffn_moe_weights"
// per layer. Layer 3 is a Shortcut-MoE layer with a lightning indexer, layer
// 39 is the last trunk layer. "embd" is kept as an alternative embedding
// checkpoint name in case a future builder emits it.
// ---------------------------------------------------------------------------

const std::set<std::string> & checkpoint_names() {
    static const std::set<std::string> names = {
        "inp_embd", "embd",
        "attn_norm-0", "attn_norm-1", "attn_norm-2", "attn_norm-3",
        "l_out-0", "l_out-1", "l_out-2", "l_out-3", "l_out-39",
        "ffn_moe_probs-3", "ffn_moe_topk-3", "ffn_moe_weights-3",
        "indexer_score-3", "indexer_top_k-3",
        "result_norm", "result_output",
    };
    return names;
}

// ---------------------------------------------------------------------------
// cb_eval capture (first prompt evaluation pass only)
// ---------------------------------------------------------------------------

struct tensor_record {
    std::string          name;
    int32_t              type;          // enum ggml_type
    int64_t              ne[4];
    std::vector<uint8_t> bytes;
};

struct capture_state {
    int                      pass = 0;       // graph-compute counter; 0 = first prompt pass
    std::set<std::string>    accepted;       // checkpoint names accepted in pass 0
    std::vector<tensor_record> records;      // captured tensors, in capture order
    uint64_t                 total_bytes = 0;
};

// ggml_backend_sched eval callback. When ask == true the scheduler asks
// whether we want to observe the node; when ask == false the node has been
// computed (and its backend synchronized) and we may copy it. Returning false
// at ask == false would cancel graph compute, so we always return true there.
bool eval_cb(ggml_tensor * t, bool ask, void * user_data) {
    capture_state * st = static_cast<capture_state *>(user_data);
    const char * raw_name = ggml_get_name(t);
    const std::string name = raw_name != nullptr ? raw_name : "";
    const bool is_ckpt = checkpoint_names().count(name) != 0;

    if (ask) {
        // Observe checkpoint tensors only, first occurrence only, and only
        // during the first prompt evaluation pass (eval_pass == 0).
        return st->pass == 0 && is_ckpt && st->accepted.insert(name).second;
    }

    // ask == false: copy the tensor bytes to host.
    if (st->pass == 0 && is_ckpt && st->accepted.count(name) != 0) {
        tensor_record rec;
        rec.name = name;
        rec.type = static_cast<int32_t>(t->type);
        for (int i = 0; i < 4; ++i) {
            rec.ne[i] = t->ne[i];
        }
        const size_t nbytes = ggml_nbytes(t);
        rec.bytes.resize(nbytes);
        if (nbytes > 0) {
            ggml_backend_tensor_get(t, rec.bytes.data(), 0, nbytes);
        }
        st->total_bytes += nbytes;
        st->records.push_back(std::move(rec));
    }

    // "result_output" (logits) is the last node of every decode graph: close
    // pass 0 after the first prompt graph so generation passes are never
    // captured.
    if (name == "result_output") {
        st->pass += 1;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Binary archive (tensors.bin)
//
// Layout (all integers little-endian):
//   "CHKG" magic (4 bytes)
//   uint32 tensor count
//   per tensor:
//     uint32 name_len, name bytes
//     int32  ggml_type
//     int64  ne[4]
//     uint64 nbytes
//     raw bytes (nbytes)
// ---------------------------------------------------------------------------

class bin_writer {
  public:
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            buf_.push_back(static_cast<uint8_t>(v >> (8 * i)));
        }
    }
    void i32(int32_t v) {
        u32(static_cast<uint32_t>(v));
    }
    void i64(int64_t v) {
        u64(static_cast<uint64_t>(v));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            buf_.push_back(static_cast<uint8_t>(v >> (8 * i)));
        }
    }
    void bytes(const void * data, size_t n) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        buf_.insert(buf_.end(), p, p + n);
    }
    const std::vector<uint8_t> & data() const {
        return buf_;
    }

  private:
    std::vector<uint8_t> buf_;
};

void write_file(const std::string & path, const void * data, size_t n) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        throw std::runtime_error("cannot open for writing: " + path);
    }
    if (n > 0) {
        f.write(static_cast<const char *>(data), static_cast<std::streamsize>(n));
    }
    f.close();
    if (!f) {
        throw std::runtime_error("write failed: " + path);
    }
}

std::string dump_json(const json & j) {
    // error_handler_t::replace keeps the dump byte-safe for arbitrary token
    // pieces; valid UTF-8 passes through unchanged.
    return j.dump(2, ' ', false, json::error_handler_t::replace);
}

// ---------------------------------------------------------------------------
// Tokenizer helpers
// ---------------------------------------------------------------------------

std::string token_piece(const llama_vocab * vocab, llama_token tok) {
    return common_token_to_piece(vocab, tok, /*special=*/true);
}

json tokens_json(const llama_vocab * vocab, const std::vector<llama_token> & tokens) {
    json arr = json::array();
    for (const llama_token tok : tokens) {
        arr.push_back(json{{"id", tok}, {"piece", token_piece(vocab, tok)}});
    }
    return arr;
}

llama_token argmax_token(const float * logits, int32_t n_vocab) {
    llama_token best = 0;
    float best_value = -INFINITY;
    for (int32_t i = 0; i < n_vocab; ++i) {
        if (logits[i] > best_value) {
            best_value = logits[i];
            best = static_cast<llama_token>(i);
        }
    }
    return best;
}

struct top_entry {
    llama_token id;
    float       value;
};

// Top-k by logit value, sorted descending; ties broken by lower token id.
std::vector<top_entry> top_k_tokens(const float * logits, int32_t n_vocab, int k) {
    std::vector<top_entry> top;
    top.reserve(static_cast<size_t>(k) + 1);
    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        const bool inserted = static_cast<int>(top.size()) < k;
        if (!inserted && v <= top.back().value) {
            continue;
        }
        if (inserted) {
            top.push_back({i, v});
        } else {
            top.back() = {i, v};
        }
        for (size_t j = top.size() - 1; j > 0 && top[j].value > top[j - 1].value; --j) {
            std::swap(top[j], top[j - 1]);
        }
    }
    return top;
}

// ---------------------------------------------------------------------------
// Golden prompt
//
// Realistic coding + prose request (~80-120 tokens), no chat control tags.
// ---------------------------------------------------------------------------

const char * const GOLDEN_PROMPT =
    "I'm building a telemetry logger for an embedded C11 project and I need a "
    "single-producer single-consumer ring buffer that never blocks and never "
    "allocates after init. The producer runs in interrupt context, the "
    "consumer in a normal thread. Explain in plain prose why a relaxed load "
    "is not enough for the index the other thread writes, then show a short "
    "complete C11 snippet of the push and pop functions with the correct "
    "atomics and the cache-line padding you would actually ship.";

// ---------------------------------------------------------------------------
// Tokenizer probes
// ---------------------------------------------------------------------------

struct tokenizer_probe {
    const char * id;
    const char * label;
    std::string  text;
    bool         add_special;
    bool         parse_special;
};

std::vector<tokenizer_probe> tokenizer_probes() {
    return {
        {"ascii_prose", "ASCII prose",
            "The quick brown fox jumps over the lazy dog while the sun sets "
            "behind the quiet harbor.",
            false, true},
        {"c_code", "C code",
            "int main(void) {\n"
            "    int *p = malloc(sizeof(int) * 16);\n"
            "    for (int i = 0; i < 16; i++) { p[i] = i * i; }\n"
            "    free(p);\n"
            "    return 0;\n"
            "}\n",
            false, true},
        {"utf8_emoji", "UTF-8 / emoji",
            "Greetings from Z\u00fcrich \u2014 caf\u00e9, na\u00efve, "
            "\u65e5\u672c\u8a9e\u30c6\u30ad\u30b9\u30c8, "
            "\U0001F680\U0001F996\u2728, \u03a9\u03bc\u03ad\u03b3\u03b1, "
            "\u0438 \u043c\u0438\u0440!",
            false, true},
        {"whitespace_numbers", "whitespace / numbers",
            "  0123456789  -42  3.14159  2.718e-10\n\t\t0x1F  1000000  007  \n",
            false, true},
        {"repeated_word", "long repeated word",
            "buffer buffer buffer buffer buffer buffer buffer buffer buffer "
            "buffer buffer buffer buffer buffer buffer buffer buffer buffer "
            "buffer buffer buffer buffer buffer buffer buffer buffer buffer "
            "buffer buffer buffer buffer buffer buffer buffer buffer buffer "
            "buffer ring",
            false, true},
        // Plain text that resembles special/control tokens: with
        // parse_special = false it must tokenize as ordinary plaintext.
        {"bracket_tags", "brackets/tags resembling special tokens (parse_special = false)",
            "<|begin_of_text|> <|user|> hello <|end_of_text|> <s>[INST] like "
            "</s> [TAG] {\"a\": 1} <real/>",
            false, false},
    };
}

// ---------------------------------------------------------------------------
// Chat template fixtures (OAI-compat requests)
// ---------------------------------------------------------------------------

struct chat_render {
    std::string label;
    bool        enable_thinking;
};

struct chat_fixture {
    std::string             id;
    std::string             note;
    std::string             request_json;   // OAI-compat request: messages [+ tools]
    std::vector<chat_render> renders;
};

std::vector<chat_fixture> chat_fixtures() {
    return {
        {"simple_chat",
            "Single user turn, generation prompt appended.",
            R"JSON({
  "messages": [
    {"role": "user", "content": "In two sentences, explain what a memory-mapped file is and when you would use one."}
  ]
})JSON",
            {{"default", true}}},
        {"system_multi_turn",
            "System prompt plus a multi-turn user/assistant/user history.",
            R"JSON({
  "messages": [
    {"role": "system", "content": "You are a concise senior C++ engineer. Answer in short paragraphs."},
    {"role": "user", "content": "What is the difference between std::unique_ptr and std::shared_ptr?"},
    {"role": "assistant", "content": "unique_ptr owns its object exclusively; shared_ptr shares ownership via reference counting."},
    {"role": "user", "content": "And when would you still pick unique_ptr over shared_ptr?"}
  ]
})JSON",
            {{"default", true}}},
        {"tool_call_turn",
            "Tool definitions plus an assistant tool_call turn and its tool result.",
            R"JSON({
  "messages": [
    {"role": "user", "content": "What is the weather in San Francisco right now?"},
    {"role": "assistant", "content": null, "tool_calls": [
      {"type": "function", "id": "call_wx_0001", "function": {"name": "get_weather", "arguments": "{\"location\": \"San Francisco, CA\", \"unit\": \"celsius\"}"}}
    ]},
    {"role": "tool", "tool_call_id": "call_wx_0001", "content": "{\"temperature_c\": 15.5, \"conditions\": \"foggy\", \"wind_kph\": 12.0}"}
  ],
  "tools": [
    {"type": "function", "function": {
      "name": "get_weather",
      "description": "Get the current weather for a location.",
      "parameters": {
        "type": "object",
        "properties": {
          "location": {"type": "string", "description": "City name, e.g. San Francisco, CA"},
          "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
        },
        "required": ["location"]
      }
    }}
  ]
})JSON",
            {{"default", true}}},
        {"thinking_toggle",
            "Same request rendered with thinking enabled and disabled.",
            R"JSON({
  "messages": [
    {"role": "user", "content": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost? Think it through."}
  ]
})JSON",
            {{"thinking_on", true}, {"thinking_off", false}}},
    };
}

// Fixed clock so templates that embed the current date render deterministically.
constexpr int64_t kFixedNowEpoch = 1767225600; // 2026-01-01T00:00:00Z

json render_fixture(const common_chat_templates * tmpls, const chat_fixture & fx, const chat_render & render) {
    json entry;
    entry["label"]           = render.label;
    entry["enable_thinking"] = render.enable_thinking;
    try {
        const common_json req = common_json::parse(fx.request_json);

        common_chat_templates_inputs inputs;
        inputs.messages             = common_chat_msgs_parse_oaicompat(req.at("messages"));
        if (req.contains("tools")) {
            inputs.tools = common_chat_tools_parse_oaicompat(req.at("tools"));
        }
        inputs.enable_thinking       = render.enable_thinking;
        inputs.add_generation_prompt = true;
        inputs.use_jinja             = true;
        inputs.now                   = std::chrono::system_clock::from_time_t(kFixedNowEpoch);

        const common_chat_params params = common_chat_templates_apply(tmpls, inputs);
        entry["rendered_prompt"] = params.prompt.str();
        entry["rendered_ok"]     = true;
    } catch (const std::exception & e) {
        entry["rendered_ok"] = false;
        entry["error"]       = e.what();
    }
    return entry;
}

// ---------------------------------------------------------------------------
// Model load progress
// ---------------------------------------------------------------------------

bool model_progress_cb(float progress, void * user_data) {
    auto * last = static_cast<int *>(user_data);
    const int pct = static_cast<int>(progress * 100.0f);
    if (pct / 5 != *last / 5) {
        *last = pct;
        std::fprintf(stderr, "[capture-goldens] model load: %3d%%\n", pct);
    }
    return true;
}

// ---------------------------------------------------------------------------
// Main capture run
// ---------------------------------------------------------------------------

int run(const options & opts) {
    const std::filesystem::path out_dir(opts.out_dir);
    std::filesystem::create_directories(out_dir);

    // ---- model: dense staff on Metal GPU, MoE experts streamed via CPU+moe_cache when requested ----
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers          = -1; // all non-overridden layers to Metal GPU
    mparams.progress_callback     = model_progress_cb;
    int progress_last             = -1;
    mparams.progress_callback_user_data = &progress_last;

    static const char * k_moe_pattern = "blk\\.\\d+\\.ffn_(up|down|gate_up|gate)_(ch|)exps";
    llama_model_tensor_buft_override tbo[2] = {
        { k_moe_pattern, ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr }
    };
    if (opts.moe_cache_mib > 0) {
        mparams.tensor_buft_overrides = tbo;
    }

    llama_model * model_raw = llama_model_load_from_file(opts.model_path.c_str(), mparams);
    if (model_raw == nullptr) {
        throw std::runtime_error("failed to load model: " + opts.model_path);
    }
    std::unique_ptr<llama_model, void (*)(llama_model *)> model(model_raw, llama_model_free);

    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // ---- golden prompt tokens ----
    const std::string prompt_text = GOLDEN_PROMPT;
    const std::vector<llama_token> prompt_tokens =
        common_tokenize(vocab, prompt_text, /*add_special=*/true, /*parse_special=*/false);
    const int32_t n_prompt = static_cast<int32_t>(prompt_tokens.size());
    if (n_prompt <= 1) {
        throw std::runtime_error("golden prompt produced too few tokens");
    }

    // ---- context: capture callback + optional MoE expert cache ----
    capture_state cap;
    llama_context_params cparams = llama_context_default_params();
    cparams.cb_eval          = eval_cb;
    cparams.cb_eval_user_data = &cap;
    if (opts.moe_cache_mib > 0) {
        cparams.moe_cache_size = static_cast<size_t>(opts.moe_cache_mib) * 1024u * 1024u;
    }
    cparams.n_ctx = std::max<uint32_t>(2048u, static_cast<uint32_t>(n_prompt) + static_cast<uint32_t>(opts.n_gen) + 64u);

    llama_context * lctx_raw = llama_init_from_model(model.get(), cparams);
    if (lctx_raw == nullptr) {
        throw std::runtime_error("failed to create context");
    }
    std::unique_ptr<llama_context, void (*)(llama_context *)> lctx(lctx_raw, llama_free);

    // ---- prompt evaluation: pass 0 captures the checkpoint tensors ----
    common_batch batch(lctx.get());
    for (int32_t i = 0; i < n_prompt; ++i) {
        batch.add(prompt_tokens[i], i, /*seq_id=*/0, /*output=*/i == n_prompt - 1);
    }
    int32_t rc = llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (rc != 0) {
        throw std::runtime_error("llama_process(prompt) failed: " + std::to_string(rc));
    }

    // Logits rows: row i is the logits at position n_prompt - 1 + i, i.e. the
    // distribution that produced the token at position n_prompt + i. Row 0 is
    // the last prompt token; rows 1.. are the positions of generated tokens.
    std::vector<float> logits_rows;
    logits_rows.reserve(static_cast<size_t>(opts.n_gen + 1) * static_cast<size_t>(n_vocab));
    {
        const float * row = llama_get_logits_ith(lctx.get(), -1); // last output row
        logits_rows.insert(logits_rows.end(), row, row + n_vocab);
    }

    // ---- greedy generation (argmax over raw logits, first-max tie-break) ----
    std::vector<llama_token> gen_tokens;
    std::vector<std::string> gen_pieces;
    const char * stop_reason = "n_gen";
    for (int step = 0; step < opts.n_gen; ++step) {
        const float * row = logits_rows.data() + static_cast<size_t>(step) * static_cast<size_t>(n_vocab);
        const llama_token next = argmax_token(row, n_vocab);
        if (llama_vocab_is_eog(vocab, next)) {
            stop_reason = "eog";
            gen_tokens.push_back(next);
            gen_pieces.push_back(token_piece(vocab, next));
            break;
        }
        gen_tokens.push_back(next);
        gen_pieces.push_back(token_piece(vocab, next));

        // Decode the generated token so the logits row for its position exists.
        batch.clear();
        batch.add(next, n_prompt + step, /*seq_id=*/0, /*output=*/true);
        rc = llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (rc != 0) {
            throw std::runtime_error("llama_process(generate) failed: " + std::to_string(rc));
        }
        const float * gen_row = llama_get_logits_ith(lctx.get(), -1);
        logits_rows.insert(logits_rows.end(), gen_row, gen_row + n_vocab);
    }

    std::string gen_text;
    for (const auto & p : gen_pieces) {
        gen_text += p;
    }

    // ---- tensors.bin + manifest.json ----
    {
        bin_writer w;
        w.bytes("CHKG", 4);
        w.u32(static_cast<uint32_t>(cap.records.size()));
        for (const auto & rec : cap.records) {
            w.u32(static_cast<uint32_t>(rec.name.size()));
            w.bytes(rec.name.data(), rec.name.size());
            w.i32(rec.type);
            for (int i = 0; i < 4; ++i) {
                w.i64(rec.ne[i]);
            }
            w.u64(static_cast<uint64_t>(rec.bytes.size()));
            w.bytes(rec.bytes.data(), rec.bytes.size());
        }
        write_file((out_dir / "tensors.bin").string(), w.data().data(), w.data().size());

        json manifest;
        manifest["tool"]  = "capture_goldens";
        manifest["model"] = opts.model_path;
        manifest["n_vocab"] = n_vocab;
        manifest["capture"] = {
            {"pass", "first prompt evaluation pass only (eval_pass == 0)"},
            {"callback", "llama_context_params::cb_eval via ggml_backend_sched"},
            {"archive", "tensors.bin"},
            {"layout", "CHKG | u32 count | per tensor: u32 name_len, name, i32 ggml_type, i64 ne[4], u64 nbytes, raw bytes (little-endian)"},
            {"selection", "checkpoint tensor names, first occurrence per name"},
        };
        manifest["n_tensors"]   = static_cast<int>(cap.records.size());
        manifest["total_bytes"] = cap.total_bytes;
        json tensors = json::array();
        for (const auto & rec : cap.records) {
            tensors.push_back(json{
                {"name", rec.name},
                {"ggml_type", rec.type},
                {"type_name", ggml_type_name(static_cast<ggml_type>(rec.type))},
                {"ne", json::array({rec.ne[0], rec.ne[1], rec.ne[2], rec.ne[3]})},
                {"nbytes", static_cast<uint64_t>(rec.bytes.size())},
            });
        }
        manifest["tensors"] = tensors;
        const std::string s = dump_json(manifest);
        write_file((out_dir / "manifest.json").string(), s.data(), s.size());
    }

    // ---- prompt_tokens.json ----
    {
        json j;
        j["prompt_text"] = prompt_text;
        j["n_tokens"]    = n_prompt;
        j["tokenize"]    = {{"add_special", true}, {"parse_special", false}};
        j["tokens"]      = tokens_json(vocab, prompt_tokens);
        const std::string s = dump_json(j);
        write_file((out_dir / "prompt_tokens.json").string(), s.data(), s.size());
    }

    // ---- greedy_tokens.json ----
    {
        json j;
        j["n_gen_requested"] = opts.n_gen;
        j["n_generated"]     = static_cast<int>(gen_tokens.size());
        j["stop_reason"]     = stop_reason;
        j["sampling"]        = "greedy argmax over raw logits, first-max tie-break, no penalties";
        j["text"]            = gen_text;
        j["tokens"]          = tokens_json(vocab, gen_tokens);
        const std::string s = dump_json(j);
        write_file((out_dir / "greedy_tokens.json").string(), s.data(), s.size());
    }

    // ---- logits_pos_last.bin: raw FP32 rows, little-endian ----
    {
        const size_t nbytes = logits_rows.size() * sizeof(float);
        write_file((out_dir / "logits_pos_last.bin").string(), logits_rows.data(), nbytes);
    }

    // ---- logits_top16.json ----
    {
        json j;
        j["n_vocab"] = n_vocab;
        j["note"] = "row i is the logits at position n_prompt - 1 + i (the distribution that produced the token at position n_prompt + i); row 0 = last prompt token";
        j["n_rows"] = static_cast<int>(logits_rows.size()) / n_vocab;
        j["rows"]   = json::array();
        const int n_rows = static_cast<int>(logits_rows.size()) / n_vocab;
        for (int r = 0; r < n_rows; ++r) {
            const float * row = logits_rows.data() + static_cast<size_t>(r) * static_cast<size_t>(n_vocab);
            json entry;
            entry["index"]    = r;
            entry["position"] = n_prompt - 1 + r;
            entry["produces_token"] = r < static_cast<int>(gen_tokens.size())
                ? json(gen_tokens[static_cast<size_t>(r)])
                : json(nullptr);
            json top = json::array();
            for (const auto & e : top_k_tokens(row, n_vocab, 16)) {
                top.push_back(json{{"id", e.id}, {"logit", e.value}, {"piece", token_piece(vocab, e.id)}});
            }
            entry["top"] = top;
            j["rows"].push_back(std::move(entry));
        }
        const std::string s = dump_json(j);
        write_file((out_dir / "logits_top16.json").string(), s.data(), s.size());
    }

    // ---- tokenizer_probes.json ----
    {
        json j;
        j["note"] = "probes 1-5 use parse_special=true (default parsing); probe 6 uses parse_special=false over tag-like plaintext";
        j["probes"] = json::array();
        for (const auto & probe : tokenizer_probes()) {
            const std::vector<llama_token> toks =
                common_tokenize(vocab, probe.text, probe.add_special, probe.parse_special);
            json entry;
            entry["id"]            = probe.id;
            entry["label"]         = probe.label;
            entry["text"]          = probe.text;
            entry["add_special"]   = probe.add_special;
            entry["parse_special"] = probe.parse_special;
            entry["n_tokens"]      = static_cast<int>(toks.size());
            entry["tokens"]        = tokens_json(vocab, toks);
            j["probes"].push_back(std::move(entry));
        }
        const std::string s = dump_json(j);
        write_file((out_dir / "tokenizer_probes.json").string(), s.data(), s.size());
    }

    // ---- chat_templates.json ----
    {
        json j;
        j["note"] = "exact rendered prompts via common_chat_templates_apply; fixed clock 2026-01-01T00:00:00Z for deterministic rendering";
        j["fixed_now_epoch"] = kFixedNowEpoch;
        j["render_flags"]    = {{"add_generation_prompt", true}, {"use_jinja", true}, {"add_bos", false}, {"add_eos", false}};
        j["fixtures"]        = json::array();
        try {
            const common_chat_templates_ptr tmpls =
                common_chat_templates_init(model.get(), /*chat_template_override=*/"", /*bos_token_override=*/"", /*eos_token_override=*/"");
            j["template_source"]          = common_chat_templates_source(tmpls.get());
            j["supports_enable_thinking"] = common_chat_templates_support_enable_thinking(tmpls.get());
            for (const auto & fx : chat_fixtures()) {
                json entry;
                entry["id"]    = fx.id;
                entry["note"]  = fx.note;
                entry["request"] = json::parse(fx.request_json);
                entry["renders"] = json::array();
                for (const auto & render : fx.renders) {
                    entry["renders"].push_back(render_fixture(tmpls.get(), fx, render));
                }
                j["fixtures"].push_back(std::move(entry));
            }
        } catch (const std::exception & e) {
            j["error"] = e.what();
        }
        const std::string s = dump_json(j);
        write_file((out_dir / "chat_templates.json").string(), s.data(), s.size());
    }

    // ---- summary ----
    std::fprintf(stdout,
        "[capture-goldens] done: %zu checkpoint tensors (%.2f MiB) in tensors.bin\n"
        "[capture-goldens] prompt: %d tokens; generated: %zu tokens (stop: %s)\n"
        "[capture-goldens] logits rows: %d (n_vocab = %d)\n"
        "[capture-goldens] outputs in: %s\n",
        cap.records.size(), static_cast<double>(cap.total_bytes) / (1024.0 * 1024.0),
        n_prompt, gen_tokens.size(), stop_reason,
        static_cast<int>(logits_rows.size()) / std::max<int32_t>(n_vocab, 1), n_vocab,
        opts.out_dir.c_str());
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    options opts;
    try {
        opts = parse_args(argc, argv);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "capture-goldens: %s\n", e.what());
        print_usage(stderr, argv[0]);
        return 2;
    }
    if (opts.help) {
        print_usage(stdout, argv[0]);
        return 0;
    }
    if (opts.model_path.empty() || opts.out_dir.empty()) {
        std::fprintf(stderr, "capture-goldens: --model and --out are required\n");
        print_usage(stderr, argv[0]);
        return 2;
    }
    try {
        return run(opts);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "capture-goldens: %s\n", e.what());
        return 1;
    }
}