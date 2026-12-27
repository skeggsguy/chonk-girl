# Agent Setup Guide — `chonk-girl`

This file is designed to be read directly by an AI coding agent (or a human) to download the required **NemoChonk-Nano-95B-A7B-Preview** GGUF files, build **`chonk-girl`**, verify correctness, and start the server on Apple Silicon (M5 / Metal 4 / macOS 26+).

> **Target hardware:** **Apple Silicon M5-family Mac only** (`Apple10` GPU) running **macOS 26.0+ (Tahoe / Metal 4)**. M1–M4 Macs and older macOS releases are rejected at deploy and startup time. Tested on Mac mini M5 Pro (64 GiB unified memory, NVMe / Thunderbolt SSD); automatically sizes its RAM expert desk (`30 GiB` on 64 GiB) to keep **> 20 GiB RAM free**.

---

## 1. Prerequisites

Check that Xcode Command Line Tools (full Xcode is **not** required), `pcre2`, `json-c`, `jq`, and `hf` (or `huggingface-cli`) are installed:

```bash
xcode-select -p || xcode-select --install
brew install pcre2 json-c jq
brew install huggingface-cli             # or: uv tool install huggingface_hub
```

Verify macOS 26+ and Apple M5 / Metal 4 support:

```bash
sw_vers -productVersion
sysctl -n machdep.cpu.brand_string
system_profiler SPDisplaysDataType | grep -iE "Chipset|Metal"
```

---

## 2. Choose Storage Paths

Pick a fast SSD directory with **≥ 80 GiB free** (60 GiB for model files + up to 20 GiB for the optional L2 cold session cache shelf):

```bash
export CHONK_MODEL_DIR="${CHONK_MODEL_DIR:-$HOME/models/NemoChonk-Nano-95B-A7B-Preview-GGUF}"
export CHONK_SHELF_DIR="${CHONK_SHELF_DIR:-$HOME/shelf/chonk-girl}"
mkdir -p "$CHONK_MODEL_DIR" "$CHONK_SHELF_DIR"
```

*(Tip: an external Thunderbolt NVMe SSD works great — `chonk-girl` uses `F_NOCACHE` direct `pread` so macOS page cache bloat never triggers swap. If you have a second SSD, copying shard 1 onto it and passing `--mirror <path>` speeds up cold expert streaming by ~1.6×.)*

---

## 3. Download the Model Files (~60.3 GiB total)

Download the exact GGUF files from **[`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)** on Hugging Face:

1. **Main model — UD-Q4_K_XL (2 shards, 53.38 GiB, native MXFP4 MoE experts):**
   - `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (49.52 GiB)
   - `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` (3.86 GiB)
2. **Native MTP speculative head (optional, recommended — 3.53 GiB, +37% solo decode speed):**
   - `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`
3. **Pixtral 30-layer ViT vision encoder (optional, lazy-loaded = 0 MiB idle — 3.38 GiB):**
   - `mmproj-BF16.gguf`

Run (substitute `huggingface-cli download` if your install provides that command name instead of `hf`):

```bash
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --include "UD-Q4_K_XL/*" \
  --include "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
  --include "mmproj-BF16.gguf" \
  --local-dir "$CHONK_MODEL_DIR"
```

---

## 4. Build & Verify

From the repository root:

```bash
make all
make test
```

`make test` runs all **15** Tier-1 unit & contract suites (GGUF parser, Metal 4 runtime, 37 GPU kernels, tokenizer, KV pool, expert desk, L2 shelf, scheduler, chat template renderer, JSON-Schema grammar FSM, vision preprocessor, mock HTTP/SSE server, and swap-gate harness) in ~3 seconds using < 256 MiB RAM. Run `make clean` to wipe build outputs.

Optional commit-pinned deployment snapshot (checks M5 + macOS 26+ compatibility, runs `make test`, freezes binaries + `.metal` shaders + SHA-256 `MANIFEST` + atomic `deploy/live` symlink):

```bash
./scripts/deploy_snapshot.sh
```

Because `chonky-server` and `chonky-cli` resolve shaders relative to their own executable (`../shaders/`, `../../shaders/`, or `CHONK_SHADER_DIR`), `deploy/live/bin/chonky-server` can be launched from any working directory or `launchd` plist.

---

## 5. Run the Server (or Standalone CLI)

Start `chonk-girl` on `127.0.0.1:8080`:

```bash
./build/bin/chonky-server \
  --host 127.0.0.1 \
  --port 8080 \
  --model "$CHONK_MODEL_DIR/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf" \
  --mtp "$CHONK_MODEL_DIR/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
  --mmproj "$CHONK_MODEL_DIR/mmproj-BF16.gguf" \
  --shelf-dir "$CHONK_SHELF_DIR" \
  --shelf-gb 20 \
  --model-id chonk-girl
```

For a quick one-shot prompt without starting the HTTP server, use `chonky-cli`:

```bash
./build/bin/chonky-cli \
  --model "$CHONK_MODEL_DIR/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf" \
  --mtp "$CHONK_MODEL_DIR/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
  --prompt "Explain kqueue on macOS in three sentences." -n 128
```

### Key `chonky-server` CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8080` | Localhost-only bind by default |
| `--model <gguf>` | *(required)* | Shard 1 of the GGUF model (sibling shards auto-discovered) |
| `--mtp <gguf>` | off | Native MTP Layer 40 head (supports both solo `B=1` and batched multi-slot `B>=2`) |
| `--mmproj <gguf>` | off | Pixtral ViT vision encoder (**0 MiB GPU RAM** until first image) |
| `--mirror <gguf>` | off | Byte-identical shard 1 copy on a 2nd SSD for ~1.6× striped expert streaming |
| `--shelf-dir <dir>` | off | L2 SSD cold session cache (internal or external; saves on RAM eviction & `SIGTERM`, `0700`/`0600` perms) |
| `--shelf-gb <N>` | `20` | Hard LRU quota (GiB) for L2 SSD session shelf |
| `--desk-mib <N>` | auto (`30720` on 64 GiB) | Expert RAM desk budget (auto-sized to keep > 20 GiB RAM free) |
| `--no-utility-lane` | enabled | Disables the dedicated 6th slot (`60K` `X-Lane: utility`) |
| `--cors-origin <orig>` | off | Opt-in `Access-Control-Allow-Origin` header for local browser UIs (disabled by default) |
| `--model-id <name>` | `NemoChonk-Nano-95B-A7B-Preview` | Model ID advertised by `/v1/models` and responses |

---

## 6. Smoke-Test the Running Server

```bash
# 1. Health & slots (5 x 400K main + 1 x 60K utility)
curl -s http://127.0.0.1:8080/health | jq .
curl -s http://127.0.0.1:8080/slots | jq .

# 2. OpenAI-compatible chat completion
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "chonk-girl",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "reasoning_effort": "low",
    "max_tokens": 64
  }' | jq .

# 3. Anthropic Messages API (with thinking + utility lane header)
curl -s http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "X-Lane: utility" \
  -d '{
    "model": "chonk-girl",
    "messages": [{"role": "user", "content": "Classify as bug or feature: fix crash on startup."}],
    "max_tokens": 64
  }' | jq .
```

*(If `jq` is not installed, replace `| jq .` with `| python3 -m json.tool`.)*

---

## 7. Client Configuration Examples

> **Auth & model-name note:** `chonky-server` is a personal localhost server — API key authentication is not currently supported (any placeholder `apiKey` / `ANTHROPIC_AUTH_TOKEN` is accepted, and incoming `model` names route to the loaded model). If accessing over a network from another device, serve behind **[Tailscale](https://tailscale.com/)** rather than exposing the port directly.

### OpenCode (`opencode.json`)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "chonk-girl": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Chonk Girl (Local)",
      "options": {
        "baseURL": "http://127.0.0.1:8080/v1",
        "apiKey": "local"
      },
      "models": {
        "chonk-girl": {
          "name": "Chonk Girl (NemoChonk 95B)",
          "limit": { "context": 409600, "output": 32000 }
        }
      }
    }
  }
}
```

- Supports `reasoning_effort`: `low` / `high` / `max`, incremental tool-call streaming, and `X-Lane: utility` for fast background tasks.

### Claude Code / Anthropic-Compatible Clients

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8080"
export ANTHROPIC_AUTH_TOKEN="local"
export ANTHROPIC_MODEL="chonk-girl"
claude
```

- Supports SSE streaming (`thinking_delta`, `text_delta`, `input_json_delta`), `thinking: {type: "enabled", budget_tokens: N}`, `tool_use`/`tool_result`, `/v1/messages/count_tokens`, base64 vision images, and `cache_read_input_tokens` (L1 CoW RAM + L2 SSD shelf across restarts).

### Running in the Background (`launchd`)

Use `./scripts/deploy_snapshot.sh` so updates are atomic, then point a `~/Library/LaunchAgents/com.chonk.server.plist` `ProgramArguments` entry at `/path/to/repo/deploy/live/bin/chonky-server` with your `--model` / `--mtp` / `--mmproj` / `--shelf-dir` flags and `<key>KeepAlive</key><true/>`. On `SIGTERM`, `chonky-server` flushes active L1 sessions cleanly to `--shelf-dir`.
