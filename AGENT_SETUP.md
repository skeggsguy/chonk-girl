# Agent Setup Guide — `chonk-girl`

This file is designed to be read directly by an AI coding agent (or a human) to download the required **NemoChonk-Nano-95B-A7B-Preview** GGUF files, build **`chonk-girl`**, verify correctness, and start the production server on Apple Silicon (Metal 4 / macOS).

> **Target hardware:** Apple Silicon Mac with Metal 4 (tested on Mac mini M5 Pro, 64 GiB unified memory, external TB5/NVMe SSD). Automatically sizes its RAM expert desk to keep **≥ 16 GiB RAM free** and **0 MB swap**.

---

## 1. Prerequisites

Check that Xcode Command Line Tools, `pcre2`, `json-c`, and `hf` (or `huggingface-cli`) are installed:

```bash
xcode-select -p || xcode-select --install
brew install pcre2 json-c
pip3 install -U "huggingface_hub[cli]"   # or: uv tool install huggingface_hub
```

Verify Metal 4 support (requires macOS with Apple10 / Metal 4 GPU family):

```bash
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

Download the exact GGUF files from **`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`** on Hugging Face:

1. **Main model — UD-Q4_K_XL (2 shards, 53.38 GiB, native MXFP4 MoE experts):**
   - `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (49.52 GiB)
   - `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` (3.86 GiB)
2. **Native MTP speculative head (optional, recommended — 3.53 GiB, +37% solo decode speed):**
   - `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`
3. **Pixtral 30-layer ViT vision encoder (optional, lazy-loaded = 0 MiB idle — 3.38 GiB):**
   - `mmproj-BF16.gguf`

Run:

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

`make test` runs all 14 Tier-1 unit & contract suites (GGUF parser, Metal 4 runtime, 35+ GPU kernels, tokenizer, KV pool, expert desk, L2 shelf, scheduler, chat template renderer, JSON-Schema grammar FSM, vision preprocessor, and mock HTTP/SSE server) in ~2 seconds using < 256 MiB RAM.

Optional commit-pinned deployment snapshot (freezes binaries + `.metal` shaders + `MANIFEST` + atomic `deploy/live` symlink):

```bash
./scripts/deploy_snapshot.sh
```

---

## 5. Run the Server

Start `chonk-girl` on `127.0.0.1:8080` (must be run from a directory containing `shaders/`, e.g. repo root or `deploy/live`):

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

### Key CLI Flags

| Flag | Default | Description |
|---|---|---|
| `--host` / `--port` | `127.0.0.1` / `8080` | Localhost-only bind by default |
| `--model <gguf>` | *(required)* | Shard 1 of the GGUF model (sibling shards auto-discovered) |
| `--mtp <gguf>` | off | Native MTP Layer 40 head (auto-active at `B=1`, auto-off at `B>=2`) |
| `--mmproj <gguf>` | off | Pixtral ViT vision encoder (**0 MiB GPU RAM** until first image) |
| `--mirror <gguf>` | off | Byte-identical shard 1 copy on a 2nd SSD for 2× striped expert streaming |
| `--shelf-dir <dir>` | off | L2 external-SSD cold session cache (saves on RAM eviction & `SIGTERM`) |
| `--shelf-gb <N>` | `20` | Hard LRU quota (GiB) for L2 SSD session shelf |
| `--desk-mib <N>` | auto (`28672` on 64 GiB) | Expert RAM desk budget (auto-sized to keep ≥ 16 GiB RAM free) |
| `--no-utility-lane` | enabled | Disables the dedicated 5th slot (`60K` `X-Lane: utility`) |
| `--model-id <name>` | `NemoChonk-Nano-95B-A7B-Preview` | Model ID advertised by `/v1/models` and responses |

---

## 6. Smoke-Test the Running Server

```bash
# 1. Health & slots (4 x 400K main + 1 x 60K utility)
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

---

## 7. Client Configuration Examples

### OpenAI-compatible client (e.g. OpenCode)
- **Base URL:** `http://127.0.0.1:8080/v1`
- **Model ID:** `chonk-girl` (context: `409600`, output: `32000`, `reasoning_effort`: `low` / `high` / `max`)
- **Utility lane (titles, triage, fast helpers):** send header `X-Lane: utility` (routes to the isolated 60K slot 4 without waiting behind long main-slot sessions).

### Anthropic-compatible client
- **Base URL:** `http://127.0.0.1:8080` (endpoint `/v1/messages`)
- Supports SSE streaming (`thinking_delta`, `text_delta`, `input_json_delta`), `thinking: {type: "enabled", budget_tokens: N}`, `tool_use`/`tool_result`, base64 vision images, and `cache_read_input_tokens` (L1 CoW RAM + L2 SSD shelf across restarts).
