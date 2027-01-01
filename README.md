<p align="center">
  <img src="assets/chonk-girl.svg" width="360" alt="Chonk Girl — pixel art cat wearing glasses and an SSD backpack" />
</p>

<h1 align="center">Chonk Girl</h1>

Hi, I'm **Chonk Girl** — a custom C11 + Metal 4 inference engine built specifically to run **NemoChonk-Nano-95B-A7B-Preview** smoothly on an **Apple Silicon M5 Mac (64 GB recommended)** with **5 × 400K** sessions, a **60K** utility lane, **1.4M** unified Q8 KV cache, lazy Pixtral vision, and a **20 GB** SSD session shelf. I keep hot MoE experts cozy in unified memory, stream the rest straight out of my SSD backpack, and leave **> 20 GB RAM free**.

---

## Requirements

- **Hardware:** **Apple Silicon M5-family Mac only** (`Apple10` GPU family — M1/M2/M3/M4 Macs are rejected at startup). Tested on Mac mini M5 Pro (64 GiB unified memory).
- **OS:** **macOS 26.0+ (Tahoe)** with Metal 4 support.
- **Model Scope:** Single-architecture engine built exclusively for **[`unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF`](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF)** (`UD-Q4_K_XL`, ~53.4 GiB main model; ~60.3 GiB with optional MTP + vision).
- **Storage:** Fast NVMe / Thunderbolt SSD with **≥ 80 GiB free** (model weights + optional 20 GiB L2 session shelf).
- **Build Tools:** Xcode Command Line Tools (`xcode-select --install` — full Xcode is **not** required; shaders compile at runtime), Homebrew `pcre2` + `json-c`, and `python3` (for `make test`).

---

## Quick Start

> **Want your AI agent to set this up for you (or want OpenCode / Claude Code copy-paste configs)?** Point it at **[AGENT_SETUP.md](AGENT_SETUP.md)** — it has the full download commands, CLI flags, client snippets, and smoke tests.

```bash
# 1. Install build dependencies & build
xcode-select --install   # if not already installed
brew install pcre2 json-c
make all && make test

# 2. Download NemoChonk-Nano-95B-A7B-Preview GGUF files (~60.3 GiB total)
#    (requires: brew install huggingface-cli  or  uv tool install huggingface_hub)
hf download unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF \
  --include "UD-Q4_K_XL/*" \
  --include "mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf" \
  --include "mmproj-BF16.gguf" \
  --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview-GGUF

# 3. Start the server (--mtp, --mmproj, and --shelf-dir are optional)
./build/bin/chonky-server \
  --model ~/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp   ~/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --mmproj ~/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/mmproj-BF16.gguf \
  --shelf-dir ~/shelf/chonk-girl \
  --model-id chonk-girl
```

Serves OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (+ `/v1/messages/count_tokens`), `X-Lane: utility`, `/v1/models`, `/slots`, and `/health` on `http://127.0.0.1:8080`.

```bash
# Quick smoke test
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"chonk-girl","messages":[{"role":"user","content":"Say hello in five words."}],"reasoning_effort":"low","max_tokens":64}'
```

---

## Features

- **Utility Lane (`X-Lane: utility`):** Pass the `X-Lane: utility` HTTP header to run lightweight background tasks like title renames, memory saves, and summaries in a dedicated 60K slow background lane that stays out of the way of your main sessions.
- **SSD Session Shelf (Opt-in via `--shelf-dir`):** Opt in by passing `--shelf-dir <dir>` so that when a conversation rolls out of the 5 active in-RAM context sessions, its state is saved to SSD (using up to 20 GB by default) and can resume later without re-prefilling from scratch—and because writes only happen on session eviction or shutdown, SSD wear is extremely low and would take 25+ years to wear out a typical NVMe drive.
- **Deep Technical Details:** See **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** for the full memory layout, NemoChonk 40-layer hybrid GDP/MQA/MoE design, Metal 4 kernel strategy, and two-tier prefix cache architecture.

---

## Speeds

Measured on **Mac mini M5 Pro (64 GiB, 273 GB/s DRAM, 25.8 TFLOP/s FP16 TC)**, `UD-Q4_K_XL` (MXFP4 routed experts) + `Q8_0` Native MTP head + `Q8_0` KV cache, **`30 GiB` hot expert desk (`9,637` slots)**, **1× Thunderbolt 5 SSD**, **3-trial median** (`n_gen = 256`, `temp = 0`, non-repeating prompts).

### Session Performance by Context Length (HTTP SSE, Native MTP K=2, Uncached)

| Context Length | `chonk-girl` Prefill (`pp`) | `chonk-girl` Decode (`tg`) |
|---:|---:|---:|
| **512** | **544.3 tok/s** | **43.41 tok/s** |
| **4K** | **968.8 tok/s** | **38.02 tok/s** |
| **32K** | **1,092.4 tok/s** | **36.91 tok/s** |
| **128K** | **1,037.0 tok/s** | **39.17 tok/s** |
| **256K** | **901.4 tok/s** | **34.30 tok/s** |
| **320K** | **815.3 tok/s** | **31.75 tok/s** |

### Concurrent Sessions at 32K Context (Uncached)

| Sessions | Total Active Context | Prefill (`pp` agg) | Decode (`tg` agg) | Per-User `tg` |
|---:|---:|---:|---:|---:|
| **1** | 36.4K tok | **1,092.4 tok/s** | **36.91 tok/s** | **36.91 tok/s** |
| **2** | 74.6K tok | **1,108.8 tok/s** | **58.55 tok/s** | **29.27 tok/s** |
| **4** | 149.3K tok | **1,118.9 tok/s** | **84.31 tok/s** | **21.08 tok/s** |

---

## Quality & Parity Checks vs `llama.cpp`

| Check | Result | Details |
|---|---|---|
| **40-layer surgical checkpoint probes** | **15 / 15 PASS** | Layers 0–3, 39, MoE router top-k (`100%` set-match) & weights, final norm & logits |
| **Teacher-forced next-token top-1** | **65 / 65 (100%)** | `mean_cos = 0.999865`, `min_cos = 0.998801` vs `llama.cpp` reference |
| **Free-running greedy (`temp=0`)** | **64 / 64 (100%)** | Zero divergence (`first_div = -1`) vs `llama.cpp` |
| **Native MTP greedy parity (`K=1..4`, `B=1..4`)** | **100% EXACT** | `128/128` solo + `48/48` (`B=2`) + `96/96` (`B=4 K=1`) exact vs base greedy |
| **Lossless `temp > 0` spec verification** | **PASS (`z = 1.566`)** | 200,000-draw empirical parity (`bound < 4.0`), `200/200` bit-exact sparse vs dense (`0.009 ms` GPU-hinted sample) |
| **Multi-session & cache determinism** | **`memcmp == 0`** | `B=4` forward/reversed vs solo `B=1`, CoW prefix attach, 40-slice preemptible PF, ragged PF, & L2 SSD shelf export/import (`max_diff = 0.00e+00`) |
| **Tokenizer & Tekken v15 templates** | **100% EXACT** | `7/7` tokenizer probes exact, `5/5` chat template renders byte-exact vs reference |
| **Multimodal vision (`mmproj-BF16.gguf`)** | **PASS (`0 MiB` idle)** | Lazy-loaded on first image, verified end-to-end color recognition, strict `data:image/*;base64` URI policy |
| **Memory discipline** | **`> 20 GiB` free** | `~37.2 GiB` wired at `30 GiB` desk (`9,637` slots) + MTP (`~38–42 GiB` active w/ `22 GiB` dynamic KV-lending reserve, `> 20 GiB` free for macOS & apps) |

---

## Security & Network Access

- **Localhost only (no API key auth):** `chonky-server` is designed for **personal localhost use** (`127.0.0.1:8080` by default). **API key authentication is not currently supported** — any `Authorization` or `x-api-key` header sent by clients is accepted without verification.
- **Serving over a network:** Do **not** expose `chonky-server` directly to the public internet or an untrusted LAN. If you want to access it from another personal device over a network, we recommend keeping it bound to loopback / private interface and serving it over **[Tailscale](https://tailscale.com/)** (e.g., `tailscale serve`).
- **CORS:** Cross-origin browser headers are **disabled by default** to protect localhost from drive-by webpage requests. If you intentionally connect a local browser web UI, opt in with `--cors-origin <origin>` (e.g., `--cors-origin http://localhost:3000`).

---

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
