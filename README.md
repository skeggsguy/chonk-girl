<p align="center">
  <img src="assets/chonk-girl.svg" width="360" alt="Chonk Girl — pixel art cat wearing glasses and an SSD backpack" />
</p>

<h1 align="center">Chonk Girl</h1>

Hi, I'm **Chonk Girl** — a custom C11 + Metal 4 inference engine built to run **NemoChonk-Nano-95B-A7B-Preview** smoothly on a **Mac mini M5 Pro (64 GB)** with **5 × 400K** sessions, a **60K** utility lane, **1.4M** unified Q8 KV cache, lazy Pixtral vision, and a **20 GB** external-SSD session shelf. I keep hot MoE experts cozy in unified memory, stream the rest straight out of my SSD backpack, and leave **≥ 16 GB RAM free** with **0 MB swap**.

---

## Quick Start

> **Want your AI agent to set this up for you?** Point it at **[AGENT_SETUP.md](AGENT_SETUP.md)** — it has the exact Hugging Face download commands, build steps, server flags, and smoke tests.

```bash
brew install pcre2 json-c
make all && make test

./build/bin/chonky-server \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf \
  --mtp   /path/to/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf \
  --mmproj /path/to/mmproj-BF16.gguf \
  --shelf-dir /path/to/shelf/chonk-girl \
  --model-id chonk-girl
```

Serves OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `X-Lane: utility`, `/v1/models`, `/slots`, and `/health` on `http://127.0.0.1:8080`.

---

## Features

- **Utility Lane (`X-Lane: utility`):** Pass the `X-Lane: utility` HTTP header to run lightweight background tasks like title renames, memory saves, and summaries in a dedicated 60K slow background lane that stays out of the way of your main sessions.
- **SSD Session Shelf (Opt-in via `--shelf-dir`):** Opt in by passing `--shelf-dir <dir>` so that when a conversation rolls out of the 5 active in-RAM context sessions, its state is saved to SSD (using up to 20 GB by default) and can resume later without re-prefilling from scratch—and because writes only happen on session eviction or shutdown, SSD wear is extremely low and would take 25+ years to wear out a typical NVMe drive.

---

## Speeds

Measured on **Mac mini M5 Pro (64 GiB, 273 GB/s DRAM, 25.8 TFLOP/s FP16 TC)**, `UD-Q4_K_XL` (MXFP4 routed experts) + `Q8_0` Native MTP head + `Q8_0` KV cache, **`32 GiB` hot expert desk (`10,280` slots)**, **1× Thunderbolt 5 SSD**, **3-trial median** (`n_gen = 256`, `temp = 0`, non-repeating prompts), **0.00 MB swap delta** via `scripts/gate.sh`.

### Session Performance by Context Length (HTTP SSE, Native MTP K=2, Uncached)

| Context Length | `chonk-girl` Prefill (`pp`) | `chonk-girl` Decode (`tg`) |
|---:|---:|---:|
| **512** | **624.5 tok/s** | **43.63 tok/s** |
| **4K** | **1,002.6 tok/s** | **40.52 tok/s** |
| **32K** | **1,125.0 tok/s** | **39.99 tok/s** |
| **128K** | **957.1 tok/s** | **30.26 tok/s** |

### Concurrent Sessions at 32K Context (Uncached)

| Sessions | Total Active Context | Prefill (`pp` agg) | Decode (`tg` agg) | Per-User `tg` |
|---:|---:|---:|---:|---:|
| **1** | 36.4K tok | **1,125.0 tok/s** | **39.99 tok/s** | **39.99 tok/s** |
| **2** | 74.7K tok | **1,148.7 tok/s** | **60.99 tok/s** | **30.50 tok/s** |
| **4** | 149.4K tok | **1,161.0 tok/s** | **91.20 tok/s** | **22.80 tok/s** |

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
| **Memory & swap discipline** | **`0.00 MB` swap** | `39.3 GiB` wired at `32 GiB` desk (`10,280` slots) + MTP (`~41.2 GiB` active w/ KV slabs, `≥ 18 GiB` free under load) |
