<p align="center">
  <img src="assets/chonk-girl.svg" width="360" alt="Chonk Girl — pixel art cat wearing glasses and an SSD backpack" />
</p>

<h1 align="center">Chonk Girl</h1>

Hi, I'm **Chonk Girl** — a custom C11 + Metal 4 inference engine built to run **NemoChonk-Nano-95B-A7B-Preview** smoothly on a **Mac mini M5 Pro (64 GB)** with **4 × 400K** sessions, a **60K** utility lane, **1.2M** unified Q8 KV cache, lazy Pixtral vision, and a **20 GB** external-SSD session shelf. I keep hot MoE experts cozy in unified memory, stream the rest straight out of my SSD backpack with `F_NOCACHE`, and leave **≥ 16 GB RAM free** with **0 MB swap**.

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

## Speeds

Measured on **Mac mini M5 Pro (64 GiB)**, `UD-Q4_K_XL` (MXFP4 experts) + `Q8_0` MTP head + `Q8_0` KV cache, **1× Thunderbolt SSD**, **0.00 MB swap delta**.

### By Context Length (HTTP SSE Server, Native MTP K=2)

| Context Length | Prompt Processing (`pp`) | Decode (`tg`) | Needle-in-a-Haystack Recall |
|---:|---:|---:|:---:|
| **~512 tok** (651) | **228.7 tok/s** | **37.13 tok/s** | Exact (`SILVER-OTTER-3104`) |
| **~4K tok** (4,768) | **385.7 tok/s** | **31.08 tok/s** | Exact (`COBALT-TIGER-7419`) |
| **~16K tok** (18,913) | **444.8 tok/s** | **20.17 tok/s** | Exact (`AMBER-FALCON-8823`) |
| **~32K tok** (37,751) | **489.7 tok/s** | **19.94 tok/s** | Exact (`QUARTZ-ORCA-5192`) |
| **~64K+ tok** (75,425) | **337.8 tok/s** | **27.66 tok/s** | Exact (`CRIMSON-LYNX-9047`) |

*(Note: 1× TB5 SSD is already fast for warm decode; passing `--mirror <shard1-on-2nd-ssd>` stripes across 2× SSDs for **1.54×–1.61× faster** cold expert I/O / `+42.6%` cold prefill.)*

### Solo & Multi-Session Concurrency vs `llama.cpp`

| Workload | `chonk-girl` | `llama.cpp` Baseline | Speedup |
|---|---:|---:|---:|
| Solo base decode (warm, CLI) | **30.52 tok/s** | 7.6 tok/s | **4.02×** |
| Solo Native MTP K=2 (warm, CLI) | **41.80 tok/s** | 7.9 tok/s | **5.29×** |
| Solo Native MTP K=2 (HTTP SSE) | **34.19 tok/s** | — | **4.33×** |
| **C2** (2 concurrent sessions, CLI) | **46.42 agg tok/s** (`23.2/user`) | — | **6.11×** |
| **C3** (3 concurrent sessions, CLI) | **57.64 agg tok/s** (`19.2/user`) | — | **7.58×** |
| **C4** (4 concurrent sessions, CLI / Server) | **63.06 / 52.25 agg tok/s** | — | **8.30×** |
| **C5** (4 main + 1 `X-Lane: utility`, Server) | **49.79 agg tok/s** (`811 ms` util TTFT) | — | — |
| Long-context prompt processing (peak) | **489.7 tok/s** | 3.2–4.4 tok/s | **111×–153×** |

---

## Quality & Parity Checks vs `llama.cpp`

- **40-layer surgical checkpoint probes:** `15/15` PASS against `llama.cpp` reference tensors (layer 0–3, 39, MoE router top-k & weights, final norm & logits)
- **Teacher-forced next-token top-1 agreement:** `65/65` (**100%**)
- **Greedy generation parity (`temp=0`):** `64/64` (**100%** exact match vs `llama.cpp`)
- **Native MTP speculative parity (`K=1..4`):** `128/128` (**100%** exact match vs base greedy; zero drift)
- **Multi-session batch determinism (`B=4` forward & reversed vs solo `B=1`):** `memcmp == 0` (`max_diff = 0.00e+00`) across all 40 layers, plus `memcmp == 0` for CoW prefix attach & L2 SSD shelf export/import
- **Tokenizer & Tekken v15 chat template:** `7/7` tokenizer probes exact, `5/5` chat template renders byte-exact vs reference
- **Multimodal vision (`mmproj-BF16.gguf`):** `0.0 MiB` GPU RAM idle (lazy-loaded on first image), verified end-to-end RGB recognition (`Red`, `Green`, `Navy blue`), strict `data:image/*;base64` URI policy
- **Memory discipline:** `35.45 GiB` wired at `28 GiB` desk + MTP (`> 28 GiB` free on 64 GiB), **0.00 MB swap delta** across every benchmark up to 75K context
