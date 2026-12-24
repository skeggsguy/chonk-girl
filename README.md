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

### Session Performance by Context Length (HTTP SSE, Native MTP K=2)

| Context Length | `chonk-girl` Prefill (`pp`) | `chonk-girl` Decode (`tg`) | `llama.cpp` Baseline (`pp` / `tg`) |
|---:|---:|---:|---:|
| **~512 tok** | **414.3 tok/s** | **41.07 tok/s** | 4.4 / 7.9 tok/s |
| **~4K tok** | **710.3 tok/s** | **36.32 tok/s** | 3.2 / 7.6 tok/s |
| **~16K tok** | **848.4 tok/s** | **24.20 tok/s** | — |
| **~32K tok** | **979.0 tok/s** | **23.38 tok/s** | — |
| **~64K+ tok** | **715.6 tok/s** | **31.46 tok/s** | — |

*(CLI solo Native MTP K=2 reaches **42.54 tok/s**; 4 concurrent sessions reach **70.63 agg tok/s** CLI / **49.29 agg tok/s** HTTP SSE with utility lane active.)*

---

## Quality & Parity Checks vs `llama.cpp`

- **40-layer surgical checkpoint probes:** `15/15` PASS against `llama.cpp` reference tensors (layers 0–3, 39, MoE router top-k & weights, final norm & logits)
- **Teacher-forced next-token top-1 agreement:** `65/65` (**100%**)
- **Greedy generation parity (`temp=0`):** `64/64` (**100%** exact match vs `llama.cpp`)
- **Native MTP speculative parity (`K=1..4`):** `128/128` (**100%** exact match vs base greedy; zero drift)
- **Multi-session batch determinism (`B=4` forward & reversed vs solo `B=1`):** `memcmp == 0` (`max_diff = 0.00e+00`) across all 40 layers, plus `memcmp == 0` for CoW prefix attach & L2 SSD shelf export/import
- **Tokenizer & Tekken v15 chat template:** `7/7` tokenizer probes exact, `5/5` chat template renders byte-exact vs reference
- **Multimodal vision (`mmproj-BF16.gguf`):** `0.0 MiB` GPU RAM idle (lazy-loaded on first image), verified end-to-end color recognition, strict `data:image/*;base64` URI policy
- **Memory discipline:** `35.45 GiB` wired at `28 GiB` desk + MTP (`> 28 GiB` free idle, `≥ 16 GiB` free under full load), **0.00 MB swap delta**
