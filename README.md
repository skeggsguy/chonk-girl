<p align="center">
  <img src="assets/chonk-girl.svg" width="360" alt="Chonk Girl — pixel art cat wearing glasses and an SSD backpack" />
</p>

<h1 align="center">Chonk Girl</h1>

Hi, I'm **Chonk Girl** — a custom C11 + Metal 4 inference engine built to run **NemoChonk-Nano-95B-A7B-Preview** smoothly on a **Mac mini M5 Pro (64 GB)** with **4 × 400K** sessions, a **60K** utility lane, **1.2M** unified Q8 KV cache, lazy Pixtral vision, and a **20 GB** external-SSD session shelf. I keep hot MoE experts cozy in unified memory, stream the rest straight out of my SSD backpack, and leave **≥ 16 GB RAM free** with **0 MB swap**.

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

Measured on **Mac mini M5 Pro (64 GiB, 273 GB/s DRAM, 25.8 TFLOP/s FP16 TC)**, `UD-Q4_K_XL` (MXFP4 routed experts) + `Q8_0` Native MTP head + `Q8_0` KV cache, **`32 GiB` hot expert desk (`10,280` slots)**, **1× Thunderbolt 5 SSD**, **0.00 MB swap delta** via `scripts/gate.sh`.

### Session Performance by Context Length (HTTP SSE, Native MTP K=2, Uncached)

| Context Length | `chonk-girl` Prefill (`pp`) | `chonk-girl` Decode (`tg`) | `llama.cpp` Baseline (`pp` / `tg`) |
|---:|---:|---:|---:|
| **~650 tok** | **535.8 tok/s** *(warm)* / **226.4** *(cold)* | **45.85–53.73 tok/s** | 4.4 / 7.9 tok/s |
| **~6K tok** | **1,205.1 tok/s** | **39.72 tok/s** | 3.2 / 7.6 tok/s |
| **~23K tok** | **1,162.8 tok/s** | **40.25 tok/s** | — |
| **~46K tok** | **1,124.2 tok/s** | **40.44 tok/s** | — |
| **~92K tok** | **1,070.4 tok/s** | **35.07 tok/s** | — |

### Concurrent Sessions at Long Context (~46K Tokens per Session, Uncached)

| Sessions | Total Active Context | Prefill (`pp` agg) | Decode (`tg` agg) | Per-User `tg` | `p99 ITL` |
|---:|---:|---:|---:|---:|---:|
| **1** | 46.0K tok | **1,124.2 tok/s** | **40.44 tok/s** | **40.44 tok/s** | **71.9 ms** |
| **2** | 93.7K tok | **1,175.3 tok/s** | **57.97 tok/s** | **28.98 tok/s** | **67.2 ms** |
| **4** | 187.5K tok | **1,182.2 tok/s** | **85.85 tok/s** | **21.46 tok/s** | **109.0 ms** |

*(At short/4K context, 4 concurrent sessions reach **108.8 tok/s** greedy, **115.2 tok/s** at NemoChonk default `t=1.0, min_p=0.005`, **102.6 tok/s** at OpenAI `t=0.6, top_p=0.95`, and **1,194.0 tok/s** aggregate prefill (`73.6 ms` `p99 ITL`). A cold 6K prefill arriving mid-decode keeps the active session streaming at **20.54 tok/s** (`121.5 ms` `p99 ITL`) while prefilling at **603.2 tok/s**; `X-Lane: utility` runs alongside an active main session at **42.23 tok/s** main / **461 ms** utility TTFT.)*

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
