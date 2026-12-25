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

## Performance

Measured on **Mac mini M5 Pro (64 GiB, 273 GB/s DRAM, 25.8 TFLOP/s FP16 TC)**, `UD-Q4_K_XL` (MXFP4 routed experts) + `Q8_0` Native MTP head + `Q8_0` KV cache, **`32 GiB` hot expert desk (`10,280` slots)**, **1× Thunderbolt 5 SSD**, **0.00 MB swap delta** via `scripts/gate.sh`.

### Multi-Session & Concurrent Server Benchmarks (`chonky-server`, HTTP SSE, `32 GiB` Desk)

| Workload | Prefill (`pp`) | Decode (`tg`) | Tail Latency (`p99 ITL`) | vs `llama.cpp` / Round 3 Start |
|---|---:|---:|---:|---|
| **C1 solo (Turn 1, MTP K=2)** | — | **53.73 tok/s** | **57.8 ms** | **6.8× `llama.cpp` MTP** (`7.9 tok/s`) |
| **C1 Turn 2 (CoW prefix hit)** | **192.0 ms TTFT** | **40.3–42.4 tok/s** | **57–70 ms** | **+54%** vs R3 (`26.25 tok/s`) |
| **C2 (`B=2` concurrent MTP)** | — | **75.04 tok/s agg** (`37.5/user`) | **52.9 ms** | **9.5× `llama.cpp`** (`+62%` vs R3) |
| **C4 (`B=4` concurrent MTP, greedy)** | — | **108.76 tok/s agg** (`27.2/user`) | **70.7 ms** | **13.8× `llama.cpp`** (`2.04×` vs R3) |
| **C4 (`B=4`, NemoChonk `t=1.0, min_p=0.005`)** | — | **115.18 tok/s agg** (`28.8/user`) | **69.6 ms** | **14.6× `llama.cpp`** (`C1 = 50.4 tok/s`) |
| **C4 (`B=4`, OpenAI `t=0.6, top_p=0.95`)** | — | **99.8–102.6 tok/s agg** (`25.0/user`) | **83.1 ms** | **2.69×** vs pre-sparse sampler (`-61%` ITL) |
| **C2-util (Main + `X-Lane: utility`)** | **461.0 ms util TTFT** | **42.23 tok/s** main during util | — | **2.09×** main during util vs R3 |
| **C_pf_dec (6K PF during active decode)** | **603.2 tok/s** (`9.98s` TTFT) | **20.54 tok/s** during PF | **121.5 ms** | **8.63×** dec during PF, **15.0×** lower ITL (`1,818 → 121.5 ms`) |
| **C2-pp (`2× 2.5K` concurrent cold PF)** | **1,114.3 tok/s** (`4.59s` TTFT) | — | — | **2.19×** vs R3 (`508.7 tok/s`) |
| **C4-4k (`4× 3.8K` concurrent sessions)** | **1,194.0 tok/s** | **107.1 tok/s agg** (`26.8/user`) | **73.6 ms** | **2.21×** PP, **2.63×** TG, **11.6×** lower ITL |

### Context-Length Scaling (Single-Session Prefill & Decode)

| Context Length | `chonk-girl` Prefill (`pp`) | `chonk-girl` Decode (`tg`) | `llama.cpp` Baseline (`pp` / `tg`) |
|---:|---:|---:|---:|
| **~512 tok (server MTP K=2)** | **535.8 tok/s** (warm) | **53.73 tok/s** | 4.4 / 7.9 tok/s |
| **~4K tok (`C4-4k` / server)** | **1,194.0 tok/s** (4× agg) | **107.1 agg** (`26.8/user`) | 3.2 / 7.6 tok/s |
| **~29.3K tok (CLI `U=2048`, 1× SSD)** | **938.8 tok/s** (`933.6` wall, `31.3s`) | **42.5 tok/s** warm base | — |
| **~32K–64K+ tok (server SSE)** | **715.6–979.0 tok/s** | **31.5–44.3 tok/s** | — |

*(Hardware efficiency: steady-state decode ops run at **92–99% of M5 Pro's 273 GB/s DRAM ceiling** (`moe_exp` 92%, `gdp` 99%, `lm_head` 98%); `linear_q8_0_gemm` reaches **20.9 TFLOP/s = 81% of FP16 Tensor Core peak** including on-the-fly Q8_0 dequant.)*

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
