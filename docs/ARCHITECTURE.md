# Architecture — `chonk-girl`

`chonk-girl` is a purpose-built C11 + Objective-C ARC + Metal 4 inference engine designed specifically to run **NemoChonk-Nano-95B-A7B-Preview** (`UD-Q4_K_XL` + native `Q8_0` MTP head + lazy `BF16` Pixtral ViT) on **Apple Silicon M5-family Macs (Apple10 GPU, macOS 26+)** with strict memory discipline (**> 20 GiB RAM free**).

---

## 1. Model Topology (`nemochonk`, 40 Trunk Layers + MTP Layer 40)

| Property | Value |
|---|---|
| **Trunk blocks** | `40` (`n_embd = 3072`, `vocab_size = 262,144` Tekken v15, `context_length = 1,048,576`) |
| **Residual bus** | 3-stream static Hyper-Connections (`n_stream = 3`) |
| **Attention / Recurrent mix** | **8 Sparse MQA** layers (`blk. 3, 7, 12, 17, 22, 27, 32, 36`; `n_head = 16`, `n_head_kv = 1`, `head_dim = 256`, NoPE, Lightning Indexer `top_k = 2048`) + **32 Gated DeltaProduct (GDP)** layers (`h = 24`, `d = 128`, `v = 64`, `r = 3` Householder micro-steps, causal `conv1d(k=4)`) |
| **FFN / MoE mix** | **4 Dense FFN** (`blk. 0, 1, 38, 39`, non-gated `relu_sqr_clamp(16)`), **8 GDP-only** (`blk. 2, 6, 11, 16, 21, 26, 31, 35`), **28 Shortcut Latent MoE** (`512` routed experts, `top_k = 10`, latent `768 -> 4096 -> 768` + Q8_0 shared expert `3072 -> 4096 -> 3072`) |
| **Weight quantization** | Only 3 dtypes across trunk + MTP: `MXFP4` (`44.63 GiB`, 100% of routed experts; `3.1875 MiB` per expert, exact multiple of 16 KiB), `Q8_0` (`4.90 GiB`, all dense weights + `token_embd` + `output.weight`), `F32` (`0.17 GiB`, norms/routers/conv1d/HC/indexer) |
| **Native MTP head (`blk.40`)** | Separate `Q8_0` GGUF (`~1.82 GiB` wired by reusing trunk `token_embd`/`output.weight`); all 512 MTP experts stay pinned in RAM for zero-SSD speculative drafting |
| **Vision encoder (`mmproj`)** | Lazy-loaded 30-layer Pixtral ViT (`mmproj-BF16.gguf`) on a dedicated `MTLCommandQueue` — **0 MiB GPU RAM** until first image, auto-unloads after idle timeout |

---

## 2. Memory Layout & Memory Discipline (64 GiB M5 Pro)

On a 64 GiB unified-memory Mac, `chonk-girl` partitions wired memory to leave **> 20 GiB free** for macOS and local apps:

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                       64 GiB Unified Memory (M5 Pro)                    │
├─────────────────────────────────────────────────────────────────────────┤
│  Pinned Dense Staff + Embeddings + LM Head      ~5.1 GiB                │
│  Pinned MTP Layer 40 (dense + all 512 experts)  ~1.9 GiB (optional)     │
│  Hot MoE Expert Desk (auto: 30 GiB, 9,637 /     30.0 GiB (67.2% of all  │
│    14,336 routed experts; 3.1875 MiB/slot)                routed exps)  │
│  Unified Lazy-Slab Q8_0 KV Pool (1.4M tok cap)   0..7.3 GiB (on demand) │
│  FP32 Recurrent GDP States (5 main + 1 util)    ~0.2 GiB (30.2 MiB/slot)│
│  Aliased Metal Scratch Arena                    ~0.5 GiB                │
│  ─────────────────────────────────────────────────────────────────────  │
│  Active Peak Wired Footprint                   ~37–42 GiB               │
│  Free Headroom for macOS & Apps                > 20 GiB                 │
└─────────────────────────────────────────────────────────────────────────┘
```

- **Startup RAM Gate (`[memplan]`) & Dynamic Desk Lending:** Before loading weights, `chonky-server` checks static + dynamic footprint against `hw.memsize` and refuses unsafe configurations unless `--desk-mib` is lowered or `--force` is passed. At runtime, `kv_update_desk_lending()` enforces a **`22 GiB` host reserve** (`42 GiB` wired ceiling on 64 GiB Macs): the desk stays at the full `30.0 GiB` through 11 KV slabs (~720K tokens), dynamically trims tail slots via `MADV_FREE_REUSABLE` (immediately dropping macOS `phys_footprint`) if KV grows beyond that, and regrows lazily via `MADV_FREE_REUSE` back to `30.0 GiB` as upper slabs free.
- **Direct NVMe Expert Streaming (`chonk_desk`):** Cold routed experts stream from SSD via 8 pthreads using `pread()` with `fcntl(F_NOCACHE)` so macOS page cache bloat never pressures RAM, with gentle first-fault cold-start pacing (`768 MiB/s` default) on initial desk fill. Passing `--mirror <shard1_copy>` on a second SSD stripes reads across both drives (~1.6× cold streaming speedup).
- **Belady-Optimal MRU Eviction During Prefill:** Decode uses LRU; cyclic prefill sweeps (`n_unique >= 32`) switch eviction to MRU to prevent cyclic thrashing, while protecting decode-hot experts when active decode sessions are running.

---

## 3. Metal 4 GPU Execution & Runtime Shader Compilation

- **Zero Offline Shader Toolchain:** All `.metal` files (`shaders/chonk_ops.metal`, `shaders/chonk_vision.metal`) compile at runtime via `[MTLDevice newLibraryWithSource:options:error:]` targeting `MTLLanguageVersion4_0` (`<metal_tensor>` and `<MetalPerformancePrimitives>` `mpp::tensor_ops::matmul2d`). Full Xcode is not required — Xcode Command Line Tools alone build the entire project.
- **Shortcut-MoE Overlap:** Because NemoChonk's MoE router reads the 3-stream bus *before* attention/GDP, `chonk_model` launches routing + `ffn_latent_down` + asynchronous SSD reads for missing experts *before* running GDP/MQA, hiding NVMe latency behind GPU attention, shared experts, and RAM-resident routed experts.
- **2-Stage Chunk-Wise Parallel GDP:** Prefill fuses `conv1d_silu` + chunk-wise `matmul2d` Tensor-Core GDP (`BC=16, R=3`), running 3.37× faster than sequential recurrence.
- **Bitwise Determinism (`memcmp == 0`):** A single file-scope `#pragma clang fp contract(off)` plus explicit `fma()` and dedicated threadgroup reduction slots keep solo (`B=1`) and multi-session (`B=4`, any slot permutation) outputs bit-identical.
- **GPU-Hinted NEON Sparse Sampling:** `chonk_ops_logits_stats` + 16-wide NEON sparse candidate collection (`~0.009–0.022 ms` over 262K vocab) avoids full-vocab CPU `qsort()` bottlenecks at `temp > 0` while keeping speculative verification mathematically lossless.

---

## 4. Multi-Session Scheduler, Prefix Caching & L2 SSD Shelf

- **Slots & Lanes (`chonk_scheduler`):**
  - **5 × 400K main slots** for interactive/coding sessions.
  - **1 × 60K utility slot (`X-Lane: utility`)** isolated for fast background helpers (title renames, triage, summaries) without blocking behind long main-slot prefills.
- **Preemptible Prefill & Batched MTP:** Long prefills slice at layer boundaries (`budget_ms = 40 ms` pre-layer yield) so active decode sessions maintain low inter-token latency. Native MTP runs both solo (`B=1`) and ragged batched (`B=2..4`), with O(1) FP32 GDP state rollback on rejected draft tokens.
- **Two-Tier Prefix Caching:**
  - **L1 RAM CoW Prefix Tree:** Shares immutable 64-token Q8_0 KV pages and page-aligned FP32 GDP checkpoints across sessions (including across vision image spans).
  - **L2 SSD Session Shelf (`chonk_shelf`, opt-in `--shelf-dir`):** Spills evicted or `SIGTERM`-flushed checkpoints (`0700`/`0600` permissions, `F_NOCACHE`, atomic `fsync` + `rename`, IEEE CRC-32 verified) up to a hard LRU quota (`--shelf-gb`, default 20 GiB).

---

## 5. HTTP Server & Protocol Layer (`tools/chonky_server.c`)

- Single kqueue I/O event loop thread + dedicated GPU engine thread communicating via lock-guarded queues and `EVFILT_USER` wakeups.
- Implements OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` + `/v1/messages/count_tokens`, `/v1/models`, `/slots`, and `/health`.
- Supports SSE streaming (`reasoning_content` / `thinking_delta`, `text_delta`, incremental tool call arguments), JSON-Schema grammar-constrained decoding (`chonk_grammar`), `stop_sequences`, Tekken v15 chat rendering (`chonk_chat`), and strict `data:image/*;base64` vision inputs with pre-rasterization decompression-bomb guards.

---

## 6. Repository Map

| Directory / File | Role |
|---|---|
| `src/chonk_metal.m`, `shaders/*.metal` | Metal 4 runtime bridge, residency sets, runtime-compiled GPU kernels |
| `src/chonk_ops.c`, `src/chonk_model.c` | 40-layer NemoChonk + MTP forward pass, shortcut-MoE SSD/GPU overlap |
| `src/chonk_desk.c`, `src/chonk_kv_pool.c` | Hot expert RAM desk (LRU/MRU + `F_NOCACHE` pread workers) & lazy-slab Q8_0 KV pool |
| `src/chonk_scheduler.c`, `src/chonk_shelf.c` | Multi-session continuous batching, L1 CoW prefix tree, L2 SSD session shelf |
| `src/chonk_tokenizer.c`, `src/chonk_chat.c`, `src/chonk_grammar.c`, `src/chonk_sampler.c` | Thread-safe PCRE2 Tekken v15 BPE, chat templates, JSON-Schema FSM, NEON sparse sampler |
| `src/chonk_vision.m` | Lazy Pixtral 30-layer ViT encoder + ImageIO/CLIP preprocessor |
| `tools/chonky_server.c`, `tools/chonky_cli.c`, `tools/hw_bench.c` | HTTP/SSE server, standalone CLI, hardware roofline microbenchmark |
| `tests/`, `scripts/` | 15 offline Tier-1 unit/contract suites, ASan/TSan targets, snapshot deploy & benchmark scripts |
