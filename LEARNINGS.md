# chonky-girl — Model & Machine Learnings

## Target Machine
- **Hardware:** Apple M5 Pro (`Mac17,16`), **64 GiB** unified memory, 18 CPU cores (6P + 12E), Apple10 GPU (Metal 4).
- **Storage:**
  - External TB5 SSD: `/Volumes/skeggsdrive` (1.2 TiB free) — primary model & 20 GB cold session shelf (`/Volumes/skeggsdrive/shelf/chonky-girl`).
  - Internal SSD: `/System/Volumes/Data` (208 GiB free) — optional 2nd mirror for 2× SSD striping (benchmark 1× vs 2× during build).
- **Hard Memory Target:** Engine peak wired footprint **≤ 48.0 GiB** (**≥ 16.0 GiB free** for macOS/apps), **0 MB swap**.
- **Co-hosted Everyday Server:** `qwen4-server` managed by `/Users/tomskeggs/dev/ai/runner/library.sh` (`stop`/`start`/`status`, `http://127.0.0.1:8080/health`, swap guard at `/Users/tomskeggs/dev/ai/runner/state/HALT`). **Important:** OpenCode (`opencode-dispatch`) uses `qwen4-server`; never run `opencode-dispatch` during a Tier 2 `gate.sh` window.
- **Reference Engine:** `/Users/tomskeggs/dev/llama.cpp-upstream` (`b13598`, full `LLM_ARCH_NEMOCHONK` support already built in `build/bin/`).

## Target Model Files (`/Volumes/skeggsdrive/models/NemoChonk-Nano-95B-A7B-Preview-GGUF`)
- Main shard 1: `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf` (49.524 GB, 952 tensors)
- Main shard 2: `UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf` (3.859 GB, 96 tensors)
- Native MTP head: `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (3.530 GB, 29 tensors; `blk.40` + duplicated `token_embd`/`output.weight`)
- Vision encoder: `mmproj-BF16.gguf` (3.375 GB, 277 tensors, Pixtral ViT 30 layers, lazy-loaded = 0 MiB idle)

## Exact Architecture (`nemochonk`, verified from GGUF + `llama.cpp/src/models/nemochonk.cpp`)
- **Dimensions:** `block_count = 40`, `n_embd = 3072`, `vocab_size = 262144` (Tekken v15, `gpt2` + `tekken-num3`, `bos=1`, `eos=2`, `unk=0`, `pad=11`, `add_bos=true`), `context_length = 1048576` (1M).
- **Advertised sampling defaults:** `temp = 1.0`, `top_p = 1.0`, `min_p = 0.005`.
- **Weight quantization mix (ONLY 3 types in main + MTP!):**
  - `MXFP4` (type 39, 32 elems = 17 B: `uint8 e` + `uint8 qs[16]`): **47.916 GB (44.626 GiB)** = 100% of routed experts across 28 MoE layers (`ffn_up_exps` `[768, 4096, 512]` + `ffn_down_exps` `[4096, 768, 512]`). One expert in one layer = **3,342,336 B = 3.1875 MiB** (exact multiple of 16 KiB!).
  - `Q8_0` (type 8, 32 elems = 34 B): **5.260 GB (4.899 GiB)** = 100% of dense projections, shared experts, `token_embd` (855.64 MB), `output.weight` (855.64 MB).
  - `F32` (type 0): **0.187 GB (0.174 GiB)** = norms, routers (`ffn_gate_inp`), conv1d, hyper-connections, indexer norms/proj.
  - **Total pinned dense "staff" (all 40 trunk layers + embeddings + lm_head):** **5.073 GiB**! (Plus ~72 MB MTP dense staff + optional 1.594 GiB `blk.40` MTP routed experts.)
- **Layer topology (40 blocks = 72 sublayers):**
  - **3-stream static Hyper-Connections (`n_stream = 3`):** `streams` initialized by repeating `x` across 3 streams (`[3, n_embd * n_tokens]`).
    - `read(w[3], norm)`: linear combine 3 streams with `w[3]` → RMSNorm(`eps = 1e-5`).
    - `write(mix[3,3], w[3], u)`: `streams = mix * streams + outer(w, u)`.
    - Final output: `read(hc_head_read[3], output_norm)`.
  - **Attention/Recurrent sublayer:**
    - **8 Sparse MQA layers** (`head_count_kv == 1`): `blk. 3, 7, 12, 17, 22, 27, 32, 36`.
      - `n_head = 16`, `n_head_kv = 1`, `head_dim = 256` (**NoPE — NO RoPE!**), scale `1/sqrt(256) = 1/16`.
      - **Lightning Indexer (DSA):** `indexer_n_head = 4`, `indexer_head_size = 128`, `indexer_top_k = 2048`. `k_idx = LayerNorm(indexer_attn_k * x, eps=1e-6)` cached in indexer KV; if `n_kv > 2048`, `q_idx = indexer_attn_q_b * LayerNorm(x, indexer_q_norm, eps=1e-6)`, `w_idx = (indexer_proj * x) / sqrt(512)`, `scores = lightning_indexer(q_idx, k_idx, w_idx, mask)` → exact `top_k(2048)`.
      - **KV cache per token (Q8_0, 8 trunk layers):** `8 * (272 + 272 + 136) = 5,440 B/tok = 5.3125 KiB/tok` → **1.2M unified tokens = 6.08 GiB**!
    - **32 Gated DeltaProduct (GDP) layers** (`head_count_kv == 0`): all other blocks.
      - `h = 24`, `d = 128`, `v = 64` (`v*h = 1536`), `r = 3` Householder steps, `conv_kernel = 4`, `channels = 24*(128 + 3*(128 + 64)) = 16,896`.
      - `qkv = concat(wq*x [3072], wk*x [9216], wv*x [4608])` → depthwise causal `conv1d(k=4)` → `silu`.
      - `q = L2_norm(part(0, 128, 1), 1e-6)`, `k = L2_norm(part(3072, 128, 3), 1e-6)`, `val = part(12288, 64, 3)`.
      - `beta = sigmoid(ssm_beta * x)` (`[24, 3]`), `g = softplus(ssm_alpha * x + ssm_dt_b) * ssm_a` (`[24]`, optional clamp `ssm_decay_min` if `< 0`).
      - Lowered to 3 DeltaNet micro-steps per token: decay `g` on step 0 (`0` on steps 1, 2); read with `q` on step 2 (`0` on steps 0, 1); state per head is `[128, 64]` FP32 (since `val` is 64-dim; columns 64..127 stay 0!).
      - Post-GDP: `out = out_step2 * silu(wg * x)` → per-head RMSNorm(`v=64`, `eps=1e-5`) × `ssm_norm[1536]` → `wo * out`.
      - **Recurrent state per slot (FP32 exact):** `32 * (24 * 128 * 64 + 3 * 16896) * 4 B = 24.0 + 6.2 = 30.2 MiB/slot` (× 5 slots = ~151 MiB total!).
  - **FFN / MoE sublayer:**
    - **4 Dense FFN layers:** `blk. 0, 1, 38, 39` (`n_ff = 12288`, **non-gated** `ffn_up` + `ffn_down`). Activation: **`relu_sqr_clamp(x) = relu(16 * tanh(x / 16))^2`**!
    - **8 GDP-only layers (NO FFN):** `blk. 2, 6, 11, 16, 21, 26, 31, 35`.
    - **28 Shortcut Latent MoE layers:** all remaining blocks (`blk. 3..5, 7..10, 12..15, 17..20, 22..25, 27..30, 32..34, 36..37`).
      - **Shortcut read BEFORE attention/GDP:** `routed = read(hc_moe_read, ffn_pre_exp_norm)`!
      - **Shared read AFTER attention/GDP:** `cur = read(hc_ffn_read, ffn_norm)`.
      - Router: `logits = ffn_gate_inp * routed` (`512`), `probs = sigmoid(logits)`, `sel = probs + exp_probs_b` (`router_bias_space = "score"`), `top_k(sel, 10)`, gather `w = probs[ids]`, normalize `w /= max(sum(w), 6.103515625e-5)`, scale `w *= 3.16`.
      - Latent path: `lat = ffn_latent_down * routed` (`768`) → 10 MXFP4 experts (`768 -> 4096 -> relu_sqr_clamp(16) -> 768`, weighted sum) → RMSNorm(`ffn_routed_norm`, `768`) → `ffn_latent_up` (`3072`).
      - Shared path: `shared = ffn_down_shexp * relu_sqr_clamp(ffn_up_shexp * cur, 16)` (`3072 -> 4096 -> 3072`, Q8_0).
      - Output: `shared + ffn_latent_up(lat)` → `write(hc_ffn_mix, hc_ffn_write, out)`.
  - **MTP Layer (`blk.40`, separate GGUF):**
    - No hyper-connections! Standard residual: `e = RMSNorm(embd(tok), nextn.enorm)`, `h = RMSNorm(hidden, nextn.hnorm)`, `x = nextn.eh_proj * concat(e, h)` → Sparse MQA (`blk.40`) + residual → Shortcut MoE (`routed = RMSNorm(x, ffn_pre_exp_norm)`, `cur = RMSNorm(res, ffn_norm)`) + residual → `RMSNorm(nextn.shared_head_norm)` → `output.weight`.

## User Requirements & Design Constraints
- **Name:** `chonky-girl`
- **Slots & KV:** 4 × 400K main + 1 × 60K `X-Lane: utility`, 1.2M unified lazy-slab Q8_0 KV pool (idle slabs lend RAM to the expert desk).
- **Cold Session Shelf (L2):** `/Volumes/skeggsdrive/shelf/chonky-girl`, hard 20 GB LRU cap (`F_NOCACHE`), FP32 GDP + Q8 KV checkpoints spilled on RAM eviction AND clean `SIGTERM` flush.
- **SSD Streaming:** Pure LRU expert desk (~33–40 GiB = **75–89% of all routed experts in RAM**!), desk-first execution, single event-gated command buffer, prefill reading-room carousel, 1× vs 2× SSD dynamic striping (benchmarked during build). **NO learned/trained lookahead prediction model.**
- **Multi-session + MTP:** Batch-adaptive MTP (on at low concurrency, scaled down/off at higher concurrency, validated via A/B/A) + 1-token utility piggyback.
- **Vision:** Lazy-loaded `mmproj-BF16.gguf` (Pixtral 30-layer ViT, 0 MiB idle, dedicated `MTLCommandQueue`).
- **Public-Shareable Design:** Keep everything clean, general, and portable for sharing publicly — no hardcoded personal paths in engine/scripts, no personal-trace learned predictors, full standard OpenAI `/v1/chat/completions` & Anthropic `/v1/messages` compliance (with optional `--no-utility-lane`, CLI/env-configurable paths & memory ceilings, and `hw.memsize`-based auto-defaults).
- **Primary Reference Clients (for real-world testing):**
  1. **OpenCode** (`/v1/chat/completions`, concurrent coding sessions, strict Zod JSON tool schemas, incremental tool-argument streaming, long coding contexts 32K–400K).
  2. **Sidekick** (Anthropic `/v1/messages` API with SSE streaming, `thinking` + `thinking.budget_tokens`, `tool_use`/`tool_result`, prior-turn thinking preservation, `X-Lane: utility`, vision images, accurate `cache_read_input_tokens`).

## Step 2–4 Engineering Log & Empirical Findings
- **Step 2 (Exact Unfused Parity, `b03d7bf`):** 7/7 Tekken v15 probes exact; 15/15 surgical checkpoints PASS; 65/65 (100%) teacher-forced top-1 exact; 64/64 free-running greedy exact; 0.00 MB swap. Baseline: `48.03 tok/s` warm prefill, `7.31 tok/s` warm decode.
- **Step 3 (Metal 4 `matmul2d` + Lazy-Slab Paged KV + Aliased Scratch, `d574d1f`):**
  - `chonk_kv_pool` lazy slabs (340 MiB/slab, 19 slabs = 1.24M tok, `0 slabs` at load) with dynamic KV↔desk RAM lending (`chonk_desk_set_active_slots`).
  - Aliased scratch arena: `283.2 MiB` @ `ub=1024`, `142.1 MiB` @ `ub=512` (fixed 16 MiB `idx_scores` cap + sub-chunked indexer for 1.2M context).
  - 1-layer pipelined deferred desk unpin (`57 → 29` host syncs/tok).
  - Warm base decode: **`26.61 tok/s`** (`3.50× llama.cpp`), warm prefill: **`123.97 tok/s`** (`38.7× llama.cpp`), 0.00 MB swap.
- **Step 4 (Decode Tuning, Native MTP Layer 40, 1× vs 2× SSD Benchmark, `ffb64ef` + `1d8caef`):**
  - **Vectorized loads + decode fusions (`ffb64ef`):** `packed_char4`/`packed_uchar4` + `float4`, skip redundant `memoryBarrierWithScope` on `MTLDispatchTypeSerial` encoders, fused `linear_q8_0_act` (`relu_sqr_clamp`) + `add_hc_write_mix`. Base warm decode → **`28.70 tok/s`** (**3.78× `llama.cpp` base `7.6 tok/s`**), warm prefill → **`132.5 tok/s`**.
  - **MSL register-spill trap (critical A/B lesson):** Dynamic-index local arrays (`float bsum[8]` indexed by runtime `t`) spill to thread-local DRAM on Apple GPU (`-29%` regression: `33.5 → 26.6 tok/s`). Replacing with `template <uint NT>` / `template <uint NB>` (`#pragma unroll`) eliminated spills completely (`verify` dropped `4366 → 2972 ms`).
  - **Native MTP Layer 40 (`1d8caef`):** Pinned all 512 MXFP4 experts + dense staff (`1.82 GiB` total, reusing trunk `token_embd`/`output.weight` to save `1.60 GiB`) → single command buffer, 0 SSD I/O, **`4.13 ms/draft`**! Zero-replay FP32 GDP snapshot/rollback (`121 MiB` for `K<=4`, `~0.4 ms` rollback).
    - **128/128 (100%) exact greedy parity** across `K = 1, 2, 3, 4` vs non-MTP base decode (`0.00 MB` swap, `39.45 GiB` total wired = `24.5 GiB` free!).
    - `K=2, p_min=0.4`: **`35.86 tok/s`** (**`1.25×` base**, **`4.54× llama.cpp` MTP `7.9 tok/s`**), `73.0%` acceptance (`2.05 tok/round`), `132.5 tok/s` warm prefill (**`30.1× llama.cpp` MTP `4.4 tok/s`**).
  - **1× SSD vs 2× SSD Striping Benchmark (F_NOCACHE, 3,929 cold expert misses = 12.23 GiB):**
    - 1× TB5 external SSD: `desk_io = 1322.5–1393.6 ms` (`25.55–26.54 tok/s` cold prefill).
    - 2× (TB5 external + internal NVMe via `--mirror`): `desk_io = 858.7–864.4 ms` (`36.13–36.43 tok/s` cold prefill) → **`1.54×–1.61×` faster SSD streaming (+42.6% cold prefill)**!
    - Warm steady-state decode (32 GiB desk, 97.7% hit rate): 1× SSD adds only ~3.3 ms/tok, so 1× SSD is completely fine for everyday use, while `--mirror` provides a real `1.6×` streaming boost when desired.
- **Step 5 (Multi-Session Scheduler, CoW Prefix Tree, Cold SSD Shelf, `3f9e673` + Wave 5C):**
  - **Ragged multi-slot batched decode (`B = 1..5` slots):** 5 ragged-slot Metal 4 kernels (`gdp_conv1d_silu_slots`, `gdp_step_slots`, `kv_store_q8_slots`, `indexer_score_slots`, `mqa_attn_slots`) over slot-major FP32 GDP (`30.2 MiB/slot`) + unified 1.2M lazy-slab Q8_0 KV pool.
  - **Full 40-layer Tier-A Determinism Proof:** `B = 4` forward `[0,1,2,3]` AND reversed `[3,2,1,0]` vs solo `B = 1` → **`memcmp == 0` (`max_diff = 0.00e+00`) across all 4 slots & all 262,144 logits!** Checkpoint export/import & CoW prefix attach → **`memcmp == 0`**.
  - **Live Multi-Session Throughput (warm 32 GiB desk, 0.00 MB swap):**
    - `C1 (B=1)`: `28.7 tok/s` base / **`35.86 tok/s`** with Native MTP (`K=2, p_min=0.4`)
    - `C2 (B=2)`: **`42.55 tok/s` agg** (`21.27 tok/s/user`, `47.0 ms/step`)
    - `C3 (B=3)`: **`55.49 tok/s` agg** (`18.50 tok/s/user`, `54.1 ms/step`)
    - `C4 (B=4)`: **`62.43 tok/s` agg** (`15.61 tok/s/user`, `64.1 ms/step` — **8.2× `llama.cpp` aggregate!**)
  - **Hybrid GDP checkpoint boundary invariant (caught by `test_scheduler`):** Never tag a mid-page GDP state with `n_full * 64`! Align prefill chunks to exact 64-token page boundaries (`n_prompt & ~63u`) and snapshot only when `(seq_pos % 64) == 0`. Verified exact reboot restore through L2 `chonk_shelf` (`SIGTERM` flush → destroy → fresh scheduler → `CHONK_CACHE_L2_SHELF` bit-exact token match).

## Optimization Rounds 1–6 Engineering Log & Empirical Findings (34 Committed Wins)
- **Hot Expert Desk Sizing (`28 GiB → 32 GiB`):** Upgrading from `28 GiB` (`8,995` slots) to `32 GiB` (`32,768 MiB`, `10,280` slots = **71.7% of all 14,336 routed experts in RAM**) lifted steady-state warm decode & multi-session throughput (`+7.9..+9.3%`) while keeping **`>= 18 GiB` free** and **`0.00 MB` swap delta** on 64 GiB M5 Pro (`~41.2 GiB` peak wired with MTP + KV slabs).
- **Belady-Optimal MRU Eviction (`R2-1`):** Under cyclic prefill sweeps (`n_unique >= 32`) where active experts exceed desk capacity, pure LRU suffers 0% cyclic thrashing. Switching eviction to MRU during prefill sweeps lifted 18.7K cold hit rate `4.3% → 67.5%` (**`3.67×` less SSD stall**). Adding frequency-guided MRU probation (`R5-7`) cut misses `-5.9%`, but Chunks 2..N SSD I/O was already 100% hidden behind `hit_gpu`.
- **Shortcut-MoE Pre-Attention Routing + Full-Layer SSD/GPU Overlap (`R3-12`):** Because NemoChonk's MoE router reads `streams` *before* attention/GDP, launching router + `ffn_latent_down` + async NVMe SSD miss reads *before* GDP/MQA hides SSD DMA behind the entire attention/GDP + shared-expert + RAM-hit MoE sublayer (`C2-pp +12.7%`, `C1 +9.4%`). *Trap (`R6-2`):* Giving up this `hit_gpu || SSD` overlap to yield during SSD waits regresses both `p99_ITL` (`+11.5%`) and `pf` (`-1.1%`).
- **Multi-Session Scheduling & Interleaving (`R3-1`, `R3-2`, `R3-3`, `R3-6`, `R3-8`, `R4-4`, `R5-6`):**
  - Layer-preemptible `U=2048` prefill with **zero-overshoot pre-layer yield (`budget_ms = 40 ms`)** + decode-hot desk protection (gated on `budget_ms > 0`) + ragged multi-slot concurrent prefill batching + batched multi-slot MTP (`B = 2..4` + 1-tok utility piggyback) + per-request MTP EMA isolation (`12`-step cooldown recovery) + kqueue batch wakeup & `1.5 ms` idle-to-prefill micro-coalescing + utility-lane 1-pass prefill (skipping 64-tok split & L1 ckpt eviction).
  - Net impact on `C_pf_dec` (6K prefill during active decode): `dec_during_pf` **`2.38 → 20.54 tok/s` (`8.63×`)**, `p99_ITL` **`1,818 → 121.5 ms` (`15.0×` lower!)**, `pf` **`256 → 603.2 tok/s` (`2.36×`)**.
- **Apple M5 Pro Metal 4.1 (`MTLLanguageVersion4_1`, macOS 27) Hardware Neural Accelerator Roofline (Empirically Measured):**
  - `half × half` (`64×128×32`): **`25.81 TOPS`** (`4.493 ms`). Our `linear_q8_0_gemm` achieves **`20.88 TOPS`** (**81% of FP16 peak** including on-the-fly Q8_0 dequant!).
  - `int8_t × int8_t` (`64×128×64`): **`48.82 TOPS`** raw (`1.89×` FP16), **but** per-32-block `cI[i]` rescaling inside the K-loop drops to `5.34 TOPS` (`4×` slower than FP16!).
  - `half × int8_t` (`64×128×32`): **`28.51 TOPS`**.
  - `fp8_e4m3 × fp8_e4m3` (`64×128×64`, Metal 4.1): **`28.43 TOPS`** raw, **but** on-the-fly `metal::pack<metal_fp8_e4m3_format>` on Q8_0 drops to `20.23 TOPS` (slower & lower precision than FP16 `20.88 TOPS`).
  - `half × mxfp4` (`tensor_blockwise<tensor_plane_scales, metal_fp8_ue8m0_format, 32, 1>` + `metal_fp4_e2m1_format`, Metal 4.1): **`16.3–20.15 TOPS`** (slower than our hand-tuned `DB2` `half4` LUT kernel; requires static/dynamic extent multiple of 128 bytes = 256 FP4 elems).
- **Critical Metal 4 Compiler & Kernel Traps (Empirically Proven):**
  1. **`cT[i]` post-loop penalty (`R6-4`):** Even a runtime-untaken `if (args.relu_clamp > 0.0f) { for (i < cT.get_capacity()) cT[i] = ...; }` inside a `matmul2d` kernel forces Metal 4 to serialize/spill the cooperative tensor, costing **`-24%` throughput** (`20.4 → 16.4 TF/s`)! Splitting into compile-time `WITH_RELU = false` vs `true` immediately reclaimed `162 ms/chunk`.
  2. **Dynamic `BK = 0` with `BN >= 64` hang:** Passing `matmul2d_descriptor(BM, BN, 0, ...)` with `BN >= 64` hangs Metal 4 compilation/execution. Always pass explicit `BK` (e.g., `32` or `64`) for SRAM-tiled kernels.
  3. **2-Stage Chunk-Wise Parallel Metal 4 TC GDP (`R6-1`):** Fusing `conv1d_silu` + `BC=16, R=3 -> M=48, D=128, V=64, VT=16` (`6.5 KiB` S2 SRAM, reusing `mixed_buf` for `0.00 MiB` extra RAM) ran **`3.37×` faster** than sequential `gdp_step_oct` (`228.9 → 67.9 ms/chunk`).
  4. **Decode Roofline & Kernel Fusions (`R3-11`, `R3-17`, `R3-18`, `R6-4`):** Single-CB GPU-direct (`chonk_ops_moe_pack_indirect`), `8lpb` Q8_0 (`NR=2`), `4lpb` MXFP4 MoE (`NB=1..4`), 1-pass `float4` `hc_read_rmsnorm` / single-read `hc_read_rmsnorm_dual`, fused `moe_weighted_reduce_rmsnorm`, and zero-barrier `gdp_post_norm_v64` pushed `C4` decode to **92–99% of M5 Pro's 273 GB/s DRAM ceiling** (`moe_exp` 92%, `gdp` 99%, `lm_head` 98%).
- **Real-World `temp > 0` Sampler & Speculative Verification (`R6-6`, `R6-7`):**
  - Full-vocab `qsort(262,144)` on `top_k=0, top_p=0.95, min_p=0.0` (standard OpenAI/Anthropic client payload) took `17.55 ms/tok` (`140 ms/step` at `C4`), crushing `C4` to `38.2 tok/s`!
  - Replacing with an exact zero-malloc 84-bucket `0.25`-logit + 30-bucket fallback (`R6-6`) and then **GPU `logit_stats`-assisted 16-wide NEON sparse sampling (`0.009–0.022 ms`!) + zero-`memset` sparse `chonk_sampler_spec_verify_sparse` (`R6-7`)** eliminated `8 × 1 MiB memset` + `4 MiB` dense residual scans per `C4` step:
    - `OpenAI (t=0.6, top_p=0.95, min_p=0)`: `C4` **`38.2 → 99.8–102.6 tok/s` (`2.61–2.69×` faster!)**, `p99_ITL` `213 → 83 ms`.
    - `NemoChonk default (t=1.0, min_p=0.005)`: `C4` **`115.2 tok/s` (`28.8/user × 4`, `p99 = 69.6 ms`)**, `C1 = 50.4–51.2 tok/s`.
    - Truncating the speculative draft proposal `q(x)` at `max_l - 12 * temp` (`exp(-12) = 6.1e-6`) avoids `262K expf()` overflow at `temp = 1.0` while remaining **100% mathematically lossless** under rejection verification (`200/200` bit-exact sparse vs dense, `200K` draws `z = 1.566`).




