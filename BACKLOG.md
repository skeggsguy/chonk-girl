# Optimization Backlog & Measured A/B Results — `chonk-girl`

All measurements on Apple M5 Pro (64 GiB unified memory, 273 GB/s DRAM, 25.62 TFLOP/s FP16 `matmul2d`, 1× TB5 SSD 5.72 GB/s) with **0.00 MB swap delta** via `scripts/gate.sh`.

## Outer Loop Round 1 Wins (Step 7)

| ID | Change | Before | After | Gain | Parity |
|---|---|---:|---:|---:|---|
| **OPT-1A/B/C** | Single-read SIMD `indexer_score_paged`/`_slots` + 4-pass 8-bit radix histogram `indexer_topk` + barrier-free 1-simdgroup/head `mqa_attn` | 3.2K decode `14.84 tok/s`, pp `77.64 tok/s` | 3.2K decode `19.07 tok/s`, pp `81.63 tok/s` | **+28.5%** long-ctx decode | `test_ops` `memcmp == 0` |
| **OPT-1D** | Register-resident 256-TG `gdp_step`/`_snap`/`_slots` + `gdp_post_norm` (0 per-token DRAM writes of `S`, 0 barriers) | 3.2K pp `81.63 tok/s`, dec `19.07 tok/s` | 3.2K pp `91.36 tok/s`, dec `19.59 tok/s` | **+11.9%** pp, **+2.7%** dec | `memcmp == 0` |
| **OPT-2** | Incremental chunked Native MTP prefill in `chonk_scheduler.c` (MTP K=2 active on ALL prompts > 512 tok) | 4.8K server dec `15.44 tok/s` | 4.8K server dec **`31.74 tok/s`** | **+105.6% (2.06×)** | 128/128 greedy exact |
| **OPT-3** | Metal 4 `matmul2d` Tensor Core grouped MXFP4 MoE GEMM (`BM=32, BN=64, BK=32`) + Layer 40 prefill + `U=2048` | 509-tok `moe_exp = 3,589.6 ms` | `moe_exp = 469.3 ms` (**7.65×**); 37.7K server pp `489.7 tok/s` | **4.3×–5.6×** pp | `test_ops` `< 5e-3`, 5/5 recall |
| **OPT-4** | 2-row-per-simdgroup `linear_q8_0` & `moe_mxfp4_up` (`T=1`) + `28 GiB` safe auto desk budget | MTP K=2 `35.86`, C4 `45.97` | MTP K=2 **`41.80`**, CLI C4 **`63.06`** | **+16.6%** MTP | 128/128 MTP, `B=4 memcmp==0` |

## Outer Loop Round 2 Wins (Post-Profile Deep Optimization)

| ID | Change | Before (R1) | After (R2) | Gain | Parity |
|---|---|---:|---:|---:|---|
| **R2-1** | **Belady-optimal MRU cyclic-sweep prefill eviction (`n_unique >= 32`) + O(1) `empty_slots` tracking** in `chonk_desk.c` (eliminates pure-LRU 0% cyclic thrashing when 28 GiB desk holds ~90% of active experts) | 18.7K pp `239.1 tok/s` (`4.3%` hit, `30.7s` SSD wait) | 18.7K pp **`331.2 tok/s`** (`67.5%` hit, `8.35s` SSD wait) | **+38.5%** pp (**3.67×** less SSD stall, A/B/A drift `1.0%`) | `test_desk` cyclic test + exact |
| **R2-2** | **Double-buffered `BM=64, BN=64, BK=32` Metal 4 `matmul2d`** (`16 KiB` union SRAM, 1 barrier/K-step, direct `cT.store` for Q8_0) + **hot-expert `BM=64` work-tile splitting** + **8-row weight-reusing FP32 linears** (`route`, `ssm_alpha/beta`, `idx_proj`) + **RAM-hit `moe_down_gemm` overlapped inside `hit_cmd`** | 18.7K pp `331.2 tok/s` (`56.6s`) | 18.7K pp **`494.3 tok/s`** (`37.9s`, `511.9` fwd) | **+49.3%** pp | `test_ops` all 35 kernels PASS |
| **R2-3** | **Metal 4 `matmul2d` Tensor Core Chunked Lightning Indexer** (`BQ=32 × BK=32 × D=128`, `18 KiB` SRAM, dequantizing `K_idx` once per TG for all 32 heads) | 18.7K `mqa = 6,708.5 ms`; 49.3K pp `247.4 tok/s` | 18.7K `mqa = 4,806.4 ms`; 49.3K pp **`547.6 tok/s`** (`U=2048`) / `573.1` (`U=4096`) | **-28.4%** MQA @ 18.7K; **2.21×** @ 49.3K | `test_ops` `max_abs_diff = 4.81e-05` |
| **R2-4** | **Decode & GDP kernel wave:** `NR=2` `moe_mxfp4_down_acc` + `NR=2` `linear_q8_0_batch` (`T=2..4`) + **4-simdgroup parallel Split-KV MQA** (`Grid=(H_q, T)`, 4× occupancy at `T=1`) + **4-row-per-simdgroup `gdp_step_quad`** | 18.7K dec `30.01`, `gdp=8.58s`; MTP K=2 `41.80`; C4 `63.06` | 18.7K dec **`33.60`** (`mqa` **2.0×** faster/tok), `gdp=7.66s`; MTP K=2 **`42.54`**; C4 **`70.63`** | **+12.0%** long-ctx dec & C4; **-10.8%** GDP | 128/128 MTP exact, `B=4 memcmp==0` |
| **R2-5a** | **8-head Shared-KV Cooperative MQA Prefill** (`BKV=8`, `8 KiB` cooperative `sK`/`sV` SRAM, 8× less KV DRAM & dequant) | 18.7K `mqa = 4,736.5 ms`; 49.3K pp `547.6 tok/s` | 18.7K `mqa = 3,046.2 ms`; 49.3K pp **`606.3 tok/s`** (`625.8` fwd); 37.7K server pp **`979.0 tok/s`** | **-35.7%** MQA; **2.00×–2.12×** server PP across 32K–75K | `test_ops` `< 1e-3`, 5/5 recall |

## Post-Round-2 Per-Op Profile & Playbook Audit (Outer-Loop Stop Verification)

Fresh post-win `CHONK_PROFILE_DETAIL=1` at 18,731 tok (`U=2048`, 1× SSD, `33,230 ms` fwd = `563.7 tok/s`; 49.3K = `625.8 tok/s` fwd; 37.7K warm server = `979.0 tok/s`):
- `hit_gpu + moe_exp`: `7,317 + 3,282 = 10,599 ms` (**31.9%**) — ~53% of raw FP16 Tensor Core peak including on-the-fly MXFP4 dequant + gather/scatter.
- `desk_io`: `9,452 ms` cold 18.7K (**28.4%**, includes ~5.0s cold Chunk-1 desk fill) / `13,504 ms` at 49.3K (**17.1%**).
- `gdp`: `7,684 ms` (**23.1%**) — ~5.8s in double-buffered `BM=64` Q8_0 `matmul2d` projections, ~1.8s (5.4%) in `gdp_step_quad`.
- `mqa`: `3,046 ms` (**9.2%**) — split across Q/K/V/O GEMMs (~1.3s), Tensor Core indexer (~0.6s), 4-pass radix top-K (~0.4s), and 8-head Shared-KV MQA (~0.7s).
- `route + dense`: `1,970 + 975 = 2,945 ms` (**8.9%**).

**Playbook Techniques Explicitly Audited & Not Adopted:**
- **`.q4p` / `.q8p` offline repacking:** Would duplicate ~45 GiB of model weights on external SSD and break zero-copy GGUF layout.
- **Chunkwise parallel WY GDP recurrence:** After `gdp_step_quad`, the recurrence itself is ~5.4% of wall time; even a 2× speedup on rank-2 Householder GDP yields `< 3%` end-to-end (below the 5% win bar).
- **Trained routing lookahead predictor:** Explicitly excluded by user requirement (general, non-personalized engine).
- **`U = 4096` default micro-batch:** Measured `+4.7%` at 49.3K (`547.6 → 573.1 tok/s`) at a cost of `+588 MiB` scratch (`593 → 1,181 MiB`) and higher concurrent decode ITL stutter; keeping `U = 2048` default for balanced multi-session serving.
- **2× SSD `--mirror`:** Already wired and tested in `chonk_desk.c`; current host has 1 external NVMe mounted.

## Outer Loop Round 3 — Multi-Session Speed, Prefill-During-Decode Stutter & Batched Kernels

Baseline (`56b9b0e`, 28 GiB desk, 1× TB5 SSD, 0.00 MB swap):
- `C_pf_dec` (6K prefill while Session A decodes): `dec_during_pf = 2.38 tok/s` (`p99/max ITL = 1,714–1,922 ms`), `pf = 256.0 tok/s` (`23.5s` TTFT).
- `C1 Turn 1 → Turn 2 cached`: `42.48 → 26.25 tok/s` (−38.2%; L1 cache hit disabled MTP).
- `C2-util` (1 main + 1 utility): `main pre=45.6 / during=20.19 / post=28.3 tok/s` (utility dropped main >2× and permanently killed MTP).
- `C2` (`B=2`): `46.4 tok/s` agg (`23.20/user`, 55% of 84.7 base ceiling). `C4` (`B=4`): `53.25 tok/s` server (`13.31/user`, 40% of 132.6 ceiling). `C4-4k`: `540 tok/s` PP, `40.8 tok/s` TG (`p99 ITL = 856 ms`).
- Per-op CLI `B=4` profile (`CHONK_PROFILE_DETAIL=1`): `moe_exp+hit_gpu = 47.7%`, `gdp = 25.1%`, `route = 9.6%` (`linear_f32_batch` spilling `float acc[8]` for `nt=2..7`!), `lm_head = 6.5%` (96% DRAM ceiling), `mqa+dense = 6.8%`, `desk_io = 4.3%`.

| Item | Regime | Metric | Current vs Ceiling | Est. Gain (Amdahl) | Basis | Status | Measured Result |
|---|---|---|---|---|---|---|---|
| **[R3-1] Layer-preemptible `U=2048` prefill + decode-burst interleaving + decode-hot desk protection** | `C_pf_dec`, `C4-4k`, `C2-pp` | `dec_during_pf`, `p99 ITL`, `agg_pp` | `2.38 tok/s`, `1818 ms`, `256 tok/s` | +300% dec during PF, 4× lower ITL, +25% PP | Live `bench_multisession` | **Done** | **A/B/A WIN:** `C_pf_dec` dec **`2.38 → 11.23 tok/s` (4.72×)**, `p99 ITL` **`1818 → 330 ms` (5.5×)**, PF **`256 → 328 tok/s` (+28.1%)**; `C4-4k` PP **`+19.1%`**, TG **`+50.6%`**, ITL **`4.9×` lower**; 40-slice `memcmp==0`, 0.00 MB swap |
| **[R3-2] Per-slot MTP Layer 40 (all slots `0..3`) + KV-only early-return catchup + L1 CoW MTP KV checkpoints + post-batch sync** | `C1 Turn2`, `C2-util`, multi-slot solo | Turn-2+ cached TG, post-util TG | Turn2 `26.76`, post-util `27.72` vs `43` | +35% Turn2+ cached TG, +25% post-util TG | `bench_multisession` | **Done** | **A/B/A WIN:** `C1 Turn2 cached` **`26.76 → 36.56 tok/s` (+36.6%)**, `C2-util post` **`27.72 → 35.09 tok/s` (+26.6%)**, CLI MTP K=2 **`43.11 tok/s`** (`commit=0.42ms/rnd`, 128/128 exact), 0.00 MB swap |
| **[R3-3] Ragged Batched Multi-Slot MTP (`B=2..4` + 1-tok utility piggyback) w/ Batched Layer-40 Drafting** | `C2`, `C4`, `C4-4k`, `C2-util` | Multi-session spec `agg tok/s` | `C2=51.0`, `C4=63.9`, `C2-util=19.9` | +15–45% `C2`/`C4`, +50% `C2-util` main | `bench_multisession` + `CEILINGS.md` | **Done** | **A/B/A WIN:** `C2-util` main during util **`19.90 → 30.33 tok/s` (+52.4%)**, `C2` **`51.01 → 59.57 tok/s` (+16.8%, 29.79/user)**, `C4` **`63.94 → 70.86 tok/s` (+10.8%)**, `C4-4k` **`73.10 → 79.74 tok/s` (+9.1%, 19.93/user)**; CLI 4-config parity 100% EXACT (`48/48`, `96/96`), `memcmp==0`, 0.00 MB swap |
| **[R3-4] `NR=2` Grouped MXFP4 MoE (`up`/`down`) + Register-Specialized `linear_f32_batch` (`route` spill fix) + Compact Hit/Miss Dispatch** | `C2`, `C4`, MTP verify (`T=2..15`) | Batched TG & verify `tok/s` | `moe=47.7%`, `route=9.6%` @ `B=4` | +15–25% `B=2..4` & MTP verify | `--profile` `B=4` | **Done** | **A/B/A WIN:** `route` **`116.3 → 47.6 ms` (2.44×)**, `moe` **`-14.2%`**; CLI `C4` **`69.76 → 77.57 tok/s` (+11.2%)**, `C3` **`+8.4%`**, `C2` **`+5.8%`**; Server `C4` **`58.93 → 66.20 tok/s` (+12.3%)**; `B=4 memcmp==0`, 0.00 MB swap |
| **[R3-5] `MTLDispatchTypeConcurrent` Encoding + Audited Barriers + Non-Aliased Shared/Routed MoE + `NR=2` `linear_q8_0_batch` (`T=5..8`)** | `C1`–`C4`, batched MTP verify | All decode & verify regimes | Serial dispatch + `NR=1` at `T=5..8` | +5–15% `B=1..4` & MTP | `chonk_ops.c` + `metal-apple-silicon.md` | **Done** | **A/B/A WIN:** Server `C1 Turn1` **`38.38 → 42.82 tok/s` (+11.6%)**, `C1 Turn2 cached` **`38.53 → 42.90 tok/s` (+11.3%)**, `C2` **`57.29 → 60.54 tok/s` (+5.7%, 30.27/user)**, `C4` **`78.87 → 83.19 tok/s` (+5.5%, 20.80/user)**; CLI `C4` **`76.18 → 81.35 tok/s` (+6.8%)**; `B=4 memcmp==0` + 100% MTP parity, 0.00 MB swap |
| **[R3-6] Ragged Multi-Slot Concurrent Prefill Batching (pack 2–5 prefilling slots into 1 `U=2048` pass)** | `C2-pp`, `C4-4k` PP | Concurrent `agg_pp tok/s` | `C2-pp=508.7`, `C4-4k=615.2` | +15–30% concurrent PP | `bench_multisession` | **Done** | **A/B/A WIN:** `C2-pp` **`508.7 → 604.1 tok/s` (+18.8%)** (`ttft_a` `-22.6%`); `C4-4k` PP **`615.2 → 653.4 tok/s` (+6.2%)**, TG **`81.13 → 93.64 tok/s` (+15.4%, 23.41/user)**; `C4` **`78.88 → 84.77 tok/s` (+7.5%)**; 16-slice ragged PF `max_diff=0.00e+00`, 0.00 MB swap |
| **[R3-7] GPU Online-Softmax `logits_stats` Tail + Zero-Copy Unified Logits + Zero-Malloc Sampler** | Server `C1`–`C4`, `C4-4k` | Server `agg tok/s`, `p99 ITL` | `C4=84.45`, `C2=60.30` | +5–10% server `C2`–`C4` | `bench_multisession` + CPU tail audit | **Done** | **A/B/A WIN:** Server `C4` **`84.45 → 91.48 tok/s` (+8.3%, 22.87/user, `wall_agg +7.3%`)**, `C2` **`60.30 → 62.97 tok/s` (+4.4%, 31.48/user)**, `C4-4k` **`78.70 → 81.47 tok/s` (+3.5%)**, `C1` **`+2.6%–+2.8%`** (`44.43 tok/s`), `test_sampler` **`0.196 ms`**; 100% exact text parity, `test_ops` R3-7 exact, 0.00 MB swap |
| **[R3-8] Per-Request MTP EMA Isolation + 12-Step Cooldown Recovery + `/health` MTP Telemetry** | All multi-session server workloads | Sustained MTP availability | Global `<0.30` latch permanently killed MTP after `C_pf_dec` | +13–77% post-hard-prompt TG | Full 7-case `bench_multisession` | **Done** | **A/B/A WIN:** `C2-util` main pre **`23.50 → 41.61 tok/s` (+77.1%)**, during **`19.54 → 34.47 tok/s` (+76.4%)**; `C2` **`51.41 → 65.09 tok/s` (+26.6%, 32.55/user)**; `C4` **`80.59 → 91.24 tok/s` (+13.2%, 22.81/user)**; `C_pf_dec` dec **`+5.4%`**, PF **`+5.3%`** (`363.6 tok/s`); `S10` PASS, 0.00 MB swap |
