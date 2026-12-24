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
