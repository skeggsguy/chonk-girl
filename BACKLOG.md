# Optimization Backlog & Measured A/B Results — `chonk-girl`

All measurements on Apple M5 Pro (64 GiB unified memory, 273 GB/s DRAM, 25.62 TFLOP/s FP16 `matmul2d`, 1× TB5 SSD 5.72 GB/s) with **0.00 MB swap delta** via `scripts/gate.sh`.

## Completed Optimization Wins (Step 7)

| ID | Change | Before | After | Gain | Parity |
|---|---|---:|---:|---:|---|
| **OPT-1A/B/C** | Single-read SIMD `indexer_score_paged`/`_slots` (32×–128× less KV I/O) + 4-pass 8-bit radix histogram `indexer_topk` (8.25× fewer passes) + barrier-free 1-simdgroup/head `mqa_attn` (0 TG barriers) | 3.2K decode `14.84 tok/s`, prefill `77.64 tok/s` | 3.2K decode `19.07 tok/s`, prefill `81.63 tok/s` | **+28.5%** long-ctx decode | `test_ops` `memcmp == 0` |
| **OPT-1D** | Register-resident 256-TG `gdp_step`/`_snap`/`_slots` + `gdp_post_norm` (holds `S[h,j,0..127]` in 4 FP32 regs/lane across all `T` tokens — 0 per-token DRAM writes of `S`, 0 TG barriers) | 3.2K prefill `81.63 tok/s`, decode `19.07 tok/s` | 3.2K prefill `91.36 tok/s`, decode `19.59 tok/s` | **+11.9%** prefill, **+2.7%** decode | `memcmp == 0` (`gdp_step` vs `_snap` vs `_slots`) |
| **OPT-2** | Incremental chunked Native MTP prefill in `chonk_scheduler.c` (enables MTP K=2 on ALL prompts > 512 tokens, not just single-chunk!) | 4.8K server decode `15.44 tok/s` | 4.8K server decode **`31.74 tok/s`** | **+105.6% (2.06×)** | 128/128 greedy exact |
| **OPT-3** | **Metal 4 `matmul2d` Tensor Core grouped MXFP4 MoE GEMM** (`moe_mxfp4_up_gemm` + `down_gemm`, `BM=32, BN=64, BK=32`) for prefill `T>=16` + Layer 40 prefill + `U=1024/2048` micro-batching | 509-tok `moe_exp = 3,589.6 ms` (`81.4 tok/s` cold); 4.8K prefill `84.4 tok/s` | `moe_exp = 469.3 ms` (**7.65× faster!**); 4.8K prefill `365.6 tok/s`; 18.9K prefill `473.2 tok/s` (U=1024) | **4.3×–5.6×** prefill | `test_ops` `< 5e-3`, 100% NIAH exact |
| **OPT-4** | 2-row-per-simdgroup `chonk_ops_linear_q8_0` & `chonk_ops_moe_mxfp4_up` (`T=1`) + 28 GiB safe auto desk budget (keeping > 20 GiB free idle, ≥ 16 GiB under full load) | Base `28.70 tok/s`, MTP K=2 `35.86 tok/s`, Server C4 `45.97 tok/s` | Base **`30.52 tok/s`**, MTP K=2 **`41.80 tok/s`**, CLI C4 **`63.06 tok/s`**, Server C4 **`52.25 tok/s`** | **+16.6%** MTP, **+13.7%** Server C4 | **128/128 exact MTP**, **`B=4 memcmp == 0`** |

## Remaining Theoretical Headroom (Diminishing Returns)
- **Decode (`30.52 tok/s` base, `41.80 tok/s` MTP K=2):** Base decode is at `61.8%` of the `49.38 tok/s` DRAM-only ceiling (including live SSD misses and 40-layer routing overhead), and **5.29×** `llama.cpp` MTP (`7.9 tok/s`). Further gains require fused QKV+gate weight packing (which breaks zero-copy GGUF layout).
- **Prefill (`473–700+ tok/s`):** At `U=1024` we hit **96.7%** of the `489.4 tok/s` 1× SSD NVMe-carousel hardware ceiling; `U=2048` and optional 2× SSD `--mirror` push further toward the compute ceiling.
