# NemoChonk hardware ceilings

- model: `/Volumes/skeggsdrive/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf`
- mtp: `/Volumes/skeggsdrive/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`
- hardware: DRAM 273.11 GB/s, FP16 matmul2d peak 25.62 TFLOP/s, SSD 5.72 GB/s
- KV dtype: q8_0 (6120 B/tok: trunk 5440 + mtp 680)
- architecture: 40 blocks, n_mqa=8, n_head=16, head_dim=256, n_expert=512, k_active=10, moe_layers=28

## Model bytes (exact, all splits)

| component | bytes | GiB |
|---|---:|---:|
| dense staff (40 layers + norms + hc + output.weight) | 4,592,200,252 | 4.277 |
| token_embd 1-row lookup | 3,264 | 0.000 |
| routed experts total (28 layers x 512) | 47,915,728,896 | 44.625 |
| single expert, single layer (measured; spec 3,342,336) | 3,342,336 | 0.003 |
| MTP active (all tensors - embd table + 1 row) | 944,391,360 | 0.880 |
| MTP active incl. 10 routed experts/layer | 977,814,720 | 0.911 |

## KV bytes

- trunk Q8_0: 8 x 680 = 5440 B/tok; FP16 alternative: 10240 B/tok; MTP Q8_0: 680 B/tok
- unified pool 1,200,000 tok: Q8_0 trunk = 6.080 GiB, + MTP = 0.760 GiB

## flops/token (exact tensor dims)

- dense matmul elems/token: 4,192,819,855 (ndims>=2 rule; 1-D norms excluded)
- expert elems/token: 28 x 10 x 6,291,456 = 1,761,607,680
- **flops_per_token = 11,908,855,070**

## verify_floor_ms(M, L)  [kv=q8_0]

| M \ L | 512 | 4,096 | 32,768 | 65,536 | 131,072 |
|---|---:|---:|---:|---:|---:|
| 1 | 20.25 | 20.33 | 20.98 | 21.71 | 23.18 |
| 4 | 30.14 | 30.22 | 30.86 | 31.59 | 33.06 |
| 8 | 42.44 | 42.52 | 43.16 | 43.89 | 45.36 |
| 16 | 64.31 | 64.39 | 65.03 | 65.77 | 67.23 |
| 32 | 98.94 | 99.02 | 99.66 | 100.40 | 101.87 |

## base_decode_ceiling(L) = 1000 / verify_floor_ms(1, L)

| L | tok/s |
|---:|---:|
| 512 | 49.38 |
| 4,096 | 49.18 |
| 32,768 | 47.67 |
| 65,536 | 46.06 |
| 131,072 | 43.14 |

## agg_base_decode_ceiling(B, L)

| B \ L | 512 | 4,096 | 32,768 | 65,536 | 131,072 |
|---|---:|---:|---:|---:|---:|
| 1 | 49.38 | 49.18 | 47.67 | 46.06 | 43.14 |
| 2 | 84.66 | 84.09 | 79.78 | 75.36 | 67.85 |
| 4 | 132.58 | 131.18 | 120.99 | 111.11 | 95.53 |

## prefill_ceiling(L, ubatch) tok/s  [desk 75%, measured SSD]

| L \ U | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---:|---:|---:|---:|
| 512 | 244.7 | 244.7 | 244.7 | 244.7 |
| 4,096 | 489.4 | 978.8 | 1957.6 | 1957.6 |
| 32,768 | 489.4 | 978.8 | 1822.7 | 1822.7 |
| 65,536 | 489.4 | 978.8 | 1581.1 | 1581.1 |
| 131,072 | 489.4 | 978.8 | 1249.8 | 1249.8 |

binding floor per (L, U):

| L \ U | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|
| 512 | nvme-carousel | nvme-carousel | nvme-carousel | nvme-carousel |
| 4,096 | nvme-carousel | nvme-carousel | nvme-carousel | nvme-carousel |
| 32,768 | nvme-carousel | nvme-carousel | compute | compute |
| 65,536 | nvme-carousel | nvme-carousel | compute | compute |
| 131,072 | nvme-carousel | nvme-carousel | compute | compute |

## NVMe miss floor per expert (one 3.1875 MiB slab)

- 1x SSD: 0.584 ms/expert
- 2x SSD (striped): 0.292 ms/expert

## RAM budget proof (hard target: 48.0 GiB wired, 16 GiB free, 0 MB swap)

| component | GiB |
|---|---:|
| dense staff + embd row | 4.277 |
| MTP active + MTP KV | 0.880 + 0.760 |
| unified KV 1,200,000 tok (q8_0) | 6.840 |
| **fixed subtotal** | **12.756** |
| max expert desk @ 48.0 GiB budget | 35.244 |
| total routed experts | 44.625 |
| **max desk as % of experts** | **79.0%** |

- desk @ 75%: needs 33.469 GiB -> FITS (margin 1.775 GiB)
- desk @ 89%: needs 39.716 GiB -> DOES NOT FIT at full KV residency (margin -4.472 GiB)
- at desk @ 89% the lazy-slab pool keeps 415,361 of 1,200,000 tokens resident (2.367 GiB); idle slabs lend RAM to the desk, so the full pool never competes with desk residency at once.

