# AGENTS.md — `chonk-girl`

Engineering guide and navigation map for coding agents working on this repository.

> **Project scope:** Single-architecture **C11 + Objective-C ARC + Metal 4** inference engine for `NemoChonk-Nano-95B-A7B-Preview` (`UD-Q4_K_XL` + optional `Q8_0` MTP head + lazy `BF16` Pixtral ViT) targeting **Apple Silicon M5-family Macs (`Apple10`, macOS 26.0+)**. Do not generalize for other architectures or older GPUs unless explicitly requested.

## Doc Map (Read Before Guessing)

- `docs/ARCHITECTURE.md` — Model topology, 64 GiB memory budget, Metal 4 strategy, scheduler, and two-tier prefix cache.
- `AGENT_SETUP.md` — End-user setup, GGUF downloads, CLI flags, smoke tests, and client configs (do not duplicate ops docs here).
- `README.md` — Public overview, benchmarks, parity results, and security posture.
- `docs/CEILINGS.md` & `docs/LLAMA_BASELINES.md` — Hardware rooflines and reference baselines.

## Build, Test & Deploy Commands

```bash
make all                         # Build chonky-cli and chonky-server
make test                        # Run all 15 Tier-1 offline unit/contract suites (~3s, < 256 MiB RAM)
make test-asan                   # ASan + UBSan suite (C subsystems + chonky-server)
make test-tsan                   # TSan suite (threading/concurrency subsystems + chonky-server)
make coverage                    # LLVM source coverage report into build-cov/
./scripts/deploy_snapshot.sh     # Platform check, make test, freeze bin+shaders+MANIFEST, atomic deploy/live flip
```

- **Tier-2 / live-model commands:** Never run a second large model process alongside a running server. Wrap real-model runs in `scripts/gate.sh -- <cmd>` to enforce single-model exclusivity and the swap-delta ceiling.

## Repository Map

| Path | Owns |
|---|---|
| `src/chonk_metal.m`, `src/chonk_metal.h` | Metal 4 runtime bridge, residency sets, runtime shader compilation |
| `shaders/chonk_ops.metal`, `shaders/chonk_vision.metal` | Runtime-compiled Metal 4 GPU kernels (`MTLLanguageVersion4_0`) |
| `src/chonk_ops.c`, `src/chonk_model.c` | GPU op dispatch, 40-layer NemoChonk + MTP forward pass, shortcut-MoE overlap |
| `src/chonk_gguf.c`, `src/chonk_types.h` | Multi-shard GGUF parser and shared dtype/tensor definitions |
| `src/chonk_desk.c`, `src/chonk_kv_pool.c` | Hot MoE expert RAM desk (`F_NOCACHE` pread workers, LRU/MRU) & lazy-slab Q8_0 KV pool |
| `src/chonk_scheduler.c`, `src/chonk_shelf.c` | Continuous batching (5×400K main + 1×60K utility), L1 CoW prefix tree, L2 SSD shelf |
| `src/chonk_tokenizer.c`, `src/chonk_chat.c` | Thread-safe PCRE2 Tekken v15 BPE tokenizer and chat template renderer |
| `src/chonk_grammar.c`, `src/chonk_sampler.c` | JSON-Schema grammar FSM and GPU-hinted NEON sparse sampler |
| `src/chonk_contract.c`, `src/chonk_json.h` | API request/response contracts and safe `json-c` teardown (`chonk_json_put`) |
| `src/chonk_vision.m` | Lazy-loaded Pixtral 30-layer ViT encoder and ImageIO/CLIP preprocessor |
| `tools/chonky_server.c`, `tools/chonky_cli.c`, `tools/hw_bench.c` | kqueue HTTP/SSE server (OpenAI + Anthropic APIs), standalone CLI, roofline bench |
| `tests/` | 15 offline Tier-1 unit, contract, mock-server (`test_server.py`), and gate suites |
| `scripts/` | Deployment (`deploy_snapshot.sh`), Tier-2 gate (`gate.sh`), soak & benchmark runners |

## Engineering Rules

1. **Strict C11 / ObjC-ARC & Zero Warnings:** Everything builds with `-Wall -Wextra -Werror` (`-std=c11` / `-fobjc-arc`). Keep dependencies minimal (Xcode Command Line Tools, Homebrew `pcre2` + `json-c`, Apple frameworks).
2. **Runtime Metal 4 Shaders Only:** Never require offline `xcrun metal` or full Xcode. All `.metal` files compile at runtime under Metal 4. Keep host/shader argument structs in lock-step (`src/chonk_ops.h` ↔ `shaders/chonk_ops.metal`) and update `Makefile` dependencies when adding headers or shaders.
3. **Bitwise Determinism (`memcmp == 0`):** Preserve file-scope `#pragma clang fp contract(off)`, explicit `fma()`, and dedicated threadgroup broadcast/reduction slots in shaders. Solo (`B=1`) and multi-session (`B>1`, any slot order) outputs must remain bit-identical.
4. **Memory & I/O Discipline:** Preserve the `> 20 GiB` free host RAM headroom (`22 GiB` host reserve, `MADV_FREE_REUSABLE` desk lending). Use `F_NOCACHE` for expert streaming and L2 shelf I/O so macOS page cache never induces swap. Keep Tier-1 tests under `256 MiB` RAM.
5. **Safe `json-c` Teardown:** Always free owned `json-c` objects/arrays with `chonk_json_put()` (`src/chonk_json.h`), not raw `json_object_put()`, to avoid the upstream `json-c 0.19` container leak. Do not alias container nodes with `json_object_get()`.
6. **Security & Privacy Boundaries:** Keep `chonky-server` bound to `127.0.0.1` by default, CORS disabled unless `--cors-origin` is set, vision inputs restricted to `data:image/*;base64` with decompression-bomb guards, and L2 shelf files `0700`/`0600` with atomic `fsync` + `rename` + CRC-32. Never commit personal paths, local weights, or references to gitignored working notes.
7. **Atomic Deploys Only:** Never mutate `deploy/live` directly — always deploy through `./scripts/deploy_snapshot.sh`.
8. **A/B/A Benchmarking for Speed Changes:** Every performance/optimization change must be validated with an **A/B/A benchmark** (baseline → change → baseline, same prompts/settings/desk state) to rule out thermal drift, SSD/desk cache warmth, or background noise before claiming a win or keeping added complexity.

## Verification Checklist

- **Every change:** Run `make test` and confirm clean exit with zero warnings.
- **Memory, threading, HTTP, scheduler, desk, shelf, or JSON changes:** Also run `make test-asan` and `make test-tsan`.
- **Shader, kernel, or forward-pass changes:** Add/update Tier-1 tests in `tests/test_ops.c` or `tests/test_model.c`, and verify parity/determinism before deploying.
- **Speed / optimization changes:** Run an A/B/A benchmark (wrapped in `scripts/gate.sh` for live-model runs) and revert if the gain does not hold cleanly against both `A` baselines.
- **Public repo hygiene:** Check `git status` and `git diff` to ensure no build artifacts, model paths, or local-only notes are staged.
