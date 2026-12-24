#!/bin/bash
# scripts/step1_tier2_capture.sh — Run inside scripts/gate.sh to capture Step 1
# surgical goldens and metadata-pinned llama.cpp baselines for NemoChonk-Nano.
set -euo pipefail

MODEL="${CHONK_MODEL:-/Volumes/skeggsdrive/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf}"
MTP="${CHONK_MTP:-/Volumes/skeggsdrive/models/NemoChonk-Nano-95B-A7B-Preview-GGUF/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf}"
LLAMA_BIN="${CHONK_LLAMA_BIN:-/Users/tomskeggs/dev/llama.cpp-upstream/build/bin}"
OUT_GOLDENS="${CHONK_GOLDENS_DIR:-goldens}"
OUT_BASE="${CHONK_BASELINES_DIR:-docs}"
MOE_CACHE_MIB="${CHONK_MOE_CACHE_MIB:-24576}"

mkdir -p "$OUT_GOLDENS" "$OUT_BASE"

echo "=== [1/3] Surgical cb_eval golden capture (MoE cache ${MOE_CACHE_MIB} MiB) ==="
./build-goldens/bin/capture-goldens \
  --model "$MODEL" \
  --out "$OUT_GOLDENS" \
  --n-gen 64 \
  --moe-cache-mib "$MOE_CACHE_MIB"

echo "=== [2/3] llama.cpp base + MTP baselines (cmoe + moe-cache ${MOE_CACHE_MIB} MiB, Q8_0 KV, 0 MB swap) ==="
PROMPT_512="Explain lock-free SPSC ring buffers in C11 with acquire/release memory ordering, cache-line padding to prevent false sharing, power-of-two masking, wrap-around arithmetic, and write a clean complete header implementation with a unit test."

{
    echo "# llama.cpp Reference Baselines (Step 1)"
    echo ""
    echo "- **Date (UTC):** $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "- **Machine:** $(sysctl -n machdep.cpu.brand_string) ($(sysctl -n hw.model)), $(($(sysctl -n hw.memsize) / 1073741824)) GiB RAM, macOS $(sw_vers -productVersion)"
    echo "- **Reference Engine:** llama.cpp $(git -C "$(dirname "$LLAMA_BIN")/.." rev-parse --short HEAD 2>/dev/null || echo unknown)"
    echo "- **Model:** $(basename "$MODEL") (UD-Q4_K_XL, native MXFP4 experts)"
    echo "- **Flags:** \`-cmoe --moe-cache-mib ${MOE_CACHE_MIB} -ctk q8_0 -ctv q8_0 -fa on -c 8192 -b 2048 -ub 1024\`"
    echo ""
    echo "## Base decode (no MTP, temp=0, n=128)"
    echo '```'
    "$LLAMA_BIN/llama-cli" \
      -m "$MODEL" \
      -cmoe --moe-cache-mib "$MOE_CACHE_MIB" \
      -ctk q8_0 -ctv q8_0 -fa on -c 8192 -b 2048 -ub 1024 \
      --temp 0 -n 128 --no-display-prompt -st --simple-io \
      -p "$PROMPT_512" 2>&1 | tail -n 25 || true
    echo '```'
    echo ""
    echo "## Speculative decode (MTP Q8_0, temp=0, n=128)"
    echo '```'
    "$LLAMA_BIN/llama-cli" \
      -m "$MODEL" -md "$MTP" --spec-draft-n-max 3 \
      -cmoe --moe-cache-mib "$MOE_CACHE_MIB" \
      -ctk q8_0 -ctv q8_0 -fa on -c 8192 -b 2048 -ub 1024 \
      --temp 0 -n 128 --no-display-prompt -st --simple-io \
      -p "$PROMPT_512" 2>&1 | tail -n 30 || true
    echo '```'
} > "$OUT_BASE/LLAMA_BASELINES.md"

cat "$OUT_BASE/LLAMA_BASELINES.md"
echo "=== [3/3] Done ==="
