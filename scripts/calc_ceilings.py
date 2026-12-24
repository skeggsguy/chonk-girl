#!/usr/bin/env python3
"""
calc_ceilings.py — NemoChonk GGUF hardware ceiling calculator (Chunk 3).

Reads EXACT tensor sizes across all splits of a NemoChonk GGUF model (and
optionally its MTP head), then computes the 100%-hardware floors/ceilings for
every key regime from references/benchmarking.md:

  verify_floor_ms(M, L) = 1000 * max(
        (active_weight_bytes(M) + verify_KV_bytes(M, L)) / DRAM_BW_Bps,
        verify_FLOPs(M) / GEMM_peak_FLOPs)

  active_weight_bytes(M) = dense_staff_bytes
                         + n_moe_layers * E[unique(M)] * expert_bytes_per_layer
  E[unique(M)]           = n_expert * (1 - (1 - k_active/n_expert)^M)
  verify_FLOPs(M)        = M * flops_per_token   (exact tensor dims)

  base_decode_ceiling(L)      = 1000 / verify_floor_ms(1, L)
  agg_base_decode_ceiling(B,L)= 1000 * B / batched_floor_ms(B, L)
  prefill_ceiling(L, U)       = L / max(compute_floor, RAM-desk floor,
                                        NVMe-carousel floor)   at ubatch U

  NVMe miss floor per expert  = expert_bytes_per_layer / SSD_BW (1x, 2x)

The GGUF reader below is dependency-free and matches the chonk fork's format
exactly (tensor dims are uint64 in this fork; split.no/split.count are
uint16). It reads header + metadata + tensor directory ONLY — never payloads.

Usage:
  python3 scripts/calc_ceilings.py --model <shard1.gguf> [--mtp <mtp.gguf>]
      --hw-json <hw.json> [--out <ceilings.md>] [--kv q8_0|fp16]
      [--desk-pct 0.75] [--budget-gib 48.0] [--tokens 1200000]
"""

import argparse
import json
import math
import mmap
import os
import re
import struct
import sys

GGUF_MAGIC = 0x46554747
MAX_STRING = 16 * 1024 * 1024
MAX_ARRAY = 16 * 1024 * 1024

# ggml type -> (name, block_size, block_bytes). Types the chonk engine loads.
TYPE_INFO = {
    0:  ("F32",   1,  4),
    1:  ("F16",   1,  2),
    8:  ("Q8_0",  32, 34),
    30: ("BF16",  1,  2),
    39: ("MXFP4", 32, 17),
}

ARRAY_ESZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}

# Scalar metadata keys captured for the ceilings.
CAPTURE_SCALARS = {
    "split.no", "split.count",
    "nemochonk.block_count", "nemochonk.vocab_size",
    "nemochonk.embedding_length", "nemochonk.context_length",
    "nemochonk.attention.head_count",
    "nemochonk.attention.key_length", "nemochonk.attention.value_length",
    "nemochonk.expert_count", "nemochonk.expert_used_count",
    "nemochonk.expert_shared_count", "nemochonk.moe_latent_size",
    "general.sampling.temp", "general.sampling.top_p",
    "general.sampling.min_p",
}
CAPTURE_ARRAYS = {"nemochonk.attention.head_count_kv"}

ROUTED_RE = re.compile(r"_exps(\.|$)")
LAYER_RE = re.compile(r"blk\.(\d+)\.")

# Per-MQA-layer Q8_0 KV bytes/token (LEARNINGS.md, verified from GGUF):
#   272 (k) + 272 (v) + 136 (indexer k) = 680 B per sparse-MQA layer.
KV_Q8_PER_MQA_LAYER = 680
KV_FP16_TRUNK = 10240     # FP16 alternative for the 8 trunk MQA layers
KV_MTP_Q8 = 680           # blk.40 is one sparse-MQA layer

# Spec constant for one routed expert in one layer (cross-checked against
# the measured tensor sizes; the measured value wins if they differ).
SPEC_EXPERT_BYTES = 3_342_336


# ---------------------------------------------------------------------------
# Dependency-free GGUF v3 reader (header + metadata + tensor directory only)
# ---------------------------------------------------------------------------

class GGUFError(ValueError):
    pass


class GGUF:
    def __init__(self, path):
        self.path = path
        self._f = open(path, "rb")
        size = os.fstat(self._f.fileno()).st_size
        self._mm = mmap.mmap(self._f.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        magic = self.u32()
        version = self.u32()
        if magic != GGUF_MAGIC:
            raise GGUFError(f"{path}: bad GGUF magic {magic:#x}")
        if version != 3:
            raise GGUFError(f"{path}: unsupported GGUF version {version}")
        self.header_tensor_count = self.u64()
        self.kv = {}
        self._parse_kv()
        self.alignment = int(self.kv.get("general.alignment") or 32)
        self.tensors = self._parse_dir()
        self._mm.close()
        self._f.close()

    # -- primitive readers (little-endian, bounds-checked) --
    def _need(self, n):
        if self.pos + n > len(self._mm):
            raise GGUFError(f"{self.path}: unexpected EOF at {self.pos}")

    def u8(self):
        self._need(1)
        v = self._mm[self.pos]
        self.pos += 1
        return v

    def u16(self):
        self._need(2)
        v = struct.unpack_from("<H", self._mm, self.pos)[0]
        self.pos += 2
        return v

    def u32(self):
        self._need(4)
        v = struct.unpack_from("<I", self._mm, self.pos)[0]
        self.pos += 4
        return v

    def u64(self):
        self._need(8)
        v = struct.unpack_from("<Q", self._mm, self.pos)[0]
        self.pos += 8
        return v

    def i32(self):
        self._need(4)
        v = struct.unpack_from("<i", self._mm, self.pos)[0]
        self.pos += 4
        return v

    def i64(self):
        self._need(8)
        v = struct.unpack_from("<q", self._mm, self.pos)[0]
        self.pos += 8
        return v

    def f32(self):
        self._need(4)
        v = struct.unpack_from("<f", self._mm, self.pos)[0]
        self.pos += 4
        return v

    def f64(self):
        self._need(8)
        v = struct.unpack_from("<d", self._mm, self.pos)[0]
        self.pos += 8
        return v

    def bool(self):
        return self.u8() != 0

    def string(self):
        ln = self.u64()
        if ln > MAX_STRING:
            raise GGUFError(f"{self.path}: string length {ln} exceeds cap")
        self._need(ln)
        s = bytes(self._mm[self.pos:self.pos + ln]).decode("utf-8", "replace")
        self.pos += ln
        return s

    def skip(self, n):
        self._need(n)
        self.pos += n

    def _scalar(self, t):
        if t == 0: return self.u8()
        if t == 1: return self._int8()
        if t == 2: return self.u16()
        if t == 3: return self._int16()
        if t == 4: return self.u32()
        if t == 5: return self.i32()
        if t == 6: return self.f32()
        if t == 7: return self.bool()
        if t == 10: return self.u64()
        if t == 11: return self.i64()
        if t == 12: return self.f64()
        raise GGUFError(f"{self.path}: invalid scalar metadata type {t}")

    def _int8(self):
        v = self.u8()
        return v - 256 if v > 127 else v

    def _int16(self):
        v = self.u16()
        return v - 65536 if v > 32767 else v

    def _parse_kv(self):
        n_kv = self.u64()
        for _ in range(n_kv):
            name = self.string()
            t = self.u32()
            if t == 9:  # array
                et = self.u32()
                n = self.u64()
                if n > MAX_ARRAY:
                    raise GGUFError(f"{self.path}: array '{name}' count {n} exceeds cap")
                if et == 8:  # string array: walk element lengths
                    for _ in range(n):
                        ln = self.u64()
                        if ln > MAX_STRING:
                            raise GGUFError(f"{self.path}: array string too long")
                        self.skip(ln)
                else:
                    if et not in ARRAY_ESZ:
                        raise GGUFError(f"{self.path}: bad array element type {et}")
                    esz = ARRAY_ESZ[et]
                    if name in CAPTURE_ARRAYS and et in (4, 5):
                        vals = []
                        for _ in range(n):
                            vals.append(self.i32() if et == 5 else self.u32())
                        self.kv[name] = vals
                    else:
                        self.skip(n * esz)
            elif t == 8:  # string
                s = self.string()
                if name in ("general.architecture", "general.name"):
                    self.kv[name] = s
            else:
                v = self._scalar(t)
                if name in CAPTURE_SCALARS:
                    self.kv[name] = v

    def _parse_dir(self):
        tensors = []
        for _ in range(self.header_tensor_count):
            name = self.string()
            n_dims = self.u32()
            if not (1 <= n_dims <= 4):
                raise GGUFError(f"{self.path}: tensor '{name}' bad n_dims {n_dims}")
            dims = [self.u64() for _ in range(n_dims)]  # uint64 dims in this fork
            ttype = self.u32()
            offset = self.u64()
            if ttype not in TYPE_INFO:
                raise GGUFError(f"{self.path}: tensor '{name}' unknown type {ttype}")
            ne = 1
            for d in dims:
                ne *= d
            _, blck, tsz = TYPE_INFO[ttype]
            nbytes = ((ne + blck - 1) // blck) * tsz
            tensors.append({"name": name, "type": ttype, "dims": dims,
                            "nbytes": nbytes, "offset": offset})
        return tensors


def sibling_path(path, idx, expected_cur):
    """'-0000N-of-0000M' sibling construction (1-based on-disk indices)."""
    i = path.rfind("-of-")
    if i < 0:
        return None
    j = i
    while j > 0 and path[j - 1].isdigit():
        j -= 1
    if j == i or j == 0 or path[j - 1] != "-":
        return None
    width = i - j
    if width > 10 or int(path[j:i]) != expected_cur:
        return None
    if idx >= 10 ** width:
        return None
    return path[:j] + f"{idx:0{width}d}" + path[i:]


def read_model(path):
    """Parse one GGUF (merging all splits). Returns (kv, tensors_by_name)."""
    g = GGUF(path)
    tensors = {t["name"]: dict(t, split_idx=0) for t in g.tensors}
    count = int(g.kv.get("split.count") or 1)
    no = int(g.kv.get("split.no") or 0)
    if count > 1 and no == 0:
        for i in range(1, count):
            sib = sibling_path(path, i + 1, no + 1)
            if sib is None:
                raise GGUFError(f"cannot derive sibling split path for {path} #{i}")
            gs = GGUF(sib)
            for t in gs.tensors:
                tensors[t["name"]] = dict(t, split_idx=i)
    return g.kv, tensors


# ---------------------------------------------------------------------------
# Model analysis
# ---------------------------------------------------------------------------

def embd_row_bytes(embd_tensors):
    """Bytes for ONE token_embd row lookup (the row table scan is excluded)."""
    total = 0
    for t in embd_tensors.values():
        _, blck, tsz = TYPE_INFO[t["type"]]
        row = t["dims"][0]
        total += ((row + blck - 1) // blck) * tsz
    return total


def analyze(tensors, kv, label):
    """Split tensors into dense staff / routed experts; measure expert bytes."""
    routed = {n: t for n, t in tensors.items() if ROUTED_RE.search(n)}
    embd = {n: t for n, t in tensors.items() if n.startswith("token_embd")}
    dense = {n: t for n, t in tensors.items()
             if n not in routed and n not in embd}

    n_expert = int(kv["nemochonk.expert_count"])
    per_layer_bytes = {}
    per_layer_elems = {}
    for n, t in routed.items():
        m = LAYER_RE.match(n)
        layer = int(m.group(1)) if m else -1
        per_layer_bytes[layer] = per_layer_bytes.get(layer, 0) + t["nbytes"]
        ne = 1
        for d in t["dims"]:
            ne *= d
        per_layer_elems[layer] = per_layer_elems.get(layer, 0) + ne

    expert_bytes = {}
    expert_elems = {}
    for layer, b in per_layer_bytes.items():
        expert_bytes[layer] = b / n_expert
        expert_elems[layer] = per_layer_elems[layer] / n_expert
    if expert_bytes:
        vals = set(expert_bytes.values())
        if len(vals) != 1:
            print(f"warning[{label}]: expert bytes differ across layers: {vals}",
                  file=sys.stderr)
        expert_bytes_per_layer = max(expert_bytes.values())
        expert_elems_per_layer = max(expert_elems.values())
    else:
        expert_bytes_per_layer = 0
        expert_elems_per_layer = 0

    dense_bytes = sum(t["nbytes"] for t in dense.values())
    dense_elems = sum(math.prod(t["dims"]) for t in dense.values()
                      if len(t["dims"]) >= 2)  # 1-D norms: elementwise, ~0 FLOPs

    return {
        "label": label,
        "routed": routed,
        "embd": embd,
        "dense": dense,
        "dense_bytes": dense_bytes,
        "dense_elems": dense_elems,
        "embd_row_bytes": embd_row_bytes(embd),
        "n_moe_layers": len(per_layer_bytes),
        "expert_bytes_per_layer": expert_bytes_per_layer,
        "expert_elems_per_layer": expert_elems_per_layer,
        "n_expert": n_expert,
        "k_active": int(kv["nemochonk.expert_used_count"]),
    }


def e_unique(M, n_expert, k_active):
    """Exact MoE unique-expert expectation per layer for M tokens."""
    return n_expert * (1.0 - (1.0 - k_active / n_expert) ** M)


# ---------------------------------------------------------------------------
# Ceilings
# ---------------------------------------------------------------------------

def fmt_gib(b):
    return f"{b / 2**30:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--model", required=True, help="main shard-1 GGUF path")
    ap.add_argument("--mtp", default=None, help="MTP head GGUF path (optional)")
    ap.add_argument("--hw-json", required=True, help="hw-bench --json output")
    ap.add_argument("--out", default=None, help="write markdown report here")
    ap.add_argument("--kv", choices=("q8_0", "fp16"), default="q8_0",
                    help="KV cache dtype for the floor (default q8_0)")
    ap.add_argument("--desk-pct", type=float, default=0.75,
                    help="expert desk RAM residency fraction (default 0.75)")
    ap.add_argument("--budget-gib", type=float, default=48.0,
                    help="hard wired-memory budget in GiB (default 48.0)")
    ap.add_argument("--tokens", type=int, default=1_200_000,
                    help="unified KV token pool size (default 1.2M)")
    args = ap.parse_args()

    with open(args.hw_json) as f:
        hw = json.load(f)
    bw = float(hw["dram_bw_gbps"]) * 1e9          # bytes/s
    peak = float(hw["gemm_peak_tflops"]) * 1e12   # FLOP/s
    ssd = hw.get("ssd_rand_bw_gbps")
    ssd_defaulted = ssd is None
    ssd_bw = (float(ssd) if ssd else 3.0) * 1e9
    if ssd_defaulted:
        print("note: hw-json has no ssd_rand_bw_gbps; assuming 3.0 GB/s TB5",
              file=sys.stderr)

    kv_main, tensors_main = read_model(args.model)
    main_a = analyze(tensors_main, kv_main, "main")

    mtp_a = None
    if args.mtp:
        kv_mtp, tensors_mtp = read_model(args.mtp)
        mtp_a = analyze(tensors_mtp, kv_mtp, "mtp")

    # --- architecture numbers (exact from GGUF metadata) ---
    block_count = int(kv_main["nemochonk.block_count"])
    n_head = int(kv_main["nemochonk.attention.head_count"])
    head_dim = int(kv_main["nemochonk.attention.key_length"])
    hckv = kv_main.get("nemochonk.attention.head_count_kv", [])
    n_mqa = sum(1 for v in hckv[:block_count] if v == 1)
    n_expert = main_a["n_expert"]
    k_active = main_a["k_active"]

    kv_tok_trunk = (n_mqa * KV_Q8_PER_MQA_LAYER) if args.kv == "q8_0" else KV_FP16_TRUNK
    kv_tok_mtp = KV_MTP_Q8 if (mtp_a and args.kv == "q8_0") else 0
    kv_tok = kv_tok_trunk + kv_tok_mtp

    if args.kv == "q8_0" and n_mqa * KV_Q8_PER_MQA_LAYER != 5440:
        print(f"warning: measured trunk KV {n_mqa * KV_Q8_PER_MQA_LAYER} B/tok "
              f"!= expected 5440", file=sys.stderr)

    # Expert bytes cross-check against the spec constant.
    ebl = main_a["expert_bytes_per_layer"]
    if ebl and abs(ebl - SPEC_EXPERT_BYTES) > 1.0:
        print(f"warning: measured expert bytes {ebl:.0f} != spec {SPEC_EXPERT_BYTES}",
              file=sys.stderr)

    # --- per-token FLOPs from exact tensor dimensions ---
    # flops_per_token = 2 * (dense matmul elems + n_moe * k_active * expert elems)
    # (decode/verify attention FLOPs sit far below the KV-bytes floor at every
    #  ladder context for this model, so the weight matmuls define the floor.)
    flops_per_token = 2.0 * (main_a["dense_elems"] +
                             main_a["n_moe_layers"] * k_active *
                             main_a["expert_elems_per_layer"])

    def active_bytes(M, a=main_a):
        return (a["dense_bytes"] + a["embd_row_bytes"] +
                a["n_moe_layers"] * e_unique(M, n_expert, k_active) *
                a["expert_bytes_per_layer"])

    def verify_floor_ms(M, L):
        bytes_ = active_bytes(M) + L * kv_tok
        flops = M * flops_per_token
        return 1000.0 * max(bytes_ / bw, flops / peak)

    def batched_floor_ms(B, L):
        bytes_ = (main_a["dense_bytes"] + main_a["embd_row_bytes"] +
                  main_a["n_moe_layers"] * e_unique(B, n_expert, k_active) *
                  main_a["expert_bytes_per_layer"] +
                  B * L * kv_tok)
        flops = B * flops_per_token
        return 1000.0 * max(bytes_ / bw, flops / peak)

    # --- prefill ---
    def attn_flops(L):
        # n_mqa sparse-MQA layers, QK^T + PV, causal (~half of full quadratic)
        return n_mqa * 2.0 * L * L * n_head * head_dim

    def prefill_ceiling(L, U):
        U_eff = min(U, L)
        n_ub = math.ceil(L / U)
        compute_s = (L * flops_per_token + attn_flops(L)) / peak
        dram_s = n_ub * active_bytes(U_eff) / bw
        # NVMe carousel: desk-resident experts hit RAM; the (1 - desk_pct)
        # streamed fraction pays SSD bandwidth. Dense staff stays pinned.
        streamed = ((1.0 - args.desk_pct) * main_a["n_moe_layers"] *
                    e_unique(U_eff, n_expert, k_active) *
                    main_a["expert_bytes_per_layer"])
        nvme_s = n_ub * streamed / ssd_bw
        floor_s = max(compute_s, dram_s, nvme_s)
        binding = max((("compute", compute_s), ("ram-desk", dram_s),
                       ("nvme-carousel", nvme_s)), key=lambda kv_: kv_[1])[0]
        return L / floor_s, binding

    # --- RAM budget ---
    total_expert_bytes = (main_a["n_moe_layers"] * n_expert *
                          main_a["expert_bytes_per_layer"])
    fixed_bytes = (main_a["dense_bytes"] + main_a["embd_row_bytes"] +
                   args.tokens * kv_tok)
    if mtp_a:
        fixed_bytes += (mtp_a["dense_bytes"] + mtp_a["embd_row_bytes"] +
                        args.tokens * kv_tok_mtp)
    budget_b = args.budget_gib * 2**30
    max_desk_b = budget_b - fixed_bytes
    desk_pct_max = max_desk_b / total_expert_bytes if total_expert_bytes else 0.0

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    MS = [1, 4, 8, 16, 32]
    LS = [512, 4096, 32768, 65536, 131072]
    BS = [1, 2, 4]
    US = [1024, 2048, 4096, 8192]

    out = []
    w = out.append
    w("# NemoChonk hardware ceilings")
    w("")
    w(f"- model: `{args.model}`")
    if args.mtp:
        w(f"- mtp: `{args.mtp}`")
    w(f"- hardware: DRAM {bw/1e9:.2f} GB/s, FP16 matmul2d peak {peak/1e12:.2f} TFLOP/s, "
      f"SSD {'(assumed 3.0 GB/s)' if ssd_defaulted else f'{ssd_bw/1e9:.2f} GB/s'}")
    w(f"- KV dtype: {args.kv} ({kv_tok} B/tok: trunk {kv_tok_trunk}"
      + (f" + mtp {kv_tok_mtp}" if kv_tok_mtp else "") + ")")
    w(f"- architecture: {block_count} blocks, n_mqa={n_mqa}, n_head={n_head}, "
      f"head_dim={head_dim}, n_expert={n_expert}, k_active={k_active}, "
      f"moe_layers={main_a['n_moe_layers']}")
    w("")
    w("## Model bytes (exact, all splits)")
    w("")
    w("| component | bytes | GiB |")
    w("|---|---:|---:|")
    w(f"| dense staff (40 layers + norms + hc + output.weight) | {main_a['dense_bytes']:,} | {fmt_gib(main_a['dense_bytes'])} |")
    w(f"| token_embd 1-row lookup | {main_a['embd_row_bytes']:,} | {fmt_gib(main_a['embd_row_bytes'])} |")
    w(f"| routed experts total ({main_a['n_moe_layers']} layers x {n_expert}) | {total_expert_bytes:,.0f} | {fmt_gib(total_expert_bytes)} |")
    w(f"| single expert, single layer (measured; spec {SPEC_EXPERT_BYTES:,}) | {ebl:,.0f} | {fmt_gib(ebl)} |")
    if mtp_a:
        mtp_active_all = (mtp_a["dense_bytes"] + mtp_a["embd_row_bytes"] +
                          mtp_a["n_moe_layers"] * k_active *
                          mtp_a["expert_bytes_per_layer"])
        w(f"| MTP active (all tensors - embd table + 1 row) | {mtp_a['dense_bytes'] + mtp_a['embd_row_bytes']:,} | {fmt_gib(mtp_a['dense_bytes'] + mtp_a['embd_row_bytes'])} |")
        w(f"| MTP active incl. {k_active} routed experts/layer | {mtp_active_all:,.0f} | {fmt_gib(mtp_active_all)} |")
    w("")
    w("## KV bytes")
    w("")
    w(f"- trunk Q8_0: {n_mqa} x {KV_Q8_PER_MQA_LAYER} = {n_mqa * KV_Q8_PER_MQA_LAYER} B/tok; "
      f"FP16 alternative: {KV_FP16_TRUNK} B/tok; MTP Q8_0: {KV_MTP_Q8} B/tok")
    w(f"- unified pool {args.tokens:,} tok: Q8_0 trunk = "
      f"{fmt_gib(args.tokens * n_mqa * KV_Q8_PER_MQA_LAYER)} GiB"
      + (f", + MTP = {fmt_gib(args.tokens * KV_MTP_Q8)} GiB" if mtp_a else ""))
    w("")
    w(f"## flops/token (exact tensor dims)")
    w("")
    w(f"- dense matmul elems/token: {main_a['dense_elems']:,} "
      f"(ndims>=2 rule; 1-D norms excluded)")
    w(f"- expert elems/token: {main_a['n_moe_layers']} x {k_active} x "
      f"{main_a['expert_elems_per_layer']:,.0f} = "
      f"{main_a['n_moe_layers'] * k_active * main_a['expert_elems_per_layer']:,.0f}")
    w(f"- **flops_per_token = {flops_per_token:,.0f}**")
    w("")
    w(f"## verify_floor_ms(M, L)  [kv={args.kv}]")
    w("")
    w("| M \\ L | " + " | ".join(f"{L:,}" for L in LS) + " |")
    w("|---|" + "---:|" * len(LS))
    for M in MS:
        w(f"| {M} | " + " | ".join(f"{verify_floor_ms(M, L):.2f}" for L in LS) + " |")
    w("")
    w("## base_decode_ceiling(L) = 1000 / verify_floor_ms(1, L)")
    w("")
    w("| L | tok/s |")
    w("|---:|---:|")
    for L in LS:
        w(f"| {L:,} | {1000.0 / verify_floor_ms(1, L):.2f} |")
    w("")
    w("## agg_base_decode_ceiling(B, L)")
    w("")
    w("| B \\ L | " + " | ".join(f"{L:,}" for L in LS) + " |")
    w("|---|" + "---:|" * len(LS))
    for B in BS:
        w(f"| {B} | " + " | ".join(f"{1000.0 * B / batched_floor_ms(B, L):.2f}" for L in LS) + " |")
    w("")
    w(f"## prefill_ceiling(L, ubatch) tok/s  [desk {args.desk_pct:.0%}, "
      f"{'assumed' if ssd_defaulted else 'measured'} SSD]")
    w("")
    w("| L \\ U | " + " | ".join(f"{U:,}" for U in US) + " |")
    w("|---|" + "---:|" * len(US))
    for L in LS:
        cells = []
        for U in US:
            c, _ = prefill_ceiling(L, U)
            cells.append(f"{c:.1f}")
        w(f"| {L:,} | " + " | ".join(cells) + " |")
    w("")
    w("binding floor per (L, U):")
    w("")
    w("| L \\ U | " + " | ".join(f"{U:,}" for U in US) + " |")
    w("|---|" + "---|" * len(US))
    for L in LS:
        cells = []
        for U in US:
            _, binding = prefill_ceiling(L, U)
            cells.append(binding)
        w(f"| {L:,} | " + " | ".join(cells) + " |")
    w("")
    w("## NVMe miss floor per expert (one 3.1875 MiB slab)")
    w("")
    w(f"- 1x SSD: {ebl / ssd_bw * 1000.0:.3f} ms/expert")
    w(f"- 2x SSD (striped): {ebl / (2.0 * ssd_bw) * 1000.0:.3f} ms/expert")
    w("")
    w("## RAM budget proof (hard target: 48.0 GiB wired, 16 GiB free, 0 MB swap)")
    w("")
    w("| component | GiB |")
    w("|---|---:|")
    w(f"| dense staff + embd row | {fmt_gib(main_a['dense_bytes'] + main_a['embd_row_bytes'])} |")
    if mtp_a:
        w(f"| MTP active + MTP KV | {fmt_gib(mtp_a['dense_bytes'] + mtp_a['embd_row_bytes'])} + "
          f"{fmt_gib(args.tokens * kv_tok_mtp)} |")
    w(f"| unified KV {args.tokens:,} tok ({args.kv}) | {fmt_gib(args.tokens * kv_tok)} |")
    w(f"| **fixed subtotal** | **{fmt_gib(fixed_bytes)}** |")
    w(f"| max expert desk @ {args.budget_gib:.1f} GiB budget | {fmt_gib(max_desk_b)} |")
    w(f"| total routed experts | {fmt_gib(total_expert_bytes)} |")
    w(f"| **max desk as % of experts** | **{desk_pct_max:.1%}** |")
    w("")
    for pct in (0.75, 0.89):
        need = total_expert_bytes * pct
        fits = fixed_bytes + need <= budget_b
        w(f"- desk @ {pct:.0%}: needs {fmt_gib(need)} GiB -> "
          f"{'FITS' if fits else 'DOES NOT FIT at full KV residency'} "
          f"(margin {fmt_gib(budget_b - fixed_bytes - need)} GiB)")
    if desk_pct_max < 0.89:
        # The 75-89% desk range coexists with the 1.2M pool because idle KV
        # slabs lend their RAM to the expert desk (lazy residency).
        kv_room_b = budget_b - (fixed_bytes - args.tokens * kv_tok) \
                    - total_expert_bytes * 0.89
        resident_tok = max(0, int(kv_room_b / (kv_tok if kv_tok else 1)))
        w(f"- at desk @ 89% the lazy-slab pool keeps {resident_tok:,} of "
          f"{args.tokens:,} tokens resident ({fmt_gib(resident_tok * kv_tok)} GiB); "
          f"idle slabs lend RAM to the desk, so the full pool never competes "
          f"with desk residency at once.")
    w("")

    report = "\n".join(out)
    print(report)
    if args.out:
        with open(args.out, "w") as f:
            f.write(report + "\n")
        print(f"[calc_ceilings] wrote {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()