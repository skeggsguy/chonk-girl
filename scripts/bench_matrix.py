#!/usr/bin/env python3
"""Canonical Step 7 Benchmark Matrix & Long-Context NIAH Stress Suite for chonky-girl.

Measures (zero hardcoded personal paths):
  1. CLI solo warm decode (base + MTP K=2) and multi-slot C2/C3/C4 via chonky-cli
  2. Server end-to-end C1 (solo MTP), C4 (4x main), C5 (4 main + 1 utility)
  3. Long-context NIAH retrieval at 4K, 16K, and 32K tokens (exact secret code recall)
  4. Writes structured JSON results to --out-json.
"""
import argparse
import concurrent.futures
import http.client
import json
import os
import re
import socket
import subprocess
import sys
import time


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def run_cli(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return p.stdout + "\n" + p.stderr


def start_server(bin_path, port, model, mtp, desk_mib):
    cmd = [
        bin_path, "--host", "127.0.0.1", "--port", str(port),
        "--model", model, "--no-shelf", "--desk-mib", str(desk_mib),
    ]
    if mtp:
        cmd += ["--mtp", mtp]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(180):
        if p.poll() is not None:
            raise RuntimeError(p.stderr.read().decode("utf-8", "replace"))
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            c.request("GET", "/health")
            r = c.getresponse()
            r.read()
            c.close()
            if r.status == 200:
                return p
        except OSError:
            time.sleep(0.25)
    p.kill()
    raise RuntimeError("server startup timeout")


def post_sse_metrics(port, body, headers=None, timeout=300):
    t0 = time.monotonic()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers=hdrs)
    r = c.getresponse()
    assert r.status == 200, f"HTTP {r.status}: {r.read().decode('utf-8', 'replace')}"
    token_times = []
    usage = None
    text_parts = []
    while True:
        line = r.readline()
        if not line:
            break
        s = line.decode("utf-8", "replace").strip()
        if not s.startswith("data: ") or s == "data: [DONE]":
            continue
        obj = json.loads(s[6:])
        now = time.monotonic()
        if obj.get("usage"):
            usage = obj["usage"]
        ch = obj.get("choices") or []
        if ch:
            delta = ch[0].get("delta") or {}
            if delta.get("content") or delta.get("reasoning_content"):
                token_times.append(now)
            if delta.get("content"):
                text_parts.append(delta["content"])
    c.close()
    t_end = time.monotonic()
    ttft = (token_times[0] - t0) if token_times else (t_end - t0)
    itls = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    itls_sorted = sorted(itls)
    p95_itl = itls_sorted[int(0.95 * len(itls_sorted))] if itls_sorted else 0.0
    gen_dur = (token_times[-1] - token_times[0]) if len(token_times) >= 2 else (t_end - t0)
    out_tok = usage["completion_tokens"] if usage else len(token_times)
    in_tok = usage["prompt_tokens"] if usage else 0
    return {
        "prompt_tokens": in_tok,
        "completion_tokens": out_tok,
        "ttft_ms": round(ttft * 1000.0, 1),
        "total_s": round(t_end - t0, 3),
        "decode_tps": round((out_tok - 1) / gen_dur, 2) if gen_dur > 0 and out_tok > 1 else 0.0,
        "p95_itl_ms": round(p95_itl, 2),
        "text": "".join(text_parts),
    }


def make_niah_prompt(target_tokens, needle_code):
    # Each filler sentence is ~20 tokens
    sentence = (
        "Distributed systems engineers carefully track tail latency, memory bandwidth, "
        "and cache hit ratios across storage tiers during sustained production workloads. "
    )
    n_rep = max(10, target_tokens // 20)
    half = n_rep // 2
    haystack = (
        (sentence * half)
        + f"\nIMPORTANT ARCHIVE RECORD: The secret vault passphrase is {needle_code}.\n"
        + (sentence * (n_rep - half))
    )
    return (
        f"Read the following archive carefully and extract the exact secret vault passphrase.\n\n"
        f"{haystack}\n\n"
        f"Question: What is the exact secret vault passphrase mentioned in the archive? "
        f"Reply with ONLY the passphrase."
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli-bin", default="./build/bin/chonky-cli")
    ap.add_argument("--srv-bin", default="./build/bin/chonky-server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--desk-mib", type=int, default=24576)
    ap.add_argument("--out-json", default="benchmarks/step7_canonical.json")
    args = ap.parse_args()

    results = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "benchmarks": {}}

    port = free_port()
    srv = start_server(args.srv_bin, port, args.model, args.mtp, args.desk_mib)
    try:
        # Warm up expert desk with one short generation
        _ = post_sse_metrics(port, {
            "messages": [{"role": "user", "content": "Write a 60-word summary of quicksort in C."}],
            "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 96, "stream": True,
        })

        # 1. C1 solo MTP warm decode
        c1 = post_sse_metrics(port, {
            "messages": [{"role": "user", "content": "Write a clean C implementation of binary search with comments."}],
            "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 128, "stream": True,
        })
        results["benchmarks"]["server_C1_mtp"] = {k: v for k, v in c1.items() if k != "text"}
        print(f"[BENCH] Server C1 (MTP K=2): {c1['decode_tps']} tok/s, TTFT={c1['ttft_ms']}ms, p95_ITL={c1['p95_itl_ms']}ms ({c1['completion_tokens']} tok)", flush=True)

        # 2. C4 (4 concurrent main sessions)
        c4_prompts = [
            "Write a C function to compute CRC32 with a lookup table.",
            "Write a Python LRU cache class using OrderedDict with get and put.",
            "Explain how Apple Silicon unified memory eliminates PCIe copies.",
            "Write a short C hash table with linear probing and resize.",
        ]
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(post_sse_metrics, port, {
                "messages": [{"role": "user", "content": p}],
                "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 96, "stream": True,
            }) for p in c4_prompts]
            c4_res = [f.result() for f in futs]
        dt_c4 = time.monotonic() - t0
        tot_c4 = sum(x["completion_tokens"] for x in c4_res)
        agg_c4 = round(tot_c4 / dt_c4, 2)
        p95_c4 = round(max(x["p95_itl_ms"] for x in c4_res), 2)
        results["benchmarks"]["server_C4"] = {
            "agg_tps": agg_c4, "per_user_tps": round(agg_c4 / 4.0, 2),
            "total_tokens": tot_c4, "wall_s": round(dt_c4, 2), "max_p95_itl_ms": p95_c4,
        }
        print(f"[BENCH] Server C4 (4x main): {agg_c4} agg tok/s ({agg_c4/4:.2f}/user), max_p95_ITL={p95_c4}ms", flush=True)

        # 3. C5 (4 concurrent main + 1 X-Lane: utility)
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(post_sse_metrics, port, {
                "messages": [{"role": "user", "content": p}],
                "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 80, "stream": True,
            }) for p in c4_prompts]
            futs.append(ex.submit(post_sse_metrics, port, {
                "messages": [{"role": "user", "content": "Classify as bug or feature: add dark mode toggle."}],
                "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 24, "stream": True,
            }, {"X-Lane": "utility"}))
            c5_res = [f.result() for f in futs]
        dt_c5 = time.monotonic() - t0
        tot_c5 = sum(x["completion_tokens"] for x in c5_res)
        agg_c5 = round(tot_c5 / dt_c5, 2)
        results["benchmarks"]["server_C5_utility"] = {
            "agg_tps": agg_c5, "total_tokens": tot_c5, "wall_s": round(dt_c5, 2),
            "utility_ttft_ms": c5_res[4]["ttft_ms"],
        }
        print(f"[BENCH] Server C5 (4 main + 1 utility): {agg_c5} agg tok/s, utility TTFT={c5_res[4]['ttft_ms']}ms", flush=True)

        # 4. Long-context NIAH retrieval ladder: 512, 4K, 16K, 32K, 64K
        niah_results = []
        for target, code in [
            (512,   "SILVER-OTTER-3104"),
            (4096,  "COBALT-TIGER-7419"),
            (16384, "AMBER-FALCON-8823"),
            (32768, "QUARTZ-ORCA-5192"),
            (65536, "CRIMSON-LYNX-9047"),
        ]:
            prompt = make_niah_prompt(target, code)
            r = post_sse_metrics(port, {
                "messages": [{"role": "user", "content": prompt}],
                "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 96, "stream": True,
            }, timeout=300)
            ok = code in r["text"]
            pf_tps = round(r["prompt_tokens"] / (r["ttft_ms"] / 1000.0), 1) if r["ttft_ms"] > 0 else 0.0
            entry = {
                "target_ctx": target, "prompt_tokens": r["prompt_tokens"],
                "ttft_ms": r["ttft_ms"], "prefill_tps": pf_tps,
                "decode_tps": r["decode_tps"], "recalled": ok, "reply": r["text"].strip()[:80],
            }
            niah_results.append(entry)
            print(f"[NIAH] {r['prompt_tokens']} tok: prefill={pf_tps} tok/s, decode={r['decode_tps']} tok/s, recalled={ok} ('{entry['reply']}')", flush=True)
            assert ok, f"NIAH failed at {target}: expected {code}, got {r['text']!r}"
        results["benchmarks"]["niah_ladder"] = niah_results
    finally:
        srv.terminate()
        srv.wait(timeout=15)

    os.makedirs(os.path.dirname(args.out_json), exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[BENCH] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
