#!/usr/bin/env python3
"""Multi-session speed, prefill-during-decode stutter, and utility-lane benchmark for chonky-server.

Measures:
  1. C1-mtp Turn 1 + Turn 2 (L1 prefix cache hit — checks MTP stays active after cache hit)
  2. C_pf_dec (Session A decoding while Session B prefills a cold 6K prompt):
       - Session A decode tok/s, p99 ITL, max ITL DURING Session B's prefill
       - Session B prefill tok/s & TTFT DURING Session A's decode
  3. C2-util (Session A decoding while X-Lane: utility arrives mid-stream):
       - Session A decode tok/s before / during / after utility call
       - Utility TTFT & tok/s
  4. C2 (2 concurrent main sessions, distinct prompts)
  5. C4 (4 concurrent main sessions, distinct prompts)
  6. C2-pp (2 concurrent 2.5K cold prefills)
  7. C4-4k (4 concurrent ~4K-context sessions, distinct prompts)
"""
import argparse
import concurrent.futures
import http.client
import json
import os
import socket
import subprocess
import sys
import threading
import time
import zlib


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(bin_path, port, model, mtp, desk_mib, extra_args=None, env_extra=None):
    cmd = [
        bin_path, "--host", "127.0.0.1", "--port", str(port),
        "--model", model, "--no-shelf", "--desk-mib", str(desk_mib),
    ]
    if mtp:
        cmd += ["--mtp", mtp]
    if extra_args:
        cmd += extra_args
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    for _ in range(240):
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


def post_sse_trace(port, body, headers=None, timeout=300, on_token_count=None):
    t0 = time.monotonic()
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    c.request("POST", "/v1/chat/completions", body=json.dumps(body).encode(), headers=hdrs)
    r = c.getresponse()
    if r.status != 200:
        err = r.read().decode("utf-8", "replace")
        c.close()
        raise RuntimeError(f"HTTP {r.status}: {err}")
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
                if on_token_count is not None:
                    on_token_count(len(token_times), now)
            if delta.get("content"):
                text_parts.append(delta["content"])
    c.close()
    t_end = time.monotonic()
    ttft = (token_times[0] - t0) if token_times else (t_end - t0)
    itls = [(token_times[i] - token_times[i - 1]) * 1000.0 for i in range(1, len(token_times))]
    itls_s = sorted(itls)
    p50 = itls_s[int(0.50 * len(itls_s))] if itls_s else 0.0
    p95 = itls_s[int(0.95 * len(itls_s))] if itls_s else 0.0
    p99 = itls_s[min(len(itls_s) - 1, int(0.99 * len(itls_s)))] if itls_s else 0.0
    mx = itls_s[-1] if itls_s else 0.0
    gen_dur = (token_times[-1] - token_times[0]) if len(token_times) >= 2 else (t_end - t0)
    out_tok = usage["completion_tokens"] if usage else len(token_times)
    in_tok = usage["prompt_tokens"] if usage else 0
    cache_rd = 0
    if usage and isinstance(usage.get("prompt_tokens_details"), dict):
        cache_rd = usage["prompt_tokens_details"].get("cached_tokens", 0)
    return {
        "t0": t0,
        "t_first": token_times[0] if token_times else t_end,
        "t_end": t_end,
        "token_times": token_times,
        "prompt_tokens": in_tok,
        "cached_tokens": cache_rd,
        "completion_tokens": out_tok,
        "ttft_ms": round(ttft * 1000.0, 1),
        "decode_tps": round((out_tok - 1) / gen_dur, 2) if gen_dur > 0 and out_tok > 1 else 0.0,
        "p50_itl_ms": round(p50, 2),
        "p95_itl_ms": round(p95, 2),
        "p99_itl_ms": round(p99, 2),
        "max_itl_ms": round(mx, 2),
    }


def make_distinct_doc(seed_tag, target_tokens):
    """Non-repeating-ish realistic technical corpus per seed_tag (avoids prefix sharing)."""
    topics = [
        "lock-free ring buffers, memory barriers, acquire-release semantics, false sharing prevention",
        "paged virtual memory, TLB shootdowns, hugepage promotion, copy-on-write page faults",
        "B+tree latch crabbing, write-ahead logging, ARIES recovery, group commit batching",
        "NVMe submission queues, MSI-X interrupts, F_NOCACHE alignment, queue depth saturation",
        "Metal compute shaders, simdgroup matrix multiply, threadgroup memory bank conflicts",
        "TCP congestion control, BBR pacing, ECN marking, socket buffer autotuning",
        "SSA compiler IR, register allocation graph coloring, loop invariant code motion",
        "Raft consensus log replication, leader lease reads, snapshot compaction, pre-vote",
    ]
    parts = [f"Technical specification dossier [{seed_tag}]:\n"]
    idx = 0
    while len(" ".join(parts)) < target_tokens * 4:
        t = topics[(idx + zlib.crc32(seed_tag.encode())) % len(topics)]
        parts.append(
            f"Section {seed_tag}-{idx:04d}: Analysis of {t} under workload profile "
            f"alpha={idx*7+3}, beta={idx*13+5}, queue_depth={(idx%16)+1}, "
            f"latency_target_us={120 + (idx*19)%400}. Engineers observed throughput "
            f"scaling factor {1.0 + (idx%9)*0.11:.2f}x with invariant check ID-{seed_tag}-{idx}.\n"
        )
        idx += 1
    return "".join(parts)


def window_stats(token_times, w_start, w_end):
    """Compute decode tok/s and ITL percentiles strictly overlapping [w_start, w_end]."""
    in_w = [t for t in token_times if w_start <= t <= w_end]
    # Also include the immediately preceding token so we capture the stall crossing w_start
    prev = [t for t in token_times if t < w_start]
    if prev:
        seq = [prev[-1]] + in_w
    else:
        seq = in_w
    if len(seq) < 2:
        return {"n_tok": len(in_w), "tps": 0.0, "p50_itl_ms": 0.0, "p99_itl_ms": 0.0, "max_itl_ms": round((w_end - w_start) * 1000.0, 1)}
    itls = [(seq[i] - seq[i - 1]) * 1000.0 for i in range(1, len(seq))]
    itls_s = sorted(itls)
    dur = w_end - w_start
    tps = len(in_w) / dur if dur > 0 else 0.0
    p50 = itls_s[int(0.50 * len(itls_s))]
    p99 = itls_s[min(len(itls_s) - 1, int(0.99 * len(itls_s)))]
    return {
        "n_tok": len(in_w),
        "tps": round(tps, 2),
        "p50_itl_ms": round(p50, 1),
        "p99_itl_ms": round(p99, 1),
        "max_itl_ms": round(itls_s[-1], 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--srv-bin", default="./build/bin/chonky-server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mirror", default=None, help="Optional 2nd-SSD mirror shard-1 path")
    ap.add_argument("--mtp", required=True)
    ap.add_argument("--desk-mib", type=int, default=32768)
    ap.add_argument("--only", default="all", help="comma-separated subset or 'all'")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()

    want = set(args.only.split(",")) if args.only != "all" else {
        "c1", "pf_dec", "c2_util", "c2", "c4", "c2_pp", "c4_4k"
    }

    extra_args = ["--mirror", args.mirror] if args.mirror else None
    port = free_port()
    srv = start_server(args.srv_bin, port, args.model, args.mtp, args.desk_mib, extra_args=extra_args)
    out = {}
    try:
        # Warmup
        _ = post_sse_trace(port, {
            "messages": [{"role": "user", "content": "Write a concise C function for binary search."}],
            "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 64, "stream": True,
        })

        # 1. C1 Turn 1 + Turn 2 (L1 cache hit)
        if "c1" in want:
            doc1 = make_distinct_doc("C1TURN", 550)
            t1 = post_sse_trace(port, {
                "messages": [
                    {"role": "system", "content": doc1},
                    {"role": "user", "content": "Summarize section 0001 and write a 40-line C ring buffer."},
                ],
                "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 96, "stream": True,
            })
            t2 = post_sse_trace(port, {
                "messages": [
                    {"role": "system", "content": doc1},
                    {"role": "user", "content": "Now write a 40-line C hash table with linear probing."},
                ],
                "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 96, "stream": True,
            })
            out["c1_turn1"] = {k: v for k, v in t1.items() if k != "token_times"}
            out["c1_turn2_cached"] = {k: v for k, v in t2.items() if k != "token_times"}
            print(f"[C1 Turn1]        pp_tok={t1['prompt_tokens']} ttft={t1['ttft_ms']}ms dec={t1['decode_tps']} tok/s p99_ITL={t1['p99_itl_ms']}ms", flush=True)
            print(f"[C1 Turn2 cached] pp_tok={t2['prompt_tokens']} cached={t2['cached_tokens']} ttft={t2['ttft_ms']}ms dec={t2['decode_tps']} tok/s p99_ITL={t2['p99_itl_ms']}ms", flush=True)

        # 2. C_pf_dec: Session A decoding while Session B prefills a cold 6K prompt
        if "pf_dec" in want:
            a_ready = threading.Event()
            def on_a_tok(cnt, _ts):
                if cnt == 12:
                    a_ready.set()
            pf_doc = make_distinct_doc("STORM6K", 6000)
            def run_a():
                return post_sse_trace(port, {
                    "messages": [{"role": "user", "content": "Write a detailed, well-commented C11 implementation of a red-black tree with insertion, rotation helpers, and traversal."}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 220, "stream": True,
                }, on_token_count=on_a_tok)
            def run_b():
                a_ready.wait(timeout=30)
                return post_sse_trace(port, {
                    "messages": [{"role": "user", "content": pf_doc + "\nSummarize the three main themes in 2 sentences."}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 24, "stream": True,
                })
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(run_a)
                fb = ex.submit(run_b)
                ra = fa.result()
                rb = fb.result()
            win = window_stats(ra["token_times"], rb["t0"], rb["t_first"])
            pf_tps = round(rb["prompt_tokens"] / (rb["ttft_ms"] / 1000.0), 1) if rb["ttft_ms"] > 0 else 0.0
            out["c_pf_dec"] = {
                "dec_overall_tps": ra["decode_tps"],
                "dec_during_pf": win,
                "pf_prompt_tokens": rb["prompt_tokens"],
                "pf_ttft_ms": rb["ttft_ms"],
                "pf_tps": pf_tps,
            }
            print(
                f"[C_pf_dec 6K]     dec_during_pf={win['tps']} tok/s (n={win['n_tok']}, p99_ITL={win['p99_itl_ms']}ms, max_ITL={win['max_itl_ms']}ms) | "
                f"pf={pf_tps} tok/s ({rb['prompt_tokens']} tok in {rb['ttft_ms']}ms) | dec_overall={ra['decode_tps']} tok/s",
                flush=True,
            )

        # 3. C2-util: Session A decoding while utility arrives mid-stream
        if "c2_util" in want:
            u_go = threading.Event()
            def on_a2(cnt, _ts):
                if cnt == 20:
                    u_go.set()
            def run_main():
                return post_sse_trace(port, {
                    "messages": [{"role": "user", "content": "Write a complete C11 arena allocator with alignment, reset, mark/rewind, and thorough comments explaining every function."}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 180, "stream": True,
                }, on_token_count=on_a2)
            def run_util():
                u_go.wait(timeout=30)
                return post_sse_trace(port, {
                    "messages": [{"role": "user", "content": "Classify as bug, feature, or refactor and explain in one short sentence: Replace linear search with binary search in symbol table."}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 32, "stream": True,
                }, headers={"X-Lane": "utility"})
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fm = ex.submit(run_main)
                fu = ex.submit(run_util)
                rm = fm.result()
                ru = fu.result()
            w_pre  = window_stats(rm["token_times"], rm["t_first"], ru["t0"])
            w_dur  = window_stats(rm["token_times"], ru["t0"], ru["t_end"])
            w_post = window_stats(rm["token_times"], ru["t_end"], rm["t_end"])
            out["c2_util"] = {
                "main_overall_tps": rm["decode_tps"],
                "main_pre_util": w_pre,
                "main_during_util": w_dur,
                "main_post_util": w_post,
                "util_ttft_ms": ru["ttft_ms"],
                "util_tps": ru["decode_tps"],
            }
            print(
                f"[C2-util]         main pre={w_pre['tps']} / during={w_dur['tps']} / post={w_post['tps']} tok/s (overall={rm['decode_tps']}) | "
                f"util TTFT={ru['ttft_ms']}ms dec={ru['decode_tps']} tok/s",
                flush=True,
            )

        # 4. C2 (2 concurrent main sessions)
        if "c2" in want:
            p2 = [
                "Write a C11 implementation of merge sort for linked lists with comments.",
                "Write a Python async rate limiter using a token bucket with unit tests.",
            ]
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                res2 = [f.result() for f in [ex.submit(post_sse_trace, port, {
                    "messages": [{"role": "user", "content": p}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 96, "stream": True,
                }) for p in p2]]
            dt = time.monotonic() - t0
            tot = sum(x["completion_tokens"] for x in res2)
            # Pure decode aggregate: average of per-client decode_tps * B
            dec_agg = round(sum(x["decode_tps"] for x in res2), 2)
            p99 = round(max(x["p99_itl_ms"] for x in res2), 2)
            out["c2"] = {"wall_agg_tps": round(tot / dt, 2), "dec_agg_tps": dec_agg, "per_user_dec_tps": round(dec_agg / 2, 2), "max_p99_itl_ms": p99}
            print(f"[C2 B=2]          dec_agg={dec_agg} tok/s ({dec_agg/2:.2f}/user), wall_agg={tot/dt:.2f} tok/s, max_p99_ITL={p99}ms", flush=True)

        # 5. C4 (4 concurrent main sessions)
        if "c4" in want:
            p4 = [
                "Write a C function to compute CRC32 with a lookup table and explain the polynomial.",
                "Write a Python LRU cache class using OrderedDict with get, put, and eviction stats.",
                "Explain how Apple Silicon unified memory eliminates PCIe copies for GPU inference.",
                "Write a short C hash table with open addressing, linear probing, and dynamic resize.",
            ]
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                res4 = [f.result() for f in [ex.submit(post_sse_trace, port, {
                    "messages": [{"role": "user", "content": p}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 96, "stream": True,
                }) for p in p4]]
            dt = time.monotonic() - t0
            tot = sum(x["completion_tokens"] for x in res4)
            dec_agg = round(sum(x["decode_tps"] for x in res4), 2)
            p99 = round(max(x["p99_itl_ms"] for x in res4), 2)
            out["c4"] = {"wall_agg_tps": round(tot / dt, 2), "dec_agg_tps": dec_agg, "per_user_dec_tps": round(dec_agg / 4, 2), "max_p99_itl_ms": p99}
            print(f"[C4 B=4]          dec_agg={dec_agg} tok/s ({dec_agg/4:.2f}/user), wall_agg={tot/dt:.2f} tok/s, max_p99_ITL={p99}ms", flush=True)

        # 6. C2-pp (2 concurrent 2.5K cold prefills)
        if "c2_pp" in want:
            d_a = make_distinct_doc("PP2A", 2500) + "\nGive a 1-sentence summary."
            d_b = make_distinct_doc("PP2B", 2500) + "\nGive a 1-sentence summary."
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
                fa = ex.submit(post_sse_trace, port, {
                    "messages": [{"role": "user", "content": d_a}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 16, "stream": True,
                })
                fb = ex.submit(post_sse_trace, port, {
                    "messages": [{"role": "user", "content": d_b}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 16, "stream": True,
                })
                ra, rb = fa.result(), fb.result()
            pf_wall = max(ra["t_first"], rb["t_first"]) - t0
            tot_in = ra["prompt_tokens"] + rb["prompt_tokens"]
            agg_pp = round(tot_in / pf_wall, 1) if pf_wall > 0 else 0.0
            out["c2_pp"] = {
                "tot_prompt_tokens": tot_in,
                "agg_pp_tps": agg_pp,
                "ttft_a_ms": ra["ttft_ms"],
                "ttft_b_ms": rb["ttft_ms"],
            }
            print(f"[C2-pp 2x2.5K]    agg_pp={agg_pp} tok/s ({tot_in} tok, ttft_a={ra['ttft_ms']}ms, ttft_b={rb['ttft_ms']}ms)", flush=True)

        # 7. C4-4k (4 concurrent ~4K-context sessions)
        if "c4_4k" in want:
            docs4 = [make_distinct_doc(f"C4LONG{i}", 3800) + "\nWrite a 50-word technical summary." for i in range(4)]
            t0 = time.monotonic()
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
                res4l = [f.result() for f in [ex.submit(post_sse_trace, port, {
                    "messages": [{"role": "user", "content": d}],
                    "reasoning_effort": "low", "temperature": 0.0, "max_tokens": 64, "stream": True,
                }) for d in docs4]]
            dt = time.monotonic() - t0
            dec_agg = round(sum(x["decode_tps"] for x in res4l), 2)
            tot_in = sum(x["prompt_tokens"] for x in res4l)
            pf_wall = max(x["t_first"] for x in res4l) - t0
            agg_pp = round(tot_in / pf_wall, 1) if pf_wall > 0 else 0.0
            p99 = round(max(x["p99_itl_ms"] for x in res4l), 2)
            out["c4_4k"] = {
                "tot_prompt_tokens": tot_in,
                "agg_pp_tps": agg_pp,
                "dec_agg_tps": dec_agg,
                "per_user_dec_tps": round(dec_agg / 4, 2),
                "max_p99_itl_ms": p99,
            }
            print(f"[C4-4k 4x3.8K]    agg_pp={agg_pp} tok/s | dec_agg={dec_agg} tok/s ({dec_agg/4:.2f}/user), max_p99_ITL={p99}ms", flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=15)

    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"[bench_multisession] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
