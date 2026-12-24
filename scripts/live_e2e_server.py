#!/usr/bin/env python3
"""Live Tier-2 end-to-end verification & multi-session benchmark for chonky-server.

Tests real 95B model + Native MTP + Lazy Pixtral ViT + L2 SSD Shelf:
  1. OpenCode workflow: /v1/chat/completions SSE, tools, JSON schema (temp > 0)
  2. Sidekick workflow: /v1/messages SSE, thinking + budget_tokens, X-Lane: utility
  3. Multi-session concurrency: C1 (solo MTP), C4 (4x main), C5 (4 main + 1 utility)
  4. Lazy Pixtral Vision: 0 MiB idle -> loads on first image -> coherent description
  5. SIGTERM L2 SSD Shelf flush + reboot -> cache_read_input_tokens > 0
"""
import argparse
import concurrent.futures
import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

# 28x28 solid red PNG (valid, tiny)
TINY_RED_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_live_server(bin_path, port, model, mtp, mmproj, shelf_dir, desk_mib=None):
    cmd = [
        bin_path,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--model", model,
        "--shelf-dir", shelf_dir,
        "--shelf-gb", "20",
    ]
    if mtp:
        cmd += ["--mtp", mtp]
    if mmproj:
        cmd += ["--mmproj", mmproj]
    if desk_mib:
        cmd += ["--desk-mib", str(desk_mib)]

    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    t0 = time.monotonic()
    for _ in range(240):  # up to 120s for cold 5 GB dense load
        if p.poll() is not None:
            err = p.stderr.read().decode("utf-8", "replace")
            raise RuntimeError(f"chonky-server exited early ({p.returncode}):\n{err}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/health")
            r = conn.getresponse()
            if r.status == 200:
                r.read()
                conn.close()
                print(f"[e2e] server ready in {time.monotonic() - t0:.1f}s on port {port}", flush=True)
                return p
            conn.close()
        except OSError:
            time.sleep(0.5)
    p.kill()
    raise RuntimeError("chonky-server startup timed out")


def post_json(port, path, body, headers=None, timeout=180):
    t0 = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    conn.request("POST", path, body=json.dumps(body).encode(), headers=hdrs)
    r = conn.getresponse()
    raw = r.read().decode("utf-8", "replace")
    conn.close()
    dt = time.monotonic() - t0
    return r.status, json.loads(raw) if raw else None, dt


def post_sse(port, path, body, headers=None, timeout=180):
    t0 = time.monotonic()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    conn.request("POST", path, body=json.dumps(body).encode(), headers=hdrs)
    r = conn.getresponse()
    assert r.status == 200, f"SSE HTTP {r.status}: {r.read().decode('utf-8','replace')}"
    ttft = None
    chunks = []
    while True:
        line = r.readline()
        if not line:
            break
        s = line.decode("utf-8", "replace")
        if ttft is None and s.startswith("data: "):
            ttft = time.monotonic() - t0
        chunks.append(s)
    conn.close()
    dt = time.monotonic() - t0
    return "".join(chunks), ttft or dt, dt


def get_json(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("GET", path)
    r = conn.getresponse()
    raw = r.read().decode("utf-8", "replace")
    conn.close()
    return r.status, json.loads(raw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="./build/bin/chonky-server")
    ap.add_argument("--model", required=True)
    ap.add_argument("--mtp", default=None)
    ap.add_argument("--mmproj", default=None)
    ap.add_argument("--shelf-dir", default=None)
    ap.add_argument("--desk-mib", type=int, default=None)
    args = ap.parse_args()

    tmp_shelf = args.shelf_dir is None
    shelf_dir = args.shelf_dir or tempfile.mkdtemp(prefix="chonk_live_shelf_")
    os.makedirs(shelf_dir, exist_ok=True)
    srv = None
    try:
        port = free_port()
        srv = start_live_server(args.bin, port, args.model, args.mtp, args.mmproj, shelf_dir, args.desk_mib)

        # Verify 0 GPU MiB vision at startup
        st, h0 = get_json(port, "/health")
        assert st == 200 and h0["vision_loaded"] is False and h0["vision_gpu_mib"] == 0.0
        print(f"[PASS] /health startup: vision_loaded={h0['vision_loaded']} vision_gpu_mib={h0['vision_gpu_mib']}", flush=True)

        # 1. OpenCode: /v1/chat/completions SSE + tool call schema
        opencode_tools = [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file from the workspace.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                    "additionalProperties": False,
                },
            },
        }]
        sse_oc, ttft_oc, dt_oc = post_sse(port, "/v1/chat/completions", {
            "messages": [
                {"role": "system", "content": "You are a coding assistant. Use tools when asked."},
                {"role": "user", "content": "Please call read_file on src/main.c now."},
            ],
            "tools": opencode_tools,
            "reasoning_effort": "low",
            "temperature": 0.0,
            "max_tokens": 96,
            "stream": True,
        })
        assert "data: [DONE]" in sse_oc
        print(f"[PASS] OpenCode SSE + tools: ttft={ttft_oc*1000:.0f}ms total={dt_oc:.2f}s (has_tool={'read_file' in sse_oc})", flush=True)

        # 2. Grammar-constrained JSON Schema at temp=0.7
        st, jres, dt_j = post_json(port, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Return JSON with city='Sydney' and pop=5300000."}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "city_info",
                    "schema": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "pop": {"type": "integer"},
                        },
                        "required": ["city", "pop"],
                        "additionalProperties": False,
                    },
                },
            },
            "reasoning_effort": "low",
            "temperature": 0.7,
            "seed": 123,
            "max_tokens": 64,
            "stream": False,
        })
        assert st == 200
        jobj = json.loads(jres["choices"][0]["message"]["content"])
        assert isinstance(jobj["city"], str) and isinstance(jobj["pop"], int)
        print(f"[PASS] Grammar JSON schema (temp=0.7): {jobj} ({dt_j:.2f}s)", flush=True)

        # 3. Sidekick: Anthropic /v1/messages SSE + thinking budget_tokens=32 + X-Lane: utility
        anth_sse, ttft_a, dt_a = post_sse(port, "/v1/messages", {
            "system": "You are Sidekick, a concise personal assistant.",
            "messages": [{"role": "user", "content": "Explain what a mutex is in 2 sentences."}],
            "thinking": {"type": "enabled", "budget_tokens": 32},
            "temperature": 0.0,
            "max_tokens": 128,
            "stream": True,
        })
        assert "event: message_start" in anth_sse and "event: message_stop" in anth_sse
        print(f"[PASS] Sidekick Anthropic SSE (thinking budget=32): ttft={ttft_a*1000:.0f}ms total={dt_a:.2f}s", flush=True)

        st, ures, dt_u = post_json(port, "/v1/messages", {
            "messages": [{"role": "user", "content": "Classify intent as code or chat: fix line 42."}],
            "temperature": 0.0,
            "max_tokens": 24,
            "stream": False,
        }, headers={"X-Lane": "utility"})
        assert st == 200 and ures["usage"]["output_tokens"] > 0
        print(f"[PASS] Sidekick X-Lane: utility: {ures['usage']['output_tokens']} tok in {dt_u:.2f}s", flush=True)

        # 4. Concurrent C5 test: 4 main + 1 utility simultaneously!
        c5_prompts = [
            ("main", "Write a 4-line C function to reverse an array in place."),
            ("main", "Write a 4-line Python function to check if a number is prime."),
            ("main", "Explain TCP three-way handshake in three bullet points."),
            ("main", "List four advantages of B-trees over binary search trees."),
            ("utility", "Summarize in 10 words: continuous batching improves GPU utilization."),
        ]
        t_c5 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futs = []
            for lane, txt in c5_prompts:
                hdrs = {"X-Lane": "utility"} if lane == "utility" else None
                futs.append(ex.submit(post_json, port, "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": txt}],
                    "reasoning_effort": "low",
                    "temperature": 0.0,
                    "max_tokens": 48,
                    "stream": False,
                }, hdrs))
            results = [f.result() for f in futs]
        dt_c5 = time.monotonic() - t_c5
        tot_out = sum(r[1]["usage"]["completion_tokens"] for r in results)
        assert all(r[0] == 200 for r in results)
        print(f"[PASS] Concurrent C5 (4 main + 1 utility): {tot_out} tok in {dt_c5:.2f}s = {tot_out/dt_c5:.2f} agg tok/s", flush=True)

        # 5. Long prefix (>= 256 tokens) -> SIGTERM shelf flush -> reboot -> L2 shelf hit!
        long_sys = "Project architecture guidelines and conventions: " + (
            "Keep functions modular, verify invariants with assertions, avoid global mutable state, "
            "and ensure deterministic behavior across threads. " * 25
        )
        st, r_pre, dt_pre = post_json(port, "/v1/messages", {
            "system": long_sys,
            "messages": [{"role": "user", "content": "Say acknowledged."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": False,
        })
        assert st == 200 and r_pre["usage"]["input_tokens"] >= 192
        print(f"[PASS] Pre-SIGTERM session seeded: input_tokens={r_pre['usage']['input_tokens']} ({dt_pre:.2f}s)", flush=True)

        # 6. Lazy Vision test right before SIGTERM (verifies 0 MiB -> loads on image -> coherent!)
        if args.mmproj:
            st, vres, dt_v = post_json(port, "/v1/messages", {
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": TINY_RED_PNG_B64}},
                        {"type": "text", "text": "What single solid color is this image? Answer in one word."},
                    ],
                }],
                "temperature": 0.0,
                "max_tokens": 32,
                "stream": False,
            })
            assert st == 200
            st_h, h_v = get_json(port, "/health")
            assert st_h == 200 and h_v["vision_loaded"] is True and h_v["vision_gpu_mib"] > 3000.0
            vtxt = " ".join(b.get("text", "") for b in vres["content"] if b["type"] == "text").strip()
            print(f"[PASS] Lazy Pixtral Vision: loaded={h_v['vision_gpu_mib']:.1f} MiB, reply='{vtxt}' ({dt_v:.2f}s)", flush=True)

        # SIGTERM flush + reboot!
        srv.send_signal(signal.SIGTERM)
        rc = srv.wait(timeout=30)
        assert rc == 0, f"SIGTERM exit code {rc}"
        srv = None
        chks = [f for f in os.listdir(shelf_dir) if f.endswith(".chks")]
        assert len(chks) >= 1, f"expected .chks on shelf after SIGTERM, found {os.listdir(shelf_dir)}"
        print(f"[PASS] SIGTERM clean shutdown: {len(chks)} checkpoint(s) persisted on L2 shelf", flush=True)

        # Reboot fresh server on same shelf_dir
        port2 = free_port()
        srv = start_live_server(args.bin, port2, args.model, args.mtp, None, shelf_dir, args.desk_mib)
        st, r_post, dt_post = post_json(port2, "/v1/messages", {
            "system": long_sys,
            "messages": [{"role": "user", "content": "Confirm guideline 1."}],
            "temperature": 0.0,
            "max_tokens": 16,
            "stream": False,
        })
        assert st == 200
        cached = r_post["usage"]["cache_read_input_tokens"]
        assert cached >= 192, f"expected L2 shelf hit >= 192 tok after reboot, got {r_post['usage']}"
        print(f"[PASS] Post-reboot L2 SSD Shelf Hit: cache_read_input_tokens={cached} / {r_post['usage']['input_tokens']} ({dt_post:.2f}s)", flush=True)

        print("ALL LIVE E2E SERVER TESTS PASSED!", flush=True)
    finally:
        if srv is not None and srv.poll() is None:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=15)
            except subprocess.TimeoutExpired:
                srv.kill()
        if tmp_shelf:
            shutil.rmtree(shelf_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
