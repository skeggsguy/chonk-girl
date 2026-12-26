#!/usr/bin/env python3
"""Tier-2 live soak/adversarial checks for an already-running chonky-server."""
import argparse
import base64
import concurrent.futures
import json
import re
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from urllib.parse import urlsplit

BASE = "http://127.0.0.1:8080"

def log(message):
    print(f"[soak {time.strftime('%H:%M:%S')}] {message}", flush=True)

def decode_response(status, raw):
    text = raw.decode("utf-8", "replace")
    try:
        body = json.loads(text) if text else None
    except json.JSONDecodeError:
        body = text
    return status, body

def http_json(base, method, path, payload=None, headers=None, timeout=180):
    data = json.dumps(payload).encode() if payload is not None else None
    request_headers = {"Content-Type": "application/json"}
    if headers:
        request_headers.update(headers)
    req = urllib.request.Request(base + path, data=data, headers=request_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return decode_response(response.status, response.read())
    except urllib.error.HTTPError as error:
        return decode_response(error.code, error.read())

def get_json(path, timeout=10):
    status, body = http_json(BASE, "GET", path, timeout=timeout)
    assert status == 200 and isinstance(body, (dict, list)), (path, status, body)
    return body

def post(path, payload, headers=None, timeout=600):
    return http_json(BASE, "POST", path, payload, headers, timeout)

def post_ok(path, payload, headers=None, timeout=600):
    status, body = post(path, payload, headers, timeout)
    assert status == 200 and isinstance(body, dict), (path, status, body)
    return body

def chat_payload(messages, max_tokens=16, stream=False):
    return {"messages": messages, "max_tokens": max_tokens, "stream": stream,
            "temperature": 0.0, "reasoning_effort": "low"}

def assistant_replay(message):
    """OpenCode-style replay: content only, with reasoning deliberately stripped."""
    return {"role": "assistant", "content": message.get("content") or ""}

def response_content(body):
    message = body.get("choices", [{}])[0].get("message", {})
    return (message.get("content") or message.get("reasoning_content") or "").strip()

def cached_tokens(body):
    usage = body.get("usage", {})
    return usage.get("prompt_tokens_details", {}).get(
        "cached_tokens", usage.get("cache_read_input_tokens", 0))

def input_tokens(body):
    usage = body.get("usage", {})
    return usage.get("input_tokens", usage.get("prompt_tokens", 0))

def long_prompt(index):
    sentence = (f"conversation {index} preserves cache identity while testing shelf "
                "spill and restore behavior carefully ")
    return sentence * 24 + f"Give a concise acknowledgement for conversation {index}."

def make_png():
    """Generate a valid 2x2 RGB PNG using only the standard library."""
    def chunk(tag, data):
        return (struct.pack(">I", len(data)) + tag + data +
                struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))
    raw = b"".join(b"\0" + bytes((255, 0, 0, 0, 0, 255)) for _ in range(2))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")

def check_churn():
    log("check 1: six long OpenCode conversations, L1/L2 churn, and cache restore")
    conversations = []
    for index in range(6):
        first = [{"role": "user", "content": long_prompt(index)}]
        r1 = post_ok("/v1/chat/completions", chat_payload(first))
        assert input_tokens(r1) > 256 and response_content(r1), (index, r1)
        message = r1["choices"][0]["message"]
        second = first + [assistant_replay(message),
                          {"role": "user", "content": "Continue with one concise sentence."}]
        r2 = post_ok("/v1/chat/completions", chat_payload(second))
        assert input_tokens(r2) > 256 and cached_tokens(r2) > 0, (index, r2)
        conversations.append(second)
    health = get_json("/health")
    assert health.get("status") == "ok" and health.get("shelf_spills", 0) >= 1, health
    before = get_json("/health").get("l2_shelf_hits", 0)
    restored = post_ok("/v1/chat/completions", chat_payload(conversations[0]))
    after = get_json("/health").get("l2_shelf_hits", 0)
    assert cached_tokens(restored) > 0 and after > before, (restored, before, after)
    log(f"check 1 PASS: shelf_spills={health['shelf_spills']}, L2 hits +{after - before}")

def check_utility_burst():
    log("check 2: four main requests plus six queued utility requests")
    def fire(index):
        lane = "utility" if index >= 4 else "main"
        headers = {"X-Lane": lane} if lane == "utility" else None
        payload = chat_payload([{"role": "user", "content": f"Burst request {index}: reply briefly."}], 24)
        return lane, post("/v1/chat/completions", payload, headers)
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(fire, range(10)))
    for lane, (status, body) in results:
        assert status == 200 and status != 429 and isinstance(body, dict), (lane, status, body)
        assert response_content(body), (lane, body)
    log("check 2 PASS: all 10 returned HTTP 200 with content and zero 429s")

def disconnect_once(host, port, index):
    payload = json.dumps(chat_payload([{"role": "user", "content": f"Stream {index} forever."}],
                                      max_tokens=1024, stream=True)).encode()
    with socket.create_connection((host, port), timeout=10) as sock:
        sock.settimeout(60)
        sock.sendall((f"POST /v1/chat/completions HTTP/1.1\r\nHost: {host}\r\n"
                      f"Content-Type: application/json\r\nContent-Length: {len(payload)}\r\n"
                      "Connection: close\r\n\r\n").encode() + payload)
        received = b""
        while b"data:" not in received:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
        assert b"data:" in received, f"stream {index} produced no first chunk"
    # Context manager close is deliberately immediate, mid-stream.

def check_disconnects():
    log("check 3: three mid-stream disconnects and error-contract responsiveness")
    parsed = urlsplit(BASE)
    assert parsed.scheme == "http", "raw disconnect check requires an http:// base URL"
    host, port = parsed.hostname, parsed.port or 80
    pre_slots = get_json("/slots")
    max_pre_id = max((s.get("id_task", 0) for s in pre_slots if isinstance(s, dict)), default=0)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda i: disconnect_once(host, port, i), range(3)))
    deadline = time.monotonic() + 5
    while True:
        slots = get_json("/slots")
        leaked = [s for s in slots if s.get("busy") and s.get("req_id", 0) > max_pre_id
                  and s.get("prompt_tokens", 0) < 64]
        if not leaked:
            break
        assert time.monotonic() < deadline, f"disconnect slots leaked: {leaked}"
        time.sleep(0.1)
    assert isinstance(slots, list)
    followup = post_ok("/v1/chat/completions", chat_payload(
        [{"role": "user", "content": "Reply with exactly: recovered"}], 8))
    assert response_content(followup)
    assert get_json("/health").get("status") == "ok" and isinstance(get_json("/slots"), list)
    log("check 3 PASS: disconnect slots drained within 5s; follow-up and /health + /slots are clean")

def check_vision(wait_sec):
    log(f"check 4: busy-time vision load and idle unload (wait {wait_sec}s)")
    image = {"type": "image_url", "image_url": {"url": make_png()}}
    payload = chat_payload([{"role": "user", "content": [image, {"type": "text", "text": "Describe it briefly."}]}], 16)
    post_ok("/v1/chat/completions", payload)
    assert get_json("/health").get("vision_loaded") is True
    deadline = time.monotonic() + wait_sec
    while time.monotonic() < deadline:
        post_ok("/v1/chat/completions", chat_payload(
            [{"role": "user", "content": "Keep the text lane busy; reply briefly."}], 8))
        health = get_json("/health")
        if health.get("vision_loaded") is False and health.get("vision_gpu_mib") == 0.0:
            log("check 4 PASS: vision unloaded to 0 MiB under periodic text load")
            return
        time.sleep(min(1.0, max(0.0, deadline - time.monotonic())))
    raise AssertionError(f"vision did not unload within {wait_sec}s: {get_json('/health')}")

def swap_mb():
    output = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    match = re.search(r"used\s*=\s*([0-9.]+)([KMGT])", output)
    assert match, output
    scale = {"K": 1 / 1024, "M": 1, "G": 1024, "T": 1024 * 1024}
    return float(match.group(1)) * scale[match.group(2)]

def dry_run():
    png = make_png()
    assert base64.b64decode(png.split(",", 1)[1]).startswith(b"\x89PNG\r\n\x1a\n")
    first = [{"role": "user", "content": long_prompt(7)}]
    assert len(first[0]["content"].split()) > 256
    replay = assistant_replay({"content": "answer", "reasoning_content": "secret"})
    assert replay == {"role": "assistant", "content": "answer"}
    assert cached_tokens({"usage": {"prompt_tokens_details": {"cached_tokens": 9}}}) == 9

    class FakeResponse:
        status = 200
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def read(self):
            return b'{"status":"ok"}'

    def fake_urlopen(request, timeout):
        assert request.full_url == "http://offline.invalid/health" and timeout == 1
        return FakeResponse()

    original = urllib.request.urlopen
    urllib.request.urlopen = fake_urlopen
    try:
        assert http_json("http://offline.invalid", "GET", "/health", timeout=1) == (200, {"status": "ok"})
    finally:
        urllib.request.urlopen = original
    assert decode_response(400, b'{"error":{}}') == (400, {"error": {}})
    log("dry-run PASS: CLI, payload builders, synthetic PNG, and HTTP helpers (zero network)")

def main():
    global BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default=BASE)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-vision", action="store_true")
    parser.add_argument("--vision-wait-sec", type=float, default=65)
    args = parser.parse_args()
    if args.vision_wait_sec <= 0:
        parser.error("--vision-wait-sec must be positive")
    BASE = args.base_url.rstrip("/")
    if args.dry_run:
        dry_run()
        return
    before = swap_mb()
    try:
        check_churn()
        check_utility_burst()
        check_disconnects()
        if not args.skip_vision:
            check_vision(args.vision_wait_sec)
    finally:
        delta = swap_mb() - before
        log(f"swap delta: {delta:+.1f} MiB")
        assert delta <= 50, f"swap grew by {delta:.1f} MiB (> 50 MiB)"
    log("ALL SOAK/HARDENING CHECKS PASSED")


if __name__ == "__main__":
    main()
