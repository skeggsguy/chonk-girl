#!/usr/bin/env python3
"""Tier-1 HTTP/SSE contract test suite for chonky-server (--mock-engine, < 32 MiB)."""
import http.client
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

SERVER_BIN = os.environ.get("CHONK_SERVER_BIN", "./build/bin/chonky-server")
BIN = SERVER_BIN
TINY_PNG_B64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
)
# Distinct 1x1 blue PNG for cross-image prefix collision checks.
TINY_PNG_B64_ALT = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"
)


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port, shelf_dir, extra=None):
    cmd = [
        BIN, "--mock-engine", "--host", "127.0.0.1", "--port", str(port),
        "--shelf-dir", shelf_dir, "--shelf-gb", "1", "--max-body-mib", "1",
    ]
    if extra:
        cmd.extend(extra)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    for _ in range(50):
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
            conn.request("GET", "/health")
            r = conn.getresponse()
            if r.status == 200:
                r.read()
                conn.close()
                return p
            conn.close()
        except OSError:
            time.sleep(0.05)
    err = p.stderr.read().decode("utf-8", "replace") if p.poll() is not None else "timeout"
    p.kill()
    raise RuntimeError(f"chonky-server failed to start: {err}")


def req_json_full(port, method, path, body=None, headers=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    payload = json.dumps(body).encode() if body is not None else None
    conn.request(method, path, body=payload, headers=hdrs)
    r = conn.getresponse()
    raw = r.read().decode("utf-8", "replace")
    response_headers = {k.lower(): v for k, v in r.getheaders()}
    conn.close()
    return r.status, json.loads(raw) if raw else None, response_headers


def req_json(port, method, path, body=None, headers=None):
    status, parsed, _ = req_json_full(port, method, path, body, headers)
    return status, parsed


def req_sse(port, path, body, headers=None, expect_cors=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    conn.request("POST", path, body=json.dumps(body).encode(), headers=hdrs)
    r = conn.getresponse()
    assert r.status == 200, f"expected 200, got {r.status}"
    assert "text/event-stream" in r.getheader("Content-Type", "")
    assert r.getheader("Access-Control-Allow-Origin") == expect_cors
    raw = r.read().decode("utf-8", "replace")
    conn.close()
    return raw


def sse_json_events(raw):
    events = []
    for frame in raw.replace("\r\n", "\n").split("\n\n"):
        data = "\n".join(
            line[5:].lstrip() for line in frame.splitlines() if line.startswith("data:")
        )
        if data and data != "[DONE]":
            events.append(json.loads(data))
    return events


def req_chunked(port, path, body):
    payload = json.dumps(body).encode()
    cuts = (3, 17, 29, len(payload))
    chunks = []
    start = 0
    for end in cuts:
        if end > start:
            chunks.append(payload[start:end])
            start = end
    wire = b"".join(
        f"{len(chunk):X};test=1\r\n".encode() + chunk + b"\r\n" for chunk in chunks
    ) + b"0\r\nX-Test: done\r\n\r\n"
    sock = socket.create_connection(("127.0.0.1", port), timeout=5)
    sock.sendall(
        f"POST {path} HTTP/1.1\r\nHost: localhost\r\n"
        "Content-Type: application/json\r\nTransfer-Encoding: ChUnKeD\r\n\r\n".encode()
        + wire
    )
    raw = b""
    while True:
        part = sock.recv(65536)
        if not part:
            break
        raw += part
    sock.close()
    head, response_body = raw.split(b"\r\n\r\n", 1)
    status = int(head.split(b" ", 2)[1])
    return status, json.loads(response_body)


def main():
    shelf_dir = tempfile.mkdtemp(prefix="chonk_srv_shelf_")
    port = free_port()
    srv = None
    try:
        srv = start_server(port, shelf_dir)

        # 1. Health, Slots, Models
        st, h = req_json(port, "GET", "/health")
        assert st == 200 and h["status"] == "ok" and h["vision_loaded"] is False
        assert h["vision_gpu_mib"] == 0.0 and h["shelf_enabled"] is True

        st, sl = req_json(port, "GET", "/slots")
        assert st == 200 and len(sl) == 6
        assert [x["lane"] for x in sl] == ["main", "main", "main", "main", "main", "utility"]
        assert all(x["max_ctx"] == 409600 for x in sl[:5])
        assert sl[5]["max_ctx"] == 61440

        st, ms = req_json(port, "GET", "/v1/models")
        assert st == 200 and len(ms["data"]) == 1

        # 2. OpenAI non-streaming + streaming (reasoning_content + content + usage)
        st, res = req_json(port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": False,
        })
        assert st == 200
        m0 = res["choices"][0]["message"]
        assert m0["reasoning_content"] == "Let me think."
        assert m0["content"] == "Hello world!"
        assert res["choices"][0]["finish_reason"] == "stop"

        sse = req_sse(port, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": True,
        })
        assert "data: [DONE]" in sse
        assert '"reasoning_content"' in sse and '"Hello"' in sse

        # 3. OpenAI tool calls streaming + JSON schema response_format
        sse_tc = req_sse(port, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "read_file"}],
            "stream": True,
        })
        assert '"name":"read_file"' in sse_tc
        assert '"finish_reason":"tool_calls"' in sse_tc
        assert 'main.c' in sse_tc

        st, jres = req_json(port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "json_mode"}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "s",
                    "schema": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                },
            },
            "stream": False,
        })
        assert st == 200
        parsed_j = json.loads(jres["choices"][0]["message"]["content"])
        assert parsed_j == {"a": 1}

        # 4. Anthropic /v1/messages non-streaming + SSE (thinking + tool_use + input_json_delta)
        st, ares = req_json(port, "POST", "/v1/messages", {
            "system": "Be helpful.",
            "messages": [{"role": "user", "content": "read_file"}],
            "thinking": {"type": "enabled", "budget_tokens": 100},
            "max_tokens": 64,
            "stream": False,
        })
        assert st == 200 and ares["stop_reason"] == "tool_use"
        types = [b["type"] for b in ares["content"]]
        assert types == ["thinking", "tool_use"]
        assert ares["content"][1]["name"] == "read_file"
        assert ares["content"][1]["input"] == {"path": "main.c"}

        asse = req_sse(port, "/v1/messages", {
            "messages": [{"role": "user", "content": "read_file"}],
            "thinking": {"type": "enabled", "budget_tokens": 100},
            "max_tokens": 64,
            "stream": True,
        })
        for ev in ("event: message_start", "event: content_block_start",
                   "thinking_delta", "input_json_delta", "event: content_block_stop",
                   "event: message_delta", "event: message_stop"):
            assert ev in asse, f"missing {ev} in Anthropic SSE"

        # 5. Anthropic hard thinking.budget_tokens=2 enforcement!
        st, bres = req_json(port, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "Hello"}],
            "thinking": {"type": "enabled", "budget_tokens": 2},
            "max_tokens": 64,
            "stream": False,
        })
        assert st == 200
        # Scripted seq0 has 4 thinking tokens ("Let ", "me ", "think", ".");
        # with budget_tokens=2, mask forces [/THINK] after 2 tokens!
        think_blk = [b for b in bres["content"] if b["type"] == "thinking"][0]
        assert len(think_blk["thinking"]) < len("Let me think."), f"budget not enforced: {think_blk}"

        # 6. X-Lane: utility routing
        st, ures = req_json(port, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 32,
        }, headers={"X-Lane": "utility"})
        assert st == 200 and ures["stop_reason"] == "end_turn"

        # 7. Vision URI security (reject file:// and http://; allow data:image/png;base64)
        st, _ = req_json(port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}},
                {"type": "text", "text": "Hello"},
            ]}],
        })
        assert st == 400
        st, _ = req_json(port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "http://127.0.0.1/x.png"}},
                {"type": "text", "text": "Hello"},
            ]}],
        })
        assert st == 400
        st, vres = req_json(port, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                {"type": "text", "text": "Hello"},
            ]}],
        })
        assert st == 200 and vres["choices"][0]["message"]["content"] == "Hello world!"

        # 8. HTTP 413 Payload Too Large (pre-parse cap 1 MiB)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Content-Type", "application/json")
        conn.putheader("Content-Length", str(2 * 1024 * 1024))
        conn.endheaders()
        r = conn.getresponse()
        assert r.status == 413, f"expected 413, got {r.status}"
        r.read()
        conn.close()

        # 9. SIGTERM shelf flush + reboot L2 cache_read_input_tokens > 0!
        long_prompt = "Hello world! " * 60  # > 64 tokens so >= 1 full KV page cached
        st, r1 = req_json(port, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": long_prompt}],
            "max_tokens": 16,
        })
        assert st == 200 and r1["usage"]["input_tokens"] >= 64

        srv.send_signal(signal.SIGTERM)
        rc = srv.wait(timeout=5)
        assert rc == 0, f"expected clean SIGTERM exit 0, got {rc}"
        srv = None

        # Restart fresh process on same shelf_dir
        port2 = free_port()
        srv = start_server(port2, shelf_dir)
        st, r2 = req_json(port2, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": long_prompt + " more"}],
            "max_tokens": 16,
        })
        assert st == 200
        assert r2["usage"]["cache_read_input_tokens"] >= 64, f"expected L2 shelf hit, got {r2['usage']}"

        # 10. Client disconnect mid-stream cancels slot cleanly
        srv.send_signal(signal.SIGTERM)
        srv.wait(timeout=5)
        port3 = free_port()
        srv = start_server(port3, shelf_dir, extra=["--mock-delay-ms", "40"])
        s = socket.create_connection(("127.0.0.1", port3), timeout=2)
        body_bytes = json.dumps({"messages": [{"role": "user", "content": "Hello"}], "stream": True}).encode()
        s.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body_bytes)}\r\n\r\n".encode()
            + body_bytes
        )
        s.recv(128)
        s.close()  # abrupt disconnect mid-stream!
        time.sleep(0.25)
        st, h3 = req_json(port3, "GET", "/health")
        assert st == 200 and h3["slots_active"] == 0, f"slot leaked after disconnect: {h3}"

        # 10b. Client disconnect BEFORE first token (while sse_headers_pending=true) cancels slot!
        s2 = socket.create_connection(("127.0.0.1", port3), timeout=2)
        s2.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body_bytes)}\r\n\r\n".encode()
            + body_bytes
        )
        time.sleep(0.01)
        s2.close()  # disconnect before headers/tokens arrive!
        time.sleep(0.25)
        st, h3b = req_json(port3, "GET", "/health")
        assert st == 200 and h3b["slots_active"] == 0, f"slot leaked on pre-token disconnect: {h3b}"

        # 11. --utility-lane <N> sets the utility slot context limit.
        srv.send_signal(signal.SIGTERM)
        assert srv.wait(timeout=5) == 0
        srv = None
        port4 = free_port()
        srv = start_server(port4, shelf_dir, extra=["--utility-lane", "100000"])
        st, sl = req_json(port4, "GET", "/slots")
        assert st == 200 and len(sl) == 6
        assert sl[5]["lane"] == "utility" and sl[5]["max_ctx"] == 100000
        srv.send_signal(signal.SIGTERM)
        assert srv.wait(timeout=5) == 0
        srv = None

        # 12. --utility-lane 0 disables the lane; utility requests fall back to MAIN.
        port5 = free_port()
        srv = start_server(port5, shelf_dir, extra=["--utility-lane", "0"])
        st, sl = req_json(port5, "GET", "/slots")
        assert st == 200 and len(sl) == 5
        assert all(x["lane"] == "main" for x in sl)
        st, fallback = req_json(port5, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 32,
        }, headers={"X-Lane": "utility"})
        assert st == 200 and fallback["stop_reason"] == "end_turn"

        # 13. Non-streaming CHONK_FINISH_ERROR returns real HTTP 500/503 + error JSON (never 200)
        st, oerr = req_json(port5, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "trigger_error"}],
            "stream": False,
        })
        assert st in (500, 503), f"expected 500/503 on OpenAI non-stream error, got {st}: {oerr}"
        assert "error" in oerr and isinstance(oerr["error"], dict)

        st, aerr = req_json(port5, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "trigger_error"}],
            "max_tokens": 32,
            "stream": False,
        })
        assert st in (500, 503), f"expected 500/503 on Anthropic non-stream error, got {st}: {aerr}"
        assert aerr.get("type") == "error" and isinstance(aerr.get("error"), dict)

        # 14. Pre-token streaming CHONK_FINISH_ERROR (deferred SSE headers -> real HTTP 500/503)
        st, oserr = req_json(port5, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "trigger_error"}],
            "stream": True,
        })
        assert st in (500, 503), f"expected 500/503 on OpenAI pre-token stream error, got {st}: {oserr}"
        assert "error" in oserr

        st, aserr = req_json(port5, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "trigger_error"}],
            "max_tokens": 32,
            "stream": True,
        })
        assert st in (500, 503), f"expected 500/503 on Anthropic pre-token stream error, got {st}: {aserr}"
        assert aserr.get("type") == "error"

        # 15. Mid-stream SSE CHONK_FINISH_ERROR emits explicit SSE error event (never stop/message_stop)
        omid = req_sse(port5, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "trigger_mid_error"}],
            "stream": True,
        })
        assert '"error"' in omid and "data: [DONE]" in omid, f"missing OpenAI SSE error: {omid}"
        assert '"finish_reason":"stop"' not in omid and '"finish_reason": "stop"' not in omid, (
            f"unexpected stop finish_reason on mid-stream error: {omid}"
        )

        amid = req_sse(port5, "/v1/messages", {
            "messages": [{"role": "user", "content": "trigger_mid_error"}],
            "max_tokens": 32,
            "stream": True,
        })
        assert "event: error" in amid, f"missing Anthropic SSE error: {amid}"
        assert "event: message_stop" not in amid, f"unexpected message_stop on mid-stream error: {amid}"

        # 16. Over-context HTTP 400 envelopes before SSE on both APIs
        srv.send_signal(signal.SIGTERM)
        assert srv.wait(timeout=5) == 0
        srv = None
        port6 = free_port()
        srv = start_server(port6, shelf_dir, extra=["--utility-lane", "32"])
        big_msg = "Hello world! " * 40  # > 32 tokens
        st, oct = req_json(port6, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": big_msg}],
            "stream": True,
        }, headers={"X-Lane": "utility"})
        assert st == 400, f"expected 400 on OpenAI over-context, got {st}: {oct}"
        assert oct["error"]["code"] == "context_length_exceeded"
        assert oct["error"]["n_prompt_tokens"] >= 32 and oct["error"]["n_ctx"] == 32

        st, act = req_json(port6, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": big_msg}],
            "max_tokens": 16,
            "stream": True,
        }, headers={"X-Lane": "utility"})
        assert st == 400, f"expected 400 on Anthropic over-context, got {st}: {act}"
        assert act["type"] == "error" and act["error"]["type"] == "invalid_request_error"
        assert "prompt is too long:" in act["error"]["message"]

        # 17. CORS is OFF by default on JSON/SSE/OPTIONS (localhost protection)
        #     and enabled only when --cors-origin is explicitly configured.
        st, _, headers = req_json_full(port6, "OPTIONS", "/any/route")
        assert st == 204
        assert "access-control-allow-origin" not in headers
        st, _, headers = req_json_full(port6, "GET", "/health")
        assert st == 200 and "access-control-allow-origin" not in headers

        port_cors = free_port()
        cors_srv = start_server(port_cors, shelf_dir, extra=["--cors-origin", "http://localhost:3000"])
        try:
            st, _, headers = req_json_full(port_cors, "OPTIONS", "/any/route")
            assert st == 204
            assert headers["access-control-allow-origin"] == "http://localhost:3000"
            allow_headers = headers["access-control-allow-headers"].lower()
            assert "x-api-key" in allow_headers and "x-lane" in allow_headers
            assert headers["access-control-max-age"] == "86400"
            st, _, headers = req_json_full(port_cors, "GET", "/health")
            assert st == 200 and headers["access-control-allow-origin"] == "http://localhost:3000"
            req_sse(port_cors, "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True, "max_tokens": 4,
            }, expect_cors="http://localhost:3000")
        finally:
            cors_srv.send_signal(signal.SIGTERM)
            cors_srv.wait(timeout=5)

        # 17b. Huge max_tokens (UINT32_MAX) & oversized chunked trailers must not crash/OOM.
        st, huge_mt = req_json(port6, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 4294967295, "stream": False,
        })
        assert st == 200 and "choices" in huge_mt

        sock = socket.create_connection(("127.0.0.1", port6), timeout=5)
        try:
            hdr = (
                "POST /v1/chat/completions HTTP/1.1\r\n"
                "Host: 127.0.0.1\r\n"
                "Content-Type: application/json\r\n"
                "Transfer-Encoding: chunked\r\n"
                "Connection: close\r\n\r\n"
                "2\r\n{}\r\n0\r\n"
            ).encode()
            trailers = (b"X-Pad: " + b"a" * 1000 + b"\r\n") * 80 + b"\r\n"
            try:
                sock.sendall(hdr + trailers)
            except (BrokenPipeError, ConnectionResetError):
                pass
            resp = b""
            try:
                while True:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    resp += chunk
            except ConnectionResetError:
                pass
            assert b"413 Payload Too Large" in resp, f"expected 413 on oversized trailers, got {resp[:200]!r}"
        finally:
            sock.close()

        # 18. Token counting and SDK route aliases.
        for path in ("/v1/messages/count_tokens", "/messages/count_tokens"):
            st, counted = req_json(port6, "POST", path, {
                "system": "Be helpful.",
                "messages": [{"role": "user", "content": "Hello"}],
                "tools": [{"name": "read_file", "input_schema": {"type": "object"}}],
            })
            assert st == 200 and counted["input_tokens"] > 0
        for path in ("/v1/health", "/models"):
            st, _ = req_json(port6, "GET", path)
            assert st == 200
        st, alias_oai = req_json(port6, "POST", "/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 2,
        })
        assert st == 200 and "choices" in alias_oai
        st, alias_anth = req_json(port6, "POST", "/messages", {
            "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 2,
        })
        assert st == 200 and "content" in alias_anth

        # 19. Stop strings spanning mock token boundaries, in both APIs/modes.
        st, stopped = req_json(port6, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": "lo wo", "stream": False,
        })
        assert st == 200
        assert stopped["choices"][0]["message"]["content"] == "Hel"
        assert stopped["choices"][0]["finish_reason"] == "stop"
        st, stopped_a = req_json(port6, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_sequences": ["lo wo"], "max_tokens": 64, "stream": False,
        })
        assert st == 200 and stopped_a["stop_reason"] == "stop_sequence"
        assert stopped_a["stop_sequence"] == "lo wo"
        assert "".join(b.get("text", "") for b in stopped_a["content"] if b["type"] == "text") == "Hel"

        oai_stop_sse = req_sse(port6, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}],
            "stop": ["lo wo"], "stream": True,
        })
        oai_events = sse_json_events(oai_stop_sse)
        oai_text = "".join(
            choice.get("delta", {}).get("content") or ""
            for event in oai_events for choice in event.get("choices", [])
        )
        assert oai_text == "Hel"
        assert any(
            choice.get("finish_reason") == "stop"
            for event in oai_events for choice in event.get("choices", [])
        )
        anth_stop_sse = req_sse(port6, "/v1/messages", {
            "messages": [{"role": "user", "content": "Hello"}],
            "stop_sequences": ["lo wo"], "max_tokens": 64, "stream": True,
        })
        anth_events = sse_json_events(anth_stop_sse)
        anth_text = "".join(
            event.get("delta", {}).get("text", "") for event in anth_events
            if event.get("type") == "content_block_delta"
        )
        assert anth_text == "Hel"
        message_delta = next(e for e in anth_events if e.get("type") == "message_delta")
        assert message_delta["delta"]["stop_reason"] == "stop_sequence"
        assert message_delta["delta"]["stop_sequence"] == "lo wo"

        # 20. Chunked request decoding with extensions and a trailer.
        st, chunked = req_chunked(port6, "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}],
        })
        assert st == 200 and chunked["choices"][0]["message"]["content"] == "Hello world!"

        # 21. Sampler and generation-parameter hygiene.
        st, fallback = req_json(port6, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 2, "max_completion_tokens": None,
        })
        assert st == 200 and fallback["choices"][0]["finish_reason"] == "length"
        assert fallback["usage"]["completion_tokens"] == 2
        st, bad_temp = req_json(port6, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}], "temperature": -1,
        })
        assert st == 400 and bad_temp["error"]["type"] == "invalid_request_error"
        st, _ = req_json(port6, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}], "seed": -1,
        })
        assert st == 200

        # 22. Literal "ours" in text must not disturb attached-image alignment.
        st, vision_ours = req_json(port6, "POST", "/v1/chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "literal \"ours\""},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
            ]}],
        })
        assert st == 200 and vision_ours["choices"][0]["message"]["content"] == "Hello world!"
        st, health_after_vision = req_json(port6, "GET", "/health")
        assert st == 200 and health_after_vision["status"] == "ok"

        # 23. Idle slots retain the last task ID while req_id returns to zero.
        for _ in range(30):
            st, slots_after = req_json(port6, "GET", "/slots")
            idle_slots = [x for x in slots_after if not x["busy"]]
            if idle_slots and any(x["id_task"] > 0 for x in idle_slots):
                break
            time.sleep(0.02)
        assert st == 200 and idle_slots
        assert any(x["id_task"] > 0 for x in idle_slots)
        assert all(x["req_id"] == 0 for x in idle_slots)

        # 24. Truncated tool calls are dropped, and bind errors fail before startup.
        for path, api in (("/v1/chat/completions", "openai"), ("/v1/messages", "anthropic")):
            body = {"messages": [{"role": "user", "content": "trigger_trunc_tool"}],
                    "max_tokens": 6, "stream": False}
            st, truncated = req_json(port6, "POST", path, body)
            assert st == 200
            if api == "openai":
                message = truncated["choices"][0]["message"]
                assert truncated["choices"][0]["finish_reason"] == "length"
                assert "tool_calls" not in message
            else:
                assert truncated["stop_reason"] == "max_tokens"
                assert all(b["type"] != "tool_use" for b in truncated["content"])
            body["stream"] = True
            truncated_sse = req_sse(port6, path, body)
            assert '"arguments":"{}"' not in truncated_sse
            assert '"input":{}' not in truncated_sse
            if api == "openai":
                assert '"finish_reason":"length"' in truncated_sse
            else:
                assert '"stop_reason":"max_tokens"' in truncated_sse

        started = time.monotonic()
        failed = subprocess.run(
            [SERVER_BIN, "--mock-engine", "--host", "not-an-ip"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2,
        )
        assert failed.returncode != 0 and time.monotonic() - started < 2
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as bound:
            bound.bind(("127.0.0.1", 0))
            bound.listen(1)
            started = time.monotonic()
            failed = subprocess.run(
                [SERVER_BIN, "--mock-engine", "--host", "127.0.0.1",
                 "--port", str(bound.getsockname()[1]), "--no-shelf"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=2,
            )
            assert failed.returncode != 0 and time.monotonic() - started < 2

        # 25. Anthropic /v1/messages honors explicit reasoning effort (text & vision)
        # even when thinking.budget_tokens is a constant 50000 safety cap.
        effort_text = "Effort prefix cache probe. " * 10
        st, ef_low1 = req_json(port6, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": effort_text}],
            "thinking": {"type": "enabled", "budget_tokens": 50000},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            "max_tokens": 8,
        })
        assert st == 200 and ef_low1["usage"]["input_tokens"] >= 64
        st, ef_low2 = req_json(port6, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": effort_text + " follow"}],
            "thinking": {"type": "enabled", "budget_tokens": 50000},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            "max_tokens": 8,
        })
        assert st == 200 and ef_low2["usage"]["cache_read_input_tokens"] >= 64, ef_low2["usage"]
        st, ef_max = req_json(port6, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": effort_text + " follow"}],
            "thinking": {"type": "enabled", "budget_tokens": 50000},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "max"},
            "max_tokens": 8,
        })
        assert st == 200 and ef_max["usage"]["cache_read_input_tokens"] == 0, (
            f"expected cache miss when switching low -> max, got {ef_max['usage']}"
        )
        st, ef_oc_low = req_json(port6, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": effort_text + " output_config"}],
            "thinking": {"type": "enabled", "budget_tokens": 50000},
            "output_config": {"effort": "low"},
            "max_tokens": 8,
        })
        assert st == 200 and ef_oc_low["usage"]["cache_read_input_tokens"] >= 64, (
            f"expected output_config.effort='low' to hit low prefix, got {ef_oc_low['usage']}"
        )
        # Vision path (srv_anthropic_render_sentinel): warm a Turn-1 prefix at "low",
        # then send a Turn-2 image-bearing request at "low" (hits Turn-1 checkpoint)
        # vs "max" (misses because MODEL_SETTINGS at byte 0 changed).
        vision_turn1 = "Turn one conversation prefix for vision effort probe. " * 6
        img_blk = {"type": "image", "source": {
            "type": "base64", "media_type": "image/png", "data": TINY_PNG_B64,
        }}
        st, vef_warm = req_json(port6, "POST", "/v1/messages", {
            "messages": [{"role": "user", "content": vision_turn1}],
            "thinking": {"type": "enabled", "budget_tokens": 50000},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            "max_tokens": 8,
        })
        assert st == 200 and vef_warm["usage"]["input_tokens"] >= 64
        vision_turn2_msgs = [
            {"role": "user", "content": vision_turn1},
            {"role": "assistant", "content": "Noted."},
            {"role": "user", "content": [{"type": "text", "text": "describe image"}, img_blk]},
        ]
        st, vef_low = req_json(port6, "POST", "/v1/messages", {
            "messages": vision_turn2_msgs,
            "thinking": {"type": "enabled", "budget_tokens": 50000},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
            "max_tokens": 8,
        })
        assert st == 200 and vef_low["usage"]["cache_read_input_tokens"] >= 64, (
            f"expected vision low request to hit low prefix, got {vef_low['usage']}"
        )
        st, vef_max = req_json(port6, "POST", "/v1/messages", {
            "messages": vision_turn2_msgs,
            "thinking": {"type": "enabled", "budget_tokens": 50000},
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "max"},
            "max_tokens": 8,
        })
        assert st == 200 and vef_max["usage"]["cache_read_input_tokens"] == 0, (
            f"expected vision cache miss when switching low -> max, got {vef_max['usage']}"
        )

        # 26. Multimodal L1 RAM & L2 SSD shelf prefix caching past an image,
        # collision safety across distinct images, and [req ...] src=l1|l2|miss logs.
        vision_shelf_dir = tempfile.mkdtemp(prefix="chonk_srv_vision_shelf_")
        vsrv = None
        try:
            vport1 = free_port()
            vsrv = start_server(vport1, vision_shelf_dir)
            pre_img = "System and history prefix before screenshot. " * 2
            post_img = "Post-screenshot conversation turns extending past multiple KV pages. " * 14
            v_turn1_msgs = [
                {"role": "user", "content": [
                    {"type": "text", "text": pre_img},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                ]},
                {"role": "assistant", "content": post_img},
                {"role": "user", "content": "Follow-up one after screenshot."},
            ]
            st, vr1 = req_json(vport1, "POST", "/v1/chat/completions", {
                "messages": v_turn1_msgs,
                "max_tokens": 8,
            })
            assert st == 200
            assert vr1["usage"]["prompt_tokens"] >= 192, vr1["usage"]
            assert vr1["usage"]["prompt_tokens_details"]["cached_tokens"] == 0, vr1["usage"]

            # Turn 2 with the SAME screenshot must hit L1 RAM strictly PAST the image.
            st, vh_before = req_json(vport1, "GET", "/health")
            assert st == 200
            v_turn2_msgs = v_turn1_msgs + [
                {"role": "assistant", "content": "Hello world!"},
                {"role": "user", "content": "Follow-up two continuing the same vision session."},
            ]
            st, vr2 = req_json(vport1, "POST", "/v1/chat/completions", {
                "messages": v_turn2_msgs,
                "max_tokens": 8,
            })
            assert st == 200
            l1_cached = vr2["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert l1_cached >= 192, f"expected L1 cache hit past image (>=192), got {vr2['usage']}"
            st, vh_after = req_json(vport1, "GET", "/health")
            assert st == 200 and vh_after["l1_ram_hits"] == vh_before["l1_ram_hits"] + 1, vh_after

            # A DIFFERENT image at the same position must NOT falsely match past the image.
            v_diff_msgs = [
                {"role": "user", "content": [
                    {"type": "text", "text": pre_img},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64_ALT}"}},
                ]},
                {"role": "assistant", "content": post_img},
                {"role": "user", "content": "Follow-up one after screenshot."},
            ]
            st, vdiff = req_json(vport1, "POST", "/v1/chat/completions", {
                "messages": v_diff_msgs,
                "max_tokens": 8,
            })
            assert st == 200
            diff_cached = vdiff["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert diff_cached < 64, (
                f"different image must not collide past image page, got cached={diff_cached}"
            )

            # Flush L1 -> L2 SSD shelf via clean SIGTERM and verify miss/l1 log lines.
            vsrv.send_signal(signal.SIGTERM)
            assert vsrv.wait(timeout=5) == 0
            err1 = vsrv.stderr.read().decode("utf-8", "replace")
            vsrv = None
            assert "src=miss " in err1, f"expected src=miss in server log:\n{err1}"
            assert "src=l1 " in err1, f"expected src=l1 in server log:\n{err1}"

            # Restart fresh server on the same shelf_dir (empty L1 RAM) and resume
            # the image-bearing session: must hit L2 SSD shelf past the image!
            vport2 = free_port()
            vsrv = start_server(vport2, vision_shelf_dir)
            v_turn3_msgs = v_turn2_msgs + [
                {"role": "assistant", "content": "Hello world!"},
                {"role": "user", "content": "Resumed after restart — must restore from L2 SSD shelf."},
            ]
            st, vr3 = req_json(vport2, "POST", "/v1/chat/completions", {
                "messages": v_turn3_msgs,
                "max_tokens": 8,
            })
            assert st == 200
            l2_cached = vr3["usage"]["prompt_tokens_details"]["cached_tokens"]
            assert l2_cached >= 192, f"expected L2 SSD shelf hit past image (>=192), got {vr3['usage']}"
            st, vh_l2 = req_json(vport2, "GET", "/health")
            assert st == 200 and vh_l2["l2_shelf_hits"] >= 1, vh_l2

            vsrv.send_signal(signal.SIGTERM)
            assert vsrv.wait(timeout=5) == 0
            err2 = vsrv.stderr.read().decode("utf-8", "replace")
            vsrv = None
            assert "src=l2 " in err2, f"expected src=l2 in restarted server log:\n{err2}"
        finally:
            if vsrv is not None and vsrv.poll() is None:
                vsrv.send_signal(signal.SIGTERM)
                try:
                    vsrv.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    vsrv.kill()
            shutil.rmtree(vision_shelf_dir, ignore_errors=True)

        # 27+28. CLI --help (usage), penalty clamping, vision error/overflow paths,
        #        and --mock-mtp exercising on_sched_mtp_allow (thinking budget + grammar).
        help_res = subprocess.run([BIN, "--help"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert help_res.returncode == 0 and b"Usage:" in help_res.stdout + help_res.stderr

        mtp_port = free_port()
        mtp_shelf = tempfile.mkdtemp(prefix="chonk_test_mtp_srv_")
        msrv = None
        try:
            msrv = start_server(mtp_port, mtp_shelf, extra=["--mock-mtp", "--utility-lane", "128"])

            # Out-of-range frequency/presence penalties clamp safely to [-2.0, 2.0]
            st, p_ok = req_json(mtp_port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "hi"}],
                "frequency_penalty": 5.0,
                "presence_penalty": -5.0,
                "max_tokens": 16,
            })
            assert st == 200 and p_ok["choices"][0]["message"]["content"] == "Hello world!"

            # Async vision invalid base64 payload -> clean 400 via srv_pending_vision_fail
            st, v_bad_b64 = req_json(mtp_port, "POST", "/v1/messages", {
                "model": "nemochonk-nano",
                "max_tokens": 8,
                "messages": [{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "not$$valid=b64"}},
                    {"type": "text", "text": "describe"},
                ]}],
            })
            assert st == 400 and v_bad_b64["type"] == "error", (st, v_bad_b64)

            # Async vision context overflow on utility lane -> 400 via srv_pending_vision_context_fail
            st, v_over = req_json(mtp_port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": "overflow " * 200},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{TINY_PNG_B64}"}},
                ]}],
                "max_tokens": 8,
            }, headers={"X-Lane": "utility"})
            assert st == 400 and v_over["error"]["code"] == "context_length_exceeded", (st, v_over)

            # Anthropic thinking with small budget_tokens exercises thinking_budget gate in on_sched_mtp_allow
            st, mr1 = req_json(mtp_port, "POST", "/v1/messages", {
                "model": "nemochonk-nano",
                "max_tokens": 32,
                "thinking": {"type": "enabled", "budget_tokens": 2},
                "messages": [{"role": "user", "content": "think briefly"}],
            })
            assert st == 200, (st, mr1)

            # Grammar request exercises rc->grammar -> false gate in on_sched_mtp_allow
            st, mr2 = req_json(mtp_port, "POST", "/v1/chat/completions", {
                "messages": [{"role": "user", "content": "json_mode"}],
                "response_format": {"type": "json_object"},
                "max_tokens": 16,
            })
            assert st == 200 and json.loads(mr2["choices"][0]["message"]["content"]) == {"a": 1}

            st, mh = req_json(mtp_port, "GET", "/health")
            assert st == 200 and mh.get("mtp_rounds", 0) >= 1, mh

            msrv.send_signal(signal.SIGTERM)
            assert msrv.wait(timeout=5) == 0
            merr = msrv.stderr.read().decode("utf-8", "replace")
            msrv = None
            req_lines = [ln for ln in merr.splitlines() if ln.startswith("[req ")]
            assert len(req_lines) >= 3, f"expected >=3 [req] log lines:\n{merr}"
            itl_re = re.compile(r"itl=([0-9.]+)/([0-9.]+)/([0-9.]+)ms")
            mtp_re = re.compile(r"mtp=(\d+)/(\d+)\(([0-9.]+)%\)")
            for ln in req_lines:
                m_itl = itl_re.search(ln)
                assert m_itl, f"missing itl= telemetry in log line: {ln}"
                p50, p99, mx = (float(m_itl.group(1)), float(m_itl.group(2)), float(m_itl.group(3)))
                assert 0.0 <= p50 <= p99 <= mx, f"non-monotone ITL in {ln}"
            # Unconstrained request #1 must log per-request mtp=acc/draft(pct%);
            # grammar-constrained last request must NOT log mtp=.
            assert mtp_re.search(req_lines[0]), f"expected mtp= telemetry on unconstrained req:\n{req_lines[0]}"
            assert not mtp_re.search(req_lines[-1]), f"unexpected mtp= telemetry on grammar req:\n{req_lines[-1]}"
        finally:
            if msrv is not None and msrv.poll() is None:
                msrv.send_signal(signal.SIGTERM)
                try:
                    msrv.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    msrv.kill()
            shutil.rmtree(mtp_shelf, ignore_errors=True)

        # 29. ITL + concurrency telemetry under --mock-delay-ms with 2 overlapping requests.
        del_port = free_port()
        del_shelf = tempfile.mkdtemp(prefix="chonk_test_delay_srv_")
        dsrv = None
        try:
            dsrv = start_server(del_port, del_shelf, extra=["--mock-delay-ms", "12"])
            results = [None, None]
            def _worker(slot_i, msg):
                results[slot_i] = req_json(del_port, "POST", "/v1/chat/completions", {
                    "messages": [{"role": "user", "content": msg}],
                    "max_tokens": 8,
                })
            t1 = threading.Thread(target=_worker, args=(0, "concurrent alpha"))
            t2 = threading.Thread(target=_worker, args=(1, "concurrent beta"))
            t1.start()
            t2.start()
            t1.join(timeout=15)
            t2.join(timeout=15)
            assert results[0] is not None and results[0][0] == 200, results[0]
            assert results[1] is not None and results[1][0] == 200, results[1]

            dsrv.send_signal(signal.SIGTERM)
            assert dsrv.wait(timeout=5) == 0
            derr = dsrv.stderr.read().decode("utf-8", "replace")
            dsrv = None
            dlines = [ln for ln in derr.splitlines() if ln.startswith("[req ")]
            assert len(dlines) == 2, f"expected 2 [req] lines:\n{derr}"
            itl_re = re.compile(r"itl=([0-9.]+)/([0-9.]+)/([0-9.]+)ms")
            for ln in dlines:
                m_itl = itl_re.search(ln)
                assert m_itl, f"missing itl= in {ln}"
                p50, p99, mx = (float(m_itl.group(1)), float(m_itl.group(2)), float(m_itl.group(3)))
                assert 0.0 <= p50 <= p99 <= mx and mx >= 8.0, f"unexpected delayed ITL in {ln}"
            assert any("concur=2" in ln for ln in dlines), f"expected concur=2 on overlapping requests:\n{derr}"
        finally:
            if dsrv is not None and dsrv.poll() is None:
                dsrv.send_signal(signal.SIGTERM)
                try:
                    dsrv.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    dsrv.kill()
            shutil.rmtree(del_shelf, ignore_errors=True)

        print("test_server.py: ALL 29 CONTRACT SCENARIOS PASSED")
    finally:
        if srv is not None and srv.poll() is None:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=3)
            except subprocess.TimeoutExpired:
                srv.kill()
        shutil.rmtree(shelf_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
