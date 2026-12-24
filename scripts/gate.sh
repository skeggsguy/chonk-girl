#!/bin/bash
# scripts/gate.sh — Tier-2 safe execution gate for chonky-girl on 64 GiB M5 Pro.
#
# Guarantees only one large model process runs at a time, enforces a swap delta
# ceiling, settles macOS VM before restoring the co-hosted everyday server, clears
# any stale HALT file (per user authorization) if needed, and verifies /health.
#
# Usage:
#   scripts/gate.sh [--dry-run] [--no-restart] [--allow-swap-mb N] -- <cmd> [args...]

set -u

LIBRARY_SH="${CHONK_LIBRARY_SH:-}"
HALT_FILE="${CHONK_HALT_FILE:-}"
HEALTH_URL="${CHONK_HEALTH_URL:-http://127.0.0.1:8080/health}"
WAIT_STOP_S="${CHONK_WAIT_STOP_S:-45}"
SETTLE_S="${CHONK_SETTLE_S:-18}"
WAIT_HEALTH_S="${CHONK_WAIT_HEALTH_S:-90}"

DRY_RUN=0
NO_RESTART=0
ALLOW_SWAP_MB=4

usage() {
    cat <<'EOF'
usage: scripts/gate.sh [--dry-run] [--no-restart] [--allow-swap-mb N] -- <command> [args...]
EOF
}

usage_error() {
    echo "[gate] error: $1" >&2
    usage >&2
    exit 64
}

while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift ;;
        --no-restart) NO_RESTART=1; shift ;;
        --allow-swap-mb)
            [ $# -ge 2 ] || usage_error "--allow-swap-mb needs a value"
            ALLOW_SWAP_MB="$2"; shift 2 ;;
        --allow-swap-mb=*)
            ALLOW_SWAP_MB="${1#*=}"; shift ;;
        --) shift; break ;;
        -*) usage_error "unknown option: $1" ;;
        *) break ;;
    esac
done

CMD=("$@")
[ ${#CMD[@]} -gt 0 ] || usage_error "no command given"

case "$ALLOW_SWAP_MB" in
    ''|*[!0-9.]*|*.*.*) usage_error "--allow-swap-mb must be a non-negative number" ;;
esac

if [ -n "$LIBRARY_SH" ] && [ ! -f "$LIBRARY_SH" ]; then
    echo "[gate] error: library script not found: $LIBRARY_SH" >&2
    exit 65
fi

swap_used_mb() {
    sysctl -n vm.swapusage 2>/dev/null | awk '{
        for (i = 1; i <= NF; i++) {
            if ($i == "used" && $(i + 1) == "=") {
                v = $(i + 2)
                sub(/M$/, "", v)
                print v + 0
                exit
            }
        }
    }'
}

memory_summary() {
    echo "[gate] --- memory summary ---"
    echo "[gate] swap: $(sysctl -n vm.swapusage 2>/dev/null || echo '?')"
    vm_stat 2>/dev/null | head -n 8 | sed 's/^/[gate] vm_stat: /' || true
    echo "[gate] ----------------------"
}

non_ollama_server_running() {
    local pids pid ppid pcmd
    pids="$(pgrep -f '(llama-server|qwen4-server|chonky-server)' 2>/dev/null || true)"
    [ -z "$pids" ] && return 1
    for pid in $pids; do
        [ "$pid" = "$$" ] && continue
        pcmd="$(ps -o command= -p "$pid" 2>/dev/null || true)"
        case "$pcmd" in
            *ollama*|*gate.sh*|*pgrep*) continue ;;
        esac
        ppid="$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')"
        pcmd="$(ps -o command= -p "${ppid:-0}" 2>/dev/null || true)"
        case "$pcmd" in
            *ollama*) continue ;;
        esac
        return 0
    done
    return 1
}

clear_halt_if_present() {
    if [ -f "$HALT_FILE" ]; then
        echo "[gate] clearing HALT file: $HALT_FILE"
        rm -f "$HALT_FILE"
    fi
}

wait_health() {
    local max_s="$1"
    local i=0
    if [ "$DRY_RUN" = "1" ]; then
        echo "[gate] health helper check: url=$HEALTH_URL max_s=$max_s (dry-run)"
        return 0
    fi
    while [ "$i" -lt "$max_s" ]; do
        if curl -sf --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
            echo "[gate] restored server healthy (${i}s)"
            return 0
        fi
        sleep 1
        i=$((i + 1))
    done
    echo "[gate] ERROR: restored server failed health check after ${max_s}s ($HEALTH_URL)" >&2
    return 1
}

# Dry-run exercises EVERY helper function (swap, memory, pgrep check, health signature).
if [ "$DRY_RUN" = "1" ]; then
    echo "[gate] DRY RUN — exercising all helpers without stopping or executing"
    sw="$(swap_used_mb)"
    [ -n "$sw" ] || { echo "[gate] error: swap_used_mb failed" >&2; exit 3; }
    echo "[gate] swap_used_mb() = ${sw}MB (allow delta <= ${ALLOW_SWAP_MB}MB)"
    memory_summary
    if [ "${CHONK_GATE_SKIP_PGREP:-0}" = "1" ]; then
        echo "[gate] non_ollama_server_running skipped (CHONK_GATE_SKIP_PGREP=1)"
    else
        if non_ollama_server_running; then
            echo "[gate] non_ollama_server_running() = true (would stop via $LIBRARY_SH)"
        else
            echo "[gate] non_ollama_server_running() = false"
        fi
    fi
    echo "[gate] halt file path : $HALT_FILE (exists=$( [ -f "$HALT_FILE" ] && echo yes || echo no ))"
    wait_health "$WAIT_HEALTH_S"
    echo "[gate] planned cmd    : ${CMD[*]}"
    echo "[gate] dry-run OK"
    exit 0
fi

STOP_CALLED=0
MON_PID=""

stop_swap_monitor() {
    if [ -n "$MON_PID" ]; then
        kill "$MON_PID" 2>/dev/null || true
        wait "$MON_PID" 2>/dev/null || true
        MON_PID=""
    fi
}

cleanup() {
    rc=$?
    trap - EXIT INT TERM
    stop_swap_monitor
    if [ "$STOP_CALLED" = "1" ] && [ "$NO_RESTART" = "0" ]; then
        echo "[gate] settling VM for ${SETTLE_S}s before restoring co-hosted server..."
        sleep "$SETTLE_S"
        clear_halt_if_present
        echo "[gate] restoring co-hosted server: $LIBRARY_SH start"
        "$LIBRARY_SH" start || { clear_halt_if_present; "$LIBRARY_SH" start || true; }
        if ! wait_health "$WAIT_HEALTH_S"; then
            if [ -n "$HALT_FILE" ] && [ -f "$HALT_FILE" ]; then
                echo "[gate] doorman wrote HALT during settle; clearing and retrying once..."
                clear_halt_if_present
                sleep 10
                "$LIBRARY_SH" stop || true
                "$LIBRARY_SH" start || true
                wait_health "$WAIT_HEALTH_S" || {
                    echo "[gate] ERROR: co-hosted server did not become healthy after retry" >&2
                    exit 1
                }
            else
                echo "[gate] ERROR: co-hosted server did not become healthy" >&2
                exit 1
            fi
        fi
    fi
    exit "$rc"
}
trap cleanup EXIT INT TERM

swap_before="$(swap_used_mb)"
if [ -z "$swap_before" ]; then
    echo "[gate] error: could not parse swap usage" >&2
    exit 3
fi
echo "[gate] swap before: ${swap_before}MB (tolerance: ${ALLOW_SWAP_MB}MB)"

if [ -n "$LIBRARY_SH" ]; then
    echo "[gate] stopping co-hosted server: $LIBRARY_SH stop"
    STOP_CALLED=1
    "$LIBRARY_SH" stop || echo "[gate] WARNING: stop returned non-zero; checking pgrep" >&2
fi

if [ "${CHONK_GATE_SKIP_PGREP:-0}" != "1" ]; then
    waited=0
    while non_ollama_server_running; do
        if [ "$waited" -ge "$WAIT_STOP_S" ]; then
            echo "[gate] FAIL: co-hosted server still running after ${WAIT_STOP_S}s" >&2
            exit 2
        fi
        sleep 1
        waited=$((waited + 1))
    done
    echo "[gate] no competing model server processes remain."
    sleep 3
fi

memory_summary

SWAP_PEAK_FILE="$(mktemp /tmp/chonk-gate-swap.XXXXXX)"
echo "$swap_before" > "$SWAP_PEAK_FILE"
(
    peak="$swap_before"
    while true; do
        cur="$(swap_used_mb)"
        if [ -n "$cur" ]; then
            peak="$(awk -v c="$cur" -v p="$peak" 'BEGIN { print (c > p) ? c : p }')"
            echo "$peak" > "$SWAP_PEAK_FILE"
        fi
        sleep 1
    done
) &
MON_PID=$!

echo "[gate] running: ${CMD[*]}"
"${CMD[@]}"
cmd_rc=$?

stop_swap_monitor
swap_after="$(swap_used_mb)"
swap_peak="$(cat "$SWAP_PEAK_FILE" 2>/dev/null || echo "$swap_after")"
rm -f "$SWAP_PEAK_FILE"

[ -n "$swap_after" ] || { swap_after="$swap_before"; cmd_rc=3; }
swap_max="$(awk -v a="$swap_after" -v p="$swap_peak" 'BEGIN { print (p > a) ? p : a }')"
swap_delta="$(awk -v m="$swap_max" -v b="$swap_before" 'BEGIN { printf "%.2f", m - b }')"
swap_over="$(awk -v d="$swap_delta" -v lim="$ALLOW_SWAP_MB" 'BEGIN { print (d > lim) ? 1 : 0 }')"
echo "[gate] exit=$cmd_rc swap_before=${swap_before}MB swap_peak=${swap_max}MB swap_after=${swap_after}MB delta=${swap_delta}MB"

gate_rc="$cmd_rc"
if [ "$swap_over" = "1" ]; then
    echo "[gate] FAIL: swap grew by ${swap_delta}MB (allowed: ${ALLOW_SWAP_MB}MB)" >&2
    [ "$gate_rc" = "0" ] && gate_rc=1
fi
exit "$gate_rc"
