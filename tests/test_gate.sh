#!/bin/bash
# tests/test_gate.sh — Tier 1 mock unit test for scripts/gate.sh (Chunk 3).
#
# Verifies, fully mocked (no real server touched):
#   A. `gate.sh --dry-run -- true` exits 0 and prints "dry-run OK".
#   B1. Passing command: library `stop` called, pre-created HALT file cleared,
#       library `start` called, exit 0.
#   B2. Failing command (exit 7): `stop` called, `start` STILL called via the
#       EXIT trap, exit code 7 preserved.
#
# All temp files are cleaned up on exit. Exit 0 iff every check passes.

set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
GATE="$HERE/../scripts/gate.sh"

if [ ! -x "$GATE" ]; then
    echo "[FAIL] gate.sh not found or not executable: $GATE"
    exit 1
fi

TMP="$(mktemp -d /tmp/chonk_test_gate.XXXXXX)"
trap 'rm -rf "$TMP"' EXIT

fails=0
pass() { echo "[PASS] $1"; }
fail() { echo "[FAIL] $1"; fails=$((fails + 1)); }

# ---------------------------------------------------------------------------
# Mocks: library script (logs its subcommand) + curl (healthy by definition).
# ---------------------------------------------------------------------------

LIB_LOG="$TMP/lib.log"
: > "$LIB_LOG"

cat > "$TMP/library.sh" <<'EOF'
#!/bin/bash
echo "$1" >> "$MOCK_LIB_LOG"
exit 0
EOF
chmod +x "$TMP/library.sh"

mkdir -p "$TMP/bin"
cat > "$TMP/bin/curl" <<'EOF'
#!/bin/bash
exit 0
EOF
chmod +x "$TMP/bin/curl"

run_gate_mocked() {
    # usage: run_gate_mocked <outfile> -- <cmd...>
    local out="$1"; shift
    [ "$1" = "--" ] && shift
    MOCK_LIB_LOG="$LIB_LOG" \
    CHONK_LIBRARY_SH="$TMP/library.sh" \
    CHONK_HALT_FILE="$TMP/HALT" \
    CHONK_GATE_SKIP_PGREP=1 \
    CHONK_SETTLE_S=0 \
    CHONK_WAIT_HEALTH_S=5 \
    CHONK_HEALTH_URL="http://127.0.0.1:8080/health" \
    PATH="$TMP/bin:$PATH" \
        "$GATE" -- "$@" > "$out" 2>&1
}

# ---------------------------------------------------------------------------
# Test A: dry-run
# ---------------------------------------------------------------------------

echo "[test] gate.sh --dry-run"
dry_out="$TMP/dry.out"
"$GATE" --dry-run -- true > "$dry_out" 2>&1
rc=$?
if [ "$rc" -eq 0 ] && grep -q "dry-run OK" "$dry_out"; then
    pass "dry-run exits 0 and prints 'dry-run OK'"
else
    fail "dry-run (rc=$rc): $(tail -n 3 "$dry_out")"
fi

# ---------------------------------------------------------------------------
# Test B1: passing command — stop, HALT cleared, start, exit 0
# ---------------------------------------------------------------------------

echo "[test] gate.sh passing command"
: > "$LIB_LOG"
touch "$TMP/HALT"   # pre-created HALT file must be cleared by the gate
run_gate_mocked "$TMP/b1.out" -- true
rc=$?
ok=1
[ "$rc" -eq 0 ] || { fail "B1 exit code $rc != 0"; ok=0; }
grep -q "^stop$" "$LIB_LOG" || { fail "B1: library stop not called"; ok=0; }
grep -q "^start$" "$LIB_LOG" || { fail "B1: library start not called"; ok=0; }
[ ! -f "$TMP/HALT" ] || { fail "B1: HALT file not cleared"; ok=0; }
if [ "$ok" -eq 1 ]; then
    pass "B1: stop called, HALT cleared, start called, exit 0"
fi

# ---------------------------------------------------------------------------
# Test B2: failing command (exit 7) — stop, start STILL called, exit 7 kept
# ---------------------------------------------------------------------------

echo "[test] gate.sh failing command (exit 7)"
cat > "$TMP/failcmd.sh" <<'EOF'
#!/bin/bash
exit 7
EOF
chmod +x "$TMP/failcmd.sh"
: > "$LIB_LOG"
touch "$TMP/HALT"
run_gate_mocked "$TMP/b2.out" -- "$TMP/failcmd.sh"
rc=$?
ok=1
[ "$rc" -eq 7 ] || { fail "B2 exit code $rc != 7"; ok=0; }
grep -q "^stop$" "$LIB_LOG" || { fail "B2: library stop not called"; ok=0; }
grep -q "^start$" "$LIB_LOG" || { fail "B2: library start not called via trap"; ok=0; }
[ ! -f "$TMP/HALT" ] || { fail "B2: HALT file not cleared"; ok=0; }
if [ "$ok" -eq 1 ]; then
    pass "B2: stop + trapped start called, exit 7 preserved"
fi

# ---------------------------------------------------------------------------

echo ""
if [ "$fails" -eq 0 ]; then
    echo "GATE TESTS PASSED"
    exit 0
fi
echo "GATE TESTS FAILED ($fails)"
exit 1