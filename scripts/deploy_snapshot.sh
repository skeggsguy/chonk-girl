#!/usr/bin/env bash
# deploy_snapshot.sh — Build and atomically deploy a commit-pinned release snapshot
# of chonky-girl (binaries + frozen Metal 4 shaders + MANIFEST + atomic `live` symlink).
#
# Usage:
#   ./scripts/deploy_snapshot.sh [--dest <dir>] [--skip-tests]
#
# Zero hardcoded personal paths: defaults to ./deploy inside the repo root unless
# --dest <dir> or CHONK_DEPLOY_DIR is provided.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST_ROOT="${CHONK_DEPLOY_DIR:-${REPO_ROOT}/deploy}"
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dest) DEST_ROOT="$2"; shift 2 ;;
        --skip-tests) SKIP_TESTS=1; shift ;;
        -h|--help)
            sed -n '2,10p' "$0"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

cd "$REPO_ROOT"

GIT_SHA="$(git rev-parse --short=12 HEAD 2>/dev/null || echo "nogit")"
GIT_DIRTY="$(git status --porcelain 2>/dev/null | wc -l | tr -d ' ')"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
SNAP_NAME="${STAMP}-${GIT_SHA}"
SNAP_DIR="${DEST_ROOT}/snapshots/${SNAP_NAME}"

echo "[deploy] building chonky-cli and chonky-server..."
if [[ "$SKIP_TESTS" -eq 0 ]]; then
    make test
else
    make all
fi

mkdir -p "${SNAP_DIR}/bin" "${SNAP_DIR}/shaders"
cp -f build/bin/chonky-server build/bin/chonky-cli "${SNAP_DIR}/bin/"
cp -f shaders/chonk_ops.metal shaders/chonk_vision.metal "${SNAP_DIR}/shaders/"

cat > "${SNAP_DIR}/MANIFEST" <<EOF
engine=chonk-girl
git_commit=$(git rev-parse HEAD 2>/dev/null || echo "unknown")
git_short=${GIT_SHA}
git_dirty_files=${GIT_DIRTY}
built_utc=${STAMP}
host_arch=$(uname -m)
os_version=$(sw_vers -productVersion 2>/dev/null || uname -r)
chonky_server_sha256=$(shasum -a 256 "${SNAP_DIR}/bin/chonky-server" | awk '{print $1}')
chonky_cli_sha256=$(shasum -a 256 "${SNAP_DIR}/bin/chonky-cli" | awk '{print $1}')
ops_shader_sha256=$(shasum -a 256 "${SNAP_DIR}/shaders/chonk_ops.metal" | awk '{print $1}')
vision_shader_sha256=$(shasum -a 256 "${SNAP_DIR}/shaders/chonk_vision.metal" | awk '{print $1}')
EOF

# Atomic symlink flip via rename(2) (works identically on macOS BSD and Linux;
# plain BSD `mv -f` follows a symlink-to-dir target and moves inside it!).
mkdir -p "${DEST_ROOT}"
TMP_LINK="${DEST_ROOT}/.live.tmp.$$"
ln -s "snapshots/${SNAP_NAME}" "${TMP_LINK}"
python3 -c 'import os, sys; os.replace(sys.argv[1], sys.argv[2])' "${TMP_LINK}" "${DEST_ROOT}/live"

echo "[deploy] snapshot deployed: ${SNAP_DIR}"
echo "[deploy] live -> $(readlink "${DEST_ROOT}/live")"
cat "${SNAP_DIR}/MANIFEST"
