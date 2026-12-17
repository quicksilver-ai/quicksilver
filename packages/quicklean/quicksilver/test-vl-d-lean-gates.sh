#!/usr/bin/env bash
# Regression tests for VL-D Lean gate rows L03, L06, L07, L10 (Issue #248).
# Every assertion fails on the pre-fix code and passes on the fail-closed fix.
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# --- L07: verify_mlx_pin.py must reject non-git dirs and wrong git commits ---
python3 - "$tmp" <<'PY'
import pathlib, subprocess, sys

tmp_root = pathlib.Path(sys.argv[1])

non_git = tmp_root / "non_git_mlx"
non_git.mkdir()
rc = subprocess.run(
    [sys.executable, "verify_mlx_pin.py", "--mlx-root", str(non_git)],
    capture_output=True,
    text=True,
)
assert rc.returncode == 1, f"L07 non-git expected exit 1, got {rc.returncode}"
assert "UNVERIFIED:" in rc.stderr, f"L07 non-git missing UNVERIFIED diagnostic: {rc.stderr!r}"

wrong_git = tmp_root / "wrong_git_mlx"
wrong_git.mkdir()
subprocess.run(["git", "-C", str(wrong_git), "init", "-q"], check=True)
(wrong_git / "README").write_text("unpinned\n", encoding="utf-8")
subprocess.run(["git", "-C", str(wrong_git), "add", "README"], check=True)
subprocess.run(
    ["git", "-C", str(wrong_git), "-c", "user.name=test", "-c", "user.email=none", "commit", "-q", "-m", "init"],
    check=True,
)
rc = subprocess.run(
    [sys.executable, "verify_mlx_pin.py", "--mlx-root", str(wrong_git)],
    capture_output=True,
    text=True,
)
assert rc.returncode == 1, f"L07 wrong-commit expected exit 1, got {rc.returncode}"
assert "UNVERIFIED:" in rc.stderr and "is not one of the pinned commits" in rc.stderr, rc.stderr
print("L07 PASS: verify_mlx_pin.py fails closed on non-git and unpinned commit")
PY

# --- L03: Audit.lean must require stock_rms_order whenever QL_INPUT is set (even without MLX_SRC) ---
LAKE_BIN="$(command -v lake 2>/dev/null || true)"
if [ -z "$LAKE_BIN" ] && [ -x "$HOME/.elan/bin/lake" ]; then
    LAKE_BIN="$HOME/.elan/bin/lake"
fi
if [ -n "$LAKE_BIN" ]; then
    "$LAKE_BIN" build >/dev/null
    rc=0
    env -u MLX_SRC QL_INPUT="$tmp" "$LAKE_BIN" env lean Audit.lean >"$tmp/l03.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ] || ! grep -q "missing theorem QuicksilverProofs.MathOrder.stock_rms_order" "$tmp/l03.out"; then
        cat "$tmp/l03.out" >&2
        echo "L03 FAIL: Audit.lean accepted QL_INPUT without stock_rms_order when MLX_SRC unset" >&2
        exit 1
    fi
    rc=0
    env -u MLX_SRC -u QL_INPUT "$LAKE_BIN" env lean Audit.lean >"$tmp/l03b.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ] || ! grep -q "INCOMPLETE: QL_INPUT unset" "$tmp/l03b.out"; then
        cat "$tmp/l03b.out" >&2
        echo "L03b FAIL: Audit.lean accepted unset QL_INPUT instead of failing closed" >&2
        exit 1
    fi
    echo "L03 PASS: Audit.lean fails closed when QL_INPUT is unset or lacks stock_rms_order"
else
    echo "INCOMPLETE: lake not found — L03 live Lean check unverified" >&2
    exit 1
fi

# --- L06: verify.sh must fail closed with INCOMPLETE when MLX_SRC is unset ---
rc=0
env -u MLX_SRC bash "$DIR/verify.sh" >"$tmp/l06.out" 2>"$tmp/l06.err" || rc=$?
if [ "$rc" -eq 0 ] || ! grep -q "INCOMPLETE:" "$tmp/l06.err" || grep -q "ALL LEAN 4 CHECKS PASSED" "$tmp/l06.out"; then
    cat "$tmp/l06.out" "$tmp/l06.err" >&2
    echo "L06 FAIL: verify.sh did not fail closed with INCOMPLETE when MLX_SRC unset" >&2
    exit 1
fi
mkdir -p "$tmp/fake_mlx"
rc=0
env -u QL_INPUT MLX_SRC="$tmp/fake_mlx" bash "$DIR/verify.sh" >"$tmp/l06b.out" 2>"$tmp/l06b.err" || rc=$?
if [ "$rc" -eq 0 ] || ! grep -q "INCOMPLETE: QL_INPUT" "$tmp/l06b.err"; then
    cat "$tmp/l06b.out" "$tmp/l06b.err" >&2
    echo "L06b FAIL: verify.sh did not fail closed with INCOMPLETE when QL_INPUT unset" >&2
    exit 1
fi
if grep -Eq 'AUDIT PASSED|ALL LEAN 4 CHECKS PASSED' "$DIR/verify.sh" \
   || grep -q 'PIN CHECK PASSED' "$DIR/verify_mlx_pin.py"; then
    echo "L06c FAIL: legacy PASSED verdict strings still present in verify.sh or verify_mlx_pin.py" >&2
    exit 1
fi
echo "L06 PASS: verify.sh fails closed with INCOMPLETE when MLX_SRC or QL_INPUT is unset and omits PASSED strings"

# --- L10: extract.sh --test must fail closed with INCOMPLETE when MLX_SRC is unset ---
rc=0
env -u MLX_SRC bash "$DIR/extract.sh" --test >"$tmp/l10.out" 2>"$tmp/l10.err" || rc=$?
if [ "$rc" -eq 0 ] || ! grep -q "INCOMPLETE: MLX_SRC" "$tmp/l10.err"; then
    cat "$tmp/l10.out" "$tmp/l10.err" >&2
    echo "L10 FAIL: extract.sh --test did not fail closed with INCOMPLETE when MLX_SRC unset" >&2
    exit 1
fi
echo "L10 PASS: extract.sh --test fails closed with INCOMPLETE when MLX_SRC is unset"

echo "ALL VL-D LEAN GATE TESTS (L03, L06, L07, L10) PASSED"
