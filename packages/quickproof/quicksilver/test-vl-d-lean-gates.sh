#!/usr/bin/env bash
# Regression tests for VL-D Lean gate rows L03, L06, L07, L10 (Issue #248).
# Every assertion fails on the pre-fix code (by exit code) and passes on the fail-closed fix.
set -euo pipefail

DIR="$(cd -P "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

if [ -z "${MLX_SRC:-}" ] || [ ! -d "${MLX_SRC:-}" ]; then
    echo "INCOMPLETE: MLX_SRC must point to the pinned Stock MLX 0.33.0 checkout to run L07 real-scenario tests" >&2
    exit 1
fi

tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

# --- L07: real scenario where all 28 pinned files match, but commit/working tree diverges ---
python3 - "$tmp" "$MLX_SRC" <<'PY'
import pathlib, shutil, subprocess, sys

tmp_root = pathlib.Path(sys.argv[1])
mlx_src = pathlib.Path(sys.argv[2])

pos = subprocess.run(
    [sys.executable, "verify_mlx_pin.py", "--mlx-root", str(mlx_src)],
    capture_output=True,
    text=True,
)
assert pos.returncode == 0, f"L07 positive pin check failed: {pos.stdout} {pos.stderr}"
assert "PIN CHECK exit 0 (not a verdict):" in pos.stdout, pos.stdout

# Real L07 scenario: keep all 28 pinned files byte-identical, commit an unpinned header.
# On origin/main this exits 0 (WARNING + PIN CHECK PASSED); here it must exit 1 (UNVERIFIED).
unpinned = tmp_root / "unpinned_mlx"
shutil.copytree(mlx_src, unpinned, symlinks=True)
extra_hdr = unpinned / "mlx/backend/metal/kernels/unpinned_extra_l07.h"
extra_hdr.write_text("// unpinned header change\n", encoding="utf-8")
subprocess.run(["git", "-C", str(unpinned), "add", "-f", str(extra_hdr)], check=True)
subprocess.run(
    [
        "git", "-C", str(unpinned),
        "-c", "user.name=test", "-c", "user.email=none", "-c", "commit.gpgsign=false",
        "commit", "-q", "-m", "modify unpinned header",
    ],
    check=True,
)
rc = subprocess.run(
    [sys.executable, "verify_mlx_pin.py", "--mlx-root", str(unpinned)],
    capture_output=True,
    text=True,
)
assert rc.returncode == 1, f"L07 unpinned commit expected exit 1, got {rc.returncode}: {rc.stdout} {rc.stderr}"
assert "UNVERIFIED:" in rc.stderr and "is not one of the pinned commits" in rc.stderr, rc.stderr

# Untracked file inside an otherwise pinned checkout must also fail closed.
untracked = tmp_root / "untracked_mlx"
shutil.copytree(mlx_src, untracked, symlinks=True)
(untracked / "mlx/backend/metal/kernels/untracked_l07.h").write_text("// untracked\n", encoding="utf-8")
rc = subprocess.run(
    [sys.executable, "verify_mlx_pin.py", "--mlx-root", str(untracked)],
    capture_output=True,
    text=True,
)
assert rc.returncode == 1, f"L07 untracked file expected exit 1, got {rc.returncode}: {rc.stdout} {rc.stderr}"
assert "UNVERIFIED:" in rc.stderr and "uncommitted modifications" in rc.stderr, rc.stderr

# Non-git directory with identical 28 pinned files must also fail closed.
non_git = tmp_root / "non_git_mlx"
shutil.copytree(mlx_src, non_git, symlinks=True, ignore=shutil.ignore_patterns(".git"))
rc = subprocess.run(
    [sys.executable, "verify_mlx_pin.py", "--mlx-root", str(non_git)],
    capture_output=True,
    text=True,
)
assert rc.returncode == 1, f"L07 non-git expected exit 1, got {rc.returncode}: {rc.stdout} {rc.stderr}"
assert "UNVERIFIED:" in rc.stderr, rc.stderr
print("L07 PASS: verify_mlx_pin.py fails closed on unpinned commit, untracked file, and non-git dir (identical 28 pins)")
PY

# --- L03: Audit.lean must require stock_rms_order whenever QP_INPUT is set and reject unset QP_INPUT ---
LAKE_BIN="$(command -v lake 2>/dev/null || true)"
if [ -z "$LAKE_BIN" ] && [ -x "$HOME/.elan/bin/lake" ]; then
    LAKE_BIN="$HOME/.elan/bin/lake"
fi
if [ -n "$LAKE_BIN" ]; then
    "$LAKE_BIN" build >/dev/null
    rc=0
    env -u MLX_SRC QP_INPUT="$tmp" "$LAKE_BIN" env lean Audit.lean >"$tmp/l03.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ] || ! grep -q "missing theorem QuicksilverProofs.MathOrder.stock_rms_order" "$tmp/l03.out"; then
        cat "$tmp/l03.out" >&2
        echo "L03 FAIL: Audit.lean accepted QP_INPUT without stock_rms_order when MLX_SRC unset" >&2
        exit 1
    fi
    rc=0
    env -u MLX_SRC -u QP_INPUT "$LAKE_BIN" env lean Audit.lean >"$tmp/l03b.out" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ] || ! grep -q "INCOMPLETE: QP_INPUT unset" "$tmp/l03b.out"; then
        cat "$tmp/l03b.out" >&2
        echo "L03b FAIL: Audit.lean accepted unset QP_INPUT instead of failing closed" >&2
        exit 1
    fi
    echo "L03 PASS: Audit.lean fails closed when QP_INPUT is unset or lacks stock_rms_order"
else
    echo "INCOMPLETE: lake not found — L03 live Lean check unverified" >&2
    exit 1
fi

# --- L06: verify.sh must fail closed with INCOMPLETE when MLX_SRC or QP_INPUT is unset ---
rc=0
env -u MLX_SRC bash "$DIR/verify.sh" >"$tmp/l06.out" 2>"$tmp/l06.err" || rc=$?
if [ "$rc" -eq 0 ] || ! grep -q "INCOMPLETE:" "$tmp/l06.err"; then
    cat "$tmp/l06.out" "$tmp/l06.err" >&2
    echo "L06 FAIL: verify.sh did not fail closed with INCOMPLETE when MLX_SRC unset" >&2
    exit 1
fi
rc=0
env -u QP_INPUT MLX_SRC="$MLX_SRC" bash "$DIR/verify.sh" >"$tmp/l06b.out" 2>"$tmp/l06b.err" || rc=$?
if [ "$rc" -eq 0 ] || ! grep -q "INCOMPLETE: QP_INPUT" "$tmp/l06b.err"; then
    cat "$tmp/l06b.out" "$tmp/l06b.err" >&2
    echo "L06b FAIL: verify.sh did not fail closed with INCOMPLETE when QP_INPUT unset" >&2
    exit 1
fi
if grep -Eq 'AUDIT PASSED|ALL LEAN 4 CHECKS PASSED' "$DIR/verify.sh" \
   || grep -q 'PIN CHECK PASSED' "$DIR/verify_mlx_pin.py" \
   || grep -q 'extraction passed' "$DIR/extract.sh"; then
    echo "L06c FAIL: legacy PASSED/passed verdict strings still present in verify.sh, verify_mlx_pin.py, or extract.sh" >&2
    exit 1
fi
echo "L06 PASS: verify.sh fails closed when MLX_SRC or QP_INPUT is unset and omits legacy PASSED strings"

# --- L10: extract.sh --test must fail closed when MLX_SRC is unset (exit 1 here vs exit 0 on main) ---
stub="$tmp/l10_stub"
mkdir -p "$stub/QuicksilverProofs" "$stub/ast" "$stub/targets" "$stub/bin" "$stub/ziglean" "$stub/metalean"
cp "$DIR/extract.sh" "$stub/extract.sh"
printf 'def a := 1\n' > "$stub/QuicksilverProofs/GeneratedAlias.lean"
printf 'def m := 1\n-- Audited source spans SHA-256 00\nend QuicksilverProofs.MathOrder\n' > "$stub/QuicksilverProofs/GeneratedMathOrder.lean"
printf 'def m := 1\n' > "$stub/ast/prelude.lean.in"
printf '' > "$stub/QuicksilverProofs/GuardContract.lean"
printf '' > "$stub/QuicksilverProofs/MathOrder.lean"
printf '' > "$stub/targets/mutations.txt"
printf '#!/bin/sh\nexit 0\n' > "$stub/targets/negative-tests.sh"
printf '#!/bin/sh\necho "{}"\n' > "$stub/metalean/dump.sh"
printf 'ZIGLEAN="%s/ziglean"\nMETALEAN="%s/metalean"\n' "$stub" "$stub" > "$stub/dependencies.sh"
cat > "$stub/bin/zig" <<'SH'
#!/bin/sh
out=""
for a in "$@"; do case "$a" in -femit-bin=*) out="${a#-femit-bin=}" ;; esac; done
cat > "$out" <<'EXE'
#!/bin/sh
dir="$2"
printf 'def a := 1\n' > "$dir/GeneratedAlias.lean"
: > "$dir/Host.lean"; : > "$dir/Metal.lean"; : > "$dir/Host.tsv"; : > "$dir/Metal.tsv"
: > "$dir/Host.spans"; : > "$dir/Metal.spans"
EXE
chmod 755 "$out"
SH
cat > "$stub/bin/shasum" <<'SH'
#!/bin/sh
echo "00  -"
SH
cat > "$stub/bin/lake" <<'SH'
#!/bin/sh
exit 0
SH
chmod 755 "$stub/targets/negative-tests.sh" "$stub/metalean/dump.sh" "$stub/bin/zig" "$stub/bin/shasum" "$stub/bin/lake"
rc=0
env -u MLX_SRC PATH="$stub/bin:$PATH" LAKE_BIN="$stub/bin/lake" bash "$stub/extract.sh" --test >"$tmp/l10.out" 2>"$tmp/l10.err" || rc=$?
if [ "$rc" -eq 0 ] || ! grep -q "INCOMPLETE: MLX_SRC" "$tmp/l10.err"; then
    cat "$tmp/l10.out" "$tmp/l10.err" >&2
    echo "L10 FAIL: extract.sh --test did not fail closed with INCOMPLETE when MLX_SRC unset" >&2
    exit 1
fi
echo "L10 PASS: extract.sh --test fails closed with INCOMPLETE when MLX_SRC is unset"

echo "ALL VL-D LEAN GATE TESTS (L03, L06, L07, L10) PASSED"
