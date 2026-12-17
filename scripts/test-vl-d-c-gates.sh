#!/usr/bin/env bash
# VL-D #248 fail-closed regression tests (C06 metallib precompile, C18 RTX 3090 client mode).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PRECOMPILE="$ROOT/scripts/precompile_metallibs.sh"
RTX="$ROOT/scripts/test-rtx-3090.sh"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/vl-d-c-gates.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

# --- Mocks for C06 -----------------------------------------------------------
mock_tools="$TMP/mock-tools"
mkdir -p "$mock_tools"

cat > "$mock_tools/xcrun" <<'EOF'
#!/bin/sh
if [ "$1" = "-sdk" ] && [ "$2" = "macosx" ] && [ "$3" = "--find" ]; then
  case "$4" in
    metal) printf '%s\n' "$MOCK_TOOLS/metal" ;;
    metallib) printf '%s\n' "$MOCK_TOOLS/metallib" ;;
    *) exit 1 ;;
  esac
  exit 0
fi
exit 1
EOF

cat > "$mock_tools/metal" <<'EOF'
#!/bin/sh
out=""; src=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -c) src="$2"; shift 2 ;;
    -I) shift 2 ;;
    *) shift ;;
  esac
done
case "$src" in
  *broken*) echo "error: mock metal compile failed for $src" >&2; exit 1 ;;
  *probe40*) exit 1 ;;
esac
[ -n "$out" ] || exit 1
printf 'air\n' > "$out"
exit 0
EOF

cat > "$mock_tools/metallib" <<'EOF'
#!/bin/sh
out=""; in=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -*) shift ;;
    *) in="$1"; shift ;;
  esac
done
if [ -z "$in" ] || [ ! -s "$in" ]; then
  echo "metallib: missing or empty input" >&2
  exit 1
fi
/bin/cp "$in" "$out"
exit 0
EOF
chmod 755 "$mock_tools/xcrun" "$mock_tools/metal" "$mock_tools/metallib"

mkdir -p "$TMP/src"
printf 'kernel void good() {}\n' > "$TMP/src/good.metal"
printf 'kernel void broken() { this does not compile }\n' > "$TMP/src/broken.metal"

# Minimal PATH with no xcrun (used to simulate a machine without the Metal toolchain).
min_bin="$TMP/min-bin"
mkdir -p "$min_bin"
for cmd in mkdir rm cat mv mktemp head sed awk basename dirname touch shasum cp; do
  p="$(command -v "$cmd" || true)"
  if [ -n "$p" ]; then
    ln -s "$p" "$min_bin/$cmd"
  fi
done

# C06a: a broken shader fails the AOT precompile instead of being omitted.
out_dir="$TMP/c06a/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" "$TMP/src/broken.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'broken.metal' \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06a broken shader fails precompile"
else
  fail "C06a broken shader fails precompile" "exit=$code stderr/stdout=$out"
fi

# C06b: missing toolchain under CI=true fails closed.
out_dir="$TMP/c06b-ci/out"
if out=$(env -u QS_REQUIRE_METAL_AOT CI=true PATH="$min_bin" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE' \
   && printf '%s' "$out" | grep -q 'unverified'; then
  pass "C06b missing toolchain fails closed under CI=true"
else
  fail "C06b missing toolchain fails closed under CI=true" "exit=$code out=$out"
fi

# C06c: missing toolchain under QS_REQUIRE_METAL_AOT=1 fails closed (even outside CI).
out_dir="$TMP/c06c-require/out"
if out=$(env -u CI QS_REQUIRE_METAL_AOT=1 PATH="$min_bin" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE' \
   && printf '%s' "$out" | grep -q 'unverified'; then
  pass "C06c missing toolchain fails closed under QS_REQUIRE_METAL_AOT=1"
else
  fail "C06c missing toolchain fails closed under QS_REQUIRE_METAL_AOT=1" "exit=$code out=$out"
fi

# C06d: local non-CI headless build writes stub but prints INCOMPLETE to stderr.
out_dir="$TMP/c06d-local/out"
stdout_f="$TMP/c06d-local/stdout"
stderr_f="$TMP/c06d-local/stderr"
mkdir -p "$TMP/c06d-local"
if env -u CI -u QS_REQUIRE_METAL_AOT PATH="$min_bin" \
   /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" >"$stdout_f" 2>"$stderr_f"; then
  code=0
else
  code=$?
fi
if [ "$code" -eq 0 ] && grep -q 'INCOMPLETE' "$stderr_f" && grep -q 'unverified' "$stderr_f" \
   && grep -q 'entries: \[\]const Entry = &.{}' "$out_dir/precompiled_metallibs.zig"; then
  pass "C06d local missing toolchain writes stub with INCOMPLETE on stderr"
else
  fail "C06d local missing toolchain writes stub with INCOMPLETE on stderr" \
       "exit=$code stderr=$(cat "$stderr_f" 2>/dev/null || true)"
fi

# C06e: a missing input shader path fails closed instead of being skipped.
out_dir="$TMP/c06e/out"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" "$TMP/src/missing.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'missing.metal' \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06e missing shader input fails precompile"
else
  fail "C06e missing shader input fails precompile" "exit=$code out=$out"
fi

# --- Mocks for C18 -----------------------------------------------------------
c18_tools="$TMP/c18-tools"
mkdir -p "$c18_tools"

cat > "$c18_tools/nvidia-smi" <<'EOF'
#!/bin/sh
echo 'NVIDIA GeForce RTX 3090, 8.6'
EOF

cat > "$c18_tools/qpk" <<'EOF'
#!/bin/sh
echo 'threads=32'
for entry in qs_rms_norm_f32 qs_rms_norm_bf16; do
  echo "$entry width=31 threads=32"
  echo "$entry width=129 threads=64"
  echo "$entry width=513 threads=128"
  echo "$entry width=2049 threads=256"
done
EOF

cat > "$c18_tools/zig" <<'EOF'
#!/bin/sh
[ -n "${MOCK_LOG:-}" ] && echo "zig $*" >> "$MOCK_LOG"
emit=""
for arg in "$@"; do
  case "$arg" in
    -femit-bin=*) emit="${arg#-femit-bin=}" ;;
  esac
done
if [ -n "$emit" ]; then
  cat > "$emit" <<'SCRIPT'
#!/bin/sh
echo 'threads=256'
echo 'qs_rms_norm_f32 width=129 threads=256'
echo 'qs_rms_norm_bf16 width=129 threads=256'
SCRIPT
  chmod +x "$emit"
fi
exit 0
EOF
chmod 755 "$c18_tools/nvidia-smi" "$c18_tools/qpk" "$c18_tools/zig"

# C18a: MLX_C_HEADERS unset fails closed before any GPU build, with INCOMPLETE/unverified.
log_a="$TMP/c18a.log"
if out=$(env -u MLX_C_HEADERS -u CI -u QS_REQUIRE_METAL_AOT PATH="$c18_tools:/usr/bin:/bin" \
      NVIDIA_SMI="$c18_tools/nvidia-smi" QPK="$c18_tools/qpk" MOCK_LOG="$log_a" \
      /bin/bash "$RTX" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE' \
   && printf '%s' "$out" | grep -q 'unverified' && [ ! -f "$log_a" ]; then
  pass "C18a unset MLX_C_HEADERS fails closed with INCOMPLETE"
else
  fail "C18a unset MLX_C_HEADERS fails closed with INCOMPLETE" "exit=$code out=$out"
fi

# C18b: MLX_C_HEADERS pointing to a nonexistent directory fails closed before any GPU build.
log_b="$TMP/c18b.log"
if out=$(env -u CI -u QS_REQUIRE_METAL_AOT MLX_C_HEADERS="$TMP/no-such-mlx-c" PATH="$c18_tools:/usr/bin:/bin" \
      NVIDIA_SMI="$c18_tools/nvidia-smi" QPK="$c18_tools/qpk" MOCK_LOG="$log_b" \
      /bin/bash "$RTX" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE' \
   && printf '%s' "$out" | grep -q 'unverified' && [ ! -f "$log_b" ]; then
  pass "C18b missing MLX_C_HEADERS directory fails closed with INCOMPLETE"
else
  fail "C18b missing MLX_C_HEADERS directory fails closed with INCOMPLETE" "exit=$code out=$out"
fi

echo "VL-D C gates: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
