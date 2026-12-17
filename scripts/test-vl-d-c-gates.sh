#!/usr/bin/env bash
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
out=""; src=""; std=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -c) src="$2"; shift 2 ;;
    -I) shift 2 ;;
    -std=metal4*) std="$1"; shift ;;
    *) shift ;;
  esac
done
case "$src" in
  *broken*) echo "error: mock metal compile failed for $src" >&2; exit 1 ;;
esac
if [ -z "${MOCK_METAL4:-}" ]; then
  case "$src" in
    *probe40*) exit 1 ;;
  esac
  if [ -n "$std" ]; then
    echo "error: mock metal has no Metal 4 SDK" >&2
    exit 1
  fi
fi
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

min_bin="$TMP/min-bin"
mkdir -p "$min_bin"
for cmd in mkdir rm cat mv mktemp head sed awk basename dirname touch shasum cp grep; do
  p="$(command -v "$cmd" || true)"
  if [ -n "$p" ]; then
    ln -s "$p" "$min_bin/$cmd"
  fi
done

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

mkdir -p "$TMP/src4"
printf '#include <metal_tensor>\nkernel void nax() {}\n' > "$TMP/src4/qs_nax_ops.metal"
printf 'kernel void good() {}\n' > "$TMP/src4/good.metal"
out_dir="$TMP/c06f/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4/good.metal" "$TMP/src4/qs_nax_ops.metal" \
  >"$TMP/c06f.out" 2>"$TMP/c06f.err" || rc=$?
if [ "$rc" -eq 0 ] \
   && grep -q "unverified: .*qs_nax_ops.metal (Metal 4 SDK" "$TMP/c06f.err" \
   && python3 - "$out_dir/precompiled_metallibs.receipt.json" "$out_dir/precompiled_metallibs.zig" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
by = {s["name"]: s for s in r["shaders"]}
assert by["qs_nax_ops.metal"]["status"] == "unverified", by["qs_nax_ops.metal"]
assert "Metal 4" in by["qs_nax_ops.metal"]["reason"], by["qs_nax_ops.metal"]
assert by["good.metal"]["status"] == "proved", by["good.metal"]
assert r["passed"] is False and r["verdict"] == "unverified", r
zig = open(sys.argv[2]).read()
assert '"good.metal"' in zig and "qs_nax_ops.metal" not in zig, zig
PY
then
  pass "C06f absent Metal 4 SDK reports shaders unverified in stderr and receipt"
else
  fail "C06f absent Metal 4 SDK reports shaders unverified in stderr and receipt" \
       "exit=$rc err=$(cat "$TMP/c06f.err" 2>/dev/null || true)"
fi

mkdir -p "$TMP/src4b/broken" "$TMP/src4b/good"
printf '#include <metal_tensor>\nkernel void broken() {}\n' > "$TMP/src4b/broken/qs_nax_ops.metal"
printf '#include <metal_tensor>\nkernel void good4() {}\n' > "$TMP/src4b/good/qs_mlx_nax_qmm.metal"
out_dir="$TMP/c06g/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT MOCK_METAL4=1 PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src4b/broken/qs_nax_ops.metal" "$TMP/src4b/good/qs_mlx_nax_qmm.metal" \
  >"$TMP/c06g.out" 2>"$TMP/c06g.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -q 'qs_nax_ops.metal' "$TMP/c06g.err" \
   && [ ! -f "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06g broken Metal 4 shader fails precompile when SDK present"
else
  fail "C06g broken Metal 4 shader fails precompile when SDK present" \
       "exit=$rc err=$(cat "$TMP/c06g.err" 2>/dev/null || true)"
fi

out_dir="$TMP/c06h/out"
if out=$(env -u QS_REQUIRE_METAL_AOT CI=1 PATH="$min_bin" \
      /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" 2>&1); then
  code=0
else
  code=$?
fi
if [ "$code" -ne 0 ] && printf '%s' "$out" | grep -q 'INCOMPLETE'; then
  pass "C06h CI=1 fails closed without Metal toolchain"
else
  fail "C06h CI=1 fails closed without Metal toolchain" "exit=$code out=$out"
fi

out_dir="$TMP/c06i/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  /bin/bash "$PRECOMPILE" "$out_dir" "$TMP/src/good.metal" >"$TMP/c06i.out" 2>"$TMP/c06i.err" || rc=$?
if [ "$rc" -eq 0 ] && python3 - "$out_dir/precompiled_metallibs.receipt.json" "$out_dir/precompiled_metallibs.zig" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["passed"] is True and r["verdict"] == "proved", r
assert [s["name"] for s in r["shaders"]] == ["good.metal"], r
assert r["shaders"][0]["status"] == "proved", r["shaders"][0]
assert [o["mode"] for o in r["shaders"][0]["outputs"]] == ["precise"], r["shaders"][0]
assert '"good.metal"' in open(sys.argv[2]).read()
PY
then
  pass "C06i all expected shaders proved yields passed receipt"
else
  fail "C06i all expected shaders proved yields passed receipt" \
       "exit=$rc err=$(cat "$TMP/c06i.err" 2>/dev/null || true)"
fi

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
