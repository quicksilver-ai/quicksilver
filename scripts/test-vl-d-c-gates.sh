#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Regression gates for the host AOT Metal precompiler (`scripts/qs_aot.zig`) and
# pinned Metal toolchain verification (`scripts/ci/fetch-pinned.sh`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

FETCH_PINNED="$ROOT/scripts/ci/fetch-pinned.sh"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/vl-d-c-gates.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

# Build host qs-aot binary once (no Metal toolchain invoked during build of qs-aot itself).
(cd "$ROOT" && zig build qs-aot-build -Dprecompile-metal=false)
QS_AOT="$ROOT/zig-out/bin/qs-aot"
if [ ! -x "$QS_AOT" ]; then
  echo "FAIL build: $QS_AOT missing" >&2
  exit 1
fi

mock_tools="$TMP/mock-tools"
mkdir -p "$mock_tools"

cat > "$mock_tools/xcrun" <<'EOF'
#!/bin/sh
if [ "$1" = "-sdk" ] && [ "$2" = "macosx" ] && { [ "$3" = "--find" ] || [ "$3" = "-f" ]; }; then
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
if [ "$1" = "--version" ]; then
  v="${MOCK_METAL_VER:-32023.921}"
  p="${MOCK_METAL_PATCH:-6}"
  echo "Apple metal version ${v} (metalfe-${v}.${p})"
  exit 0
fi
if [ -n "${MOCK_ARGV_LOG:-}" ]; then
  printf '%s\n' "$*" >> "$MOCK_ARGV_LOG"
fi
out=""; src=""; std=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    -o) out="$2"; shift 2 ;;
    -c) src="$2"; shift 2 ;;
    -std=metal4*) std="$1"; shift ;;
    *) shift ;;
  esac
done
if grep -q 'this does not compile' "$src" 2>/dev/null; then
  echo "error: mock metal compile failed for $src" >&2
  exit 1
fi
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
printf 'MTLBmockair\n' > "$out"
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
[ -n "$in" ] && [ -s "$in" ] || exit 1
/bin/cp "$in" "$out"
exit 0
EOF

for sib in metal-readobj metal-nm metal-objcopy; do
  cat > "$mock_tools/$sib" <<EOF
#!/bin/sh
if [ "\$1" = "--version" ]; then
  override=""
  case "$sib" in
    metal-readobj) override="\${MOCK_READOBJ_VER:-}" ;;
    metal-nm) override="\${MOCK_NM_VER:-}" ;;
    metal-objcopy) override="\${MOCK_OBJCOPY_VER:-}" ;;
  esac
  if [ -n "\$override" ]; then
    echo "Apple LLVM version \$override"
  else
    echo "Apple LLVM version \${MOCK_METAL_VER:-32023.921}.\${MOCK_METAL_PATCH:-6}"
  fi
  exit 0
fi
exit 0
EOF
  chmod 755 "$mock_tools/$sib"
done
chmod 755 "$mock_tools/xcrun" "$mock_tools/metal" "$mock_tools/metallib"

mkdir -p "$TMP/src"
printf 'kernel void good() {}\n' > "$TMP/src/good.metal"
printf 'kernel void broken() { this does not compile }\n' > "$TMP/src/broken.metal"

# C06a: Broken shader fails closed with zero partial precompiled_metallibs.zig left behind.
out_dir="$TMP/c06a/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  "$QS_AOT" "$out_dir" "$FETCH_PINNED" \
  --test-unit "good.metal:precise:metal3.2:$TMP/src/good.metal" \
  --test-unit "broken.metal:precise:metal3.2:$TMP/src/broken.metal" \
  >"$TMP/c06a.out" 2>"$TMP/c06a.err" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$out_dir/precompiled_metallibs.zig" ] && [ ! -e "$out_dir/.qs_aot_tmp" ]; then
  pass "C06a broken shader fails closed with no partial output or temp dir"
else
  fail "C06a broken shader fails closed" "rc=$rc zig=$(test -e "$out_dir/precompiled_metallibs.zig" && echo exists || echo gone) tmp=$(test -e "$out_dir/.qs_aot_tmp" && echo exists || echo gone)"
fi

# B-T5 / X03: Missing Metal toolchain fails closed everywhere (no silent empty stub).
empty_bin="$TMP/empty-bin"
mkdir -p "$empty_bin"
cat > "$empty_bin/xcrun" <<'EOF'
#!/bin/sh
exit 1
EOF
chmod 755 "$empty_bin/xcrun"
out_dir="$TMP/c06b/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$empty_bin:/usr/bin:/bin" \
  "$QS_AOT" "$out_dir" "$FETCH_PINNED" \
  --test-unit "good.metal:precise:metal3.2:$TMP/src/good.metal" \
  >"$TMP/c06b.out" 2>"$TMP/c06b.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq -- "-Dprecompile-metal=false" "$TMP/c06b.err" \
   && [ ! -e "$out_dir/precompiled_metallibs.zig" ]; then
  pass "B-T5/X03 missing Metal toolchain fails closed (no silent stub)"
else
  fail "B-T5/X03 missing Metal toolchain fails closed" "rc=$rc err=$(cat "$TMP/c06b.err" 2>/dev/null)"
fi

# C06f: Declared metal4.0 unit without Metal 4 SDK fails closed (no silent Metal 3.2 fallback).
out_dir="$TMP/c06f/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT -u MOCK_METAL4 PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" \
  "$QS_AOT" "$out_dir" "$FETCH_PINNED" \
  --test-unit "nax.metal:precise:metal4.0:$TMP/src/good.metal" \
  >"$TMP/c06f.out" 2>"$TMP/c06f.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "refusing silent Metal 3.2 fallback" "$TMP/c06f.err" \
   && [ ! -e "$out_dir/precompiled_metallibs.zig" ]; then
  pass "C06f declared metal4.0 without Metal 4 SDK fails closed"
else
  fail "C06f declared metal4.0 without Metal 4 SDK fails closed" "rc=$rc err=$(cat "$TMP/c06f.err" 2>/dev/null)"
fi

# B-T8: compileOptions passes exact JIT-matching macros & flags for precise, mlx_safe, fast.
out_dir="$TMP/c06m/out"
argv_log="$TMP/c06m.argv"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL4=1 MOCK_ARGV_LOG="$argv_log" \
  "$QS_AOT" "$out_dir" "$FETCH_PINNED" \
  --test-unit "u_prec.metal:precise:metal3.2:$TMP/src/good.metal" \
  --test-unit "u_mlx.metal:mlx_safe:metal3.2:$TMP/src/good.metal" \
  --test-unit "u_fast.metal:fast:metal4.0:$TMP/src/good.metal" \
  >"$TMP/c06m.out" 2>"$TMP/c06m.err" || rc=$?
if [ "$rc" -eq 0 ] \
   && [ -s "$out_dir/precompiled_metallibs.zig" ] \
   && grep -Fq -- "-std=metal3.2 -O2 -fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -c" "$argv_log" \
   && grep -Fq -- "-std=metal3.2 -O2 -fmetal-math-mode=safe -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1 -c" "$argv_log" \
   && grep -Fq -- "-std=metal4.0 -O2 -fmetal-math-mode=fast -DQS_FAST_MATH=1 -c" "$argv_log"; then
  pass "B-T8 qs-aot passes exact compileOptions flags and JIT-matching macros"
else
  fail "B-T8 compileOptions flags/macros" "rc=$rc argv=$(cat "$argv_log" 2>/dev/null) err=$(cat "$TMP/c06m.err" 2>/dev/null)"
fi

# C06ak1..4: Pinned Metal toolchain security checks fail closed through qs-aot + fetch-pinned.sh.
unadm_out="$TMP/c06ak1/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.1" \
  "$QS_AOT" "$unadm_out" "$FETCH_PINNED" --test-unit "good.metal:precise:metal3.2:$TMP/src/good.metal" \
  >"$TMP/c06ak1.out" 2>"$TMP/c06ak1.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "not in admitted pins.tsv list" "$TMP/c06ak1.err" \
   && grep -Fq -- "-Dprecompile-metal=false" "$TMP/c06ak1.err" \
   && [ ! -e "$unadm_out/precompiled_metallibs.zig" ]; then
  pass "C06ak1 unadmitted Metal compiler version (32023.1) fails closed and names opt-out"
else
  fail "C06ak1 unadmitted Metal compiler version" "rc=$rc err=$(cat "$TMP/c06ak1.err" 2>/dev/null)"
fi

mixed_out="$TMP/c06ak2/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.921" MOCK_NM_VER="32023.922.4" \
  "$QS_AOT" "$mixed_out" "$FETCH_PINNED" --test-unit "good.metal:precise:metal3.2:$TMP/src/good.metal" \
  >"$TMP/c06ak2.out" 2>"$TMP/c06ak2.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "does not match metal version" "$TMP/c06ak2.err" && [ ! -e "$mixed_out/precompiled_metallibs.zig" ]; then
  pass "C06ak2 mixed Metal sibling version fails closed"
else
  fail "C06ak2 mixed Metal sibling version" "rc=$rc err=$(cat "$TMP/c06ak2.err" 2>/dev/null)"
fi

miss_sib_tools="$TMP/miss-sib-tools"
mkdir -p "$miss_sib_tools"
cp "$mock_tools/xcrun" "$mock_tools/metal" "$mock_tools/metallib" "$mock_tools/metal-nm" "$mock_tools/metal-objcopy" "$miss_sib_tools/"
miss_out="$TMP/c06ak3/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$miss_sib_tools:/usr/bin:/bin" MOCK_TOOLS="$miss_sib_tools" \
  "$QS_AOT" "$miss_out" "$FETCH_PINNED" --test-unit "good.metal:precise:metal3.2:$TMP/src/good.metal" \
  >"$TMP/c06ak3.out" 2>"$TMP/c06ak3.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "missing required sibling metal-readobj" "$TMP/c06ak3.err" && [ ! -e "$miss_out/precompiled_metallibs.zig" ]; then
  pass "C06ak3 missing required Metal sibling fails closed"
else
  fail "C06ak3 missing required Metal sibling" "rc=$rc err=$(cat "$TMP/c06ak3.err" 2>/dev/null)"
fi

patch_out="$TMP/c06ak4/out"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL_VER="32023.921" MOCK_METAL_PATCH="6" \
  MOCK_READOBJ_VER="32023.921.7" MOCK_NM_VER="32023.921.7" MOCK_OBJCOPY_VER="32023.921.7" \
  "$QS_AOT" "$patch_out" "$FETCH_PINNED" --test-unit "good.metal:precise:metal3.2:$TMP/src/good.metal" \
  >"$TMP/c06ak4.out" 2>"$TMP/c06ak4.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "metalfe version '32023.921.6' differs from sibling LLVM version '32023.921.7'" "$TMP/c06ak4.err" \
   && [ ! -e "$patch_out/precompiled_metallibs.zig" ]; then
  pass "C06ak4 metalfe vs sibling patch mismatch fails closed"
else
  fail "C06ak4 metalfe vs sibling patch mismatch" "rc=$rc err=$(cat "$TMP/c06ak4.err" 2>/dev/null)"
fi

# C06aa: Toolchain identity stamp changes on compiler version or probe outcome under the SAME DEVELOPER_DIR,
# and --toolchain-id-file drives qs-aot deterministically (closes L2/L4 cache-key gap).
stamp1="$TMP/c06aa/stamp1.txt"
stamp2="$TMP/c06aa/stamp2.txt"
stamp3="$TMP/c06aa/stamp3.txt"
rc1=0; rc2=0; rc3=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="/same/xcode" PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL4=1 MOCK_METAL_VER="32023.921" MOCK_METAL_PATCH="6" \
  "$QS_AOT" --toolchain-id "$stamp1" "$FETCH_PINNED" >"$TMP/c06aa1.out" 2>"$TMP/c06aa1.err" || rc1=$?
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="/same/xcode" PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL4=1 MOCK_METAL_VER="32023.922" MOCK_METAL_PATCH="6" \
  "$QS_AOT" --toolchain-id "$stamp2" "$FETCH_PINNED" >"$TMP/c06aa2.out" 2>"$TMP/c06aa2.err" || rc2=$?
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="/same/xcode" PATH="$mock_tools:/usr/bin:/bin" MOCK_TOOLS="$mock_tools" MOCK_METAL4=1 MOCK_METAL_VER="32023.921" MOCK_METAL_PATCH="7" \
  MOCK_READOBJ_VER="32023.921.7" MOCK_NM_VER="32023.921.7" MOCK_OBJCOPY_VER="32023.921.7" \
  "$QS_AOT" --toolchain-id "$stamp3" "$FETCH_PINNED" >"$TMP/c06aa3.out" 2>"$TMP/c06aa3.err" || rc3=$?
stamp_out="$TMP/c06aa/out"
rc4=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$empty_bin:/usr/bin:/bin" \
  "$QS_AOT" "$stamp_out" "$FETCH_PINNED" --toolchain-id-file "$stamp2" \
  --test-unit "good.metal:precise:metal3.2:$TMP/src/good.metal" \
  >"$TMP/c06aa4.out" 2>"$TMP/c06aa4.err" || rc4=$?
if [ "$rc1" -eq 0 ] && [ "$rc2" -eq 0 ] && [ "$rc3" -eq 0 ] && [ "$rc4" -eq 0 ] \
   && ! cmp -s "$stamp1" "$stamp2" \
   && ! cmp -s "$stamp1" "$stamp3" \
   && grep -Fq "compiler_version=32023.921.6" "$stamp1" \
   && grep -Fq "compiler_version=32023.922.6" "$stamp2" \
   && grep -Fq "compiler_version=32023.921.7" "$stamp3" \
   && grep -Fq "math_flag_kind=" "$stamp1" \
   && grep -Fq "has_metal4=1" "$stamp1" \
   && [ -s "$stamp_out/precompiled_metallibs.zig" ]; then
  pass "C06aa --toolchain-id stamp changes on compiler/patch bump under same DEVELOPER_DIR and drives qs-aot"
else
  fail "C06aa toolchain-id cache key" "rc=$rc1/$rc2/$rc3/$rc4 s1=$(cat "$stamp1" 2>/dev/null) s2=$(cat "$stamp2" 2>/dev/null) err=$(cat "$TMP/c06aa1.err" "$TMP/c06aa2.err" "$TMP/c06aa3.err" "$TMP/c06aa4.err" 2>/dev/null)"
fi

# C06ab: relaxed mode under legacy_fast_math fallback fails closed (no mislabelled math_mode=2 entry).
legacy_stamp="$TMP/c06ab/legacy.txt"
mkdir -p "$TMP/c06ab"
sed 's/^math_flag_kind=.*/math_flag_kind=legacy_fast_math/' "$stamp1" > "$legacy_stamp"
rc_rel=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$empty_bin:/usr/bin:/bin" \
  "$QS_AOT" "$TMP/c06ab/out" "$FETCH_PINNED" --toolchain-id-file "$legacy_stamp" \
  --test-unit "rel.metal:relaxed:metal3.2:$TMP/src/good.metal" \
  >"$TMP/c06ab.out" 2>"$TMP/c06ab.err" || rc_rel=$?
if [ "$rc_rel" -ne 0 ] && grep -Fq "refusing mislabelled entry" "$TMP/c06ab.err" \
   && [ ! -e "$TMP/c06ab/out/precompiled_metallibs.zig" ]; then
  pass "C06ab relaxed mode under legacy_fast_math fallback fails closed"
else
  fail "C06ab relaxed under legacy_fast_math" "rc=$rc_rel err=$(cat "$TMP/c06ab.err" 2>/dev/null)"
fi

echo "VL-D C / qs-aot gates: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
