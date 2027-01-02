#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Regression gates for the host AOT Metal precompiler (`packages/quickgroup-catalog/src/qs_aot.zig`) and
# Metal toolchain check (`packages/quickgroup-common/metal_toolchain.sh`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

METAL_TOOLCHAIN_SH="$ROOT/packages/quickgroup-common/metal_toolchain.sh"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/vl-d-c-gates.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
export QS_AOT_CACHE_DIR="$TMP/vl-d-c-metallib-cache"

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

# Build a realistic mock developer dir + Metal toolchain layout (InstalledDir + include dir + SDK).
mock_dev="$TMP/mock-dev"
mock_tc_root="$mock_dev/Toolchains/Metal.xctoolchain/usr/metal/32023"
mock_tools="$mock_tc_root/bin"
mock_inc="$mock_tc_root/lib/clang/32023/include"
mock_sdk="$mock_dev/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
mock_state="$TMP/mock-state"
mkdir -p "$mock_dev/usr/bin" "$mock_tools" "$mock_inc/metal" "$mock_sdk" "$mock_state"
printf '// mock metal_stdlib\n' > "$mock_inc/metal/metal_stdlib"

cat > "$mock_dev/usr/bin/xcrun" <<SH
#!/bin/sh
STATE="$mock_state"
tools="$mock_tools"
[ -f "\$STATE/tools_dir" ] && tools="\$(cat "\$STATE/tools_dir")"
if [ "\$1" = "-sdk" ] && [ "\$2" = "macosx" ]; then
  case "\$3" in
    --find|-f)
      case "\$4" in
        metal) printf '%s\n' "\${tools}/metal"; exit 0 ;;
        metallib) printf '%s\n' "\${tools}/metallib"; exit 0 ;;
      esac
      ;;
    --show-sdk-path) printf '%s\n' "$mock_sdk"; exit 0 ;;
    --show-sdk-version) printf '27.2\n'; exit 0 ;;
    --show-sdk-build-version) printf '26B118\n'; exit 0 ;;
  esac
fi
exit 1
SH
chmod 755 "$mock_dev/usr/bin/xcrun"

cat > "$mock_tools/metal" <<SH
#!/bin/sh
STATE="$mock_state"
if [ "\$1" = "--version" ]; then
  v="32023.921"; p="6"; tools="$mock_tools"
  [ -f "\$STATE/metal_ver" ] && v="\$(cat "\$STATE/metal_ver")"
  [ -f "\$STATE/metal_patch" ] && p="\$(cat "\$STATE/metal_patch")"
  [ -f "\$STATE/tools_dir" ] && tools="\$(cat "\$STATE/tools_dir")"
  echo "Apple metal version \${v} (metalfe-\${v}.\${p})"
  echo "InstalledDir: \${tools}"
  exit 0
fi
if [ -f "\$STATE/argv_log_path" ]; then
  logp="\$(cat "\$STATE/argv_log_path")"
  printf '%s\n' "\$*" >> "\$logp"
fi
out=""; src=""; std=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    -c) src="\$2"; shift 2 ;;
    -std=metal4*) std="\$1"; shift ;;
    *) shift ;;
  esac
done
if grep -q 'this does not compile' "\$src" 2>/dev/null; then
  echo "error: mock metal compile failed for \$src" >&2
  exit 1
fi
if [ -n "\$std" ] && [ ! -f "\$STATE/allow_metal4" ]; then
  echo "error: invalid value 'metal4.0' in '-std=metal4.0'" >&2
  exit 1
fi
[ -n "\$out" ] && printf 'MOCK_AIR' > "\$out"
exit 0
SH

cat > "$mock_tools/metallib" <<SH
#!/bin/sh
STATE="$mock_state"
if [ "\$1" = "--version" ]; then
  v="32023.921"; p="6"; ov=""
  [ -f "\$STATE/metal_ver" ] && v="\$(cat "\$STATE/metal_ver")"
  [ -f "\$STATE/metal_patch" ] && p="\$(cat "\$STATE/metal_patch")"
  [ -f "\$STATE/metallib_ver" ] && ov="\$(cat "\$STATE/metallib_ver")"
  if [ -n "\$ov" ]; then
    echo "AIR-LLD \${ov%.*} (metalfe-\${ov}) (compatible with legacy metallib linker)"
  else
    echo "AIR-LLD \${v} (metalfe-\${v}.\${p}) (compatible with legacy metallib linker)"
  fi
  exit 0
fi
out=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) shift ;;
  esac
done
if [ -n "\$out" ]; then
  # The system python3 does not start with the fake DEVELOPER_DIR of this test.
  env -u DEVELOPER_DIR /usr/bin/python3 - "\$out" "\$STATE" <<'PY'
import pathlib, struct, sys
out_path, state_dir = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
ver_file = state_dir / "metallib_plat_ver"
plat_str = ver_file.read_text().strip() if ver_file.exists() else "27.0"
parts = [int(x) for x in plat_str.split(".")]
pmaj, pmin, ppat = parts[0], parts[1], (parts[2] if len(parts) > 2 else 0)
rec = struct.pack("<I4sHHHHH4s", 22, b"VERS", 8, 2, 9, 4, 0, b"ENDT")
hdr = bytearray(88)
hdr[0:4] = b"MTLB"
struct.pack_into("<HHH", hdr, 4, 0x8001, 2, 9)
hdr[11] = 0x81
struct.pack_into("<HBB", hdr, 12, pmaj, pmin, ppat)
total = 88 + 4 + len(rec)
struct.pack_into("<QQQ", hdr, 16, total, 88, len(rec))
out_path.write_bytes(bytes(hdr) + struct.pack("<I", 1) + rec)
PY
fi
exit 0
SH

for sib in metal-readobj metal-nm metal-objcopy; do
  cat > "$mock_tools/$sib" <<EOF
#!/bin/sh
STATE="$mock_state"
if [ "\$1" = "--version" ]; then
  v="32023.921"; p="6"; ov=""
  [ -f "\$STATE/metal_ver" ] && v="\$(cat "\$STATE/metal_ver")"
  [ -f "\$STATE/metal_patch" ] && p="\$(cat "\$STATE/metal_patch")"
  [ -f "\$STATE/${sib}_ver" ] && ov="\$(cat "\$STATE/${sib}_ver")"
  if [ -n "\$ov" ]; then
    echo "Apple LLVM version \${ov}"
  else
    echo "Apple LLVM version \${v}.\${p}"
  fi
  exit 0
fi
exit 0
EOF
  chmod 755 "$mock_tools/$sib"
done
chmod 755 "$mock_tools/metal" "$mock_tools/metallib"

mkdir -p "$TMP/src"
cat > "$TMP/src/good.metal" <<'MSL'
#include <metal_stdlib>
using namespace metal;
kernel void qs_good_noop(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) x[0] = 1.0f;
}
MSL
cat > "$TMP/src/broken.metal" <<'MSL'
this does not compile $$$
MSL

# C06a: Broken shader fails closed with non-zero exit and zero partial output / temp dir.
reset_mock_state() {
  rm -f "$mock_state/metal_ver" "$mock_state/metal_patch" "$mock_state/tools_dir" \
        "$mock_state/metallib_ver" "$mock_state/metal-readobj_ver" "$mock_state/metal-nm_ver" \
        "$mock_state/metal-objcopy_ver" "$mock_state/argv_log_path"
}
reset_mock_state
touch "$mock_state/allow_metal4"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$mock_dev" \
  bash -c 'set -e; "$1" --identity "$2/id.txt" "$3"; "$1" --probe "$2/pr.txt" "$2/id.txt" "$3" --need-metal4=0; "$1" "$2/out" --identity-file "$2/id.txt" --probe-file "$2/pr.txt" --test-unit "good.metal:precise:metal3.2:$4" --test-unit "broken.metal:precise:metal3.2:$5"' _ \
  "$QS_AOT" "$TMP/c06a" "$METAL_TOOLCHAIN_SH" "$TMP/src/good.metal" "$TMP/src/broken.metal" \
  >"$TMP/c06a.out" 2>"$TMP/c06a.err" || rc=$?
if [ "$rc" -ne 0 ] && [ ! -e "$TMP/c06a/out/precompiled_metallibs.zig" ] && [ ! -d "$TMP/c06a/out/.qs_aot_tmp" ]; then
  pass "C06a broken shader fails closed with no partial output or temp dir"
else
  fail "C06a broken shader fails closed" "rc=$rc err=$(cat "$TMP/c06a.err" 2>/dev/null)"
fi

# B-T5 / X03: Missing Metal toolchain fails closed (no silent stub; instructs -Dprecompile-metal=false).
empty_bin="$TMP/empty-bin"
empty_dev="$TMP/empty-dev"
mkdir -p "$empty_bin" "$empty_dev/usr/bin"
cat > "$empty_dev/usr/bin/xcrun" <<'EOF'
#!/bin/sh
exit 1
EOF
chmod 755 "$empty_dev/usr/bin/xcrun"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$empty_dev" \
  "$QS_AOT" --identity "$TMP/c06b/id.txt" "$METAL_TOOLCHAIN_SH" \
  >"$TMP/c06b.out" 2>"$TMP/c06b.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq -- "-Dprecompile-metal=false" "$TMP/c06b.err" \
   && [ ! -e "$TMP/c06b/id.txt" ]; then
  pass "B-T5/X03 missing Metal toolchain fails closed (no silent stub)"
else
  fail "B-T5/X03 missing Metal toolchain fails closed" "rc=$rc err=$(cat "$TMP/c06b.err" 2>/dev/null)"
fi

# C06f: Declared metal4.0 unit without Metal 4 SDK fails closed (no silent Metal 3.2 fallback).
reset_mock_state
rm -f "$mock_state/allow_metal4"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$mock_dev" \
  bash -c 'set -e; "$1" --identity "$2/id.txt" "$3"; "$1" --probe "$2/pr.txt" "$2/id.txt" "$3" --need-metal4=1' _ \
  "$QS_AOT" "$TMP/c06f" "$METAL_TOOLCHAIN_SH" \
  >"$TMP/c06f.out" 2>"$TMP/c06f.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "refusing silent Metal 3.2 fallback" "$TMP/c06f.err" \
   && [ ! -e "$TMP/c06f/pr.txt" ]; then
  pass "C06f declared metal4.0 without Metal 4 SDK fails closed"
else
  fail "C06f declared metal4.0 without Metal 4 SDK fails closed" "rc=$rc err=$(cat "$TMP/c06f.err" 2>/dev/null)"
fi

# B-T8: compileOptions passes exact JIT-matching macros & flags + -isysroot and the oldest supported macOS, for the probes too.
reset_mock_state
touch "$mock_state/allow_metal4"
argv_log="$TMP/c06m.argv"
printf '%s\n' "$argv_log" > "$mock_state/argv_log_path"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$mock_dev" \
  bash -c 'set -e; "$1" --identity "$2/id.txt" "$3"; "$1" --probe "$2/pr.txt" "$2/id.txt" "$3" --need-metal4=1; "$1" "$2/out" --identity-file "$2/id.txt" --probe-file "$2/pr.txt" --test-unit "u_prec.metal:precise:metal3.2:$4" --test-unit "u_mlx.metal:mlx_safe:metal3.2:$4" --test-unit "u_stock.metal:mlx_stock:metal3.2:$4" --test-unit "u_fast.metal:fast:metal4.0:$4"' _ \
  "$QS_AOT" "$TMP/c06m" "$METAL_TOOLCHAIN_SH" "$TMP/src/good.metal" \
  >"$TMP/c06m.out" 2>"$TMP/c06m.err" || rc=$?
rm -f "$mock_state/argv_log_path"
if [ "$rc" -eq 0 ] \
   && [ -s "$TMP/c06m/out/precompiled_metallibs.zig" ] \
   && grep -Fq -- "-isysroot $mock_sdk -std=metal3.2 -mmacosx-version-min=27.0 -O2 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -DQS_REQUIRE_PRECISE=1 -c" "$argv_log" \
   && grep -Fq -- "-isysroot $mock_sdk -std=metal3.2 -mmacosx-version-min=27.0 -O2 -fmetal-math-mode=safe -fmetal-math-fp32-functions=fast -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1 -c" "$argv_log" \
   && grep -Fq -- "-isysroot $mock_sdk -std=metal3.2 -mmacosx-version-min=27.0 -O2 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -DQS_REQUIRE_PRECISE=1 -DQS_FP_CONTRACT_ON=1 -c" "$argv_log" \
   && grep -Fq -- "-isysroot $mock_sdk -std=metal4.0 -mmacosx-version-min=27.0 -O2 -fmetal-math-mode=fast -fmetal-math-fp32-functions=fast -DQS_FAST_MATH=1 -c" "$argv_log" \
   && grep -Fq -- ".lang_ver = 0x00030002," "$TMP/c06m/out/precompiled_metallibs.zig" \
   && grep -Fq -- ".lang_ver = 0x00040000," "$TMP/c06m/out/precompiled_metallibs.zig" \
   && ! grep -Fq -- ".lang_ver = 0x00000000," "$TMP/c06m/out/precompiled_metallibs.zig" \
   && ! grep -Fvq -- "-mmacosx-version-min=27.0" "$argv_log"; then
  pass "B-T8 qs-aot passes exact math_mode.zig flags, -isysroot, exact lang_ver (no 0 wildcard), and -mmacosx-version-min=27.0 in every compile"
else
  fail "B-T8 compileOptions flags/macros" "rc=$rc argv=$(cat "$argv_log" 2>/dev/null) err=$(cat "$TMP/c06m.err" 2>/dev/null)"
fi

# C06ak1..4: Pinned Metal toolchain security checks fail closed through qs-aot --identity + metal_toolchain.sh.
reset_mock_state
printf '32023.1' > "$mock_state/metal_ver"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$mock_dev" \
  "$QS_AOT" --identity "$TMP/c06ak1/id.txt" "$METAL_TOOLCHAIN_SH" \
  >"$TMP/c06ak1.out" 2>"$TMP/c06ak1.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "not in admitted metal_toolchain.tsv list" "$TMP/c06ak1.err" \
   && grep -Fq -- "-Dprecompile-metal=false" "$TMP/c06ak1.err" \
   && grep -Fq "packages/quickgroup-common/metal_toolchain.tsv" "$TMP/c06ak1.err" \
   && [ ! -e "$TMP/c06ak1/id.txt" ]; then
  pass "C06ak1 unadmitted Metal compiler version (32023.1) fails closed and names opt-out and metal_toolchain.tsv"
else
  fail "C06ak1 unadmitted Metal compiler version" "rc=$rc err=$(cat "$TMP/c06ak1.err" 2>/dev/null)"
fi

reset_mock_state
printf '32023.921' > "$mock_state/metal_ver"
printf '32023.922.4' > "$mock_state/metal-nm_ver"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$mock_dev" \
  "$QS_AOT" --identity "$TMP/c06ak2/id.txt" "$METAL_TOOLCHAIN_SH" \
  >"$TMP/c06ak2.out" 2>"$TMP/c06ak2.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "does not match metal version" "$TMP/c06ak2.err" && [ ! -e "$TMP/c06ak2/id.txt" ]; then
  pass "C06ak2 mixed Metal sibling version fails closed"
else
  fail "C06ak2 mixed Metal sibling version" "rc=$rc err=$(cat "$TMP/c06ak2.err" 2>/dev/null)"
fi

reset_mock_state
miss_sib_tools="$TMP/miss-sib-tools"
mkdir -p "$miss_sib_tools"
cp "$mock_tools/metal" "$mock_tools/metallib" "$mock_tools/metal-nm" "$mock_tools/metal-objcopy" "$miss_sib_tools/"
printf '%s' "$miss_sib_tools" > "$mock_state/tools_dir"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$mock_dev" \
  "$QS_AOT" --identity "$TMP/c06ak3/id.txt" "$METAL_TOOLCHAIN_SH" \
  >"$TMP/c06ak3.out" 2>"$TMP/c06ak3.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "missing required sibling metal-readobj" "$TMP/c06ak3.err" && [ ! -e "$TMP/c06ak3/id.txt" ]; then
  pass "C06ak3 missing required Metal sibling fails closed"
else
  fail "C06ak3 missing required Metal sibling" "rc=$rc err=$(cat "$TMP/c06ak3.err" 2>/dev/null)"
fi

reset_mock_state
printf '32023.921' > "$mock_state/metal_ver"
printf '6' > "$mock_state/metal_patch"
printf '32023.921.7' > "$mock_state/metallib_ver"
printf '32023.921.7' > "$mock_state/metal-readobj_ver"
printf '32023.921.7' > "$mock_state/metal-nm_ver"
printf '32023.921.7' > "$mock_state/metal-objcopy_ver"
rc=0
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$mock_dev" \
  "$QS_AOT" --identity "$TMP/c06ak4/id.txt" "$METAL_TOOLCHAIN_SH" \
  >"$TMP/c06ak4.out" 2>"$TMP/c06ak4.err" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "metalfe version '32023.921.6' differs from sibling LLVM version '32023.921.7'" "$TMP/c06ak4.err" \
   && [ ! -e "$TMP/c06ak4/id.txt" ]; then
  pass "C06ak4 metalfe vs sibling patch mismatch fails closed"
else
  fail "C06ak4 metalfe vs sibling patch mismatch" "rc=$rc err=$(cat "$TMP/c06ak4.err" 2>/dev/null)"
fi
reset_mock_state

# C06ab: deleted `relaxed` mode fails closed unconditionally in qs-aot (D3 / #520 MM-1),
# and legacy math-flag fallbacks (`fmath_mode`, `legacy_fast_math`) refuse `.precise` and `.mlx_safe`
# because they cannot express `-fmetal-math-fp32-functions` (D1 / #520 MM-1).
mkdir -p "$TMP/c06ab"
rc_rel=0
env -u CI -u QS_REQUIRE_METAL_AOT PATH="$empty_bin:/usr/bin:/bin" \
  "$QS_AOT" "$TMP/c06ab/out" --identity-file "$TMP/c06m/id.txt" --probe-file "$TMP/c06m/pr.txt" \
  --test-unit "rel.metal:relaxed:metal3.2:$TMP/src/good.metal" \
  >"$TMP/c06ab.out" 2>"$TMP/c06ab.err" || rc_rel=$?
if [ "$rc_rel" -ne 0 ] && grep -Fq "unknown mode 'relaxed'" "$TMP/c06ab.err" \
   && [ ! -e "$TMP/c06ab/out/precompiled_metallibs.zig" ]; then
  pass "C06ab deleted relaxed mode fails closed unconditionally"
else
  fail "C06ab deleted relaxed mode" "rc=$rc_rel err=$(cat "$TMP/c06ab.err" 2>/dev/null)"
fi

for kind in fmath_mode legacy_fast_math; do
  sed "s/^math_flag_kind=.*/math_flag_kind=${kind}/" "$TMP/c06m/pr.txt" > "$TMP/c06ab/pr_${kind}.txt"
  for mode in precise mlx_safe mlx_stock; do
    mkdir -p "$TMP/c06ab/out_${kind}_${mode}"
    rc_leg=0
    env -u CI -u QS_REQUIRE_METAL_AOT PATH="$empty_bin:/usr/bin:/bin" \
      "$QS_AOT" "$TMP/c06ab/out_${kind}_${mode}" --identity-file "$TMP/c06m/id.txt" \
      --probe-file "$TMP/c06ab/pr_${kind}.txt" \
      --test-unit "leg.metal:${mode}:metal3.2:$TMP/src/good.metal" \
      >"$TMP/c06ab_${kind}_${mode}.out" 2>"$TMP/c06ab_${kind}_${mode}.err" || rc_leg=$?
    if [ "$rc_leg" -ne 0 ] \
       && grep -Fq "refusing mislabelled entry" "$TMP/c06ab_${kind}_${mode}.err" \
       && [ ! -e "$TMP/c06ab/out_${kind}_${mode}/precompiled_metallibs.zig" ]; then
      pass "C06ab legacy ${kind} refuses ${mode} without -fmetal-math-fp32-functions"
    else
      fail "C06ab legacy ${kind} refuses ${mode}" "rc=$rc_leg err=$(cat "$TMP/c06ab_${kind}_${mode}.err" 2>/dev/null)"
    fi
  done
done

echo "VL-D C / qs-aot gates: ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
