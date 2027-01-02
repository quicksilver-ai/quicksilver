#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-end tests K1-K10 for the 3-step fail-closed Metal toolchain identity design (r2.1).
# Drives the REAL repo `build.zig` (`zig build precompile-metallibs --cache-dir ...`) so
# mutants in `build.zig` (such as disabling `has_side_effects` on Step 1) are killed directly.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

METAL_TOOLCHAIN_SH="$ROOT/packages/quickgroup-common/metal_toolchain.sh"
ZIG_BIN="$(command -v zig)"
REUSE_METALLIBS_DIR=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --reuse-metallibs-dir)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        echo "usage: $0 [--reuse-metallibs-dir <dir>]" >&2
        exit 2
      fi
      REUSE_METALLIBS_DIR="$2"
      shift 2
      ;;
    *)
      echo "usage: $0 [--reuse-metallibs-dir <dir>]" >&2
      exit 2
      ;;
  esac
done
TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-tc-id.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT
# Isolate K1-K8 from any user/CI metallib cache while still exercising the cache path end-to-end.
export QS_AOT_CACHE_DIR="$TMP/k1-metallib-cache"

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

# Build host qs-aot and single-owner qs-kg-validate binaries once for direct Step 1/2/K9 checks.
(cd "$ROOT" && "$ZIG_BIN" build qs-aot-build qs-kg-validate -Dprecompile-metal=false)
QS_AOT="$ROOT/zig-out/bin/qs-aot"
KG_VALIDATE="$ROOT/zig-out/bin/qs-kg-validate"
if [ ! -x "$QS_AOT" ]; then
  echo "FAIL build: $QS_AOT missing" >&2
  exit 1
fi
if [ ! -x "$KG_VALIDATE" ]; then
  echo "FAIL build: $KG_VALIDATE missing" >&2
  exit 1
fi

# Build a realistic fake Xcode/MetalToolchain layout:
# - Shim dir:        $fake_shim_bin/{metal,metallib,metal-readobj,metal-nm,metal-objcopy}
# - InstalledDir:    $fake_tc_root/usr/metal/current/bin/{metal,metallib,air-opt,...}
# - Include dir:     $fake_tc_root/usr/metal/current/lib/clang/32023/include/metal/metal_stdlib
# - SDK dir:         $fake_dev/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
# - State dir:       $state (controls version, SDK build, fault mode, compile counter, env/argv logs)
fake_dev="$TMP/fake-dev"
fake_tc_root="$fake_dev/Toolchains/Metal.xctoolchain"
fake_shim_bin="$fake_tc_root/usr/bin"
fake_inst_dir="$fake_tc_root/usr/metal/current/bin"
fake_inc_dir="$fake_tc_root/usr/metal/current/lib/clang/32023/include"
fake_sdk="$fake_dev/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
state="$TMP/state"
mkdir -p "$fake_dev/usr/bin" "$fake_shim_bin" "$fake_inst_dir" "$fake_inc_dir/metal" "$fake_sdk" "$state"
# Host tools that `zig build precompile-metallibs` compiles first (qs-fusion-gen, #851) link system frameworks found
# through `xcrun --show-sdk-path`, which returns this fake SDK. Give it the real SDK's frameworks, libraries and settings so those
# host links work. The toolchain identity under test still comes only from the fake files and state above.
real_sdk="$(xcrun --sdk macosx --show-sdk-path)"
ln -s "$real_sdk/System" "$fake_sdk/System"
ln -s "$real_sdk/usr" "$fake_sdk/usr"
ln -s "$real_sdk/SDKSettings.json" "$fake_sdk/SDKSettings.json"

printf '32023.921\n' > "$state/admitted_ver"
printf '6\n' > "$state/patch_ver"
printf '27.2\n' > "$state/sdk_ver"
printf '26B118\n' > "$state/sdk_build"
printf 'ok\n' > "$state/fault_mode"
printf '// metal_stdlib v1\n' > "$fake_inc_dir/metal/metal_stdlib"

# Poison PATH wrapper xcrun pointing at an unadmitted toolchain (proves B1: Step 1 ignores caller PATH).
poison_bin="$TMP/poison-bin"
mkdir -p "$poison_bin"
cat > "$poison_bin/xcrun" <<SH
#!/bin/sh
touch "$state/poison_xcrun_hit"
echo "ERROR: poisoned PATH xcrun must never be invoked" >&2
exit 99
SH
chmod 755 "$poison_bin/xcrun"

# The fake xcrun answers both spellings: qs-aot asks "-sdk macosx", Zig asks "--sdk macosx --show-sdk-path" for host links.
cat > "$fake_dev/usr/bin/xcrun" <<SH
#!/bin/sh
STATE="$state"
if { [ "\$1" = "-sdk" ] || [ "\$1" = "--sdk" ]; } && [ "\$2" = "macosx" ]; then
  case "\$3" in
    --find|-f)
      case "\$4" in
        metal) printf '%s\n' "$fake_shim_bin/metal"; exit 0 ;;
        metallib) printf '%s\n' "$fake_shim_bin/metallib"; exit 0 ;;
      esac
      ;;
    --show-sdk-path) printf '%s\n' "$fake_sdk"; exit 0 ;;
    --show-sdk-version) cat "\$STATE/sdk_ver"; exit 0 ;;
    --show-sdk-build-version) cat "\$STATE/sdk_build"; exit 0 ;;
  esac
fi
exit 1
SH
chmod 755 "$fake_dev/usr/bin/xcrun"

cat > "$fake_inst_dir/air-opt" <<'SH'
#!/bin/sh
# air-opt payload v1
exit 0
SH
chmod 755 "$fake_inst_dir/air-opt"

cat > "$fake_shim_bin/metal" <<SH
#!/bin/sh
STATE="$state"
if [ "\$1" = "--version" ]; then
  v="\$(cat "\$STATE/admitted_ver")"
  p="\$(cat "\$STATE/patch_ver")"
  echo "Apple metal version \${v} (metalfe-\${v}.\${p})"
  echo "InstalledDir: $fake_inst_dir"
  exit 0
fi

# Detect whether this invocation is a probe vs a real unit compile and inspect flags.
is_probe=0
has_fmetal_math=0
out=""
for a in "\$@"; do
  case "\$a" in
    *probe32.metal|*probe40.metal) is_probe=1 ;;
    -fmetal-math-mode=*) has_fmetal_math=1 ;;
  esac
done

# K4: fault ONLY on -fmetal-math-mode probe so bare -std, -fmath-mode, and -fno-fast-math succeed.
# A mutant that treats unadmitted rejects as known rejects would fall through to -fmath-mode and exit 0.
fault="\$(cat "\$STATE/fault_mode")"
if [ "\$is_probe" -eq 1 ] && [ "\$has_fmetal_math" -eq 1 ]; then
  if [ "\$fault" = "crash_fmetal" ]; then
    kill -9 \$\$
  elif [ "\$fault" = "unknown_diag_fmetal" ]; then
    echo "internal compiler error: unexpected backend fault in air-opt" >&2
    exit 1
  fi
fi

if [ "\$is_probe" -eq 0 ]; then
  env > "\$STATE/compile_env.log"
  printf '%s\n' "\$*" >> "\$STATE/compile_argv.log"
  printf '1\n' >> "\$STATE/compile_hits.log"
fi

while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "\$out" ] && printf 'MOCK_AIR' > "\$out"
exit 0
SH
chmod 755 "$fake_shim_bin/metal"
cp "$fake_shim_bin/metal" "$fake_inst_dir/metal"

cat > "$fake_shim_bin/metallib" <<SH
#!/bin/sh
STATE="$state"
if [ "\$1" = "--version" ]; then
  v="\$(cat "\$STATE/admitted_ver")"
  p="\$(cat "\$STATE/patch_ver")"
  if [ -f "\$STATE/metallib_ver_override" ]; then
    ov="\$(cat "\$STATE/metallib_ver_override")"
    echo "AIR-LLD \${ov%.*} (metalfe-\${ov}) (compatible with legacy metallib linker)"
  else
    echo "AIR-LLD \${v} (metalfe-\${v}.\${p}) (compatible with legacy metallib linker)"
  fi
  exit 0
fi
out=""
air_in=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) [ -z "\$air_in" ] && air_in="\$1"; shift ;;
  esac
done
if [ -n "\$out" ]; then
  # The system python3 does not start with the fake DEVELOPER_DIR of this test.
  env -u DEVELOPER_DIR /usr/bin/python3 - "\$out" "\$STATE" "\$air_in" <<'PY'
import os, pathlib, struct, sys
out_path, state_dir, air_in = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
plat_str = "27.0"  # MIN_MACOS, not the SDK
parts = [int(x) for x in plat_str.split(".")]
pmaj, pmin, ppat = parts[0], parts[1], (parts[2] if len(parts) > 2 else 0)
name_bytes = (os.path.basename(air_in) if (state_dir / "tag_metallib_by_air").exists() else "mock").encode("utf-8") + b"\x00"
body = b"NAME" + struct.pack("<H", len(name_bytes)) + name_bytes + struct.pack("<4sHHHHH4s", b"VERS", 8, 2, 9, 4, 0, b"ENDT")
rec = struct.pack("<I", 4 + len(body)) + body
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
chmod 755 "$fake_shim_bin/metallib"
cp "$fake_shim_bin/metallib" "$fake_inst_dir/metallib"

for sib in metal-readobj metal-nm metal-objcopy; do
  cat > "$fake_shim_bin/$sib" <<SH
#!/bin/sh
STATE="$state"
if [ "\$1" = "--version" ]; then
  v="\$(cat "\$STATE/admitted_ver")"
  p="\$(cat "\$STATE/patch_ver")"
  echo "Apple LLVM version \${v}.\${p}"
  exit 0
fi
exit 0
SH
  chmod 755 "$fake_shim_bin/$sib"
  cp "$fake_shim_bin/$sib" "$fake_inst_dir/$sib"
done

zcache="$TMP/real-zig-cache"
k1_prefix="$TMP/k1-prefix"
reset_hits() {
  rm -f "$state/compile_hits.log" "$state/compile_argv.log" "$state/compile_env.log"
}
hit_count() {
  if [ -f "$state/compile_hits.log" ]; then
    wc -l < "$state/compile_hits.log" | tr -d ' '
  else
    echo 0
  fi
}

# K1 + K5 + B1: Drive the REAL repo `build.zig` (`zig build precompile-metallibs`)
# with poisoned env vars, and verify B1 (Step 1 ignores PATH wrapper `xcrun`).
reset_hits
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  CPATH="/tmp/poison-cpath" \
  SDKROOT="/tmp/poison-sdkroot" \
  CCC_OVERRIDE_OPTIONS="+-O0" \
  TMPDIR="$TMP/caller-tmp" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix" --summary all) \
  >"$TMP/k1_r1.out" 2>"$TMP/k1_r1.err"
r1_hits="$(hit_count)"

# S1: snapshot poisoned-run env & argv logs IMMEDIATELY before subsequent builds overwrite them.
cp "$state/compile_env.log" "$TMP/k5_poisoned_env.log"
cp "$state/compile_argv.log" "$TMP/k5_poisoned_argv.log"

# B1 direct proof: Step 1 (--identity) MUST ignore a poisoned wrapper xcrun earlier on PATH
# and resolve strictly through the allow-listed env + DEVELOPER_DIR.
rm -f "$state/poison_xcrun_hit"
b1_rc=0
env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  PATH="$poison_bin:/usr/bin:/bin" \
  CPATH="/tmp/poison-cpath" \
  SDKROOT="/tmp/poison-sdkroot" \
  TOOLCHAINS="com.example.poison" \
  TMPDIR="$TMP/caller-tmp" \
  "$QS_AOT" --identity "$TMP/b1_id.txt" "$METAL_TOOLCHAIN_SH" \
  >"$TMP/b1.out" 2>"$TMP/b1.err" || b1_rc=$?

# Run 2: steady-state rebuild MUST hit Zig cache (zero metal compiles; probes & metallibs cached).
reset_hits
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix" --summary all) \
  >"$TMP/k1_r2.out" 2>"$TMP/k1_r2.err"
r2_hits="$(hit_count)"

# Run 3: SDK build-version bump MUST rerun compile through real build.zig.
reset_hits
printf '26B999\n' > "$state/sdk_build"
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix" --summary all) \
  >"$TMP/k1_r3.out" 2>"$TMP/k1_r3.err"
r3_hits="$(hit_count)"

# Run 4: compiler version bump (32023.921 -> 32023.922) MUST rerun compile through real build.zig.
reset_hits
printf '32023.922\n' > "$state/admitted_ver"
printf '1\n' > "$state/patch_ver"
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix" --summary all) \
  >"$TMP/k1_r4.out" 2>"$TMP/k1_r4.err"
r4_hits="$(hit_count)"

if [ "$r1_hits" -gt 0 ] && [ "$r2_hits" -eq 0 ] && [ "$r3_hits" -gt 0 ] && [ "$r4_hits" -gt 0 ] \
   && grep -Fq "precompile-metallibs cached" "$TMP/k1_r2.err" \
   && grep -Fq "precompile-probes cached" "$TMP/k1_r2.err"; then
  pass "K1 real build.zig steady-state hits cache and changed SDK build / compiler version reruns compile"
else
  fail "K1 real build.zig cache keying" "hits=($r1_hits,$r2_hits,$r3_hits,$r4_hits) r2=$(cat "$TMP/k1_r2.err")"
fi

# K5 + B1 assertions against the saved poisoned-run logs (S1) and B1 PATH-isolation check.
if [ "$b1_rc" -eq 0 ] \
   && [ ! -e "$state/poison_xcrun_hit" ] \
   && ! grep -Fq "CPATH=" "$TMP/k5_poisoned_env.log" \
   && ! grep -Fq "SDKROOT=" "$TMP/k5_poisoned_env.log" \
   && ! grep -Fq "CCC_OVERRIDE_OPTIONS=" "$TMP/k5_poisoned_env.log" \
   && ! grep -Fq "TMPDIR=$TMP/caller-tmp" "$TMP/k5_poisoned_env.log" \
   && grep -Fq "PATH=/usr/bin:/bin" "$TMP/k5_poisoned_env.log" \
   && grep -Fq "DEVELOPER_DIR=$fake_dev" "$TMP/k5_poisoned_env.log" \
   && grep -Fq -- "-isysroot $fake_sdk" "$TMP/k5_poisoned_argv.log"; then
  pass "K5+B1 allow-listed env strips CPATH/SDKROOT/CCC_OVERRIDE_OPTIONS/caller-TMPDIR and ignores PATH xcrun"
else
  fail "K5+B1 env/PATH isolation" "b1_rc=$b1_rc poison_hit=$(test -e "$state/poison_xcrun_hit" && echo yes || echo no) b1_err=$(cat "$TMP/b1.err" 2>/dev/null) env=$(cat "$TMP/k5_poisoned_env.log" 2>/dev/null)"
fi

# ---------------------------------------------------------------------------
# K2 + S4: Same version & unchanged shim; InstalledDir exe change and include
# header change both rerun compile through real build.zig; missing metal/metal_stdlib fails closed.
# ---------------------------------------------------------------------------
reset_hits
cat > "$fake_inst_dir/air-opt" <<'SH'
#!/bin/sh
# air-opt payload v2 (same version, same shim, changed executable bytes)
exit 0
SH
chmod 755 "$fake_inst_dir/air-opt"
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix" --summary all) \
  >"$TMP/k2a.out" 2>"$TMP/k2a.err"
k2a_hits="$(hit_count)"

reset_hits
printf '// metal_stdlib v2 (changed header bytes)\n' > "$fake_inc_dir/metal/metal_stdlib"
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix" --summary all) \
  >"$TMP/k2b.out" 2>"$TMP/k2b.err"
k2b_hits="$(hit_count)"

# S4 negative check: removing metal/metal_stdlib must fail closed.
mv "$fake_inc_dir/metal/metal_stdlib" "$TMP/metal_stdlib.bak"
k2c_rc=0
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix") \
  >"$TMP/k2c.out" 2>"$TMP/k2c.err" || k2c_rc=$?
mv "$TMP/metal_stdlib.bak" "$fake_inc_dir/metal/metal_stdlib"

if [ "$k2a_hits" -gt 0 ] && [ "$k2b_hits" -gt 0 ] && [ "$k2c_rc" -ne 0 ] \
   && grep -Fq "missing required header 'metal/metal_stdlib'" "$TMP/k2c.err"; then
  pass "K2+S4 InstalledDir exe & include header changes rerun compile; missing metal/metal_stdlib fails closed"
else
  fail "K2+S4 content manifests" "k2a=$k2a_hits k2b=$k2b_hits k2c_rc=$k2c_rc err=$(cat "$TMP/k2c.err")"
fi

# ---------------------------------------------------------------------------
# K3 (B2): Warm cache + unadmitted version MUST fail closed through REAL build.zig!
# Kills mutant: setting `run_id.has_side_effects = false` in build.zig.
# ---------------------------------------------------------------------------
# Re-warm after K2c's intentional Step-1 failure, then confirm steady-state hit (0 compiles).
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix" --summary all) \
  >"$TMP/k3_prime.out" 2>"$TMP/k3_prime.err"
reset_hits
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix" --summary all) \
  >"$TMP/k3_warm.out" 2>"$TMP/k3_warm.err"
k3_warm_hits="$(hit_count)"

# Now flip fake toolchain to unadmitted 32023.1 on the warm cache.
printf '32023.1\n' > "$state/admitted_ver"
k3_rc=0
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --prefix "$k1_prefix") \
  >"$TMP/k3.out" 2>"$TMP/k3.err" || k3_rc=$?
if [ "$k3_warm_hits" -eq 0 ] && [ "$k3_rc" -ne 0 ] && grep -Fq "not in admitted metal_toolchain.tsv list" "$TMP/k3.err"; then
  pass "K3 real build.zig warm cache + unadmitted version fails closed (step 1 verifies every build)"
else
  fail "K3 real build.zig warm cache unadmitted" "warm_hits=$k3_warm_hits rc=$k3_rc err=$(cat "$TMP/k3.err")"
fi

# Restore admitted 32023.921 for remaining tests.
printf '32023.921\n' > "$state/admitted_ver"
printf '6\n' > "$state/patch_ver"

# ---------------------------------------------------------------------------
# K4 (B2): Probe crash (SIGKILL) and unknown diagnostic ONLY on -fmetal-math-mode
# must fail closed and NEVER fall back to -fmath-mode or legacy_fast_math.
# Kills mutant: `if (!isKnownReject(...))` -> `if (false)` in packages/quickgroup-catalog/src/qs_aot.zig.
# ---------------------------------------------------------------------------
mkdir -p "$TMP/k4"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" \
  "$QS_AOT" --identity "$TMP/k4/base.txt" "$METAL_TOOLCHAIN_SH" >"$TMP/k4/id.out" 2>"$TMP/k4/id.err"

printf 'crash_fmetal\n' > "$state/fault_mode"
k4a_rc=0
"$QS_AOT" --probe "$TMP/k4/pr_crash.txt" "$TMP/k4/base.txt" "$METAL_TOOLCHAIN_SH" --need-metal4=0 \
  >"$TMP/k4/a.out" 2>"$TMP/k4/a.err" || k4a_rc=$?

printf 'unknown_diag_fmetal\n' > "$state/fault_mode"
k4b_rc=0
"$QS_AOT" --probe "$TMP/k4/pr_unk.txt" "$TMP/k4/base.txt" "$METAL_TOOLCHAIN_SH" --need-metal4=0 \
  >"$TMP/k4/b.out" 2>"$TMP/k4/b.err" || k4b_rc=$?
printf 'ok\n' > "$state/fault_mode"

if [ "$k4a_rc" -ne 0 ] && [ ! -e "$TMP/k4/pr_crash.txt" ] \
   && [ "$k4b_rc" -ne 0 ] && [ ! -e "$TMP/k4/pr_unk.txt" ] \
   && grep -Fq "unadmitted reject" "$TMP/k4/b.err"; then
  pass "K4 probe crash and unknown diagnostic on -fmetal-math-mode fail closed (never fall back)"
else
  fail "K4 probe fault handling" "k4a_rc=$k4a_rc k4b_rc=$k4b_rc a_err=$(cat "$TMP/k4/a.err") b_err=$(cat "$TMP/k4/b.err")"
fi

# ---------------------------------------------------------------------------
# K6: CI=1 without DEVELOPER_DIR resolves pinned SDK and passes -isysroot to compile.
# ---------------------------------------------------------------------------
k6_ci="$TMP/k6-ci"
k6_apps="$k6_ci/apps"
mkdir -p "$k6_apps/Xcode_Test.app/Contents"
ln -s "$fake_dev" "$k6_apps/Xcode_Test.app/Contents/Developer"
fake_dev_real="$(cd "$fake_dev" && pwd -P)"
cp "$METAL_TOOLCHAIN_SH" "$k6_ci/metal_toolchain.sh"
awk -F'\t' -v OFS='\t' -v d="$k6_apps" '$3 == "xcode-metal-toolchain" { $4 = d } { print }' \
  "${METAL_TOOLCHAIN_SH%.sh}.tsv" > "$k6_ci/metal_toolchain.tsv"
cat > "$TMP/k6_sample.metal" <<'MSL'
#include <metal_stdlib>
using namespace metal;
kernel void qs_k6_noop(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) x[0] = 1.0f;
}
MSL
reset_hits
k6_rc=0
env -u DEVELOPER_DIR -u QS_REQUIRE_METAL_AOT CI=1 \
  bash -c 'set -e; "$1" --identity "$2/id.txt" "$3"; "$1" --probe "$2/pr.txt" "$2/id.txt" "$3" --need-metal4=0; "$1" "$2/out" --identity-file "$2/id.txt" --probe-file "$2/pr.txt" --test-unit "u.metal:precise:metal3.2:$4"' _ \
  "$QS_AOT" "$k6_ci/work" "$k6_ci/metal_toolchain.sh" "$TMP/k6_sample.metal" \
  >"$TMP/k6.out" 2>"$TMP/k6.err" || k6_rc=$?
if [ "$k6_rc" -eq 0 ] \
   && grep -Fq "developer_dir=$fake_dev_real" "$k6_ci/work/id.txt" \
   && grep -Fq "sdk_path=$fake_sdk" "$k6_ci/work/id.txt" \
   && grep -Fq -- "-isysroot $fake_sdk" "$state/compile_argv.log"; then
  pass "K6 CI=1 without DEVELOPER_DIR resolves discovered SDK and passes -isysroot to compile"
else
  fail "K6 CI without DEVELOPER_DIR" "rc=$k6_rc err=$(cat "$TMP/k6.err") id=$(cat "$k6_ci/work/id.txt" 2>/dev/null)"
fi

# ---------------------------------------------------------------------------
# K7: metallib at another version fails metal_toolchain.sh --verify-only.
# ---------------------------------------------------------------------------
printf '32023.922.1\n' > "$state/metallib_ver_override"
k7_rc=0
env -u CI DEVELOPER_DIR="$fake_dev" bash "$METAL_TOOLCHAIN_SH" --verify-only metal-toolchain >"$TMP/k7.out" 2>"$TMP/k7.err" || k7_rc=$?
rm -f "$state/metallib_ver_override"
if [ "$k7_rc" -eq 1 ] && grep -Fq "sibling metallib version '32023.922.1' does not match metal version '32023.921'" "$TMP/k7.err"; then
  pass "K7 metallib at another version fails the Metal toolchain check"
else
  fail "K7 metallib version mismatch" "rc=$k7_rc err=$(cat "$TMP/k7.err")"
fi

# ---------------------------------------------------------------------------
# K8: Step 1 writes byte-identical records with cold vs warm reuse cache (no timestamps/ctime).
# ---------------------------------------------------------------------------
mkdir -p "$TMP/k8"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" \
  "$QS_AOT" --identity "$TMP/k8/cold.txt" "$METAL_TOOLCHAIN_SH" --hash-cache "$TMP/k8/hc_none.tsv" >"$TMP/k8/c.out" 2>"$TMP/k8/c.err"
rm -f "$TMP/k8/hc_warm.tsv"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" \
  "$QS_AOT" --identity "$TMP/k8/warm1.txt" "$METAL_TOOLCHAIN_SH" --hash-cache "$TMP/k8/hc_warm.tsv" >"$TMP/k8/w1.out" 2>"$TMP/k8/w1.err"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" \
  "$QS_AOT" --identity "$TMP/k8/warm2.txt" "$METAL_TOOLCHAIN_SH" --hash-cache "$TMP/k8/hc_warm.tsv" >"$TMP/k8/w2.out" 2>"$TMP/k8/w2.err"
if cmp -s "$TMP/k8/cold.txt" "$TMP/k8/warm1.txt" \
   && cmp -s "$TMP/k8/warm1.txt" "$TMP/k8/warm2.txt" \
   && [ -s "$TMP/k8/hc_warm.tsv" ] \
   && ! grep -Eqi "ctime|mtime|timestamp" "$TMP/k8/warm2.txt"; then
  pass "K8 Step 1 writes byte-identical records with and without warm reuse cache"
else
  fail "K8 byte-identical record" "diff=$(diff -u "$TMP/k8/cold.txt" "$TMP/k8/warm2.txt" || true)"
fi

# ---------------------------------------------------------------------------
# K9: Precompiled AIR target-triple & MinVersion parity gate against real `xcrun -sdk macosx`.
# Prevents silent AIR target downgrades (e.g. air64_v28 / macosx26.0.0 on Metal 4.0 NAX units,
# or air64_v27 / macosx15.0.0 on Metal 3.2 units) relative to `xcrun -sdk macosx` with -mmacosx-version-min=27.0.
# ---------------------------------------------------------------------------
k9_dir="$TMP/k9"
k9_cache="$k9_dir/zig-cache"
mkdir -p "$k9_dir"
k9_err=""
k9_metal_bin=""
k9_metallib_bin=""
k9_dev=""

k9_parse_verify_file() {
  local raw_file="$1" err_file="$2" parsed_out="" kv_line=""
  k9_metal_bin=""
  k9_metallib_bin=""
  k9_dev=""
  if ! parsed_out="$("$KG_VALIDATE" parse-verify < "$raw_file" 2>"$err_file")"; then
    return 1
  fi
  while IFS= read -r kv_line; do
    case "$kv_line" in
      metal_bin=*) k9_metal_bin="${kv_line#metal_bin=}" ;;
      metallib_bin=*) k9_metallib_bin="${kv_line#metallib_bin=}" ;;
      developer_dir=*) k9_dev="${kv_line#developer_dir=}" ;;
      admitted_ver=*|full_ver=*|installed_dir=*) ;;
      *)
        printf 'unexpected parse-verify line: %s\n' "$kv_line" >"$err_file"
        return 1
        ;;
    esac
  done <<< "$parsed_out"
  [ -n "$k9_metal_bin" ] && [ -n "$k9_metallib_bin" ] && [ -n "$k9_dev" ]
}

# Verify K9's reader rejects malformed records (empty installed_dir, 7th field) via qs-kg-validate parse-verify.
printf '/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t\t/dev/dir\n' > "$k9_dir/bad_empty_inst.raw"
printf '/tc/bin/metal\t/tc/bin/metallib\t32023.922\t32023.922.4\t/tc/bin\t/dev/dir\textra\n' > "$k9_dir/bad_7fields.raw"
if k9_parse_verify_file "$k9_dir/bad_empty_inst.raw" "$k9_dir/bad1.err" \
   || ! grep -Fq "EmptyField" "$k9_dir/bad1.err"; then
  k9_err="K9 reader failed to refuse empty installed_dir via parse-verify ($(cat "$k9_dir/bad1.err" 2>/dev/null))"
elif k9_parse_verify_file "$k9_dir/bad_7fields.raw" "$k9_dir/bad2.err" \
     || ! grep -Fq "WrongFieldCount" "$k9_dir/bad2.err"; then
  k9_err="K9 reader failed to refuse 7-field record via parse-verify ($(cat "$k9_dir/bad2.err" 2>/dev/null))"
elif ! bash "$METAL_TOOLCHAIN_SH" --verify-only metal-toolchain >"$k9_dir/verify.raw" 2>"$k9_dir/verify.err"; then
  k9_err="metal_toolchain.sh --verify-only failed (err=$(cat "$k9_dir/verify.err" 2>/dev/null))"
elif ! k9_parse_verify_file "$k9_dir/verify.raw" "$k9_dir/parse.err"; then
  k9_err="qs-kg-validate parse-verify rejected the record of metal_toolchain.sh ($(cat "$k9_dir/parse.err" 2>/dev/null))"
elif [ ! -x "$k9_metal_bin" ] || [ ! -x "$k9_metallib_bin" ]; then
  k9_err="verified metal or metallib is not executable (metal='$k9_metal_bin' metallib='$k9_metallib_bin')"
fi
if [ -z "$k9_err" ]; then
  k9_readobj="$(dirname "$k9_metal_bin")/metal-readobj"
  if [ ! -x "$k9_readobj" ]; then
    k9_err="missing sibling metal-readobj next to '$k9_metal_bin'"
  else
    printf 'kernel void _qs_k9_ref(device int* p [[buffer(0)]]) { p[0] = 1; }\n' > "$k9_dir/ref.metal"
    ref_triple_32=""
    ref_minver_32=""
    ref_triple_40=""
    ref_minver_40=""
    for std in metal3.2 metal4.0; do
      if ! DEVELOPER_DIR="$k9_dev" /usr/bin/xcrun -sdk macosx metal -std="$std" -mmacosx-version-min=27.0 -O2 -c "$k9_dir/ref.metal" -o "$k9_dir/ref_${std}.air" 2>"$k9_dir/ref_${std}.err" \
         || ! DEVELOPER_DIR="$k9_dev" /usr/bin/xcrun -sdk macosx metallib "$k9_dir/ref_${std}.air" -o "$k9_dir/ref_${std}.metallib" 2>>"$k9_dir/ref_${std}.err"; then
        k9_err="reference xcrun compile failed for $std: $(cat "$k9_dir/ref_${std}.err")"
        break
      fi
      t="$(grep -aoE 'air64_v[0-9]+-apple-macosx[0-9]+\.[0-9]+\.[0-9]+' "$k9_dir/ref_${std}.metallib" | sort -u | tr '\n' ',' | sed 's/,$//' || true)"
      v="$("$k9_readobj" --metallib-version-min "$k9_dir/ref_${std}.metallib" | awk '/Version:/{print $2}' | tr '\n' ',' | sed 's/,$//' || true)"
      if [ -z "$t" ] || [ -z "$v" ]; then
        k9_err="could not extract reference AIR triple/MinVersion for $std (triple='$t', minver='$v')"
        break
      fi
      if [ "$std" = "metal3.2" ]; then
        ref_triple_32="$t"
        ref_minver_32="$v"
      else
        ref_triple_40="$t"
        ref_minver_40="$v"
      fi
    done

    if [ -z "$k9_err" ]; then
      # Compute live expected identity+probe digest from the real verified toolchain (Condition 5).
      k9_id_file="$k9_dir/live_id.txt"
      k9_pr_file="$k9_dir/live_probe.txt"
      k9_live_hash=""
      if ! DEVELOPER_DIR="$k9_dev" "$QS_AOT" --identity "$k9_id_file" "$METAL_TOOLCHAIN_SH" >"$k9_dir/live_id.out" 2>"$k9_dir/live_id.err"; then
        k9_err="qs-aot --identity failed for K9 live digest: $(cat "$k9_dir/live_id.err")"
      elif ! "$QS_AOT" --probe "$k9_pr_file" "$k9_id_file" "$METAL_TOOLCHAIN_SH" --need-metal4=1 >"$k9_dir/live_pr.out" 2>"$k9_dir/live_pr.err"; then
        k9_err="qs-aot --probe failed for K9 live digest: $(cat "$k9_dir/live_pr.err")"
      elif ! k9_live_hash="$("$QS_AOT" --identity-hash "$k9_id_file" "$k9_pr_file" 2>"$k9_dir/live_hash.err")"; then
        k9_err="qs-aot --identity-hash failed: $(cat "$k9_dir/live_hash.err")"
      elif [ "${#k9_live_hash}" -ne 64 ]; then
        k9_err="qs-aot --identity-hash returned invalid digest '$k9_live_hash'"
      fi
    fi

    k9_check_manifest_identity() {
      local manifest="$1" expected="$2"
      [ -f "$manifest" ] || return 1
      grep -Fq "pub const precompile_enabled: bool = true;" "$manifest" || return 1
      grep -Fq "pub const toolchain_identity_sha256: [64]u8 = \"${expected}\".*;" "$manifest" || return 1
      return 0
    }

    if [ -z "$k9_err" ]; then
      if [ -n "$REUSE_METALLIBS_DIR" ]; then
        k9_out_dir="$REUSE_METALLIBS_DIR"
        k9_manifest="$k9_out_dir/precompiled_metallibs.zig"
        if ! k9_check_manifest_identity "$k9_manifest" "$k9_live_hash"; then
          k9_err="reused metallibs at '$k9_out_dir' missing, stub, or toolchain_identity_sha256 mismatch vs live digest '$k9_live_hash' (fail-closed)"
        fi
      else
        k9_prefix="$k9_dir/prefix"
        if ! (cd "$ROOT" && "$ZIG_BIN" build precompile-metallibs --cache-dir "$k9_cache" --prefix "$k9_prefix") >"$k9_dir/build.out" 2>"$k9_dir/build.err"; then
          k9_err="zig build precompile-metallibs failed: $(cat "$k9_dir/build.err")"
        else
          k9_out_dir="$k9_prefix/precompiled_metallibs"
          k9_manifest="$k9_out_dir/precompiled_metallibs.zig"
          if ! k9_check_manifest_identity "$k9_manifest" "$k9_live_hash"; then
            k9_err="fresh precompiled_metallibs.zig at '$k9_manifest' missing expected toolchain_identity_sha256 '$k9_live_hash'"
          fi
        fi
      fi
    fi

    # Negative check (always runs): mutating one hex char of toolchain_identity_sha256 must fail K9 identity verification.
    if [ -z "$k9_err" ]; then
      k9_bad_manifest="$k9_dir/tampered_manifest.zig"
      sed "s/${k9_live_hash}/0000000000000000000000000000000000000000000000000000000000000000/" "$k9_manifest" > "$k9_bad_manifest"
      if k9_check_manifest_identity "$k9_bad_manifest" "$k9_live_hash"; then
        k9_err="K9 identity verifier accepted tampered toolchain_identity_sha256"
      fi
    fi

    if [ -z "$k9_err" ]; then
      if [ ! -f "$k9_manifest" ]; then
        k9_err="precompiled_metallibs.zig not found at $k9_manifest"
      elif ! grep -Fq "pub const precompile_enabled: bool = true;" "$k9_manifest"; then
        k9_err="precompiled_metallibs.zig at $k9_manifest has precompile_enabled != true (stub manifest)"
      else
        k9_checked=0
        k9_cur_name=""
        k9_cur_lang=""
        while IFS= read -r line; do
          case "$line" in
            *".name = \""*)
              k9_cur_name="${line#*\"}"
              k9_cur_name="${k9_cur_name%%\"*}"
              ;;
            *".lang_ver = 0x"*)
              k9_cur_lang="${line#*.lang_ver = }"
              k9_cur_lang="${k9_cur_lang%%,*}"
              ;;
            *"@embedFile(\""*)
              k9_lib_file="${line#*@embedFile(\"}"
              k9_lib_file="${k9_lib_file%%\"*}"
              k9_lib_path="$k9_out_dir/$k9_lib_file"
              if [ ! -s "$k9_lib_path" ]; then
                k9_err="missing metallib '$k9_lib_file' for unit '$k9_cur_name'"
                break
              fi
              case "$k9_cur_lang" in
                0x00030002)
                  exp_triple="$ref_triple_32"
                  exp_minver="$ref_minver_32"
                  ;;
                0x00040000)
                  exp_triple="$ref_triple_40"
                  exp_minver="$ref_minver_40"
                  ;;
                *)
                  k9_err="unknown lang_ver '$k9_cur_lang' for unit '$k9_cur_name'"
                  break
                  ;;
              esac
              act_triple="$(grep -aoE 'air64_v[0-9]+-apple-macosx[0-9]+\.[0-9]+\.[0-9]+' "$k9_lib_path" | sort -u | tr '\n' ',' | sed 's/,$//' || true)"
              act_minver="$("$k9_readobj" --metallib-version-min "$k9_lib_path" | awk '/Version:/{print $2}' | tr '\n' ',' | sed 's/,$//' || true)"
              if [ "$act_triple" != "$exp_triple" ] || [ "$act_minver" != "$exp_minver" ]; then
                k9_err="unit '$k9_cur_name' ($k9_lib_file, lang_ver=$k9_cur_lang) AIR mismatch: got triple='$act_triple' minver='$act_minver', expected triple='$exp_triple' minver='$exp_minver'"
                break
              fi
              k9_checked=$((k9_checked + 1))
              k9_cur_name=""
              k9_cur_lang=""
              ;;
          esac
        done < "$k9_manifest"
        k9_disk_count="$(find "$k9_out_dir" -maxdepth 1 -name '*.metallib' | wc -l | tr -d ' ')"
        if [ -z "$k9_err" ] && { [ "$k9_checked" -eq 0 ] || [ "$k9_checked" -ne "$k9_disk_count" ]; }; then
          k9_err="unit count mismatch: checked=$k9_checked disk_metallibs=$k9_disk_count"
        fi
      fi
    fi
  fi
fi

if [ -z "$k9_err" ]; then
  pass "K9 all ${k9_checked} precompiled metallibs match xcrun -sdk macosx AIR triple (${ref_triple_32} / ${ref_triple_40}) and MinVersion (${ref_minver_32} / ${ref_minver_40})"
else
  fail "K9 AIR target-triple parity" "$k9_err"
fi

# K10: Byte-reproducible metallib invariance under unit-list index shifts and different output directories (#1406).
# Builds a function-constant Metal kernel (which emits `_GLOBAL__sub_I_<src_name>` in AIR/metallib) twice:
#   - Run A: `[alpha]` in `$k10_dir/out_a`
#   - Run B: `[dummy, alpha]` (shifting alpha's index 0 -> 1) in `$k10_dir/out_b_longer_dir`
# Alpha's compiled `.metallib` MUST be byte-equal between Run A and Run B, contain no index-based
# `_GLOBAL__sub_I_job_<N>` ctor symbol, and embed no build-directory path.
k10_dir="$TMP/k10-repro"
mkdir -p "$k10_dir/out_a" "$k10_dir/out_b_longer_dir"
k10_err=""
if [ -n "$k9_err" ]; then
  k10_err="skipped because K9 failed ($k9_err)"
else
  cat > "$k10_dir/fc_unit.metal" <<'MSL'
#include <metal_stdlib>
using namespace metal;
constant bool align_q [[function_constant(200)]];
constant int mode_tag [[function_constant(201)]];
kernel void _qs_k10_fc_kernel(device float* y [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v = y[i];
  if (align_q) v += float(mode_tag);
  y[i] = v;
}
MSL
  cat > "$k10_dir/dummy.metal" <<'MSL'
#include <metal_stdlib>
using namespace metal;
kernel void _qs_k10_dummy(device int* p [[buffer(0)]]) { p[0] = 7; }
MSL
  k10_base="$k10_dir/base_record.txt"
  k10_probe="$k10_dir/probe_record.txt"
  if ! DEVELOPER_DIR="$k9_dev" "$QS_AOT" --identity "$k10_base" "$METAL_TOOLCHAIN_SH" >"$k10_dir/id.out" 2>"$k10_dir/id.err"; then
    k10_err="qs-aot --identity failed: $(cat "$k10_dir/id.err")"
  elif ! "$QS_AOT" --probe "$k10_probe" "$k10_base" "$METAL_TOOLCHAIN_SH" --need-metal4=0 >"$k10_dir/pr.out" 2>"$k10_dir/pr.err"; then
    k10_err="qs-aot --probe failed: $(cat "$k10_dir/pr.err")"
  elif ! "$QS_AOT" "$k10_dir/out_a" --no-cache --identity-file "$k10_base" --probe-file "$k10_probe" \
        --test-unit "alpha:mlx_safe:metal3.2:$k10_dir/fc_unit.metal" >"$k10_dir/a.out" 2>"$k10_dir/a.err"; then
    k10_err="qs-aot Run A (without dummy) failed: $(cat "$k10_dir/a.err")"
  elif ! "$QS_AOT" "$k10_dir/out_b_longer_dir" --no-cache --identity-file "$k10_base" --probe-file "$k10_probe" \
        --test-unit "dummy:fast:metal3.2:$k10_dir/dummy.metal" \
        --test-unit "alpha:mlx_safe:metal3.2:$k10_dir/fc_unit.metal" >"$k10_dir/b.out" 2>"$k10_dir/b.err"; then
    k10_err="qs-aot Run B (with prepended dummy) failed: $(cat "$k10_dir/b.err")"
  else
    k10_extract_lib() {
      local manifest="$1" target="$2" cur=""
      while IFS= read -r line; do
        case "$line" in
          *".name = \""*)
            cur="${line#*\"}"
            cur="${cur%%\"*}"
            ;;
          *"@embedFile(\""*)
            if [ "$cur" = "$target" ]; then
              local f="${line#*@embedFile(\"}"
              printf '%s\n' "${f%%\"*}"
              return 0
            fi
            ;;
        esac
      done < "$manifest"
      return 1
    }
    k10_fa="$(k10_extract_lib "$k10_dir/out_a/precompiled_metallibs.zig" "alpha" || true)"
    k10_fb="$(k10_extract_lib "$k10_dir/out_b_longer_dir/precompiled_metallibs.zig" "alpha" || true)"
    k10_la="$k10_dir/out_a/$k10_fa"
    k10_lb="$k10_dir/out_b_longer_dir/$k10_fb"
    if [ -z "$k10_fa" ] || [ -z "$k10_fb" ] || [ ! -s "$k10_la" ] || [ ! -s "$k10_lb" ]; then
      k10_err="missing alpha metallib in manifest (a='$k10_fa' b='$k10_fb')"
    elif ! cmp -s "$k10_la" "$k10_lb"; then
      k10_ha="$(shasum -a 256 "$k10_la" | awk '{print $1}')"
      k10_hb="$(shasum -a 256 "$k10_lb" | awk '{print $1}')"
      k10_err="alpha metallib bytes drifted when prepending a dummy unit / changing out_dir (a=$k10_fa:$k10_ha b=$k10_fb:$k10_hb)"
    elif grep -aoE '_GLOBAL__sub_I_job_[0-9]+' "$k10_la" >/dev/null 2>&1; then
      k10_err="alpha metallib embeds index-based _GLOBAL__sub_I_job_<N> symbol"
    elif grep -aFq "$k10_dir" "$k10_la" 2>/dev/null; then
      k10_err="alpha metallib embeds build directory path '$k10_dir'"
    fi
  fi
fi

if [ -z "$k10_err" ]; then
  pass "K10 prepending a dummy unit and changing out_dir leaves unchanged function-constant metallib byte-equal ($k10_fa == $k10_fb)"
else
  fail "K10 metallib byte-reproducibility under unit shift" "$k10_err"
fi

# K11: Content-addressed .metallib disk cache in qs-aot (#1427 Step 3).
# Proves cache hit across separate output dirs, invalidation on toolchain identity / shader+header /
# math mode / language version / compiler flags, and fail-safe rebuild (never reuse) of damaged or
# foreign cache entries.
k11_dir="$TMP/k11-cache"
k11_cache="$k11_dir/cache"
mkdir -p "$k11_dir" "$k11_cache"

# Restore fake toolchain state to clean baseline for K11a-K11g.
printf '32023.921\n' > "$state/admitted_ver"
printf '6\n' > "$state/patch_ver"
printf '27.2\n' > "$state/sdk_ver"
printf '26B118\n' > "$state/sdk_build"
printf 'ok\n' > "$state/fault_mode"
rm -f "$state/metallib_ver_override"
printf '// metal_stdlib k11 v1\n' > "$fake_inc_dir/metal/metal_stdlib"

cat > "$k11_dir/unit_v1.metal" <<'MSL'
// header block v1
#define K11_HDR_CONST 1
kernel void _qs_k11(device int* p [[buffer(0)]]) { p[0] = K11_HDR_CONST; }
MSL
cat > "$k11_dir/unit_v2.metal" <<'MSL'
// header block v2
#define K11_HDR_CONST 2
kernel void _qs_k11(device int* p [[buffer(0)]]) { p[0] = K11_HDR_CONST; }
MSL

k11_id1="$k11_dir/id1.txt"
k11_pr1="$k11_dir/pr1.txt"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" "$QS_AOT" --identity "$k11_id1" "$METAL_TOOLCHAIN_SH" >"$k11_dir/id1.out" 2>"$k11_dir/id1.err"
"$QS_AOT" --probe "$k11_pr1" "$k11_id1" "$METAL_TOOLCHAIN_SH" --need-metal4=1 >"$k11_dir/pr1.out" 2>"$k11_dir/pr1.err"

# K11a: Cold compile (1 hit) -> warm hit into a completely different out_dir (0 compiles, byte-equal).
reset_hits
"$QS_AOT" "$k11_dir/out_cold" --cache-dir "$k11_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/r1.out" 2>"$k11_dir/r1.err"
k11a_h1="$(hit_count)"
reset_hits
"$QS_AOT" "$k11_dir/out_warm" --cache-dir "$k11_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/r2.out" 2>"$k11_dir/r2.err"
k11a_h2="$(hit_count)"
if [ "$k11a_h1" -eq 1 ] && [ "$k11a_h2" -eq 0 ] \
   && cmp -s "$k11_dir/out_cold/alpha__mlx_safe.metallib" "$k11_dir/out_warm/alpha__mlx_safe.metallib"; then
  pass "K11a content-addressed cache hits across separate out_dirs (cold=1, warm=0, byte-equal)"
else
  fail "K11a cache hit" "cold=$k11a_h1 warm=$k11a_h2"
fi

# K11b: Toolchain identity change (SDK build bump + system metal_stdlib header edit) busts cache.
printf '26B777\n' > "$state/sdk_build"
k11_id2="$k11_dir/id2.txt"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" "$QS_AOT" --identity "$k11_id2" "$METAL_TOOLCHAIN_SH" >"$k11_dir/id2.out" 2>"$k11_dir/id2.err"
reset_hits
"$QS_AOT" "$k11_dir/out_tc_sdk" --cache-dir "$k11_cache" --identity-file "$k11_id2" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/r_sdk.out" 2>"$k11_dir/r_sdk.err"
k11b_h_sdk="$(hit_count)"
printf '// metal_stdlib k11 v2\n' > "$fake_inc_dir/metal/metal_stdlib"
k11_id3="$k11_dir/id3.txt"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" "$QS_AOT" --identity "$k11_id3" "$METAL_TOOLCHAIN_SH" >"$k11_dir/id3.out" 2>"$k11_dir/id3.err"
reset_hits
"$QS_AOT" "$k11_dir/out_tc_hdr" --cache-dir "$k11_cache" --identity-file "$k11_id3" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/r_hdr.out" 2>"$k11_dir/r_hdr.err"
k11b_h_hdr="$(hit_count)"
if [ "$k11b_h_sdk" -eq 1 ] && [ "$k11b_h_hdr" -eq 1 ]; then
  pass "K11b toolchain identity changes (SDK build & system metal_stdlib header) bust cache (sdk=1, hdr=1)"
else
  fail "K11b toolchain identity invalidation" "sdk=$k11b_h_sdk hdr=$k11b_h_hdr"
fi

# K11c: Shader / header source content change busts cache.
reset_hits
"$QS_AOT" "$k11_dir/out_src_v2" --cache-dir "$k11_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v2.metal" >"$k11_dir/r_src.out" 2>"$k11_dir/r_src.err"
k11c_h="$(hit_count)"
if [ "$k11c_h" -eq 1 ]; then
  pass "K11c shader/header content edit busts cache (hits=1)"
else
  fail "K11c shader/header invalidation" "hits=$k11c_h"
fi

# K11d: Math mode change busts cache.
reset_hits
"$QS_AOT" "$k11_dir/out_fast" --cache-dir "$k11_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:fast:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/r_mode.out" 2>"$k11_dir/r_mode.err"
k11d_h="$(hit_count)"
if [ "$k11d_h" -eq 1 ]; then
  pass "K11d math mode change (mlx_safe -> fast) busts cache (hits=1)"
else
  fail "K11d math mode invalidation" "hits=$k11d_h"
fi

# K11e: Language version (metal3.2 -> metal4.0) and compiler flags (another math flag) bust cache.
reset_hits
"$QS_AOT" "$k11_dir/out_m40" --cache-dir "$k11_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal4.0:$k11_dir/unit_v1.metal" >"$k11_dir/r_std.out" 2>"$k11_dir/r_std.err"
k11e_h_std="$(hit_count)"
k11_pr_flag="$k11_dir/pr_flag.txt"
sed 's/^math_flag_kind=fmetal_math_mode$/math_flag_kind=fmath_mode/' "$k11_pr1" > "$k11_pr_flag"
reset_hits
"$QS_AOT" "$k11_dir/out_flag" --cache-dir "$k11_cache" --identity-file "$k11_id1" --probe-file "$k11_pr_flag" \
  --test-unit "alpha:fast:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/r_flag.out" 2>"$k11_dir/r_flag.err"
k11e_h_flag="$(hit_count)"
if [ "$k11e_h_std" -eq 1 ] && [ "$k11e_h_flag" -eq 1 ]; then
  pass "K11e language version (metal3.2->4.0) and compiler flag (math) changes bust cache (std=1, flag=1)"
else
  fail "K11e lang/flag invalidation" "std=$k11e_h_std flag=$k11e_h_flag"
fi

# K11f: Damaged cache entry (corrupted payload + truncated file) is rebuilt, NEVER used, and healed.
k11_dmg_cache="$k11_dir/dmg-cache"
mkdir -p "$k11_dmg_cache"
reset_hits
"$QS_AOT" "$k11_dir/out_dmg_seed" --cache-dir "$k11_dmg_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/d0.out" 2>"$k11_dir/d0.err"
k11_entry="$(find "$k11_dmg_cache/v1" -type f -name '*.qscache' | head -n 1)"
# Corrupt last byte of payload
printf 'XXXX' >> "$k11_entry"
reset_hits
"$QS_AOT" "$k11_dir/out_dmg_corrupt" --cache-dir "$k11_dmg_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/d1.out" 2>"$k11_dir/d1.err"
k11f_h_corrupt="$(hit_count)"
# Healed entry should now hit with 0 compiles
reset_hits
"$QS_AOT" "$k11_dir/out_dmg_healed" --cache-dir "$k11_dmg_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/d2.out" 2>"$k11_dir/d2.err"
k11f_h_healed="$(hit_count)"
# Truncate entry to 16 bytes
dd if=/dev/zero of="$k11_entry" bs=16 count=1 2>/dev/null
reset_hits
"$QS_AOT" "$k11_dir/out_dmg_trunc" --cache-dir "$k11_dmg_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/d3.out" 2>"$k11_dir/d3.err"
k11f_h_trunc="$(hit_count)"
if [ -n "$k11_entry" ] && [ "$k11f_h_corrupt" -eq 1 ] && [ "$k11f_h_healed" -eq 0 ] && [ "$k11f_h_trunc" -eq 1 ] \
   && cmp -s "$k11_dir/out_dmg_seed/alpha__mlx_safe.metallib" "$k11_dir/out_dmg_corrupt/alpha__mlx_safe.metallib" \
   && cmp -s "$k11_dir/out_dmg_seed/alpha__mlx_safe.metallib" "$k11_dir/out_dmg_trunc/alpha__mlx_safe.metallib"; then
  pass "K11f damaged cache entries (corrupted & truncated) are rebuilt, never used, and healed"
else
  fail "K11f damaged cache rebuild" "entry='$k11_entry' corrupt=$k11f_h_corrupt healed=$k11f_h_healed trunc=$k11f_h_trunc"
fi

# K11g: Foreign cache entry (raw non-envelope MTLB file AND valid envelope copied from another key) is rebuilt, NEVER used.
k11_for_cache="$k11_dir/for-cache"
mkdir -p "$k11_for_cache"
touch "$state/tag_metallib_by_air"
reset_hits
"$QS_AOT" "$k11_dir/out_for_alpha" --cache-dir "$k11_for_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/f0.out" 2>"$k11_dir/f0.err"
k11_alpha_entry="$(find "$k11_for_cache/v1" -type f -name '*.qscache' | head -n 1)"
"$QS_AOT" "$k11_dir/out_for_beta" --cache-dir "$k11_for_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "beta:fast:metal3.2:$k11_dir/unit_v2.metal" >"$k11_dir/f1.out" 2>"$k11_dir/f1.err"
k11_beta_entry="$(find "$k11_for_cache/v1" -type f -name '*.qscache' | grep -vF "$k11_alpha_entry" | head -n 1)"
# Confirm alpha and beta produce distinct payload bytes (MTLB:alpha.air vs MTLB:beta.air)
k11g_distinct=0
if ! cmp -s "$k11_dir/out_for_alpha/alpha__mlx_safe.metallib" "$k11_dir/out_for_beta/beta__fast.metallib"; then
  k11g_distinct=1
fi
# Foreign case 1: overwrite alpha's slot with raw foreign metallib bytes
printf 'MTLBforeign_unwrapped_payload' > "$k11_alpha_entry"
reset_hits
"$QS_AOT" "$k11_dir/out_for_raw" --cache-dir "$k11_for_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/f2.out" 2>"$k11_dir/f2.err"
k11g_h_raw="$(hit_count)"
# Foreign case 2: copy beta's valid QSMTLBC1 envelope (distinct payload MTLB:beta.air) into alpha's slot (key mismatch!)
cp "$k11_beta_entry" "$k11_alpha_entry"
reset_hits
"$QS_AOT" "$k11_dir/out_for_xkey" --cache-dir "$k11_for_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/f3.out" 2>"$k11_dir/f3.err"
k11g_h_xkey="$(hit_count)"
rm -f "$state/tag_metallib_by_air"
if [ -n "$k11_alpha_entry" ] && [ -n "$k11_beta_entry" ] && [ "$k11g_distinct" -eq 1 ] && [ "$k11g_h_raw" -eq 1 ] && [ "$k11g_h_xkey" -eq 1 ] \
   && cmp -s "$k11_dir/out_for_alpha/alpha__mlx_safe.metallib" "$k11_dir/out_for_raw/alpha__mlx_safe.metallib" \
   && cmp -s "$k11_dir/out_for_alpha/alpha__mlx_safe.metallib" "$k11_dir/out_for_xkey/alpha__mlx_safe.metallib"; then
  pass "K11g foreign cache entries (raw foreign MTLB & distinct-payload cross-key envelope copy) are rebuilt, never used"
else
  fail "K11g foreign cache rebuild" "distinct=$k11g_distinct raw=$k11g_h_raw xkey=$k11g_h_xkey"
fi

# K11h: Real Apple Metal toolchain end-to-end cache round-trip matches K10's uncached metallib byte-for-byte.
k11_real_cache="$k11_dir/real-cache"
mkdir -p "$k11_real_cache"
k11h_err=""
if [ -n "$k10_err" ]; then
  k11h_err="skipped because K10 failed ($k10_err)"
elif ! "$QS_AOT" "$k11_dir/real_cold" --cache-dir "$k11_real_cache" --identity-file "$k10_base" --probe-file "$k10_probe" \
      --test-unit "alpha:mlx_safe:metal3.2:$k10_dir/fc_unit.metal" >"$k11_dir/rc.out" 2>"$k11_dir/rc.err"; then
  k11h_err="real cold cache run failed: $(cat "$k11_dir/rc.err")"
elif ! "$QS_AOT" "$k11_dir/real_warm" --cache-dir "$k11_real_cache" --identity-file "$k10_base" --probe-file "$k10_probe" \
      --test-unit "alpha:mlx_safe:metal3.2:$k10_dir/fc_unit.metal" >"$k11_dir/rw.out" 2>"$k11_dir/rw.err"; then
  k11h_err="real warm cache run failed: $(cat "$k11_dir/rw.err")"
elif ! cmp -s "$k10_la" "$k11_dir/real_cold/$k10_fa" || ! cmp -s "$k10_la" "$k11_dir/real_warm/$k10_fa"; then
  k11h_err="real Apple metallib cache round-trip drifted from uncached K10 output"
fi
if [ -z "$k11h_err" ]; then
  pass "K11h real Apple Metal toolchain cache cold+warm round-trip is byte-identical to uncached K10"
else
  fail "K11h real Apple Metal cache round-trip" "$k11h_err"
fi

# K11i: Byte cap shrinks over-cap cache below cap, preserves entries used by this run, and cleans old .tmp.* orphans.
k11_cap_cache="$k11_dir/cap-cache"
mkdir -p "$k11_cap_cache"
# Seed 3 distinct units; the cap below is taken from the size of one entry.
for u_idx in 1 2 3; do
  printf 'kernel void _qs_k11_cap_%d(device int* p [[buffer(0)]]) { p[0] = %d; }\n' "$u_idx" "$u_idx" > "$k11_dir/cap_${u_idx}.metal"
done
"$QS_AOT" "$k11_dir/out_cap_seed" --cache-dir "$k11_cap_cache" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "cap1:mlx_safe:metal3.2:$k11_dir/cap_1.metal" \
  --test-unit "cap2:mlx_safe:metal3.2:$k11_dir/cap_2.metal" \
  --test-unit "cap3:mlx_safe:metal3.2:$k11_dir/cap_3.metal" >"$k11_dir/cap0.out" 2>"$k11_dir/cap0.err"
# Plant a stale orphan .tmp.* file (backdated 20 minutes) inside an existing shard dir.
k11_shard_dir="$(dirname "$(find "$k11_cap_cache/v1" -type f -name '*.qscache' | head -n 1)")"
k11_orphan_tmp="$k11_shard_dir/.tmp.99999.0.deadbeef0001"
printf 'orphan-tmp' > "$k11_orphan_tmp"
touch -t 202001010000 "$k11_orphan_tmp"
k11i_entry="$(find "$k11_cap_cache/v1" -type f -name '*.qscache' | head -n 1)"
k11i_cap=$(($(wc -c < "$k11i_entry") * 5 / 4))
# Run with a cap that fits exactly 1 entry (1.25 times its size) using cap2: must evict cap1 & cap3, keep cap2, delete orphan.
reset_hits
"$QS_AOT" "$k11_dir/out_cap_prune" --cache-dir "$k11_cap_cache" --cache-max-bytes "$k11i_cap" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "cap2:mlx_safe:metal3.2:$k11_dir/cap_2.metal" >"$k11_dir/cap1.out" 2>"$k11_dir/cap1.err"
k11i_h_run="$(hit_count)"
k11i_rem_count="$(find "$k11_cap_cache/v1" -type f -name '*.qscache' | wc -l | tr -d ' ')"
k11i_rem_bytes="$(find "$k11_cap_cache/v1" -type f -name '*.qscache' -exec wc -c {} + | awk 'END{print $1+0}')"
# Follow-up run of cap2 MUST still hit cache (0 compiles) because cap2 was kept.
reset_hits
"$QS_AOT" "$k11_dir/out_cap_after" --cache-dir "$k11_cap_cache" --cache-max-bytes "$k11i_cap" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "cap2:mlx_safe:metal3.2:$k11_dir/cap_2.metal" >"$k11_dir/cap2.out" 2>"$k11_dir/cap2.err"
k11i_h_after="$(hit_count)"
if [ "$k11i_h_run" -eq 0 ] && [ "$k11i_rem_count" -eq 1 ] && [ "$k11i_rem_bytes" -le "$k11i_cap" ] \
   && [ "$k11i_h_after" -eq 0 ] && [ ! -e "$k11_orphan_tmp" ]; then
  pass "K11i over-cap cache prunes to <=cap (${k11i_rem_bytes}B <= ${k11i_cap}B), keeps run-used entry (hits=0), and removes stale .tmp orphan"
else
  fail "K11i cache cap/eviction/orphan cleanup" "run=$k11i_h_run count=$k11i_rem_count bytes=$k11i_rem_bytes after=$k11i_h_after orphan_exists=$([ -e "$k11_orphan_tmp" ] && echo 1 || echo 0)"
fi

# K11j: Default invocation (no --cache-dir, unset QS_AOT_CACHE_DIR, even with HOME/XDG_CACHE_HOME set) uses NO cache.
k11_def_home="$k11_dir/def-home"
mkdir -p "$k11_def_home"
reset_hits
env -u QS_AOT_CACHE_DIR HOME="$k11_def_home" XDG_CACHE_HOME="$k11_def_home/xdg" \
  "$QS_AOT" "$k11_dir/out_def1" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/def1.out" 2>"$k11_dir/def1.err"
k11j_h1="$(hit_count)"
reset_hits
env -u QS_AOT_CACHE_DIR HOME="$k11_def_home" XDG_CACHE_HOME="$k11_def_home/xdg" \
  "$QS_AOT" "$k11_dir/out_def2" --identity-file "$k11_id1" --probe-file "$k11_pr1" \
  --test-unit "alpha:mlx_safe:metal3.2:$k11_dir/unit_v1.metal" >"$k11_dir/def2.out" 2>"$k11_dir/def2.err"
k11j_h2="$(hit_count)"
if [ "$k11j_h1" -eq 1 ] && [ "$k11j_h2" -eq 1 ] && [ ! -e "$k11_def_home/.cache" ] && [ ! -e "$k11_def_home/xdg" ]; then
  pass "K11j default invocation (no --cache-dir / QS_AOT_CACHE_DIR) uses no cache even with HOME/XDG_CACHE_HOME set"
else
  fail "K11j default opt-in check" "h1=$k11j_h1 h2=$k11j_h2"
fi

echo "Toolchain-identity gates (K1-K11): ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
