#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# End-to-end tests K1-K8 for the 3-step fail-closed Metal toolchain identity design (r2.1).
# Drives the REAL repo `build.zig` (`zig build precompile-metallibs --cache-dir ...`) so
# mutants in `build.zig` (such as disabling `has_side_effects` on Step 1) are killed directly.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

FETCH_PINNED="$ROOT/scripts/ci/fetch-pinned.sh"
ZIG_BIN="$(command -v zig)"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-tc-id.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { echo "PASS $1"; PASS=$((PASS + 1)); }
fail() { echo "FAIL $1: $2" >&2; FAIL=$((FAIL + 1)); }

# Build host qs-aot binary once for direct Step 1/2 unit cases (K4, K6, K8).
(cd "$ROOT" && "$ZIG_BIN" build qs-aot-build -Dprecompile-metal=false)
QS_AOT="$ROOT/zig-out/bin/qs-aot"
if [ ! -x "$QS_AOT" ]; then
  echo "FAIL build: $QS_AOT missing" >&2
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

cat > "$fake_dev/usr/bin/xcrun" <<SH
#!/bin/sh
STATE="$state"
if [ "\$1" = "-sdk" ] && [ "\$2" = "macosx" ]; then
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
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "\$out" ] && printf 'MTLBmock' > "\$out"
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
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --summary all) \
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
  "$QS_AOT" --identity "$TMP/b1_id.txt" "$FETCH_PINNED" \
  >"$TMP/b1.out" 2>"$TMP/b1.err" || b1_rc=$?

# Run 2: steady-state rebuild MUST hit Zig cache (zero metal compiles; probes & metallibs cached).
reset_hits
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --summary all) \
  >"$TMP/k1_r2.out" 2>"$TMP/k1_r2.err"
r2_hits="$(hit_count)"

# Run 3: SDK build-version bump MUST rerun compile through real build.zig.
reset_hits
printf '26B999\n' > "$state/sdk_build"
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --summary all) \
  >"$TMP/k1_r3.out" 2>"$TMP/k1_r3.err"
r3_hits="$(hit_count)"

# Run 4: compiler version bump (32023.921 -> 32023.922) MUST rerun compile through real build.zig.
reset_hits
printf '32023.922\n' > "$state/admitted_ver"
printf '1\n' > "$state/patch_ver"
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --summary all) \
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
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --summary all) \
  >"$TMP/k2a.out" 2>"$TMP/k2a.err"
k2a_hits="$(hit_count)"

reset_hits
printf '// metal_stdlib v2 (changed header bytes)\n' > "$fake_inc_dir/metal/metal_stdlib"
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --summary all) \
  >"$TMP/k2b.out" 2>"$TMP/k2b.err"
k2b_hits="$(hit_count)"

# S4 negative check: removing metal/metal_stdlib must fail closed.
mv "$fake_inc_dir/metal/metal_stdlib" "$TMP/metal_stdlib.bak"
k2c_rc=0
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache") \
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
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --summary all) \
  >"$TMP/k3_prime.out" 2>"$TMP/k3_prime.err"
reset_hits
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache" --summary all) \
  >"$TMP/k3_warm.out" 2>"$TMP/k3_warm.err"
k3_warm_hits="$(hit_count)"

# Now flip fake toolchain to unadmitted 32023.1 on the warm cache.
printf '32023.1\n' > "$state/admitted_ver"
k3_rc=0
(cd "$ROOT" && env -u CI -u QS_REQUIRE_METAL_AOT \
  DEVELOPER_DIR="$fake_dev" \
  "$ZIG_BIN" build precompile-metallibs --cache-dir "$zcache") \
  >"$TMP/k3.out" 2>"$TMP/k3.err" || k3_rc=$?
if [ "$k3_warm_hits" -eq 0 ] && [ "$k3_rc" -ne 0 ] && grep -Fq "not in admitted pins.tsv list" "$TMP/k3.err"; then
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
# Kills mutant: `if (!isKnownReject(...))` -> `if (false)` in scripts/qs_aot.zig.
# ---------------------------------------------------------------------------
mkdir -p "$TMP/k4"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" \
  "$QS_AOT" --identity "$TMP/k4/base.txt" "$FETCH_PINNED" >"$TMP/k4/id.out" 2>"$TMP/k4/id.err"

printf 'crash_fmetal\n' > "$state/fault_mode"
k4a_rc=0
"$QS_AOT" --probe "$TMP/k4/pr_crash.txt" "$TMP/k4/base.txt" "$FETCH_PINNED" --need-metal4=0 \
  >"$TMP/k4/a.out" 2>"$TMP/k4/a.err" || k4a_rc=$?

printf 'unknown_diag_fmetal\n' > "$state/fault_mode"
k4b_rc=0
"$QS_AOT" --probe "$TMP/k4/pr_unk.txt" "$TMP/k4/base.txt" "$FETCH_PINNED" --need-metal4=0 \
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
mkdir -p "$k6_ci/scripts/ci" "$k6_apps/Xcode_Test.app/Contents"
ln -s "$fake_dev" "$k6_apps/Xcode_Test.app/Contents/Developer"
fake_dev_real="$(cd "$fake_dev" && pwd -P)"
cp "$FETCH_PINNED" "$k6_ci/scripts/ci/fetch-pinned.sh"
chmod 755 "$k6_ci/scripts/ci/fetch-pinned.sh"
awk -F'\t' -v OFS='\t' -v d="$k6_apps" '$3 == "xcode-metal-toolchain" { $4 = d } { print }' \
  "$ROOT/scripts/ci/pins.tsv" > "$k6_ci/scripts/ci/pins.tsv"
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
  "$QS_AOT" "$k6_ci/work" "$k6_ci/scripts/ci/fetch-pinned.sh" "$TMP/k6_sample.metal" \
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
# K7: metallib at another version fails fetch-pinned.sh --verify-only.
# ---------------------------------------------------------------------------
printf '32023.922.1\n' > "$state/metallib_ver_override"
k7_rc=0
env -u CI DEVELOPER_DIR="$fake_dev" "$FETCH_PINNED" --verify-only metal-toolchain >"$TMP/k7.out" 2>"$TMP/k7.err" || k7_rc=$?
rm -f "$state/metallib_ver_override"
if [ "$k7_rc" -eq 1 ] && grep -Fq "sibling metallib version '32023.922.1' does not match metal version '32023.921'" "$TMP/k7.err"; then
  pass "K7 metallib at another version fails fetch-pinned verification"
else
  fail "K7 metallib version mismatch" "rc=$k7_rc err=$(cat "$TMP/k7.err")"
fi

# ---------------------------------------------------------------------------
# K8: Step 1 writes byte-identical records with cold vs warm reuse cache (no timestamps/ctime).
# ---------------------------------------------------------------------------
mkdir -p "$TMP/k8"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" \
  "$QS_AOT" --identity "$TMP/k8/cold.txt" "$FETCH_PINNED" --hash-cache "$TMP/k8/hc_none.tsv" >"$TMP/k8/c.out" 2>"$TMP/k8/c.err"
rm -f "$TMP/k8/hc_warm.tsv"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" \
  "$QS_AOT" --identity "$TMP/k8/warm1.txt" "$FETCH_PINNED" --hash-cache "$TMP/k8/hc_warm.tsv" >"$TMP/k8/w1.out" 2>"$TMP/k8/w1.err"
env -u CI -u QS_REQUIRE_METAL_AOT DEVELOPER_DIR="$fake_dev" \
  "$QS_AOT" --identity "$TMP/k8/warm2.txt" "$FETCH_PINNED" --hash-cache "$TMP/k8/hc_warm.tsv" >"$TMP/k8/w2.out" 2>"$TMP/k8/w2.err"
if cmp -s "$TMP/k8/cold.txt" "$TMP/k8/warm1.txt" \
   && cmp -s "$TMP/k8/warm1.txt" "$TMP/k8/warm2.txt" \
   && [ -s "$TMP/k8/hc_warm.tsv" ] \
   && ! grep -Eqi "ctime|mtime|timestamp" "$TMP/k8/warm2.txt"; then
  pass "K8 Step 1 writes byte-identical records with and without warm reuse cache"
else
  fail "K8 byte-identical record" "diff=$(diff -u "$TMP/k8/cold.txt" "$TMP/k8/warm2.txt" || true)"
fi

echo "Toolchain-identity gates (K1-K8): ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
