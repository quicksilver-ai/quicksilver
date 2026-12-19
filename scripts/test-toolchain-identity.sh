#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Gate tests K1-K8 for the #681 toolchain-identity record design (r2.1):
#   K1: changed record field (version / SDK build / InstalledDir) reruns compile
#   K2: same version + unchanged shim, changed InstalledDir executable or include header -> reruns compile
#   K3: warm cache + unadmitted version -> build fails (cache hit still verifies)
#   K4: fake metal crashes / unknown diagnostic on probe -> fails closed, later good run never reuses fallback
#   K5: parent CPATH / SDKROOT / CCC_OVERRIDE_OPTIONS stripped from compile child env
#   K6: CI=1 without exported DEVELOPER_DIR -> record SDK & metal both under pinned dir, compile passes -isysroot
#   K7: metallib at another version fails verification
#   K8: two Step 1 runs on unchanged toolchain write byte-identical records with & without warm reuse cache
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/toolchain-id-gates.XXXXXX")"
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

HOST_KEY="$(uname -s)-$(uname -m)"
ZIG_BIN="$(command -v zig)"

# Helper: create a complete fake Xcode Developer dir + MetalToolchain layout.
# Note: metal_bin is a shim in usr/bin/metal pointing to InstalledDir/bin/metal
# (mirroring real macOS xctoolchain layout for K2).
make_fake_xcode() {
  local base="$1"
  local dev_dir="$base/Contents/Developer"
  local tc_root="$dev_dir/Toolchains/Metal.xctoolchain/usr/metal/32023"
  local shim_bin="$dev_dir/Toolchains/Metal.xctoolchain/usr/bin"
  local inst_bin="$tc_root/bin"
  local inc_dir="$tc_root/lib/clang/32023/include"
  local sdk_dir="$dev_dir/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
  local state_dir="$base/state"
  mkdir -p "$dev_dir/usr/bin" "$shim_bin" "$inst_bin" "$inc_dir/metal" "$sdk_dir" "$state_dir"

  printf '32023.921\n' > "$state_dir/ver"
  printf '6\n' > "$state_dir/patch"
  printf '32023.921.6\n' > "$state_dir/metallib_ver"
  printf '27.2\n' > "$state_dir/sdk_ver"
  printf '26B118\n' > "$state_dir/sdk_build"
  printf 'ok\n' > "$state_dir/probe_mode"
  printf '0\n' > "$state_dir/compile_count"
  printf '0\n' > "$state_dir/xcrun_compile_count"

  printf '// mock metal_stdlib v1\n' > "$inc_dir/metal/metal_stdlib"
  printf '// mock metal_tensor v1\n' > "$inc_dir/metal/metal_tensor"

  # Helper executable inside InstalledDir (not the shim!) for K2.
  cat > "$inst_bin/air-opt" <<'SH'
#!/bin/sh
# helper-v1
exit 0
SH
  chmod 755 "$inst_bin/air-opt"

  # Real compiler inside InstalledDir.
  cat > "$inst_bin/metal" <<SH
#!/bin/sh
STATE="$state_dir"
ver="\$(cat "\$STATE/ver")"
patch="\$(cat "\$STATE/patch")"
if [ "\$1" = "--version" ]; then
  echo "Apple metal version \${ver} (metalfe-\${ver}.\${patch})"
  echo "Target: air64-apple-darwin27.2.0"
  echo "InstalledDir: $inst_bin"
  exit 0
fi
pmode="\$(cat "\$STATE/probe_mode")"
is_probe=0
case "\$*" in
  *probe32.metal*|*probe40.metal*) is_probe=1 ;;
esac
if [ "\$is_probe" -eq 1 ]; then
  if [ "\$pmode" = "crash" ]; then
    echo "fatal error: internal compiler segfault during probe" >&2
    exit 139
  fi
  if [ "\$pmode" = "unknown_diag" ]; then
    echo "weird unexpected transient error xyz" >&2
    exit 1
  fi
fi
if [ "\$is_probe" -eq 0 ]; then
  c="\$(cat "\$STATE/compile_count")"
  printf '%d\n' "\$((c + 1))" > "\$STATE/compile_count"
  printf '%s\n' "\$*" >> "\$STATE/compile_argv.log"
  env | sort > "\$STATE/compile_env.log"
fi
out=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "\$out" ] && printf 'MOCK_AIR_%s_%s' "\$ver" "\$patch" > "\$out"
exit 0
SH
  chmod 755 "$inst_bin/metal"

  # Shim in usr/bin/metal that delegates to InstalledDir/metal (stays unchanged in K2).
  cat > "$shim_bin/metal" <<SH
#!/bin/sh
exec "$inst_bin/metal" "\$@"
SH
  chmod 755 "$shim_bin/metal"

  # metallib sibling (prints AIR-LLD version matching real Apple Metal toolchain).
  cat > "$shim_bin/metallib" <<SH
#!/bin/sh
STATE="$state_dir"
mver="\$(cat "\$STATE/metallib_ver")"
base_ver="\${mver%.*}"
if [ "\$1" = "--version" ]; then
  echo "AIR-LLD \${base_ver} (metalfe-\${mver}) (compatible with legacy metallib linker)"
  exit 0
fi
out=""
while [ "\$#" -gt 0 ]; do
  case "\$1" in
    -o) out="\$2"; shift 2 ;;
    *) shift ;;
  esac
done
[ -n "\$out" ] && printf 'MTLBmock_%s' "\$mver" > "\$out"
exit 0
SH
  chmod 755 "$shim_bin/metallib"
  ln -sf "$shim_bin/metallib" "$inst_bin/metallib"

  for sib in metal-readobj metal-nm metal-objcopy; do
    cat > "$shim_bin/$sib" <<SH
#!/bin/sh
STATE="$state_dir"
ver="\$(cat "\$STATE/ver")"
patch="\$(cat "\$STATE/patch")"
if [ "\$1" = "--version" ]; then
  echo "Apple LLVM version \${ver}.\${patch}"
  exit 0
fi
exit 0
SH
    chmod 755 "$shim_bin/$sib"
    ln -sf "$shim_bin/$sib" "$inst_bin/$sib"
  done

  # Fake xcrun inside DEVELOPER_DIR/usr/bin/xcrun (answers --find and --show-sdk-* for this dev dir).
  cat > "$dev_dir/usr/bin/xcrun" <<SH
#!/bin/sh
STATE="$state_dir"
if [ "\$1" = "-sdk" ] && [ "\$2" = "macosx" ]; then
  case "\$3" in
    --find|-f)
      case "\$4" in
        metal) printf '%s\n' "$shim_bin/metal"; exit 0 ;;
        metallib) printf '%s\n' "$shim_bin/metallib"; exit 0 ;;
      esac
      ;;
    --show-sdk-path)
      printf '%s\n' "$sdk_dir"; exit 0 ;;
    --show-sdk-version)
      cat "\$STATE/sdk_ver"; exit 0 ;;
    --show-sdk-build-version)
      cat "\$STATE/sdk_build"; exit 0 ;;
  esac
fi
exit 1
SH
  chmod 755 "$dev_dir/usr/bin/xcrun"
}

# Set up fixture pins.tsv + fetch-pinned.sh copy pointing at fake pinned Xcode.
FX_CI="$TMP/ci"
mkdir -p "$FX_CI"
cp "$ROOT/scripts/ci/fetch-pinned.sh" "$FX_CI/fetch-pinned.sh"
chmod 755 "$FX_CI/fetch-pinned.sh"

XCODE_A="$TMP/xcode-a"
make_fake_xcode "$XCODE_A"
DEV_A="$XCODE_A/Contents/Developer"
STATE_A="$XCODE_A/state"

XCODE_B="$TMP/xcode-b"
make_fake_xcode "$XCODE_B"
DEV_B="$XCODE_B/Contents/Developer"

cat > "$FX_CI/pins.tsv" <<EOF
name	host	kind	source	pin
metal-toolchain	${HOST_KEY}	xcode-metal-toolchain	${DEV_A}	32023.921,32023.922
metal-probe-rejects-32023.921	${HOST_KEY}	metal-probe-rejects	32023.921	1:unknown_flag,1:unsupported_std,1:min_os_required
metal-probe-rejects-32023.922	${HOST_KEY}	metal-probe-rejects	32023.922	1:unknown_flag,1:unsupported_std,1:min_os_required
EOF

SRC_UNIT="$TMP/unit.metal"
cat > "$SRC_UNIT" <<'MSL'
#include <metal_stdlib>
using namespace metal;
kernel void qs_k_gate_noop(device float* x [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i == 0) x[0] = 1.0f;
}
MSL

# Create a tiny standalone Zig project replicating build.zig's exact 3-step cache DAG
# (Step 1: identity has_side_effects=true -> Step 2: probe cached -> Step 3: compile cached).
ZPROJ="$TMP/zproj"
mkdir -p "$ZPROJ"
cat > "$ZPROJ/build.zig" <<ZIG
const std = @import("std");
pub fn build(b: *std.Build) void {
    const qs_aot = b.option([]const u8, "qs-aot", "") orelse @panic("missing qs-aot");
    const fetch_pinned = b.option([]const u8, "fetch-pinned", "") orelse @panic("missing fetch-pinned");
    const pins_tsv = b.option([]const u8, "pins-tsv", "") orelse @panic("missing pins-tsv");
    const hash_cache = b.option([]const u8, "hash-cache", "") orelse @panic("missing hash-cache");
    const unit_file = b.option([]const u8, "unit-file", "") orelse @panic("missing unit-file");

    const run_id = b.addSystemCommand(&.{qs_aot});
    run_id.setName("precompile-identity");
    run_id.has_side_effects = true;
    run_id.addArg("--identity");
    const base_rec = run_id.addOutputFileArg("base_record.txt");
    run_id.addFileArg(.{ .cwd_relative = fetch_pinned });
    run_id.addFileInput(.{ .cwd_relative = pins_tsv });
    run_id.addArgs(&.{ "--hash-cache", hash_cache });

    const run_probe = b.addSystemCommand(&.{qs_aot});
    run_probe.setName("precompile-probes");
    run_probe.addArg("--probe");
    const probe_rec = run_probe.addOutputFileArg("probe_record.txt");
    run_probe.addFileArg(base_rec);
    run_probe.addFileArg(.{ .cwd_relative = pins_tsv });

    const run_aot = b.addSystemCommand(&.{qs_aot});
    run_aot.setName("precompile-metallibs");
    const out_dir = run_aot.addOutputDirectoryArg("precompiled_metallibs");
    run_aot.addArg("--identity-file");
    run_aot.addFileArg(base_rec);
    run_aot.addArg("--probe-file");
    run_aot.addFileArg(probe_rec);
    run_aot.addArg("--test-unit");
    run_aot.addArg(b.fmt("unit.metal:precise:metal3.2:{s}", .{unit_file}));

    const inst = b.addInstallDirectory(.{
        .source_dir = out_dir,
        .install_dir = .prefix,
        .install_subdir = "out",
    });
    b.getInstallStep().dependOn(&inst.step);
}
ZIG

HASH_CACHE="$TMP/hash_cache.tsv"

run_zproj() {
  (cd "$ZPROJ" && env "$@" "$ZIG_BIN" build \
    "-Dqs-aot=$QS_AOT" \
    "-Dfetch-pinned=$FX_CI/fetch-pinned.sh" \
    "-Dpins-tsv=$FX_CI/pins.tsv" \
    "-Dhash-cache=$HASH_CACHE" \
    "-Dunit-file=$SRC_UNIT")
}

# ---------------------------------------------------------------------------
# K1 + K5 + K6: Initial build (CI=1, NO exported DEVELOPER_DIR, poisoned env),
# steady-state cache hit, then changed SDK build / version reruns compile.
# ---------------------------------------------------------------------------
rc=0
run_zproj -u DEVELOPER_DIR CI=1 \
  PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  CPATH="/poison/cpath" \
  SDKROOT="/poison/sdkroot" \
  CCC_OVERRIDE_OPTIONS="#poison" \
  >"$TMP/k1_init.out" 2>"$TMP/k1_init.err" || rc=$?
c0="$(cat "$STATE_A/compile_count")"
if [ "$rc" -ne 0 ] || [ "$c0" -ne 1 ]; then
  fail "K1/K5/K6 initial build" "rc=$rc compile_count=$c0 err=$(cat "$TMP/k1_init.err")"
else
  # Steady-state repeat must HIT cache (compile_count stays 1).
  rc2=0
  run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
    >"$TMP/k1_hit.out" 2>"$TMP/k1_hit.err" || rc2=$?
  c_hit="$(cat "$STATE_A/compile_count")"

  # K1: Change SDK build version -> compile MUST rerun (compile_count becomes 2).
  printf '26B999\n' > "$STATE_A/sdk_build"
  rc3=0
  run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
    >"$TMP/k1_sdk.out" 2>"$TMP/k1_sdk.err" || rc3=$?
  c_sdk="$(cat "$STATE_A/compile_count")"

  # K1b: Change compiler version (32023.921 -> 32023.922) -> compile MUST rerun (compile_count becomes 3).
  printf '32023.922\n' > "$STATE_A/ver"
  printf '32023.922.6\n' > "$STATE_A/metallib_ver"
  rc4=0
  run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
    >"$TMP/k1_ver.out" 2>"$TMP/k1_ver.err" || rc4=$?
  c_ver="$(cat "$STATE_A/compile_count")"

  if [ "$rc2" -eq 0 ] && [ "$c_hit" -eq 1 ] && [ "$rc3" -eq 0 ] && [ "$c_sdk" -eq 2 ] && [ "$rc4" -eq 0 ] && [ "$c_ver" -eq 3 ]; then
    pass "K1 steady-state hits cache and changed SDK build / compiler version reruns compile"
  else
    fail "K1 cache hit/invalidation" "rc=$rc2/$rc3/$rc4 counts=$c0->$c_hit->$c_sdk->$c_ver"
  fi

  # K5: Parent CPATH, SDKROOT, CCC_OVERRIDE_OPTIONS absent from compile child env.
  if [ -f "$STATE_A/compile_env.log" ] \
     && ! grep -q '^CPATH=' "$STATE_A/compile_env.log" \
     && ! grep -q '^SDKROOT=' "$STATE_A/compile_env.log" \
     && ! grep -q '^CCC_OVERRIDE_OPTIONS=' "$STATE_A/compile_env.log" \
     && grep -Fq "DEVELOPER_DIR=$DEV_A" "$STATE_A/compile_env.log" \
     && grep -Fq "PATH=/usr/bin:/bin" "$STATE_A/compile_env.log"; then
    pass "K5 parent CPATH/SDKROOT/CCC_OVERRIDE_OPTIONS stripped from compile child env"
  else
    fail "K5 env allow-list" "env=$(cat "$STATE_A/compile_env.log" 2>/dev/null)"
  fi

  # K6: CI=1 with no exported DEVELOPER_DIR: SDK path under pinned dir & compile passes -isysroot.
  if [ -f "$STATE_A/compile_argv.log" ] \
     && grep -Fq -- "-isysroot $DEV_A/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk" "$STATE_A/compile_argv.log"; then
    pass "K6 CI=1 without DEVELOPER_DIR resolves pinned SDK and passes -isysroot to compile"
  else
    fail "K6 CI=1 pinned SDK / -isysroot" "argv=$(cat "$STATE_A/compile_argv.log" 2>/dev/null)"
  fi
fi

# ---------------------------------------------------------------------------
# K2: Same version string + unchanged metal shim:
#   (a) changed helper executable under InstalledDir -> reruns compile
#   (b) changed header under toolchain include dir -> reruns compile
# ---------------------------------------------------------------------------
c_before_k2="$(cat "$STATE_A/compile_count")"
cat > "$DEV_A/Toolchains/Metal.xctoolchain/usr/metal/32023/bin/air-opt" <<'SH'
#!/bin/sh
# helper-v2-changed-bytes-same-version
exit 0
SH
chmod 755 "$DEV_A/Toolchains/Metal.xctoolchain/usr/metal/32023/bin/air-opt"
rc_k2a=0
run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  >"$TMP/k2a.out" 2>"$TMP/k2a.err" || rc_k2a=$?
c_after_k2a="$(cat "$STATE_A/compile_count")"

printf '// mock metal_stdlib v2-changed-header\n' > "$DEV_A/Toolchains/Metal.xctoolchain/usr/metal/32023/lib/clang/32023/include/metal/metal_stdlib"
rc_k2b=0
run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  >"$TMP/k2b.out" 2>"$TMP/k2b.err" || rc_k2b=$?
c_after_k2b="$(cat "$STATE_A/compile_count")"

if [ "$rc_k2a" -eq 0 ] && [ "$c_after_k2a" -eq $((c_before_k2 + 1)) ] \
   && [ "$rc_k2b" -eq 0 ] && [ "$c_after_k2b" -eq $((c_before_k2 + 2)) ]; then
  pass "K2 same version & unchanged shim: InstalledDir exe change and include header change both rerun compile"
else
  fail "K2 InstalledDir / include manifest" "rc=$rc_k2a/$rc_k2b counts=$c_before_k2->$c_after_k2a->$c_after_k2b"
fi

# ---------------------------------------------------------------------------
# K3: Warm cache + unadmitted version -> build FAILS (cache hit still verifies).
# ---------------------------------------------------------------------------
printf '32023.1\n' > "$STATE_A/ver"
printf '32023.1.6\n' > "$STATE_A/metallib_ver"
rc_k3=0
run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  >"$TMP/k3.out" 2>"$TMP/k3.err" || rc_k3=$?
# Restore admitted version.
printf '32023.922\n' > "$STATE_A/ver"
printf '32023.922.6\n' > "$STATE_A/metallib_ver"
if [ "$rc_k3" -ne 0 ] && grep -Fq "not in admitted pins.tsv list" "$TMP/k3.err"; then
  pass "K3 warm cache + unadmitted version fails closed (step 1 verifies every build)"
else
  fail "K3 warm cache verification" "rc=$rc_k3 err=$(cat "$TMP/k3.err" 2>/dev/null)"
fi

# ---------------------------------------------------------------------------
# K4: Fake metal crashes / prints unknown diagnostic on probe -> FAILS CLOSED,
# and a subsequent good run succeeds with fmetal_math_mode (never cached fallback).
# ---------------------------------------------------------------------------
# Bump SDK build so probes actually run fresh (base record changes).
printf '26B404\n' > "$STATE_A/sdk_build"
printf 'crash\n' > "$STATE_A/probe_mode"
rc_k4a=0
run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  >"$TMP/k4a.out" 2>"$TMP/k4a.err" || rc_k4a=$?

printf 'unknown_diag\n' > "$STATE_A/probe_mode"
rc_k4b=0
run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  >"$TMP/k4b.out" 2>"$TMP/k4b.err" || rc_k4b=$?

# Now restore good probe mode on the SAME base record: must run probes & compile with -fmetal-math-mode=safe!
printf 'ok\n' > "$STATE_A/probe_mode"
: > "$STATE_A/compile_argv.log"
rc_k4c=0
run_zproj -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  >"$TMP/k4c.out" 2>"$TMP/k4c.err" || rc_k4c=$?

if [ "$rc_k4a" -ne 0 ] && [ "$rc_k4b" -ne 0 ] && [ "$rc_k4c" -eq 0 ] \
   && grep -Fq -- "-fmetal-math-mode=safe" "$STATE_A/compile_argv.log" \
   && ! grep -Fq -- "-fno-fast-math" "$STATE_A/compile_argv.log"; then
  pass "K4 probe crash and unknown diagnostic fail closed and never cache legacy_fast_math fallback"
else
  fail "K4 probe fault fail-closed" "rc=$rc_k4a/$rc_k4b/$rc_k4c argv=$(cat "$STATE_A/compile_argv.log" 2>/dev/null) err=$(cat "$TMP/k4a.err" "$TMP/k4b.err" "$TMP/k4c.err" 2>/dev/null)"
fi

# ---------------------------------------------------------------------------
# K7: metallib at another version fails verification (rc=1).
# ---------------------------------------------------------------------------
printf '32023.921.6\n' > "$STATE_A/metallib_ver"
rc_k7=0
env -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  bash "$FX_CI/fetch-pinned.sh" --verify-only metal-toolchain \
  >"$TMP/k7.out" 2>"$TMP/k7.err" || rc_k7=$?
printf '32023.922.6\n' > "$STATE_A/metallib_ver"
if [ "$rc_k7" -ne 0 ] && grep -Fq "metallib" "$TMP/k7.err"; then
  pass "K7 metallib at another version fails fetch-pinned verification"
else
  fail "K7 metallib sibling version check" "rc=$rc_k7 out=$(cat "$TMP/k7.out" 2>/dev/null) err=$(cat "$TMP/k7.err" 2>/dev/null)"
fi

# ---------------------------------------------------------------------------
# K8: Two Step 1 runs on unchanged toolchain write byte-identical records,
# both WITHOUT a reuse cache and WITH a warm reuse cache.
# ---------------------------------------------------------------------------
rec_cold="$TMP/k8_cold.txt"
rec_warm1="$TMP/k8_warm1.txt"
rec_warm2="$TMP/k8_warm2.txt"
k8_cache="$TMP/k8_cache.tsv"
rc8a=0; rc8b=0; rc8c=0
env -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  "$QS_AOT" --identity "$rec_cold" "$FX_CI/fetch-pinned.sh" \
  >"$TMP/k8a.out" 2>"$TMP/k8a.err" || rc8a=$?
env -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  "$QS_AOT" --identity "$rec_warm1" "$FX_CI/fetch-pinned.sh" --hash-cache "$k8_cache" \
  >"$TMP/k8b.out" 2>"$TMP/k8b.err" || rc8b=$?
env -u DEVELOPER_DIR CI=1 PATH="$DEV_A/usr/bin:/usr/bin:/bin" \
  "$QS_AOT" --identity "$rec_warm2" "$FX_CI/fetch-pinned.sh" --hash-cache "$k8_cache" \
  >"$TMP/k8c.out" 2>"$TMP/k8c.err" || rc8c=$?
if [ "$rc8a" -eq 0 ] && [ "$rc8b" -eq 0 ] && [ "$rc8c" -eq 0 ] \
   && [ -s "$rec_cold" ] && [ -s "$k8_cache" ] \
   && cmp -s "$rec_cold" "$rec_warm1" \
   && cmp -s "$rec_warm1" "$rec_warm2"; then
  pass "K8 Step 1 writes byte-identical records with and without warm reuse cache"
else
  fail "K8 deterministic record" "rc=$rc8a/$rc8b/$rc8c err=$(cat "$TMP/k8a.err" "$TMP/k8b.err" "$TMP/k8c.err" 2>/dev/null)"
fi

echo "Toolchain-identity gates (K1-K8): ${PASS} passed, ${FAIL} failed"
[ "$FAIL" -eq 0 ]
