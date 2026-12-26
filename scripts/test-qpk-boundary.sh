#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CLI contract tests for `qpk` process boundary: one declaration, one writer (qpk-boundary; #695, #823).
# Verifies lossless endpoint/device propagation across nested `qpk run`, `QPK_OUTPUT_KEYS` stripping,
# adapter reserved-key refusals, and build-env isolation (D5).
set -euo pipefail

repo_root=$(cd "$(dirname "$0")/.." && pwd)
# shellcheck source=scripts/ci/test-lib.sh
source "$repo_root/scripts/ci/test-lib.sh"

qpk=${1:-$repo_root/zig-out/bin/qpk}
if [ ! -x "$qpk" ]; then
    echo "FAIL: qpk binary not found or not executable at $qpk" >&2
    exit 1
fi
qpk=$(cd "$(dirname "$qpk")" && pwd)/$(basename "$qpk")

work=$(mktemp -d)
trap 'chmod -R u+rwx "$work" 2>/dev/null || true; rm -rf "$work"' EXIT

mkdir -p "$work/home" "$work/qpk-home" "$work/bin"
ln -sf "$qpk" "$work/bin/qpk"

BASE_PATH="$work/bin:$PATH"
BASE_HOME="$work/home"
BASE_QPK_HOME="$work/qpk-home"

pass_count=0
fail_count=0

note_pass() {
    pass_count=$((pass_count + 1))
}

note_fail() {
    echo "FAIL [$1]: $2" >&2
    if [ -f "$work/out.log" ]; then
        sed 's/^/  | /' "$work/out.log" >&2
    fi
    fail_count=$((fail_count + 1))
}

# Run a command in a clean environment (only HOME, QUICKPACK_HOME, PATH plus caller overrides).
clean_run() {
    local dir=$1
    shift
    (
        cd "$dir"
        env -i HOME="$BASE_HOME" QUICKPACK_HOME="$BASE_QPK_HOME" PATH="$BASE_PATH" "$@"
    ) >"$work/out.log" 2>&1
}

expect_ok() {
    local id=$1
    local dir=$2
    shift 2
    local rc=0
    clean_run "$dir" "$@" || rc=$?
    if [ "$rc" -ne 0 ]; then
        note_fail "$id" "expected exit 0, got $rc (cmd: $*)"
        return 0
    fi
    note_pass
}

expect_fail() {
    local id=$1
    local needle=$2
    local dir=$3
    shift 3
    local rc=0
    clean_run "$dir" "$@" || rc=$?
    if [ "$rc" -eq 0 ]; then
        note_fail "$id" "expected non-zero exit, got 0 (cmd: $*)"
        return 0
    fi
    if [ -n "$needle" ] && ! grep -Fq -- "$needle" "$work/out.log"; then
        note_fail "$id" "expected '$needle' in output"
        return 0
    fi
    note_pass
}

make_pkg() {
    local dir=$1
    local name=$2
    local build_cmd=${3:-}
    mkdir -p "$dir/src"
    printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' >"$dir/LICENSE"
    printf 'int %s(void) { return 0; }\n' "$name" >"$dir/src/lib.c"
    cat >"$dir/quickpack.yaml" <<YAML
package:
  name: $name
  version: 1.0.0
  kind: lib
  license: MIT
YAML
    if [ -n "$build_cmd" ]; then
        cat >>"$dir/quickpack.yaml" <<YAML
entrypoints:
  default:
    library: src/lib.c
    build: '$build_cmd'
YAML
    fi
}

# ── Shared fixtures ──────────────────────────────────────────────────────────
make_pkg "$work/pkg-alpha" alpha
make_pkg "$work/pkg-beta" beta

cat >"$work/spark.yaml" <<'YAML'
schema_version: 1
device_id: spark-1
vendor: nvidia
os: linux
arch: x86_64
gpu_family: sm121
endpoints: [cuda]
features: [fp8]
YAML

cat >"$work/multi.yaml" <<'YAML'
schema_version: 1
device_id: multi-box
vendor: apple
os: macos
arch: arm64
endpoints: [metal, cpu]
YAML

cat >"$work/apple10.yaml" <<'YAML'
schema_version: 1
device_id: m5-box
vendor: apple
arch: arm64
os: macos
gpu_family: apple10
endpoints: [metal]
features: [metal4, nax_int8, nax_bf16, simdgroup_matrix]
YAML

cat >"$work/m4.yaml" <<'YAML'
schema_version: 1
device_id: m4-box
vendor: apple
os: macos
arch: arm64
gpu_family: apple9
endpoints: [metal]
features: [simdgroup_matrix]
YAML

cat >"$work/split-id.yaml" <<'YAML'
schema_version: 1
name: foo-box
chip: foo-chip
device_id: bar-id
vendor: nvidia
os: linux
arch: x86_64
endpoints: [cuda]
YAML

cat >"$work/anon.yaml" <<'YAML'
schema_version: 1
vendor: nvidia
os: linux
arch: x86_64
endpoints: [cuda]
YAML

cat >"$work/acme.yaml" <<'YAML'
schema_version: 1
device_id: acme/gpu
vendor: nvidia
os: linux
arch: x86_64
endpoints: [cuda]
YAML

cat >"$work/pref-ep.yaml" <<'YAML'
schema_version: 1
device_id: pref-box
vendor: nvidia
os: linux
arch: x86_64
endpoints: [cuda, cpu]
overrides:
  QUICKSILVER_ENDPOINT: cuda
  BUILD_TAG: ignored-profile-override
YAML

# ── B01: --endpoint exported to nested qpk install --frozen + pre/post hooks ─
p="$work/b01"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b01-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
scripts:
  preci: 'printf "%s\n" "\${QUICKSILVER_ENDPOINT-unset}" > pre.txt'
  ci: 'qpk install --frozen'
  postci: 'printf "%s\n" "\${QUICKSILVER_ENDPOINT-unset}" > post.txt'
YAML
expect_ok "B01-lock" "$p" "$qpk" lock --endpoint cpu
expect_ok "B01-install" "$p" "$qpk" install --frozen --endpoint cpu
expect_ok "B01-run" "$p" "$qpk" run --endpoint cpu ci
if [ "$(cat "$p/pre.txt" 2>/dev/null || true)" = "cpu" ] && [ "$(cat "$p/post.txt" 2>/dev/null || true)" = "cpu" ]; then
    note_pass
else
    note_fail "B01-hooks" "expected QUICKSILVER_ENDPOINT=cpu in pre/post hooks, got pre='$(cat "$p/pre.txt" 2>/dev/null || true)' post='$(cat "$p/post.txt" 2>/dev/null || true)'"
fi

# ── B02: stale inherited QUICKSILVER_ENDPOINT replaced by --endpoint ─────────
p="$work/b02"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b02-app
  version: 0.1.0
entrypoints:
  cpu:
    library: libcpu.so
  metal:
    library: libmetal.dylib
scripts:
  ci: 'qpk resolve > resolved.txt'
YAML
if clean_run "$p" QUICKSILVER_ENDPOINT=metal "$qpk" run --endpoint cpu ci && grep -Fq "endpoint: cpu" "$p/resolved.txt" && grep -Fq "library: libcpu.so" "$p/resolved.txt"; then
    note_pass
else
    note_fail "B02" "expected child to resolve cpu over stale QUICKSILVER_ENDPOINT=metal, got: $(cat "$p/resolved.txt" 2>/dev/null || true)"
fi

# ── B04: profile endpoint from --device spark.yaml survives into nested qpk ──
p="$work/b04"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b04-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
scripts:
  ci: 'qpk install --frozen'
YAML
expect_ok "B04-lock" "$p" "$qpk" lock --device "$work/spark.yaml"
expect_ok "B04-install" "$p" "$qpk" install --frozen --device "$work/spark.yaml"
expect_ok "B04-run" "$p" "$qpk" run --device "$work/spark.yaml" ci

# ── B06: --endpoint cpu overrides inherited QPK_DEVICE with [metal, cpu] ─────
p="$work/b06"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b06-app
  version: 0.1.0
entrypoints:
  metal:
    library: libmetal.dylib
  cpu:
    library: libcpu.so
scripts:
  ci: 'qpk resolve > resolved.txt'
YAML
if clean_run "$p" QPK_DEVICE="$work/multi.yaml" "$qpk" run --endpoint cpu ci && grep -Fq "endpoint: cpu" "$p/resolved.txt" && grep -Fq "library: libcpu.so" "$p/resolved.txt"; then
    note_pass
else
    note_fail "B06" "expected child to resolve cpu with --endpoint cpu + inherited QPK_DEVICE, got: $(cat "$p/resolved.txt" 2>/dev/null || true)"
fi

# ── B07: nested qpk verify enforces parent --endpoint (consequence row) ──────
p="$work/b07"
mkdir -p "$p/sub"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b07-parent
  version: 0.1.0
scripts:
  ci: 'cd sub && qpk verify'
YAML
cat >"$p/sub/quickpack.yaml" <<YAML
package:
  name: b07-sub
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
YAML
expect_ok "B07-lock" "$p/sub" "$qpk" lock
expect_ok "B07-install" "$p/sub" "$qpk" install
expect_fail "B07-nested-verify" "NoSectionForBackend" "$p" "$qpk" run --device "$work/spark.yaml" --endpoint cuda ci

# ── B10 & B11: --device file travels via QPK_DEVICE + QPK_DEVICE_ID ──────────
p="$work/b10"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b10-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
scripts:
  check: 'printf "DEV=%s ID=%s\n" "\${QPK_DEVICE-unset}" "\${QPK_DEVICE_ID-unset}" > env.txt && qpk install --frozen'
YAML
expect_ok "B10-lock" "$p" "$qpk" lock --device "$work/apple10.yaml"
expect_ok "B10-install" "$p" "$qpk" install --frozen --device "$work/apple10.yaml"
if clean_run "$p" "$qpk" run --device "$work/apple10.yaml" check \
    && grep -Fxq "DEV=$work/apple10.yaml ID=m5-box" "$p/env.txt"; then
    note_pass
else
    note_fail "B10" "profile fields lost in child: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B11: path given via QPK_DEVICE env survives round-trip ───────────────────
p="$work/b11"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b11-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
scripts:
  ci: 'printf "DEV=%s ID=%s\n" "\${QPK_DEVICE-unset}" "\${QPK_DEVICE_ID-unset}" > env.txt && qpk install --frozen'
YAML
expect_ok "B11-lock" "$p" QPK_DEVICE="$work/spark.yaml" "$qpk" lock
expect_ok "B11-install" "$p" QPK_DEVICE="$work/spark.yaml" "$qpk" install --frozen
if clean_run "$p" QPK_DEVICE="$work/spark.yaml" "$qpk" run ci \
    && grep -Fxq "DEV=$work/spark.yaml ID=spark-1" "$p/env.txt"; then
    note_pass
else
    note_fail "B11" "QPK_DEVICE=<file> failed round trip: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B12: --device apple-m4 replaces stale inherited QPK_DEVICE file ──────────
p="$work/b12"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b12-app
  version: 0.1.0
scripts:
  ci: 'printf "DEV=%s ID=%s EP=%s\n" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${QPK_ENDPOINT-unset}" > env.txt'
YAML
if clean_run "$p" QPK_DEVICE="$work/spark.yaml" "$qpk" run --device apple-m4 ci \
    && grep -Fxq "DEV=apple-m4 ID=apple-m4 EP=metal" "$p/env.txt"; then
    note_pass
else
    note_fail "B12" "stale QPK_DEVICE leaked into child: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B14: profile with device != device_id preserves both fields ──────────────
p="$work/b14"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b14-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
scripts:
  ci: 'printf "DEV=%s ID=%s\n" "\${QPK_DEVICE-unset}" "\${QPK_DEVICE_ID-unset}" > env.txt && qpk install --frozen'
YAML
expect_ok "B14-lock" "$p" "$qpk" lock --device "$work/split-id.yaml"
expect_ok "B14-install" "$p" "$qpk" install --frozen --device "$work/split-id.yaml"
if clean_run "$p" "$qpk" run --device "$work/split-id.yaml" ci \
    && grep -Fxq "DEV=$work/split-id.yaml ID=bar-id" "$p/env.txt"; then
    note_pass
else
    note_fail "B14-flag" "split device/device_id drifted via --device: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi
if clean_run "$p" QPK_DEVICE="$work/split-id.yaml" "$qpk" run ci \
    && grep -Fxq "DEV=$work/split-id.yaml ID=bar-id" "$p/env.txt"; then
    note_pass
else
    note_fail "B14-env" "split device/device_id drifted via QPK_DEVICE: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B15: id-less profile clears stale inherited QPK_DEVICE_ID ────────────────
p="$work/b15"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b15-app
  version: 0.1.0
scripts:
  ci: 'printf "DEV=%s ID=%s\n" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" > env.txt'
YAML
if clean_run "$p" QPK_DEVICE=old QPK_DEVICE_ID=old "$qpk" run --device "$work/anon.yaml" ci \
    && grep -Fxq "DEV=$work/anon.yaml ID=unset" "$p/env.txt"; then
    note_pass
else
    note_fail "B15" "stale QPK_DEVICE=old survived anon.yaml: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B16: profile whose device_id contains '/' is never read as a path ────────
p="$work/b16"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b16-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
scripts:
  ci: 'printf "DEV=%s ID=%s\n" "\${QPK_DEVICE-unset}" "\${QPK_DEVICE_ID-unset}" > env.txt && qpk install'
YAML
expect_ok "B16-lock" "$p" "$qpk" lock --device "$work/acme.yaml"
expect_ok "B16-install" "$p" "$qpk" install --frozen --device "$work/acme.yaml"
if clean_run "$p" "$qpk" run --device "$work/acme.yaml" ci \
    && grep -Fxq "DEV=$work/acme.yaml ID=acme/gpu" "$p/env.txt"; then
    note_pass
else
    note_fail "B16" "device_id with '/' failed in nested qpk: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B17: relative QPK_DEVICE profile path survives cd in script ──────────────
p="$work/b17"
mkdir -p "$p/profiles" "$p/sub"
cp "$work/spark.yaml" "$p/profiles/spark.yaml"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b17-app
  version: 0.1.0
scripts:
  subcheck: 'cd sub && qpk resolve > resolved.txt'
YAML
cat >"$p/sub/quickpack.yaml" <<'YAML'
package:
  name: b17-sub
  version: 0.1.0
entrypoints:
  cuda:
    library: libcuda.so
YAML
if clean_run "$p" QPK_DEVICE="profiles/spark.yaml" "$qpk" run subcheck \
    && grep -Fq "endpoint: cuda" "$p/sub/resolved.txt"; then
    note_pass
else
    note_fail "B17" "relative profile path broke after cd sub: $(cat "$p/sub/resolved.txt" 2>/dev/null || true)"
fi

# ── B26 & D4a: profile overrides.QUICKSILVER_ENDPOINT is pref; overrides not exported ──
p="$work/b26"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b26-app
  version: 0.1.0
scripts:
  dump: 'printf "QPK_EP=%s QS_EP=%s TAG=%s\n" "${QPK_ENDPOINT-unset}" "${QUICKSILVER_ENDPOINT-unset}" "${BUILD_TAG-unset}" > out.txt'
YAML
if clean_run "$p" "$qpk" run --device "$work/pref-ep.yaml" dump \
    && grep -Fxq "QPK_EP=cuda QS_EP=unset TAG=unset" "$p/out.txt"; then
    note_pass
else
    note_fail "D4a-profile-pref" "expected QPK_EP=cuda QS_EP=unset TAG=unset, got: $(cat "$p/out.txt" 2>/dev/null || true)"
fi
if clean_run "$p" "$qpk" run --device "$work/pref-ep.yaml" --endpoint cpu dump \
    && grep -Fxq "QPK_EP=cpu QS_EP=cpu TAG=unset" "$p/out.txt"; then
    note_pass
else
    note_fail "D4a-profile-override-flag" "expected QPK_EP=cpu QS_EP=cpu TAG=unset, got: $(cat "$p/out.txt" 2>/dev/null || true)"
fi

# ── B28: adapter env refuses reserved keys at load time ──────────────────────
p="$work/b28"
mkdir -p "$p"
for rkey in QUICKSILVER_ENDPOINT QPK_ENDPOINT QPK_DEVICE QPK_DEVICE_ID QUICKPACK_HOME QPK_OUTPUT_KEYS; do
    cat >"$p/quickpack.yaml" <<YAML
package:
  name: b28-inline
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
    adapter:
      kind: cmake
      env:
        $rkey: bad
YAML
    expect_fail "B28-inline-$rkey" "ReservedOutputKey" "$p" "$qpk" list
done
cat >"$p/bad-adapter.yaml" <<'YAML'
kind: cmake
env:
  QUICKSILVER_ENDPOINT: cuda
YAML
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b28-file
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
    adapter: bad-adapter.yaml
YAML
expect_fail "B28-file" "ReservedOutputKey" "$p" "$qpk" lock

# ── B30 & D3a: nested run declaring differently strips parent dep outputs ────
p="$work/b30"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b30-app
  version: 0.1.0
licenses:
  check: false
libs:
  cudalib:
    source: path
    path: $work/pkg-alpha
    endpoints: [cuda]
scripts:
  outer: 'qpk run --device $work/multi.yaml --endpoint cpu inner'
  inner: 'printf "DEP=%s EP=%s\n" "\${QPK_LIB_CUDALIB-unset}" "\${QPK_ENDPOINT-unset}" > inner.txt'
YAML
if clean_run "$p" "$qpk" run --device "$work/spark.yaml" outer \
    && grep -Fxq "DEP=unset EP=cpu" "$p/inner.txt"; then
    note_pass
else
    note_fail "B30" "stale parent outputs leaked into redeclared child: $(cat "$p/inner.txt" 2>/dev/null || true)"
fi

# ── B32: nested qpk run lock check succeeds with --device file ───────────────
p="$work/b32"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b32-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
scripts:
  outer: 'qpk run inner'
  inner: 'echo ok > inner.txt'
YAML
expect_ok "B32-lock" "$p" "$qpk" lock --device "$work/spark.yaml"
expect_ok "B32-install" "$p" "$qpk" install --frozen --device "$work/spark.yaml"
if clean_run "$p" "$qpk" run --device "$work/spark.yaml" outer \
    && grep -Fq "ok" "$p/inner.txt"; then
    note_pass
else
    note_fail "B32-run" "nested qpk run failed lock check"
fi

# ── B33: nested qpk remove preserves declared target in quickpack.lock ───────
p="$work/b33"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b33-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
  beta:
    source: path
    path: $work/pkg-beta
scripts:
  cleanup: 'qpk remove beta'
YAML
expect_ok "B33-lock" "$p" "$qpk" lock --device "$work/spark.yaml"
expect_ok "B33-install" "$p" "$qpk" install --frozen --device "$work/spark.yaml"
expect_ok "B33-nested-remove" "$p" "$qpk" run --device "$work/spark.yaml" cleanup
expect_ok "B33-frozen-after" "$p" "$qpk" install --frozen --device "$work/spark.yaml"

# ── B43: top-level qpk remove with flags preserves lock (#669 guard) ─────────
p="$work/b43"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b43-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
  beta:
    source: path
    path: $work/pkg-beta
YAML
expect_ok "B43-lock" "$p" "$qpk" lock --device "$work/spark.yaml"
expect_ok "B43-remove" "$p" "$qpk" remove beta --device "$work/spark.yaml"
expect_ok "B43-frozen-after" "$p" "$qpk" install --frozen --device "$work/spark.yaml"

# ── B35 & D5: builds get NO target variables and NO profile overrides ────────
p="$work/b35"
mkdir -p "$p"
build_out="$p/build-env.txt"
make_pkg "$work/pkg-builder" builder "env > $build_out"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b35-app
  version: 0.1.0
licenses:
  check: false
libs:
  builder:
    source: path
    path: $work/pkg-builder
scripts:
  nested_build: 'qpk approve builder && qpk install --allow-builds'
YAML
expect_ok "B35-lock" "$p" "$qpk" lock --device "$work/pref-ep.yaml"
expect_ok "B35-install" "$p" "$qpk" install --frozen --device "$work/pref-ep.yaml"
expect_ok "B34-36-nested-build" "$p" "$qpk" run --device "$work/pref-ep.yaml" nested_build
if [ -f "$build_out" ] \
    && ! grep -Eq '^(QUICKSILVER_ENDPOINT|QPK_ENDPOINT|QPK_DEVICE|QPK_DEVICE_ID|QPK_OUTPUT_KEYS|BUILD_TAG)=' "$build_out"; then
    note_pass
else
    note_fail "B35-B36-D5" "build env violated D5: $(cat "$build_out" 2>/dev/null || true)"
fi

# ── D1: script intentionally overriding env var or flag still works ──────────
p="$work/d1"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: d1-app
  version: 0.1.0
entrypoints:
  cuda:
    library: libcuda.so
  metal:
    library: libmetal.dylib
  cpu:
    library: libcpu.so
scripts:
  override_ep: 'QUICKSILVER_ENDPOINT=cpu qpk resolve > resolved.txt'
  override_dev_flag: 'qpk resolve --device apple-m4 > resolved_dev.txt'
YAML
if clean_run "$p" "$qpk" run --device "$work/pref-ep.yaml" --endpoint cuda override_ep && grep -Fq "endpoint: cpu" "$p/resolved.txt"; then
    note_pass
else
    note_fail "D1-script-override-ep" "script override QUICKSILVER_ENDPOINT=cpu did not take effect: $(cat "$p/resolved.txt" 2>/dev/null || true)"
fi
if clean_run "$p" "$qpk" run --device "$work/spark.yaml" override_dev_flag && grep -Fq "endpoint: metal" "$p/resolved_dev.txt"; then
    note_pass
else
    note_fail "D2-flag-overrides-env" "nested --device flag did not override inherited QPK_DEVICE: $(cat "$p/resolved_dev.txt" 2>/dev/null || true)"
fi

# ── F8 (#826): nested qpk inside qpk run with --device <catalog id> and with no flags ──
p="$work/f8-catalog-id"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: f8-catalog-app
  version: 0.1.0
scripts:
  outer: 'printf "P_EP=%s P_DEV=%s P_ID=%s\n" "${QPK_ENDPOINT-unset}" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" > parent.txt && qpk list > list.txt 2>&1 && qpk run inner'
  inner: 'printf "C_EP=%s C_DEV=%s C_ID=%s\n" "${QPK_ENDPOINT-unset}" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" > child.txt'
YAML
if clean_run "$p" "$qpk" run --device apple-m4 outer \
    && grep -Fxq "P_EP=metal P_DEV=apple-m4 P_ID=apple-m4" "$p/parent.txt" \
    && grep -Fxq "C_EP=metal C_DEV=apple-m4 C_ID=apple-m4" "$p/child.txt" \
    && ! grep -Fq "UnknownDeviceId" "$p/list.txt"; then
    note_pass
else
    note_fail "F8a-nested-catalog-id" "nested qpk with --device <catalog id> drifted: parent='$(cat "$p/parent.txt" 2>/dev/null || true)' child='$(cat "$p/child.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)'"
fi

# Non-Apple nested catalog id with QPK_TARGET_OS/ARCH carried through child env only (no prompt, no disk write).
p="$work/f8-nested-nvidia"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: f8-nvidia-app
  version: 0.1.0
scripts:
  outer: 'printf "P_EP=%s P_DEV=%s P_ID=%s P_OS=%s P_ARCH=%s\n" "${QPK_ENDPOINT-unset}" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${QPK_TARGET_OS-unset}" "${QPK_TARGET_ARCH-unset}" > parent.txt && qpk list > list.txt 2>&1 && qpk run inner'
  inner: 'printf "C_EP=%s C_DEV=%s C_ID=%s C_OS=%s C_ARCH=%s\n" "${QPK_ENDPOINT-unset}" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${QPK_TARGET_OS-unset}" "${QPK_TARGET_ARCH-unset}" > child.txt'
YAML
if clean_run "$p" QPK_DEVICE=nvidia-rtx-3090 QPK_TARGET_OS=linux QPK_TARGET_ARCH=x86_64 "$qpk" run outer \
    && grep -Fxq "P_EP=cuda P_DEV=nvidia-rtx-3090 P_ID=nvidia-rtx-3090 P_OS=linux P_ARCH=x86_64" "$p/parent.txt" \
    && grep -Fxq "C_EP=cuda C_DEV=nvidia-rtx-3090 C_ID=nvidia-rtx-3090 C_OS=linux C_ARCH=x86_64" "$p/child.txt" \
    && ! grep -Fq "UnknownDeviceId" "$p/list.txt"; then
    note_pass
else
    note_fail "F8c-nested-nvidia-env-os-arch" "nested non-Apple qpk with QPK_TARGET_OS/ARCH drifted: parent='$(cat "$p/parent.txt" 2>/dev/null || true)' child='$(cat "$p/child.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)'"
fi

# Non-Apple nested catalog id with carried QPK_TARGET_OS/QPK_TARGET_ARCH in child env only:
p="$work/f8-nested-non-apple"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: f8-cuda-app
  version: 0.1.0
scripts:
  outer: 'printf "P_EP=%s P_DEV=%s P_ID=%s P_OS=%s P_ARCH=%s\n" "${QPK_ENDPOINT-unset}" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${QPK_TARGET_OS-unset}" "${QPK_TARGET_ARCH-unset}" > parent.txt && qpk list > list.txt 2>&1 && qpk run inner'
  inner: 'printf "C_EP=%s C_DEV=%s C_ID=%s C_OS=%s C_ARCH=%s\n" "${QPK_ENDPOINT-unset}" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${QPK_TARGET_OS-unset}" "${QPK_TARGET_ARCH-unset}" > child.txt'
YAML
if clean_run "$p" QPK_DEVICE=nvidia-rtx-3090 QPK_TARGET_OS=linux QPK_TARGET_ARCH=x86_64 "$qpk" run outer \
    && grep -Fxq "P_EP=cuda P_DEV=nvidia-rtx-3090 P_ID=nvidia-rtx-3090 P_OS=linux P_ARCH=x86_64" "$p/parent.txt" \
    && grep -Fxq "C_EP=cuda C_DEV=nvidia-rtx-3090 C_ID=nvidia-rtx-3090 C_OS=linux C_ARCH=x86_64" "$p/child.txt" \
    && ! grep -Fq "UnknownDeviceId" "$p/list.txt"; then
    note_pass
else
    note_fail "F8c-nested-non-apple-catalog-id" "nested non-Apple catalog id drifted: parent='$(cat "$p/parent.txt" 2>/dev/null || true)' child='$(cat "$p/child.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)'"
fi

p="$work/f8-live-no-flags"
mkdir -p "$p/f8dep-src"
printf 'MIT License\nPermission is hereby granted, free of charge, without restriction.\n' >"$p/f8dep-src/LICENSE"
printf 'f8-ok\n' >"$p/f8dep-src/data.txt"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: f8-live-app
  version: 0.1.0
libs:
  f8dep:
    source: path
    path: ./f8dep-src
scripts:
  outer: 'printf "%s\n" "${QPK_ENDPOINT-unset}" > parent_ep.txt && printf "%s\n" "${QPK_DEVICE-unset}" > parent_dev.txt && qpk list > list.txt 2>&1 && qpk install --frozen > frozen.txt 2>&1 && qpk run inner'
  inner: 'printf "%s\n" "${QPK_ENDPOINT-unset}" > child_ep.txt && printf "%s\n" "${QPK_DEVICE-unset}" > child_dev.txt'
YAML
if clean_run "$p" "$qpk" lock \
    && clean_run "$p" "$qpk" install --frozen \
    && clean_run "$p" "$qpk" run outer \
    && test "$(cat "$p/parent_dev.txt")" = "unset" \
    && test "$(cat "$p/child_dev.txt")" = "unset" \
    && test -n "$(cat "$p/parent_ep.txt")" \
    && test "$(cat "$p/parent_ep.txt")" != "unset" \
    && test "$(cat "$p/parent_ep.txt")" = "$(cat "$p/child_ep.txt")" \
    && ! grep -Fq "UnknownDeviceId" "$p/list.txt"; then
    note_pass
else
    note_fail "F8b-nested-no-flags" "nested qpk with no flags drifted: p_ep='$(cat "$p/parent_ep.txt" 2>/dev/null || true)' c_ep='$(cat "$p/child_ep.txt" 2>/dev/null || true)' p_dev='$(cat "$p/parent_dev.txt" 2>/dev/null || true)' c_dev='$(cat "$p/child_dev.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)' frozen='$(cat "$p/frozen.txt" 2>/dev/null || true)'"
fi

echo "qpk-boundary tests: $pass_count passed, $fail_count failed"
if [ "$fail_count" -ne 0 ]; then
    exit 1
fi
