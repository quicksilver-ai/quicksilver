#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# CLI contract tests for `qpk` process boundary: one declaration, one writer (qpk-boundary rev 2.1; #695).
# Covers all 27 FAIL rows in paths.tsv (except B29/B34 PATH parts explicitly out of scope) plus B43,
# B18 repeat-recipe guard, `qpk verify` classify guard, D1-D5, and #688 NAX strip compatibility.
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
trap 'rm -rf "$work"' EXIT

mkdir -p "$work/home" "$work/qpk-home" "$work/bin"
ln -sf "$qpk" "$work/bin/qpk"

BASE_PATH="$work/bin:$PATH"
BASE_HOME="$work/home"
BASE_QPK_HOME="$work/qpk-home"

case "$(uname -s)" in
    Darwin) DEFAULT_EP=metal ;;
    *) DEFAULT_EP=cpu ;;
esac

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
make_pkg "$work/pkg-override" alpha

cat >"$work/spark.yaml" <<'YAML'
schema_version: 1
device_id: spark-1
vendor: nvidia
gpu_family: sm121
endpoints: [cuda]
features: [fp8]
YAML

cat >"$work/multi.yaml" <<'YAML'
schema_version: 1
device_id: multi-box
vendor: apple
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
endpoints: [cuda]
YAML

cat >"$work/anon.yaml" <<'YAML'
schema_version: 1
vendor: nvidia
endpoints: [cuda]
YAML

cat >"$work/acme.yaml" <<'YAML'
schema_version: 1
device_id: acme/gpu
vendor: nvidia
endpoints: [cuda]
YAML

cat >"$work/pref-ep.yaml" <<'YAML'
schema_version: 1
device_id: pref-box
vendor: nvidia
endpoints: [cuda, cpu]
overrides:
  QUICKSILVER_ENDPOINT: cuda
  BUILD_TAG: ok
YAML

cat >"$work/rec-cuda.yaml" <<'YAML'
recipe:
  name: rec-cuda
target:
  endpoint: cuda
env:
  REC_TAG: "yes"
YAML

cat >"$work/rec-apple10.yaml" <<'YAML'
recipe:
  name: rec-apple10
target:
  endpoint: metal
  gpu_family: apple10
  required_features: [simdgroup_matrix]
env:
  APPLE10_ACTIVE: "1"
YAML

cat >"$work/rec-m4.yaml" <<'YAML'
recipe:
  name: rec-m4
target:
  device_id: m4-box
  vendor: apple
  gpu_family: apple9
env:
  M4_ACTIVE: "1"
YAML

cat >"$work/rec-spark-id.yaml" <<'YAML'
recipe:
  name: rec-spark-id
target:
  device_id: nvidia-rtx-3090
env:
  SPARK_ID_ACTIVE: "1"
YAML

cat >"$work/rec-old-id.yaml" <<'YAML'
recipe:
  name: rec-old-id
target:
  device_id: old
env:
  OLD_ACTIVE: "1"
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
expect_ok "B04-run" "$p" "$qpk" run --device "$work/spark.yaml" ci

# ── B06: --endpoint cpu overrides inherited QPK_DEVICE_FILE with [metal, cpu] ─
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
if clean_run "$p" QPK_DEVICE_FILE="$work/multi.yaml" "$qpk" run --endpoint cpu ci && grep -Fq "endpoint: cpu" "$p/resolved.txt" && grep -Fq "library: libcpu.so" "$p/resolved.txt"; then
    note_pass
else
    note_fail "B06" "expected child to resolve cpu with --endpoint cpu + inherited QPK_DEVICE_FILE, got: $(cat "$p/resolved.txt" 2>/dev/null || true)"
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
expect_fail "B07-nested-verify" "ResolutionDrift" "$p" "$qpk" run --device "$work/spark.yaml" --endpoint cuda ci

# ── B10 & D2 outputs: --device apple10.yaml keeps profile fields in child ────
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
  check: 'printf "DEV=%s ID=%s FILE=%s\n" "\${QPK_DEVICE-unset}" "\${QPK_DEVICE_ID-unset}" "\${QPK_DEVICE_FILE-unset}" > env.txt && qpk list > list.txt 2>&1 && qpk install --frozen'
YAML
expect_ok "B10-lock" "$p" "$qpk" lock --device "$work/apple10.yaml" --recipe "$work/rec-apple10.yaml"
if clean_run "$p" "$qpk" run --device "$work/apple10.yaml" --recipe "$work/rec-apple10.yaml" check \
    && grep -Fq "DEV=unset ID=m5-box FILE=$work/apple10.yaml" "$p/env.txt" \
    && grep -Fq "Active recipes: rec-apple10" "$p/list.txt"; then
    note_pass
else
    note_fail "B10" "profile fields or D2 outputs lost in child: env='$(cat "$p/env.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)'"
fi

# ── B11: path given via QPK_DEVICE env travels as QPK_DEVICE_FILE ────────────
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
  ci: 'printf "DEV=%s ID=%s FILE=%s\n" "\${QPK_DEVICE-unset}" "\${QPK_DEVICE_ID-unset}" "\${QPK_DEVICE_FILE-unset}" > env.txt && qpk install --frozen'
YAML
expect_ok "B11-lock" "$p" QPK_DEVICE="$work/spark.yaml" "$qpk" lock
if clean_run "$p" QPK_DEVICE="$work/spark.yaml" "$qpk" run ci \
    && grep -Fq "DEV=unset ID=spark-1 FILE=$work/spark.yaml" "$p/env.txt"; then
    note_pass
else
    note_fail "B11" "QPK_DEVICE=<file> failed round trip: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B12: --device nvidia-rtx-3090 removes stale inherited QPK_DEVICE_FILE ────
p="$work/b12"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b12-app
  version: 0.1.0
scripts:
  ci: 'printf "DEV=%s ID=%s FILE=%s\n" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${QPK_DEVICE_FILE-unset}" > env.txt && qpk list > list.txt 2>&1'
YAML
if clean_run "$p" QPK_DEVICE_FILE="$work/m4.yaml" "$qpk" run --device nvidia-rtx-3090 --recipe "$work/rec-m4.yaml" --recipe "$work/rec-spark-id.yaml" ci \
    && grep -Fq "DEV=nvidia-rtx-3090 ID=nvidia-rtx-3090 FILE=unset" "$p/env.txt" \
    && grep -Fxq "Active recipes: rec-spark-id" "$p/list.txt" \
    && ! grep -Fq "applied recipe 'rec-m4'" "$p/list.txt"; then
    note_pass
else
    note_fail "B12" "stale QPK_DEVICE_FILE leaked into child: env='$(cat "$p/env.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)'"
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
  ci: 'printf "DEV=%s ID=%s FILE=%s\n" "\${QPK_DEVICE-unset}" "\${QPK_DEVICE_ID-unset}" "\${QPK_DEVICE_FILE-unset}" > env.txt && qpk install --frozen'
YAML
expect_ok "B14-lock" "$p" "$qpk" lock --device "$work/split-id.yaml"
if clean_run "$p" "$qpk" run --device "$work/split-id.yaml" ci \
    && grep -Fq "DEV=unset ID=bar-id FILE=$work/split-id.yaml" "$p/env.txt"; then
    note_pass
else
    note_fail "B14-flag" "split device/device_id drifted via --device: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi
if clean_run "$p" QPK_DEVICE_FILE="$work/split-id.yaml" "$qpk" run ci \
    && grep -Fq "DEV=unset ID=bar-id FILE=$work/split-id.yaml" "$p/env.txt"; then
    note_pass
else
    note_fail "B14-env" "split device/device_id drifted via QPK_DEVICE_FILE: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B15: id-less profile clears stale inherited QPK_DEVICE ───────────────────
p="$work/b15"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b15-app
  version: 0.1.0
scripts:
  ci: 'printf "DEV=%s ID=%s FILE=%s\n" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${QPK_DEVICE_FILE-unset}" > env.txt && qpk list > list.txt 2>&1'
YAML
if clean_run "$p" QPK_DEVICE=old "$qpk" run --device "$work/anon.yaml" --recipe "$work/rec-old-id.yaml" ci \
    && grep -Fq "DEV=unset ID=unset FILE=$work/anon.yaml" "$p/env.txt" \
    && ! grep -Fq "Active recipes: rec-old-id" "$p/list.txt"; then
    note_pass
else
    note_fail "B15" "stale QPK_DEVICE=old survived anon.yaml: env='$(cat "$p/env.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)'"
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
  ci: 'printf "DEV=%s ID=%s FILE=%s\n" "\${QPK_DEVICE-unset}" "\${QPK_DEVICE_ID-unset}" "\${QPK_DEVICE_FILE-unset}" > env.txt && qpk install'
YAML
expect_ok "B16-lock" "$p" "$qpk" lock --device "$work/acme.yaml"
if clean_run "$p" "$qpk" run --device "$work/acme.yaml" ci \
    && grep -Fq "DEV=unset ID=acme/gpu FILE=$work/acme.yaml" "$p/env.txt"; then
    note_pass
else
    note_fail "B16" "device_id with '/' failed in nested qpk: env='$(cat "$p/env.txt" 2>/dev/null || true)'"
fi

# ── B17: relative QPK_DEVICE_FILE and QPK_RECIPES survive cd in script ───────
p="$work/b17"
mkdir -p "$p/profiles" "$p/recipes" "$p/sub"
cp "$work/apple10.yaml" "$p/profiles/apple10.yaml"
cp "$work/rec-apple10.yaml" "$p/recipes/rec-apple10.yaml"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b17-app
  version: 0.1.0
scripts:
  subcheck: 'cd sub && qpk list > list.txt 2>&1'
YAML
cat >"$p/sub/quickpack.yaml" <<'YAML'
package:
  name: b17-sub
  version: 0.1.0
YAML
if clean_run "$p" QPK_DEVICE_FILE="profiles/apple10.yaml" QPK_RECIPES="recipes/rec-apple10.yaml" "$qpk" run subcheck \
    && grep -Fq "Active recipes: rec-apple10" "$p/sub/list.txt"; then
    note_pass
else
    note_fail "B17" "relative profile/recipe paths broke after cd sub: $(cat "$p/sub/list.txt" 2>/dev/null || true)"
fi

# ── B18: --recipe exported + repeat-recipe dedupe guard + ':' refusal ────────
p="$work/b18"
mkdir -p "$p"
cat >"$p/r.yaml" <<YAML
recipe:
  name: rec-default
target:
  endpoint: $DEFAULT_EP
env:
  REC_DEFAULT: "yes"
YAML
cat >"$p/quickpack.yaml" <<YAML
package:
  name: b18-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
scripts:
  ci: 'qpk install --frozen'
  ci_repeat: 'qpk install --frozen --recipe r.yaml'
YAML
expect_ok "B18-lock" "$p" "$qpk" lock --recipe r.yaml
expect_ok "B18-nested" "$p" "$qpk" run --recipe r.yaml ci
expect_ok "B18-repeat-guard" "$p" "$qpk" run --recipe r.yaml ci_repeat
expect_fail "B18-colon-refused" "" "$p" "$qpk" list --recipe "bad:name.yaml"
expect_fail "B18-comma-refused" "" "$p" "$qpk" list --recipe "bad,name.yaml"

# ── verify guard: guards deletion of hasEnvTargetOrRecipes ───────────────────
p="$work/verify-guard"
mkdir -p "$p"
cp "$work/rec-cuda.yaml" "$p/r.yaml"
cat >"$p/quickpack.yaml" <<YAML
package:
  name: verify-guard-app
  version: 0.1.0
licenses:
  check: false
libs:
  alpha:
    source: path
    path: $work/pkg-alpha
YAML
expect_ok "verify-lock" "$p" "$qpk" lock
expect_ok "verify-install" "$p" "$qpk" install
expect_fail "verify-env-recipe-drift" "ResolutionDrift" "$p" QPK_RECIPES=r.yaml "$qpk" verify
expect_fail "verify-dual-device-refused" "" "$p" QPK_DEVICE=spark-1 QPK_DEVICE_FILE="$work/spark.yaml" "$qpk" verify

# ── B21, B22, B23, B29: recipe env reserved-key refusals + PATH allowed ──────
p="$work/b21"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b21-app
  version: 0.1.0
YAML
for rkey in QUICKSILVER_ENDPOINT QPK_DEVICE QPK_DEVICE_FILE QPK_RECIPES QPK_DEVICE_ID QPK_ENDPOINT QUICKPACK_ROOT QUICKPACK_HOME QUICKSILVER_HOME QUICKSILVER_BACKEND_PATH QPK_OUTPUT_KEYS; do
    rfile="$p/bad-$rkey.yaml"
    cat >"$rfile" <<YAML
recipe:
  name: bad-$rkey
target:
  endpoint: $DEFAULT_EP
env:
  $rkey: "$DEFAULT_EP"
YAML
    expect_fail "B21-29-recipe-$rkey" "ReservedOutputKey" "$p" "$qpk" recipe inspect "$rfile"
done
# B23 specifically: QUICKSILVER_ENDPOINT: default also refused at load time
cat >"$p/bad-ep-default.yaml" <<YAML
recipe:
  name: bad-ep-default
target:
  endpoint: $DEFAULT_EP
env:
  QUICKSILVER_ENDPOINT: default
YAML
expect_fail "B23-default" "ReservedOutputKey" "$p" "$qpk" recipe inspect "$p/bad-ep-default.yaml"
# B29: PATH remains allowed in recipe env
cat >"$p/ok-path.yaml" <<YAML
recipe:
  name: ok-path
target:
  endpoint: $DEFAULT_EP
env:
  PATH: "/usr/bin:/bin"
YAML
expect_ok "B29-path-allowed" "$p" "$qpk" recipe inspect "$p/ok-path.yaml"

# ── B26 & D4a: profile overrides reserved keys + QUICKSILVER_ENDPOINT pref ───
p="$work/b26"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b26-app
  version: 0.1.0
scripts:
  dump: 'printf "QPK_EP=%s QS_EP=%s TAG=%s\n" "${QPK_ENDPOINT-unset}" "${QUICKSILVER_ENDPOINT-unset}" "${BUILD_TAG-unset}" > out.txt'
YAML
for rkey in QPK_DEVICE QPK_DEVICE_FILE QPK_RECIPES QPK_DEVICE_ID QPK_ENDPOINT QUICKPACK_ROOT QUICKPACK_HOME QUICKSILVER_HOME QUICKSILVER_BACKEND_PATH QPK_OUTPUT_KEYS; do
    pfile="$p/bad-prof-$rkey.yaml"
    cat >"$pfile" <<YAML
schema_version: 1
endpoints: [cuda]
overrides:
  $rkey: val
YAML
    expect_fail "B26-29-profile-$rkey" "ReservedOutputKey" "$p" "$qpk" list --device "$pfile"
done
# D4a: profile overrides.QUICKSILVER_ENDPOINT stays a preference, never exported!
if clean_run "$p" "$qpk" run --device "$work/pref-ep.yaml" dump \
    && grep -Fq "QPK_EP=cuda QS_EP=unset TAG=ok" "$p/out.txt"; then
    note_pass
else
    note_fail "D4a-profile-pref" "expected QPK_EP=cuda QS_EP=unset TAG=ok, got: $(cat "$p/out.txt" 2>/dev/null || true)"
fi
# Explicit --endpoint cpu overrides preference and exports QUICKSILVER_ENDPOINT=cpu
if clean_run "$p" "$qpk" run --device "$work/pref-ep.yaml" --endpoint cpu dump \
    && grep -Fq "QPK_EP=cpu QS_EP=cpu TAG=ok" "$p/out.txt"; then
    note_pass
else
    note_fail "D4a-profile-override-flag" "expected QPK_EP=cpu QS_EP=cpu TAG=ok, got: $(cat "$p/out.txt" 2>/dev/null || true)"
fi

# ── B28: adapter env refuses reserved keys at load time ──────────────────────
p="$work/b28"
mkdir -p "$p"
for rkey in QPK_RECIPES QUICKSILVER_ENDPOINT QPK_ENDPOINT QPK_DEVICE QPK_DEVICE_FILE QUICKPACK_HOME QPK_OUTPUT_KEYS; do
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
# Also external adapter recipe file via `qpk lock` / `qpk install`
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

# ── B30 & D3a: nested run declaring differently strips parent outputs ────────
p="$work/b30"
mkdir -p "$p"
cat >"$p/rec-x.yaml" <<'YAML'
recipe:
  name: rec-x
target:
  vendor: nvidia
env:
  FOO: "1"
settings:
  tile: "64"
YAML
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
  inner: 'printf "FOO=%s TILE=%s DEP=%s\n" "\${FOO-unset}" "\${QPK_SETTING_TILE-unset}" "\${QPK_LIB_CUDALIB-unset}" > inner.txt'
YAML
if clean_run "$p" "$qpk" run --device "$work/spark.yaml" --recipe "$p/rec-x.yaml" outer \
    && grep -Fq "FOO=unset TILE=unset DEP=unset" "$p/inner.txt"; then
    note_pass
else
    note_fail "B30" "stale parent outputs leaked into redeclared child: $(cat "$p/inner.txt" 2>/dev/null || true)"
fi

# ── B31 & #688 NAX strip compatibility ───────────────────────────────────────
p="$work/b31"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: b31-app
  version: 0.1.0
scripts:
  show: 'printf "NAX=%s\n" "${QPK_SETTING_NAX-unset}" > nax.txt'
  nested_list: 'qpk list > list.txt 2>&1'
YAML
# Inherited QPK_SETTING_NAX=1 without QPK_OUTPUT_KEYS is still unconditionally stripped (#688)
if clean_run "$p" QPK_SETTING_NAX=1 "$qpk" run show && grep -Fq "NAX=unset" "$p/nax.txt"; then
    note_pass
else
    note_fail "B31-nax-strip" "inherited QPK_SETTING_NAX=1 was not stripped: $(cat "$p/nax.txt" 2>/dev/null || true)"
fi
# B31: --device apple10.yaml + chained apple10 recipes reach nested qpk list via QPK_DEVICE_FILE
# (Use a benign setting instead of shipped apple-nax.yaml's settings.nax="1", which #688/#340
# rightly refuses to export from declared profiles on non-Apple10 hosts such as Linux CI.)
cat >"$p/apple-base.yaml" <<'YAML'
recipe:
  name: apple-base
target:
  vendor: apple
  os: macos
  arch: arm64
  endpoint: metal
settings:
  tile: "64"
YAML
cat >"$p/apple-10.yaml" <<'YAML'
recipe:
  name: apple-10
  fallback: apple-base
target:
  vendor: apple
  os: macos
  arch: arm64
  endpoint: metal
  gpu_family: apple10
  required_features: [simdgroup_matrix]
settings:
  tile: "128"
YAML
if clean_run "$p" "$qpk" run --device "$work/apple10.yaml" --recipe "$p/apple-base.yaml" --recipe "$p/apple-10.yaml" nested_list \
    && grep -Fq "Active recipes: apple-base apple-10" "$p/list.txt"; then
    note_pass
else
    note_fail "B31-nested-apple10" "nested qpk lost apple10/apple-10 via --device: $(cat "$p/list.txt" 2>/dev/null || true)"
fi

# ── B32: nested qpk run lock check succeeds with --device file & --recipe ────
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
expect_ok "B32-lock" "$p" "$qpk" lock --device "$work/spark.yaml" --recipe "$work/rec-cuda.yaml"
if clean_run "$p" "$qpk" run --device "$work/spark.yaml" --recipe "$work/rec-cuda.yaml" outer \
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
expect_ok "B33-lock" "$p" "$qpk" lock --device "$work/spark.yaml" --recipe "$work/rec-cuda.yaml"
expect_ok "B33-nested-remove" "$p" "$qpk" run --device "$work/spark.yaml" --recipe "$work/rec-cuda.yaml" cleanup
expect_ok "B33-frozen-after" "$p" "$qpk" install --frozen --device "$work/spark.yaml" --recipe "$work/rec-cuda.yaml"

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
expect_ok "B43-lock" "$p" "$qpk" lock --device "$work/spark.yaml" --recipe "$work/rec-cuda.yaml"
expect_ok "B43-remove" "$p" "$qpk" remove beta --device "$work/spark.yaml" --recipe "$work/rec-cuda.yaml"
expect_ok "B43-frozen-after" "$p" "$qpk" install --frozen --device "$work/spark.yaml" --recipe "$work/rec-cuda.yaml"

# ── B34 (non-PATH part) & B35 & B36 (D5): builds get NO target variables ─────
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
expect_ok "B35-lock" "$p" "$qpk" lock --device "$work/pref-ep.yaml" --recipe "$work/rec-cuda.yaml"
expect_ok "B34-36-nested-build" "$p" "$qpk" run --device "$work/pref-ep.yaml" --recipe "$work/rec-cuda.yaml" nested_build
if [ -f "$build_out" ] \
    && grep -Fxq "BUILD_TAG=ok" "$build_out" \
    && grep -Fxq "REC_TAG=yes" "$build_out" \
    && ! grep -Eq '^(QUICKSILVER_ENDPOINT|QPK_ENDPOINT|QPK_DEVICE|QPK_DEVICE_FILE|QPK_DEVICE_ID|QPK_RECIPES|QPK_OUTPUT_KEYS)=' "$build_out"; then
    note_pass
else
    note_fail "B35-B36-D5" "build env violated D5 (must have BUILD_TAG/REC_TAG and NO target vars): $(cat "$build_out" 2>/dev/null || true)"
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
  override_dev_flag: 'qpk list --device nvidia-rtx-3090 > list.txt 2>&1'
  conflict_dev_env: 'QPK_DEVICE=nvidia-rtx-3090 qpk list'
YAML
if clean_run "$p" "$qpk" run --device "$work/pref-ep.yaml" --endpoint cuda override_ep && grep -Fq "endpoint: cpu" "$p/resolved.txt"; then
    note_pass
else
    note_fail "D1-script-override-ep" "script override QUICKSILVER_ENDPOINT=cpu did not take effect: $(cat "$p/resolved.txt" 2>/dev/null || true)"
fi
# D2: nested --device flag overrides inherited QPK_DEVICE_FILE cleanly
if clean_run "$p" "$qpk" run --device "$work/m4.yaml" --recipe "$work/rec-spark-id.yaml" --recipe "$work/rec-m4.yaml" override_dev_flag \
    && grep -Fxq "Active recipes: rec-spark-id" "$p/list.txt" \
    && ! grep -Fq "applied recipe 'rec-m4'" "$p/list.txt"; then
    note_pass
else
    note_fail "D2-flag-overrides-env" "nested --device flag did not override inherited QPK_DEVICE_FILE: $(cat "$p/list.txt" 2>/dev/null || true)"
fi
# D2: parent declared file, script sets QPK_DEVICE=<id> -> refused (both set in env)
expect_fail "D2-script-dual-device" "" "$p" "$qpk" run --device "$work/m4.yaml" conflict_dev_env
# D2: top-level dual device in env (id + file, and path + file) -> refused
expect_fail "D2-env-id-and-file" "" "$p" QPK_DEVICE=spark-1 QPK_DEVICE_FILE="$work/spark.yaml" "$qpk" list
expect_fail "D2-env-path-and-file" "" "$p" QPK_DEVICE="$work/m4.yaml" QPK_DEVICE_FILE="$work/spark.yaml" "$qpk" list

# ── F8 (#826): nested qpk inside qpk run with --device <catalog id> and with no flags ──
live_os="macos"
if [ "$(uname -s)" = "Linux" ]; then
    live_os="linux"
fi
cat >"$work/rec-live-any.yaml" <<YAML
recipe:
  name: rec-live-any
target:
  os: $live_os
env:
  LIVE_ANY: "1"
YAML

# F8a: --device <catalog id> inside qpk run: nested qpk gets same backend + recipe chain,
# with no UnknownDeviceId (and on Metal 4 macOS, same-platform catalog id keeps observed metal4).
p="$work/f8-catalog-id"
mkdir -p "$p"
cat >"$p/quickpack.yaml" <<'YAML'
package:
  name: f8-catalog-app
  version: 0.1.0
scripts:
  outer: 'printf "P_EP=%s P_DEV=%s P_ID=%s P_REC=%s\n" "${QPK_ENDPOINT-unset}" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${SPARK_ID_ACTIVE-unset}" > parent.txt && qpk list > list.txt 2>&1 && qpk run inner'
  inner: 'printf "C_EP=%s C_DEV=%s C_ID=%s C_REC=%s\n" "${QPK_ENDPOINT-unset}" "${QPK_DEVICE-unset}" "${QPK_DEVICE_ID-unset}" "${SPARK_ID_ACTIVE-unset}" > child.txt'
YAML
if clean_run "$p" "$qpk" run --device nvidia-rtx-3090 --recipe "$work/rec-spark-id.yaml" outer \
    && grep -Fxq "P_EP=cuda P_DEV=nvidia-rtx-3090 P_ID=nvidia-rtx-3090 P_REC=1" "$p/parent.txt" \
    && grep -Fxq "C_EP=cuda C_DEV=nvidia-rtx-3090 C_ID=nvidia-rtx-3090 C_REC=1" "$p/child.txt" \
    && grep -Fxq "Active recipes: rec-spark-id" "$p/list.txt" \
    && ! grep -Fq "UnknownDeviceId" "$p/list.txt"; then
    note_pass
else
    note_fail "F8a-nested-catalog-id" "nested qpk with --device <catalog id> drifted: parent='$(cat "$p/parent.txt" 2>/dev/null || true)' child='$(cat "$p/child.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)'"
fi

# F8b: no flags inside qpk run (backend-agnostic manifest -> live GPU on Mac, cpu fallback on 0-GPU Linux):
# QPK_DEVICE stays unset (probe id never leaks into input QPK_DEVICE), and nested qpk resolves live
# to the exact same backend and recipe chain.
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
  outer: 'printf "%s\n" "${QPK_ENDPOINT-unset}" > parent_ep.txt && printf "%s\n" "${QPK_DEVICE-unset}" > parent_dev.txt && printf "%s\n" "${LIVE_ANY-unset}" > parent_rec.txt && qpk list > list.txt 2>&1 && qpk install --frozen > frozen.txt 2>&1 && qpk run inner'
  inner: 'printf "%s\n" "${QPK_ENDPOINT-unset}" > child_ep.txt && printf "%s\n" "${QPK_DEVICE-unset}" > child_dev.txt && printf "%s\n" "${LIVE_ANY-unset}" > child_rec.txt'
YAML
if clean_run "$p" "$qpk" lock --recipe "$work/rec-live-any.yaml" \
    && clean_run "$p" "$qpk" run --recipe "$work/rec-live-any.yaml" outer \
    && test "$(cat "$p/parent_dev.txt")" = "unset" \
    && test "$(cat "$p/child_dev.txt")" = "unset" \
    && test -n "$(cat "$p/parent_ep.txt")" \
    && test "$(cat "$p/parent_ep.txt")" != "unset" \
    && test "$(cat "$p/parent_ep.txt")" = "$(cat "$p/child_ep.txt")" \
    && test "$(cat "$p/parent_rec.txt")" = "1" \
    && test "$(cat "$p/child_rec.txt")" = "1" \
    && grep -Fxq "Active recipes: rec-live-any" "$p/list.txt" \
    && ! grep -Fq "UnknownDeviceId" "$p/list.txt"; then
    note_pass
else
    note_fail "F8b-nested-no-flags" "nested qpk with no flags drifted: p_ep='$(cat "$p/parent_ep.txt" 2>/dev/null || true)' c_ep='$(cat "$p/child_ep.txt" 2>/dev/null || true)' p_dev='$(cat "$p/parent_dev.txt" 2>/dev/null || true)' c_dev='$(cat "$p/child_dev.txt" 2>/dev/null || true)' list='$(cat "$p/list.txt" 2>/dev/null || true)' frozen='$(cat "$p/frozen.txt" 2>/dev/null || true)'"
fi

echo "qpk-boundary tests: $pass_count passed, $fail_count failed"
if [ "$fail_count" -ne 0 ]; then
    exit 1
fi
