#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Acceptance tests for Recipes S3 (#823): qpk stops reading recipes and becomes a package
# manager + npm-style script runner only. Removed recipe flags/commands fail closed pointing to qsrv.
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

mkdir -p "$work/home" "$work/qpk-home" "$work/proj"
BASE_HOME="$work/home"
BASE_QPK_HOME="$work/qpk-home"

fail_count=0
pass_count=0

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

expect_refused_pointing_to_qsrv() {
    local id=$1
    shift
    local rc=0
    (
        cd "$work/proj"
        env -i HOME="$BASE_HOME" QUICKPACK_HOME="$BASE_QPK_HOME" PATH="$PATH" "$@"
    ) >"$work/out.log" 2>&1 || rc=$?
    if [ "$rc" -eq 0 ]; then
        note_fail "$id" "expected non-zero exit, got 0 (cmd: $*)"
        return 0
    fi
    if ! grep -Fq "qsrv" "$work/out.log"; then
        note_fail "$id" "expected error message pointing to 'qsrv' (cmd: $*)"
        return 0
    fi
    note_pass
}

cat >"$work/proj/quickpack.yaml" <<'YAML'
package:
  name: s3-test
  version: 0.1.0
scripts:
  dump: 'env > env.out'
  args: 'printf "%s\n" "$@" > args.out'
YAML

cat >"$work/device.yaml" <<'YAML'
schema_version: 1
device_id: s3-box
vendor: apple
os: macos
arch: arm64
endpoints: [cpu]
overrides:
  QUICKSILVER_ENDPOINT: cpu
  PROFILE_OV: leaked-profile
YAML

cat >"$work/r.yaml" <<'YAML'
schema: 1
recipe:
  name: s3-rec
  version: 1
target:
  endpoint: cpu
env:
  RECIPE_ENV: leaked-recipe
settings:
  tile: "64"
  nax: "0"
YAML

# 1. Removed --recipe flag fails closed pointing to qsrv across commands.
expect_refused_pointing_to_qsrv "S3-install-recipe" "$qpk" install --recipe "$work/r.yaml" --endpoint cpu
expect_refused_pointing_to_qsrv "S3-install-recipe-eq" "$qpk" install "--recipe=$work/r.yaml" --endpoint cpu
expect_refused_pointing_to_qsrv "S3-lock-recipe" "$qpk" lock --recipe "$work/r.yaml" --endpoint cpu
expect_refused_pointing_to_qsrv "S3-verify-recipe" "$qpk" verify --recipe "$work/r.yaml" --endpoint cpu
expect_refused_pointing_to_qsrv "S3-list-recipe" "$qpk" list --recipe "$work/r.yaml" --endpoint cpu
expect_refused_pointing_to_qsrv "S3-run-recipe" "$qpk" run --recipe "$work/r.yaml" --endpoint cpu dump

# 2. Removed `qpk recipe` command family fails closed pointing to qsrv.
expect_refused_pointing_to_qsrv "S3-recipe-root" "$qpk" recipe
expect_refused_pointing_to_qsrv "S3-recipe-inspect" "$qpk" recipe inspect "$work/r.yaml" --endpoint cpu
expect_refused_pointing_to_qsrv "S3-recipe-apply" "$qpk" recipe apply "$work/r.yaml" --endpoint cpu

# 3. `qpk run` exports NO recipe env:, NO recipe settings, NO profile overrides:,
#    and does NOT treat the removed recipe/device-file env vars as active qpk inputs.
removed_recipes_var="QPK_""RECIPES"
removed_devfile_var="QPK_""DEVICE_FILE"
rm -f "$work/proj/env.out"
rc=0
(
    cd "$work/proj"
    env -i HOME="$BASE_HOME" QUICKPACK_HOME="$BASE_QPK_HOME" PATH="$PATH" \
        "${removed_recipes_var}=$work/r.yaml" \
        "$qpk" run --device "$work/device.yaml" --endpoint cpu dump
) >"$work/out.log" 2>&1 || rc=$?
if [ "$rc" -ne 0 ]; then
    note_fail "S3-run-no-recipe-env" "qpk run failed with rc=$rc"
else
    leaked=0
    for forbidden in "RECIPE_ENV=" "QPK_SETTING_TILE=" "QPK_SETTING_NAX=" "PROFILE_OV=" "${removed_devfile_var}="; do
        if grep -Fq "$forbidden" "$work/proj/env.out"; then
            note_fail "S3-run-no-recipe-env" "found forbidden env var '$forbidden' in qpk run output"
            leaked=1
        fi
    done
    if ! grep -Fxq "QPK_ENDPOINT=cpu" "$work/proj/env.out"; then
        note_fail "S3-run-no-recipe-env" "missing QPK_ENDPOINT=cpu in qpk run output"
        leaked=1
    fi
    if ! grep -Fxq "QPK_DEVICE=$work/device.yaml" "$work/proj/env.out"; then
        note_fail "S3-run-no-recipe-env" "expected QPK_DEVICE=$work/device.yaml in qpk run output"
        leaked=1
    fi
    if ! grep -Fxq "QPK_DEVICE_ID=s3-box" "$work/proj/env.out"; then
        note_fail "S3-run-no-recipe-env" "expected QPK_DEVICE_ID=s3-box in qpk run output"
        leaked=1
    fi
    if [ "$leaked" -eq 0 ]; then
        note_pass
    fi
fi

# 4. `qpk run <script> --recipe <name>` forwards `--recipe` to the script (e.g. qsrv),
#    since `--recipe` is no longer a qpk run flag.
rm -f "$work/proj/args.out"
rc=0
(
    cd "$work/proj"
    env -i HOME="$BASE_HOME" QUICKPACK_HOME="$BASE_QPK_HOME" PATH="$PATH" \
        "$qpk" run --endpoint cpu args --recipe m5-ultra-512
) >"$work/out.log" 2>&1 || rc=$?
if [ "$rc" -ne 0 ]; then
    note_fail "S3-run-passthrough-recipe" "qpk run args --recipe m5-ultra-512 failed with rc=$rc"
elif grep -Fxq -- "--recipe" "$work/proj/args.out" && grep -Fxq "m5-ultra-512" "$work/proj/args.out"; then
    note_pass
else
    note_fail "S3-run-passthrough-recipe" "expected --recipe and m5-ultra-512 forwarded to script"
fi

# 5. zigcheck table.zig and rows/*.zig must not reference deleted S3 symbols.
table_file="$repo_root/tools/zigcheck/table.zig"
deleted_syms_found=0
for sym in "AppliedRecipes" "defaultNaxObserver" "$removed_recipes_var" "$removed_devfile_var" "recipeDedupeKeyAlloc" "openRecipeFileWithMax" "realPathOfDirFd"; do
    if grep -Fq "$sym" "$table_file" "$repo_root"/tools/zigcheck/rows/*.zig; then
        note_fail "S3-zigcheck-no-deleted-sym" "tools/zigcheck/table.zig or rows/*.zig still names deleted symbol '$sym'"
        deleted_syms_found=1
    fi
done
if [ "$deleted_syms_found" -eq 0 ]; then
    note_pass
fi

if [ "$fail_count" -ne 0 ]; then
    echo "FAIL test-qpk-s3-no-recipes: $pass_count passed, $fail_count failed" >&2
    exit 1
fi
echo "PASS test-qpk-s3-no-recipes: $pass_count checks passed"
