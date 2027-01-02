#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Package-graph single owner (#905 rev 5, Option 2, #1427):
#   --e1             : E1 standalone `zig build` + `zig build test` for every packages/**/build.zig
#   --e2             : E2 fetched archive builds (root consumer fixture + every standalone-fetchable package zon)
#   --e3             : E3 qpk --from-source archive build rehearsal
#   --e4             : E4 staged `files:` backend builds (backend:metal + any manifest `files:` stages)
#   --static         : A1 + A2 (`zig build package-deps-check -Dprecompile-metal=false`)
#   --e-only         : E1 + E2 + E3 + E4 (full macOS E1-E4)
#   --portable-only  : E1 + E2 for ONLY the strictly zero-macOS/zero-Metal portable packages (Linux)
#   --macos-e-only   : Exact complement of --portable-only (remaining E1 + E2 packages, root consumer fixture, E3, E4)
#   --all            : E1 + E2 + E3 + E4 + static (default)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

ZIG="${ZIG:-zig}"

# Single-owner portable package lists (strictly zero macOS/Metal branches in package & transitive deps):
# `--portable-only` runs ONLY these E1/E2 packages on Linux; `--macos-e-only` runs EVERY OTHER
# discovered package plus E2 root consumer fixture, E3, and E4 on macOS. Their union equals `--e-only`.
PORTABLE_E1_PKGS=(
  "packages/mlx_stock_metal"
  "packages/op_contract"
  "packages/qs_nonfinite"
  "packages/qsgate"
  "packages/qslifecycle"
  "packages/qsyaml"
  "packages/quickcache"
  "packages/quickplan"
)
PORTABLE_E2_PKGS=(
  "packages/mlx_stock_metal"
  "packages/op_contract"
  "packages/qs_nonfinite"
  "packages/qsgate"
  "packages/qslifecycle"
  "packages/quickplan"
)

RUN_E1=0
RUN_E2=0
RUN_E3=0
RUN_E4=0
RUN_STATIC=0
PKG_FILTER="all" # all | portable | macos

E1_SKIP_ROWS=()

if [ "$#" -eq 0 ]; then
  RUN_E1=1; RUN_E2=1; RUN_E3=1; RUN_E4=1; RUN_STATIC=1
else
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --all) RUN_E1=1; RUN_E2=1; RUN_E3=1; RUN_E4=1; RUN_STATIC=1; PKG_FILTER="all" ;;
      --e-only) RUN_E1=1; RUN_E2=1; RUN_E3=1; RUN_E4=1; PKG_FILTER="all" ;;
      --portable-only) RUN_E1=1; RUN_E2=1; RUN_E3=0; RUN_E4=0; RUN_STATIC=0; PKG_FILTER="portable" ;;
      --macos-e-only) RUN_E1=1; RUN_E2=1; RUN_E3=1; RUN_E4=1; RUN_STATIC=0; PKG_FILTER="macos" ;;
      --e1) RUN_E1=1 ;;
      --e2) RUN_E2=1 ;;
      --e3) RUN_E3=1 ;;
      --e4) RUN_E4=1 ;;
      --static) RUN_STATIC=1 ;;
      --e1-extra-skip-row)
        if [ "$#" -lt 2 ]; then
          echo "usage: $0 [--all|--e-only|--portable-only|--macos-e-only|--e1|--e2|--e3|--e4|--static] [--e1-extra-skip-row <dir|reason>]" >&2
          exit 2
        fi
        E1_SKIP_ROWS+=("$2")
        shift
        ;;
      *)
        echo "usage: $0 [--all|--e-only|--portable-only|--macos-e-only|--e1|--e2|--e3|--e4|--static] [--e1-extra-skip-row <dir|reason>]" >&2
        exit 2
        ;;
    esac
    shift
  done
  if [ "$((RUN_E1 + RUN_E2 + RUN_E3 + RUN_E4 + RUN_STATIC))" -eq 0 ]; then
    echo "error: no check mode selected; pass --all, --e-only, --portable-only, --macos-e-only, or one of --e1..--e4/--static" >&2
    exit 2
  fi
fi

in_list() {
  local needle="$1"
  shift
  local item
  for item in "$@"; do
    if [ "$item" = "$needle" ]; then
      return 0
    fi
  done
  return 1
}

# Explicit E1 skip table: format `<repo_rel_dir>|<reason>`.
# Empty on clean macOS (every discovered package builds standalone).
# Every row is stale-checked: a row whose dir does not exist OR whose standalone
# build succeeds fails closed (Case 11a).

# Packages that have no tests: format `<repo_rel_dir>|<reason>`. Their `zig build` runs as for every other
# package. A row fails if its dir does not exist, or if the package has a `test` step: then remove the row. A
# package without a row must have a `test` step.
NO_TEST_ROWS=(
  "packages/quickgroup-gather|it holds only kernel files, which quickgroup-catalog compiles"
)

TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-package-graph.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

START_TS="$(date +%s)"

is_e1_skipped() {
  local dir="$1"
  local row
  for row in ${E1_SKIP_ROWS[@]+"${E1_SKIP_ROWS[@]}"}; do
    local sdir="${row%%|*}"
    if [ "$sdir" = "$dir" ]; then
      return 0
    fi
  done
  return 1
}

# Runs `zig build test` with the given arguments in the current folder, which holds the package `dir`. For a row
# of NO_TEST_ROWS, zig must say that there is no such step.
run_package_tests() {
  local dir="$1"
  shift
  local row out
  for row in "${NO_TEST_ROWS[@]}"; do
    if [ "${row%%|*}" != "$dir" ]; then
      continue
    fi
    if out="$("$ZIG" build test "$@" 2>&1)"; then
      echo "FAIL $dir: it has a test step now; remove its row from NO_TEST_ROWS" >&2
      return 1
    fi
    if ! grep -Fq "no such step: test" <<<"$out"; then
      printf '%s\n' "$out" >&2
      echo "FAIL $dir: NO_TEST_ROWS says that it has no test step, but zig does not say so" >&2
      return 1
    fi
    echo "NOTE $dir has no tests: ${row#*|}"
    return 0
  done
  "$ZIG" build test "$@"
}

run_standalone_pkg() {
  local pkg_dir="$1"
  local label="$2"
  local slug
  slug="$(printf '%s' "$label" | tr '/ ' '__')"
  local out_dir="$TMP/out-$slug"
  local cache_dir="$TMP/cache-$slug"
  mkdir -p "$out_dir" "$cache_dir"
  # In a checkout the tokenizer code lies where fetch-adapter.sh puts it, not where `qpk install` does.
  local adapter=()
  if grep -qF '"quicktok-mlx-serve-dir"' "$pkg_dir/build.zig"; then
    adapter=("-Dquicktok-mlx-serve-dir=../../.quickpack/quicktok/.quickpack/libs/mlx_serve_text")
  fi
  local rc=0
  (
    cd "$pkg_dir"
    ZIG_LOCAL_CACHE_DIR="$cache_dir" "$ZIG" build --cache-dir "$cache_dir" --prefix "$out_dir" ${adapter[@]+"${adapter[@]}"} &&
    ZIG_LOCAL_CACHE_DIR="$cache_dir" run_package_tests "${pkg_dir#"$ROOT"/}" --test-timeout 30m --cache-dir "$cache_dir" --prefix "$out_dir" ${adapter[@]+"${adapter[@]}"}
  ) || rc=$?
  return "$rc"
}

# Every committed packages/**/<name>, sorted. From git, not from a walk of the folders: the lanes run at the same time, and a walk stops
# early when the other lane deletes a file in a .zig-cache. Then packages would be left out.
package_files() {
  local out
  out="$(git -C "$ROOT" ls-files -- ":(glob)packages/**/$1")" || out=""
  [ -n "$out" ] || { echo "FAIL: git lists no packages/**/$1" >&2; return 1; }
  LC_ALL=C sort <<<"$out"
}

run_e1() {
  echo "=== E1: Standalone package builds ==="
  local dirs=() found
  found="$(package_files build.zig)"
  while IFS= read -r f; do
    dirs+=("$(dirname "$f")")
  done <<<"$found"

  if [ "${#dirs[@]}" -eq 0 ]; then
    echo "FAIL E1: no packages/**/build.zig discovered" >&2
    exit 1
  fi

  # Stale check on E1_SKIP_ROWS (Case 11a): missing dir OR a skipped dir that actually builds fails.
  local row
  for row in ${E1_SKIP_ROWS[@]+"${E1_SKIP_ROWS[@]}"}; do
    local sdir="${row%%|*}"
    local reason="${row#*|}"
    if [ ! -f "$ROOT/$sdir/build.zig" ]; then
      echo "FAIL E1 stale row: skip entry '$sdir' does not exist (reason: $reason)" >&2
      exit 1
    fi
    if run_standalone_pkg "$ROOT/$sdir" "stale-probe-$sdir" >/dev/null 2>&1; then
      echo "FAIL E1 stale row: skipped package '$sdir' builds cleanly — remove it from E1_SKIP_ROWS (reason: $reason)" >&2
      exit 1
    fi
    echo "E1 skip (verified red): $sdir ($reason)"
  done

  # Validate every PORTABLE_E1_PKGS entry exists in discovered dirs (fail-closed against drift).
  local p
  for p in "${PORTABLE_E1_PKGS[@]}"; do
    if ! in_list "$p" "${dirs[@]}"; then
      echo "FAIL E1 stale PORTABLE_E1_PKGS entry: '$p' not found in discovered packages" >&2
      exit 1
    fi
  done

  for row in "${NO_TEST_ROWS[@]}"; do
    if ! in_list "${row%%|*}" "${dirs[@]}"; then
      echo "FAIL E1 stale NO_TEST_ROWS entry: '${row%%|*}' not found in discovered packages" >&2
      exit 1
    fi
  done

  echo "E1 discovered packages (${#dirs[@]}, filter=${PKG_FILTER}): ${dirs[*]}"
  local d checked=0
  for d in "${dirs[@]}"; do
    if is_e1_skipped "$d"; then
      continue
    fi
    if [ "$PKG_FILTER" = "portable" ] && ! in_list "$d" "${PORTABLE_E1_PKGS[@]}"; then
      continue
    fi
    if [ "$PKG_FILTER" = "macos" ] && in_list "$d" "${PORTABLE_E1_PKGS[@]}"; then
      continue
    fi
    echo "E1 building & testing: $d"
    if ! run_standalone_pkg "$ROOT/$d" "e1-$d"; then
      echo "FAIL E1 $d: standalone zig build / zig build test failed" >&2
      exit 1
    fi
    echo "PASS E1 $d"
    checked=$((checked + 1))
  done
  echo "PASS E1 (${checked}/${#dirs[@]} packages checked, filter=${PKG_FILTER})"
}

run_e2() {
  echo "=== E2: Fetched archive builds (root + standalone packages, filter=${PKG_FILTER}) ==="
  # 1. Root consumer fixture (iterates qs_dep.builder.modules, asserts >= 20 exports; exercises Metal precompile).
  if [ "$PKG_FILTER" != "portable" ]; then
    "$ROOT/scripts/ci/run-test" "$ROOT/scripts/test-consumer-fixture.sh"
  fi

  # 2. Per-package archive fetches for every packages/**/build.zig.zon without `../` deps.
  local zons=() found
  found="$(package_files build.zig.zon)"
  while IFS= read -r f; do
    zons+=("$(dirname "$f")")
  done <<<"$found"

  local fetchable=()
  local non_fetchable=()
  local d
  for d in "${zons[@]}"; do
    if grep -Eq '\.path[[:space:]]*=[[:space:]]*"\.\./' "$ROOT/$d/build.zig.zon"; then
      non_fetchable+=("$d")
      echo "E2 per-package $d: not fetchable alone (../ dependency)"
      continue
    fi
    fetchable+=("$d")
  done

  local p
  for p in "${PORTABLE_E2_PKGS[@]}"; do
    if ! in_list "$p" ${fetchable[@]+"${fetchable[@]}"}; then
      echo "FAIL E2 stale PORTABLE_E2_PKGS entry: '$p' not in fetchable packages" >&2
      exit 1
    fi
  done

  echo "E2 per-package fetchable (${#fetchable[@]}, filter=${PKG_FILTER}): ${fetchable[*]+"${fetchable[*]}"}"
  echo "E2 per-package non-fetchable (${#non_fetchable[@]}): ${non_fetchable[*]+"${non_fetchable[*]}"}"

  local gc="$TMP/e2-gc"
  mkdir -p "$gc"
  local checked_e2=0
  for d in ${fetchable[@]+"${fetchable[@]}"}; do
    if [ "$PKG_FILTER" = "portable" ] && ! in_list "$d" "${PORTABLE_E2_PKGS[@]}"; then
      continue
    fi
    if [ "$PKG_FILTER" = "macos" ] && in_list "$d" "${PORTABLE_E2_PKGS[@]}"; then
      continue
    fi
    local slug
    slug="$(printf '%s' "$d" | tr '/ ' '__')"
    local pkg_tmp="$TMP/e2-$slug"
    local sub_tar="$pkg_tmp/pkg.tar.gz"
    local unpack="$pkg_tmp/unpack"
    mkdir -p "$unpack"

    # Archive ONLY committed HEAD files for this package subdir (catches forgotten `git add`
    # and missing `.paths` entries like Case 4a and Case 4c).
    git -C "$ROOT" archive --format=tar HEAD -- "$d" | tar -xf - -C "$unpack"
    if [ ! -f "$unpack/$d/build.zig.zon" ]; then
      echo "FAIL E2 per-package $d: build.zig.zon missing from git archive HEAD" >&2
      exit 1
    fi
    COPYFILE_DISABLE=1 tar -czf "$sub_tar" -C "$unpack/$d" .
    local pkg_hash
    pkg_hash="$(ZIG_GLOBAL_CACHE_DIR="$gc" "$ZIG" fetch "$sub_tar")"
    if [ -z "$pkg_hash" ]; then
      echo "FAIL E2 per-package $d: zig fetch returned empty hash" >&2
      exit 1
    fi
    local fetched_tar="$gc/p/$pkg_hash.tar.gz"
    local fetched_dir="$gc/p/$pkg_hash"
    local work_dir="$pkg_tmp/work"
    mkdir -p "$work_dir"
    if [ -f "$fetched_tar" ]; then
      tar -xzf "$fetched_tar" --strip-components=1 -C "$work_dir"
    elif [ -d "$fetched_dir" ]; then
      cp -R "$fetched_dir/." "$work_dir/"
      chmod -R u+w "$work_dir"
    else
      echo "FAIL E2 per-package $d: fetched package missing at $fetched_tar" >&2
      exit 1
    fi
    echo "E2 per-package building & testing fetched copy: $d ($pkg_hash)"
    if ! (
      cd "$work_dir" &&
      ZIG_GLOBAL_CACHE_DIR="$gc" "$ZIG" build --prefix "$pkg_tmp/out" &&
      ZIG_GLOBAL_CACHE_DIR="$gc" run_package_tests "$d" --test-timeout 30m --prefix "$pkg_tmp/out"
    ); then
      echo "FAIL E2 per-package $d: fetched build failed (check build.zig.zon .paths or git add)" >&2
      exit 1
    fi
    echo "PASS E2 per-package $d"
    checked_e2=$((checked_e2 + 1))
  done
  echo "PASS E2 (checked ${checked_e2}/${#fetchable[@]} fetched packages, filter=${PKG_FILTER})"
}

run_e3() {
  echo "=== E3: Source archive --from-source rehearsal ==="
  "$ROOT/scripts/ci/run-test" "$ROOT/scripts/test-qpk-installer.sh" --from-source-only
  echo "PASS E3"
}

run_e4() {
  echo "=== E4: Staged metal backend & manifest files: builds ==="
  (
    cd "$ROOT"
    "$ZIG" build quickpack-e4-stage-test --test-timeout 30m
  )
  echo "PASS E4"
}

run_static() {
  echo "=== A1 + A2: package-deps-check ==="
  (
    cd "$ROOT"
    "$ZIG" build package-deps-check -Dprecompile-metal=false
  )
  echo "PASS A1+A2"
}

run_timed() {
  local label="$1"
  shift
  local t0 t1
  t0="$(date +%s)"
  "$@"
  t1="$(date +%s)"
  echo "TIMING $label: $((t1 - t0))s"
}

if [ "$RUN_STATIC" -eq 1 ]; then run_timed "A1+A2" run_static; fi

# When both lanes have work (e.g. --e-only / --portable-only / --all), run Lane A (E1+E4) and
# Lane B (E2+E3) concurrently: E1 uses per-package $TMP caches, E2/E3 use isolated $TMP dirs,
# and E4 is the only consumer of root .zig-cache. Receipt files are isolated per lane and merged.
run_lane_a() {
  if [ "$RUN_E1" -eq 1 ]; then run_timed "E1" run_e1; fi
  if [ "$RUN_E4" -eq 1 ]; then run_timed "E4" run_e4; fi
}

run_lane_b() {
  if [ "$RUN_E2" -eq 1 ]; then run_timed "E2" run_e2; fi
  if [ "$RUN_E3" -eq 1 ]; then run_timed "E3" run_e3; fi
}

LANE_A_WORK=$((RUN_E1 + RUN_E4))
LANE_B_WORK=$((RUN_E2 + RUN_E3))
if [ "$LANE_A_WORK" -gt 0 ] && [ "$LANE_B_WORK" -gt 0 ]; then
  PARENT_RECEIPT_FILE="${QS_GATE_RECEIPT_FILE:-}"
  LANE_A_LOG="$TMP/lane-a.log"
  LANE_B_LOG="$TMP/lane-b.log"
  LANE_A_RCPT="$TMP/receipts-a.tsv"
  LANE_B_RCPT="$TMP/receipts-b.tsv"
  QS_GATE_RECEIPT_FILE="$LANE_A_RCPT" run_lane_a >"$LANE_A_LOG" 2>&1 &
  PID_A=$!
  QS_GATE_RECEIPT_FILE="$LANE_B_RCPT" run_lane_b >"$LANE_B_LOG" 2>&1 &
  PID_B=$!
  RC_A=0; wait "$PID_A" || RC_A=$?
  RC_B=0; wait "$PID_B" || RC_B=$?
  cat "$LANE_A_LOG"
  cat "$LANE_B_LOG"
  if [ -n "$PARENT_RECEIPT_FILE" ]; then
    [ -f "$LANE_A_RCPT" ] && cat "$LANE_A_RCPT" >> "$PARENT_RECEIPT_FILE"
    [ -f "$LANE_B_RCPT" ] && cat "$LANE_B_RCPT" >> "$PARENT_RECEIPT_FILE"
  fi
  if [ "$RC_A" -ne 0 ] || [ "$RC_B" -ne 0 ]; then
    echo "FAIL check-package-graph (lane_a_rc=$RC_A lane_b_rc=$RC_B)" >&2
    exit 1
  fi
else
  if [ "$RUN_E1" -eq 1 ]; then run_timed "E1" run_e1; fi
  if [ "$RUN_E2" -eq 1 ]; then run_timed "E2" run_e2; fi
  if [ "$RUN_E3" -eq 1 ]; then run_timed "E3" run_e3; fi
  if [ "$RUN_E4" -eq 1 ]; then run_timed "E4" run_e4; fi
fi

END_TS="$(date +%s)"
echo "PASS check-package-graph (elapsed $((END_TS - START_TS))s)"
