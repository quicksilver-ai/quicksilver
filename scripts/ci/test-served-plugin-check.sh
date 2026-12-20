#!/usr/bin/env bash
# Offline hermetic test suite for scripts/ci/check-served-plugin.sh (zero network).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

RUN_TEST="$ROOT/scripts/ci/run-test"
CHECK_SCRIPT="$ROOT/scripts/ci/check-served-plugin.sh"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-test-served-plugin.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

PASS=0
FAIL=0
pass() { PASS=$((PASS + 1)); echo "PASS $1"; }
fail() { FAIL=$((FAIL + 1)); echo "FAIL $1: $2" >&2; }

QS_DIR="$TMP/quicksilver"
mkdir -p "$QS_DIR/src/ext"
cat > "$QS_DIR/build.zig.zon" <<'ZON'
.{
    .name = .quicksilver,
    .version = "0.1.0",
    .fingerprint = 0xfdc74343fe8e380e,
    .minimum_zig_version = "0.17.1",
    .paths = .{ "build.zig", "build.zig.zon", "src" },
}
ZON
cat > "$QS_DIR/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    _ = b.option(bool, "precompile-metal", "dummy precompile-metal flag");
    _ = b.addModule("quicksilver", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
}
ZIG
cat > "$QS_DIR/src/ext/root.zig" <<'ZIG'
pub const magic: u32 = 42;
ZIG
cat > "$QS_DIR/src/llm.zig" <<'ZIG'
const root = @import("root.zig");
pub const llm_ext_magic: u32 = root.ext.magic;
ZIG
cat > "$QS_DIR/src/root.zig" <<'ZIG'
pub const ext = @import("ext/root.zig");
pub const llm = @import("llm.zig");
pub const bridge_needed: u32 = 7;
ZIG

GCACHE="$TMP/zig-global-cache"
mkdir -p "$GCACHE"
tar -C "$QS_DIR" -czf "$TMP/qs.tar.gz" .
QS_HASH="$(ZIG_GLOBAL_CACHE_DIR="$GCACHE" zig fetch "$TMP/qs.tar.gz")"

KIT_DIR="$TMP/kit"
mkdir -p "$KIT_DIR"
printf 'mlx=test\n' > "$KIT_DIR/mlx.version"
TNX_DIR="$TMP/turbonax"
mkdir -p "$TNX_DIR"

BARE="$TMP/plugins.git"
WORK="$TMP/plugins-work"
git init -q --bare "$BARE"
git init -q "$WORK"
git -C "$WORK" config user.name "Test Author"
git -C "$WORK" config user.email "test@example.invalid"
git -C "$WORK" config commit.gpgsign false
git -C "$WORK" remote add origin "$BARE"

write_plugin_tree() {
  local mode="$1" # good | noop_bridge | llm_only | broken_head
  rm -rf "$WORK/plugins" "$WORK/scripts"
  mkdir -p "$WORK/plugins/qwen4_hint8/src" "$WORK/scripts"
  cat > "$WORK/plugins/qwen4_hint8/build.zig.zon" <<ZON
.{
    .name = .qwen4_hint8,
    .version = "0.1.0",
    .fingerprint = 0xfcab897c0aa673e7,
    .minimum_zig_version = "0.17.1",
    .dependencies = .{
        .quicksilver = .{
            .url = "https://example.invalid/quicksilver.tar.gz",
            .hash = "$QS_HASH",
            .lazy = true,
        },
    },
    .paths = .{ "build.zig", "build.zig.zon", "plugin.zig", "src" },
}
ZON
  cat > "$WORK/plugins/qwen4_hint8/build.zig" <<ZIG
const std = @import("std");
pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    _ = b.option([]const u8, "mlx-serve-kit", "kit");
    _ = b.option([]const u8, "turbonax", "tnx");
    const qs_opt = b.option([]const u8, "quicksilver", "qs") orelse "false";
    const pm = b.option(bool, "precompile-metal", "pm") orelse false;
    const has_qs = std.mem.eql(u8, qs_opt, "true");
    const qs_dep = if (has_qs) b.lazyDependency("quicksilver", .{
        .target = target,
        .optimize = optimize,
        .@"precompile-metal" = pm,
    }) orelse return else null;
    const qs_mod = if (qs_dep) |d| d.module("quicksilver") else b.createModule(.{
        .root_source_file = b.path("src/noop.zig"),
        .target = target,
        .optimize = optimize,
    });
    const bridge = b.createModule(.{
        .root_source_file = b.path("src/quicksilver_bridge.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "quicksilver", .module = qs_mod }},
    });
    const root_mod = b.createModule(.{
        .root_source_file = b.path("plugin.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quicksilver", .module = qs_mod },
            .{ .name = "quicksilver_bridge", .module = bridge },
        },
    });
    const check_lib = b.addLibrary(.{
        .name = "qwen4_hint8-check",
        .linkage = .dynamic,
        .root_module = root_mod,
    });
    const check_step = b.step("check", "semantic check");
    check_step.dependOn(&check_lib.step);
}
ZIG
  cat > "$WORK/plugins/qwen4_hint8/src/noop.zig" <<'ZIG'
pub const dummy: u32 = 0;
ZIG
  case "$mode" in
    good)
      cat > "$WORK/plugins/qwen4_hint8/src/quicksilver_bridge.zig" <<'ZIG'
const qs = @import("quicksilver");
const ext = qs.ext;
pub fn value() u32 {
    return ext.magic + qs.bridge_needed;
}
ZIG
      cat > "$WORK/plugins/qwen4_hint8/plugin.zig" <<'ZIG'
const bridge = @import("quicksilver_bridge");
export fn served_entry() u32 {
    return bridge.value();
}
ZIG
      ;;
    noop_bridge)
      cat > "$WORK/plugins/qwen4_hint8/src/quicksilver_bridge.zig" <<'ZIG'
pub fn value() u32 {
    return 1;
}
ZIG
      cat > "$WORK/plugins/qwen4_hint8/plugin.zig" <<'ZIG'
const bridge = @import("quicksilver_bridge");
export fn served_entry() u32 {
    return bridge.value();
}
ZIG
      ;;
    llm_only)
      cat > "$WORK/plugins/qwen4_hint8/src/quicksilver_bridge.zig" <<'ZIG'
pub fn value() u32 {
    return 1;
}
ZIG
      cat > "$WORK/plugins/qwen4_hint8/plugin.zig" <<'ZIG'
const qs = @import("quicksilver");
export fn served_entry() u32 {
    return qs.llm.llm_ext_magic;
}
ZIG
      ;;
    broken_head)
      cat > "$WORK/plugins/qwen4_hint8/src/quicksilver_bridge.zig" <<'ZIG'
const qs = @import("quicksilver");
const ext = qs.ext;
pub fn value() u32 {
    return ext.magic + qs.nonexistent_api_removed_on_main;
}
ZIG
      cat > "$WORK/plugins/qwen4_hint8/plugin.zig" <<'ZIG'
const bridge = @import("quicksilver_bridge");
export fn served_entry() u32 {
    return bridge.value();
}
ZIG
      ;;
  esac
}

commit_on_branch() {
  local branch="$1" mode="$2" msg="$3"
  git -C "$WORK" checkout -q -B "$branch"
  write_plugin_tree "$mode"
  git -C "$WORK" add -A
  git -C "$WORK" commit -q -m "$msg"
  git -C "$WORK" rev-parse HEAD
}

GOOD_SHA="$(commit_on_branch feat/quicksilver-metal good "good served plugin")"
git -C "$WORK" push -q origin feat/quicksilver-metal

NOOP_SHA="$(commit_on_branch feat/noop-bridge noop_bridge "skip bridge")"
git -C "$WORK" push -q origin feat/noop-bridge

LLM_ONLY_SHA="$(commit_on_branch feat/llm-only llm_only "reach qs.llm only")"
git -C "$WORK" push -q origin feat/llm-only

git -C "$WORK" checkout -q --detach "$GOOD_SHA"
printf '// fork-only change\n' >> "$WORK/plugins/qwen4_hint8/plugin.zig"
git -C "$WORK" add -A
git -C "$WORK" commit -q -m "fork-only commit"
FORK_SHA="$(git -C "$WORK" rev-parse HEAD)"
git -C "$WORK" push -q origin "${FORK_SHA}:refs/pull/99/head"

git -C "$WORK" checkout -q -b feat/side "$GOOD_SHA"
printf '// side branch\n' >> "$WORK/plugins/qwen4_hint8/plugin.zig"
git -C "$WORK" add -A
git -C "$WORK" commit -q -m "side branch commit"
SIDE_SHA="$(git -C "$WORK" rev-parse HEAD)"
git -C "$WORK" push -q origin feat/side

run_check() {
  ZIG_GLOBAL_CACHE_DIR="$GCACHE" \
    /bin/bash "$RUN_TEST" "$CHECK_SCRIPT" \
      --repo-url "$BARE" \
      --quicksilver-dir "$QS_DIR" \
      --kit-dir "$KIT_DIR" \
      --turbonax-dir "$TNX_DIR" \
      "$@" 2>&1
}

PIN="$TMP/served-plugin.pin"

printf '%s\n' "$GOOD_SHA" > "$PIN"
rc=0; out="$(run_check --pin-file "$PIN")" || rc=$?
if [ "$rc" -eq 0 ] && grep -Fq "PASS served-plugin-check (pr): $GOOD_SHA" <<< "$out"; then
  pass "S01 valid PR mode compiles and passes bridge canary"
else
  fail "S01 valid PR mode" "rc=$rc out=$out"
fi

printf 'https://evil.example/repo %s\n' "$GOOD_SHA" > "$PIN"
rc=0; out="$(run_check --pin-file "$PIN")" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "40-lowercase-hex" <<< "$out"; then
  pass "S02a pin with URL refused"
else
  fail "S02a pin with URL" "rc=$rc out=$out"
fi

printf '%s\n%s\n' "$GOOD_SHA" "$GOOD_SHA" > "$PIN"
rc=0; out="$(run_check --pin-file "$PIN")" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "40-lowercase-hex" <<< "$out"; then
  pass "S02b multi-line pin refused"
else
  fail "S02b multi-line pin" "rc=$rc out=$out"
fi

printf '%s\n' "$GOOD_SHA" > "$TMP/real-pin"
ln -sf "$TMP/real-pin" "$TMP/sym-pin"
rc=0; out="$(run_check --pin-file "$TMP/sym-pin")" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "must not be a symlink" <<< "$out"; then
  pass "S02c symlink pin refused"
else
  fail "S02c symlink pin" "rc=$rc out=$out"
fi

printf '%s\n' "$FORK_SHA" > "$PIN"
rc=0; out="$(run_check --pin-file "$PIN")" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "not reachable from any branch" <<< "$out"; then
  pass "S03 non-branch (fork/PR ref) commit refused by reachability check"
else
  fail "S03 reachability refusal" "rc=$rc out=$out"
fi

QS_BROKEN="$TMP/qs-broken"
cp -R "$QS_DIR" "$QS_BROKEN"
grep -v 'bridge_needed' "$QS_DIR/src/root.zig" > "$QS_BROKEN/src/root.zig"
printf '%s\n' "$GOOD_SHA" > "$PIN"
rc=0; out="$(ZIG_GLOBAL_CACHE_DIR="$GCACHE" /bin/bash "$RUN_TEST" "$CHECK_SCRIPT" \
  --repo-url "$BARE" --quicksilver-dir "$QS_BROKEN" --kit-dir "$KIT_DIR" --turbonax-dir "$TNX_DIR" \
  --pin-file "$PIN" 2>&1)" || rc=$?
want_msg="served plugin $GOOD_SHA does not compile against this head; update tests/consumer/served-plugin.pin to a plugin commit that does"
if [ "$rc" -ne 0 ] && grep -Fq "$want_msg" <<< "$out"; then
  pass "S04 broken head fails with exact named message"
else
  fail "S04 broken head message" "rc=$rc out=$out"
fi

printf '%s\n' "$NOOP_SHA" > "$PIN"
rc=0; out="$(run_check --pin-file "$PIN")" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "check did not compile the bridge" <<< "$out"; then
  pass "S05 canary refuses check that skips the bridge"
else
  fail "S05 noop bridge canary" "rc=$rc out=$out"
fi

printf '%s\n' "$LLM_ONLY_SHA" > "$PIN"
rc=0; out="$(run_check --pin-file "$PIN")" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "canary failed for the wrong reason" <<< "$out"; then
  pass "S06 canary refuses check failing inside Quicksilver qs.llm instead of src/quicksilver_bridge.zig"
else
  fail "S06 qs.llm-only canary" "rc=$rc out=$out"
fi

printf '%s\n' "$GOOD_SHA" > "$PIN"
rc=0; out="$(run_check --mode drift --served-branch feat/quicksilver-metal --pin-file "$PIN" --report-file "$TMP/report-ok.md")" || rc=$?
if [ "$rc" -eq 0 ] && grep -Fq "PASS served-plugin-drift" <<< "$out"; then
  pass "S07 drift mode passes when pin is ancestor and served head compiles"
else
  fail "S07 drift mode pass" "rc=$rc out=$out"
fi

printf '%s\n' "$SIDE_SHA" > "$PIN"
rc=0; out="$(run_check --mode drift --served-branch feat/quicksilver-metal --pin-file "$PIN" --report-file "$TMP/report-anc.md")" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "is not an ancestor of served branch" <<< "$out" && [ -s "$TMP/report-anc.md" ]; then
  pass "S08 drift mode flags non-ancestor pin and writes report"
else
  fail "S08 drift non-ancestor" "rc=$rc out=$out"
fi

git -C "$WORK" checkout -q feat/quicksilver-metal
write_plugin_tree broken_head
git -C "$WORK" add -A
git -C "$WORK" commit -q -m "served branch broke against main"
BROKEN_SERVED_SHA="$(git -C "$WORK" rev-parse HEAD)"
git -C "$WORK" push -q origin feat/quicksilver-metal
printf '%s\n' "$GOOD_SHA" > "$PIN"
rc=0; out="$(run_check --mode drift --served-branch feat/quicksilver-metal --pin-file "$PIN" --report-file "$TMP/report-brk.md")" || rc=$?
if [ "$rc" -ne 0 ] && grep -Fq "$BROKEN_SERVED_SHA" <<< "$out" && grep -Fq "failed semantic check" <<< "$out" && [ -s "$TMP/report-brk.md" ]; then
  pass "S09 drift mode flags broken served branch head and writes report"
else
  fail "S09 drift broken head" "rc=$rc out=$out"
fi

mkdir -p "$TMP/deep/a/b/real-tmp"
ln -s "$TMP/deep/a/b/real-tmp" "$TMP/sym-tmp"
printf '%s\n' "$GOOD_SHA" > "$PIN"
rc=0; out="$(TMPDIR="$TMP/sym-tmp" ZIG_GLOBAL_CACHE_DIR="$GCACHE" /bin/bash "$RUN_TEST" "$CHECK_SCRIPT" \
  --repo-url "$BARE" --quicksilver-dir "$QS_DIR" --kit-dir "$KIT_DIR" --turbonax-dir "$TNX_DIR" \
  --pin-file "$PIN" 2>&1)" || rc=$?
if [ "$rc" -eq 0 ] && grep -Fq "PASS served-plugin-check (pr): $GOOD_SHA" <<< "$out"; then
  pass "S10 symlinked TMPDIR of different depth resolves --fork via realpath"
else
  fail "S10 symlinked TMPDIR" "rc=$rc out=$out"
fi

echo "Summary: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
