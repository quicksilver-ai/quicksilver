#!/usr/bin/env bash
# MG-1 core resolved build-graph audit regression suite (C0-C8).
# Runs on an isolated temporary copy of the working tree so the repository is never mutated.
# Proves:
#   C0a/C0b: clean tree passes `mg1-graph-audit` under both `-Dprecompile-metal=false` and `=true`.
#   C1: duplicate module rooted at `packages/quicksilver-core/root.zig` outside `quicksilverModules` fails (`MG-1:`).
#   C2: relative alias root (`@import("types.zig")`) compiled outside `quicksilverModules` fails (`MG-1:`).
#   C3: root `build.zig` re-declaring a package-owned leaf (`packages/qsyaml/src/qsyaml.zig`) fails (`MG-1:`).
#   C4a/C4b: duplicate `packages/quickgroup-catalog/src/qs_aot.zig` module and (on macOS) duplicate `packages/quicksilver-core/c/qs_metal.m` fail (`MG-1:`).
#   C5: `WriteFiles.addCopyFile(b.path("packages/quicksilver-core/root.zig"), ...)` fails (`MG-1:`).
#   C6: duplicate `addTranslateC("packages/quicksilver-core/c/qs_metal.h")` outside `quicksilverModules` fails (`MG-1:`).
#   C7: `b.createModule("packages/quicksilver-core/root.zig")` reached only via a `b.addTest` top-level step fails (`MG-1:`).
#   C8: PG-Q control — `packages/quickpack/src/manifest.zig` listing `"packages/quickgroup-catalog/src/qs_aot.zig"` passes `zig build zigcheck-sources`.
#   C9 (macOS): dropping `-include qs_no_env.h` from `quicksilverModules` `qs_metal.m` flags fails (`MG-1:`).
#   C10: unresolved `src_path` (`b.path("packages/quicksilver-core/does_not_exist_mg1.zig")`) fails closed (`INCOMPLETE:`).
#   C11: unsupported `.generated` producer (`addConfigHeader`) fails closed (`INCOMPLETE:`).
#   C12: unresolved `.cwd_relative` `LazyPath` fails closed (`INCOMPLETE:`).
#   C13a/C13b: unsupported `link_object` kinds (`.static_path`, `.assembly_file`) fail closed (`INCOMPLETE:`).
#   C14: unreadable non-seed relative `@import` target fails closed (`ZC-READ`).
#   C15-C22 (#1196 T-REACH resolved-graph mutants):
#     C15: new unwired orphan test file fails (`T-REACH:`).
#     C16: file-scope alias `const at = std.Build.addTest` (unwired) fails (`T-REACH:`).
#     C17: `@field(b, "addTest")` (unwired) fails (`T-REACH:`).
#     C18: test compile step wired only via `addInstallArtifact` (no `Step.Run`) fails (`T-REACH:`).
#     C19: file-scope / helper-returned fixed filter leaving a named test uncovered fails (`T-REACH:`).
#     C20: dead nested `struct { fn helper(...) ... }` fails (`T-REACH:`).
#     C21: control — new test file wired to `test_step` via `b.addRunArtifact(addQsTest(...))` passes.
#     C22: control — CLI `-Dqs-filter=ENV-O` does not falsely trigger fixed-filter `T-REACH` failure.
#   C23/C24: a GPU test program that the build adds and the GPU step of ci.yml does not start fails (`GPU-RUN:`).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

MACOS_ONLY=0
while [ "$#" -gt 0 ]; do
  case "$1" in
    --macos-only) MACOS_ONLY=1 ;;
    *)
      echo "usage: $0 [--macos-only]" >&2
      exit 2
      ;;
  esac
  shift
done

if [ "$MACOS_ONLY" -eq 1 ] && [ "$(uname -s)" != "Darwin" ]; then
  echo "FAIL: --macos-only requires Darwin (got $(uname -s))" >&2
  exit 1
fi

TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-mg1-core.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

TMP_REAL="$(cd "$TMP" && pwd -P)"
WORK="$TMP_REAL/repo"
mkdir -p "$WORK" "$TMP_REAL/gc" "$TMP_REAL/cache" "$TMP_REAL/out"

# Copy what zigcheck walks in a checkout (tracked files and new ones that no ignore rule covers) without mutating
# `$ROOT`: `zigcheck-sources` checks a whole repository, so every folder of `tools/zigcheck/roots.tsv` must be there.
git -C "$ROOT" ls-files -z --cached --others --exclude-standard |
  tar -C "$ROOT" --null -T - -cf - | tar -xf - -C "$WORK"

cp "$WORK/build.zig" "$TMP_REAL/build.zig.orig"
cp "$WORK/packages/quicksilver-core/build.zig" "$TMP_REAL/core-build.zig.orig"
cp "$WORK/packages/quickpack/src/manifest.zig" "$TMP_REAL/manifest.zig.orig"

restore_work() {
  cp "$TMP_REAL/build.zig.orig" "$WORK/build.zig"
  cp "$TMP_REAL/core-build.zig.orig" "$WORK/packages/quicksilver-core/build.zig"
  cp "$TMP_REAL/manifest.zig.orig" "$WORK/packages/quickpack/src/manifest.zig"
  rm -rf "$WORK/packages/quicksilver-core/_mg1_probe_alias.zig" "$WORK/packages/quicksilver-core/_mg1_unreadable_sub.zig" "$WORK/packages/quicksilver-core/_treach_probe_test.zig"
}

inject_before_core_audit() {
  local snippet="$1"
  qs_run_python_block python3 - "$WORK/build.zig" "$snippet" <<'PY'
import sys
path, snippet = sys.argv[1], sys.argv[2]
src = open(path, encoding="utf-8").read()
anchor = "    if (b.pkg_hash.len == 0) {"
idx = src.rfind(anchor)
assert idx != -1, "missing core audit anchor in build.zig"
open(path, "w", encoding="utf-8").write(src[:idx] + snippet + "\n" + src[idx:])
PY
}

run_case() {
  local label="$1"
  local expect="$2"
  local needle="$3"
  local step="$4"
  shift 4
  local out rc=0
  out="$(cd "$WORK" && ZIG_GLOBAL_CACHE_DIR="$TMP_REAL/gc" zig build "$step" \
    --cache-dir "$TMP_REAL/cache" \
    --prefix "$TMP_REAL/out" \
    "$@" 2>&1)" || rc=$?
  if [ "$expect" = "pass" ]; then
    if [ "$rc" -ne 0 ]; then
      echo "FAIL [$label]: expected PASS, got rc=$rc" >&2
      printf '%s\n' "$out" >&2
      exit 1
    fi
    echo "PASS [$label] (expected PASS)"
  else
    if [ "$rc" -eq 0 ]; then
      echo "FAIL [$label]: expected FAIL ($needle), but passed rc=0!" >&2
      exit 1
    fi
    if ! grep -Fq "$needle" <<< "$out"; then
      echo "FAIL [$label]: failed rc=$rc but missing expected diagnostic '$needle'" >&2
      printf '%s\n' "$out" >&2
      exit 1
    fi
    echo "PASS [$label] (caught: $needle)"
  fi
}

# C0a & C0b: clean baseline under both precompile-metal settings.
if [ "$MACOS_ONLY" -eq 0 ]; then
run_case "C0a: clean baseline (-Dprecompile-metal=false)" pass "" mg1-graph-audit -Dprecompile-metal=false
run_case "C0b: clean baseline (-Dprecompile-metal=true)" pass "" mg1-graph-audit -Dprecompile-metal=true

# C1: duplicate module rooted at packages/quicksilver-core/root.zig outside quicksilverModules.
restore_work
inject_before_core_audit '    _ = b.addModule("rogue_root", .{ .root_source_file = b.path("packages/quicksilver-core/root.zig"), .target = target, .optimize = optimize });'
run_case "C1: duplicate packages/quicksilver-core/root.zig module" fail "MG-1:" mg1-graph-audit -Dprecompile-metal=false

# C2: relative alias root (@import("types.zig")) compiled outside quicksilverModules.
restore_work
cat > "$WORK/packages/quicksilver-core/_mg1_probe_alias.zig" <<'ZIG'
pub const T = @import("types.zig");
ZIG
inject_before_core_audit '    _ = b.addModule("rogue_alias", .{ .root_source_file = b.path("packages/quicksilver-core/_mg1_probe_alias.zig"), .target = target, .optimize = optimize });'
run_case "C2: relative alias root importing packages/quicksilver-core/types.zig" fail "MG-1:" mg1-graph-audit -Dprecompile-metal=false

# C3: root build.zig re-declaring package-owned leaf (packages/qsyaml/src/qsyaml.zig).
restore_work
inject_before_core_audit '    _ = b.addModule("rogue_qsyaml", .{ .root_source_file = b.path("packages/qsyaml/src/qsyaml.zig"), .target = target, .optimize = optimize });'
run_case "C3: duplicate package-owned leaf (qsyaml)" fail "MG-1:" mg1-graph-audit -Dprecompile-metal=false

# C4a: duplicate packages/quickgroup-catalog/src/qs_aot.zig module outside quicksilverModules.
restore_work
inject_before_core_audit '    _ = b.addModule("rogue_aot", .{ .root_source_file = b.path("packages/quickgroup-catalog/src/qs_aot.zig"), .target = target, .optimize = optimize });'
run_case "C4a: duplicate packages/quickgroup-catalog/src/qs_aot.zig module" fail "MG-1:" mg1-graph-audit -Dprecompile-metal=false
fi

# C4b (macOS): duplicate C/ObjC compile of packages/quicksilver-core/c/qs_metal.m outside quicksilverModules.
if [ "$(uname -s)" = "Darwin" ]; then
  restore_work
  inject_before_core_audit '    const rogue_m = b.addModule("rogue_metal", .{ .target = target, .optimize = optimize }); rogue_m.addCSourceFile(.{ .file = b.path("packages/quicksilver-core/c/qs_metal.m"), .flags = &.{} });'
  run_case "C4b: duplicate packages/quicksilver-core/c/qs_metal.m compile" fail "MG-1:" mg1-graph-audit -Dprecompile-metal=false
fi

if [ "$MACOS_ONLY" -eq 0 ]; then
# C5: WriteFiles copy of packages/quicksilver-core/root.zig compiled as a module outside quicksilverModules.
restore_work
inject_before_core_audit '    const rogue_wf = b.addWriteFiles(); const rogue_cp = rogue_wf.addCopyFile(b.path("packages/quicksilver-core/root.zig"), "copied_root.zig"); _ = b.addModule("rogue_wf_mod", .{ .root_source_file = rogue_cp, .target = target, .optimize = optimize });'
run_case "C5: WriteFiles copy of packages/quicksilver-core/root.zig" fail "MG-1:" mg1-graph-audit -Dprecompile-metal=false

# C6: duplicate addTranslateC of packages/quicksilver-core/c/qs_metal.h outside quicksilverModules.
restore_work
inject_before_core_audit '    const rogue_tc = b.addTranslateC(.{ .root_source_file = b.path("packages/quicksilver-core/c/qs_metal.h"), .target = target, .optimize = optimize }); _ = b.addModule("rogue_tc_mod", .{ .root_source_file = rogue_tc.getOutput(), .target = target, .optimize = optimize });'
run_case "C6: duplicate TranslateC of packages/quicksilver-core/c/qs_metal.h" fail "MG-1:" mg1-graph-audit -Dprecompile-metal=false

# C7: createModule(packages/quicksilver-core/root.zig) reached only through a b.addTest top-level step.
restore_work
inject_before_core_audit '    const rogue_tm = b.createModule(.{ .root_source_file = b.path("packages/quicksilver-core/root.zig"), .target = target, .optimize = optimize }); const rogue_te = b.addTest(.{ .name = "rogue-test", .root_module = rogue_tm }); b.step("rogue-test-only", "rogue").dependOn(&rogue_te.step);'
run_case "C7: createModule reached only through b.addTest step" fail "MG-1:" mg1-graph-audit -Dprecompile-metal=false

# C8: PG-Q control — non-build source literal "packages/quickgroup-catalog/src/qs_aot.zig" in manifest.zig MUST NOT be flagged.
restore_work
printf '\npub const mg1_pg_q_probe = [_][]const u8{"packages/quickgroup-catalog/src/qs_aot.zig"};\n' >> "$WORK/packages/quickpack/src/manifest.zig"
# $WORK is only a part of the tree, so this names the source rules (zigcheck-sources): zigcheck also checks the whole package graph.
run_case "C8: PG-Q manifest.zig listing packages/quickgroup-catalog/src/qs_aot.zig passes zigcheck-sources" pass "" zigcheck-sources -Dprecompile-metal=false
fi

# C9 (macOS): dropping `-include qs_no_env.h` from the `qs_metal.m` flags of the core (`packages/quicksilver-core/build.zig`) fails (`MG-1:`).
if [ "$(uname -s)" = "Darwin" ]; then
  restore_work
  qs_run_python_block python3 - "$WORK/packages/quicksilver-core/build.zig" <<'PY'
import sys
p = sys.argv[1]
s = open(p, encoding="utf-8").read()
needle = "quickdevice_build.objcFlagsForDep(b, qdev, opts.test_probes)"
assert needle in s, "missing objcFlagsForDep in packages/quicksilver-core/build.zig"
open(p, "w", encoding="utf-8").write(s.replace(needle, '&.{ "-fobjc-arc" }', 1))
PY
  run_case "C9: dropping -include qs_no_env.h from the core's qs_metal.m" fail "is missing -include" mg1-graph-audit -Dprecompile-metal=false
fi

if [ "$MACOS_ONLY" -eq 0 ]; then
# C10: unresolved src_path fails closed (`INCOMPLETE:`).
restore_work
inject_before_core_audit '    _ = b.addModule("rogue_missing", .{ .root_source_file = b.path("packages/quicksilver-core/does_not_exist_mg1.zig"), .target = target, .optimize = optimize });'
run_case "C10: unresolved src_path fails closed" fail "INCOMPLETE:" mg1-graph-audit -Dprecompile-metal=false

# C11 (G): unsupported `.generated` producer (config_header) fails closed (`INCOMPLETE:`).
restore_work
inject_before_core_audit '    const rogue_ch = b.addConfigHeader(.{}, .{ .MG1_PROBE = 1 }); _ = b.addModule("rogue_ch_mod", .{ .root_source_file = rogue_ch.getOutputFile(), .target = target, .optimize = optimize });'
run_case "C11: unsupported generated producer (config_header) fails closed" fail "INCOMPLETE:" mg1-graph-audit -Dprecompile-metal=false

# C12 (H): unresolved `.cwd_relative` LazyPath fails closed (`INCOMPLETE:`).
restore_work
inject_before_core_audit '    _ = b.addModule("rogue_cwd_missing", .{ .root_source_file = .{ .cwd_relative = "/nonexistent/mg1_missing_cwd.zig" }, .target = target, .optimize = optimize });'
run_case "C12: unresolved cwd_relative LazyPath fails closed" fail "INCOMPLETE:" mg1-graph-audit -Dprecompile-metal=false

# C13a (#884): unsupported link_object kind `.static_path` (`addObjectFile`) fails closed (`INCOMPLETE:`).
restore_work
inject_before_core_audit '    const rogue_obj_m = b.addModule("rogue_static_obj", .{ .target = target, .optimize = optimize }); rogue_obj_m.addObjectFile(b.path("packages/quicksilver-core/root.zig"));'
run_case "C13a: unsupported link_object static_path fails closed" fail "INCOMPLETE:" mg1-graph-audit -Dprecompile-metal=false

# C13b (#884): unsupported link_object kind `.assembly_file` (`addAssemblyFile`) fails closed (`INCOMPLETE:`).
restore_work
inject_before_core_audit '    const rogue_asm_m = b.addModule("rogue_asm", .{ .target = target, .optimize = optimize }); rogue_asm_m.addAssemblyFile(b.path("packages/quicksilver-core/root.zig"));'
run_case "C13b: unsupported link_object assembly_file fails closed" fail "INCOMPLETE:" mg1-graph-audit -Dprecompile-metal=false

# C14 (#884): unreadable non-seed relative `@import` target fails closed (`ZC-READ`).
restore_work
mkdir -p "$WORK/packages/quicksilver-core/_mg1_unreadable_sub.zig"
cat > "$WORK/packages/quicksilver-core/_mg1_probe_alias.zig" <<'ZIG'
pub const U = @import("_mg1_unreadable_sub.zig");
ZIG
inject_before_core_audit '    _ = b.addModule("rogue_unreadable_sub", .{ .root_source_file = b.path("packages/quicksilver-core/_mg1_probe_alias.zig"), .target = target, .optimize = optimize });'
run_case "C14: unreadable non-seed @import target fails closed" fail "ZC-READ" mg1-graph-audit -Dprecompile-metal=false

# C15 (#1196): new orphan test file not wired into any gate step fails T-REACH.
restore_work
cat > "$WORK/packages/quicksilver-core/_treach_probe_test.zig" <<'ZIG'
test "orphan probe" {}
ZIG
run_case "C15: unwired orphan test file fails T-REACH" fail "T-REACH:" mg1-graph-audit -Dprecompile-metal=false

# C16 (#1196): file-scope alias `const at = std.Build.addTest` unwired fails T-REACH.
restore_work
cat > "$WORK/packages/quicksilver-core/_treach_probe_test.zig" <<'ZIG'
test "alias probe" {}
ZIG
inject_before_core_audit '    const treach_alias_m = b.createModule(.{ .root_source_file = b.path("packages/quicksilver-core/_treach_probe_test.zig"), .target = target, .optimize = optimize }); const treach_at = std.Build.addTest; _ = treach_at(b, .{ .name = "treach-alias", .root_module = treach_alias_m });'
run_case "C16: unwired std.Build.addTest alias fails T-REACH" fail "T-REACH:" mg1-graph-audit -Dprecompile-metal=false

# C17 (#1196): `@field(std.Build, "addTest")` wired only to a non-gate top-level step fails T-REACH.
restore_work
cat > "$WORK/packages/quicksilver-core/_treach_probe_test.zig" <<'ZIG'
test "atfield probe" {}
ZIG
inject_before_core_audit '    const treach_af_m = b.createModule(.{ .root_source_file = b.path("packages/quicksilver-core/_treach_probe_test.zig"), .target = target, .optimize = optimize }); const treach_af_t = @field(std.Build, "addTest")(b, .{ .name = "treach-af", .root_module = treach_af_m }); b.step("treach-non-gate", "non-gate").dependOn(&b.addRunArtifact(treach_af_t).step);'
run_case "C17: @field(std.Build, \"addTest\") on non-gate step fails T-REACH" fail "T-REACH:" mg1-graph-audit -Dprecompile-metal=false

# C18 (#1196): test compile step wired only via addInstallArtifact (no Step.Run) fails T-REACH.
restore_work
cat > "$WORK/packages/quicksilver-core/_treach_probe_test.zig" <<'ZIG'
test "install only probe" {}
ZIG
inject_before_core_audit '    const treach_io_m = b.createModule(.{ .root_source_file = b.path("packages/quicksilver-core/_treach_probe_test.zig"), .target = target, .optimize = optimize }); const treach_io_t = addQsTest(b, "treach-install-only", treach_io_m, filters); test_step.dependOn(&b.addInstallArtifact(treach_io_t, .{}).step);'
run_case "C18: install-only test (no Step.Run) fails T-REACH" fail "T-REACH:" mg1-graph-audit -Dprecompile-metal=false

# C19 (#1196): helper-returned fixed filter leaving named test "beta" uncovered fails T-REACH (unnamed test {} still allowed).
restore_work
cat > "$WORK/packages/quicksilver-core/_treach_probe_test.zig" <<'ZIG'
test "alpha" {}
test {}
test "beta" {}
ZIG
inject_before_core_audit '    const treach_flt_helper = struct { fn only() []const []const u8 { return &.{"alpha"}; } }; const treach_flt_m = b.createModule(.{ .root_source_file = b.path("packages/quicksilver-core/_treach_probe_test.zig"), .target = target, .optimize = optimize }); const treach_flt_t = addQsTest(b, "treach-flt", treach_flt_m, treach_flt_helper.only()); test_step.dependOn(&b.addRunArtifact(treach_flt_t).step);'
run_case "C19: helper-returned fixed filter missing test beta fails T-REACH" fail "test 'beta' in 'packages/quicksilver-core/_treach_probe_test.zig'" mg1-graph-audit -Dprecompile-metal=false

# C20 (#1196): dead nested struct helper never called from build() fails T-REACH.
restore_work
cat > "$WORK/packages/quicksilver-core/_treach_probe_test.zig" <<'ZIG'
test "dead nested probe" {}
ZIG
inject_before_core_audit '    const TreachDead = struct { pub fn addQsTestDead(bb: *std.Build, ts: *std.Build.Step, tgt: std.Build.ResolvedTarget, opt: std.builtin.OptimizeMode) void { const dm = bb.createModule(.{ .root_source_file = bb.path("packages/quicksilver-core/_treach_probe_test.zig"), .target = tgt, .optimize = opt }); ts.dependOn(&bb.addRunArtifact(bb.addTest(.{ .name = "dead", .root_module = dm })).step); } }; _ = TreachDead;'
run_case "C20: dead nested helper fails T-REACH" fail "T-REACH:" mg1-graph-audit -Dprecompile-metal=false

# C21 (#1196): control — new test file properly wired to test_step via b.addRunArtifact passes.
restore_work
cat > "$WORK/packages/quicksilver-core/_treach_probe_test.zig" <<'ZIG'
test "wired control" {}
ZIG
inject_before_core_audit '    const treach_ok_m = b.createModule(.{ .root_source_file = b.path("packages/quicksilver-core/_treach_probe_test.zig"), .target = target, .optimize = optimize }); const treach_ok_t = addQsTest(b, "treach-ok", treach_ok_m, filters); test_step.dependOn(&b.addRunArtifact(treach_ok_t).step);'
run_case "C21: control wired test root passes T-REACH" pass "" mg1-graph-audit -Dprecompile-metal=false

# C22 (#1196): control — developer CLI -Dqs-filter does not falsely trigger fixed-filter T-REACH failures.
restore_work
run_case "C22: control -Dqs-filter=ENV-O passes mg1-graph-audit" pass "" mg1-graph-audit -Dprecompile-metal=false -Dqs-filter=ENV-O

# C23 / C24: a fifth GPU test program, once only installed by gpu-test-build and once only started by gpu-test, while ci.yml starts neither.
gpu_probe='    const gpu_probe = b.addExecutable(.{ .name = "gpu-probe", .root_module = b.createModule(.{ .root_source_file = b.path("packages/quickmlx/test/quant_admit_rows.zig"), .target = target, .optimize = optimize }) });'
restore_work
inject_before_core_audit "$gpu_probe gpu_build_step.dependOn(&b.addInstallArtifact(gpu_probe, .{}).step);"
run_case "C23: GPU program built by gpu-test-build and not started fails GPU-RUN" fail "GPU test program 'gpu-probe' is built" mg1-graph-audit -Dprecompile-metal=false
restore_work
inject_before_core_audit "$gpu_probe gpu_step.dependOn(&b.addRunArtifact(gpu_probe).step);"
run_case "C24: GPU program of gpu-test that CI does not start fails GPU-RUN" fail "GPU test program 'gpu-probe' is built" mg1-graph-audit -Dprecompile-metal=false
fi

restore_work
if [ "$MACOS_ONLY" -eq 1 ]; then
  echo "PASS MG-1 macOS-only suite: C4b + C9 verified"
else
  echo "PASS MG-1 + T-REACH core resolved-graph suite: all cases verified (C0a-C24)"
fi
