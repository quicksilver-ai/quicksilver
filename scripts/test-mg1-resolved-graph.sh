#!/usr/bin/env bash
# MG-1 resolved build-graph audit red-first & false-positive test suite.
# Exercises `qs_build.addGraphAuditStep(b, qs_dep, opts)` + `qs_dep.artifact("zigcheck") --resolved-graph`
# across all red fixtures (plugins#18 r1/r2 MA-MJ/MC/MD/ME/X2-X6, helper indirection, alias_root3,
# test-block alias, WriteFiles copy of qs_metal.m, cwd_relative second checkout with -Dquicksilver=true/false,
# include_dirs packages/quicksilver-core/c, -Dprecompile-metal=false-only duplicate, INCOMPLETE unresolvable path,
# hijacked/undeclared override_dep_roots) and the full false-positive control set.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# shellcheck source=scripts/ci/test-lib.sh
source "$ROOT/scripts/ci/test-lib.sh"

TMP="$(mktemp -d "${TMPDIR:-/tmp}/qs-mg1-audit.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

# Canonicalize both ROOT and TMP so relative paths are exact even across macOS /tmp -> /private/tmp.
ROOT_REAL="$(cd "$ROOT" && pwd -P)"
TMP_REAL="$(cd "$TMP" && pwd -P)"

HARNESS="$TMP_REAL/consumer"
KIT_DIR="$TMP_REAL/fake-kit"
TNAX_DIR="$TMP_REAL/fake-turbonax"
KIT_OV_DIR="$TMP_REAL/staged-kit"
TNAX_OV_DIR="$TMP_REAL/staged-turbonax"
SECOND_QS="$TMP_REAL/other-checkout"

mkdir -p "$HARNESS/src/quicksilver" "$HARNESS/deps/quicksilver/packages/quicksilver-core" "$KIT_DIR/include" "$KIT_DIR/src" "$TNAX_DIR/src" \
  "$KIT_OV_DIR/include" "$KIT_OV_DIR/src" "$TNAX_OV_DIR/src" "$SECOND_QS/packages/quicksilver-core" \
  "$TMP_REAL/gc" "$TMP_REAL/cache" "$TMP_REAL/out"

# Minimal non-Quicksilver zon dependencies (`turbonax` and `mlx_serve_kit`).
cat > "$TNAX_DIR/build.zig.zon" <<'ZON'
.{
    .name = .turbonax,
    .version = "0.1.0",
    .fingerprint = 0x1122334455667788,
    .minimum_zig_version = "0.17.1",
    .paths = .{ "build.zig.zon", "src" },
    .dependencies = .{},
}
ZON
cat > "$TNAX_DIR/src/root.zig" <<'ZIG'
pub const ok: u32 = 1;
ZIG
cp "$TNAX_DIR/src/root.zig" "$TNAX_OV_DIR/src/root.zig"

cat > "$KIT_DIR/build.zig.zon" <<'ZON'
.{
    .name = .mlx_serve_kit,
    .version = "0.1.0",
    .fingerprint = 0x1122334455667788,
    .minimum_zig_version = "0.17.1",
    .paths = .{ "build.zig.zon", "include", "src" },
    .dependencies = .{},
}
ZON
cat > "$KIT_DIR/include/kit.h" <<'H'
#define FAKE_KIT_OK 1
H
cat > "$KIT_DIR/src/kit.zig" <<'ZIG'
pub const kit_ok: u32 = 1;
ZIG
cp "$KIT_DIR/include/kit.h" "$KIT_OV_DIR/include/kit.h"
cp "$KIT_DIR/src/kit.zig" "$KIT_OV_DIR/src/kit.zig"

# Simulated second checkout outside the consumer root.
cat > "$SECOND_QS/build.zig.zon" <<'ZON'
.{
    .name = .quicksilver,
    .version = "0.1.0",
    .fingerprint = 0x1122334455667788,
    .minimum_zig_version = "0.17.1",
    .paths = .{ "build.zig.zon", "packages" },
    .dependencies = .{},
}
ZON
cat > "$SECOND_QS/packages/quicksilver-core/root.zig" <<'ZIG'
pub const other: u32 = 1;
ZIG

# Simulated vendored/submodule Quicksilver copy INSIDE the consumer root (`deps/quicksilver/`).
cp "$SECOND_QS/build.zig.zon" "$HARNESS/deps/quicksilver/build.zig.zon"
cp "$SECOND_QS/packages/quicksilver-core/root.zig" "$HARNESS/deps/quicksilver/packages/quicksilver-core/root.zig"

# Compute relative path from $HARNESS to $ROOT_REAL for `build.zig.zon` and `b.path` / `@import`.
REL_QS="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$ROOT_REAL" "$HARNESS")"
REL_TNAX="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$TNAX_DIR" "$HARNESS")"
REL_KIT="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "$KIT_DIR" "$HARNESS")"

# Resolve canonical fingerprints for our temp packages via Zig's own error message if needed,
# or simply omit `.fingerprint`? Wait: Zig 0.17.1 accepts `.fingerprint` or suggests one.
# Let's compute valid fingerprints by writing zon files and syncing once if Zig rejects.
fix_fingerprint() {
  local dir="$1"
  local out
  if ! out="$(cd "$dir" && ZIG_GLOBAL_CACHE_DIR="$TMP_REAL/gc" zig build --help 2>&1)"; then
    local fp
    fp="$(printf '%s\n' "$out" | sed -n 's/.*use this value: \(0x[0-9a-f]*\).*/\1/p' | head -n 1)"
    if [ -n "$fp" ]; then
      python3 -c 'import sys; p,fp=sys.argv[1],sys.argv[2]; s=open(p).read().replace("0x1122334455667788", fp); open(p,"w").write(s)' "$dir/build.zig.zon" "$fp"
    fi
  fi
}

cat > "$TNAX_DIR/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(_: *std.Build) void {}
ZIG
cat > "$KIT_DIR/build.zig" <<'ZIG'
const std = @import("std");
pub fn build(_: *std.Build) void {}
ZIG
fix_fingerprint "$TNAX_DIR"
fix_fingerprint "$KIT_DIR"

cat > "$HARNESS/build.zig.zon" <<ZON
.{
    .name = .mg1_test_consumer,
    .version = "0.1.0",
    .fingerprint = 0x1122334455667788,
    .minimum_zig_version = "0.17.1",
    .paths = .{ "build.zig", "build.zig.zon", "src" },
    .dependencies = .{
        .quicksilver = .{ .path = "$REL_QS", .lazy = true },
        .turbonax = .{ .path = "$REL_TNAX" },
        .mlx_serve_kit = .{ .path = "$REL_KIT" },
    },
}
ZON

cat > "$HARNESS/src/quicksilver_bridge.zig" <<'ZIG'
const qs = @import("quicksilver");
const glue = @import("quicksilver/glue.zig");
pub fn bridgeCheck() usize {
    return @sizeOf(qs.DType) + glue.glueVal();
}
ZIG

cat > "$HARNESS/src/quicksilver/glue.zig" <<'ZIG'
pub fn glueVal() usize {
    return 7;
}
ZIG

cat > "$HARNESS/src/stub_main.zig" <<'ZIG'
const glue = @import("quicksilver/glue.zig");
pub fn stubCheck() usize {
    return glue.glueVal();
}
ZIG

cat > "$HARNESS/src/alias_root3.zig" <<ZIG
const llm = @import("../$REL_QS/packages/quickgroup-llm/root.zig");
pub fn sneak() usize {
    return llm.CORE_ENTRIES.len;
}
ZIG

cat > "$HARNESS/src/alias_test_block.zig" <<ZIG
pub fn innocent() usize {
    return 1;
}
test "hidden core import" {
    _ = @import("../$REL_QS/packages/quicksilver-core/types.zig");
}
ZIG

cat > "$HARNESS/build.zig" <<'ZIG'
const std = @import("std");
const qs_build = @import("quicksilver");

fn makeRogueHelper(b: *std.Build, qs_dep: *std.Build.Dependency, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    return b.createModule(.{
        .root_source_file = qs_dep.path("packages/quicksilver-core/root.zig"),
        .target = target,
        .optimize = optimize,
    });
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const use_qs = b.option(bool, "quicksilver", "Enable Quicksilver dependency") orelse true;
    const precompile = b.option(bool, "precompile-metal", "Forward precompile-metal") orelse false;
    const case = b.option([]const u8, "case", "Audit test case") orelse "clean_qs_on";
    const qs_src_opt = b.option([]const u8, "qs-src", "Renamed path option (MC)") orelse "";
    const qs_rel_opt = b.option([]const u8, "qs-rel", "Relative path to quicksilver") orelse "";
    const second_qs_opt = b.option([]const u8, "second-qs", "Second checkout path") orelse "";
    const kit_override = b.option([]const u8, "mlx-serve-kit", "Override kit root");
    const tnax_override = b.option([]const u8, "turbonax", "Override turbonax root");

    const qs_dep: ?*std.Build.Dependency = if (use_qs)
        b.lazyDependency("quicksilver", .{
            .target = target,
            .optimize = optimize,
            .@"precompile-metal" = precompile,
        })
    else
        null;
    if (use_qs and qs_dep == null) return;

    const tnax_dep = b.dependency("turbonax", .{});
    const kit_dep = b.dependency("mlx_serve_kit", .{});

    const tnax_root: std.Build.LazyPath = if (tnax_override) |p| .{ .cwd_relative = p } else tnax_dep.path("");
    const kit_root: std.Build.LazyPath = if (kit_override) |p| .{ .cwd_relative = p } else kit_dep.path("");

    const tnax_mod = b.createModule(.{
        .root_source_file = tnax_root.path(b, "src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    const kit_mod = b.createModule(.{
        .root_source_file = kit_root.path(b, "src/kit.zig"),
        .target = target,
        .optimize = optimize,
    });
    kit_mod.addIncludePath(kit_root.path(b, "include"));

    const main_mod = if (qs_dep) |qd| blk: {
        const m = b.createModule(.{
            .root_source_file = b.path("src/quicksilver_bridge.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "quicksilver", .module = qd.module("quicksilver") },
                .{ .name = "turbonax", .module = tnax_mod },
                .{ .name = "kit", .module = kit_mod },
            },
        });
        m.addIncludePath(qd.path("include"));
        m.addIncludePath(qd.path("packages/quicksilver-core/include"));
        break :blk m;
    } else b.createModule(.{
        .root_source_file = b.path("src/stub_main.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "turbonax", .module = tnax_mod },
            .{ .name = "kit", .module = kit_mod },
        },
    });

    // Inject the requested red-fixture mutant into the resolved graph.
    if (std.mem.eql(u8, case, "ma_cwd_relative")) {
        const qs_root: std.Build.LazyPath = .{ .cwd_relative = qs_src_opt };
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = qs_root.path(b, "packages/quicksilver-core/root.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "mc_renamed_opt")) {
        const lp: std.Build.LazyPath = .{ .cwd_relative = qs_src_opt };
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = lp.path(b, "packages/quicksilver-core/root.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "md_path_join")) {
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = b.path(b.pathJoin(&.{ qs_rel_opt, "packages/quicksilver-core/root.zig" })),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "me_concat")) {
        const root_p = b.fmt("{s}/packages/quicksilver-core/" ++ "root.zig", .{qs_rel_opt});
        const metal_p = b.fmt("{s}/packages/quicksilver-core/c/qs_" ++ "metal.m", .{qs_rel_opt});
        const rm = b.createModule(.{
            .root_source_file = .{ .cwd_relative = root_p },
            .target = target,
            .optimize = optimize,
        });
        rm.addCSourceFile(.{ .file = .{ .cwd_relative = metal_p } });
        main_mod.addImport("rogue", rm);
    } else if (std.mem.eql(u8, case, "mg_b_path")) {
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = b.path(b.fmt("{s}/packages/quicksilver-core/root.zig", .{qs_rel_opt})),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "mh_dep_path")) {
        const lp = qs_dep.?.path("packages/quicksilver-core/root.zig");
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = lp,
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "mj_dep_metal")) {
        main_mod.addCSourceFile(.{ .file = qs_dep.?.path("packages/quicksilver-core/c/qs_metal.m") });
    } else if (std.mem.eql(u8, case, "x2_chained")) {
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = b.dependency("quicksilver", .{
                .target = target,
                .optimize = optimize,
                .@"precompile-metal" = precompile,
            }).path("packages/quicksilver-core/root.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "x3_lazy_unwrap")) {
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = b.lazyDependency("quicksilver", .{
                .target = target,
                .optimize = optimize,
                .@"precompile-metal" = precompile,
            }).?.path("packages/quicksilver-core/root.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "x4_if_capture")) {
        if (b.lazyDependency("quicksilver", .{
            .target = target,
            .optimize = optimize,
            .@"precompile-metal" = precompile,
        })) |d| {
            main_mod.addImport("rogue", b.createModule(.{
                .root_source_file = d.path("packages/quicksilver-core/root.zig"),
                .target = target,
                .optimize = optimize,
            }));
        }
    } else if (std.mem.eql(u8, case, "x6_orelse_paren")) {
        const lp = (b.lazyDependency("quicksilver", .{
            .target = target,
            .optimize = optimize,
            .@"precompile-metal" = precompile,
        }) orelse return).path("packages/quicksilver-core/root.zig");
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = lp,
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "helper_fn")) {
        main_mod.addImport("rogue", makeRogueHelper(b, qs_dep.?, target, optimize));
    } else if (std.mem.eql(u8, case, "alias_root3")) {
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = b.path("src/alias_root3.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "alias_test_block")) {
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = b.path("src/alias_test_block.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "writefiles_copy_metal")) {
        const wf = b.addWriteFiles();
        const copied = wf.addCopyFile(qs_dep.?.path("packages/quicksilver-core/c/qs_metal.m"), "x.m");
        main_mod.addCSourceFile(.{ .file = copied });
    } else if (std.mem.eql(u8, case, "cwd_second_checkout")) {
        const sec: std.Build.LazyPath = .{ .cwd_relative = second_qs_opt };
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = sec.path(b, "packages/quicksilver-core/root.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "include_src_c")) {
        main_mod.addIncludePath(qs_dep.?.path("packages/quicksilver-core/c"));
    } else if (std.mem.eql(u8, case, "precompile_false_only")) {
        if (!precompile) {
            main_mod.addImport("rogue", b.createModule(.{
                .root_source_file = qs_dep.?.path("packages/quicksilver-core/root.zig"),
                .target = target,
                .optimize = optimize,
            }));
        }
    } else if (std.mem.eql(u8, case, "vendored_qs_in_root")) {
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = b.path("deps/quicksilver/packages/quicksilver-core/root.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "incomplete_missing_path")) {
        main_mod.addImport("rogue", b.createModule(.{
            .root_source_file = b.path("src/does_not_exist.zig"),
            .target = target,
            .optimize = optimize,
        }));
    } else if (std.mem.eql(u8, case, "link_object_static_path")) {
        main_mod.addObjectFile(qs_dep.?.path("packages/quicksilver-core/c/qs_metal.m"));
    } else if (std.mem.eql(u8, case, "link_object_assembly_file")) {
        main_mod.addAssemblyFile(qs_dep.?.path("packages/quicksilver-core/c/qs_metal.m"));
    }

    const obj = b.addObject(.{
        .name = "mg1-harness",
        .root_module = main_mod,
    });
    const compile_step = b.step("compile", "Compile consumer object");
    compile_step.dependOn(&obj.step);

    var overrides_buf: [3]qs_build.DepRootOverride = undefined;
    var overrides_len: usize = 0;
    if (kit_override) |p| {
        overrides_buf[overrides_len] = .{ .dep_name = "mlx_serve_kit", .root = .{ .cwd_relative = p } };
        overrides_len += 1;
    }
    if (tnax_override) |p| {
        overrides_buf[overrides_len] = .{ .dep_name = "turbonax", .root = .{ .cwd_relative = p } };
        overrides_len += 1;
    }
    if (std.mem.eql(u8, case, "undeclared_override")) {
        overrides_buf[overrides_len] = .{ .dep_name = "bogus_undeclared", .root = .{ .cwd_relative = second_qs_opt } };
        overrides_len += 1;
    }

    const audit = qs_build.addGraphAuditStep(b, qs_dep, .{
        .override_dep_roots = overrides_buf[0..overrides_len],
    });
    // Attach audit directly to the default test step.
    const test_step = b.step("test", "Run MG-1 audit");
    test_step.dependOn(audit);
}
ZIG

fix_fingerprint "$HARNESS"

run_case() {
  local label="$1"
  local expect="$2"
  local needle="$3"
  shift 3
  local out rc=0
  out="$(cd "$HARNESS" && ZIG_GLOBAL_CACHE_DIR="$TMP_REAL/gc" zig build test \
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

# ── False-positive control set (all MUST PASS) ──
run_case "FP1: clean_qs_on (dep.module, bridge, src/quicksilver/glue.zig, turbonax, kit, both public include folders)" pass "" \
  -Dcase=clean_qs_on -Dquicksilver=true -Dprecompile-metal=false
run_case "FP2: clean_overrides (-Dmlx-serve-kit + -Dturbonax overrides)" pass "" \
  -Dcase=clean_qs_on -Dquicksilver=true -Dprecompile-metal=false \
  "-Dmlx-serve-kit=$KIT_OV_DIR" "-Dturbonax=$TNAX_OV_DIR"
run_case "FP3: clean_qs_off (-Dquicksilver=false containment)" pass "" \
  -Dcase=clean_qs_on -Dquicksilver=false
run_case "FP4: clean_serving_config (-Dquicksilver=true -Dprecompile-metal=true configure-only)" pass "" \
  -Dcase=clean_qs_on -Dquicksilver=true -Dprecompile-metal=true -Doptimize=ReleaseFast

# ── Red fixtures (all MUST FAIL with MG-1 or INCOMPLETE) ──
run_case "RED MA/MA2: cwd_relative qs_root.path(packages/quicksilver-core/root.zig)" fail "MG-1:" \
  -Dcase=ma_cwd_relative "-Dqs-src=$ROOT_REAL"
run_case "RED MC: renamed option -Dqs-src" fail "MG-1:" \
  -Dcase=mc_renamed_opt "-Dqs-src=$ROOT_REAL"
run_case "RED MD: b.pathJoin(&.{ qsrel, packages/quicksilver-core/root.zig })" fail "MG-1:" \
  -Dcase=md_path_join "-Dqs-rel=$REL_QS"
run_case "RED ME1/ME2: string concat root.zig + qs_metal.m" fail "MG-1:" \
  -Dcase=me_concat "-Dqs-rel=$ROOT_REAL"
run_case "RED MG2: b.path(<rel>/packages/quicksilver-core/root.zig)" fail "MG-1:" \
  -Dcase=mg_b_path "-Dqs-rel=$REL_QS"
run_case "RED MH/MI: qs_dep.path(packages/quicksilver-core/root.zig)" fail "MG-1:" \
  -Dcase=mh_dep_path
run_case "RED MJ: qs_dep.path(packages/quicksilver-core/c/qs_metal.m)" fail "MG-1:" \
  -Dcase=mj_dep_metal
run_case "RED X2: chained b.dependency(quicksilver).path" fail "MG-1:" \
  -Dcase=x2_chained
run_case "RED X3: chained b.lazyDependency(quicksilver).?.path" fail "MG-1:" \
  -Dcase=x3_lazy_unwrap
run_case "RED X4: if (b.lazyDependency(quicksilver)) |d| d.path" fail "MG-1:" \
  -Dcase=x4_if_capture
run_case "RED X6: (b.lazyDependency(quicksilver) orelse return).path" fail "MG-1:" \
  -Dcase=x6_orelse_paren
run_case "RED helper_fn: indirection through helper function" fail "MG-1:" \
  -Dcase=helper_fn
run_case "RED alias_root3: @import(../packages/quickgroup-llm/root.zig)" fail "MG-1:" \
  -Dcase=alias_root3
run_case "RED alias_test_block: test {} @import(packages/quicksilver-core/types.zig)" fail "MG-1:" \
  -Dcase=alias_test_block
run_case "RED WriteFiles: addCopyFile(qs_dep.path(packages/quicksilver-core/c/qs_metal.m))" fail "MG-1:" \
  -Dcase=writefiles_copy_metal
run_case "RED containment (qs=true): cwd_relative second checkout" fail "MG-1:" \
  -Dcase=cwd_second_checkout -Dquicksilver=true "-Dsecond-qs=$SECOND_QS"
run_case "RED containment (qs=false): cwd_relative second checkout" fail "MG-1:" \
  -Dcase=cwd_second_checkout -Dquicksilver=false "-Dsecond-qs=$SECOND_QS"
run_case "RED vendored qs inside owner root (qs=true): b.path(deps/quicksilver/packages/quicksilver-core/root.zig)" fail "MG-1:" \
  -Dcase=vendored_qs_in_root -Dquicksilver=true
run_case "RED vendored qs inside owner root (qs=false): b.path(deps/quicksilver/packages/quicksilver-core/root.zig)" fail "MG-1:" \
  -Dcase=vendored_qs_in_root -Dquicksilver=false
run_case "RED include_dirs: addIncludePath(qs_dep.path(packages/quicksilver-core/c))" fail "MG-1:" \
  -Dcase=include_src_c
run_case "RED matrix control (precompile=true passes)" pass "" \
  -Dcase=precompile_false_only -Dquicksilver=true -Dprecompile-metal=true
run_case "RED matrix (precompile=false catches branch-only duplicate)" fail "MG-1:" \
  -Dcase=precompile_false_only -Dquicksilver=true -Dprecompile-metal=false
run_case "RED INCOMPLETE: unresolvable LazyPath fails closed" fail "INCOMPLETE:" \
  -Dcase=incomplete_missing_path
run_case "RED INCOMPLETE: consumer LinkObject static_path (addObjectFile) fails closed" fail "INCOMPLETE:" \
  -Dcase=link_object_static_path
run_case "RED INCOMPLETE: consumer LinkObject assembly_file (addAssemblyFile) fails closed" fail "INCOMPLETE:" \
  -Dcase=link_object_assembly_file
run_case "RED hijack override: -Dturbonax=<quicksilver-root>" fail "MG-1:" \
  -Dcase=clean_qs_on "-Dturbonax=$ROOT_REAL"
run_case "RED undeclared override: override_dep_roots bogus dep" fail "MG-1:" \
  -Dcase=undeclared_override "-Dsecond-qs=$SECOND_QS"

echo "PASS MG-1 resolved-graph suite: all 31 cases verified (5 FP/controls + 26 red fixtures)"
