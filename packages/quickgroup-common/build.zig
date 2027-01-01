// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
const mm_args = @import("math_mode_args.zig");
const nonfinite_splice = @import("nonfinite_splice.zig");
const quickdevice_build = @import("quickdevice");

/// `qs_kernel.h` with `qs_nonfinite.h` in it, as kernel generators need it.
pub const QS_KERNEL_H: []const u8 = nonfinite_splice.flattenComptime(
    @embedFile("include/qs_kernel.h"),
    @import("qs_nonfinite").HEADER,
);

/// A kernel group with the `.unit` files that describe its standalone kernels.
pub const Group = struct {
    name: []const u8,
    /// Has the files of the group in `folder`.
    pkg: *std.Build,
    folder: []const u8 = ".",
    /// Paths in `folder`, each `<kernel file>.unit`.
    unit_files: []const []const u8,

    /// Gives `run` the `--group` arguments that `group_files.zig` reads.
    pub fn addUnitArgs(self: Group, run: *std.Build.Step.Run) void {
        run.addArgs(&.{ "--group", self.name });
        run.addDirectoryArg(self.pkg.path(self.folder));
        for (self.unit_files) |unit| {
            run.addFileArg(self.path(unit));
            run.addFileInput(self.path(unit[0 .. unit.len - ".unit".len]));
        }
    }

    fn path(self: Group, rel_path: []const u8) std.Build.LazyPath {
        return self.pkg.path(inFolder(self.pkg, self.folder, rel_path));
    }
};

fn inFolder(b: *std.Build, folder: []const u8, rel_path: []const u8) []const u8 {
    return if (std.mem.eql(u8, folder, ".")) rel_path else b.fmt("{s}/{s}", .{ folder, rel_path });
}

/// Finds the `.unit` files under `kernels/`. A standalone kernel without one stops the build (#1424).
pub fn kernelGroup(name: []const u8, pkg: *std.Build, folder: []const u8) Group {
    const files = quickdevice_build.collectTrackedDirFiles(pkg, inFolder(pkg, folder, "kernels"), .{ .recursive = true });
    var units: std.ArrayList([]const u8) = .empty;
    var described: std.StringHashMapUnmanaged(void) = .empty;
    for (files) |file| {
        if (!std.mem.endsWith(u8, file, ".unit")) continue;
        units.append(pkg.allocator, pkg.fmt("kernels/{s}", .{file})) catch @panic("OOM");
        described.put(pkg.allocator, file[0 .. file.len - ".unit".len], {}) catch @panic("OOM");
    }
    for (files) |file| {
        const standalone = for ([_][]const u8{ ".metal", ".qk.hpp", ".s" }) |ext| {
            if (std.mem.endsWith(u8, file, ext)) break true;
        } else false;
        if (standalone and !described.contains(file)) {
            std.debug.panic("missing .unit sidecar for 'kernels/{s}' of the kernel group {s} (#1424)", .{ file, name });
        }
    }
    return .{ .name = name, .pkg = pkg, .folder = folder, .unit_files = units.items };
}

/// The smoke kernel of this package. `pkg` is the builder of this package.
pub fn smokeGroup(pkg: *std.Build) Group {
    return .{ .name = "common", .pkg = pkg, .unit_files = &.{"include/qs_smoke_kernel.qk.hpp.unit"} };
}

/// The program `metal-flatten`. `b` owns it; `pkg` is the builder of this package.
pub fn addFlatten(b: *std.Build, pkg: *std.Build) *std.Build.Step.Compile {
    return b.addExecutable(.{
        .name = "metal-flatten",
        .root_module = b.createModule(.{
            .root_source_file = pkg.path("metal_flatten.zig"),
            .target = b.graph.host,
            .optimize = .ReleaseFast,
        }),
    });
}

/// The `backends.tsv` that the root file of a kernel group embeds.
pub fn addBackendsTsv(b: *std.Build, pkg: *std.Build, group: Group) std.Build.LazyPath {
    const run = b.addRunArtifact(addFlatten(b, pkg));
    run.setName(b.fmt("metal-flatten (backends of {s})", .{group.name}));
    run.addArg("--backends-table");
    const table = run.addOutputFileArg("backends.tsv");
    group.addUnitArgs(run);
    return table;
}

/// The module `quickgroup_common_header`. It imports `op_contract`, which a group must take from here.
pub fn addHeader(b: *std.Build, pkg: *std.Build, target: std.Build.ResolvedTarget, optimize: std.builtin.OptimizeMode) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = pkg.path("header.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{
            .name = "op_contract",
            .module = pkg.dependency("op_contract", .{ .target = target, .optimize = optimize }).module("op_contract"),
        }},
    });
    mod.addAnonymousImport("qs_nonfinite_h", .{
        .root_source_file = pkg.dependency("qs_nonfinite", .{}).path("qs_nonfinite.h"),
    });
    return mod;
}

/// Build options locating the single-owner Metal toolchain verifier (`scripts/ci/fetch-pinned.sh`).
/// Must be an absolute path; empty or relative values fail closed at runtime before any spawn.
fn addValidatorOptions(
    b: *std.Build,
    fetch_pinned_path: []const u8,
) *std.Build.Step.Options {
    const opts = b.addOptions();
    opts.addOption([]const u8, "fetch_pinned_path", fetch_pinned_path);
    return opts;
}

fn addValidateCli(
    b: *std.Build,
    optimize: std.builtin.OptimizeMode,
    root_source: std.Build.LazyPath,
    cli_smoke_msl_mod: *std.Build.Module,
    metal_verify_mod: *std.Build.Module,
    val_opts: *std.Build.Step.Options,
) *std.Build.Step.Compile {
    const math_mode_args_host_mod = b.createModule(.{
        .root_source_file = b.path("math_mode_args.zig"),
        .target = b.graph.host,
        .optimize = optimize,
    });
    const qsyaml_host_mod = b.dependency("qsyaml", .{
        .target = b.graph.host,
        .optimize = optimize,
    }).module("qsyaml");
    const cli_mod = b.createModule(.{
        .root_source_file = root_source,
        .target = b.graph.host,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_smoke_msl", .module = cli_smoke_msl_mod },
            .{ .name = "metal_verify_record", .module = metal_verify_mod },
            .{ .name = "math_mode_args", .module = math_mode_args_host_mod },
            .{ .name = "qsyaml", .module = qsyaml_host_mod },
        },
    });
    cli_mod.addOptions("kg_val_opts", val_opts);
    return b.addExecutable(.{
        .name = "qs-kg-validate",
        .root_module = cli_mod,
    });
}

fn addCliTestOptions(
    b: *std.Build,
    val_cli: *std.Build.Step.Compile,
) *std.Build.Step.Options {
    const opts = b.addOptions();
    opts.addOptionPath("validate_cli_path", val_cli.getEmittedBin());
    return opts;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const fetch_pinned_opt = b.option([]const u8, "fetch_pinned_path", "Path to scripts/ci/fetch-pinned.sh") orelse "";

    const nonfinite_dep = b.dependency("qs_nonfinite", .{});

    const ptx_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "c++" });
    ptx_cmd.setName("quickgroup-common-smoke-ptx");
    ptx_cmd.addArgs(&.{ "-x", "c++", "-target", "nvptx64-cuda", "-mcpu=sm_86", "-O2" });
    ptx_cmd.addArgs(mm_args.cliFlags("zig_nvptx", "precise"));
    ptx_cmd.addArgs(&.{ "-Wno-unused-command-line-argument", "-S", "-I" });
    ptx_cmd.addDirectoryArg(b.path("include"));
    ptx_cmd.addArg("-I");
    ptx_cmd.addDirectoryArg(nonfinite_dep.path("."));
    ptx_cmd.addFileArg(b.path("include/qs_smoke_kernel.qk.hpp"));
    ptx_cmd.addArg("-o");
    const ptx_out = ptx_cmd.addOutputFileArg("qs_smoke_sm86.ptx");

    const val_opts = addValidatorOptions(b, fetch_pinned_opt);
    const math_mode_args_mod = b.addModule("math_mode_args", .{
        .root_source_file = b.path("math_mode_args.zig"),
        .target = target,
        .optimize = optimize,
    });

    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_mod = qsyaml_dep.module("qsyaml");
    const hdr_mod = addHeader(b, b, target, optimize);
    b.modules.put(b.allocator, b.dupe("quickgroup_common_header"), hdr_mod) catch @panic("OOM");
    b.addNamedLazyPath("qs_kernel_h", b.addWriteFiles().add("qs_kernel.h", QS_KERNEL_H));
    // The script reads the table beside it, so a step that runs the script also needs the table as a file input.
    b.addNamedLazyPath("metal_toolchain_sh", b.path("metal_toolchain.sh"));
    b.addNamedLazyPath("metal_toolchain_tsv", b.path("metal_toolchain.tsv"));
    const metal_cli_mod = b.addModule("metal_cli", .{
        .root_source_file = b.path("src/metal_cli.zig"),
        .target = target,
        .optimize = optimize,
    });
    const metal_verify_mod = b.addModule("metal_verify_record", .{
        .root_source_file = b.path("src/metal_verify_record.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "metal_cli", .module = metal_cli_mod }},
    });
    const smoke_msl_mod = b.addModule("quickgroup_common_smoke_msl", .{
        .root_source_file = b.path("smoke_msl.zig"),
        .imports = &.{.{ .name = "quickgroup_common_header", .module = hdr_mod }},
    });
    const mod = b.addModule("quickgroup_common", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "quickgroup_common_header", .module = hdr_mod },
            .{ .name = "quickgroup_common_smoke_msl", .module = smoke_msl_mod },
            .{ .name = "metal_verify_record", .module = metal_verify_mod },
            .{ .name = "math_mode_args", .module = math_mode_args_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
        },
    });
    mod.addAnonymousImport("qs_smoke_sm86.ptx", .{ .root_source_file = ptx_out });
    mod.addOptions("kg_val_opts", val_opts);

    const val_cli = addValidateCli(b, optimize, b.path("src/validate_cli.zig"), smoke_msl_mod, metal_verify_mod, val_opts);
    b.installArtifact(val_cli);
    mod.addOptions("kg_cli_test_opts", addCliTestOptions(b, val_cli));

    const unit_tests = b.addTest(.{
        .name = "quickgroup-common-test",
        .root_module = mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);
    const hdr_tests = b.addTest(.{
        .name = "quickgroup-common-header-test",
        .root_module = hdr_mod,
    });
    const run_hdr_tests = b.addRunArtifact(hdr_tests);
    const metal_cli_tests = b.addTest(.{
        .name = "metal-cli-test",
        .root_module = metal_cli_mod,
    });
    const run_metal_cli_tests = b.addRunArtifact(metal_cli_tests);
    const metal_verify_tests = b.addTest(.{
        .name = "metal-verify-record-test",
        .root_module = metal_verify_mod,
    });
    const run_metal_verify_tests = b.addRunArtifact(metal_verify_tests);

    // Compile and run the REAL `qs_kernel.h` HIP/AMDGCN branch in both precise and fast modes for Wave32 & Wave64.
    const nvptx_prec = mm_args.cliFlags("zig_nvptx", "precise");
    const nvptx_fast = mm_args.cliFlags("zig_nvptx", "fast");
    const w64_precise_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    w64_precise_mod.addIncludePath(b.path("include"));
    w64_precise_mod.addIncludePath(nonfinite_dep.path("."));
    w64_precise_mod.addCSourceFile(.{
        .file = b.path("test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", nvptx_prec[nvptx_prec.len - 1] },
    });
    const w64_precise_exe = b.addExecutable(.{
        .name = "qs-wave64-precise-test",
        .root_module = w64_precise_mod,
    });

    const w64_fast_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    w64_fast_mod.addIncludePath(b.path("include"));
    w64_fast_mod.addIncludePath(nonfinite_dep.path("."));
    w64_fast_mod.addCSourceFile(.{
        .file = b.path("test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", nvptx_fast[nvptx_fast.len - 1] },
    });
    const w64_fast_exe = b.addExecutable(.{
        .name = "qs-wave64-fast-test",
        .root_module = w64_fast_mod,
    });

    // A group without kernels/**/*.unit has no table. The smoke kernel lies in include/.
    const no_table = b.addRunArtifact(addFlatten(b, b));
    no_table.addArg("--backends-table");
    _ = no_table.addOutputFileArg("backends.tsv");
    smokeGroup(b).addUnitArgs(no_table);
    no_table.expectExitCode(1);

    const test_step = b.step("test", "Run quickgroup-common unit tests");
    test_step.dependOn(&no_table.step);
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_hdr_tests.step);
    test_step.dependOn(&run_metal_cli_tests.step);
    test_step.dependOn(&run_metal_verify_tests.step);
    test_step.dependOn(&b.addRunArtifact(w64_precise_exe).step);
    test_step.dependOn(&b.addRunArtifact(w64_fast_exe).step);
}
