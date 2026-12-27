// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
const mm_args = @import("math_mode_args.zig");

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

    const op_contract_dep = b.dependency("op_contract", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_mod = qsyaml_dep.module("qsyaml");
    const hdr_mod = b.addModule("quickgroup_common_header", .{
        .root_source_file = b.path("header.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{.{ .name = "op_contract", .module = op_contract_dep.module("op_contract") }},
    });
    hdr_mod.addAnonymousImport("qs_nonfinite_h", .{
        .root_source_file = nonfinite_dep.path("qs_nonfinite.h"),
    });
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

    const test_step = b.step("test", "Run quickgroup-common unit tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_hdr_tests.step);
    test_step.dependOn(&run_metal_cli_tests.step);
    test_step.dependOn(&run_metal_verify_tests.step);
    test_step.dependOn(&b.addRunArtifact(w64_precise_exe).step);
    test_step.dependOn(&b.addRunArtifact(w64_fast_exe).step);
}
