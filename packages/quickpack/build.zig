//! Standalone Zig 0.17.1 build root for `quickpack` (`qpk`) and its companion `quickdevice` CLI.
//!
//! Default install (`zig build [--prefix <dir>] [-Doptimize=ReleaseFast]`):
//!   Installs exactly `bin/qpk` and `bin/quickdevice`.
//!
//! Named steps:
//! - `zig build qpk`             -> installs `bin/qpk`
//! - `zig build quickdevice`     -> installs `bin/quickdevice`
//! - `zig build qpk-patch-probe` -> installs `bin/qpk-patch-probe` (non-shipped differential-test probe)
//! - `zig build fault-cli`       -> installs `bin/qpk-fault-cli` (non-shipped recovery fault-injection CLI)
//! - `zig build test`            -> runs `quickpack-test`

const std = @import("std");

fn createQpkModule(
    b: *std.Build,
    root_source_file: std.Build.LazyPath,
    target: std.Build.ResolvedTarget,
    optimize: std.builtin.OptimizeMode,
    quickdevice_mod: *std.Build.Module,
    qsyaml_mod: *std.Build.Module,
    fsopen_mod: *std.Build.Module,
    qsenv_mod: *std.Build.Module,
    include_skill: bool,
) *std.Build.Module {
    const mod = b.createModule(.{
        .root_source_file = root_source_file,
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = quickdevice_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
        },
    });
    if (include_skill) {
        mod.addAnonymousImport("quickpack_skill", .{
            .root_source_file = b.path("skills/quickpack/SKILL.md"),
        });
    }
    return mod;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const qd_dep = b.dependency("quickdevice", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = target,
        .optimize = optimize,
    });
    const fsopen_dep = b.dependency("fsopen", .{
        .target = target,
        .optimize = optimize,
    });
    const qsenv_dep = b.dependency("qsenv", .{
        .target = target,
        .optimize = optimize,
    });

    const quickdevice_mod = qd_dep.module("quickdevice");
    const qsyaml_mod = qsyaml_dep.module("qsyaml");
    const fsopen_mod = fsopen_dep.module("fsopen");
    const qsenv_mod = qsenv_dep.module("qsenv");

    const qpk_mod = createQpkModule(b, b.path("src/main.zig"), target, optimize, quickdevice_mod, qsyaml_mod, fsopen_mod, qsenv_mod, true);
    const qpk_exe = b.addExecutable(.{
        .name = "qpk",
        .root_module = qpk_mod,
    });

    const qpk_patch_probe_mod = createQpkModule(b, b.path("src/patch_probe.zig"), target, optimize, quickdevice_mod, qsyaml_mod, fsopen_mod, qsenv_mod, false);
    const qpk_patch_probe_exe = b.addExecutable(.{
        .name = "qpk-patch-probe",
        .root_module = qpk_patch_probe_mod,
    });

    const qpk_fault_mod = createQpkModule(b, b.path("src/fault_cli.zig"), target, optimize, quickdevice_mod, qsyaml_mod, fsopen_mod, qsenv_mod, true);
    const qpk_fault_exe = b.addExecutable(.{
        .name = "qpk-fault-cli",
        .root_module = qpk_fault_mod,
    });

    const qpk_test_mod = b.addModule("quickpack_tests", .{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickdevice", .module = quickdevice_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "qsenv", .module = qsenv_mod },
        },
    });
    const qpk_tests = b.addTest(.{
        .name = "quickpack-test",
        .root_module = qpk_test_mod,
    });

    // Named lazy paths for root forwarding without duplicating the module graph.
    b.addNamedLazyPath("qpk-cli", qpk_exe.getEmittedBin());
    b.addNamedLazyPath("qpk-patch-probe", qpk_patch_probe_exe.getEmittedBin());
    b.addNamedLazyPath("quickdevice-cli", qd_dep.namedLazyPath("quickdevice-cli"));

    const qd_bin_name = b.fmt("quickdevice{s}", .{target.result.exeFileExt()});
    const install_qpk = b.addInstallArtifact(qpk_exe, .{});
    const install_qd = b.addInstallBinFile(qd_dep.namedLazyPath("quickdevice-cli"), qd_bin_name);

    // Default install step produces exactly `bin/qpk` and `bin/quickdevice`.
    b.getInstallStep().dependOn(&install_qpk.step);
    b.getInstallStep().dependOn(&install_qd.step);

    const qpk_step = b.step("qpk", "Build and install the Quickpack (`qpk`) CLI binary");
    qpk_step.dependOn(&install_qpk.step);

    const qd_step = b.step("quickdevice", "Build and install the companion Quickdevice (`quickdevice`) CLI binary");
    qd_step.dependOn(&install_qd.step);

    const patch_probe_step = b.step("qpk-patch-probe", "Build the non-shipped patcher differential-test probe");
    patch_probe_step.dependOn(&b.addInstallArtifact(qpk_patch_probe_exe, .{}).step);

    const fault_cli_step = b.step("fault-cli", "Build the non-shipped fault-injection CLI for recovery tests");
    fault_cli_step.dependOn(&b.addInstallArtifact(qpk_fault_exe, .{}).step);

    const run_qpk_tests = b.addRunArtifact(qpk_tests);
    // quickpack-test reads repo manifests, recipes, and fixtures at run time without declaring
    // them as build inputs, so it must never return a cached pass after a data-only edit.
    run_qpk_tests.has_side_effects = true;
    const test_step = b.step("test", "Run Quickpack headless unit tests");
    test_step.dependOn(&run_qpk_tests.step);
}
