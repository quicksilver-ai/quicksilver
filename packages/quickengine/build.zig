//! Standalone Zig 0.17.1 build for `quickengine` (zero `mlx-serve-kit`, zero `libmlx`).
//!
//! Artifacts:
//! - `zig build`        -> installs `libquickengine.{dylib,so}`, `libquickengine.a`, and `include/quickengine.h`
//! - `zig build shared` -> installs `libquickengine.{dylib,so}` + header
//! - `zig build static` -> installs `libquickengine.a` + header
//! - `zig build test`   -> runs full headless CPU unit + mock `QsModelVtable` end-to-end tests

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const fsopen_dep = b.dependency("fsopen", .{
        .target = target,
        .optimize = optimize,
    });
    const fsopen_mod = fsopen_dep.module("fsopen");
    const plugin_boundary_mod = fsopen_dep.module("plugin_boundary");

    const qslifecycle_dep = b.dependency("qslifecycle", .{
        .target = target,
        .optimize = optimize,
    });
    const qslifecycle_mod = qslifecycle_dep.module("qslifecycle");

    const qsyaml_dep = b.dependency("qsyaml", .{
        .target = target,
        .optimize = optimize,
    });
    const qsyaml_mod = qsyaml_dep.module("qsyaml");

    const quickplan_dep = b.dependency("quickplan", .{
        .target = target,
        .optimize = optimize,
    });
    const quickplan_mod = quickplan_dep.module("quickplan");
    const quickcache_dep = b.dependency("quickcache", .{
        .target = target,
        .optimize = optimize,
    });
    const quickcache_mod = quickcache_dep.module("quickcache");

    const qe_mod = b.addModule("quickengine", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "quickplan", .module = quickplan_mod },
            .{ .name = "quickcache", .module = quickcache_mod },
        },
    });
    const abi_mod = b.addModule("quickengine_abi", .{
        .root_source_file = b.path("src/abi.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
        },
    });

    const shared_lib = b.addLibrary(.{
        .name = "quickengine",
        .linkage = .dynamic,
        .root_module = qe_mod,
    });
    const static_lib = b.addLibrary(.{
        .name = "quickengine",
        .linkage = .static,
        .root_module = qe_mod,
    });

    const install_shared = b.addInstallArtifact(shared_lib, .{});
    const install_static = b.addInstallArtifact(static_lib, .{});
    const install_header = b.addInstallFile(b.path("include/quickengine.h"), "include/quickengine.h");

    b.getInstallStep().dependOn(&install_shared.step);
    b.getInstallStep().dependOn(&install_static.step);
    b.getInstallStep().dependOn(&install_header.step);

    const shared_step = b.step("shared", "Build and install libquickengine shared library and C header");
    shared_step.dependOn(&install_shared.step);
    shared_step.dependOn(&install_header.step);

    const static_step = b.step("static", "Build and install libquickengine static library and C header");
    static_step.dependOn(&install_static.step);
    static_step.dependOn(&install_header.step);

    const unit_tests = b.addTest(.{
        .name = "quickengine-unit-test",
        .root_module = qe_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const e2e_build_opts = b.addOptions();
    e2e_build_opts.addOptionPath("quickengine_header", b.path("include/quickengine.h"));
    const e2e_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickengine", .module = qe_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "build_options", .module = e2e_build_opts.createModule() },
        },
    });
    const e2e_tests = b.addTest(.{
        .name = "quickengine-e2e-test",
        .root_module = e2e_mod,
    });
    const run_e2e_tests = b.addRunArtifact(e2e_tests);

    const test_step = b.step("test", "Run headless CPU unit and end-to-end contract tests for quickengine");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_e2e_tests.step);
    const abi_tests = b.addTest(.{
        .name = "quickengine-abi-test",
        .root_module = abi_mod,
    });
    test_step.dependOn(&b.addRunArtifact(abi_tests).step);

    const tsan_qe_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "plugin_boundary", .module = plugin_boundary_mod },
            .{ .name = "qslifecycle", .module = qslifecycle_mod },
            .{ .name = "qsyaml", .module = qsyaml_mod },
            .{ .name = "quickplan", .module = quickplan_mod },
            .{ .name = "quickcache", .module = quickcache_mod },
        },
    });
    const tsan_e2e_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quickengine", .module = tsan_qe_mod },
            .{ .name = "fsopen", .module = fsopen_mod },
            .{ .name = "build_options", .module = e2e_build_opts.createModule() },
        },
    });
    const tsan_e2e_tests = b.addTest(.{
        .name = "quickengine-e2e-tsan-test",
        .root_module = tsan_e2e_mod,
    });
    b.step("quickengine-tsan-test", "Run quickengine ModelRegistry lifecycle tests under ThreadSanitizer").dependOn(&b.addRunArtifact(tsan_e2e_tests).step);
}
