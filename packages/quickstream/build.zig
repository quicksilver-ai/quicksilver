//! Standalone Zig 0.17.1 build for `quickstream`.
//!
//! Artifacts:
//! - `zig build`        -> installs `libquickstream.{dylib,so}` and `libquickstream.a`
//! - `zig build shared` -> installs `libquickstream.{dylib,so}`
//! - `zig build static` -> installs `libquickstream.a`
//! - `zig build test`   -> runs full headless CPU unit tests

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const fsopen_dep = b.dependency("fsopen", .{
        .target = target,
        .optimize = optimize,
    });
    const fsopen_mod = fsopen_dep.module("fsopen");

    const qst_mod = b.addModule("quickstream", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });

    const shared_lib = b.addLibrary(.{
        .name = "quickstream",
        .linkage = .dynamic,
        .root_module = qst_mod,
    });
    const static_lib = b.addLibrary(.{
        .name = "quickstream",
        .linkage = .static,
        .root_module = qst_mod,
    });

    const install_shared = b.addInstallArtifact(shared_lib, .{});
    const install_static = b.addInstallArtifact(static_lib, .{});

    b.getInstallStep().dependOn(&install_shared.step);
    b.getInstallStep().dependOn(&install_static.step);

    const shared_step = b.step("shared", "Build and install libquickstream shared library");
    shared_step.dependOn(&install_shared.step);

    const static_step = b.step("static", "Build and install libquickstream static library");
    static_step.dependOn(&install_static.step);

    const unit_tests = b.addTest(.{
        .name = "quickstream-unit-test",
        .root_module = qst_mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{.{ .name = "quickstream", .module = qst_mod }},
    });
    const suite_tests = b.addTest(.{
        .name = "quickstream-test",
        .root_module = suite_mod,
    });
    const run_suite_tests = b.addRunArtifact(suite_tests);

    const test_step = b.step("test", "Run headless CPU unit tests for quickstream");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&run_suite_tests.step);
}
