// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `packages/quicktok`.
//!
//! Artifacts:
//! - `zig build test`       -> runs headless CPU unit + FFI dylib tests
//! - `zig build tsan-test`  -> runs quicktok tests under ThreadSanitizer
//!
//! Pass `-Dquicktok-lib=<path>` (or set `QUICKSILVER_QUICKTOK_LIB`) to exercise tests
//! against a built `libquicktok.{dylib,so}`.

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const quicktok_lib_opt = b.option([]const u8, "quicktok-lib", "Path to built libquicktok.{dylib,so} for FFI tests");
    const opts = b.addOptions();
    opts.addOption(?[]const u8, "quicktok_lib_path", quicktok_lib_opt);

    const fsopen_mod = b.createModule(.{
        .root_source_file = b.path("../fsopen/src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
    });

    const quicktok_mod = b.addModule("quicktok", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "fsopen", .module = fsopen_mod },
        },
    });

    const suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicktok", .module = quicktok_mod },
            .{ .name = "quicktok_test_opts", .module = opts.createModule() },
        },
    });
    const suite_tests = b.addTest(.{
        .name = "quicktok-test",
        .root_module = suite_mod,
    });
    b.step("test", "Run quicktok unit and C-ABI dylib tests").dependOn(&b.addRunArtifact(suite_tests).step);

    const tsan_fsopen_mod = b.createModule(.{
        .root_source_file = b.path("../fsopen/src/fsopen.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
    });
    const tsan_quicktok_mod = b.createModule(.{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "fsopen", .module = tsan_fsopen_mod },
        },
    });
    const tsan_suite_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .sanitize_thread = true,
        .imports = &.{
            .{ .name = "quicktok", .module = tsan_quicktok_mod },
            .{ .name = "quicktok_test_opts", .module = opts.createModule() },
        },
    });
    const tsan_tests = b.addTest(.{
        .name = "quicktok-tsan-test",
        .root_module = tsan_suite_mod,
    });
    b.step("tsan-test", "Run quicktok tests under ThreadSanitizer").dependOn(&b.addRunArtifact(tsan_tests).step);
}
