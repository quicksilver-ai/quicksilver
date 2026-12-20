// SPDX-License-Identifier: Apache-2.0

//! Standalone Zig 0.17.1 build for `packages/quicktok`.
//!
//! Steps:
//! - `zig build test`                                     -> pure-Zig unit tests (no dylib needed)
//! - `zig build dylib-test -Dquicktok-lib=<path>`         -> real `libquicktok` C-ABI FFI tests (fails if `-Dquicktok-lib` omitted)
//! - `zig build dylib-tsan-test -Dquicktok-lib=<path>`    -> real `libquicktok` FFI tests with Zig-side ThreadSanitizer

const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const quicktok_lib_opt = b.option([]const u8, "quicktok-lib", "Path to built libquicktok.{dylib,so} (required for dylib-test / dylib-tsan-test)");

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

    const unit_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quicktok", .module = quicktok_mod },
        },
    });
    const unit_tests = b.addTest(.{
        .name = "quicktok-test",
        .root_module = unit_mod,
    });
    b.step("test", "Run pure-Zig quicktok unit tests (no dylib required)").dependOn(&b.addRunArtifact(unit_tests).step);

    const dylib_step = b.step("dylib-test", "Run real libquicktok C-ABI FFI tests (requires -Dquicktok-lib)");
    const dylib_tsan_step = b.step("dylib-tsan-test", "Run real libquicktok C-ABI FFI tests under Zig-side ThreadSanitizer (requires -Dquicktok-lib)");

    if (quicktok_lib_opt) |lib_path| {
        const opts = b.addOptions();
        opts.addOption([]const u8, "quicktok_lib_path", lib_path);
        const opts_mod = opts.createModule();

        const dylib_mod = b.createModule(.{
            .root_source_file = b.path("src/dylib_tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "quicktok", .module = quicktok_mod },
                .{ .name = "quicktok_dylib_opts", .module = opts_mod },
            },
        });
        const dylib_tests = b.addTest(.{
            .name = "quicktok-dylib-test",
            .root_module = dylib_mod,
        });
        const run_dylib = b.addRunArtifact(dylib_tests);
        run_dylib.has_side_effects = true;
        dylib_step.dependOn(&run_dylib.step);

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
        const tsan_dylib_mod = b.createModule(.{
            .root_source_file = b.path("src/dylib_tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .sanitize_thread = true,
            .imports = &.{
                .{ .name = "quicktok", .module = tsan_quicktok_mod },
                .{ .name = "quicktok_dylib_opts", .module = opts_mod },
            },
        });
        const tsan_dylib_tests = b.addTest(.{
            .name = "quicktok-dylib-tsan-test",
            .root_module = tsan_dylib_mod,
        });
        const run_tsan_dylib = b.addRunArtifact(tsan_dylib_tests);
        run_tsan_dylib.has_side_effects = true;
        dylib_tsan_step.dependOn(&run_tsan_dylib.step);
    } else {
        dylib_step.dependOn(&b.addFail("-Dquicktok-lib=<path> is required for dylib-test").step);
        dylib_tsan_step.dependOn(&b.addFail("-Dquicktok-lib=<path> is required for dylib-tsan-test").step);
    }

    const golden_manifest_opt = b.option([]const u8, "quicktok-golden-manifest", "Path to golden_manifest.json produced by scripts/quicktok/gen_golden.py (required for golden-test)");
    const golden_step = b.step("golden-test", "Replay real-model golden_manifest.json through Zig quicktok wrapper (requires -Dquicktok-lib and -Dquicktok-golden-manifest)");
    if (quicktok_lib_opt != null and golden_manifest_opt != null) {
        const golden_opts = b.addOptions();
        golden_opts.addOption([]const u8, "quicktok_lib_path", quicktok_lib_opt.?);
        golden_opts.addOption([]const u8, "golden_manifest_path", golden_manifest_opt.?);
        const golden_mod = b.createModule(.{
            .root_source_file = b.path("src/golden_tests.zig"),
            .target = target,
            .optimize = optimize,
            .link_libc = true,
            .imports = &.{
                .{ .name = "fsopen", .module = fsopen_mod },
                .{ .name = "quicktok", .module = quicktok_mod },
                .{ .name = "quicktok_golden_opts", .module = golden_opts.createModule() },
            },
        });
        golden_mod.addAnonymousImport("allowlist_rs", .{
            .root_source_file = b.path("rust/src/allowlist.rs"),
        });
        const golden_tests = b.addTest(.{
            .name = "quicktok-golden-test",
            .root_module = golden_mod,
        });
        const run_golden = b.addRunArtifact(golden_tests);
        run_golden.has_side_effects = true;
        golden_step.dependOn(&run_golden.step);
    } else {
        golden_step.dependOn(&b.addFail("-Dquicktok-lib=<path> and -Dquicktok-golden-manifest=<path> are required for golden-test").step);
    }
}
