// SPDX-License-Identifier: Apache-2.0

const std = @import("std");

pub const HEADER: []const u8 = @embedFile("qs_nonfinite.h");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const lint_mod = b.addModule("qs_nonfinite_lint", .{
        .root_source_file = b.path("nonfinite_lint.zig"),
        .target = target,
        .optimize = optimize,
    });

    const test_step = b.step("test", "Run the scanner tests and the host tests of qs_nonfinite.h");
    const lint_tests = b.addTest(.{
        .name = "nonfinite-lint-unit-test",
        .root_module = lint_mod,
    });
    test_step.dependOn(&b.addRunArtifact(lint_tests).step);

    // The header must give the same bits with strict and with aggressive floating-point flags.
    const fast_flags = [_][]const u8{ "-fno-honor-nans", "-fno-honor-infinities", "-fassociative-math", "-freciprocal-math" };
    for ([_][]const u8{ "safe", "fast" }, [_][]const []const u8{ &.{}, &fast_flags }) |mode, fp_flags| {
        const host_mod = b.createModule(.{
            .target = b.graph.host,
            .optimize = optimize,
            .link_libcpp = true,
        });
        host_mod.addIncludePath(b.path("."));
        host_mod.addCSourceFile(.{
            .file = b.path("qs_nonfinite_host_test.cpp"),
            .flags = std.mem.concat(b.allocator, []const u8, &.{
                &.{ "-std=c++14", "-O2", "-Wall", "-Wextra", "-Werror" },
                fp_flags,
            }) catch @panic("OOM"),
        });
        const host_test = b.addExecutable(.{
            .name = b.fmt("qs-nonfinite-host-{s}-test", .{mode}),
            .root_module = host_mod,
        });
        test_step.dependOn(&b.addRunArtifact(host_test).step);
    }
}
