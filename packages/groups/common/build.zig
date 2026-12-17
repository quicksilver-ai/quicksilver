// SPDX-License-Identifier: Apache-2.0
const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const ptx_cmd = b.addSystemCommand(&.{ b.graph.zig_exe, "c++" });
    ptx_cmd.setName("quickgroup-common-smoke-ptx");
    ptx_cmd.addArgs(&.{ "-x", "c++", "-target", "nvptx64-cuda", "-mcpu=sm_86", "-O2", "-fno-fast-math", "-ffp-contract=off", "-fdenormal-fp-math=ieee", "-DQS_REQUIRE_PRECISE=1", "-Wno-unused-command-line-argument", "-S", "-I" });
    ptx_cmd.addDirectoryArg(b.path("include"));
    ptx_cmd.addFileArg(b.path("include/qs_smoke_kernel.qk.hpp"));
    ptx_cmd.addArg("-o");
    const ptx_out = ptx_cmd.addOutputFileArg("qs_smoke_sm86.ptx");

    const mod = b.addModule("quickgroup_common", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
    });
    mod.addAnonymousImport("qs_kernel.h", .{ .root_source_file = b.path("include/qs_kernel.h") });
    mod.addAnonymousImport("qs_smoke_kernel.qk.hpp", .{ .root_source_file = b.path("include/qs_smoke_kernel.qk.hpp") });
    mod.addAnonymousImport("qs_smoke_sm86.ptx", .{ .root_source_file = ptx_out });

    const unit_tests = b.addTest(.{
        .name = "quickgroup-common-test",
        .root_module = mod,
    });
    const run_unit_tests = b.addRunArtifact(unit_tests);

    // Compile and run the REAL `qs_kernel.h` HIP/AMDGCN branch in both precise and fast modes for Wave32 & Wave64.
    const w64_precise_mod = b.createModule(.{
        .target = target,
        .optimize = optimize,
        .link_libcpp = true,
    });
    w64_precise_mod.addIncludePath(b.path("include"));
    w64_precise_mod.addCSourceFile(.{
        .file = b.path("test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", "-DQS_REQUIRE_PRECISE=1" },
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
    w64_fast_mod.addCSourceFile(.{
        .file = b.path("test/wave64_harness.cpp"),
        .flags = &.{ "-std=c++14", "-DQS_FAST_MATH=1" },
    });
    const w64_fast_exe = b.addExecutable(.{
        .name = "qs-wave64-fast-test",
        .root_module = w64_fast_mod,
    });

    const test_step = b.step("test", "Run quickgroup-common unit tests");
    test_step.dependOn(&run_unit_tests.step);
    test_step.dependOn(&b.addRunArtifact(w64_precise_exe).step);
    test_step.dependOn(&b.addRunArtifact(w64_fast_exe).step);
}
