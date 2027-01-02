// SPDX-License-Identifier: Apache-2.0

const std = @import("std");
const catalog_build = @import("quickgroup_catalog");
const core_build = @import("quicksilver_core");

/// Makes the module `quickllm`. `b` owns it; `pkg` is the builder of this package, which finds its files.
/// The core and the kernels come from below `llm_host`, the module `quickgroup_llm_host`, so they always belong to the same set.
pub fn addQuickllm(b: *std.Build, pkg: *std.Build, llm_host: *std.Build.Module) *std.Build.Module {
    const quicksilver = core_build.importOf(llm_host, "quicksilver");
    return b.createModule(.{
        .root_source_file = pkg.path("src/root.zig"),
        .target = quicksilver.resolved_target,
        .optimize = quicksilver.optimize,
        .link_libc = true,
        .sanitize_thread = quicksilver.sanitize_thread,
        .imports = &.{
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickcache", .module = core_build.importOf(llm_host, "quickcache") },
            .{ .name = "quickgroup_llm", .module = core_build.importOf(llm_host, "quickgroup_llm") },
            .{ .name = "quickgroup_llm_host", .module = llm_host },
            .{ .name = "quickgroup_ops_host", .module = core_build.importOf(llm_host, "quickgroup_ops_host") },
            .{ .name = "op_contract", .module = core_build.importOf(llm_host, "op_contract") },
            .{ .name = "metal_units", .module = core_build.importOf(llm_host, "metal_units") },
            .{ .name = "quickgroup_catalog", .module = core_build.importOf(llm_host, "quickgroup_catalog") },
        },
    });
}

/// Makes the root module of the tests in `src/tests.zig`. `quickllm` is a module of `addQuickllm`.
pub fn addTestModule(b: *std.Build, pkg: *std.Build, quickllm: *std.Build.Module) *std.Build.Module {
    const quicksilver = core_build.importOf(quickllm, "quicksilver");
    const mod = b.createModule(.{
        .root_source_file = pkg.path("src/tests.zig"),
        .target = quicksilver.resolved_target,
        .optimize = quicksilver.optimize,
        .link_libc = true,
        .imports = &.{
            .{ .name = "quickllm", .module = quickllm },
            .{ .name = "quickgroup_llm_host", .module = core_build.importOf(quickllm, "quickgroup_llm_host") },
            .{ .name = "quickgroup_ops_host", .module = core_build.importOf(quickllm, "quickgroup_ops_host") },
            .{ .name = "quickcache", .module = core_build.importOf(quickllm, "quickcache") },
            .{ .name = "quicksilver", .module = quicksilver },
            .{ .name = "quickgroup_catalog", .module = core_build.importOf(quickllm, "quickgroup_catalog") },
            .{ .name = "raw_encoder_vtable", .module = core_build.importOf(quicksilver, "raw_encoder_vtable") },
        },
    });
    // The traces that the scheduler of the core must give.
    const traces = pkg.dependency("quicksilver_core", .{}).path("fixtures/scheduler-traces");
    for ([_][]const u8{ "corrected.tsv", "reset-recovery.tsv" }) |name| {
        mod.addAnonymousImport(name, .{ .root_source_file = traces.path(b, name) });
    }
    return mod;
}

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const llm_host = b.dependency("quickgroup_llm_host", catalog_build.dependencyArgs(b, target, optimize)).module("quickgroup_llm_host");
    const quickllm = addQuickllm(b, b, llm_host);
    b.modules.put(b.allocator, b.dupe("quickllm"), quickllm) catch @panic("OOM");
    b.modules.put(b.allocator, b.dupe("quicksilver"), core_build.importOf(llm_host, "quicksilver")) catch @panic("OOM");

    const tests = b.addTest(.{ .name = "quickllm-test", .root_module = addTestModule(b, b, quickllm) });
    core_build.useSystemMath(b.dependency("quicksilver_core", .{}).builder, tests);
    core_build.requireOneCore(tests);
    b.step("test", "Run the tests in src/tests.zig. They need no GPU").dependOn(&b.addRunArtifact(tests).step);
}
