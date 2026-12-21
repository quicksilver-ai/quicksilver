// SPDX-License-Identifier: Apache-2.0
//! Host compile-failure verifier (V7) for the Objective-C environment-read poison header
//! (`packages/quickdevice/src/c/qs_no_env.h`) and shared `OBJC_FLAGS` constant:
//! - Positive control: a clean `.m` translation unit importing Foundation and Metal compiles
//!   under the exact shared `OBJC_FLAGS`.
//! - Negative fixtures: `.m` translation units referencing `getenv`, `NSProcessInfo`, `environ`,
//!   `_NSGetEnviron`, or `secure_getenv` MUST fail compilation with clang's `poisoned` error.

const std = @import("std");

fn runFixture(
    allocator: std.mem.Allocator,
    io: std.Io,
    zig_exe: []const u8,
    include_dir: []const u8,
    objc_flags: []const []const u8,
    work_dir: []const u8,
    label: []const u8,
    src: []const u8,
    expected_err_needle: ?[]const u8,
) !void {
    const cwd = std.Io.Dir.cwd();
    const m_path = try std.fmt.allocPrint(allocator, "{s}/{s}.m", .{ work_dir, label });
    defer allocator.free(m_path);
    const o_path = try std.fmt.allocPrint(allocator, "{s}/{s}.o", .{ work_dir, label });
    defer allocator.free(o_path);
    try cwd.writeFile(io, .{ .sub_path = m_path, .data = src });

    const inc_flag = try std.fmt.allocPrint(allocator, "-I{s}", .{include_dir});
    defer allocator.free(inc_flag);

    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
    defer argv.deinit(allocator);
    try argv.appendSlice(allocator, &.{ zig_exe, "cc", inc_flag });
    try argv.appendSlice(allocator, objc_flags);
    try argv.appendSlice(allocator, &.{ "-c", "-o", o_path, m_path });

    const res = try std.process.run(allocator, io, .{
        .argv = argv.items,
        .stdout_limit = .limited(1024 * 1024),
        .stderr_limit = .limited(1024 * 1024),
    });
    defer allocator.free(res.stdout);
    defer allocator.free(res.stderr);

    const exited_zero = switch (res.term) {
        .exited => |code| code == 0,
        else => false,
    };

    if (expected_err_needle) |needle| {
        if (exited_zero) {
            std.debug.print("[objc-no-env-neg-check] FAIL ({s}): compiled unexpectedly\n", .{label});
            return error.UnexpectedCompileSuccess;
        }
        if (std.mem.indexOf(u8, res.stderr, needle) == null) {
            std.debug.print(
                "[objc-no-env-neg-check] FAIL ({s}): stderr missing `{s}`\n--- stderr ---\n{s}\n",
                .{ label, needle, res.stderr },
            );
            return error.MissingExpectedDiagnostic;
        }
    } else if (!exited_zero) {
        std.debug.print(
            "[objc-no-env-neg-check] FAIL ({s}): positive control failed to compile\n--- stderr ---\n{s}\n",
            .{ label, res.stderr },
        );
        return error.PositiveControlFailed;
    }
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 6 or !std.mem.eql(u8, args[4], "--")) {
        std.debug.print(
            "usage: objc-no-env-neg-check <zig_exe> <include_dir> <stamp_out> -- <objc_flags...>\n",
            .{},
        );
        std.process.exit(2);
    }

    const zig_exe = args[1];
    const include_dir = args[2];
    const stamp_out = args[3];
    const objc_flags = args[5..];

    const work_dir = try std.fmt.allocPrint(allocator, "{s}.work", .{stamp_out});
    defer allocator.free(work_dir);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(init.io, work_dir);

    // Positive control: clean Objective-C translation unit using Foundation + Metal compiles.
    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "ok_objc",
        \\#import <Foundation/Foundation.h>
        \\#import <Metal/Metal.h>
        \\int qs_v7_ok(void) { return 0; }
        \\
    ,
        null,
    );

    // Negative fixtures (V7): poisoned environment readers must be refused by clang.
    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_getenv",
        \\#include <stdlib.h>
        \\const char* qs_v7_bad_getenv(void) { return getenv("QUICKSILVER_TEST"); }
        \\
    ,
        "poisoned",
    );

    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_nsprocessinfo",
        \\#import <Foundation/Foundation.h>
        \\id qs_v7_bad_nsprocessinfo(void) { return [NSProcessInfo processInfo]; }
        \\
    ,
        "poisoned",
    );

    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_environ",
        \\extern char** environ;
        \\char** qs_v7_bad_environ(void) { return environ; }
        \\
    ,
        "poisoned",
    );

    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_nsgetenviron",
        \\#include <crt_externs.h>
        \\char*** qs_v7_bad_nsgetenviron(void) { return _NSGetEnviron(); }
        \\
    ,
        "poisoned",
    );

    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_secure_getenv",
        \\extern char* secure_getenv(const char*);
        \\char* qs_v7_bad_secure_getenv(void) { return secure_getenv("QUICKSILVER_TEST"); }
        \\
    ,
        "poisoned",
    );

    // Negative fixtures (NAX-eligibility R3 / qs_no_observe.h): direct Metal hardware
    // observation outside `qd_observe.m` must fail compilation with clang's `poisoned` error.
    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_supports_family",
        \\#import <Metal/Metal.h>
        \\int qs_obs_bad_family(id<MTLDevice> dev) { return [dev supportsFamily:(MTLGPUFamily)1010] ? 1 : 0; }
        \\
    ,
        "poisoned",
    );

    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_selector_supports_family",
        \\#import <Foundation/Foundation.h>
        \\SEL qs_obs_bad_sel_family(void) { return @selector(supportsFamily:); }
        \\
    ,
        "poisoned",
    );

    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_architecture",
        \\#import <Metal/Metal.h>
        \\id qs_obs_bad_arch(id<MTLDevice> dev) { return dev.architecture; }
        \\
    ,
        "poisoned",
    );

    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_selector_architecture",
        \\#import <Foundation/Foundation.h>
        \\SEL qs_obs_bad_sel_arch(void) { return @selector(architecture); }
        \\
    ,
        "poisoned",
    );

    // Negative fixtures (fc-specialize): poisoning Metal function lookup and pipeline creation
    // after `qs_specialize` / `qs_make_pipeline` in `qs_metal.m` must fail compilation with
    // clang's `poisoned` diagnostic.
    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_fc_new_function_poison",
        \\#import <Foundation/Foundation.h>
        \\#import <Metal/Metal.h>
        \\#pragma GCC poison newFunctionWithName newFunctionWithDescriptor newComputePipelineStateWithDescriptor newComputePipelineStateWithFunction
        \\id<MTLFunction> qs_fc_bad_fn(id<MTLLibrary> lib, NSString* name) {
        \\    return [lib newFunctionWithName:name];
        \\}
        \\
    ,
        "poisoned",
    );

    try runFixture(
        allocator,
        init.io,
        zig_exe,
        include_dir,
        objc_flags,
        work_dir,
        "bad_fc_new_pipeline_poison",
        \\#import <Foundation/Foundation.h>
        \\#import <Metal/Metal.h>
        \\#pragma GCC poison newFunctionWithName newFunctionWithDescriptor newComputePipelineStateWithDescriptor newComputePipelineStateWithFunction
        \\id<MTLComputePipelineState> qs_fc_bad_pso(id<MTLDevice> dev, MTLComputePipelineDescriptor* desc, NSError** err) {
        \\    return [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil error:err];
        \\}
        \\
    ,
        "poisoned",
    );

    try cwd.writeFile(init.io, .{ .sub_path = stamp_out, .data = "ok\n" });
}
