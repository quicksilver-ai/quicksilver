// SPDX-License-Identifier: Apache-2.0
//! Test runner of the GPU suite: Zig 0.17.1's `lib/compiler/test_runner.zig` without fuzzing, and
//! with one call before each test. All GPU tests run in one process, so what an earlier test left
//! there is dropped first (`qs_gpu_test_before_each` in `packages/quickmlx/test/gpu/runtime.zig`).
//!
//! `zig build` drives it with `--listen=-`; started by hand it runs every test and prints the names.

const builtin = @import("builtin");
const std = @import("std");
const Io = std.Io;
const panic = std.debug.panic;
const testing = std.testing;

extern fn qs_gpu_test_before_each() void;

pub const std_options: std.Options = .{ .logFn = log };

var log_err_count: usize = 0;
const runner_io: Io = Io.Threaded.global_single_threaded.io();

pub fn main(init: std.process.Init.Minimal) void {
    @disableInstrumentation();
    var args_buffer: [8192]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&args_buffer);
    const args = init.args.toSlice(fba.allocator()) catch |err| panic("unable to parse command line args: {t}", .{err});
    var listen = false;
    for (args[1..]) |arg| {
        if (std.mem.eql(u8, arg, "--listen=-")) {
            listen = true;
        } else if (std.mem.startsWith(u8, arg, "--seed=")) {
            testing.random_seed = std.fmt.parseUnsigned(u32, arg["--seed=".len..], 0) catch
                @panic("unable to parse --seed command line argument");
        } else if (!std.mem.startsWith(u8, arg, "--cache-dir=")) {
            panic("unrecognized command line argument: {s}", .{arg});
        }
    }
    if (listen) {
        mainServer(init) catch |err| panic("internal test runner failure: {t}", .{err});
    } else {
        mainTerminal(init);
    }
}

fn begin(init: std.process.Init.Minimal) void {
    testing.environ = init.environ;
    testing.allocator_instance = .init(std.heap.page_allocator, .{
        .canary = 0xc3a701ba,
        .check_write_after_free = true,
    });
    testing.io_instance = .init(testing.allocator, .{
        .argv0 = .init(init.args),
        .environ = init.environ,
    });
    testing.log_level = .warn;
    qs_gpu_test_before_each();
}

/// The number of leaks.
fn end() usize {
    testing.io_instance.deinit();
    return testing.allocator_instance.deinit();
}

fn mainServer(init: std.process.Init.Minimal) !void {
    @disableInstrumentation();
    var stdin_buffer: [4096]u8 = undefined;
    var stdout_buffer: [4096]u8 = undefined;
    var stdin_reader: Io.File.Reader = .initStreaming(.stdin(), runner_io, &stdin_buffer);
    var stdout_writer: Io.File.Writer = .initStreaming(.stdout(), runner_io, &stdout_buffer);
    var server: std.zig.Server = .{ .in = &stdin_reader.interface, .out = &stdout_writer.interface };
    try server.serveStringMessage(.zig_version, builtin.zig_version_string);

    while (true) {
        const hdr = try server.receiveMessage();
        switch (hdr.tag) {
            .exit => std.process.exit(0),
            .query_test_metadata => {
                const gpa = std.heap.page_allocator;
                var string_bytes: std.ArrayList(u8) = .empty;
                defer string_bytes.deinit(gpa);
                try string_bytes.append(gpa, 0); // Reserve 0 for null.
                const names = try gpa.alloc(u32, builtin.test_functions.len);
                defer gpa.free(names);
                const expected_panic_msgs = try gpa.alloc(u32, builtin.test_functions.len);
                defer gpa.free(expected_panic_msgs);
                @memset(expected_panic_msgs, 0);
                for (builtin.test_functions, names) |test_fn, *name| {
                    name.* = @intCast(string_bytes.items.len);
                    try string_bytes.appendSlice(gpa, test_fn.name);
                    try string_bytes.append(gpa, 0);
                }
                try server.serveTestMetadata(.{
                    .names = names,
                    .expected_panic_msgs = expected_panic_msgs,
                    .string_bytes = string_bytes.items,
                });
            },
            .run_test => {
                const index = try server.receiveBody_u32();
                begin(init);
                log_err_count = 0;
                try server.serveStringMessage(.test_started, &.{});
                const TestResults = std.zig.Server.Message.TestResults;
                const status: TestResults.Status = if (builtin.test_functions[index].func()) |_| .pass else |err| switch (err) {
                    error.SkipZigTest => .skip,
                    else => s: {
                        if (@errorReturnTrace()) |trace| std.debug.dumpErrorReturnTrace(trace);
                        break :s .fail;
                    },
                };
                const leak_count = end();
                try server.serveTestResults(.{
                    .index = index,
                    .flags = .{
                        .status = status,
                        .fuzz = false,
                        .log_err_count = std.math.lossyCast(@FieldType(TestResults.Flags, "log_err_count"), log_err_count),
                        .leak_count = std.math.lossyCast(@FieldType(TestResults.Flags, "leak_count"), leak_count),
                    },
                });
            },
            else => panic("unsupported message: {x}", .{@backingInt(hdr.tag)}),
        }
    }
}

fn mainTerminal(init: std.process.Init.Minimal) void {
    @disableInstrumentation();
    const tests = builtin.test_functions;
    var ok: usize = 0;
    var skipped: usize = 0;
    var failed: usize = 0;
    var leaky: usize = 0;
    for (tests, 0..) |test_fn, i| {
        begin(init);
        std.debug.print("{d}/{d} {s}...", .{ i + 1, tests.len, test_fn.name });
        if (test_fn.func()) |_| {
            ok += 1;
            std.debug.print("OK\n", .{});
        } else |err| switch (err) {
            error.SkipZigTest => {
                skipped += 1;
                std.debug.print("SKIP\n", .{});
            },
            else => {
                failed += 1;
                std.debug.print("FAIL ({t})\n", .{err});
                if (@errorReturnTrace()) |trace| std.debug.dumpErrorReturnTrace(trace);
            },
        }
        if (end() != 0) leaky += 1;
    }
    if (ok == tests.len) {
        std.debug.print("All {d} tests passed.\n", .{ok});
    } else {
        std.debug.print("{d} passed; {d} skipped; {d} failed.\n", .{ ok, skipped, failed });
    }
    if (log_err_count != 0) std.debug.print("{d} errors were logged.\n", .{log_err_count});
    if (leaky != 0) std.debug.print("{d} tests leaked memory.\n", .{leaky});
    if (leaky != 0 or log_err_count != 0 or failed != 0) std.process.exit(1);
}

pub fn log(
    comptime level: std.log.Level,
    comptime scope: @EnumLiteral(),
    comptime format: []const u8,
    args: anytype,
) void {
    @disableInstrumentation();
    if (@backingInt(level) <= @backingInt(std.log.Level.err)) log_err_count +|= 1;
    if (@backingInt(level) <= @backingInt(testing.log_level)) {
        std.debug.print("[" ++ @tagName(scope) ++ "] (" ++ @tagName(level) ++ "): " ++ format ++ "\n", args);
    }
}
