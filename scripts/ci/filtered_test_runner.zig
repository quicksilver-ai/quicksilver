// SPDX-License-Identifier: Apache-2.0
//! Single-binary fresh-process test runner (`--qs-test-filter <exact-or-suffix>`).
//!
//! Allows suites that require fresh OS processes per case (`eager-v2-toggle-test`,
//! `env-load-order-test`) to compile ONE test binary instead of N copies while still
//! exec()ing one isolated OS process per case and failing closed unless exactly one
//! compiled test matches the requested filter.

const builtin = @import("builtin");
const std = @import("std");
const testing = std.testing;

pub fn main(init: std.process.Init.Minimal) void {
    @disableInstrumentation();

    var fba_buf: [16 * 1024]u8 = undefined;
    var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
    const args = init.args.toSlice(fba.allocator()) catch |err| {
        std.debug.print("filtered_test_runner: failed to parse args: {t}\n", .{err});
        std.process.exit(2);
    };

    var filter: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--qs-test-filter")) {
            if (i + 1 >= args.len or filter != null) {
                std.debug.print("filtered_test_runner: expected single --qs-test-filter <name>\n", .{});
                std.process.exit(2);
            }
            i += 1;
            filter = args[i];
        } else {
            std.debug.print("filtered_test_runner: unrecognized argument '{s}'\n", .{args[i]});
            std.process.exit(2);
        }
    }

    const want = filter orelse {
        std.debug.print("filtered_test_runner: missing required --qs-test-filter <name>\n", .{});
        std.process.exit(2);
    };
    if (want.len == 0) {
        std.debug.print("filtered_test_runner: empty --qs-test-filter\n", .{});
        std.process.exit(2);
    }

    var matched_idx: ?usize = null;
    var match_count: usize = 0;
    for (builtin.test_functions, 0..) |test_fn, idx| {
        if (std.mem.indexOf(u8, test_fn.name, want) != null) {
            matched_idx = idx;
            match_count += 1;
        }
    }

    if (match_count != 1) {
        std.debug.print(
            "filtered_test_runner: filter '{s}' matched {d} tests (expected exactly 1)\n",
            .{ want, match_count },
        );
        std.process.exit(1);
    }

    const test_fn = builtin.test_functions[matched_idx.?];
    testing.environ = init.environ;
    testing.allocator_instance = .init(std.heap.page_allocator, .{
        .canary = 0xc3a701ba,
        .check_write_after_free = true,
    });
    testing.io_instance = .init(testing.allocator, .{
        .argv0 = .init(init.args),
        .environ = init.environ,
    });

    var failed = false;
    if (test_fn.func()) |_| {
        std.debug.print("1/1 {s}...OK\n", .{test_fn.name});
    } else |err| switch (err) {
        error.SkipZigTest => {
            std.debug.print("1/1 {s}...SKIP\n", .{test_fn.name});
        },
        else => {
            std.debug.print("1/1 {s}...FAIL ({t})\n", .{ test_fn.name, err });
            if (@errorReturnTrace()) |trace| {
                std.debug.dumpErrorReturnTrace(trace);
            }
            failed = true;
        },
    }

    testing.io_instance.deinit();
    const leak_count = testing.allocator_instance.deinit();
    if (leak_count != 0) {
        std.debug.print("1/1 {s}...FAIL ({d} memory leak(s))\n", .{ test_fn.name, leak_count });
        failed = true;
    }

    if (failed) {
        std.process.exit(1);
    }
    std.debug.print("All 1 tests passed.\n", .{});
}
