// SPDX-License-Identifier: Apache-2.0
//! CLI wrapper over `validators.zig` — build-time lint for AOT metallib artifacts (VL-E1 #249).
//! Resolves Apple's pinned Metal toolchain strictly through `scripts/ci/fetch-pinned.sh --verify metal-toolchain`.
//! Reports concrete parsed facts. Never prints "OK" or any precision/bit-exact verdict.
//! Usage:
//!   qs-kg-validate metallib <file> <entries_csv>

const std = @import("std");
const validators = @import("validators.zig");

fn usage() noreturn {
    std.debug.print(
        "usage:\n" ++
            "  qs-kg-validate metallib <file> <entries_csv>\n",
        .{},
    );
    std.process.exit(2);
}

fn fail(mode: []const u8, err: anyerror) noreturn {
    if (err == validators.ValidationError.ToolMissing) {
        std.debug.print("[qs-kg-validate] status=unverified mode={s} error={s} (Apple Metal toolchain unavailable)\n", .{ mode, @errorName(err) });
        std.process.exit(3);
    }
    std.debug.print("[qs-kg-validate] status=failed mode={s} error={s}\n", .{ mode, @errorName(err) });
    std.process.exit(1);
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len < 2) usage();
    const mode = args[1];
    if (!std.mem.eql(u8, mode, "metallib")) {
        std.debug.print("unknown mode: {s}\n", .{mode});
        std.process.exit(2);
    }
    if (args.len != 4) usage();

    const path = args[2];
    const entry = args[3];

    var entry_list: [64][]const u8 = undefined;
    var entry_count: usize = 0;
    var it = std.mem.splitScalar(u8, entry, ',');
    while (it.next()) |e| {
        if (e.len == 0) continue;
        if (entry_count == entry_list.len) {
            std.debug.print("[qs-kg-validate] status=failed mode={s} error=TooManyEntries\n", .{mode});
            std.process.exit(1);
        }
        entry_list[entry_count] = e;
        entry_count += 1;
    }
    const entries = entry_list[0..entry_count];
    if (entries.len == 0) {
        std.debug.print("[qs-kg-validate] status=failed mode={s} error=MissingEntryPoint\n", .{mode});
        std.process.exit(1);
    }

    var report = validators.validateMetallibFile(allocator, init.io, path, .{
        .entry_names = entries,
    }) catch |err| fail(mode, err);
    defer report.deinit(allocator);

    const hex = std.fmt.bytesToHex(report.sha256, .lower);
    std.debug.print("[qs-kg-validate] status=parsed mode=metallib entries={s} functions={d} metal_version={s} sha256={s}\n", .{
        entry,
        report.function_count,
        report.metal_version,
        hex,
    });
}
