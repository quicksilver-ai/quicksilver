// SPDX-License-Identifier: Apache-2.0
//! Single owner of Quickpack home directory resolution (`QUICKPACK_HOME` or `$HOME/.quickpack`).

const std = @import("std");
const qsgate = @import("qsgate");
const Allocator = std.mem.Allocator;

/// Typed home/path environment resolved once at CLI startup via `qsenv`.
pub const HomeEnv = struct {
    quickpack_home: ?[]const u8 = null,
    home: ?[]const u8 = null,
};

pub fn quickpackHomeOptional(allocator: Allocator, env: HomeEnv) Allocator.Error!?[]u8 {
    if (env.quickpack_home) |h| {
        if (h.len > 0) return try allocator.dupe(u8, h);
    }
    const home = env.home orelse return null;
    if (home.len == 0) return null;
    return try std.fmt.allocPrint(allocator, "{s}/.quickpack", .{home});
}

pub fn quickpackHome(allocator: Allocator, env: HomeEnv) error{ HomeNotSet, OutOfMemory }![]u8 {
    return (try quickpackHomeOptional(allocator, env)) orelse return error.HomeNotSet;
}

test "error-path: quickpackHomeOptional, quickpackHome" {
    const a = std.testing.allocator;
    {
        const p = try quickpackHome(a, .{ .quickpack_home = "/tmp/qp", .home = "/tmp/h" });
        defer a.free(p);
        try std.testing.expectEqualStrings("/tmp/qp", p);
    }
    {
        const p = try quickpackHome(a, .{ .quickpack_home = null, .home = "/tmp/h" });
        defer a.free(p);
        try std.testing.expectEqualStrings("/tmp/h/.quickpack", p);
    }
    try std.testing.expectEqual(@as(?[]u8, null), try quickpackHomeOptional(a, .{}));
    try std.testing.expectError(error.HomeNotSet, quickpackHome(a, .{}));

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator) !void {
            if (try quickpackHomeOptional(alloc, .{ .quickpack_home = "/tmp/qp" })) |p| alloc.free(p);
            const p2 = try quickpackHome(alloc, .{ .home = "/tmp/h" });
            alloc.free(p2);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}
