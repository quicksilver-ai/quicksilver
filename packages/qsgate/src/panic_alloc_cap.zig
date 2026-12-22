// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
const qsgate = @import("qsgate");

test "qsgate panic check: unbounded allocation loop hits cap panic" {
    _ = try qsgate.run(struct {
        fn f(a: std.mem.Allocator) !void {
            while (true) {
                const p = a.alloc(u8, 8) catch continue;
                a.free(p);
            }
        }
    }.f, .{});
}
