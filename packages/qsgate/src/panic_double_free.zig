// SPDX-License-Identifier: Apache-2.0
const std = @import("std");
const qsgate = @import("qsgate");

test "qsgate panic check: double free on error path aborts" {
    _ = try qsgate.run(struct {
        fn f(a: std.mem.Allocator) !void {
            const p = try a.alloc(u8, 32);
            errdefer a.free(p);
            var list: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (list.items) |item| a.free(item);
                list.deinit(a);
            }
            try list.append(a, p);
            // Planted errdefer-after-move defect: p is owned by list, and errdefer also frees p
            // when the subsequent allocation fails.
            const next = try a.alloc(u8, 32);
            a.free(next);
        }
    }.f, .{});
}
