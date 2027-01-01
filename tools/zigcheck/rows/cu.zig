// SPDX-License-Identifier: Apache-2.0
//! Row family `cu` (CU-1) and its test.

const root = @import("../root.zig");
const Row = root.Row;

pub const rows = [_]Row{
    .{
        // Work goes on a CUDA compute stream only through an open `Submission`, which holds the lock of the stream
        // (#2262). Graph capture launches on streams of its own. A new driver call that takes a stream belongs in this list.
        .id = "CU-1",
        .added_by = "cuda-stream-submit",
        .scope = &.{""},
        .owners = &.{
            .{ .path = "packages/quicksilver-core/backend/cuda_api.zig", .decl = "Driver" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig", .decl = "Submission" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig", .decl = "captureGraph" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig", .decl = "launchOne" },
            .{ .path = "packages/quicksilver-core/backend/cuda.zig", .decl = "FakeDriver.makeDevice" },
        },
        .rule = .{ .names_only_in_owners = .{
            .names = &.{
                .{ .prefix = "cuLaunch" },
                .{ .prefix = "cuMemcpy" },
                .{ .prefix = "cuMemset" },
                .{ .prefix = "cuEventRecord" },
                .{ .prefix = "cuStreamWait" },
                .{ .prefix = "cuStreamBeginCapture" },
                .{ .prefix = "cuStreamEndCapture" },
                .{ .exact = "cuGraphLaunch" },
                .{ .exact = "cuGraphUpload" },
                .{ .exact = "launchOne" },
            },
        } },
    },
};

test "CU-1: only a Submission and graph capture put work on a CUDA stream (#2262)" {
    const std = @import("std");
    const zc = @import("../root.zig");
    const th = @import("../tests.zig");
    const NO_ALLOW = th.NO_ALLOW;
    const a = std.testing.allocator;
    const row = th.findLiveRow("CU-1") orelse return error.MissingCu1Row;
    const single = [_]zc.Row{row};

    const planted = [_][]const u8{
        "cu.cuLaunchKernel(f, s.raw)",
        "cu.cuLaunchKernelEx(&cfg, f)",
        "cu.cuMemcpyHtoDAsync_v2(addr, p, n, s.raw)",
        "cu.cuMemcpyDtoHAsync_v2(p, addr, n, s.raw)",
        "cu.cuMemsetD8Async(addr, 0, n, s.raw)",
        "cu.cuEventRecord(ev, s.raw)",
        "cu.cuStreamWaitEvent(s.raw, ev, 0)",
        "cu.cuStreamBeginCapture_v2(s.raw, mode)",
        "cu.cuStreamEndCapture(s.raw, &graph)",
        "cu.cuGraphLaunch(g, s.raw)",
        "cu.cuGraphUpload(g, s.raw)",
        "launchOne(cu, s.raw, item, failed)",
    };
    inline for (planted) |call| {
        const bad = "fn copyH2D() void { _ = " ++ call ++ "; }\n";
        try th.expectCleanParse(a, bad);
        for ([_][]const u8{ "packages/quicksilver-core/backend/cuda.zig", "packages/quickstream/src/dma_queue.zig" }) |path| {
            var rep = try zc.checkSource(a, path, bad, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(th.hasFindingId(&rep, "CU-1"));
        }
        inline for (.{
            "const Submission = struct { fn f() void { _ = " ++ call ++ "; } };\n",
            "fn captureGraph() void { _ = " ++ call ++ "; }\n",
        }) |good| {
            try th.expectCleanParse(a, good);
            var rep = try zc.checkSource(a, "packages/quicksilver-core/backend/cuda.zig", good, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(!th.hasFindingId(&rep, "CU-1"));
        }
    }
}
