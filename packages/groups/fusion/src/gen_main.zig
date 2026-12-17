// SPDX-License-Identifier: Apache-2.0
//! Host generator executable (`qs-fusion-gen`) for `quickgroup-fusion` (FUS-1).
//!
//! Usage:
//!   qs-fusion-gen <graph_id> <backend> <output_header_path>
//!
//! Where `<backend>` is a `BackendKind` endpoint name (`metal`, `cuda`, `hip`, `rdna4`).
//! Validates at comptime, derives exact Zig host `Params` offsets and backend buffer
//! bindings, and emits the C++14 header for the exact `(graph_id, backend)` matrix row.

const std = @import("std");
const c = @import("contract.zig");
const params = @import("params.zig");
const codegen = @import("codegen.zig");
const graphs = @import("graphs.zig");

fn emitByIdAndBackend(
    allocator: std.mem.Allocator,
    graph_id: []const u8,
    backend: c.BackendKind,
) ![]u8 {
    @setEvalBranchQuota(50_000);
    inline for (graphs.PHASE1_AOT_MATRIX) |entry| {
        if (entry.backend == backend and std.mem.eql(u8, graph_id, entry.graph.id())) {
            const root = entry.graph.single;
            const abi = comptime params.deriveRootAbiLayout(root, entry.backend);
            return codegen.emitRootHeader(allocator, root, abi, entry.math_order, entry.backend);
        }
    }
    return error.UnknownGraphBackendPair;
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len != 4) {
        std.debug.print("usage: qs-fusion-gen <graph_id> <backend> <output_header_path>\n", .{});
        std.process.exit(2);
    }

    const graph_id = args[1];
    const backend_arg = args[2];
    const out_path = args[3];

    const backend = c.BackendKind.fromEndpointName(backend_arg) orelse {
        std.debug.print("[qs-fusion-gen] unknown backend={s}\n", .{backend_arg});
        std.process.exit(2);
    };

    const header = emitByIdAndBackend(allocator, graph_id, backend) catch |err| {
        std.debug.print("[qs-fusion-gen] failed graph={s} backend={s} error={s}\n", .{
            graph_id,
            backend_arg,
            @errorName(err),
        });
        std.process.exit(1);
    };
    defer allocator.free(header);

    const cwd = std.Io.Dir.cwd();
    try cwd.writeFile(init.io, .{ .sub_path = out_path, .data = header });
}
