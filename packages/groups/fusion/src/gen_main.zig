// SPDX-License-Identifier: Apache-2.0
//! Host generator executable (`qs-fusion-gen`) for `quickgroup-fusion` (FUS-1).
//!
//! Usage:
//!   qs-fusion-gen --all <output_dir>
//!   qs-fusion-gen <graph_id> <backend> <output_header_path>
//!
//! `--all <output_dir>` walks `graphs.PHASE1_AOT_MATRIX` directly, emits `<graph_id>_<backend>.hpp`
//! for every row, and emits `all_matrix_headers.hpp` plus `QS_FUSION_VERIFY_ALL_MATRIX_ROWS()`.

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
    @setEvalBranchQuota(200_000);
    inline for (graphs.PHASE1_AOT_MATRIX) |entry| {
        if (entry.backend == backend and std.mem.eql(u8, graph_id, entry.graph.id())) {
            const root = entry.graph.single;
            const abi = comptime params.deriveRootAbiLayout(root, entry.backend);
            return codegen.emitRootHeader(allocator, root, abi, entry.math_order, entry.backend);
        }
    }
    return error.UnknownGraphBackendPair;
}

fn emitAllMatrixHeaders(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir_path: []const u8,
) !void {
    @setEvalBranchQuota(200_000);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir_path);

    var umbrella: std.Io.Writer.Allocating = .init(allocator);
    defer umbrella.deinit();
    const uw = &umbrella.writer;

    try uw.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try uw.writeAll("// AUTO-GENERATED umbrella header for EVERY row of graphs.PHASE1_AOT_MATRIX.\n");
    try uw.writeAll("#pragma once\n");
    try uw.writeAll("#ifndef QS_HOST_ABI_CHECK\n#error \"Generated fusion ABI umbrella header is host-check only; define QS_HOST_ABI_CHECK\"\n#endif\n");
    try uw.writeAll("#include \"qs_kernel.h\"\n\n");

    inline for (graphs.PHASE1_AOT_MATRIX) |entry| {
        const root = entry.graph.single;
        const abi = comptime params.deriveRootAbiLayout(root, entry.backend);
        const hdr = try codegen.emitRootHeader(allocator, root, abi, entry.math_order, entry.backend);
        defer allocator.free(hdr);

        const fname = try std.fmt.allocPrint(allocator, "{s}_{s}.hpp", .{
            root.id(),
            entry.backend.endpointName(),
        });
        defer allocator.free(fname);

        const full_path = try std.fs.path.join(allocator, &.{ out_dir_path, fname });
        defer allocator.free(full_path);

        try cwd.writeFile(io, .{ .sub_path = full_path, .data = hdr });
        try uw.print("#include \"{s}\"\n", .{fname});
    }

    try uw.writeAll("\n// Instantiates CheckSig AND per-row ABI/const/slot/scalar verifiers for EVERY matrix row.\n");
    try uw.writeAll("#define QS_FUSION_VERIFY_ALL_MATRIX_ROWS() ( \\\n");
    inline for (graphs.PHASE1_AOT_MATRIX, 0..) |entry, idx| {
        const root = entry.graph.single;
        const be_name = entry.backend.endpointName();
        if (idx > 0) try uw.writeAll(" && \\\n");
        try uw.print("    (qs_gen__{s}__{s}::Binding::VerifyHooks<void>::ok && ((void)&qs_gen__{s}__{s}::verify_row_abi, true))", .{
            root.id(),
            be_name,
            root.id(),
            be_name,
        });
    }
    try uw.writeAll(" \\\n)\n");

    const umbrella_path = try std.fs.path.join(allocator, &.{ out_dir_path, "all_matrix_headers.hpp" });
    defer allocator.free(umbrella_path);
    try cwd.writeFile(io, .{ .sub_path = umbrella_path, .data = umbrella.written() });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len >= 2 and std.mem.eql(u8, args[1], "--all")) {
        if (args.len != 3) {
            std.debug.print(
                "usage:\n  qs-fusion-gen --all <output_dir>\n  qs-fusion-gen <graph_id> <backend> <output_header_path>\n",
                .{},
            );
            std.process.exit(2);
        }
        emitAllMatrixHeaders(allocator, init.io, args[2]) catch |err| {
            std.debug.print("[qs-fusion-gen] --all failed dir={s} error={s}\n", .{ args[2], @errorName(err) });
            std.process.exit(1);
        };
        return;
    }

    if (args.len != 4) {
        std.debug.print(
            "usage:\n  qs-fusion-gen --all <output_dir>\n  qs-fusion-gen <graph_id> <backend> <output_header_path>\n",
            .{},
        );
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
