// SPDX-License-Identifier: Apache-2.0
//! Host & portable device kernel generator executable (`qs-fusion-gen`) for `quickgroup-fusion`.
//!
//! Usage:
//!   qs-fusion-gen --all <output_dir>
//!   qs-fusion-gen --device-msl <kernels_dir> <output_dir>
//!   qs-fusion-gen <graph_id> <backend> <output_header_path>
//!
//! `--all <output_dir>` walks `graphs.PHASE1_AOT_MATRIX` directly, emits `<graph_id>_<backend>.hpp`
//! for every row, and emits `all_matrix_headers.hpp` plus `QS_FUSION_VERIFY_ALL_MATRIX_ROWS()`.
//! `--device-msl <kernels_dir> <output_dir>` emits self-contained portable device `.metal` sources
//! via the single `quickgroup_common.assemblePortableMslWithIncludes` assembler plus a build-time
//! `fusion_kernels.zig` Zig module embedding them (never committed to git).

const std = @import("std");
const kg_common = @import("quickgroup_common");
const c = @import("contract.zig");
const params = @import("params.zig");
const codegen = @import("codegen.zig");
const graphs = @import("graphs.zig");

const FUSION_INC_PREFIX = "fusion/";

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

fn loadFusionKernelFiles(
    allocator: std.mem.Allocator,
    io: std.Io,
    kernel_paths: []const []const u8,
) ![]kg_common.NamedInclude {
    var list: std.ArrayList(kg_common.NamedInclude) = .empty;
    errdefer {
        for (list.items) |inc| {
            allocator.free(inc.path);
            allocator.free(inc.source);
        }
        list.deinit(allocator);
    }

    for (kernel_paths) |full| {
        const base = std.fs.path.basename(full);
        const src = try std.Io.Dir.cwd().readFileAlloc(io, full, allocator, .limited(4 * 1024 * 1024));
        errdefer allocator.free(src);
        const inc_path = try std.fmt.allocPrint(allocator, "{s}{s}", .{ FUSION_INC_PREFIX, base });
        errdefer allocator.free(inc_path);
        try list.append(allocator, .{ .path = inc_path, .source = src });
    }
    return list.toOwnedSlice(allocator);
}

fn emitDeviceMslBundle(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir_path: []const u8,
    kernel_paths: []const []const u8,
) !void {
    @setEvalBranchQuota(200_000);
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, out_dir_path);

    const disk_includes = try loadFusionKernelFiles(allocator, io, kernel_paths);
    defer {
        for (disk_includes) |inc| {
            allocator.free(inc.path);
            allocator.free(inc.source);
        }
        allocator.free(disk_includes);
    }

    var zig_mod: std.Io.Writer.Allocating = .init(allocator);
    defer zig_mod.deinit();
    const zw = &zig_mod.writer;
    try zw.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try zw.writeAll("// AUTO-GENERATED build-time module of assembled portable fusion kernels (never committed).\n\n");

    inline for (graphs.DEVICE_SMOKE_GRAPHS) |entry| {
        const root = entry.graph.single;
        const rid = root.id();
        const be_name = entry.backend.endpointName();
        const abi = comptime params.deriveRootAbiLayout(root, entry.backend);

        const abi_hdr_name = try std.fmt.allocPrint(allocator, "{s}_{s}.hpp", .{ rid, be_name });
        defer allocator.free(abi_hdr_name);

        const abi_hdr = try codegen.emitRootHeader(allocator, root, abi, entry.math_order, entry.backend);
        defer allocator.free(abi_hdr);

        const dev_qk = try codegen.emitDeviceKernel(allocator, root, abi, entry.math_order, entry.backend, abi_hdr_name);
        defer allocator.free(dev_qk);

        // Assemble through the single quickgroup_common assembler (zero second include resolver).
        var all_includes: std.ArrayList(kg_common.NamedInclude) = .empty;
        defer all_includes.deinit(allocator);
        try all_includes.append(allocator, .{ .path = abi_hdr_name, .source = abi_hdr });
        try all_includes.appendSlice(allocator, disk_includes);

        const flat_src = try kg_common.assemblePortableMslWithIncludes(
            allocator,
            kg_common.QS_KERNEL_HEADER,
            all_includes.items,
            dev_qk,
        );
        defer allocator.free(flat_src);

        const flat_fname = try std.fmt.allocPrint(allocator, "{s}_{s}.metal", .{ rid, be_name });
        defer allocator.free(flat_fname);
        const flat_full = try std.fs.path.join(allocator, &.{ out_dir_path, flat_fname });
        defer allocator.free(flat_full);
        try cwd.writeFile(io, .{ .sub_path = flat_full, .data = flat_src });

        // Also emit the raw ABI header + portable .qk.hpp alongside for freestanding LLVM/AOT inspection.
        const hdr_full = try std.fs.path.join(allocator, &.{ out_dir_path, abi_hdr_name });
        defer allocator.free(hdr_full);
        try cwd.writeFile(io, .{ .sub_path = hdr_full, .data = abi_hdr });

        const qk_fname = try std.fmt.allocPrint(allocator, "{s}_{s}.qk.hpp", .{ rid, be_name });
        defer allocator.free(qk_fname);
        const qk_full = try std.fs.path.join(allocator, &.{ out_dir_path, qk_fname });
        defer allocator.free(qk_full);
        try cwd.writeFile(io, .{ .sub_path = qk_full, .data = dev_qk });

        try zw.print("pub const {s}_{s}_msl: []const u8 = @embedFile(\"{s}\");\n", .{ rid, be_name, flat_fname });
        try zw.print("pub const {s}_{s}_fn: [:0]const u8 = \"qs_fus__{s}\";\n", .{ rid, be_name, rid });
    }

    const zig_path = try std.fs.path.join(allocator, &.{ out_dir_path, "fusion_kernels.zig" });
    defer allocator.free(zig_path);
    try cwd.writeFile(io, .{ .sub_path = zig_path, .data = zig_mod.written() });
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const args = try init.minimal.args.toSlice(allocator);
    defer allocator.free(args);

    if (args.len >= 2 and std.mem.eql(u8, args[1], "--all")) {
        if (args.len != 3) {
            std.debug.print(
                "usage:\n  qs-fusion-gen --all <output_dir>\n  qs-fusion-gen --device-msl <output_dir> <kernel.qkh.hpp...>\n  qs-fusion-gen <graph_id> <backend> <output_header_path>\n",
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

    if (args.len >= 2 and std.mem.eql(u8, args[1], "--device-msl")) {
        if (args.len < 4) {
            std.debug.print(
                "usage:\n  qs-fusion-gen --device-msl <output_dir> <kernel.qkh.hpp...>\n",
                .{},
            );
            std.process.exit(2);
        }
        emitDeviceMslBundle(allocator, init.io, args[2], args[3..]) catch |err| {
            std.debug.print("[qs-fusion-gen] --device-msl failed dir={s} error={s}\n", .{
                args[2],
                @errorName(err),
            });
            std.process.exit(1);
        };
        return;
    }

    if (args.len != 4) {
        std.debug.print(
            "usage:\n  qs-fusion-gen --all <output_dir>\n  qs-fusion-gen --device-msl <kernels_dir> <output_dir>\n  qs-fusion-gen <graph_id> <backend> <output_header_path>\n",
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
