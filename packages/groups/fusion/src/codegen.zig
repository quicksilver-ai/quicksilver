// SPDX-License-Identifier: Apache-2.0
//! C++14 host generator (`quickgroup-fusion`, FUS-1, #221/#223).
//!
//! Emits a self-contained C++14 header (including `qs_kernel.h` as the single owner of
//! scalar typedefs, buffer macros, `qs_is_same`, `QsIdentityHook`, and `QsChain`) from a
//! validated Zig `tree.Root` and its comptime `params.RootAbiLayout`:
//!   - `struct Params` + `QS_STATIC_ASSERT` checks for `sizeof`, `alignof`, and every
//!     field `__builtin_offsetof` matching Zig's `@Struct(.@"extern", ...)`.
//!   - Narrowed `struct <Node>_Ctx` containing ONLY the fields declared in `needs_context`.
//!   - Real C++14 signature checks (`decltype(&HookT::apply)`) against the exact `TypePair`
//!     matched by the Zig validator (no hand-written typedef traits; blocks implicit
//!     `qs_bf16 -> float` conversions).
//!   - `Binding::VerifyHooks<>` instantiating `CheckSig` for every bound hook in the graph.
//!   - `QsIdentityHook` wiring for every `null` slot.
//!   - Backend buffer binding macro (`QS_BUF_IN`/`QS_BUF_OUT`/`QS_BUF_CONST`/`QS_PARAM`)
//!     and nested template instantiation alias derived from the single `@typeInfo` slot walker.
//!
//! Note: `LaneCap` gating returns once G-AIR computes cross-lane facts from compiled AIR.

const std = @import("std");
const c = @import("contract.zig");
const tree = @import("tree.zig");
const params = @import("params.zig");

const MAX_CHAIN_DEPTH: usize = tree.MAX_CHAIN_DEPTH;

pub fn writeSanitizedIdent(w: *std.Io.Writer, raw: []const u8) !void {
    for (raw) |ch| {
        if (std.ascii.isAlphanumeric(ch) or ch == '_') {
            try w.writeByte(ch);
        } else {
            try w.writeByte('_');
        }
    }
}

fn emitForwardDeclsForSubtree(
    w: *std.Io.Writer,
    node: *const tree.KernelNode,
    depth: usize,
) !void {
    if (depth >= MAX_CHAIN_DEPTH) return error.TreeDepthExceeded;
    if (node.prologue) |pro| try emitForwardDeclsForSubtree(w, pro, depth + 1);
    try w.writeAll("struct ");
    try w.writeAll(node.contract.cpp_symbol);
    try w.writeAll(";\n");
    try w.writeAll("#ifndef QS_NODE_CTX_");
    try writeSanitizedIdent(w, node.contract.cpp_symbol);
    try w.writeAll("_DEFINED\n#define QS_NODE_CTX_");
    try writeSanitizedIdent(w, node.contract.cpp_symbol);
    try w.writeAll("_DEFINED\nstruct ");
    try writeSanitizedIdent(w, node.contract.cpp_symbol);
    try w.writeAll("_Ctx {\n");
    var any_ctx = false;
    const ctx_fields = .{
        .{ node.contract.needs_context.row_idx, "qs_u32 row_idx;" },
        .{ node.contract.needs_context.col_idx, "qs_u32 col_idx;" },
        .{ node.contract.needs_context.k_idx, "qs_u32 k_idx;" },
        .{ node.contract.needs_context.batch_idx, "qs_u32 batch_idx;" },
        .{ node.contract.needs_context.group_idx, "qs_u32 group_idx;" },
        .{ node.contract.needs_context.lane_idx, "qs_u32 lane_idx;" },
        .{ node.contract.needs_context.warp_idx, "qs_u32 warp_idx;" },
        .{ node.contract.needs_context.row_len, "qs_u32 row_len;" },
        .{ node.contract.needs_context.head_idx, "qs_u32 head_idx;" },
    };
    inline for (ctx_fields) |cf| {
        if (cf[0]) {
            try w.writeAll("    ");
            try w.writeAll(cf[1]);
            try w.writeByte('\n');
            any_ctx = true;
        }
    }
    if (!any_ctx) {
        try w.writeAll("    qs_u32 _empty;\n");
    }
    try w.writeAll("};\n#endif\n");
    if (node.epilogue) |epi| try emitForwardDeclsForSubtree(w, epi, depth + 1);
}

fn emitForwardDecls(w: *std.Io.Writer, root: tree.Root) !void {
    try tree.visitRootSlots(root, w, struct {
        fn visit(
            writer: *std.Io.Writer,
            comptime _: []const u8,
            comptime _: c.SlotKind,
            _: c.SlotContract,
            child_opt: ?*const tree.KernelNode,
        ) anyerror!void {
            const child = child_opt orelse return;
            try emitForwardDeclsForSubtree(writer, child, 0);
        }
    }.visit);
}

fn emitNodeSupport(
    w: *std.Io.Writer,
    slot: c.SlotContract,
    node: *const tree.KernelNode,
    expected_pair: ?c.TypePair,
    depth: usize,
) !void {
    if (depth >= MAX_CHAIN_DEPTH) return error.TreeDepthExceeded;

    const nc = node.contract;
    const tp = expected_pair orelse
        (tree.findMatchingTypePair(nc.type_pairs, slot.accepted_type_pairs) orelse
            return error.NoMatchingTypePair);

    if (node.prologue) |pro| {
        const pro_slot = tree.chainSlotFor(nc, slot);
        const pro_tp = tree.findMatchingPrologueTypePair(
            pro.contract.type_pairs,
            pro_slot.accepted_type_pairs,
            tp.in,
        ) orelse return error.NoMatchingTypePair;
        try emitNodeSupport(w, pro_slot, pro, pro_tp, depth + 1);
    }

    try w.writeAll("// Node: ");
    try w.writeAll(node.id);
    try w.writeByte('\n');

    // Exact C++14 hook signature check on real `HookT::apply` against the validator-matched TypePair.
    try w.writeAll("template <typename HookT>\nstruct ");
    try writeSanitizedIdent(w, nc.cpp_symbol);
    try w.writeAll("_CheckSig {\n");
    if (nc.in_arity == 0) {
        try w.print("    typedef {s} (*expected_fn_t)(const ::", .{tp.out.cppTypeName()});
        try writeSanitizedIdent(w, nc.cpp_symbol);
        try w.writeAll("_Ctx&);\n");
    } else {
        try w.print("    typedef {s} (*expected_fn_t)({s}, const ::", .{
            tp.out.cppTypeName(),
            tp.in.cppTypeName(),
        });
        try writeSanitizedIdent(w, nc.cpp_symbol);
        try w.writeAll("_Ctx&);\n");
    }
    try w.print(
        "    QS_STATIC_ASSERT((::qs_is_same<decltype(&HookT::apply), expected_fn_t>::value), \"{s}: HookT::apply signature mismatch vs matched TypePair\");\n",
        .{node.id},
    );
    try w.writeAll("    QS_STATIC_CONSTEXPR bool ok = true;\n};\n\n");

    if (node.epilogue) |epi| {
        const epi_slot = tree.chainSlotFor(nc, slot);
        const epi_tp = tree.findMatchingEpilogueTypePair(
            epi.contract.type_pairs,
            epi_slot.accepted_type_pairs,
            tp.out,
        ) orelse return error.NoMatchingTypePair;
        try emitNodeSupport(w, epi_slot, epi, epi_tp, depth + 1);
    }
}

fn emitVerifyChecksForSubtree(
    w: *std.Io.Writer,
    node: *const tree.KernelNode,
    emitted_any: *bool,
    depth: usize,
) !void {
    if (depth >= MAX_CHAIN_DEPTH) return error.TreeDepthExceeded;
    if (node.prologue) |pro| try emitVerifyChecksForSubtree(w, pro, emitted_any, depth + 1);
    if (emitted_any.*) {
        try w.writeAll(" &&\n            ");
    } else {
        try w.writeAll("            ");
        emitted_any.* = true;
    }
    try writeSanitizedIdent(w, node.contract.cpp_symbol);
    try w.writeAll("_CheckSig<typename qs_defer<::");
    try w.writeAll(node.contract.cpp_symbol);
    try w.writeAll(", Dummy>::type>::ok");
    if (node.epilogue) |epi| try emitVerifyChecksForSubtree(w, epi, emitted_any, depth + 1);
}

fn emitChainTypeExpr(
    w: *std.Io.Writer,
    node_opt: ?*const tree.KernelNode,
    depth: usize,
) !void {
    if (depth >= MAX_CHAIN_DEPTH) return error.TreeDepthExceeded;
    const node = node_opt orelse {
        try w.writeAll("::QsIdentityHook");
        return;
    };
    if (node.prologue != null or node.epilogue != null) {
        try w.writeAll("::QsChain<");
        try emitChainTypeExpr(w, node.prologue, depth + 1);
        try w.writeAll(", ::");
        try w.writeAll(node.contract.cpp_symbol);
        try w.writeAll(", ");
        try emitChainTypeExpr(w, node.epilogue, depth + 1);
        try w.writeByte('>');
    } else {
        try w.writeAll("::");
        try w.writeAll(node.contract.cpp_symbol);
    }
}

/// Emit the complete C++14 generated header for a validated `(Root, BackendKind)` pair.
pub fn emitRootHeader(
    allocator: std.mem.Allocator,
    root: tree.Root,
    abi: params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    const be_name = backend.endpointName();

    try w.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try w.print("// AUTO-GENERATED by quickgroup-fusion (FUS-1) from Zig comptime KernelNode graph `{s}` (backend={s}).\n", .{
        root.id(),
        be_name,
    });
    try w.print("// MathOrder selector: .{s} (no precision/bit-exact claim; see verdict ledger).\n", .{@tagName(order)});
    try w.writeAll("#pragma once\n");
    try w.writeAll("#include \"qs_kernel.h\"\n\n");

    // Forward-declare compute hook structs and guarded Ctx structs at global scope.
    try emitForwardDecls(w, root);
    try w.writeByte('\n');

    // Scope per-(graph, backend) Params, CheckSig, Inst and Binding cleanly in a dedicated namespace.
    try w.writeAll("namespace qs_gen_");
    try writeSanitizedIdent(w, root.id());
    try w.writeByte('_');
    try writeSanitizedIdent(w, be_name);
    try w.writeAll(" {\n\n");

    // 1. Generated Params struct + Zig-derived sizeof/alignof/offsetof checks.
    try w.writeAll("struct Params {\n");
    for (abi.param_fields) |f| {
        try w.print("    {s} {s};\n", .{ f.cpp_type, f.name });
    }
    try w.writeAll("};\n");

    try w.print("QS_STATIC_ASSERT(sizeof(Params) == {d}u, \"Params size mismatch vs Zig HostParams\");\n", .{abi.params_size});
    try w.print("QS_STATIC_ASSERT(alignof(Params) == {d}u, \"Params align mismatch vs Zig HostParams\");\n", .{abi.params_align});

    for (abi.param_fields) |f| {
        try w.print("QS_STATIC_ASSERT(__builtin_offsetof(Params, {s}) == {d}u, \"Params.{s} offset mismatch vs Zig HostParams\");\n", .{
            f.name,
            f.offset,
            f.name,
        });
    }
    try w.writeByte('\n');

    // Dense buffer binding index table (0..N-1 for buffers, N for Params) + static checks.
    try w.writeAll("struct BindingSlots {\n");
    for (abi.buffers) |b| {
        try w.writeAll("    QS_STATIC_CONSTEXPR qs_u32 slot_");
        try writeSanitizedIdent(w, b.name);
        try w.print(" = {d}u;\n", .{b.index});
    }
    try w.print("    QS_STATIC_CONSTEXPR qs_u32 slot_params = {d}u;\n", .{abi.params_buffer_index});
    try w.print("    QS_STATIC_CONSTEXPR qs_u32 buffer_count = {d}u;\n", .{abi.buffers.len});
    try w.writeAll("};\n");
    for (abi.buffers, 0..) |b, expected_idx| {
        try w.writeAll("QS_STATIC_ASSERT(BindingSlots::slot_");
        try writeSanitizedIdent(w, b.name);
        try w.print(" == {d}u, \"buffer binding index must be dense 0..N-1\");\n", .{expected_idx});
    }
    try w.print("QS_STATIC_ASSERT(BindingSlots::slot_params == {d}u, \"Params binding index must equal buffer_count\");\n\n", .{abi.buffers.len});

    // 2. Per-node real-signature CheckSig bound to validator-matched TypePairs (single slot walker).
    try tree.visitRootSlots(root, w, struct {
        fn visit(
            writer: *std.Io.Writer,
            comptime _: []const u8,
            comptime _: c.SlotKind,
            slot_contract: c.SlotContract,
            child_opt: ?*const tree.KernelNode,
        ) anyerror!void {
            const child = child_opt orelse return;
            try emitNodeSupport(writer, slot_contract, child, null, 0);
        }
    }.visit);

    // 3. Generated Inst template + VerifyHooks<void> instantiating CheckSig for EVERY bound hook.
    const SlotState = struct { w: *std.Io.Writer, idx: usize };
    try w.writeAll("template <");
    var tpl_st: SlotState = .{ .w = w, .idx = 0 };
    try tree.visitRootSlots(root, &tpl_st, struct {
        fn visit(
            st: *SlotState,
            comptime field_name: []const u8,
            comptime _: c.SlotKind,
            _: c.SlotContract,
            _: ?*const tree.KernelNode,
        ) anyerror!void {
            if (st.idx > 0) try st.w.writeAll(", ");
            try st.w.writeAll("typename Slot_");
            try writeSanitizedIdent(st.w, field_name);
            st.idx += 1;
        }
    }.visit);
    try w.writeAll(">\nstruct Inst {\n");

    var td_st: SlotState = .{ .w = w, .idx = 0 };
    try tree.visitRootSlots(root, &td_st, struct {
        fn visit(
            st: *SlotState,
            comptime field_name: []const u8,
            comptime _: c.SlotKind,
            _: c.SlotContract,
            _: ?*const tree.KernelNode,
        ) anyerror!void {
            try st.w.writeAll("    typedef Slot_");
            try writeSanitizedIdent(st.w, field_name);
            try st.w.writeByte(' ');
            try writeSanitizedIdent(st.w, field_name);
            try st.w.writeAll("_t;\n");
            st.idx += 1;
        }
    }.visit);

    try w.writeAll("    template <typename T, typename> struct qs_defer { typedef T type; };\n");
    try w.writeAll("    template <typename Dummy = void>\n    struct VerifyHooks {\n        QS_STATIC_CONSTEXPR bool ok =\n");
    const VerifyState = struct { w: *std.Io.Writer, emitted: bool };
    var v_st: VerifyState = .{ .w = w, .emitted = false };
    try tree.visitRootSlots(root, &v_st, struct {
        fn visit(
            st: *VerifyState,
            comptime _: []const u8,
            comptime _: c.SlotKind,
            _: c.SlotContract,
            child_opt: ?*const tree.KernelNode,
        ) anyerror!void {
            const child = child_opt orelse return;
            try emitVerifyChecksForSubtree(st.w, child, &st.emitted, 0);
        }
    }.visit);
    if (!v_st.emitted) {
        try w.writeAll("            true");
    }
    try w.writeAll(";\n    };\n};\n");

    try w.writeAll("typedef Inst<\n");
    var arg_st: SlotState = .{ .w = w, .idx = 0 };
    try tree.visitRootSlots(root, &arg_st, struct {
        fn visit(
            st: *SlotState,
            comptime _: []const u8,
            comptime _: c.SlotKind,
            _: c.SlotContract,
            child_opt: ?*const tree.KernelNode,
        ) anyerror!void {
            if (st.idx > 0) try st.w.writeAll(",\n");
            try st.w.writeAll("    ");
            try emitChainTypeExpr(st.w, child_opt, 0);
            st.idx += 1;
        }
    }.visit);
    try w.writeAll("\n> Binding;\n");

    try w.writeAll("\n} // namespace qs_gen_");
    try writeSanitizedIdent(w, root.id());
    try w.writeByte('_');
    try writeSanitizedIdent(w, be_name);
    try w.writeAll("\n\n");

    // 4. Generated buffer binding macro using qs_kernel.h macros directly.
    try w.writeAll("#define ");
    try writeSanitizedIdent(w, root.id());
    try w.writeByte('_');
    try writeSanitizedIdent(w, be_name);
    try w.writeAll("_ARGS \\\n");
    for (abi.buffers) |b| {
        switch (b.addr_space) {
            .constant => {
                if (!b.is_const) return error.WritableConstantBuffer;
                try w.print("    QS_BUF_CONST({s}, {s}, {d}), \\\n", .{
                    b.cpp_elem_type,
                    b.name,
                    b.index,
                });
            },
            .threadgroup => try w.print("    QS_BUF_SHARED({s}, {s}, {d}), \\\n", .{
                b.cpp_elem_type,
                b.name,
                b.index,
            }),
            .device_global => {
                if (b.is_const) {
                    try w.print("    QS_BUF_IN({s}, {s}, {d}), \\\n", .{
                        b.cpp_elem_type,
                        b.name,
                        b.index,
                    });
                } else {
                    try w.print("    QS_BUF_OUT({s}, {s}, {d}), \\\n", .{
                        b.cpp_elem_type,
                        b.name,
                        b.index,
                    });
                }
            },
        }
    }
    try w.writeAll("    QS_PARAM(qs_gen_");
    try writeSanitizedIdent(w, root.id());
    try w.writeByte('_');
    try writeSanitizedIdent(w, be_name);
    try w.print("::Params, params, {d})\n", .{abi.params_buffer_index});

    return aw.toOwnedSlice();
}
