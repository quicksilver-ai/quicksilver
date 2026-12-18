// SPDX-License-Identifier: Apache-2.0
//! C++14 host generator (`quickgroup-fusion`, FUS-1, #221/#223).
//!
//! Every traversal over root slots and prologue/epilogue chains runs as a Visitor on
//! `tree.walk(root, visitor)` (single traversal owner; zero local recursion or slot loops).
//!
//! Emits a host-check C++14 header (including `qs_kernel.h` as the single owner of scalar
//! typedefs, buffer macros, `qs_is_same`, `QsIdentityHook`, and `QsChain`):
//!   - `struct Params` + `QS_STATIC_ASSERT` checks for `sizeof`, `alignof`, and every
//!     field `__builtin_offsetof` matching Zig's `@Struct(.@"extern", ...)`.
//!   - Dense `BindingSlots` table + per-row `verify_row_abi` checking exact `const` vs
//!     writable buffer types, writeability of every `buffer_rw`, dense slot numbers `0..N-1`
//!     with `Params` at `N`, and exact C++ scalar field types directly against `Root` operands.
//!   - Narrowed `struct qs_hooks::<Node>__Ctx` containing only the fields declared in `needs_context`.
//!   - Real C++14 signature checks (`decltype(&Qs__HookT::apply)`) against the exact `TypePair`
//!     matched by the Zig validator (no hand-written typedef traits).
//!   - All generated derived identifiers use `qs_`/`QS_` prefixes, `__` separators, `qs__op_<name>`
//!     operand spellings, and `namespace qs_hooks` scoping so user names cannot collide with
//!     `qs_kernel.h`, generated symbols, or host standard-library macros/types.
//!   - `Binding::VerifyHooks<>` instantiating `CheckSig` for every bound hook in the graph.

const std = @import("std");
const c = @import("contract.zig");
const tree = @import("tree.zig");
const params = @import("params.zig");

fn emitOperandIdent(w: *std.Io.Writer, name: []const u8) !void {
    if (std.mem.startsWith(u8, name, "qs__")) {
        try w.writeAll(name);
    } else {
        try w.print("qs__op_{s}", .{name});
    }
}

const ForwardDeclVisitor = struct {
    w: *std.Io.Writer,

    pub fn onOverflow(_: *ForwardDeclVisitor, _: []const u8, _: c.SlotKind, _: *const tree.KernelNode) anyerror!void {
        return error.TreeDepthExceeded;
    }

    pub fn onNodeInOrder(self: *ForwardDeclVisitor, info: tree.WalkNodeInfo) anyerror!void {
        const nc = info.node.contract;
        try self.w.print("namespace qs_hooks {{\nstruct {s};\n", .{nc.cpp_symbol});
        try self.w.print("#ifndef QS_NODE_CTX__{s}__DEFINED\n#define QS_NODE_CTX__{s}__DEFINED\nstruct {s}__Ctx {{\n", .{
            nc.cpp_symbol,
            nc.cpp_symbol,
            nc.cpp_symbol,
        });
        var any_ctx = false;
        const ctx_fields = .{
            .{ nc.needs_context.row_idx, "qs_u32 row_idx;" },
            .{ nc.needs_context.col_idx, "qs_u32 col_idx;" },
            .{ nc.needs_context.k_idx, "qs_u32 k_idx;" },
            .{ nc.needs_context.batch_idx, "qs_u32 batch_idx;" },
            .{ nc.needs_context.group_idx, "qs_u32 group_idx;" },
            .{ nc.needs_context.lane_idx, "qs_u32 lane_idx;" },
            .{ nc.needs_context.warp_idx, "qs_u32 warp_idx;" },
            .{ nc.needs_context.row_len, "qs_u32 row_len;" },
            .{ nc.needs_context.head_idx, "qs_u32 head_idx;" },
        };
        inline for (ctx_fields) |cf| {
            if (cf[0]) {
                try self.w.print("    {s}\n", .{cf[1]});
                any_ctx = true;
            }
        }
        if (!any_ctx) {
            try self.w.writeAll("    qs_u32 qs__empty;\n");
        }
        try self.w.writeAll("};\n#endif\n} // namespace qs_hooks\n");
    }
};

const CheckSigVisitor = struct {
    w: *std.Io.Writer,
    pair_stack: [tree.MAX_CHAIN_DEPTH]c.TypePair,

    pub fn onOverflow(_: *CheckSigVisitor, _: []const u8, _: c.SlotKind, _: *const tree.KernelNode) anyerror!void {
        return error.TreeDepthExceeded;
    }

    pub fn onNodeEnter(self: *CheckSigVisitor, info: tree.WalkNodeInfo) anyerror!bool {
        const nc = info.node.contract;
        const tp = if (info.is_slot_root)
            (tree.findMatchingTypePair(nc.type_pairs, info.slot_contract.accepted_type_pairs) orelse
                return error.NoMatchingTypePair)
        else if (info.slot_kind == .prologue_chain)
            (tree.findMatchingPrologueTypePair(
                nc.type_pairs,
                info.slot_contract.accepted_type_pairs,
                self.pair_stack[info.depth - 1].in,
            ) orelse return error.NoMatchingTypePair)
        else
            (tree.findMatchingEpilogueTypePair(
                nc.type_pairs,
                info.slot_contract.accepted_type_pairs,
                self.pair_stack[info.depth - 1].out,
            ) orelse return error.NoMatchingTypePair);
        self.pair_stack[info.depth] = tp;
        return true;
    }

    pub fn onNodeInOrder(self: *CheckSigVisitor, info: tree.WalkNodeInfo) anyerror!void {
        const nc = info.node.contract;
        const tp = self.pair_stack[info.depth];
        try self.w.print("// Node: {s}\n", .{info.node.id});
        try self.w.print("template <typename Qs__HookT>\nstruct {s}__CheckSig {{\n", .{nc.cpp_symbol});
        if (nc.in_arity == 0) {
            try self.w.print("    typedef {s} (*qs__expected_fn_t)(const ::qs_hooks::{s}__Ctx&);\n", .{
                tp.out.cppTypeName(),
                nc.cpp_symbol,
            });
        } else {
            try self.w.print("    typedef {s} (*qs__expected_fn_t)({s}, const ::qs_hooks::{s}__Ctx&);\n", .{
                tp.out.cppTypeName(),
                tp.in.cppTypeName(),
                nc.cpp_symbol,
            });
        }
        try self.w.print(
            "    QS_STATIC_ASSERT((::qs_is_same<decltype(&Qs__HookT::apply), qs__expected_fn_t>::value), \"{s}: HookT::apply signature mismatch vs matched TypePair\");\n",
            .{info.node.id},
        );
        try self.w.writeAll("    QS_STATIC_CONSTEXPR bool ok = true;\n};\n\n");
    }
};

const InstParamsVisitor = struct {
    w: *std.Io.Writer,

    pub fn onSlot(
        self: *InstParamsVisitor,
        comptime field_name: []const u8,
        slot_idx: usize,
        comptime _: c.SlotKind,
        _: c.SlotContract,
        _: ?*const tree.KernelNode,
    ) anyerror!void {
        if (slot_idx > 0) try self.w.writeAll(", ");
        try self.w.print("typename Slot__{s}", .{field_name});
    }
};

const InstTypedefsVisitor = struct {
    w: *std.Io.Writer,

    pub fn onSlot(
        self: *InstTypedefsVisitor,
        comptime field_name: []const u8,
        _: usize,
        comptime _: c.SlotKind,
        _: c.SlotContract,
        _: ?*const tree.KernelNode,
    ) anyerror!void {
        try self.w.print("    typedef Slot__{s} {s}_t;\n", .{ field_name, field_name });
    }
};

const VerifyHooksVisitor = struct {
    w: *std.Io.Writer,
    emitted: bool,

    pub fn onOverflow(_: *VerifyHooksVisitor, _: []const u8, _: c.SlotKind, _: *const tree.KernelNode) anyerror!void {
        return error.TreeDepthExceeded;
    }

    pub fn onNodeInOrder(self: *VerifyHooksVisitor, info: tree.WalkNodeInfo) anyerror!void {
        if (self.emitted) {
            try self.w.writeAll(" &&\n            ");
        } else {
            try self.w.writeAll("            ");
            self.emitted = true;
        }
        const sym = info.node.contract.cpp_symbol;
        try self.w.print("{s}__CheckSig<typename qs__defer<::qs_hooks::{s}, Qs__Dummy>::type>::ok", .{ sym, sym });
    }
};

const BindingExprVisitor = struct {
    w: *std.Io.Writer,

    pub fn onOverflow(_: *BindingExprVisitor, _: []const u8, _: c.SlotKind, _: *const tree.KernelNode) anyerror!void {
        return error.TreeDepthExceeded;
    }

    pub fn onSlot(
        self: *BindingExprVisitor,
        comptime _: []const u8,
        slot_idx: usize,
        comptime _: c.SlotKind,
        _: c.SlotContract,
        _: ?*const tree.KernelNode,
    ) anyerror!void {
        if (slot_idx > 0) try self.w.writeAll(",\n");
        try self.w.writeAll("    ");
    }

    pub fn onEmptySlot(self: *BindingExprVisitor, comptime _: []const u8, _: usize, comptime _: c.SlotKind) anyerror!void {
        try self.w.writeAll("::QsIdentityHook");
    }

    pub fn onChainOpen(self: *BindingExprVisitor, _: tree.WalkNodeInfo) anyerror!void {
        try self.w.writeAll("::QsChain<");
    }

    pub fn onChainEmptyBranch(self: *BindingExprVisitor, _: tree.WalkNodeInfo, branch: c.SlotKind) anyerror!void {
        if (branch == .epilogue_chain) try self.w.writeAll(", ");
        try self.w.writeAll("::QsIdentityHook");
    }

    pub fn onChainMid(self: *BindingExprVisitor, _: tree.WalkNodeInfo) anyerror!void {
        try self.w.writeAll(", ");
    }

    pub fn onNodeInOrder(self: *BindingExprVisitor, info: tree.WalkNodeInfo) anyerror!void {
        if (info.slot_kind == .epilogue_chain) try self.w.writeAll(", ");
        try self.w.print("::qs_hooks::{s}", .{info.node.contract.cpp_symbol});
    }

    pub fn onChainClose(self: *BindingExprVisitor, _: tree.WalkNodeInfo) anyerror!void {
        try self.w.writeByte('>');
    }
};

/// Visitor that walks the original `Root` operands directly (independent of `params.zig`'s
/// `BufferBinding.is_const`, `BufferBinding.index`, and `cppTypeForScalar`) to emit per-row
/// C++14 verification assertions for const/writable buffers, writable dereference, dense slot
/// indices, and exact scalar field types across every row in `PHASE1_AOT_MATRIX`.
const RowAbiVerifyVisitor = struct {
    w: *std.Io.Writer,
    rid: []const u8,
    be_name: []const u8,
    buf_idx: usize,

    fn emitOperands(self: *RowAbiVerifyVisitor, operands: []const c.OperandDecl) anyerror!void {
        for (operands) |op| {
            switch (op.spec) {
                .none => {},
                .buffer_ro => |buf| {
                    const t = buf.value_type.cppTypeName();
                    try self.w.print(
                        "    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_{s}), const {s}*>::value), \"{s}: buffer_ro must be const\");\n",
                        .{ op.name, t, op.name },
                    );
                    try self.w.print(
                        "    QS_STATIC_ASSERT(::qs_gen__{s}__{s}::BindingSlots::slot__{s} == {d}u, \"{s}: buffer_ro slot must be dense 0..N-1\");\n",
                        .{ self.rid, self.be_name, op.name, self.buf_idx, op.name },
                    );
                    try self.w.print("    (void)qs__op_{s};\n", .{op.name});
                    self.buf_idx += 1;
                },
                .buffer_rw => |buf| {
                    const t = buf.value_type.cppTypeName();
                    try self.w.print(
                        "    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_{s}), {s}*>::value), \"{s}: buffer_rw must be writable\");\n",
                        .{ op.name, t, op.name },
                    );
                    try self.w.print(
                        "    QS_STATIC_ASSERT(::qs_gen__{s}__{s}::BindingSlots::slot__{s} == {d}u, \"{s}: buffer_rw slot must be dense 0..N-1\");\n",
                        .{ self.rid, self.be_name, op.name, self.buf_idx, op.name },
                    );
                    try self.w.print("    (void)qs__op_{s};\n", .{op.name});
                    self.buf_idx += 1;
                },
                .scalar_u32 => try self.w.print(
                    "    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__{s}__{s}::Params::qs__op_{s}), qs_u32>::value), \"{s}: scalar_u32 must be qs_u32\");\n",
                    .{ self.rid, self.be_name, op.name, op.name },
                ),
                .scalar_i32 => try self.w.print(
                    "    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__{s}__{s}::Params::qs__op_{s}), qs_i32>::value), \"{s}: scalar_i32 must be qs_i32\");\n",
                    .{ self.rid, self.be_name, op.name, op.name },
                ),
                .scalar_f32 => try self.w.print(
                    "    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__{s}__{s}::Params::qs__op_{s}), float>::value), \"{s}: scalar_f32 must be float\");\n",
                    .{ self.rid, self.be_name, op.name, op.name },
                ),
                .scalar_u64 => try self.w.print(
                    "    QS_STATIC_ASSERT((::qs_is_same<decltype(::qs_gen__{s}__{s}::Params::qs__op_{s}), qs_u64>::value), \"{s}: scalar_u64 must be qs_u64\");\n",
                    .{ self.rid, self.be_name, op.name, op.name },
                ),
            }
        }
    }

    pub fn onRoot(self: *RowAbiVerifyVisitor, root: tree.Root) anyerror!void {
        try self.emitOperands(root.contract().operands);
    }

    pub fn onOverflow(_: *RowAbiVerifyVisitor, _: []const u8, _: c.SlotKind, _: *const tree.KernelNode) anyerror!void {
        return error.TreeDepthExceeded;
    }

    pub fn onNodeInOrder(self: *RowAbiVerifyVisitor, info: tree.WalkNodeInfo) anyerror!void {
        try self.emitOperands(info.node.contract.operands);
    }
};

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

    const rid = root.id();
    const be_name = backend.endpointName();

    try w.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try w.print("// AUTO-GENERATED by quickgroup-fusion (FUS-1) from Zig comptime KernelNode graph `{s}` (backend={s}).\n", .{
        rid,
        be_name,
    });
    try w.print("// MathOrder selector: .{s} (no precision or bit-exact claim).\n", .{@tagName(order)});
    try w.writeAll("#pragma once\n");
    try w.writeAll("#ifndef QS_HOST_ABI_CHECK\n#error \"Generated fusion ABI header is host-check only; define QS_HOST_ABI_CHECK\"\n#endif\n");
    try w.writeAll("#include \"qs_kernel.h\"\n\n");

    // Forward-declare compute hook structs and guarded Ctx structs at global scope via tree.walk.
    var fwd_v: ForwardDeclVisitor = .{ .w = w };
    try tree.walk(root, &fwd_v);
    try w.writeByte('\n');

    // Scope per-(graph, backend) Params, BindingSlots, CheckSig, Inst and Binding in a dedicated namespace.
    try w.print("namespace qs_gen__{s}__{s} {{\n\n", .{ rid, be_name });

    // 1. Generated Params struct + Zig-derived sizeof/alignof/offsetof checks.
    try w.writeAll("struct Params {\n");
    for (abi.param_fields) |f| {
        try w.print("    {s} ", .{f.cpp_type});
        try emitOperandIdent(w, f.name);
        try w.writeAll(";\n");
    }
    try w.writeAll("};\n");
    try w.print("QS_STATIC_ASSERT(sizeof(Params) == {d}u, \"Params size mismatch vs Zig HostParams\");\n", .{abi.params_size});
    try w.print("QS_STATIC_ASSERT(alignof(Params) == {d}u, \"Params align mismatch vs Zig HostParams\");\n", .{abi.params_align});
    for (abi.param_fields) |f| {
        try w.writeAll("QS_STATIC_ASSERT(__builtin_offsetof(Params, ");
        try emitOperandIdent(w, f.name);
        try w.print(") == {d}u, \"Params.{s} offset mismatch vs Zig HostParams\");\n", .{
            f.offset,
            f.name,
        });
    }
    try w.writeByte('\n');

    // 2. Dense buffer binding slot table (0..N-1 for buffers, N for Params).
    try w.writeAll("struct BindingSlots {\n");
    for (abi.buffers) |b| {
        try w.print("    QS_STATIC_CONSTEXPR qs_u32 slot__{s} = {d}u;\n", .{ b.name, b.index });
    }
    try w.print("    QS_STATIC_CONSTEXPR qs_u32 slot_params = {d}u;\n", .{abi.params_buffer_index});
    try w.print("    QS_STATIC_CONSTEXPR qs_u32 buffer_count = {d}u;\n", .{abi.buffers.len});
    try w.writeAll("};\n\n");

    // 3. Per-node real-signature CheckSig bound to validator-matched TypePairs via tree.walk.
    var sig_v: CheckSigVisitor = .{ .w = w, .pair_stack = undefined };
    try tree.walk(root, &sig_v);

    // 4. Generated Inst template + VerifyHooks<void> + Binding via tree.walk.
    try w.writeAll("template <");
    var ip_v: InstParamsVisitor = .{ .w = w };
    try tree.walk(root, &ip_v);
    try w.writeAll(">\nstruct Inst {\n");

    var td_v: InstTypedefsVisitor = .{ .w = w };
    try tree.walk(root, &td_v);

    try w.writeAll("    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };\n");
    try w.writeAll("    template <typename Qs__Dummy = void>\n    struct VerifyHooks {\n        QS_STATIC_CONSTEXPR bool ok =\n");
    var vh_v: VerifyHooksVisitor = .{ .w = w, .emitted = false };
    try tree.walk(root, &vh_v);
    if (!vh_v.emitted) {
        try w.writeAll("            true");
    }
    try w.writeAll(";\n    };\n};\n");

    try w.writeAll("typedef Inst<\n");
    var be_v: BindingExprVisitor = .{ .w = w };
    try tree.walk(root, &be_v);
    try w.writeAll("\n> Binding;\n");

    try w.print("\n}} // namespace qs_gen__{s}__{s}\n\n", .{ rid, be_name });

    // 5. Generated buffer binding macro using qs_kernel.h macros directly.
    try w.print("#define QS_ARGS__{s}__{s} \\\n", .{ rid, be_name });
    for (abi.buffers) |b| {
        switch (b.addr_space) {
            .constant => {
                // Defensive check against direct codegen calls with an unvalidated layout.
                if (!b.is_const) return error.WritableConstantBuffer;
                try w.print("    QS_BUF_CONST({s}, qs__op_{s}, {d}), \\\n", .{ b.cpp_elem_type, b.name, b.index });
            },
            // Defensive check against direct codegen calls with an unvalidated layout.
            .threadgroup => return error.ThreadgroupBufferUnsupportedInHostBindings,
            .device_global => {
                if (b.is_const) {
                    try w.print("    QS_BUF_IN({s}, qs__op_{s}, {d}), \\\n", .{ b.cpp_elem_type, b.name, b.index });
                } else {
                    try w.print("    QS_BUF_OUT({s}, qs__op_{s}, {d}), \\\n", .{ b.cpp_elem_type, b.name, b.index });
                }
            },
        }
    }
    try w.print("    QS_PARAM(::qs_gen__{s}__{s}::Params, qs__params, {d})\n\n", .{
        rid,
        be_name,
        abi.params_buffer_index,
    });

    // 6. Generated per-row constness, writability, dense-slot, and scalar-type verifier via tree.walk.
    try w.print("namespace qs_gen__{s}__{s} {{\n", .{ rid, be_name });
    try w.print("static inline void verify_row_abi(QS_ARGS__{s}__{s}) {{\n", .{ rid, be_name });
    var abi_v: RowAbiVerifyVisitor = .{ .w = w, .rid = rid, .be_name = be_name, .buf_idx = 0 };
    try tree.walk(root, &abi_v);
    try w.print(
        "    QS_STATIC_ASSERT(::qs_gen__{s}__{s}::BindingSlots::slot_params == {d}u, \"Params slot must equal buffer_count\");\n",
        .{ rid, be_name, abi_v.buf_idx },
    );
    try w.writeAll("    (void)qs__params;\n}\n");
    try w.print("}} // namespace qs_gen__{s}__{s}\n", .{ rid, be_name });

    return aw.toOwnedSlice();
}
