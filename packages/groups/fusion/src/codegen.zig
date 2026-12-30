// SPDX-License-Identifier: Apache-2.0
//! Portable C++14 host/device generator (`quickgroup-fusion`, FUS-1 / FUS-2 PR 1a, #221/#223).
//!
//! Every traversal over root slots and prologue/epilogue chains runs as a Visitor on
//! `tree.walk(root, visitor)` (single traversal owner; zero local recursion or slot loops).
//!
//! Emits:
//! 1. Dual-mode C++14 ABI header (`<id>_<backend>.hpp`, usable on both host and device):
//!    - `struct Params` + `QS_STATIC_ASSERT` checks for `sizeof`, `alignof`, and every
//!      field `QS_OFFSETOF` matching Zig's `@Struct(.@"extern", ...)`.
//!    - Dense `BindingSlots`, register-space `Bindings`, and `Coord`.
//!    - Narrowed `struct qs_hooks::<Node>__Ctx` containing ONLY the coordinates declared in
//!      `needs_context` plus ONLY the buffer pointers and scalars declared in that node's `operands`.
//!    - `Inst` + `Binding` with generated zero-overhead `eval_<slot>` methods (empty slots
//!      collapse inline via `QsIdentityHook`; chains inline in exact composition order).
//!    - `QS_ARGS__<id>__<backend>` binding macro using `qs_kernel.h` macros directly.
//!    - Under `#ifdef QS_HOST_ABI_CHECK`: `CheckSig`, `VerifyHooks<>`, and `verify_row_abi`
//!      (no function pointers on device/Metal).
//! 2. Portable device kernel body (`emitDeviceKernelBody`) + ordered header collector (`collectUniqueHeaders`):
//!    - Collects every unique core/hook `.qkh.hpp` path visited by `tree.walk`.
//!    - Emits `QS_KERNEL qs_fus__<id>(QS_ARGS__<id>__<backend> QS_METAL_ATTRS)` dispatching into
//!      `::qs_cores::<CoreSym>::template run<Binding>(bindings, qs__params QS_METAL_PASS_ATTRS)`.
//!    - `emitKernelSource` concatenates `qs_kernel.h`, `emitRootHeaderBody`, the unique `.qkh.hpp` units, and
//!      `emitDeviceKernelBody`. `qs-fusion-gen --device-msl` and kernel packages outside this repository call it.

const std = @import("std");
const builtin = @import("builtin");
const common_header = @import("quickgroup_common_header");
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

fn emitBufferPtrType(w: *std.Io.Writer, is_const: bool, addr_space: c.AddrSpace, elem_type: []const u8) !void {
    switch (addr_space) {
        .constant => {
            if (!is_const) return error.WritableConstantBuffer;
            try w.print("QS_CONST_PTR({s})", .{elem_type});
        },
        .threadgroup => return error.ThreadgroupBufferUnsupportedInHostBindings,
        .device_global => {
            if (is_const) {
                try w.print("QS_GLOBAL_CONST_PTR({s})", .{elem_type});
            } else {
                try w.print("QS_GLOBAL_PTR({s})", .{elem_type});
            }
        },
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
        // Narrowed node-owned operands: this hook can read ONLY the buffers/scalars it declared.
        for (nc.operands) |op| {
            switch (op.spec) {
                .none => {},
                .buffer_ro => |buf| {
                    try self.w.writeAll("    ");
                    try emitBufferPtrType(self.w, true, buf.addr_space, buf.value_type.cppTypeName());
                    try self.w.print(" qs__op_{s};\n", .{op.name});
                    any_ctx = true;
                },
                .buffer_rw, .buffer_wo => |buf| {
                    try self.w.writeAll("    ");
                    try emitBufferPtrType(self.w, false, buf.addr_space, buf.value_type.cppTypeName());
                    try self.w.print(" qs__op_{s};\n", .{op.name});
                    any_ctx = true;
                },
                .scalar_u32 => {
                    try self.w.print("    qs_u32 qs__op_{s};\n", .{op.name});
                    any_ctx = true;
                },
                .scalar_i32 => {
                    try self.w.print("    qs_i32 qs__op_{s};\n", .{op.name});
                    any_ctx = true;
                },
                .scalar_f32 => {
                    try self.w.print("    float qs__op_{s};\n", .{op.name});
                    any_ctx = true;
                },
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
        try self.w.print("// Node: {s} (granularity=.{s})\n", .{ info.node.id, @tagName(nc.granularity) });
        try self.w.print("template <typename Qs__HookT>\nstruct {s}__CheckSig {{\n", .{nc.cpp_symbol});
        const is_multi_tee = (nc.role == .tee_store and nc.granularity == .element and nc.type_pairs.len > 1);
        if (is_multi_tee) {
            try self.w.writeAll("    typedef void (*qs__expected_fn_t)(");
            for (nc.type_pairs) |mtp| {
                try self.w.print("{s}, ", .{mtp.in.cppTypeName()});
            }
            try self.w.print("const ::qs_hooks::{s}__Ctx&);\n", .{nc.cpp_symbol});
        } else if (nc.in_arity == 0) {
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
        try self.w.writeAll(
            "    template <typename Qs__H>\n" ++
                "    static char qs__match_apply(decltype(static_cast<qs__expected_fn_t>(&Qs__H::apply))*);\n" ++
                "    template <typename Qs__H>\n" ++
                "    static int qs__match_apply(...);\n" ++
                "    QS_STATIC_CONSTEXPR bool qs__sig_ok = (sizeof(qs__match_apply<Qs__HookT>(0)) == sizeof(char));\n",
        );
        if (nc.granularity == .element) {
            try self.w.print(
                "    QS_STATIC_ASSERT(qs__sig_ok, \"{s}: HookT::apply signature mismatch vs matched TypePair\");\n",
                .{info.node.id},
            );
            try self.w.writeAll("    QS_STATIC_CONSTEXPR bool ok = qs__sig_ok;\n};\n\n");
        } else {
            // Non-element hooks (.block_1d, .tile_2d, .row_segment) expose collective/tile methods
            // instantiated directly by their enclosing Core and do NOT require a scalar `apply()`.
            // If a non-element hook chooses to define `apply` (e.g. `x1_fwht256_quant_i8` or
            // `x2_row_prepass_rmsnorm` via `Binding::eval_<slot>`), its signature is still strictly
            // checked against the matched TypePair.
            try self.w.writeAll(
                "    struct Qs__ApplyFallback { int apply; };\n" ++
                    "    template <typename Qs__H> struct Qs__ApplyProbe : Qs__H, Qs__ApplyFallback {};\n" ++
                    "    template <typename Qs__H>\n" ++
                    "    static char qs__no_apply_member(decltype(&Qs__ApplyProbe<Qs__H>::apply)*);\n" ++
                    "    template <typename Qs__H>\n" ++
                    "    static int qs__no_apply_member(...);\n" ++
                    "    QS_STATIC_CONSTEXPR bool qs__has_apply = (sizeof(qs__no_apply_member<Qs__HookT>(0)) != sizeof(char));\n" ++
                    "    QS_STATIC_CONSTEXPR bool qs__complete = (sizeof(Qs__HookT) > 0u);\n",
            );
            try self.w.print(
                "    QS_STATIC_ASSERT(qs__complete, \"{s}: non-element HookT must be a complete type\");\n" ++
                    "    QS_STATIC_ASSERT(!qs__has_apply || qs__sig_ok, \"{s}: non-element HookT::apply signature mismatch vs matched TypePair\");\n",
                .{ info.node.id, info.node.id },
            );
            try self.w.writeAll("    QS_STATIC_CONSTEXPR bool ok = qs__complete && (!qs__has_apply || qs__sig_ok);\n};\n\n");
        }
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

const BindingSlotAliasVisitor = struct {
    w: *std.Io.Writer,

    pub fn onSlot(
        self: *BindingSlotAliasVisitor,
        comptime field_name: []const u8,
        _: usize,
        comptime _: c.SlotKind,
        _: c.SlotContract,
        _: ?*const tree.KernelNode,
    ) anyerror!void {
        try self.w.print("    typedef InstBinding::{s}_t {s}_t;\n", .{ field_name, field_name });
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

    pub fn onChainOpen(self: *BindingExprVisitor, info: tree.WalkNodeInfo) anyerror!void {
        if (info.slot_kind == .epilogue_chain) try self.w.writeAll(", ");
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
        const is_chain = info.has_prologue or info.has_epilogue;
        if (!is_chain and info.slot_kind == .epilogue_chain) try self.w.writeAll(", ");
        try self.w.print("::qs_hooks::{s}", .{info.node.contract.cpp_symbol});
    }

    pub fn onChainClose(self: *BindingExprVisitor, _: tree.WalkNodeInfo) anyerror!void {
        try self.w.writeByte('>');
    }
};

/// Visitor that walks the original `Root` operands directly (independent of `params.zig`'s
/// `BufferBinding.role` (`isConst()`), `BufferBinding.index`, and `cppTypeForScalar`) to emit per-row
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
                .buffer_rw, .buffer_wo => |buf| {
                    const t = buf.value_type.cppTypeName();
                    const role_name = @tagName(op.spec.role());
                    try self.w.print(
                        "    QS_STATIC_ASSERT((::qs_is_same<decltype(qs__op_{s}), {s}*>::value), \"{s}: {s} must be writable\");\n",
                        .{ op.name, t, op.name, role_name },
                    );
                    try self.w.print(
                        "    QS_STATIC_ASSERT(::qs_gen__{s}__{s}::BindingSlots::slot__{s} == {d}u, \"{s}: {s} slot must be dense 0..N-1\");\n",
                        .{ self.rid, self.be_name, op.name, self.buf_idx, op.name, role_name },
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

const SlotEvalNode = struct {
    node: *const tree.KernelNode,
    pair: c.TypePair,
};

/// Emits zero-overhead `Binding::eval_<slot>` inline device evaluators via `tree.walk`.
/// Empty slots collapse to `return qs__v;` (`QsIdentityHook`); populated slots construct
/// each node's narrowed `<Sym>__Ctx` in registers and invoke `::qs_hooks::<Sym>::apply`.
const EvalSlotVisitor = struct {
    w: *std.Io.Writer,
    pair_stack: [tree.MAX_CHAIN_DEPTH]c.TypePair,
    slot_nodes: [tree.MAX_CHAIN_DEPTH]SlotEvalNode,
    slot_count: usize,

    pub fn onOverflow(_: *EvalSlotVisitor, _: []const u8, _: c.SlotKind, _: *const tree.KernelNode) anyerror!void {
        return error.TreeDepthExceeded;
    }

    pub fn onSlot(
        self: *EvalSlotVisitor,
        comptime _: []const u8,
        _: usize,
        comptime _: c.SlotKind,
        _: c.SlotContract,
        _: ?*const tree.KernelNode,
    ) anyerror!void {
        self.slot_count = 0;
    }

    pub fn onNodeEnter(self: *EvalSlotVisitor, info: tree.WalkNodeInfo) anyerror!bool {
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

    pub fn onNodeInOrder(self: *EvalSlotVisitor, info: tree.WalkNodeInfo) anyerror!void {
        if (self.slot_count >= tree.MAX_CHAIN_DEPTH) return error.TreeDepthExceeded;
        self.slot_nodes[self.slot_count] = .{
            .node = info.node,
            .pair = self.pair_stack[info.depth],
        };
        self.slot_count += 1;
    }

    pub fn onEmptySlot(self: *EvalSlotVisitor, comptime field_name: []const u8, _: usize, comptime _: c.SlotKind) anyerror!void {
        try self.w.print(
            "    template <typename Qs__V, typename Qs__Params = Params>\n" ++
                "    static QS_DEVICE QS_FORCEINLINE Qs__V eval_{s}(Qs__V qs__v, QS_CONST_REF(Bindings), QS_PARAM_REF(Qs__Params), QS_CONST_REF(Coord)) {{\n" ++
                "        return qs__v;\n" ++
                "    }}\n",
            .{field_name},
        );
    }

    fn emitCtxPopulate(w: *std.Io.Writer, nc: c.NodeContract, comptime ctx_name: []const u8) anyerror!void {
        try w.print("        ::qs_hooks::{s}__Ctx {s};\n", .{ nc.cpp_symbol, ctx_name });
        var any_field = false;
        const ctx_fields = .{
            .{ nc.needs_context.row_idx, "row_idx" },
            .{ nc.needs_context.col_idx, "col_idx" },
            .{ nc.needs_context.k_idx, "k_idx" },
            .{ nc.needs_context.batch_idx, "batch_idx" },
            .{ nc.needs_context.group_idx, "group_idx" },
            .{ nc.needs_context.lane_idx, "lane_idx" },
            .{ nc.needs_context.warp_idx, "warp_idx" },
            .{ nc.needs_context.row_len, "row_len" },
            .{ nc.needs_context.head_idx, "head_idx" },
        };
        inline for (ctx_fields) |cf| {
            if (cf[0]) {
                try w.print("        {s}.{s} = qs__c.{s};\n", .{ ctx_name, cf[1], cf[1] });
                any_field = true;
            }
        }
        for (nc.operands) |op| {
            switch (op.spec) {
                .none => {},
                .buffer_ro, .buffer_rw, .buffer_wo => {
                    try w.print("        {s}.qs__op_{s} = qs__b.qs__op_{s};\n", .{ ctx_name, op.name, op.name });
                    any_field = true;
                },
                .scalar_u32, .scalar_i32, .scalar_f32 => {
                    try w.print("        {s}.qs__op_{s} = qs__p.qs__op_{s};\n", .{ ctx_name, op.name, op.name });
                    any_field = true;
                },
            }
        }
        if (!any_field) {
            try w.print("        {s}.qs__empty = 0u;\n", .{ctx_name});
        }
    }

    pub fn onSlotEnd(
        self: *EvalSlotVisitor,
        comptime field_name: []const u8,
        _: usize,
        comptime slot_kind: c.SlotKind,
        _: c.SlotContract,
        child_opt: ?*const tree.KernelNode,
    ) anyerror!void {
        if (child_opt == null) return;
        if (self.slot_count == 0) return error.EmptyPopulatedSlot;

        const first = self.slot_nodes[0];
        const last = self.slot_nodes[self.slot_count - 1];
        const out_t = last.pair.out.cppTypeName();
        const is_source = (first.node.contract.in_arity == 0);
        const is_store_slot = comptime std.mem.eql(u8, field_name, "store");
        const is_index_slot = comptime (slot_kind == .src_index or slot_kind == .dst_index or slot_kind == .lhs_index or slot_kind == .rhs_index);
        const is_multi_tee_store = (self.slot_count == 1 and first.node.contract.role == .tee_store and first.node.contract.granularity == .element and first.node.contract.type_pairs.len > 1);

        if (!is_multi_tee_store) {
            if (is_source) {
                try self.w.print(
                    "    template <typename Qs__Params = Params>\n" ++
                        "    static QS_DEVICE QS_FORCEINLINE {s} eval_{s}(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {{\n",
                    .{ out_t, field_name },
                );
            } else {
                try self.w.print(
                    "    template <typename Qs__Params = Params>\n" ++
                        "    static QS_DEVICE QS_FORCEINLINE {s} eval_{s}({s} qs__in, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {{\n",
                    .{ out_t, field_name, first.pair.in.cppTypeName() },
                );
            }
            try self.w.writeAll("        (void)qs__b;\n        (void)qs__p;\n        (void)qs__c;\n");

            for (self.slot_nodes[0..self.slot_count], 0..) |sn, idx| {
                const nc = sn.node.contract;
                const sym = nc.cpp_symbol;
                try self.w.print("        ::qs_hooks::{s}__Ctx qs__ctx_{d};\n", .{ sym, idx });
                var any_field = false;
                const ctx_fields = .{
                    .{ nc.needs_context.row_idx, "row_idx" },
                    .{ nc.needs_context.col_idx, "col_idx" },
                    .{ nc.needs_context.k_idx, "k_idx" },
                    .{ nc.needs_context.batch_idx, "batch_idx" },
                    .{ nc.needs_context.group_idx, "group_idx" },
                    .{ nc.needs_context.lane_idx, "lane_idx" },
                    .{ nc.needs_context.warp_idx, "warp_idx" },
                    .{ nc.needs_context.row_len, "row_len" },
                    .{ nc.needs_context.head_idx, "head_idx" },
                };
                inline for (ctx_fields) |cf| {
                    if (cf[0]) {
                        try self.w.print("        qs__ctx_{d}.{s} = qs__c.{s};\n", .{ idx, cf[1], cf[1] });
                        any_field = true;
                    }
                }
                for (nc.operands) |op| {
                    switch (op.spec) {
                        .none => {},
                        .buffer_ro, .buffer_rw, .buffer_wo => {
                            try self.w.print("        qs__ctx_{d}.qs__op_{s} = qs__b.qs__op_{s};\n", .{ idx, op.name, op.name });
                            any_field = true;
                        },
                        .scalar_u32, .scalar_i32, .scalar_f32 => {
                            try self.w.print("        qs__ctx_{d}.qs__op_{s} = qs__p.qs__op_{s};\n", .{ idx, op.name, op.name });
                            any_field = true;
                        },
                    }
                }
                if (!any_field) {
                    try self.w.print("        qs__ctx_{d}.qs__empty = 0u;\n", .{idx});
                }

                const step_out_t = sn.pair.out.cppTypeName();
                if (idx == 0 and is_source) {
                    try self.w.print(
                        "        const {s} qs__v_{d} = qs__defer<::qs_hooks::{s}, Qs__Params>::type::apply(qs__ctx_{d});\n",
                        .{ step_out_t, idx, sym, idx },
                    );
                } else if (idx == 0) {
                    try self.w.print(
                        "        const {s} qs__v_{d} = qs__defer<::qs_hooks::{s}, Qs__Params>::type::apply(qs__in, qs__ctx_{d});\n",
                        .{ step_out_t, idx, sym, idx },
                    );
                } else {
                    try self.w.print(
                        "        const {s} qs__v_{d} = qs__defer<::qs_hooks::{s}, Qs__Params>::type::apply(qs__v_{d}, qs__ctx_{d});\n",
                        .{ step_out_t, idx, sym, idx - 1, idx },
                    );
                }
            }
            try self.w.print("        return qs__v_{d};\n    }}\n", .{self.slot_count - 1});

            // Uniform 1-arg convenience overload for `in_arity == 0` index_map slots so cores can
            // invoke `Binding::eval_<slot>(default_idx, b, p, coord)` identically whether empty or populated.
            if (is_index_slot and is_source) {
                try self.w.print(
                    "    template <typename Qs__V, typename Qs__Params = Params>\n" ++
                        "    static QS_DEVICE QS_FORCEINLINE {s} eval_{s}(Qs__V, QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c) {{\n" ++
                        "        return eval_{s}(qs__b, qs__p, qs__c);\n    }}\n",
                    .{ out_t, field_name, field_name },
                );
            }
        }

        // Narrowed multi-arg store forwarder (`Binding::call_store(b, p, coord, args...)`) for
        // single-hook `.store` slots (including heterogeneous `tee_store` and vector stores).
        if (is_store_slot and self.slot_count == 1) {
            const nc = first.node.contract;
            try self.w.writeAll(
                "    template <typename Qs__Params = Params, typename... Qs__Args>\n" ++
                    "    static QS_DEVICE QS_FORCEINLINE void call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args) {\n" ++
                    "        (void)qs__b;\n        (void)qs__p;\n        (void)qs__c;\n",
            );
            try emitCtxPopulate(self.w, nc, "qs__ctx");
            try self.w.print(
                "        qs__defer<::qs_hooks::{s}, Qs__Params>::type::apply(qs__args..., qs__ctx);\n    }}\n",
                .{nc.cpp_symbol},
            );
        }
    }
};

const HeaderCollectVisitor = struct {
    seen: [64][]const u8,
    seen_count: usize,

    fn addUnique(self: *HeaderCollectVisitor, hdr: []const u8) anyerror!void {
        if (hdr.len == 0) return;
        for (self.seen[0..self.seen_count]) |prev| {
            if (std.mem.eql(u8, prev, hdr)) return;
        }
        if (self.seen_count >= self.seen.len) return error.TooManyIncludes;
        self.seen[self.seen_count] = hdr;
        self.seen_count += 1;
    }

    pub fn onRoot(self: *HeaderCollectVisitor, root: tree.Root) anyerror!void {
        try self.addUnique(root.contract().cpp_header);
    }

    pub fn onOverflow(_: *HeaderCollectVisitor, _: []const u8, _: c.SlotKind, _: *const tree.KernelNode) anyerror!void {
        return error.TreeDepthExceeded;
    }

    pub fn onNodeInOrder(self: *HeaderCollectVisitor, info: tree.WalkNodeInfo) anyerror!void {
        try self.addUnique(info.node.contract.cpp_header);
    }
};

/// Collect unique non-empty core/hook `.qkh.hpp` paths in `tree.walk` order for unit assembly.
pub fn collectUniqueHeaders(allocator: std.mem.Allocator, root: tree.Root) ![][]const u8 {
    var v: HeaderCollectVisitor = .{
        .seen = undefined,
        .seen_count = 0,
    };
    try tree.walk(root, &v);
    return allocator.dupe([]const u8, v.seen[0..v.seen_count]);
}

/// Idempotent Metal macro guard switching `QS_PARAM_REF(T)` from `constant const T&` to
/// `const thread T&` so `.qkh.hpp` cores and hooks accept the thread-space `qs__p_eff`
/// struct synthesized from `[[function_constant]]` values. Emitted right after `qs_kernel.h`
/// by `assembleMetalShader` (for generators that inline `.qkh.hpp` before `abi_hdr`) and at
/// the top of `writeRootHeader` (for generators that emit `abi_hdr` before `.qkh.hpp`); the
/// `QS__FC_PARAM_REF_PUSHED` guard makes a second occurrence a no-op.
pub const METAL_FN_CONST_PARAM_REF_PUSH: []const u8 =
    "#if defined(__METAL_VERSION__) && !defined(QS__FC_PARAM_REF_PUSHED)\n" ++
    "#define QS__FC_PARAM_REF_PUSHED 1\n" ++
    "#pragma push_macro(\"QS_PARAM_REF\")\n" ++
    "#undef QS_PARAM_REF\n" ++
    "#define QS_PARAM_REF(T) const thread T&\n" ++
    "#endif\n";

/// Matching restore guard emitted at the end of `emitDeviceKernelBody` when `fn_consts.len > 0`.
pub const METAL_FN_CONST_PARAM_REF_POP: []const u8 =
    "#if defined(__METAL_VERSION__) && defined(QS__FC_PARAM_REF_PUSHED)\n" ++
    "#pragma pop_macro(\"QS_PARAM_REF\")\n" ++
    "#undef QS__FC_PARAM_REF_PUSHED\n" ++
    "#endif\n";

/// Returns `METAL_FN_CONST_PARAM_REF_PUSH` when `abi.fn_consts.len > 0`, else `""`.
/// Generators that inline `.qkh.hpp` headers before `emitRootHeaderBody` can either call
/// `assembleMetalShader` or emit this slice immediately after `qs_kernel.h`.
pub fn metalFnConstParamRefPush(abi: params.RootAbiLayout) []const u8 {
    return if (abi.fn_consts.len > 0) METAL_FN_CONST_PARAM_REF_PUSH else "";
}

/// Ordered sections for `assembleMetalShader`. No default field values (verified by
/// `assertTypeZeroDefaults`); pass `""` for unused optional sections.
pub const MetalShaderParts = struct {
    prefix: []const u8,
    qs_kernel_h: []const u8,
    extra_headers: []const u8,
    core_headers: []const u8,
    abi_hdr: []const u8,
    dev_body: []const u8,
};

/// Assemble a complete Metal shader unit, inserting `METAL_FN_CONST_PARAM_REF_PUSH` right
/// after `qs_kernel.h` (before `extra_headers` and `core_headers`) when `abi.fn_consts.len > 0`.
/// Graphs with `abi.fn_consts.len == 0` emit zero extra bytes.
pub fn assembleMetalShader(
    allocator: std.mem.Allocator,
    abi: params.RootAbiLayout,
    parts: MetalShaderParts,
) ![]u8 {
    const fc_push = metalFnConstParamRefPush(abi);
    var total_len: usize = parts.prefix.len + parts.qs_kernel_h.len + 1 +
        parts.abi_hdr.len + 1 + parts.dev_body.len + 1;
    if (fc_push.len > 0) total_len += fc_push.len + 1;
    if (parts.extra_headers.len > 0) total_len += parts.extra_headers.len + 1;
    if (parts.core_headers.len > 0) total_len += parts.core_headers.len + 1;

    const out = try allocator.alloc(u8, total_len);
    var pos: usize = 0;
    const append = struct {
        inline fn slice(dst: []u8, cursor: *usize, src: []const u8) void {
            @memcpy(dst[cursor.* .. cursor.* + src.len], src);
            cursor.* += src.len;
        }
        inline fn byte(dst: []u8, cursor: *usize, b: u8) void {
            dst[cursor.*] = b;
            cursor.* += 1;
        }
    };

    if (parts.prefix.len > 0) append.slice(out, &pos, parts.prefix);
    append.slice(out, &pos, parts.qs_kernel_h);
    append.byte(out, &pos, '\n');
    if (fc_push.len > 0) {
        append.slice(out, &pos, fc_push);
        append.byte(out, &pos, '\n');
    }
    if (parts.extra_headers.len > 0) {
        append.slice(out, &pos, parts.extra_headers);
        append.byte(out, &pos, '\n');
    }
    if (parts.core_headers.len > 0) {
        append.slice(out, &pos, parts.core_headers);
        append.byte(out, &pos, '\n');
    }
    append.slice(out, &pos, parts.abi_hdr);
    append.byte(out, &pos, '\n');
    append.slice(out, &pos, parts.dev_body);
    append.byte(out, &pos, '\n');
    std.debug.assert(pos == total_len);
    return out;
}

fn writeRootHeader(
    w: *std.Io.Writer,
    root: tree.Root,
    abi: params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
    with_host_prelude: bool,
) !void {
    try params.checkParamsInlineBytes(abi.params_size);

    const rid = root.id();
    const be_name = backend.endpointName();

    try w.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try w.print("// AUTO-GENERATED by quickgroup-fusion from Zig comptime KernelNode graph `{s}` (backend={s}).\n", .{
        rid,
        be_name,
    });
    try w.print("// MathOrder selector: .{s} (no precision or bit-exact claim).\n", .{@tagName(order)});
    if (with_host_prelude) {
        try w.writeAll("#pragma once\n");
        try w.writeAll("#include \"qs_kernel.h\"\n\n");
    } else {
        try w.writeByte('\n');
    }

    if (backend == .metal and abi.fn_consts.len > 0) {
        try w.writeAll(METAL_FN_CONST_PARAM_REF_PUSH);
        try w.writeByte('\n');
    }

    // Forward-declare compute hook structs and guarded narrowed Ctx structs via tree.walk.
    var fwd_v: ForwardDeclVisitor = .{ .w = w };
    try tree.walk(root, &fwd_v);
    try w.writeByte('\n');

    // Scope per-(graph, backend) Params, BindingSlots, Bindings, Coord, CheckSig, Inst and Binding.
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
        try w.writeAll("QS_STATIC_ASSERT(QS_OFFSETOF(Params, ");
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

    if (backend == .metal and abi.fn_consts.len > 0) {
        try w.writeAll("struct FnConstSlots {\n");
        for (abi.fn_consts) |fc| {
            try w.print("    QS_STATIC_CONSTEXPR qs_u32 fc__{s} = {d}u;\n", .{ fc.name, fc.index });
        }
        try w.print("    QS_STATIC_CONSTEXPR qs_u32 count = {d}u;\n", .{abi.fn_consts.len});
        try w.writeAll("};\n\n");
    }

    // 3. Register-space typed buffer bindings struct + execution coordinates.
    try w.writeAll("struct Bindings {\n");
    if (abi.buffers.len == 0) {
        try w.writeAll("    qs_u32 qs__empty;\n");
    } else {
        for (abi.buffers) |b| {
            try w.writeAll("    ");
            try emitBufferPtrType(w, b.isConst(), b.addr_space, b.cpp_elem_type);
            try w.print(" qs__op_{s};\n", .{b.name});
        }
    }
    try w.writeAll("};\n\n");

    try w.writeAll(
        \\struct Coord {
        \\    qs_u32 row_idx;
        \\    qs_u32 col_idx;
        \\    qs_u32 k_idx;
        \\    qs_u32 batch_idx;
        \\    qs_u32 group_idx;
        \\    qs_u32 lane_idx;
        \\    qs_u32 warp_idx;
        \\    qs_u32 row_len;
        \\    qs_u32 head_idx;
        \\};
        \\
        \\
    );

    // 4. Host-only CheckSig (uses function-pointer decltype, forbidden on Metal device).
    try w.writeAll("#ifdef QS_HOST_ABI_CHECK\n");
    var sig_v: CheckSigVisitor = .{ .w = w, .pair_stack = undefined };
    try tree.walk(root, &sig_v);
    try w.writeAll("#endif // QS_HOST_ABI_CHECK\n\n");

    // 5. Generated Inst template + flat Binding struct (no inheritance: Metal MSL forbids derived classes).
    try w.writeAll("template <");
    var ip_v: InstParamsVisitor = .{ .w = w };
    try tree.walk(root, &ip_v);
    try w.writeAll(">\nstruct Inst {\n");
    var td_v: InstTypedefsVisitor = .{ .w = w };
    try tree.walk(root, &td_v);
    try w.writeAll("};\n\n");

    try w.writeAll("typedef Inst<\n");
    var be_v: BindingExprVisitor = .{ .w = w };
    try tree.walk(root, &be_v);
    try w.writeAll("\n> InstBinding;\n\n");

    try w.writeAll("struct Binding {\n");
    try w.print("    typedef ::qs_gen__{s}__{s}::Coord Coord;\n", .{ rid, be_name });
    try w.print("    typedef ::qs_gen__{s}__{s}::Bindings Bindings;\n", .{ rid, be_name });
    try w.print("    typedef ::qs_gen__{s}__{s}::Params Params;\n", .{ rid, be_name });
    if (root == .matmul) {
        const tc = root.matmul.tile_config;
        try w.print(
            "    struct Tile {{\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 BM = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 BN = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 FG = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 NSG = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 SG_B = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR bool MODE2_PIPE = {s};\n" ++
                "        QS_STATIC_CONSTEXPR bool PAIRED_N = {s};\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 SPLIT_K = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 SWZ = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 COMPTIME_N = {d}u;\n" ++
                "        QS_STATIC_CONSTEXPR qs_u32 COMPTIME_K = {d}u;\n",
            .{
                tc.bm,
                tc.bn,
                tc.fg,
                tc.nsg,
                tc.sg_b,
                if (tc.mode2_pipe) "true" else "false",
                if (tc.paired_n) "true" else "false",
                tc.split_k,
                tc.swz,
                tc.comptime_n,
                tc.comptime_k,
            },
        );
        if (tc.bf16_layout) |bl| {
            try w.print(
                "        QS_STATIC_CONSTEXPR bool TRANSPOSE_B = {s};\n" ++
                    "        QS_STATIC_CONSTEXPR bool ALIGN_M = {s};\n" ++
                    "        QS_STATIC_CONSTEXPR bool ALIGN_N = {s};\n" ++
                    "        QS_STATIC_CONSTEXPR bool ALIGN_K = {s};\n" ++
                    "        QS_STATIC_CONSTEXPR qs_u32 WM = {d}u;\n" ++
                    "        QS_STATIC_CONSTEXPR qs_u32 WN = {d}u;\n",
                .{
                    if (bl.transpose_b) "true" else "false",
                    if (bl.align_m) "true" else "false",
                    if (bl.align_n) "true" else "false",
                    if (bl.align_k) "true" else "false",
                    bl.wm,
                    bl.wn,
                },
            );
        }
        try w.writeAll("    };\n");
    }
    var td_b: BindingSlotAliasVisitor = .{ .w = w };
    try tree.walk(root, &td_b);
    try w.writeAll("    template <typename Qs__T, typename> struct qs__defer { typedef Qs__T type; };\n");
    try w.writeAll("#ifdef QS_HOST_ABI_CHECK\n");
    try w.writeAll("    template <typename Qs__Dummy = void>\n    struct VerifyHooks {\n        QS_STATIC_CONSTEXPR bool ok =\n");
    var vh_v: VerifyHooksVisitor = .{ .w = w, .emitted = false };
    try tree.walk(root, &vh_v);
    if (!vh_v.emitted) {
        try w.writeAll("            true");
    }
    try w.writeAll(";\n    };\n#endif // QS_HOST_ABI_CHECK\n");
    var eval_v: EvalSlotVisitor = .{
        .w = w,
        .pair_stack = undefined,
        .slot_nodes = undefined,
        .slot_count = 0,
    };
    try tree.walk(root, &eval_v);
    try w.writeAll("};\n");

    try w.print("\n}} // namespace qs_gen__{s}__{s}\n\n", .{ rid, be_name });

    // 6. Generated buffer binding macro using qs_kernel.h macros directly.
    const emit_params_arg = abi.hasParamsBinding();
    try w.print("#define QS_ARGS__{s}__{s} \\\n", .{ rid, be_name });
    for (abi.buffers, 0..) |b, idx| {
        const trailing = if (emit_params_arg or idx + 1 < abi.buffers.len) ", \\\n" else "\n\n";
        switch (b.addr_space) {
            .constant => {
                // Defensive check against direct codegen calls with an unvalidated layout.
                if (!b.isConst()) return error.WritableConstantBuffer;
                try w.print("    QS_BUF_CONST({s}, qs__op_{s}, {d}){s}", .{ b.cpp_elem_type, b.name, b.index, trailing });
            },
            // Defensive check against direct codegen calls with an unvalidated layout.
            .threadgroup => return error.ThreadgroupBufferUnsupportedInHostBindings,
            .device_global => {
                if (b.isConst()) {
                    try w.print("    QS_BUF_IN({s}, qs__op_{s}, {d}){s}", .{ b.cpp_elem_type, b.name, b.index, trailing });
                } else {
                    try w.print("    QS_BUF_OUT({s}, qs__op_{s}, {d}){s}", .{ b.cpp_elem_type, b.name, b.index, trailing });
                }
            },
        }
    }
    if (emit_params_arg) {
        try w.print("    QS_PARAM(::qs_gen__{s}__{s}::Params, qs__params, {d})\n\n", .{
            rid,
            be_name,
            abi.params_buffer_index,
        });
    }

    // 7. Host-only per-row constness, writability, dense-slot, and scalar-type verifier.
    try w.writeAll("#ifdef QS_HOST_ABI_CHECK\n");
    try w.print("namespace qs_gen__{s}__{s} {{\n", .{ rid, be_name });
    try w.print("static inline void verify_row_abi(QS_ARGS__{s}__{s}) {{\n", .{ rid, be_name });
    var abi_v: RowAbiVerifyVisitor = .{ .w = w, .rid = rid, .be_name = be_name, .buf_idx = 0 };
    try tree.walk(root, &abi_v);
    try w.print(
        "    QS_STATIC_ASSERT(::qs_gen__{s}__{s}::BindingSlots::slot_params == {d}u, \"Params slot must equal buffer_count\");\n",
        .{ rid, be_name, abi_v.buf_idx },
    );
    if (emit_params_arg) {
        try w.writeAll("    (void)qs__params;\n");
    }
    try w.writeAll("}\n");
    try w.print("}} // namespace qs_gen__{s}__{s}\n", .{ rid, be_name });
    try w.writeAll("#endif // QS_HOST_ABI_CHECK\n");
}

/// Emit the standalone host-includable C++14 generated ABI header (`#pragma once` +
/// `#include "qs_kernel.h"` + body) for a validated `(Root, BackendKind)` pair.
pub fn emitRootHeader(
    allocator: std.mem.Allocator,
    root: tree.Root,
    abi: params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    try writeRootHeader(&aw.writer, root, abi, order, backend, true);
    return aw.toOwnedSlice();
}

/// Emit the body-only dual-mode C++14 ABI unit (zero `#pragma once`, zero `#include "qs_kernel.h"`,
/// trailing `\n`) for concatenation via `quickgroup_common.assemblePortableUnits`.
pub fn emitRootHeaderBody(
    allocator: std.mem.Allocator,
    root: tree.Root,
    abi: params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    try writeRootHeader(&aw.writer, root, abi, order, backend, false);
    return aw.toOwnedSlice();
}

pub const PortableUnit = common_header.PortableUnit;

/// Starts a line in a kernel file that names a header which the file needs in front of it.
const REQUIRE_MARKER = "// QS_REQUIRES: ";
const ROPE_MATH_HEADER_NAME = "qs_rope_math.h";
pub const ROPE_MATH_REQUIRE_MARKER = REQUIRE_MARKER ++ ROPE_MATH_HEADER_NAME;

pub fn findUnit(units: []const PortableUnit, name: []const u8) ?PortableUnit {
    for (units) |unit| {
        if (std.mem.eql(u8, unit.name, name)) return unit;
    }
    return null;
}

/// Writes the complete source of the kernel `qs_fus__<id>` of one graph: `qs_kernel.h`, the generated
/// header, the graph's kernel files and the entry point, in the order in which they compile.
/// `kernel_files` holds every file that a `cpp_header` of the graph names, under that name; more files
/// do no harm. `prelude` comes first of all, and `extra_headers` directly after the shared headers.
/// A header that a kernel file requires comes from the shared headers or from `extra_headers`.
pub fn emitKernelSource(
    allocator: std.mem.Allocator,
    root: tree.Root,
    abi: params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
    kernel_files: []const PortableUnit,
    prelude: ?PortableUnit,
    extra_headers: []const PortableUnit,
) ![]u8 {
    const names = .{ root.id(), backend.endpointName() };
    const abi_hdr_name = try std.fmt.allocPrint(allocator, "{s}_{s}.hpp", names);
    defer allocator.free(abi_hdr_name);
    const abi_body = try emitRootHeaderBody(allocator, root, abi, order, backend);
    defer allocator.free(abi_body);
    const dev_name = try std.fmt.allocPrint(allocator, "{s}_{s}.qk.hpp", names);
    defer allocator.free(dev_name);
    const dev_body = try emitDeviceKernelBody(allocator, root, abi, order, backend);
    defer allocator.free(dev_body);
    const req_headers = try collectUniqueHeaders(allocator, root);
    defer allocator.free(req_headers);

    var needs_rope_math = false;
    for (req_headers) |name| {
        const file = findUnit(kernel_files, name) orelse return error.MissingKernelHeader;
        var lines = std.mem.splitScalar(u8, file.source, '\n');
        while (lines.next()) |line| {
            if (!std.mem.startsWith(u8, line, REQUIRE_MARKER)) continue;
            const required = std.mem.trimEnd(u8, line[REQUIRE_MARKER.len..], " \r");
            if (std.mem.eql(u8, required, ROPE_MATH_HEADER_NAME)) {
                needs_rope_math = true;
            } else if (!std.mem.eql(u8, required, "qs_nonfinite.h") and findUnit(extra_headers, required) == null) {
                // `qs_kernel.h` contains `qs_nonfinite.h`.
                if (!builtin.is_test) std.debug.print("'{s}' requires '{s}', which is not in extra_headers\n", .{ name, required });
                return error.MissingRequiredHeader;
            }
        }
    }

    var units: std.ArrayList(PortableUnit) = .empty;
    defer units.deinit(allocator);
    if (prelude) |unit| try units.append(allocator, unit);
    try units.append(allocator, .{ .name = "qs_kernel.h", .source = common_header.QS_KERNEL_HEADER });
    if (needs_rope_math) {
        try units.append(allocator, .{ .name = ROPE_MATH_HEADER_NAME, .source = common_header.QS_ROPE_MATH_HEADER });
    }
    try units.appendSlice(allocator, extra_headers);
    try units.append(allocator, .{ .name = abi_hdr_name, .source = abi_body });
    for (req_headers) |name| try units.append(allocator, findUnit(kernel_files, name).?);
    try units.append(allocator, .{ .name = dev_name, .source = dev_body });
    return common_header.assemblePortableUnits(allocator, units.items);
}

/// Emit the body-only portable C++14 device kernel entrypoint (`QS_KERNEL qs_fus__<id>`,
/// zero `#include` directives, trailing `\n`) for concatenation after `qs_kernel.h`,
/// `emitRootHeaderBody`, and the unique `.qkh.hpp` units from `collectUniqueHeaders`.
pub fn emitDeviceKernelBody(
    allocator: std.mem.Allocator,
    root: tree.Root,
    abi: params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try params.checkParamsInlineBytes(abi.params_size);

    const rid = root.id();
    const be_name = backend.endpointName();
    const core_sym = root.contract().cpp_symbol;

    try w.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try w.print("// AUTO-GENERATED portable device kernel for `{s}` (backend={s}, order=.{s}).\n\n", .{
        rid,
        be_name,
        @tagName(order),
    });

    const emit_params_arg = abi.hasParamsBinding();
    const use_fn_consts = (backend == .metal and abi.fn_consts.len > 0);
    if (use_fn_consts and !emit_params_arg) return error.FnConstRequiresParams;
    if (!emit_params_arg) {
        try w.print(
            "#if defined(__METAL_VERSION__)\n" ++
                "constant constexpr ::qs_gen__{s}__{s}::Params qs__empty_params__{s} = {{ 0u }};\n" ++
                "#else\n" ++
                "static constexpr ::qs_gen__{s}__{s}::Params qs__empty_params__{s} = {{ 0u }};\n" ++
                "#endif\n\n",
            .{ rid, be_name, rid, rid, be_name, rid },
        );
    }
    if (use_fn_consts) {
        try w.writeAll("#if defined(__METAL_VERSION__)\n");
        for (abi.fn_consts) |fc| {
            try w.print("constant {s} qs__fc__{s}__{s} [[function_constant({d})]];\n", .{
                fc.cpp_type,
                rid,
                fc.name,
                fc.index,
            });
        }
        try w.writeAll("#endif\n\n");
    }

    const metal_attr_profile: c.MetalAttrProfile = switch (root) {
        .matmul => .minimal,
        .gemv => |g| g.metal_attrs,
        .map => |m| m.metal_attrs,
        .rope => .full,
    };
    const metal_attrs = switch (metal_attr_profile) {
        .full => "QS_METAL_ATTRS",
        .minimal => "QS_METAL_MIN_ATTRS",
        .minimal_u16 => "QS_METAL_MIN_U16_ATTRS",
        .minimal_tidx => "QS_METAL_MIN_TIDX_ATTRS",
        .grid_1d => "QS_METAL_GRID1_ATTRS",
        .grid_2d => "QS_METAL_GRID2_ATTRS",
        .grid_3d => "QS_METAL_GRID3_ATTRS",
        .tg1_tid => "QS_METAL_TG1_TID_ATTRS",
        .tg2_lane => "QS_METAL_TG2_LANE_ATTRS",
        .tg2_lane_sg => "QS_METAL_TG2_LANE_SG_ATTRS",
        .tg3_lane => "QS_METAL_TG3_LANE_ATTRS",
    };
    const metal_pass_attrs = switch (metal_attr_profile) {
        .full => "QS_METAL_PASS_ATTRS",
        .minimal => "QS_METAL_MIN_PASS_ATTRS",
        .minimal_u16 => "QS_METAL_MIN_U16_PASS_ATTRS",
        .minimal_tidx => "QS_METAL_MIN_TIDX_PASS_ATTRS",
        .grid_1d => "QS_METAL_GRID1_PASS_ATTRS",
        .grid_2d => "QS_METAL_GRID2_PASS_ATTRS",
        .grid_3d => "QS_METAL_GRID3_PASS_ATTRS",
        .tg1_tid => "QS_METAL_TG1_TID_PASS_ATTRS",
        .tg2_lane => "QS_METAL_TG2_LANE_PASS_ATTRS",
        .tg2_lane_sg => "QS_METAL_TG2_LANE_SG_PASS_ATTRS",
        .tg3_lane => "QS_METAL_TG3_LANE_PASS_ATTRS",
    };
    try w.print("QS_KERNEL qs_fus__{s}(\n    QS_ARGS__{s}__{s}\n    {s}\n) {{\n", .{
        rid,
        rid,
        be_name,
        metal_attrs,
    });
    try w.print("    ::qs_gen__{s}__{s}::Bindings qs__b = {{ ", .{ rid, be_name });
    if (abi.buffers.len == 0) {
        try w.writeAll("0u");
    } else {
        for (abi.buffers, 0..) |b, i| {
            if (i > 0) try w.writeAll(", ");
            try w.print("qs__op_{s}", .{b.name});
        }
    }
    try w.writeAll(" };\n");
    if (use_fn_consts) {
        try w.writeAll("#if defined(__METAL_VERSION__)\n");
        try w.print("    const ::qs_gen__{s}__{s}::Params qs__p_eff = {{\n", .{ rid, be_name });
        for (abi.param_fields, 0..) |f, fi| {
            const sep = if (fi + 1 < abi.param_fields.len) "," else "";
            var is_fc = false;
            for (abi.fn_consts) |fc| {
                if (std.mem.eql(u8, fc.name, f.name)) {
                    is_fc = true;
                    break;
                }
            }
            if (is_fc) {
                try w.print("        is_function_constant_defined(qs__fc__{s}__{s}) ? qs__fc__{s}__{s} : qs__params.", .{
                    rid,
                    f.name,
                    rid,
                    f.name,
                });
                try emitOperandIdent(w, f.name);
                try w.print("{s}\n", .{sep});
            } else {
                try w.writeAll("        qs__params.");
                try emitOperandIdent(w, f.name);
                try w.print("{s}\n", .{sep});
            }
        }
        try w.writeAll("    };\n#else\n");
        try w.print("    const ::qs_gen__{s}__{s}::Params& qs__p_eff = qs__params;\n", .{ rid, be_name });
        try w.writeAll("#endif\n");
    }
    const params_expr = if (use_fn_consts)
        "qs__p_eff"
    else if (emit_params_arg)
        "qs__params"
    else
        try std.fmt.allocPrint(allocator, "qs__empty_params__{s}", .{rid});
    defer if (!emit_params_arg and !use_fn_consts) allocator.free(params_expr);
    if (root == .matmul) {
        try w.print(
            "    QS_SHARED(qs_u8, qs__tg_smem, ::qs_cores::{s}::template smem_bytes<::qs_gen__{s}__{s}::Binding>()) __attribute__((aligned(16)));\n" ++
                "    ::qs_cores::{s}::template run<::qs_gen__{s}__{s}::Binding>(qs__b, {s}, qs__tg_smem {s});\n",
            .{ core_sym, rid, be_name, core_sym, rid, be_name, params_expr, metal_pass_attrs },
        );
    } else if (root == .map and root.map.smem_decls.len > 0) {
        if (root.map.smem_bytes > 0) return error.ConflictingSmemSpecs;
        if (c.validateSmemDecls(root.map.smem_decls) != null) return error.InvalidSmemDecls;
        for (root.map.smem_decls) |decl| {
            try w.print("    QS_SHARED({s}, qs__tg_{s}, {d}u) __attribute__((aligned(16)));\n", .{
                decl.elem_type.cppTypeName(),
                decl.name,
                decl.count,
            });
        }
        try w.print("    ::qs_cores::{s}::template run<::qs_gen__{s}__{s}::Binding>(qs__b, {s}", .{
            core_sym,
            rid,
            be_name,
            params_expr,
        });
        for (root.map.smem_decls) |decl| {
            try w.print(", qs__tg_{s}", .{decl.name});
        }
        try w.print(" {s});\n", .{metal_pass_attrs});
    } else if ((root == .map and root.map.smem_bytes > 0) or (root == .gemv and root.gemv.smem_bytes > 0)) {
        const smem_bytes: u32 = if (root == .map) root.map.smem_bytes else root.gemv.smem_bytes;
        try w.print(
            "    QS_SHARED(qs_u8, qs__tg_smem, {d}u) __attribute__((aligned(16)));\n" ++
                "    ::qs_cores::{s}::template run<::qs_gen__{s}__{s}::Binding>(qs__b, {s}, qs__tg_smem {s});\n",
            .{ smem_bytes, core_sym, rid, be_name, params_expr, metal_pass_attrs },
        );
    } else {
        try w.print(
            "    ::qs_cores::{s}::template run<::qs_gen__{s}__{s}::Binding>(qs__b, {s} {s});\n",
            .{ core_sym, rid, be_name, params_expr, metal_pass_attrs },
        );
    }
    try w.writeAll("}\n");
    if (use_fn_consts) {
        try w.writeAll(METAL_FN_CONST_PARAM_REF_POP);
    }

    return aw.toOwnedSlice();
}

/// Emit the combined ABI header body for an X3 `Horizontal` composite (deduplicated shared
/// read-only buffers + combined `Params` layout with Zig `sizeof`/`alignof`/`QS_OFFSETOF` checks).
pub fn emitHorizontalHeaderBody(
    allocator: std.mem.Allocator,
    h: tree.Horizontal,
    abi: params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
    standalone: bool,
) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try params.checkParamsInlineBytes(abi.params_size);

    const hid = h.id;
    const be_name = backend.endpointName();

    try w.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try w.print("// AUTO-GENERATED by quickgroup-fusion (X3 Horizontal composite `{s}`, backend={s}, order=.{s}).\n", .{
        hid,
        be_name,
        @tagName(order),
    });
    if (standalone) {
        try w.writeAll("#pragma once\n#include \"qs_kernel.h\"\n\n");
    } else {
        try w.writeByte('\n');
    }

    try w.print("namespace qs_gen__{s}__{s} {{\n\n", .{ hid, be_name });
    try w.writeAll("struct Params {\n");
    for (abi.param_fields) |f| {
        try w.print("    {s} ", .{f.cpp_type});
        try emitOperandIdent(w, f.name);
        try w.writeAll(";\n");
    }
    try w.writeAll("};\n");
    try w.print("QS_STATIC_ASSERT(sizeof(Params) == {d}u, \"Horizontal Params size mismatch vs Zig HostParams\");\n", .{abi.params_size});
    try w.print("QS_STATIC_ASSERT(alignof(Params) == {d}u, \"Horizontal Params align mismatch vs Zig HostParams\");\n", .{abi.params_align});
    for (abi.param_fields) |f| {
        try w.writeAll("QS_STATIC_ASSERT(QS_OFFSETOF(Params, ");
        try emitOperandIdent(w, f.name);
        try w.print(") == {d}u, \"Horizontal Params.{s} offset mismatch vs Zig HostParams\");\n", .{
            f.offset,
            f.name,
        });
    }
    try w.writeByte('\n');

    try w.writeAll("struct BindingSlots {\n");
    for (abi.buffers) |b| {
        try w.print("    QS_STATIC_CONSTEXPR qs_u32 slot__{s} = {d}u;\n", .{ b.name, b.index });
    }
    try w.print("    QS_STATIC_CONSTEXPR qs_u32 slot_params = {d}u;\n", .{abi.params_buffer_index});
    try w.print("    QS_STATIC_CONSTEXPR qs_u32 buffer_count = {d}u;\n", .{abi.buffers.len});
    try w.writeAll("};\n\n");

    if (backend == .metal and abi.fn_consts.len > 0) {
        try w.writeAll("struct FnConstSlots {\n");
        for (abi.fn_consts) |fc| {
            try w.print("    QS_STATIC_CONSTEXPR qs_u32 fc__{s} = {d}u;\n", .{ fc.name, fc.index });
        }
        try w.print("    QS_STATIC_CONSTEXPR qs_u32 count = {d}u;\n", .{abi.fn_consts.len});
        try w.writeAll("};\n\n");
    }
    try w.print("}} // namespace qs_gen__{s}__{s}\n\n", .{ hid, be_name });

    try w.print("#define QS_ARGS__{s}__{s} \\\n", .{ hid, be_name });
    for (abi.buffers) |b| {
        switch (b.addr_space) {
            .constant => {
                if (!b.isConst()) return error.WritableConstantBuffer;
                try w.print("    QS_BUF_CONST({s}, qs__op_{s}, {d}), \\\n", .{ b.cpp_elem_type, b.name, b.index });
            },
            .threadgroup => return error.ThreadgroupBufferUnsupportedInHostBindings,
            .device_global => {
                if (b.isConst()) {
                    try w.print("    QS_BUF_IN({s}, qs__op_{s}, {d}), \\\n", .{ b.cpp_elem_type, b.name, b.index });
                } else {
                    try w.print("    QS_BUF_OUT({s}, qs__op_{s}, {d}), \\\n", .{ b.cpp_elem_type, b.name, b.index });
                }
            },
        }
    }
    try w.print("    QS_PARAM(::qs_gen__{s}__{s}::Params, qs__params, {d})\n\n", .{
        hid,
        be_name,
        abi.params_buffer_index,
    });

    return aw.toOwnedSlice();
}

/// Collect deduplicated `.qkh.hpp` headers across all sibling branches of an X3 `Horizontal` composite.
pub fn collectUniqueHeadersForHorizontal(allocator: std.mem.Allocator, h: tree.Horizontal) ![][]const u8 {
    var list: std.ArrayList([]const u8) = .empty;
    errdefer list.deinit(allocator);
    for (h.branches) |br| {
        const br_hdrs = try collectUniqueHeaders(allocator, br.root);
        defer allocator.free(br_hdrs);
        for (br_hdrs) |hdr| {
            var dup = false;
            for (list.items) |prev| {
                if (std.mem.eql(u8, prev, hdr)) {
                    dup = true;
                    break;
                }
            }
            if (!dup) try list.append(allocator, hdr);
        }
    }
    return list.toOwnedSlice(allocator);
}

/// Emit the single fused device kernel entrypoint for an X3 `Horizontal` sibling composite
/// from runtime-supplied precomputed branch ABI layouts (zero comptime unrolling).
/// Partitions `QS_BLOCK_IDX_X()` across each branch's disjoint `[tg_offset, tg_offset + tg_count)` slice.
pub fn emitHorizontalDeviceKernelBody(
    allocator: std.mem.Allocator,
    h: tree.Horizontal,
    abi: params.RootAbiLayout,
    branch_abis: []const params.RootAbiLayout,
    order: c.MathOrder,
    backend: c.BackendKind,
) ![]u8 {
    if (branch_abis.len != h.branches.len) return error.BranchAbiCountMismatch;

    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;

    try params.checkParamsInlineBytes(abi.params_size);

    const hid = h.id;
    const be_name = backend.endpointName();

    try w.writeAll("// SPDX-License-Identifier: Apache-2.0\n");
    try w.print("// AUTO-GENERATED X3 Horizontal sibling device kernel for `{s}` (backend={s}, order=.{s}).\n\n", .{
        hid,
        be_name,
        @tagName(order),
    });
    try w.print("QS_KERNEL qs_fus__{s}(\n    QS_ARGS__{s}__{s}\n    QS_METAL_ATTRS\n) {{\n", .{
        hid,
        hid,
        be_name,
    });
    var has_total_elems = false;
    for (abi.param_fields) |f| {
        if (std.mem.eql(u8, f.name, "total_elems")) {
            has_total_elems = true;
            break;
        }
    }

    try w.writeAll("    const qs_u32 qs__tg_x = QS_BLOCK_IDX_X();\n");
    if (has_total_elems) {
        try w.writeAll("    const qs_u32 qs__bdx = QS_BLOCK_DIM_X();\n");
        try w.writeAll("    if (qs__bdx == 0u || qs__params.qs__op_total_elems == 0u) return;\n");
        try w.writeAll("    const qs_u32 qs__unit_tgs = (qs__params.qs__op_total_elems - 1u) / qs__bdx + 1u;\n");
    } else {
        try w.writeAll("    const qs_u32 qs__unit_tgs = 1u;\n");
    }

    for (h.branches, branch_abis) |br, br_abi| {
        const br_id = br.root.id();
        const core_sym = br.root.contract().cpp_symbol;

        try w.writeAll("    {\n");
        try w.print("        const qs_u32 qs__br_start = {d}u * qs__unit_tgs;\n", .{br.tg_offset});
        try w.print("        const qs_u32 qs__br_tgs = {d}u * qs__unit_tgs;\n", .{br.tg_count});
        try w.writeAll("        if (qs__tg_x >= qs__br_start && qs__tg_x < qs__br_start + qs__br_tgs) {\n");
        try w.print("            ::qs_gen__{s}__{s}::Bindings qs__b = {{ ", .{ br_id, be_name });
        if (br_abi.buffers.len == 0) {
            try w.writeAll("0u");
        } else {
            for (br_abi.buffers, 0..) |b, i| {
                if (i > 0) try w.writeAll(", ");
                try w.print("qs__op_{s}", .{b.name});
            }
        }
        try w.writeAll(" };\n");
        try w.print(
            "            ::qs_cores::{s}::template runPartitioned<::qs_gen__{s}__{s}::Binding>(qs__b, qs__params, qs__tg_x - qs__br_start, qs__br_tgs QS_METAL_PASS_ATTRS);\n",
            .{ core_sym, br_id, be_name },
        );
        try w.writeAll("            return;\n        }\n    }\n");
    }

    try w.writeAll("}\n");
    return aw.toOwnedSlice();
}

test "emitRootHeader uses portable QS_OFFSETOF rather than __builtin_offsetof" {
    const graphs = @import("graphs.zig");
    const root = graphs.graph_smoke_map_identity.single;
    const abi = comptime params.deriveRootAbiLayout(root, .metal);
    const hdr = try emitRootHeader(std.testing.allocator, root, abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(hdr);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_STATIC_ASSERT(QS_OFFSETOF(Params, ") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "__builtin_offsetof") == null);
}

test "zero-scalar Params elision follows RootAbiLayout.hasParamsBinding" {
    const graphs = @import("graphs.zig");

    // 1. Zero-scalar graph with buffers: elides QS_PARAM and emits qs__empty_params__.
    const zero_scalar_root = comptime blk: {
        var r = graphs.graph_smoke_map_identity.single;
        r.map.id = "smoke_zero_scalar";
        r.map.contract.operands = &.{};
        break :blk r;
    };
    {
        const root = zero_scalar_root;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        try std.testing.expect(!abi.has_scalars);
        try std.testing.expect(!abi.hasParamsBinding());

        const hdr = try emitRootHeader(std.testing.allocator, root, abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(hdr);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_PARAM(") == null);

        const body = try emitDeviceKernelBody(std.testing.allocator, root, abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "qs__empty_params__smoke_zero_scalar") != null);
    }

    // 2. Graph with scalars: keeps QS_PARAM and emits no qs__empty_params__.
    {
        const root = graphs.graph_smoke_map_identity.single;
        const abi = comptime params.deriveRootAbiLayout(root, .metal);
        try std.testing.expect(abi.has_scalars);
        try std.testing.expect(abi.hasParamsBinding());

        const hdr = try emitRootHeader(std.testing.allocator, root, abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(hdr);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_PARAM(") != null);

        const body = try emitDeviceKernelBody(std.testing.allocator, root, abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "qs__empty_params__") == null);
    }

    // 3. Zero-scalar graph with zero buffers: keeps QS_PARAM so QS_ARGS stays non-empty.
    {
        const zero_buf_abi: params.RootAbiLayout = .{
            .params_size = 4,
            .params_align = 4,
            .param_fields = &.{.{
                .name = "qs__empty",
                .role = .scalar_u32,
                .cpp_type = "qs_u32",
                .offset = 0,
                .size = 4,
            }},
            .buffers = &.{},
            .params_buffer_index = 0,
            .has_scalars = false,
            .fn_consts = &.{},
        };
        try std.testing.expect(!zero_buf_abi.has_scalars);
        try std.testing.expect(zero_buf_abi.hasParamsBinding());

        const root = zero_scalar_root;
        const hdr = try emitRootHeader(std.testing.allocator, root, zero_buf_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(hdr);
        try std.testing.expect(std.mem.indexOf(u8, hdr, "QS_PARAM(") != null);

        const body = try emitDeviceKernelBody(std.testing.allocator, root, zero_buf_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(body);
        try std.testing.expect(std.mem.indexOf(u8, body, "qs__empty_params__") == null);
    }

    // 4. MapCore.metal_attrs switches emitted Metal attributes cleanly (full, minimal, minimal_tidx).
    {
        const min_root = comptime blk: {
            var r = graphs.graph_smoke_map_identity.single;
            r.map.metal_attrs = .minimal;
            break :blk r;
        };
        const min_abi = comptime params.deriveRootAbiLayout(min_root, .metal);
        const min_body = try emitDeviceKernelBody(std.testing.allocator, min_root, min_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(min_body);
        try std.testing.expect(std.mem.indexOf(u8, min_body, "QS_METAL_MIN_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, min_body, "QS_METAL_MIN_PASS_ATTRS") != null);

        const full_root = graphs.graph_smoke_map_identity.single;
        const full_abi = comptime params.deriveRootAbiLayout(full_root, .metal);
        const full_body = try emitDeviceKernelBody(std.testing.allocator, full_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(full_body);
        try std.testing.expect(std.mem.indexOf(u8, full_body, "QS_METAL_MIN_ATTRS") == null);
        try std.testing.expect(std.mem.indexOf(u8, full_body, "QS_METAL_ATTRS") != null);

        var tidx_root = graphs.graph_smoke_map_identity.single;
        tidx_root.map.metal_attrs = .minimal_tidx;
        const tidx_decls = [_]c.SmemArrayDecl{
            .{ .name = "sg_cnt", .elem_type = .atomic_u32, .count = 4096 },
            .{ .name = "sort_cnt", .elem_type = .u32, .count = 256 },
            .{ .name = "warp_e", .elem_type = .f32, .count = 8 },
            .{ .name = "buf_bf16", .elem_type = .bf16, .count = 16 },
            .{ .name = "buf_f16", .elem_type = .f16, .count = 16 },
        };
        tidx_root.map.smem_decls = &tidx_decls;
        const tidx_body = try emitDeviceKernelBody(std.testing.allocator, tidx_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(tidx_body);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, "QS_METAL_MIN_TIDX_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, "QS_METAL_MIN_TIDX_PASS_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, "QS_SHARED(qs_atomic_u32, qs__tg_sg_cnt, 4096u) __attribute__((aligned(16)));") != null);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, "QS_SHARED(qs_u32, qs__tg_sort_cnt, 256u) __attribute__((aligned(16)));") != null);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, "QS_SHARED(float, qs__tg_warp_e, 8u) __attribute__((aligned(16)));") != null);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, "QS_SHARED(qs_native_bf16, qs__tg_buf_bf16, 16u) __attribute__((aligned(16)));") != null);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, "QS_SHARED(qs_native_f16, qs__tg_buf_f16, 16u) __attribute__((aligned(16)));") != null);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, "qs__tg_smem") == null);
        try std.testing.expect(std.mem.indexOf(u8, tidx_body, ", qs__tg_sg_cnt, qs__tg_sort_cnt, qs__tg_warp_e, qs__tg_buf_bf16, qs__tg_buf_f16 QS_METAL_MIN_TIDX_PASS_ATTRS);") != null);

        var grid1_root = graphs.graph_smoke_map_identity.single;
        grid1_root.map.metal_attrs = .grid_1d;
        const grid1_body = try emitDeviceKernelBody(std.testing.allocator, grid1_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(grid1_body);
        try std.testing.expect(std.mem.indexOf(u8, grid1_body, "QS_METAL_GRID1_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, grid1_body, "QS_METAL_GRID1_PASS_ATTRS") != null);

        var grid3_root = graphs.graph_smoke_map_identity.single;
        grid3_root.map.metal_attrs = .grid_3d;
        const grid3_body = try emitDeviceKernelBody(std.testing.allocator, grid3_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(grid3_body);
        try std.testing.expect(std.mem.indexOf(u8, grid3_body, "QS_METAL_GRID3_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, grid3_body, "QS_METAL_GRID3_PASS_ATTRS") != null);

        var tg1_root = graphs.graph_smoke_map_identity.single;
        tg1_root.map.metal_attrs = .tg1_tid;
        const tg1_body = try emitDeviceKernelBody(std.testing.allocator, tg1_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(tg1_body);
        try std.testing.expect(std.mem.indexOf(u8, tg1_body, "QS_METAL_TG1_TID_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, tg1_body, "QS_METAL_TG1_TID_PASS_ATTRS") != null);

        var tg2_root = graphs.graph_smoke_map_identity.single;
        tg2_root.map.metal_attrs = .tg2_lane;
        const tg2_body = try emitDeviceKernelBody(std.testing.allocator, tg2_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(tg2_body);
        try std.testing.expect(std.mem.indexOf(u8, tg2_body, "QS_METAL_TG2_LANE_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, tg2_body, "QS_METAL_TG2_LANE_PASS_ATTRS") != null);

        var grid2_root = graphs.graph_smoke_map_identity.single;
        grid2_root.map.metal_attrs = .grid_2d;
        const grid2_body = try emitDeviceKernelBody(std.testing.allocator, grid2_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(grid2_body);
        try std.testing.expect(std.mem.indexOf(u8, grid2_body, "QS_METAL_GRID2_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, grid2_body, "QS_METAL_GRID2_PASS_ATTRS") != null);

        var tg2sg_root = graphs.graph_smoke_map_identity.single;
        tg2sg_root.map.metal_attrs = .tg2_lane_sg;
        const tg2sg_body = try emitDeviceKernelBody(std.testing.allocator, tg2sg_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(tg2sg_body);
        try std.testing.expect(std.mem.indexOf(u8, tg2sg_body, "QS_METAL_TG2_LANE_SG_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, tg2sg_body, "QS_METAL_TG2_LANE_SG_PASS_ATTRS") != null);

        var tg3_root = graphs.graph_smoke_map_identity.single;
        tg3_root.map.metal_attrs = .tg3_lane;
        const tg3_body = try emitDeviceKernelBody(std.testing.allocator, tg3_root, full_abi, .fast_lossless, .metal);
        defer std.testing.allocator.free(tg3_body);
        try std.testing.expect(std.mem.indexOf(u8, tg3_body, "QS_METAL_TG3_LANE_ATTRS") != null);
        try std.testing.expect(std.mem.indexOf(u8, tg3_body, "QS_METAL_TG3_LANE_PASS_ATTRS") != null);

        // Conflicting smem_bytes + smem_decls fails closed in codegen as well as tree.validateGraph.
        var bad_conflict = tidx_root;
        bad_conflict.map.smem_bytes = 64;
        try std.testing.expectError(
            error.ConflictingSmemSpecs,
            emitDeviceKernelBody(std.testing.allocator, bad_conflict, full_abi, .fast_lossless, .metal),
        );

        // Invalid smem_decls (zero count) fails closed in codegen as well as tree.validateGraph.
        var bad_decls = tidx_root;
        const zero_decl = [_]c.SmemArrayDecl{.{ .name = "empty_arr", .elem_type = .u32, .count = 0 }};
        bad_decls.map.smem_decls = &zero_decl;
        try std.testing.expectError(
            error.InvalidSmemDecls,
            emitDeviceKernelBody(std.testing.allocator, bad_decls, full_abi, .fast_lossless, .metal),
        );
    }
}

test "codegen: emits eval_src_index uniform overload, multi-arg tee_store CheckSig, and call_store" {
    const graphs = @import("graphs.zig");
    const base_map = graphs.graph_smoke_map_identity.single.map;
    const vt_u32: c.ValueType = .{ .dtype = .uint32 };
    const vt_i32: c.ValueType = .{ .dtype = .int32 };
    const vt_f32: c.ValueType = .{ .dtype = .float32 };

    const idx_node = comptime tree.KernelNode.init("cg_src_idx", .{
        .role = .index_map,
        .in_arity = 0,
        .out_arity = 1,
        .granularity = .element,
        .supported_tiles = &.{.{ .m = 1, .n = 64, .k = 16 }},
        .type_pairs = &.{.{ .in = vt_u32, .out = vt_i32 }},
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{
            .{ .name = "idx_tbl", .spec = .{ .buffer_ro = .{ .value_type = vt_i32, .addr_space = .device_global, .index_domain = .indexed_list } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "CgSrcIdxMap",
        .cpp_header = "fusion/map_core.qkh.hpp",
    }, base_map.cpu_ref, graphs.ALL_BACKENDS, null, null);

    const het_tee = comptime tree.KernelNode.init("cg_het_tee", .{
        .role = .tee_store,
        .in_arity = 1,
        .out_arity = 2,
        .granularity = .element,
        .supported_tiles = &.{.{ .m = 1, .n = 64, .k = 16 }},
        .type_pairs = &.{
            .{ .in = vt_i32, .out = vt_i32 },
            .{ .in = vt_f32, .out = vt_f32 },
        },
        .width_ratio = .{ .in_width = 1, .out_width = 1 },
        .output_transform = .none,
        .operands = &.{
            .{ .name = "out_id", .spec = .{ .buffer_wo = .{ .value_type = vt_i32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
            .{ .name = "out_val", .spec = .{ .buffer_wo = .{ .value_type = vt_f32, .addr_space = .device_global, .index_domain = .row } }, .required = true },
        },
        .needs_context = .{ .row_idx = true, .col_idx = false, .k_idx = false, .batch_idx = false, .group_idx = false, .lane_idx = false, .warp_idx = false, .row_len = false, .head_idx = false },
        .load_schedule = .default,
        .block_m = 1,
        .block_k = 1,
        .cpp_symbol = "CgHetTeeStore",
        .cpp_header = "fusion/map_core.qkh.hpp",
    }, base_map.cpu_ref, graphs.ALL_BACKENDS, null, null);

    const test_root: tree.Root = comptime blk: {
        var m = base_map;
        m.id = "cg_indexed_het_tee";
        m.index_slots.src_index = &idx_node;
        m.slots.store = &het_tee;
        m.slot_contracts.store.accepted_type_pairs = &.{.{ .in = vt_f32, .out = vt_f32 }};
        break :blk .{ .map = m };
    };

    const abi = comptime params.deriveRootAbiLayout(test_root, .metal);
    const hdr = try emitRootHeader(std.testing.allocator, test_root, abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(hdr);

    // Multi-arg tee_store CheckSig verifies `(qs_i32, float, const Ctx&) -> void`.
    try std.testing.expect(std.mem.indexOf(u8, hdr, "typedef void (*qs__expected_fn_t)(qs_i32, float, const ::qs_hooks::CgHetTeeStore__Ctx&);") != null);
    // Narrowed call_store forwarder emitted; 1-arg eval_store omitted for multi-arg tee_store.
    try std.testing.expect(std.mem.indexOf(u8, hdr, "call_store(QS_CONST_REF(Bindings) qs__b, QS_PARAM_REF(Qs__Params) qs__p, QS_CONST_REF(Coord) qs__c, Qs__Args... qs__args)") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "eval_store(") == null);
    // Both 0-arg and uniform 1-arg eval_src_index emitted; empty dst_index collapses to identity.
    try std.testing.expect(std.mem.indexOf(u8, hdr, "qs_i32 eval_src_index(QS_CONST_REF(Bindings) qs__b") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "qs_i32 eval_src_index(Qs__V, QS_CONST_REF(Bindings) qs__b") != null);
    try std.testing.expect(std.mem.indexOf(u8, hdr, "Qs__V eval_dst_index(Qs__V qs__v,") != null);
}

test "codegen: emitHorizontalDeviceKernelBody rejects mismatched branch ABI count and survives OOM" {
    const graphs = @import("graphs.zig");
    const h = graphs.graph_x3_horizontal_sibling.horizontal;
    const habi = comptime params.deriveHorizontalAbiLayout(h, .metal);
    const br_abis = comptime blk: {
        var abis: [h.branches.len]params.RootAbiLayout = undefined;
        for (h.branches, 0..) |br, bi| {
            abis[bi] = params.deriveRootAbiLayout(br.root, .metal);
        }
        const final = abis;
        break :blk final;
    };
    try std.testing.expectError(
        error.BranchAbiCountMismatch,
        emitHorizontalDeviceKernelBody(std.testing.allocator, h, habi, &.{}, .fast_lossless, .metal),
    );
    try std.testing.checkAllAllocationFailures(std.testing.allocator, struct {
        fn runEmit(a: std.mem.Allocator, horiz: tree.Horizontal, layout: params.RootAbiLayout, branches: []const params.RootAbiLayout) !void {
            const body = emitHorizontalDeviceKernelBody(a, horiz, layout, branches, .fast_lossless, .metal) catch |err| switch (err) {
                error.WriteFailed => return error.OutOfMemory,
                else => return err,
            };
            defer a.free(body);
            try std.testing.expect(std.mem.indexOf(u8, body, "QS_KERNEL qs_fus__x3_horizontal_sibling(") != null);
        }
    }.runEmit, .{ h, habi, &br_abis });
}

test "codegen: opt-in fn_const_params emits Metal function constants while leaving untouched and non-Metal shaders unchanged" {
    const graphs = @import("graphs.zig");
    const base_root = graphs.graph_smoke_map_scaled.single; // scalars: total_elems (u32), scale (f32)
    const fc_root = comptime base_root.withFnConstParams(&.{"total_elems"});

    // 1. Untouched graph emits zero function_constant declarations or QS_PARAM_REF override.
    const base_abi = comptime params.deriveRootAbiLayout(base_root, .metal);
    const base_hdr = try emitRootHeaderBody(std.testing.allocator, base_root, base_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(base_hdr);
    const base_dev = try emitDeviceKernelBody(std.testing.allocator, base_root, base_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(base_dev);
    try std.testing.expect(std.mem.indexOf(u8, base_hdr, "#undef QS_PARAM_REF") == null);
    try std.testing.expect(std.mem.indexOf(u8, base_hdr, "push_macro") == null);
    try std.testing.expect(std.mem.indexOf(u8, base_hdr, "FnConstSlots") == null);
    try std.testing.expect(std.mem.indexOf(u8, base_dev, "function_constant") == null);
    try std.testing.expect(std.mem.indexOf(u8, base_dev, "qs__p_eff") == null);
    try std.testing.expect(std.mem.indexOf(u8, base_dev, "pop_macro") == null);

    // 2. Opt-in graph on Metal emits scoped QS_PARAM_REF thread-ref override, FnConstSlots, optional
    //    function_constant(0) ONLY for total_elems, and qs__p_eff preserving runtime scale.
    const fc_abi = comptime params.deriveRootAbiLayout(fc_root, .metal);
    const fc_hdr = try emitRootHeaderBody(std.testing.allocator, fc_root, fc_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(fc_hdr);
    const fc_dev = try emitDeviceKernelBody(std.testing.allocator, fc_root, fc_abi, .fast_lossless, .metal);
    defer std.testing.allocator.free(fc_dev);
    try std.testing.expect(std.mem.indexOf(u8, fc_hdr, METAL_FN_CONST_PARAM_REF_PUSH) != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_hdr, "QS_STATIC_CONSTEXPR qs_u32 fc__total_elems = 0u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_hdr, "fc__scale") == null);
    try std.testing.expect(std.mem.indexOf(u8, fc_dev, "constant qs_u32 qs__fc__smoke_map_scaled__total_elems [[function_constant(0)]];") != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_dev, "is_function_constant_defined(qs__fc__smoke_map_scaled__total_elems) ? qs__fc__smoke_map_scaled__total_elems : qs__params.qs__op_total_elems,") != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_dev, "        qs__params.qs__op_scale\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_dev, "(qs__b, qs__p_eff QS_METAL_PASS_ATTRS);") != null);
    try std.testing.expect(std.mem.indexOf(u8, fc_dev, METAL_FN_CONST_PARAM_REF_POP) != null);

    // 2b. assembleMetalShader places METAL_FN_CONST_PARAM_REF_PUSH right after qs_kernel.h
    //     (BEFORE core_headers that use QS_PARAM_REF), and emits zero override bytes when
    //     fn_consts is empty.
    const fake_qkh = "struct DummyCore { template <typename B> static void run(QS_PARAM_REF(typename B::Params) p); };";
    const fc_assembled = try assembleMetalShader(std.testing.allocator, fc_abi, .{
        .prefix = "// prefix\n",
        .qs_kernel_h = "#define QS_PARAM_REF(T) constant const T&",
        .extra_headers = "// extra",
        .core_headers = fake_qkh,
        .abi_hdr = fc_hdr,
        .dev_body = fc_dev,
    });
    defer std.testing.allocator.free(fc_assembled);
    const qsk_pos = std.mem.indexOf(u8, fc_assembled, "#define QS_PARAM_REF(T) constant const T&").?;
    const push_pos = std.mem.indexOf(u8, fc_assembled, METAL_FN_CONST_PARAM_REF_PUSH).?;
    const core_pos = std.mem.indexOf(u8, fc_assembled, fake_qkh).?;
    const pop_pos = std.mem.indexOf(u8, fc_assembled, METAL_FN_CONST_PARAM_REF_POP).?;
    try std.testing.expect(qsk_pos < push_pos);
    try std.testing.expect(push_pos < core_pos);
    try std.testing.expect(core_pos < pop_pos);

    const base_assembled = try assembleMetalShader(std.testing.allocator, base_abi, .{
        .prefix = "// prefix\n",
        .qs_kernel_h = "#define QS_PARAM_REF(T) constant const T&",
        .extra_headers = "",
        .core_headers = fake_qkh,
        .abi_hdr = base_hdr,
        .dev_body = base_dev,
    });
    defer std.testing.allocator.free(base_assembled);
    try std.testing.expect(std.mem.indexOf(u8, base_assembled, "QS__FC_PARAM_REF_PUSHED") == null);
    try std.testing.expectEqualStrings("", metalFnConstParamRefPush(base_abi));
    try std.testing.expectEqualStrings(METAL_FN_CONST_PARAM_REF_PUSH, metalFnConstParamRefPush(fc_abi));

    // 3. Non-Metal backend (.cuda) is byte-identical with or without fn_const_params.
    const cuda_base_hdr = try emitRootHeaderBody(std.testing.allocator, base_root, comptime params.deriveRootAbiLayout(base_root, .cuda), .fast_lossless, .cuda);
    defer std.testing.allocator.free(cuda_base_hdr);
    const cuda_fc_hdr = try emitRootHeaderBody(std.testing.allocator, fc_root, comptime params.deriveRootAbiLayout(fc_root, .cuda), .fast_lossless, .cuda);
    defer std.testing.allocator.free(cuda_fc_hdr);
    try std.testing.expectEqualStrings(cuda_base_hdr, cuda_fc_hdr);
    const cuda_base_dev = try emitDeviceKernelBody(std.testing.allocator, base_root, comptime params.deriveRootAbiLayout(base_root, .cuda), .fast_lossless, .cuda);
    defer std.testing.allocator.free(cuda_base_dev);
    const cuda_fc_dev = try emitDeviceKernelBody(std.testing.allocator, fc_root, comptime params.deriveRootAbiLayout(fc_root, .cuda), .fast_lossless, .cuda);
    defer std.testing.allocator.free(cuda_fc_dev);
    try std.testing.expectEqualStrings(cuda_base_dev, cuda_fc_dev);
}

test "codegen: emitDeviceKernelBody refuses fn_consts when hasParamsBinding is false" {
    const graphs = @import("graphs.zig");
    const root: tree.Root = comptime blk: {
        var r = graphs.graph_smoke_map_identity.single;
        r.map.id = "smoke_zero_scalar";
        r.map.contract.operands = &.{};
        break :blk r;
    };
    var bad_abi = comptime params.deriveRootAbiLayout(root, .metal);
    const bogus_fc = [_]params.FnConstBinding{.{
        .index = 0,
        .name = "k_dim",
        .role = .scalar_u32,
        .cpp_type = "qs_u32",
    }};
    bad_abi.fn_consts = &bogus_fc;
    try std.testing.expectError(
        error.FnConstRequiresParams,
        emitDeviceKernelBody(std.testing.allocator, root, bad_abi, .fast_lossless, .metal),
    );
}

test "error-path: emitKernelSource" {
    const graphs = @import("graphs.zig");
    const qsgate = @import("qsgate");
    const root = graphs.graph_smoke_map_scaled.single;
    const abi = comptime params.deriveRootAbiLayout(root, .metal);
    const files = [_]PortableUnit{
        .{ .name = "fusion/smoke_bf16_hooks.qkh.hpp", .source = "// hooks\n" },
        .{ .name = "fusion/not_used.qkh.hpp", .source = "// not used\n" },
        .{ .name = "fusion/map_core.qkh.hpp", .source = ROPE_MATH_REQUIRE_MARKER ++ "\n// core\n" },
    };
    const runs = try qsgate.run(struct {
        fn run(alloc: std.mem.Allocator, layout: params.RootAbiLayout, units: []const PortableUnit) !void {
            const prelude: PortableUnit = .{ .name = "first.h", .source = "// first\n" };
            const extra = [_]PortableUnit{.{ .name = "extra.h", .source = "// extra\n" }};
            const out = emitKernelSource(alloc, root, layout, .fast_lossless, .metal, units, prelude, &extra) catch |err| switch (err) {
                // std.Io.Writer.Allocating maps allocator OOM to error.WriteFailed.
                error.WriteFailed => return error.OutOfMemory,
                else => return err,
            };
            defer alloc.free(out);
            var pos: usize = 0;
            for ([_][]const u8{
                "first.h",
                "qs_kernel.h",
                "qs_rope_math.h",
                "extra.h",
                "smoke_map_scaled_metal.hpp",
                "fusion/map_core.qkh.hpp",
                "fusion/smoke_bf16_hooks.qkh.hpp",
                "smoke_map_scaled_metal.qk.hpp",
            }) |name| {
                var line: [128]u8 = undefined;
                const marker = try std.fmt.bufPrint(&line, "#line 1 \"{s}\"\n", .{name});
                pos = std.mem.indexOfPos(u8, out, pos, marker) orelse return error.TestExpectedEqual;
            }
            try std.testing.expect(std.mem.indexOf(u8, out, "// not used") == null);
        }
    }.run, .{ abi, &files });
    try std.testing.expect(runs >= 2);

    const no_marker = [_]PortableUnit{ files[0], .{ .name = files[2].name, .source = "// core\n" } };
    const plain = try emitKernelSource(std.testing.allocator, root, abi, .fast_lossless, .metal, &no_marker, null, &.{});
    defer std.testing.allocator.free(plain);
    try std.testing.expect(std.mem.startsWith(u8, plain, "#line 1 \"qs_kernel.h\"\n"));
    try std.testing.expect(std.mem.indexOf(u8, plain, "qs_rope_math.h\"\n") == null);
    try std.testing.expectError(
        error.MissingKernelHeader,
        emitKernelSource(std.testing.allocator, root, abi, .fast_lossless, .metal, files[0..1], null, &.{}),
    );

    const needs_header = [_]PortableUnit{ files[0], .{
        .name = files[2].name,
        .source = "// QS_REQUIRES: qs_nonfinite.h\n// QS_REQUIRES: mine.h\n// core\n",
    } };
    for ([_][]const PortableUnit{ &.{}, &.{.{ .name = "other.h", .source = "// other\n" }} }) |extra| {
        try std.testing.expectError(
            error.MissingRequiredHeader,
            emitKernelSource(std.testing.allocator, root, abi, .fast_lossless, .metal, &needs_header, null, extra),
        );
    }
    const mine = [_]PortableUnit{.{ .name = "mine.h", .source = "// mine\n" }};
    const met = try emitKernelSource(std.testing.allocator, root, abi, .fast_lossless, .metal, &needs_header, null, &mine);
    defer std.testing.allocator.free(met);
    try std.testing.expect(std.mem.indexOf(u8, met, "// mine\n") != null);
}

test "error-path: assembleMetalShader" {
    const graphs = @import("graphs.zig");
    const qsgate = @import("qsgate");
    const fc_root = comptime graphs.graph_smoke_map_scaled.single.withFnConstParams(&.{"total_elems"});
    const fc_abi = comptime params.deriveRootAbiLayout(fc_root, .metal);
    const parts: MetalShaderParts = .{
        .prefix = "// pfx\n",
        .qs_kernel_h = "// qs_kernel.h",
        .extra_headers = "// extra",
        .core_headers = "// core",
        .abi_hdr = "// abi",
        .dev_body = "// dev",
    };
    const runs = try qsgate.run(struct {
        fn run(alloc: std.mem.Allocator, abi: params.RootAbiLayout, p: MetalShaderParts) !void {
            const out = try assembleMetalShader(alloc, abi, p);
            defer alloc.free(out);
            try std.testing.expect(std.mem.indexOf(u8, out, METAL_FN_CONST_PARAM_REF_PUSH) != null);
        }
    }.run, .{ fc_abi, parts });
    try std.testing.expect(runs >= 2);
}
