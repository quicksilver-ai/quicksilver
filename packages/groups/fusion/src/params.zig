// SPDX-License-Identifier: Apache-2.0
//! Single-source comptime host `Params` (`@Struct(.@"extern", ...)`) and backend buffer
//! binding derivation from Zig `NodeContract.operands` (`quickgroup-fusion`, FUS-1).
//!
//! Uses `tree.walk(root, Visitor)` as the single traversal owner (no local recursion or
//! slot switches).

const std = @import("std");
const c = @import("contract.zig");
const tree = @import("tree.zig");

pub const MAX_OPERANDS: usize = 64;

pub const ParamFieldLayout = struct {
    name: []const u8,
    role: c.OperandRole,
    cpp_type: []const u8,
    offset: usize,
    size: usize,
};

pub const BufferBinding = struct {
    index: u8,
    name: []const u8,
    role: c.OperandRole,
    cpp_elem_type: []const u8,
    addr_space: c.AddrSpace,

    pub fn isConst(self: BufferBinding) bool {
        return self.role == .buffer_ro;
    }
};

pub fn checkParamsInlineBytes(params_size: usize) error{ParamsExceedMaxInlineBytes}!void {
    if (params_size > c.MAX_INLINE_BYTES) return error.ParamsExceedMaxInlineBytes;
}

pub const CollectedOperands = struct {
    scalars: [MAX_OPERANDS]c.OperandDecl,
    scalar_count: usize,
    buffers: [MAX_OPERANDS]c.OperandDecl,
    buffer_count: usize,
};

fn appendOperands(
    out: *CollectedOperands,
    operands: []const c.OperandDecl,
) void {
    for (operands) |op| {
        const role = op.spec.role();
        if (role == .none) continue;
        if (role.isScalar()) {
            for (out.scalars[0..out.scalar_count]) |prev| {
                if (std.mem.eql(u8, prev.name, op.name)) {
                    @compileError("duplicate scalar operand name in KernelGroup graph: " ++ op.name);
                }
            }
            if (out.scalar_count >= MAX_OPERANDS) @compileError("exceeded MAX_OPERANDS scalars");
            out.scalars[out.scalar_count] = op;
            out.scalar_count += 1;
        } else if (role.isBuffer()) {
            for (out.buffers[0..out.buffer_count]) |prev| {
                if (std.mem.eql(u8, prev.name, op.name)) {
                    @compileError("duplicate buffer operand name in KernelGroup graph: " ++ op.name);
                }
            }
            if (out.buffer_count >= MAX_OPERANDS) @compileError("exceeded MAX_OPERANDS buffers");
            out.buffers[out.buffer_count] = op;
            out.buffer_count += 1;
        }
    }
}

const CollectVisitor = struct {
    out: *CollectedOperands,

    pub fn onRoot(self: *CollectVisitor, root: tree.Root) void {
        appendOperands(self.out, root.contract().operands);
    }

    pub fn onOverflow(_: *CollectVisitor, _: []const u8, _: c.SlotKind, _: *const tree.KernelNode) void {
        @compileError("KernelNode chain depth exceeded MAX_CHAIN_DEPTH");
    }

    pub fn onNodeInOrder(self: *CollectVisitor, info: tree.WalkNodeInfo) void {
        appendOperands(self.out, info.node.contract.operands);
    }
};

pub fn collectRootOperandsComptime(comptime root: tree.Root) CollectedOperands {
    comptime {
        @setEvalBranchQuota(50_000);
        var out: CollectedOperands = .{
            .scalars = undefined,
            .scalar_count = 0,
            .buffers = undefined,
            .buffer_count = 0,
        };
        var v: CollectVisitor = .{ .out = &out };
        tree.walk(root, &v);
        return out;
    }
}

fn zigTypeForScalar(comptime role: c.OperandRole) type {
    return switch (role) {
        .scalar_u32 => u32,
        .scalar_i32 => i32,
        .scalar_f32 => f32,
        else => @compileError("unsupported scalar OperandRole in fusion Params"),
    };
}

pub fn cppTypeForScalar(role: c.OperandRole) []const u8 {
    return switch (role) {
        .scalar_u32 => "qs_u32",
        .scalar_i32 => "qs_i32",
        .scalar_f32 => "float",
        else => unreachable,
    };
}

/// Derive the exact Zig host `extern struct` type from a `Root` or `CollectedOperands`.
pub fn HostParamsType(comptime root_or_collected: anytype) type {
    @setEvalBranchQuota(100_000);
    const collected = comptime if (@TypeOf(root_or_collected) == CollectedOperands)
        root_or_collected
    else
        collectRootOperandsComptime(root_or_collected);
    if (collected.scalar_count == 0) {
        return extern struct {
            qs__empty: u32,
        };
    }

    const n = collected.scalar_count;
    comptime var field_names: [n][]const u8 = undefined;
    comptime var field_types: [n]type = undefined;
    comptime var field_attrs: [n]std.builtin.Type.Struct.FieldAttributes = @splat(.{});
    inline for (0..n) |i| {
        const op = collected.scalars[i];
        field_names[i] = op.name;
        field_types[i] = zigTypeForScalar(op.spec.role());
        field_attrs[i] = .{};
    }
    return @Struct(.@"extern", null, &field_names, &field_types, &field_attrs);
}

pub const RootAbiLayout = struct {
    params_size: usize,
    params_align: usize,
    param_fields: []const ParamFieldLayout,
    buffers: []const BufferBinding,
    params_buffer_index: u8,
    has_scalars: bool,

    /// Single owner for whether the generated kernel signature carries a `QS_PARAM` binding.
    /// Zero-scalar graphs elide `QS_PARAM` when at least one buffer argument is present;
    /// zero-buffer graphs keep `QS_PARAM` so `QS_ARGS__<id>__<backend>` stays syntactically non-empty.
    pub fn hasParamsBinding(self: RootAbiLayout) bool {
        return self.has_scalars or self.buffers.len == 0;
    }
};

/// Compute exact Zig `Params` size/align/field-offsets and backend buffer bindings at comptime.
pub fn deriveRootAbiLayout(comptime root: tree.Root, comptime backend: c.BackendKind) RootAbiLayout {
    return deriveRootAbiLayoutWithLimit(root, backend, c.MAX_INLINE_BYTES);
}

pub fn deriveRootAbiLayoutWithLimit(
    comptime root_or_collected: anytype,
    comptime backend: c.BackendKind,
    comptime max_inline_bytes: usize,
) RootAbiLayout {
    comptime {
        @setEvalBranchQuota(100_000);
        const is_collected = (@TypeOf(root_or_collected) == CollectedOperands);
        const collected = if (is_collected) root_or_collected else collectRootOperandsComptime(root_or_collected);
        const label = if (is_collected) "horizontal" else root_or_collected.id();
        const P = HostParamsType(collected);

        if (@sizeOf(P) > max_inline_bytes) {
            @compileError("Root Params struct exceeds qs.types.MAX_INLINE_BYTES");
        }

        const total_bindings = collected.buffer_count + 1;
        const limit = c.maxBufferBindings(backend);
        if (total_bindings > limit) {
            @compileError(std.fmt.comptimePrint(
                "Root {s} requires {d} buffer bindings (including Params), exceeding {s} limit of {d}",
                .{ label, total_bindings, @tagName(backend), limit },
            ));
        }

        const p_count = if (collected.scalar_count == 0) 1 else collected.scalar_count;
        var fields: [p_count]ParamFieldLayout = undefined;
        if (collected.scalar_count == 0) {
            fields[0] = .{
                .name = "qs__empty",
                .role = .scalar_u32,
                .cpp_type = "qs_u32",
                .offset = @offsetOf(P, "qs__empty"),
                .size = @sizeOf(u32),
            };
        } else {
            for (0..collected.scalar_count) |i| {
                const op = collected.scalars[i];
                const role = op.spec.role();
                const T = zigTypeForScalar(role);
                fields[i] = .{
                    .name = op.name,
                    .role = role,
                    .cpp_type = cppTypeForScalar(role),
                    .offset = @offsetOf(P, op.name),
                    .size = @sizeOf(T),
                };
            }
        }

        var bufs: [collected.buffer_count]BufferBinding = undefined;
        for (0..collected.buffer_count) |i| {
            const op = collected.buffers[i];
            const role = op.spec.role();
            if (!role.isBuffer()) @compileError("expected buffer OperandRole");
            const buf = op.spec.buffer() orelse @compileError("expected BufferOperand");
            bufs[i] = .{
                .index = @intCast(i),
                .name = op.name,
                .role = role,
                .cpp_elem_type = buf.value_type.cppTypeName(),
                .addr_space = buf.addr_space,
            };
        }

        const final_fields = fields;
        const final_bufs = bufs;
        return .{
            .params_size = @sizeOf(P),
            .params_align = @alignOf(P),
            .param_fields = &final_fields,
            .buffers = &final_bufs,
            .params_buffer_index = @intCast(collected.buffer_count),
            .has_scalars = collected.scalar_count > 0,
        };
    }
}

/// Collect deduplicated buffers (allowing shared read-only `buffer_ro` inputs across siblings)
/// and shared/unique scalar operands across all branches of an X3 `Horizontal` composite.
pub fn collectHorizontalOperandsComptime(comptime h: tree.Horizontal) CollectedOperands {
    comptime {
        @setEvalBranchQuota(100_000);
        var out: CollectedOperands = .{
            .scalars = undefined,
            .scalar_count = 0,
            .buffers = undefined,
            .buffer_count = 0,
        };
        for (h.branches) |br| {
            const c_br = collectRootOperandsComptime(br.root);
            for (c_br.scalars[0..c_br.scalar_count]) |op| {
                var found = false;
                for (out.scalars[0..out.scalar_count]) |prev| {
                    if (std.mem.eql(u8, prev.name, op.name)) {
                        if (prev.spec.role() != op.spec.role()) {
                            @compileError("horizontal sibling scalar role mismatch: " ++ op.name);
                        }
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (out.scalar_count >= MAX_OPERANDS) @compileError("horizontal exceeded MAX_OPERANDS scalars");
                    out.scalars[out.scalar_count] = op;
                    out.scalar_count += 1;
                }
            }
            for (c_br.buffers[0..c_br.buffer_count]) |op| {
                var found = false;
                for (out.buffers[0..out.buffer_count]) |prev| {
                    if (std.mem.eql(u8, prev.name, op.name)) {
                        if (prev.spec.role().isWritten() or op.spec.role().isWritten()) {
                            @compileError("horizontal sibling branches cannot share writable buffer: " ++ op.name);
                        }
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    if (out.buffer_count >= MAX_OPERANDS) @compileError("horizontal exceeded MAX_OPERANDS buffers");
                    out.buffers[out.buffer_count] = op;
                    out.buffer_count += 1;
                }
            }
        }
        return out;
    }
}

/// Derive the combined Zig host `extern struct` Params type for an X3 `Horizontal` composite.
pub fn HorizontalHostParamsType(comptime h: tree.Horizontal) type {
    return HostParamsType(comptime collectHorizontalOperandsComptime(h));
}

/// Compute exact combined Zig `Params` layout and deduplicated buffer bindings for an X3 `Horizontal` composite.
pub fn deriveHorizontalAbiLayout(comptime h: tree.Horizontal, comptime backend: c.BackendKind) RootAbiLayout {
    return deriveRootAbiLayoutWithLimit(comptime collectHorizontalOperandsComptime(h), backend, c.MAX_INLINE_BYTES);
}

/// Single-owner host launch grid-X helper derived from a `tree.Horizontal` graph's branch slices.
/// Computes `max_i(br.tg_offset + br.tg_count) * ceil(total_elems / bdx)` matching
/// `emitHorizontalDeviceKernelBody`'s runtime `[br.tg_offset * unit_tgs, (br.tg_offset + br.tg_count) * unit_tgs)`
/// partition (for contiguous zero-based slices, `max_i(br.tg_offset + br.tg_count) == sum(br.tg_count)`).
/// Returns 0 when `total_elems == 0` or `bdx == 0`.
pub fn horizontalGridX(comptime h: tree.Horizontal, total_elems: u32, bdx: u32) u32 {
    const total_unit_span: u32 = comptime blk: {
        var span: u32 = 0;
        for (h.branches) |br| {
            const end = br.tg_offset + br.tg_count;
            if (end > span) span = end;
        }
        break :blk span;
    };
    if (total_elems == 0 or bdx == 0) return 0;
    const unit_tgs: u32 = (total_elems - 1) / bdx + 1;
    return total_unit_span * unit_tgs;
}
