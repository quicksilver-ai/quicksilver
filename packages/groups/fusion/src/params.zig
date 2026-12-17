// SPDX-License-Identifier: Apache-2.0
//! Single-source comptime host `Params` (`@Struct(.@"extern", ...)`) and backend buffer
//! binding derivation from Zig `NodeContract.operands` (`quickgroup-fusion`, FUS-1).
//!
//! Eliminates hand-written C++/Zig host parameter struct copies: Zig computes the exact
//! `extern struct` type, `@sizeOf`, `@alignOf`, and `@offsetOf` for every field, and the
//! host generator (`codegen.zig`) emits matching C++14 `struct Params` + `sizeof`/`offsetof`
//! `QS_STATIC_ASSERT`s + backend buffer bindings from these computed values.

const std = @import("std");
const c = @import("contract.zig");
const tree = @import("tree.zig");

pub const MAX_OPERANDS: usize = 64;
const MAX_CHAIN_DEPTH: usize = tree.MAX_CHAIN_DEPTH;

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
    is_const: bool,
    cpp_elem_type: []const u8,
    addr_space: c.AddrSpace,
};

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

fn collectNodeChain(out: *CollectedOperands, node: *const tree.KernelNode, depth: usize) void {
    if (depth >= MAX_CHAIN_DEPTH) @compileError("KernelNode chain depth exceeded MAX_CHAIN_DEPTH");
    if (node.prologue) |pro| collectNodeChain(out, pro, depth + 1);
    appendOperands(out, node.contract.operands);
    if (node.epilogue) |epi| collectNodeChain(out, epi, depth + 1);
}

fn collectRootOperands(out: *CollectedOperands, root: tree.Root) void {
    appendOperands(out, root.contract().operands);
    switch (root) {
        .gemv => |g| {
            if (g.slots.act_prepass) |n| collectNodeChain(out, n, 0);
            if (g.slots.act) |n| collectNodeChain(out, n, 0);
            collectNodeChain(out, g.slots.weight, 0);
            if (g.slots.k_fold) |n| collectNodeChain(out, n, 0);
            if (g.slots.store) |n| collectNodeChain(out, n, 0);
        },
        .map => |m| {
            collectNodeChain(out, m.slots.in, 0);
            collectNodeChain(out, m.slots.store, 0);
        },
        .rope => |r| {
            if (r.slots.epilogue) |n| collectNodeChain(out, n, 0);
        },
    }
}

pub fn collectRootOperandsComptime(comptime root: tree.Root) CollectedOperands {
    comptime {
        @setEvalBranchQuota(20_000);
        var out: CollectedOperands = .{
            .scalars = undefined,
            .scalar_count = 0,
            .buffers = undefined,
            .buffer_count = 0,
        };
        collectRootOperands(&out, root);
        return out;
    }
}

fn zigTypeForScalar(comptime role: c.OperandRole) type {
    return switch (role) {
        .scalar_u32 => u32,
        .scalar_i32 => i32,
        .scalar_f32 => f32,
        .scalar_u64 => u64,
        else => @compileError("non-scalar OperandRole in Params"),
    };
}

pub fn cppTypeForScalar(role: c.OperandRole) []const u8 {
    return switch (role) {
        .scalar_u32 => "qs_u32",
        .scalar_i32 => "qs_i32",
        .scalar_f32 => "float",
        .scalar_u64 => "qs_u64",
        else => unreachable,
    };
}

/// Derive the exact Zig host `extern struct` type from a `Root`'s declared scalar operands.
/// Any 64-bit GPU device address carried in-struct uses `.scalar_u64` (`u64` / `qs_u64`).
pub fn HostParamsType(comptime root: tree.Root) type {
    @setEvalBranchQuota(20_000);
    const collected = comptime collectRootOperandsComptime(root);
    if (collected.scalar_count == 0) {
        return extern struct {
            _reserved: u32,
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
};

/// Compute exact Zig `Params` size/align/field-offsets and backend buffer bindings at comptime.
pub fn deriveRootAbiLayout(comptime root: tree.Root, comptime backend: c.BackendKind) RootAbiLayout {
    comptime {
        @setEvalBranchQuota(20_000);
        const collected = collectRootOperandsComptime(root);
        const P = HostParamsType(root);

        const total_bindings = collected.buffer_count + 1;
        const limit = c.maxBufferBindings(backend);
        if (total_bindings > limit) {
            @compileError(std.fmt.comptimePrint(
                "Root {s} requires {d} buffer bindings (including Params), exceeding {s} limit of {d}",
                .{ root.id(), total_bindings, @tagName(backend), limit },
            ));
        }

        const p_count = if (collected.scalar_count == 0) 1 else collected.scalar_count;
        var fields: [p_count]ParamFieldLayout = undefined;
        if (collected.scalar_count == 0) {
            fields[0] = .{
                .name = "_reserved",
                .role = .scalar_u32,
                .cpp_type = "qs_u32",
                .offset = @offsetOf(P, "_reserved"),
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
            const buf = op.spec.buffer() orelse @compileError("expected BufferOperand");
            bufs[i] = .{
                .index = @intCast(i),
                .name = op.name,
                .is_const = (op.spec.role() == .buffer_ro),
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
        };
    }
}
