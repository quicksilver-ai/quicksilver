// SPDX-License-Identifier: Apache-2.0
//! Single-source comptime host `Params` (`@Struct(.@"extern", ...)`) and backend buffer
//! binding derivation from Zig `NodeContract.operands` (`quickgroup-fusion`, FUS-1).
//!
//! Uses `tree.walk(root, Visitor)` as the single traversal owner (no local recursion or
//! slot switches).

const std = @import("std");
const qs = @import("quicksilver");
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

pub const FnConstBinding = struct {
    index: u16,
    name: []const u8,
    role: c.OperandRole,
    cpp_type: []const u8,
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
    fn_consts: []const FnConstBinding,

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

        const fc_names: []const []const u8 = if (is_collected) &.{} else root_or_collected.fnConstParams();
        if (fc_names.len > c.MAX_FN_CONSTANTS) {
            @compileError(std.fmt.comptimePrint(
                "Root {s} declares {d} fn_const_params, exceeding FnConstants.capacity ({d})",
                .{ label, fc_names.len, c.MAX_FN_CONSTANTS },
            ));
        }
        if (fc_names.len > 0 and collected.scalar_count == 0) {
            @compileError("Root " ++ label ++ " declares fn_const_params without any scalar operands");
        }
        var fcs: [fc_names.len]FnConstBinding = undefined;
        for (fc_names, 0..) |fc_name, fi| {
            for (fc_names[0..fi]) |prev| {
                if (std.mem.eql(u8, prev, fc_name)) {
                    @compileError("Root " ++ label ++ " has duplicate fn_const_params field: " ++ fc_name);
                }
            }
            var found: ?ParamFieldLayout = null;
            for (fields[0..collected.scalar_count]) |pf| {
                if (std.mem.eql(u8, pf.name, fc_name)) {
                    found = pf;
                    break;
                }
            }
            const pf = found orelse @compileError("Root " ++ label ++ " fn_const_params field not in Params: " ++ fc_name);
            if (pf.role != .scalar_u32 and pf.role != .scalar_i32) {
                @compileError("Root " ++ label ++ " fn_const_params only supports scalar_u32/scalar_i32, not " ++ @tagName(pf.role) ++ ": " ++ fc_name);
            }
            fcs[fi] = .{
                .index = @intCast(fi),
                .name = pf.name,
                .role = pf.role,
                .cpp_type = pf.cpp_type,
            };
        }

        const final_fields = fields;
        const final_bufs = bufs;
        const final_fcs = fcs;
        return .{
            .params_size = @sizeOf(P),
            .params_align = @alignOf(P),
            .param_fields = &final_fields,
            .buffers = &final_bufs,
            .params_buffer_index = @intCast(collected.buffer_count),
            .has_scalars = collected.scalar_count > 0,
            .fn_consts = &final_fcs,
        };
    }
}

/// Returns true iff `root` opts `field_name` into Metal `[[function_constant]]` specialization.
pub fn hasFnConst(comptime root: tree.Root, comptime field_name: []const u8) bool {
    return comptime blk: {
        const abi = deriveRootAbiLayout(root, .metal);
        for (abi.fn_consts) |entry| {
            if (std.mem.eql(u8, entry.name, field_name)) break :blk true;
        }
        break :blk false;
    };
}

/// Comptime lookup of the generated `[[function_constant(index)]]` slot for `field_name`.
/// Fails compilation if `root` does not declare `field_name` in `fn_const_params`.
pub fn fnConstSlot(comptime root: tree.Root, comptime field_name: []const u8) u16 {
    return comptime blk: {
        const abi = deriveRootAbiLayout(root, .metal);
        for (abi.fn_consts) |entry| {
            if (std.mem.eql(u8, entry.name, field_name)) break :blk entry.index;
        }
        @compileError("Root '" ++ root.id() ++ "' declares no function-constant parameter named '" ++ field_name ++ "'");
    };
}

/// Comptime-checked helper that populates `fc` at the generated slot index for `field_name`,
/// enforcing an exact `u32`/`i32` type match against the graph's scalar `OperandRole`.
pub fn putFnConst(
    comptime root: tree.Root,
    comptime field_name: []const u8,
    fc: *c.FnConstants,
    value: anytype,
) c.Error!void {
    const binding = comptime blk: {
        const abi = deriveRootAbiLayout(root, .metal);
        for (abi.fn_consts) |entry| {
            if (std.mem.eql(u8, entry.name, field_name)) break :blk entry;
        }
        @compileError("Root '" ++ root.id() ++ "' declares no function-constant parameter named '" ++ field_name ++ "'");
    };
    switch (comptime binding.role) {
        .scalar_u32 => {
            const v: u32 = value;
            return fc.putUint32(binding.index, v);
        },
        .scalar_i32 => {
            const v: i32 = value;
            return fc.putInt32(binding.index, v);
        },
        else => unreachable,
    }
}

/// Comptime lookup of the generated `Params` buffer binding slot index for `root`.
pub fn paramsSlot(comptime root: tree.Root) u32 {
    return comptime blk: {
        const abi = deriveRootAbiLayout(root, .metal);
        if (!abi.hasParamsBinding()) {
            @compileError("Root '" ++ root.id() ++ "' has no scalar Params binding");
        }
        break :blk abi.params_buffer_index;
    };
}

fn paramFieldOffset(comptime abi: RootAbiLayout, comptime field_name: []const u8) usize {
    return comptime blk: {
        for (abi.param_fields) |f| {
            if (std.mem.eql(u8, f.name, field_name)) break :blk f.offset;
        }
        @compileError("Root ABI has no param field named '" ++ field_name ++ "'");
    };
}

/// Host consistency check enforced in all build modes (including ReleaseFast): verifies that
/// every function constant bound in `fc` matches a declared `fn_const_params` slot of `root`,
/// matches its scalar kind (`u32`/`i32`), and equals the corresponding field in `host_params`.
///
/// Refuses with `Error.FnConstParamMismatch` if a token count (e.g. `M`) or any other
/// runtime-varying field was accidentally promoted to a function constant and a request
/// arrives with a different value than the load-time constant.
pub fn verifyFnConstsMatchParams(
    comptime root: tree.Root,
    fc: *const c.FnConstants,
    host_params: HostParamsType(root),
) c.Error!void {
    const entries = fc.slice();
    if (entries.len == 0) return;

    const abi = comptime deriveRootAbiLayout(root, .metal);
    const bytes = std.mem.asBytes(&host_params);
    for (entries) |entry| {
        var matched = false;
        inline for (abi.fn_consts) |binding| {
            if (entry.index == binding.index) {
                matched = true;
                const off = comptime paramFieldOffset(abi, binding.name);
                const param_bits = std.mem.readInt(u32, bytes[off..][0..4], .little);
                switch (comptime binding.role) {
                    .scalar_u32 => {
                        if (entry.kind != .uint32 or entry.value != param_bits) {
                            return c.Error.FnConstParamMismatch;
                        }
                    },
                    .scalar_i32 => {
                        if (entry.kind != .int32 or entry.value != param_bits) {
                            return c.Error.FnConstParamMismatch;
                        }
                    },
                    else => @compileError("fn_const_params only supports scalar_u32 and scalar_i32"),
                }
            }
        }
        if (!matched) return c.Error.FnConstParamMismatch;
    }
}

/// Host bind entry point for a `quickgroup-fusion` pipeline that may carry specialized Metal
/// function constants. Always verifies (in both debug and release builds) that every constant
/// baked into `pso` equals the corresponding field of `host_params` before binding `pso` and
/// writing `host_params` to `paramsSlot(root)`.
pub fn bindSpecialized(
    comptime root: tree.Root,
    enc: *qs.Encoder,
    ticket: anytype,
    pso: qs.Pipeline,
    host_params: *const HostParamsType(root),
) c.Error!void {
    if (pso.has_fn_consts or pso.fn_consts != null) {
        const pfc = pso.fn_consts orelse return c.Error.FnConstParamMismatch;
        try verifyFnConstsMatchParams(root, pfc, host_params.*);
        try enc.bindSpecializedPipeline(ticket, pso, pfc);
    } else {
        try enc.bindPipeline(ticket, pso);
    }
    try enc.setValue(HostParamsType(root), host_params, comptime paramsSlot(root));
}

/// Request-path entry point for specialized `quickgroup-fusion` kernels: looks up a pipeline
/// that MUST already have been compiled at model load (`PipelineCache.requireBundleFc`, never
/// compiles; returns `Error.PipelineNotPrepared` on miss), verifies both `fc` and the pipeline's
/// compiled constants against `host_params` (`Error.FnConstParamMismatch` on any mismatch, in
/// all build modes), binds the pipeline, and sets the `Params` buffer.
pub fn requireAndBindSpecialized(
    comptime root: tree.Root,
    dev: qs.Device,
    cache: *qs.PipelineCache,
    enc: *qs.Encoder,
    ticket: anytype,
    bundle: qs.KernelBundle,
    fc: *const c.FnConstants,
    host_params: *const HostParamsType(root),
) c.Error!qs.Pipeline {
    const pso = try cache.requireBundleFc(dev, bundle, fc);
    try verifyFnConstsMatchParams(root, fc, host_params.*);
    try bindSpecialized(root, enc, ticket, pso, host_params);
    return pso;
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

test "params: fnConstSlot, hasFnConst, and putFnConst resolve named slots and enforce types" {
    const graphs = @import("graphs.zig");
    const base_root = graphs.graph_smoke_map_scaled.single;
    const fc_root = comptime base_root.withFnConstParams(&.{"total_elems"});

    try std.testing.expect(!hasFnConst(base_root, "total_elems"));
    try std.testing.expect(hasFnConst(fc_root, "total_elems"));
    try std.testing.expect(!hasFnConst(fc_root, "scale"));
    try std.testing.expectEqual(@as(u16, 0), fnConstSlot(fc_root, "total_elems"));

    const abi = comptime deriveRootAbiLayout(fc_root, .metal);
    try std.testing.expectEqual(@as(usize, 1), abi.fn_consts.len);
    try std.testing.expectEqualStrings("total_elems", abi.fn_consts[0].name);
    try std.testing.expectEqual(c.OperandRole.scalar_u32, abi.fn_consts[0].role);

    var fc: c.FnConstants = .{};
    try putFnConst(fc_root, "total_elems", &fc, @as(u32, 2048));
    try std.testing.expectEqual(@as(usize, 1), fc.slice().len);
    try std.testing.expectEqual(@as(u16, 0), fc.slice()[0].index);
    try std.testing.expectEqual(@as(u32, 2048), fc.slice()[0].value);
}

test "params: putFnConst refuses duplicate slot and full FnConstants set" {
    const graphs = @import("graphs.zig");
    const fc_root = comptime graphs.graph_smoke_map_scaled.single.withFnConstParams(&.{"total_elems"});

    var dup: c.FnConstants = .{};
    try putFnConst(fc_root, "total_elems", &dup, @as(u32, 512));
    try std.testing.expectError(c.Error.PipelineCompileFailed, putFnConst(fc_root, "total_elems", &dup, @as(u32, 1024)));

    var full: c.FnConstants = .{};
    for (1..c.MAX_FN_CONSTANTS + 1) |i| {
        try full.putUint32(@intCast(i), @intCast(i));
    }
    try std.testing.expectError(c.Error.PipelineCompileFailed, putFnConst(fc_root, "total_elems", &full, @as(u32, 256)));
}

test "params: verifyFnConstsMatchParams refuses mismatched runtime M, wrong kind, and unknown slot" {
    const graphs = @import("graphs.zig");
    // Simulate a graph where a token/element count (total_elems) is promoted to a function constant
    // at load time with M=64.
    const fc_root = comptime graphs.graph_smoke_map_scaled.single.withFnConstParams(&.{"total_elems"});
    const P = HostParamsType(fc_root);

    var fc_m64: c.FnConstants = .{};
    try putFnConst(fc_root, "total_elems", &fc_m64, @as(u32, 64));

    // Matching request M=64 passes (regardless of runtime scale).
    const req_m64: P = .{ .total_elems = 64, .scale = 1.5 };
    try verifyFnConstsMatchParams(fc_root, &fc_m64, req_m64);

    // Request with a different M=128 MUST be refused instead of silently running on M=64.
    const req_m128: P = .{ .total_elems = 128, .scale = 1.5 };
    try std.testing.expectError(c.Error.FnConstParamMismatch, verifyFnConstsMatchParams(fc_root, &fc_m64, req_m128));

    // Unspecialized fallback (FnConstants.none) accepts any runtime M.
    try verifyFnConstsMatchParams(fc_root, &.none, req_m64);
    try verifyFnConstsMatchParams(fc_root, &.none, req_m128);

    // Wrong scalar kind (int32 on a scalar_u32 slot) and undeclared slot index are refused.
    var fc_wrong_kind: c.FnConstants = .{};
    try fc_wrong_kind.putInt32(0, 64);
    try std.testing.expectError(c.Error.FnConstParamMismatch, verifyFnConstsMatchParams(fc_root, &fc_wrong_kind, req_m64));

    var fc_unknown_slot: c.FnConstants = .{};
    try fc_unknown_slot.putUint32(7, 64);
    try std.testing.expectError(c.Error.FnConstParamMismatch, verifyFnConstsMatchParams(fc_root, &fc_unknown_slot, req_m64));
}
