// SPDX-License-Identifier: Apache-2.0
//! Headless unit tests for `packages/quickweights`:
//! - Comptime-typed `TypedTensor` zero-overhead layout separation, `wrap`, `alloc`, and `viewAs`
//! - Declarative `WeightSpec` SafeTensors header validation, axis transforms, `+1` delta norms,
//!   scaling, and `F16`/`F32`/`BF16` coercion via `quickformats`'s single-owner codecs
//! - Single-owner `BufferPlan` exact sizing, dry-run verification, typed allocation, and error paths

const std = @import("std");
const qs = @import("quicksilver");
const qf = @import("quickformats");
const qw = @import("quickweights");

/// Headless CPU test arena mirroring `qs.Arena`'s exact `ARENA_ALIGN` / `MIN_METAL_BUFFER_LEN`
/// bump-allocation rules so `BufferPlan.allocAll` and `dryRunVerify` run without a GPU.
const MockArena = struct {
    cap: usize,
    offset: usize = 0,
    high_water: usize = 0,
    backing: []u8,

    fn init(buf: []u8) MockArena {
        return .{ .cap = buf.len, .backing = buf };
    }

    pub fn capacity(self: MockArena) usize {
        return self.cap;
    }

    pub fn reset(self: *MockArena) qs.Error!void {
        self.offset = 0;
    }

    pub fn allocTensor(self: *MockArena, dims: []const i32, dtype: qs.DType) qs.Error!qs.Tensor {
        const t = try qs.Tensor.initContiguous(null, 0, null, dims, dtype);
        const start = qs.types.alignUpChecked(self.offset, qs.arena.ARENA_ALIGN) orelse return qs.Error.ArenaOutOfMemory;
        const size = @max(t.nbytes(), qs.types.MIN_METAL_BUFFER_LEN);
        const end = std.math.add(usize, start, size) catch return qs.Error.ArenaOutOfMemory;
        if (end > self.cap) return qs.Error.ArenaOutOfMemory;
        self.offset = end;
        if (end > self.high_water) self.high_water = end;
        return t.withHost(self.backing.ptr + start);
    }
};

fn buildSafetensorsHeaderBlob(allocator: std.mem.Allocator, json_body: []const u8, payload_len: usize) ![]u8 {
    var out = try allocator.alloc(u8, 8 + json_body.len + payload_len);
    std.mem.writeInt(u64, out[0..8], @intCast(json_body.len), .little);
    @memcpy(out[8 .. 8 + json_body.len], json_body);
    @memset(out[8 + json_body.len ..], 0);
    return out;
}

test "quickweights: distinct axis/norm tags produce zero-overhead distinct Zig types" {
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(qw.GdnStateDvDk));
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(qw.GdnStateDkDv));
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(qw.WeightNK));
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(qw.WeightKN));
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(qw.NormVecPlain));
    try std.testing.expectEqual(@sizeOf(qs.Tensor), @sizeOf(qw.NormVecDelta));

    try std.testing.expect(qw.GdnStateDvDk != qw.GdnStateDkDv);
    try std.testing.expect(qw.WeightNK != qw.WeightKN);
    try std.testing.expect(qw.NormVecPlain != qw.NormVecDelta);
    try std.testing.expect(comptime qw.TensorLayout.eql(qw.WeightNK.layout, qw.WeightNK.layout));
    try std.testing.expect(!(comptime qw.TensorLayout.eql(qw.WeightNK.layout, qw.WeightKN.layout)));
    try std.testing.expect(!(comptime qw.TensorLayout.eql(qw.NormVecPlain.layout, qw.NormVecDelta.layout)));
}

test "quickweights: TypedTensor.wrap, alloc, and viewAs enforce dtype, rank, dims, and byte bounds" {
    var backing: [8192]u8 = @splat(0);
    var arena = MockArena.init(&backing);

    const w = try qw.WeightNK.alloc(&arena, .{ 4, 8 });
    try std.testing.expectEqual(@as(u8, 2), w.raw.ndim);
    try std.testing.expectEqual(qs.DType.bfloat16, w.raw.dtype);
    try std.testing.expectEqual(@as(usize, 64), w.raw.nbytes());

    // Exact wrap succeeds; dtype/rank/shape mismatches fail closed.
    const wrapped = try qw.WeightNK.wrap(w.raw, .{ 4, 8 });
    try std.testing.expectEqual(w.raw.nbytes(), wrapped.raw.nbytes());
    try std.testing.expectError(qw.Error.ShapeMismatch, qw.WeightNK.wrap(w.raw, .{ 8, 4 }));
    try std.testing.expectError(qw.Error.InvalidShape, qw.WeightNK.wrap(w.raw, .{ 0, 8 }));
    try std.testing.expectError(qw.Error.RankMismatch, qw.NormVecPlain.wrap(w.raw, null));
    try std.testing.expectError(qw.Error.DTypeMismatch, qw.TypedTensor(.{ .axes = &.{ .out, .in }, .dtype = .float32 }).wrap(w.raw, null));
    try std.testing.expectError(qw.Error.InvalidShape, qw.WeightNK.alloc(&arena, .{ -1, 8 }));

    // viewAs within byte footprint succeeds and preserves host backing; oversized view fails closed.
    const FlatLayout = qw.TensorLayout{ .axes = &.{.raw}, .dtype = .uint8 };
    const flat = try w.viewAs(FlatLayout, .{64});
    try std.testing.expectEqual(w.raw.hostPtr(), flat.raw.hostPtr());
    try std.testing.expectError(qw.Error.ShapeMismatch, w.viewAs(FlatLayout, .{65}));
    try std.testing.expectError(qw.Error.InvalidShape, w.viewAs(FlatLayout, .{0}));
}

test "quickweights: WeightSpec materializes identity, 2D transpose, 3D MoE scale transpose, delta norm, and scaling" {
    const id_spec: qw.WeightSpec = .{
        .key_suffix = "norm.weight",
        .disk_axes = &.{.hd},
        .target = qw.NormVecPlain.layout,
        .scale_factor = 0.5,
    };
    const id_src = [_]f32{ 2.0, -4.0, 6.0 };
    var id_dst: [3]f32 = undefined;
    const id_dims = try qw.materializeHostF32(id_spec, .{3}, &id_src, &id_dst);
    try std.testing.expectEqual([1]usize{3}, id_dims);
    try std.testing.expectEqualSlices(f32, &.{ 1.0, -2.0, 3.0 }, &id_dst);

    const ab_t_spec: qw.WeightSpec = .{
        .key_suffix = "linear_attn.in_proj_ab",
        .disk_axes = &.{ .out, .in },
        .target = qw.WeightKN.layout,
    };
    const ab_src = [_]f32{ 1, 2, 3, 4, 5, 6 }; // [2, 3]
    var ab_dst: [6]f32 = undefined;
    const ab_dims = try qw.materializeHostF32(ab_t_spec, .{ 2, 3 }, &ab_src, &ab_dst);
    try std.testing.expectEqual([2]usize{ 3, 2 }, ab_dims);
    try std.testing.expectEqualSlices(f32, &.{ 1, 4, 2, 5, 3, 6 }, &ab_dst);

    const moe_scale_spec: qw.WeightSpec = .{
        .key_suffix = "mlp.experts.gate_up_proj.scales",
        .disk_axes = &.{ .e, .out, .k_blocks },
        .target = qw.MoeScalesEbn.layout,
    };
    const ms_src = [_]f32{ 1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60 }; // [2, 3, 2]
    var ms_dst: [12]f32 = undefined;
    const ms_dims = try qw.materializeHostF32(moe_scale_spec, .{ 2, 3, 2 }, &ms_src, &ms_dst);
    try std.testing.expectEqual([3]usize{ 2, 2, 3 }, ms_dims);
    try std.testing.expectEqualSlices(f32, &.{ 1, 3, 5, 2, 4, 6, 10, 30, 50, 20, 40, 60 }, &ms_dst);

    const delta_norm_spec: qw.WeightSpec = .{
        .key_suffix = "attn_hyper_connection.hc_norm.weight",
        .disk_axes = &.{.hd},
        .target = qw.NormVecDelta.layout,
        .scale_factor = 0.25,
    };
    const dn_src = [_]f32{ 0.0, 1.0, -0.5, 3.0 };
    var dn_dst: [4]f32 = undefined;
    _ = try qw.materializeHostF32(delta_norm_spec, .{4}, &dn_src, &dn_dst);
    try std.testing.expectEqualSlices(f32, &.{ 0.25, 0.5, 0.125, 1.0 }, &dn_dst);

    // Shape / zero-dim mismatches fail closed.
    try std.testing.expectError(qw.Error.ShapeMismatch, qw.materializeHostF32(ab_t_spec, .{ 2, 3 }, ab_src[0..5], &ab_dst));
    try std.testing.expectError(qw.Error.InvalidShape, qw.materializeHostF32(ab_t_spec, .{ 0, 3 }, &.{}, &.{}));
}

test "quickweights: SafeTensors header validation and raw-byte materialization (f16->bf16, f32->bf16 delta, bf16->f32 3D)" {
    const a = std.testing.allocator;
    const json =
        \\{
        \\  "w_f16": {"dtype": "F16", "shape": [2, 3], "data_offsets": [0, 12]},
        \\  "norm_f32": {"dtype": "F32", "shape": [4], "data_offsets": [12, 28]},
        \\  "scales_bf16": {"dtype": "BF16", "shape": [2, 3, 2], "data_offsets": [28, 52]},
        \\  "bad_int": {"dtype": "I32", "shape": [2, 3], "data_offsets": [52, 76]}
        \\}
    ;
    const blob = try buildSafetensorsHeaderBlob(a, json, 76);
    defer a.free(blob);
    var hdr = try qf.parseHeader(a, blob);
    defer hdr.deinit();

    // 1. F16 [2, 3] -> BF16 [3, 2] transpose + coercion.
    const w_spec: qw.WeightSpec = .{
        .key_suffix = "w_f16",
        .disk_axes = &.{ .out, .in },
        .target = qw.WeightKN.layout,
    };
    const w_dims = try qw.validateSafetensorsHeader(w_spec, hdr.getTensor("w_f16").?, .{ 2, 3 });
    try std.testing.expectEqual([2]usize{ 2, 3 }, w_dims);
    var w_src_bytes: [12]u8 = undefined;
    for ([_]f32{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 }, 0..) |v, i| {
        std.mem.writeInt(u16, w_src_bytes[i * 2 ..][0..2], qf.f32ToF16Bits(v), .little);
    }
    var w_dst_bytes: [12]u8 = undefined;
    const out_w_dims = try qw.materializeFromSafetensorsBytes(w_spec, .float16, w_dims, &w_src_bytes, &w_dst_bytes);
    try std.testing.expectEqual([2]usize{ 3, 2 }, out_w_dims);
    const want_w = [_]f32{ 1.0, 4.0, 2.0, 5.0, 3.0, 6.0 };
    for (want_w, 0..) |want, i| {
        const got_bits = std.mem.readInt(u16, w_dst_bytes[i * 2 ..][0..2], .little);
        try std.testing.expectEqual(want, qf.bf16ToF32(got_bits));
    }

    // 2. F32 [4] -> BF16 [4] with +1 delta norm and 1/4 pre-scaling.
    const dn_spec: qw.WeightSpec = .{
        .key_suffix = "norm_f32",
        .disk_axes = &.{.hd},
        .target = qw.NormVecDelta.layout,
        .scale_factor = 0.25,
    };
    const dn_dims = try qw.validateSafetensorsHeader(dn_spec, hdr.getTensor("norm_f32").?, .{4});
    var dn_src_bytes: [16]u8 = undefined;
    for ([_]f32{ 0.0, 1.0, -0.5, 3.0 }, 0..) |v, i| {
        std.mem.writeInt(u32, dn_src_bytes[i * 4 ..][0..4], @bitCast(v), .little);
    }
    var dn_dst_bytes: [8]u8 = undefined;
    _ = try qw.materializeFromSafetensorsBytes(dn_spec, .float32, dn_dims, &dn_src_bytes, &dn_dst_bytes);
    for ([_]f32{ 0.25, 0.5, 0.125, 1.0 }, 0..) |want, i| {
        const got_bits = std.mem.readInt(u16, dn_dst_bytes[i * 2 ..][0..2], .little);
        try std.testing.expectEqual(want, qf.bf16ToF32(got_bits));
    }

    // 3. BF16 [2, 3, 2] -> F32 [2, 2, 3] 3D transpose.
    const sc_spec: qw.WeightSpec = .{
        .key_suffix = "scales_bf16",
        .disk_axes = &.{ .e, .out, .k_blocks },
        .target = qw.MoeScalesEbn.layout,
    };
    const sc_dims = try qw.validateSafetensorsHeader(sc_spec, hdr.getTensor("scales_bf16").?, .{ 2, 3, 2 });
    var sc_src_bytes: [24]u8 = undefined;
    for ([_]f32{ 1, 2, 3, 4, 5, 6, 10, 20, 30, 40, 50, 60 }, 0..) |v, i| {
        std.mem.writeInt(u16, sc_src_bytes[i * 2 ..][0..2], qf.f32ToBf16(v), .little);
    }
    var sc_dst_bytes: [48]u8 = undefined;
    const out_sc_dims = try qw.materializeFromSafetensorsBytes(sc_spec, .bfloat16, sc_dims, &sc_src_bytes, &sc_dst_bytes);
    try std.testing.expectEqual([3]usize{ 2, 2, 3 }, out_sc_dims);
    for ([_]f32{ 1, 3, 5, 2, 4, 6, 10, 30, 50, 20, 40, 60 }, 0..) |want, i| {
        const got_f32: f32 = @bitCast(std.mem.readInt(u32, sc_dst_bytes[i * 4 ..][0..4], .little));
        try std.testing.expectEqual(want, got_f32);
    }

    // 4. Negative header / byte-length / dtype / shape checks fail closed.
    try std.testing.expectError(qw.Error.ShapeMismatch, qw.validateSafetensorsHeader(w_spec, hdr.getTensor("w_f16").?, .{ 3, 2 }));
    try std.testing.expectError(qw.Error.RankMismatch, qw.validateSafetensorsHeader(dn_spec, hdr.getTensor("w_f16").?, null));
    const bad_len_hdr: qf.TensorHeader = .{
        .name = "bad_len",
        .dtype = .float16,
        .shape = &.{ 2, 3 },
        .data_start = 0,
        .data_end = 8,
    };
    try std.testing.expectError(qw.Error.ByteLengthMismatch, qw.validateSafetensorsHeader(w_spec, bad_len_hdr, null));
    try std.testing.expectError(qw.Error.UnsupportedWeightDType, qw.validateSafetensorsHeader(w_spec, hdr.getTensor("bad_int").?, null));
    try std.testing.expectError(qw.Error.ByteLengthMismatch, qw.materializeFromSafetensorsBytes(w_spec, .float16, w_dims, w_src_bytes[0..10], &w_dst_bytes));
    try std.testing.expectError(qw.Error.UnsupportedWeightDType, qw.materializeFromSafetensorsBytes(w_spec, .int32, w_dims, &w_src_bytes, &w_dst_bytes));
}

test "quickweights: bit-exact same-dtype identity and transpose preserve -0, inf, subnormal, and NaN payloads" {
    // 6-element [2, 3] fixtures covering: -0.0, +inf, -inf, non-default NaN payload, subnormal, normal.
    const bf16_in = [_]u16{ 0x8000, 0x7F80, 0xFF80, 0x7FC3, 0x0001, 0x3F80 };
    const bf16_t2 = [_]u16{ 0x8000, 0x7FC3, 0x7F80, 0x0001, 0xFF80, 0x3F80 };
    const f16_in = [_]u16{ 0x8000, 0x7C00, 0xFC00, 0x7E25, 0x0001, 0x3C00 };
    const f16_t2 = [_]u16{ 0x8000, 0x7E25, 0x7C00, 0x0001, 0xFC00, 0x3C00 };
    const f32_in_bits = [_]u32{ 0x8000_0000, 0x7F80_0000, 0xFF80_0000, 0x7FC0_1234, 0x0000_0001, 0x3F80_0000 };
    const f32_t2_bits = [_]u32{ 0x8000_0000, 0x7FC0_1234, 0x7F80_0000, 0x0000_0001, 0xFF80_0000, 0x3F80_0000 };

    const bf16_id_spec: qw.WeightSpec = .{
        .key_suffix = "bf16_id",
        .disk_axes = &.{ .out, .in },
        .target = qw.WeightNK.layout,
    };
    const bf16_t2_spec: qw.WeightSpec = .{
        .key_suffix = "bf16_t2",
        .disk_axes = &.{ .out, .in },
        .target = qw.WeightKN.layout,
    };
    const f16_id_spec: qw.WeightSpec = .{
        .key_suffix = "f16_id",
        .disk_axes = &.{ .out, .in },
        .target = .{ .axes = &.{ .out, .in }, .dtype = .float16 },
    };
    const f16_t2_spec: qw.WeightSpec = .{
        .key_suffix = "f16_t2",
        .disk_axes = &.{ .out, .in },
        .target = .{ .axes = &.{ .in, .out }, .dtype = .float16 },
    };
    const f32_id_spec: qw.WeightSpec = .{
        .key_suffix = "f32_id",
        .disk_axes = &.{ .out, .in },
        .target = .{ .axes = &.{ .out, .in }, .dtype = .float32 },
    };
    const f32_t2_spec: qw.WeightSpec = .{
        .key_suffix = "f32_t2",
        .disk_axes = &.{ .out, .in },
        .target = .{ .axes = &.{ .in, .out }, .dtype = .float32 },
    };
    const f32_t3_spec: qw.WeightSpec = .{
        .key_suffix = "f32_t3",
        .disk_axes = &.{ .e, .out, .k_blocks },
        .target = qw.MoeScalesEbn.layout,
    };

    var bf16_src: [12]u8 = undefined;
    var bf16_want_t2: [12]u8 = undefined;
    var f16_src: [12]u8 = undefined;
    var f16_want_t2: [12]u8 = undefined;
    var f32_src_bytes: [24]u8 = undefined;
    var f32_want_t2_bytes: [24]u8 = undefined;
    var f32_src: [6]f32 = undefined;
    var f32_want_t2: [6]f32 = undefined;
    for (0..6) |i| {
        std.mem.writeInt(u16, bf16_src[i * 2 ..][0..2], bf16_in[i], .little);
        std.mem.writeInt(u16, bf16_want_t2[i * 2 ..][0..2], bf16_t2[i], .little);
        std.mem.writeInt(u16, f16_src[i * 2 ..][0..2], f16_in[i], .little);
        std.mem.writeInt(u16, f16_want_t2[i * 2 ..][0..2], f16_t2[i], .little);
        std.mem.writeInt(u32, f32_src_bytes[i * 4 ..][0..4], f32_in_bits[i], .little);
        std.mem.writeInt(u32, f32_want_t2_bytes[i * 4 ..][0..4], f32_t2_bits[i], .little);
        f32_src[i] = @bitCast(f32_in_bits[i]);
        f32_want_t2[i] = @bitCast(f32_t2_bits[i]);
    }

    var dst12: [12]u8 = undefined;
    _ = try qw.materializeFromSafetensorsBytes(bf16_id_spec, .bfloat16, .{ 2, 3 }, &bf16_src, &dst12);
    try std.testing.expectEqualSlices(u8, &bf16_src, &dst12);
    _ = try qw.materializeFromSafetensorsBytes(bf16_t2_spec, .bfloat16, .{ 2, 3 }, &bf16_src, &dst12);
    try std.testing.expectEqualSlices(u8, &bf16_want_t2, &dst12);

    _ = try qw.materializeFromSafetensorsBytes(f16_id_spec, .float16, .{ 2, 3 }, &f16_src, &dst12);
    try std.testing.expectEqualSlices(u8, &f16_src, &dst12);
    _ = try qw.materializeFromSafetensorsBytes(f16_t2_spec, .float16, .{ 2, 3 }, &f16_src, &dst12);
    try std.testing.expectEqualSlices(u8, &f16_want_t2, &dst12);

    var dst24: [24]u8 = undefined;
    _ = try qw.materializeFromSafetensorsBytes(f32_id_spec, .float32, .{ 2, 3 }, &f32_src_bytes, &dst24);
    try std.testing.expectEqualSlices(u8, &f32_src_bytes, &dst24);
    _ = try qw.materializeFromSafetensorsBytes(f32_t3_spec, .float32, .{ 1, 2, 3 }, &f32_src_bytes, &dst24);
    try std.testing.expectEqualSlices(u8, &f32_want_t2_bytes, &dst24);

    var f32_dst: [6]f32 = undefined;
    _ = try qw.materializeHostF32(f32_id_spec, .{ 2, 3 }, &f32_src, &f32_dst);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&f32_src), std.mem.sliceAsBytes(&f32_dst));
    _ = try qw.materializeHostF32(f32_t2_spec, .{ 2, 3 }, &f32_src, &f32_dst);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&f32_want_t2), std.mem.sliceAsBytes(&f32_dst));
    _ = try qw.materializeHostF32(f32_t3_spec, .{ 1, 2, 3 }, &f32_src, &f32_dst);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&f32_want_t2), std.mem.sliceAsBytes(&f32_dst));
}

test "quickweights: BufferPlan exactBytes, allocAll, typedSlot, and dryRunVerify stay in lockstep" {
    var plan: qw.BufferPlan(4) = .{};
    const i_tiny = try plan.add("tiny_scalar", &.{1}, .float32, true); // 4B -> clamped to MIN_METAL_BUFFER_LEN (16B)
    const i_wt = try plan.addTyped(qw.WeightKN, "proj_kn", .{ 16, 8 }, true); // 256B
    const i_off = try plan.add("disabled_slot", &.{ 1, 16, 64 }, .int8, false);
    const i_norm = try plan.addTyped(qw.NormVecDelta, "delta_norm", .{32}, true); // 64B
    try std.testing.expectEqual(@as(usize, 0), i_tiny);
    try std.testing.expectEqual(@as(usize, 1), i_wt);
    try std.testing.expectEqual(@as(usize, 2), i_off);
    try std.testing.expectEqual(@as(usize, 3), i_norm);
    try std.testing.expectEqual(@as(u64, 0), try plan.slots[i_off].elemBytes());

    // Overflowing max_slots and invalid shapes/alignments fail closed.
    try std.testing.expectError(qw.Error.BufferPlanOverflow, plan.add("extra", &.{4}, .float32, true));
    var bad_plan: qw.BufferPlan(2) = .{};
    try std.testing.expectError(qw.Error.InvalidShape, bad_plan.add("zero_dim", &.{ 4, 0 }, .float32, true));
    try std.testing.expectError(qw.Error.InvalidShape, bad_plan.add("empty_dims", &.{}, .float32, true));
    try std.testing.expectError(qw.Error.InvalidAlignment, plan.exactBytes(0));
    try std.testing.expectError(qw.Error.InvalidAlignment, plan.exactBytes(300));

    // exactBytes(ARENA_ALIGN) must match actual bump-allocation upper bound!
    const exact_256 = try plan.exactBytes(qs.arena.ARENA_ALIGN);
    const expected_256: u64 = 256 + 256 + 256; // tiny (16->256), wt (256->256), norm (64->256)
    try std.testing.expectEqual(expected_256, exact_256);

    const exact_4096 = try plan.exactBytes(4096);
    try std.testing.expectEqual(@as(u64, 4096 * 3), exact_4096);

    // Undersized arena fails closed in dryRunVerify.
    var small_buf: [512]u8 = @splat(0);
    var small_arena = MockArena.init(&small_buf);
    try std.testing.expectError(qs.Error.ArenaOutOfMemory, plan.dryRunVerify(&small_arena));

    // Exact-sized arena passes dryRunVerify and allocAll with zero drift!
    var ok_buf: [expected_256]u8 = @splat(0);
    var arena = MockArena.init(&ok_buf);
    const dry_used = try plan.dryRunVerify(&arena);
    try std.testing.expect(dry_used <= exact_256);
    try std.testing.expectEqual(@as(usize, 0), arena.offset);

    var out_slots: [4]?qs.Tensor = @splat(null);
    const alloc_used = try plan.allocAll(&arena, &out_slots);
    try std.testing.expectEqual(dry_used, alloc_used);
    try std.testing.expect(out_slots[i_off] == null);
    try std.testing.expectError(qw.Error.SlotDisabled, plan.typedSlot(qw.WeightKN, &out_slots, i_off));

    const typed_wt = try plan.typedSlot(qw.WeightKN, &out_slots, i_wt);
    try std.testing.expectEqual(@as(i32, 16), typed_wt.raw.shape[0]);
    try std.testing.expectEqual(@as(i32, 8), typed_wt.raw.shape[1]);
    try std.testing.expectError(qw.Error.DTypeMismatch, plan.typedSlot(qw.GdnStateDvDk, &out_slots, i_wt));
    try std.testing.expectError(qw.Error.BufferPlanOverflow, plan.allocAll(&arena, out_slots[0..2]));
}

test "quickweights: real qs.Arena signature compatibility (comptime)" {
    const check = struct {
        fn verify(real_arena: *qs.Arena, plan: *const qw.BufferPlan(4), slots: []?qs.Tensor) qw.Error!void {
            _ = try qw.WeightKN.alloc(real_arena, .{ 4, 8 });
            _ = try plan.dryRunVerify(real_arena);
            _ = try plan.allocAll(real_arena, slots);
        }
    }.verify;
    _ = &check;
}

test "weights: SafetensorsFile.parseBuffer valid BF16/F32 and malformed bounds rejection" {
    const hdr =
        \\{"__metadata__":{"format":"pt"},"w":{"dtype":"BF16","shape":[2,2],"data_offsets":[0,8]},"b":{"dtype":"F32","shape":[2],"data_offsets":[8,16]}}
    ;
    var raw: [512]u8 align(std.heap.page_size_min) = @splat(0);
    std.mem.writeInt(u64, raw[0..8], hdr.len, .little);
    @memcpy(raw[8 .. 8 + hdr.len], hdr);
    const base = 8 + hdr.len;
    // Write recognizable bytes in w (8 bytes) and b (8 bytes).
    raw[base + 0] = 0x80;
    raw[base + 1] = 0x3F;
    raw[base + 8] = 0x00;
    raw[base + 11] = 0x40;

    var sf = try qw.weights.SafetensorsFile.parseBuffer(std.testing.allocator, raw[0 .. base + 16], false);
    defer sf.deinit();
    try std.testing.expectEqual(@as(usize, 2), sf.tensorCount());

    const w_meta = sf.getMeta("w").?;
    try std.testing.expectEqual(qs.DType.bfloat16, w_meta.dtype);
    try std.testing.expectEqual(@as(u8, 2), w_meta.ndim);
    try std.testing.expectEqual(@as(i32, 2), w_meta.shape[0]);
    try std.testing.expectEqual(@as(i32, 2), w_meta.shape[1]);
    const w_bytes = sf.getBytes("w").?;
    try std.testing.expectEqual(@as(usize, 8), w_bytes.len);
    try std.testing.expectEqual(@as(u8, 0x80), w_bytes[0]);
    try std.testing.expectEqual(@as(u8, 0x3F), w_bytes[1]);

    // Truncated payload must be rejected with InvalidShape.
    try std.testing.expectError(
        qs.Error.InvalidShape,
        qw.weights.SafetensorsFile.parseBuffer(std.testing.allocator, raw[0 .. base + 12], false),
    );

    // Mismatched byte span vs shape*dtype must be rejected.
    const bad_hdr = "{\"w\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    std.mem.writeInt(u64, raw[0..8], bad_hdr.len, .little);
    @memcpy(raw[8 .. 8 + bad_hdr.len], bad_hdr);
    try std.testing.expectError(
        qs.Error.InvalidShape,
        qw.weights.SafetensorsFile.parseBuffer(std.testing.allocator, raw[0 .. 8 + bad_hdr.len + 8], false),
    );

    // `__metadata__` string entries are retained and exposed.
    try std.testing.expectEqualStrings("pt", sf.getMetadata("format").?);
    try std.testing.expect(sf.getMetadata("missing") == null);
}

test "weights: Safetensors __metadata__ validation and F8_E4M3/F8_E5M2/F64 dtypes" {
    const alloc = std.testing.allocator;
    const hdr =
        \\{"__metadata__":{"format":"pt","quant":"hint8"},"a":{"dtype":"F8_E4M3","shape":[2],"data_offsets":[0,2]},"b":{"dtype":"F8_E5M2","shape":[1,2],"data_offsets":[2,4]},"c":{"dtype":"F64","shape":[1],"data_offsets":[4,12]}}
    ;
    const buf = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + hdr.len + 12);
    defer alloc.free(buf);
    std.mem.writeInt(u64, buf[0..8], hdr.len, .little);
    @memcpy(buf[8 .. 8 + hdr.len], hdr);
    @memset(buf[8 + hdr.len ..], 0);

    var sf = try qw.weights.SafetensorsFile.parseBuffer(alloc, buf, false);
    defer sf.deinit();
    try std.testing.expectEqual(@as(usize, 3), sf.tensorCount());
    try std.testing.expectEqualStrings("pt", sf.getMetadata("format").?);
    try std.testing.expectEqualStrings("hint8", sf.getMetadata("quant").?);

    // FP8 and F64 have no exact qs.DType: `dtype` is null so consumers never
    // silently treat them as uint8/uint64; `raw_dtype` is the truth.
    const a = sf.getMeta("a").?;
    try std.testing.expect(a.dtype == null);
    try std.testing.expectEqual(qw.weights.DTypeTag.f8_e4m3, a.raw_dtype);
    try std.testing.expect(a.raw_dtype.isFp8());
    try std.testing.expect(qw.weights.dtypeTagToDType(a.raw_dtype) == null);
    try std.testing.expectEqual(@as(usize, 1), a.raw_dtype.byteSize());
    try std.testing.expectEqual(@as(usize, 2), sf.getBytes("a").?.len);

    const b = sf.getMeta("b").?;
    try std.testing.expect(b.dtype == null);
    try std.testing.expectEqual(qw.weights.DTypeTag.f8_e5m2, b.raw_dtype);
    try std.testing.expect(qw.weights.dtypeTagToDType(b.raw_dtype) == null);
    try std.testing.expectEqual(@as(usize, 2), sf.getBytes("b").?.len);

    const c = sf.getMeta("c").?;
    try std.testing.expect(c.dtype == null);
    try std.testing.expectEqual(qw.weights.DTypeTag.float64, c.raw_dtype);
    try std.testing.expect(qw.weights.dtypeTagToDType(c.raw_dtype) == null);
    try std.testing.expectEqual(@as(usize, 8), sf.getBytes("c").?.len);

    // F8 payload length must match one byte per element (not 4 like F32).
    const bad_f8 = "{\"w\":{\"dtype\":\"F8_E4M3\",\"shape\":[2],\"data_offsets\":[0,4]}}";
    const buf2 = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + bad_f8.len + 8);
    defer alloc.free(buf2);
    std.mem.writeInt(u64, buf2[0..8], bad_f8.len, .little);
    @memcpy(buf2[8 .. 8 + bad_f8.len], bad_f8);
    @memset(buf2[8 + bad_f8.len ..], 0);
    try std.testing.expectError(qs.Error.InvalidShape, qw.weights.SafetensorsFile.parseBuffer(alloc, buf2, false));

    // Non-object `__metadata__` and non-string metadata values are rejected.
    const bad_meta_1 = "{\"__metadata__\":[\"x\"],\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    const bad_meta_2 = "{\"__metadata__\":{\"k\":1},\"w\":{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}}";
    for ([_][]const u8{ bad_meta_1, bad_meta_2 }) |text| {
        const b3 = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 8 + text.len + 1);
        defer alloc.free(b3);
        std.mem.writeInt(u64, b3[0..8], text.len, .little);
        @memcpy(b3[8 .. 8 + text.len], text);
        b3[8 + text.len] = 0;
        try std.testing.expectError(qs.Error.InvalidShape, qw.weights.SafetensorsFile.parseBuffer(alloc, b3, false));
    }
}
