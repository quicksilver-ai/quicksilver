// SPDX-License-Identifier: Apache-2.0
//! GPU check of the bounds guards in the paged KV kernels.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const kv = @import("quickgroup_llm_host").kv;
const llm_ref = @import("qs_test_support").llm_ref;
const test_operands = @import("qs_test_support").test_operands;
const handleMissingDevice = @import("qs_test_support").gpu_common.handleMissingDevice;

/// The value of every cache slot before an append. A skipped entry must leave it in place.
const sentinel: f32 = 7.0;

// `Ledger` never emits invalid slot or page indices, so this check calls the dispatchers directly.
test "gpu: #225 kv kernel bounds guards (negative/OOB slot_mapping skip and negative/OOB physical page skip)" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| {
        return handleMissingDevice(err);
    };
    defer ctx.deinit();
    for ([_]bool{ false, true }) |traditional| try checkRopePagedAppend(&ctx, alloc, traditional);
    try checkPagedAppend(&ctx, alloc);
    try checkPagedAttention(&ctx, alloc);
}

/// `qs_llm_rope_paged_kv_bf16` skips the negative (-1) and the out-of-range (21 of 16) slot (0-ULP exact).
fn checkRopePagedAppend(ctx: *qs.Context, alloc: std.mem.Allocator, traditional: bool) !void {
    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x225A_9001 });
    defer case.deinit();
    const M = 5;
    const HQ = 4;
    const HKV = 2;
    const D = 72;
    const total_slots = 16;
    const row_stride = (HQ + 2 * HKV) * D;
    const pos_vals = [M]i32{ 0, 5, 13, 37, 128 };
    const slot_vals = [M]i32{ 0, -1, 4, 21, 9 };

    var qkv_vals: [M * row_stride]f32 = undefined;
    try test_operands.fillF32Range(&qkv_vals, -1.0, 1.0, 0x225A_9002);
    const empty: [total_slots * HKV * D]f32 = @splat(sentinel);

    const qkv = try case.input("qkv", .bfloat16, &.{ M, row_stride }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &qkv_vals } });
    const pos = try case.input("positions", .int32, &.{M}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &pos_vals } });
    const slots = try case.input("slot_mapping", .int32, &.{M}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &slot_vals } });
    const q_out = try case.output("q_out", .bfloat16, &.{ M, HQ, D }, .{ .layout = .packed_no_contract });
    const kc = try case.inout("k_cache", .bfloat16, &.{ 4, 4, HKV, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &empty } });
    const vc = try case.inout("v_cache", .bfloat16, &.{ 4, 4, HKV, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &empty } });

    const ref_q = try q_out.logical(u16);
    const ref_k = try kc.logical(u16);
    const ref_v = try vc.logical(u16);
    try llm_ref.ropePagedKvAppend(try qkv.logical(u16), null, null, &pos_vals, &slot_vals, ref_q, ref_k, ref_v, M, total_slots, .{
        .hq = HQ,
        .hkv = HKV,
        .head_dim = D,
        .rope_dims = 64,
        .rope_theta = 10000.0,
        .traditional = traditional,
        .pos_scale = 1.0,
        .eps = 1e-6,
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try kv.dispatchRopePagedAppend(ctx.dev, &ctx.pipelines, &enc, qkv.tensor, null, null, pos.tensor, slots.tensor, q_out.tensor, kc.tensor, vc.tensor, .{
        .hq = HQ,
        .hkv = HKV,
        .head_dim = D,
        .rope_dims = 64,
        .rope_theta = 10000.0,
        .traditional = traditional,
        .pos_scale = 1.0,
        .eps = 1e-6,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try q_out.expectEqual(u16, ref_q);
    try kc.expectEqual(u16, ref_k);
    try vc.expectEqual(u16, ref_v);
    try case.finish();
}

/// `qs_llm_paged_kv_append_bf16` skips the negative (-1) and the out-of-range (15 of 12) slot (0-ULP exact).
fn checkPagedAppend(ctx: *qs.Context, alloc: std.mem.Allocator) !void {
    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x225A_9101 });
    defer case.deinit();
    const M = 4;
    const HKV = 2;
    const D = 64;
    const total_slots = 12;
    const tok_stride = HKV * D;
    const slot_vals = [M]i32{ 1, -1, 6, 15 };

    var k_vals: [M * tok_stride]f32 = undefined;
    try test_operands.fillF32Range(&k_vals, -1.0, 1.0, 0x225A_9102);
    var v_vals: [M * tok_stride]f32 = undefined;
    try test_operands.fillF32Range(&v_vals, -1.0, 1.0, 0x225A_9103);
    const empty: [total_slots * tok_stride]f32 = @splat(sentinel);

    const k_in = try case.input("k_in", .bfloat16, &.{ M, HKV, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &k_vals } });
    const v_in = try case.input("v_in", .bfloat16, &.{ M, HKV, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &v_vals } });
    const slots = try case.input("slot_mapping", .int32, &.{M}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &slot_vals } });
    const kc = try case.inout("k_cache", .bfloat16, &.{ 3, 4, HKV, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &empty } });
    const vc = try case.inout("v_cache", .bfloat16, &.{ 3, 4, HKV, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &empty } });

    const k_src = try k_in.logical(u16);
    const v_src = try v_in.logical(u16);
    const ref_k = try kc.logical(u16);
    const ref_v = try vc.logical(u16);
    for (slot_vals, 0..) |slot, ti| {
        if (slot < 0 or slot >= total_slots) continue;
        const off = @as(usize, @intCast(slot)) * tok_stride;
        @memcpy(ref_k[off..][0..tok_stride], k_src[ti * tok_stride ..][0..tok_stride]);
        @memcpy(ref_v[off..][0..tok_stride], v_src[ti * tok_stride ..][0..tok_stride]);
    }

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try kv.dispatchPagedAppend(ctx.dev, &ctx.pipelines, &enc, k_in.tensor, v_in.tensor, slots.tensor, kc.tensor, vc.tensor);
    enc.end();
    _ = try cb.commitAndWait();

    try kc.expectEqual(u16, ref_k);
    try vc.expectEqual(u16, ref_v);
    try case.finish();
}

/// `qs_llm_paged_gqa_attn_bf16` skips the negative (-1) and the out-of-range (99 of 5) physical page.
fn checkPagedAttention(ctx: *qs.Context, alloc: std.mem.Allocator) !void {
    var case = try test_operands.Case.init(ctx, alloc, .{ .seed = 0x225A_9201 });
    defer case.deinit();
    const B = 3;
    const SQ = 2;
    const HQ = 4;
    const HKV = 2;
    const D = 128;
    const page_size = 4;
    const num_pages = 5;
    const max_pages = 3;
    const page_elems = page_size * HKV * D;
    const bt_vals = [B * max_pages]i32{ 4, 1, 3, 0, 2, 1, 2, -1, 99 };
    const sl_vals = [B]i32{ 10, 7, 9 };

    var q_vals: [B * SQ * HQ * D]f32 = undefined;
    try test_operands.fillF32Range(&q_vals, -1.0, 1.0, 0x225A_9202);
    var k_vals: [num_pages * page_elems]f32 = undefined;
    try test_operands.fillF32Range(&k_vals, -1.0, 1.0, 0x225A_9203);
    // Every page has its own mean, so reading a wrong page moves the output far beyond the tolerance.
    var v_vals: [num_pages * page_elems]f32 = undefined;
    for (0..num_pages) |pg| {
        const mean = (@as(f32, @floatFromInt(pg)) - 2.0) * 1.5;
        try test_operands.fillF32Range(v_vals[pg * page_elems ..][0..page_elems], mean - 0.3, mean + 0.3, 0x225A_9204 + @as(u64, pg));
    }

    const q = try case.input("q", .bfloat16, &.{ B, SQ, HQ, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &q_vals } });
    const kc = try case.input("k_cache", .bfloat16, &.{ num_pages, page_size, HKV, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &k_vals } });
    const vc = try case.input("v_cache", .bfloat16, &.{ num_pages, page_size, HKV, D }, .{ .layout = .packed_no_contract, .set = .{ .literal_f32 = &v_vals } });
    const bt = try case.input("block_tables", .int32, &.{ B, max_pages }, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &bt_vals } });
    const sl = try case.input("seq_lens", .int32, &.{B}, .{ .layout = .packed_no_contract, .set = .{ .literal_i32 = &sl_vals } });
    const out = try case.output("out", .bfloat16, &.{ B, SQ, HQ, D }, .{ .layout = .packed_no_contract });

    const ref_out = try out.logical(u16);
    try llm_ref.pagedGqaAttention(try q.logical(u16), try kc.logical(u16), try vc.logical(u16), &bt_vals, &sl_vals, ref_out, B, SQ, HQ, HKV, D, num_pages, max_pages, .{
        .page_size = page_size,
        .scale = 0.08838835,
        .is_causal = true,
        .window_size = 0,
        .softcap = 0.0,
    });

    var cb = try ctx.beginCommandBuffer(true);
    var enc = try cb.beginCompute();
    try kv.dispatchPagedGqaAttention(ctx.dev, &ctx.pipelines, &enc, q.tensor, kc.tensor, vc.tensor, bt.tensor, sl.tensor, out.tensor, .{
        .page_size = page_size,
        .scale = 0.08838835,
        .is_causal = true,
        .window_size = 0,
        .softcap = 0.0,
    });
    enc.end();
    _ = try cb.commitAndWait();

    try out.expectNear(u16, ref_out, 3e-2, 0.0);
    try case.finish();
}
