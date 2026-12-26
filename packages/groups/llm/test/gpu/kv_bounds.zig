// SPDX-License-Identifier: Apache-2.0
//! GPU check of the bounds guards in the paged KV kernels.
//! gpu_tests.zig imports this file.

const std = @import("std");
const qs = @import("quicksilver");
const kv = @import("quickgroup_llm_host").kv;
const llm_ref = @import("qs_test_support").llm_ref;
const handleMissingDevice = @import("qs_test_support").gpu_common.handleMissingDevice;
const types = qs.types;

test "gpu: #225 kv kernel bounds guards (negative/OOB slot_mapping skip and negative/OOB physical page skip)" {
    const alloc = std.testing.allocator;
    var ctx = qs.Context.init(alloc) catch |err| {
        return handleMissingDevice(err);
    };
    defer ctx.deinit();
    try verifyBoundsGuardsOnGpuForTest(&ctx, alloc);
}

/// GPU verification of the Metal kernel defensive bounds guards of `packages/groups/llm/src/kv.zig`:
/// 1. `qs_llm_rope_paged_kv_bf16` skips negative and out-of-range `slot_mapping` entries (0-ULP exact).
/// 2. `qs_llm_paged_kv_append_bf16` skips negative and out-of-range `slot_mapping` entries (0-ULP exact).
/// 3. `qs_llm_paged_gqa_attn_bf16` skips negative and out-of-range physical page IDs without faulting.
/// `Ledger` never emits invalid slot/page indices, so this check calls the dispatchers directly.
fn verifyBoundsGuardsOnGpuForTest(ctx: *qs.Context, alloc: std.mem.Allocator) !void {
    const sentinel = types.f32ToBf16(7.0);

    var prng = std.Random.DefaultPrng.init(0x225A_9001);
    const rng = prng.random();

    // 1. qs_llm_rope_paged_kv_bf16: negative (-1) & OOB (total_slots + 5 = 21) slot_mapping skip (0-ULP).
    {
        const M: usize = 5;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 72;
        const rope_dims: u32 = 64;
        const total_slots: usize = 16;
        const row_stride = (HQ + 2 * HKV) * D;
        const pos_vals = [_]i32{ 0, 5, 13, 37, 128 };
        const slot_vals = [_]i32{ 0, -1, 4, 21, 9 };

        var qkv_buf = try ctx.allocBuffer(M * row_stride * 2);
        defer qkv_buf.deinit();
        var pos_buf = try ctx.allocBuffer(M * 4);
        defer pos_buf.deinit();
        var sm_buf = try ctx.allocBuffer(M * 4);
        defer sm_buf.deinit();
        var q_out_buf = try ctx.allocBuffer(M * HQ * D * 2);
        defer q_out_buf.deinit();
        var kc_buf = try ctx.allocBuffer(total_slots * HKV * D * 2);
        defer kc_buf.deinit();
        var vc_buf = try ctx.allocBuffer(total_slots * HKV * D * 2);
        defer vc_buf.deinit();

        const qkv_h = try alloc.alloc(u16, M * row_stride);
        defer alloc.free(qkv_h);
        for (qkv_h) |*v| v.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        try qkv_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(qkv_h));
        try pos_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&pos_vals));
        try sm_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&slot_vals));

        const init_kv = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(init_kv);
        @memset(init_kv, sentinel);

        const ref_q = try alloc.alloc(u16, M * HQ * D);
        defer alloc.free(ref_q);
        const ref_k = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(ref_k);
        const ref_v = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(ref_v);
        const got_q = try alloc.alloc(u16, M * HQ * D);
        defer alloc.free(got_q);
        const got_k = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(got_k);
        const got_v = try alloc.alloc(u16, total_slots * HKV * D);
        defer alloc.free(got_v);

        const qkv_t = try qkv_buf.asTensor(&.{ @intCast(M), @intCast(row_stride) }, .bfloat16);
        const pos_t = try pos_buf.asTensor(&.{@intCast(M)}, .int32);
        const sm_t = try sm_buf.asTensor(&.{@intCast(M)}, .int32);
        const qo_t = try q_out_buf.asTensor(&.{ @intCast(M), @intCast(HQ), @intCast(D) }, .bfloat16);
        const kc_t = try kc_buf.asTensor(&.{ 4, 4, @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc_t = try vc_buf.asTensor(&.{ 4, 4, @intCast(HKV), @intCast(D) }, .bfloat16);

        for ([_]bool{ false, true }) |traditional| {
            try kc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(init_kv));
            try vc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(init_kv));
            @memcpy(ref_k, init_kv);
            @memcpy(ref_v, init_kv);

            try llm_ref.ropePagedKvAppend(qkv_h, null, null, &pos_vals, &slot_vals, ref_q, ref_k, ref_v, M, total_slots, .{
                .hq = HQ,
                .hkv = HKV,
                .head_dim = D,
                .rope_dims = rope_dims,
                .rope_theta = 10000.0,
                .traditional = traditional,
                .pos_scale = 1.0,
                .eps = 1e-6,
            });

            var cb = try ctx.beginCommandBuffer(true);
            var enc = try cb.beginCompute();
            try kv.dispatchRopePagedAppend(ctx.dev, &ctx.pipelines, &enc, qkv_t, null, null, pos_t, sm_t, qo_t, kc_t, vc_t, .{
                .hq = HQ,
                .hkv = HKV,
                .head_dim = D,
                .rope_dims = rope_dims,
                .rope_theta = 10000.0,
                .traditional = traditional,
                .pos_scale = 1.0,
                .eps = 1e-6,
            });
            enc.end();
            _ = try cb.commitAndWait();

            try q_out_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_q), 0);
            try kc_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_k), 0);
            try vc_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_v), 0);
            try std.testing.expectEqualSlices(u16, ref_q, got_q);
            try std.testing.expectEqualSlices(u16, ref_k, got_k);
            try std.testing.expectEqualSlices(u16, ref_v, got_v);
        }
    }

    // 2. qs_llm_paged_kv_append_bf16: negative (-1) & OOB (total_slots + 3 = 15) slot_mapping skip (0-ULP).
    {
        const M: usize = 4;
        const HKV: usize = 2;
        const D: usize = 64;
        const total_slots: usize = 12;
        const tok_stride = HKV * D;
        const slot_vals = [_]i32{ 1, -1, 6, 15 };

        var k_in_buf = try ctx.allocBuffer(M * tok_stride * 2);
        defer k_in_buf.deinit();
        var v_in_buf = try ctx.allocBuffer(M * tok_stride * 2);
        defer v_in_buf.deinit();
        var sm_buf = try ctx.allocBuffer(M * 4);
        defer sm_buf.deinit();
        var kc_buf = try ctx.allocBuffer(total_slots * tok_stride * 2);
        defer kc_buf.deinit();
        var vc_buf = try ctx.allocBuffer(total_slots * tok_stride * 2);
        defer vc_buf.deinit();

        const k_in_h = try alloc.alloc(u16, M * tok_stride);
        defer alloc.free(k_in_h);
        const v_in_h = try alloc.alloc(u16, M * tok_stride);
        defer alloc.free(v_in_h);
        for (k_in_h, v_in_h) |*k, *v| {
            k.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
            v.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        }
        const ref_k = try alloc.alloc(u16, total_slots * tok_stride);
        defer alloc.free(ref_k);
        const ref_v = try alloc.alloc(u16, total_slots * tok_stride);
        defer alloc.free(ref_v);
        @memset(ref_k, sentinel);
        @memset(ref_v, sentinel);

        try k_in_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(k_in_h));
        try v_in_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(v_in_h));
        try sm_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&slot_vals));
        try kc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(ref_k));
        try vc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(ref_v));

        for (slot_vals, 0..) |sl_i, ti| {
            if (sl_i >= 0 and @as(usize, @intCast(sl_i)) < total_slots) {
                const off = @as(usize, @intCast(sl_i)) * tok_stride;
                @memcpy(ref_k[off .. off + tok_stride], k_in_h[ti * tok_stride .. (ti + 1) * tok_stride]);
                @memcpy(ref_v[off .. off + tok_stride], v_in_h[ti * tok_stride .. (ti + 1) * tok_stride]);
            }
        }

        const k_in_t = try k_in_buf.asTensor(&.{ @intCast(M), @intCast(HKV), @intCast(D) }, .bfloat16);
        const v_in_t = try v_in_buf.asTensor(&.{ @intCast(M), @intCast(HKV), @intCast(D) }, .bfloat16);
        const sm_t = try sm_buf.asTensor(&.{@intCast(M)}, .int32);
        const kc_t = try kc_buf.asTensor(&.{ 3, 4, @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc_t = try vc_buf.asTensor(&.{ 3, 4, @intCast(HKV), @intCast(D) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try kv.dispatchPagedAppend(ctx.dev, &ctx.pipelines, &enc, k_in_t, v_in_t, sm_t, kc_t, vc_t);
        enc.end();
        _ = try cb.commitAndWait();

        const got_k = try alloc.alloc(u16, total_slots * tok_stride);
        defer alloc.free(got_k);
        const got_v = try alloc.alloc(u16, total_slots * tok_stride);
        defer alloc.free(got_v);
        try kc_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_k), 0);
        try vc_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_v), 0);
        try std.testing.expectEqualSlices(u16, ref_k, got_k);
        try std.testing.expectEqualSlices(u16, ref_v, got_v);
    }

    // 3. qs_llm_paged_gqa_attn_bf16: negative (-1) & OOB (99) physical page guard in block_tables (D=128).
    {
        const B: usize = 3;
        const SQ: usize = 2;
        const HQ: usize = 4;
        const HKV: usize = 2;
        const D: usize = 128;
        const page_size: usize = 4;
        const num_pages: usize = 5;
        const max_pages: usize = 3;
        const bt_vals = [_]i32{ 4, 1, 3, 0, 2, 1, 2, -1, 99 };
        const sl_vals = [_]i32{ 10, 7, 9 };

        var q_buf = try ctx.allocBuffer(B * SQ * HQ * D * 2);
        defer q_buf.deinit();
        var kc_buf = try ctx.allocBuffer(num_pages * page_size * HKV * D * 2);
        defer kc_buf.deinit();
        var vc_buf = try ctx.allocBuffer(num_pages * page_size * HKV * D * 2);
        defer vc_buf.deinit();
        var bt_buf = try ctx.allocBuffer(B * max_pages * 4);
        defer bt_buf.deinit();
        var sl_buf = try ctx.allocBuffer(B * 4);
        defer sl_buf.deinit();
        var out_buf = try ctx.allocBuffer(B * SQ * HQ * D * 2);
        defer out_buf.deinit();

        const q_h = try alloc.alloc(u16, B * SQ * HQ * D);
        defer alloc.free(q_h);
        const kc_h = try alloc.alloc(u16, num_pages * page_size * HKV * D);
        defer alloc.free(kc_h);
        const vc_h = try alloc.alloc(u16, num_pages * page_size * HKV * D);
        defer alloc.free(vc_h);
        for (q_h) |*v| v.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        for (kc_h) |*v| v.* = types.f32ToBf16((rng.float(f32) - 0.5) * 2.0);
        const page_elems = page_size * HKV * D;
        for (0..num_pages) |pg| {
            const bias: f32 = (@as(f32, @floatFromInt(pg)) - 2.0) * 1.5;
            for (0..page_elems) |k| {
                vc_h[pg * page_elems + k] = types.f32ToBf16(bias + (rng.float(f32) - 0.5) * 0.6);
            }
        }
        try q_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(q_h));
        try kc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(kc_h));
        try vc_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(vc_h));
        try bt_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&bt_vals));
        try sl_buf.copyFromHost(ctx.queue, 0, std.mem.sliceAsBytes(&sl_vals));

        const ref_out = try alloc.alloc(u16, B * SQ * HQ * D);
        defer alloc.free(ref_out);
        try llm_ref.pagedGqaAttention(q_h, kc_h, vc_h, &bt_vals, &sl_vals, ref_out, B, SQ, HQ, HKV, D, num_pages, max_pages, .{
            .page_size = page_size,
            .scale = 0.08838835,
            .is_causal = true,
            .window_size = 0,
            .softcap = 0.0,
        });

        const q_t = try q_buf.asTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);
        const kc_t = try kc_buf.asTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const vc_t = try vc_buf.asTensor(&.{ @intCast(num_pages), @intCast(page_size), @intCast(HKV), @intCast(D) }, .bfloat16);
        const bt_t = try bt_buf.asTensor(&.{ @intCast(B), @intCast(max_pages) }, .int32);
        const sl_t = try sl_buf.asTensor(&.{@intCast(B)}, .int32);
        const out_t = try out_buf.asTensor(&.{ @intCast(B), @intCast(SQ), @intCast(HQ), @intCast(D) }, .bfloat16);

        var cb = try ctx.beginCommandBuffer(true);
        var enc = try cb.beginCompute();
        try kv.dispatchPagedGqaAttention(ctx.dev, &ctx.pipelines, &enc, q_t, kc_t, vc_t, bt_t, sl_t, out_t, .{
            .page_size = page_size,
            .scale = 0.08838835,
            .is_causal = true,
            .window_size = 0,
            .softcap = 0.0,
        });
        enc.end();
        _ = try cb.commitAndWait();

        const got_out = try alloc.alloc(u16, B * SQ * HQ * D);
        defer alloc.free(got_out);
        try out_buf.copyToHost(ctx.queue, std.mem.sliceAsBytes(got_out), 0);

        for (ref_out, got_out) |want, got| {
            const wf = types.bf16ToF32(want);
            const gf = types.bf16ToF32(got);
            try std.testing.expect(std.math.isFinite(gf));
            try std.testing.expect(@abs(gf - wf) <= 3e-2);
        }
    }
}
