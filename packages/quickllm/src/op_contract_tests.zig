// SPDX-License-Identifier: Apache-2.0
//! Headless contract tests of `quickllm` (preflight limits, KV pool and paged KV dispatch) using a counting mock backend.
//! Only the build of the repository runs this file: `qs_test_support` is not a part of the package.

const std = @import("std");
const qs = @import("quicksilver");
const quickllm = @import("quickllm");
const quickcache = @import("quickcache");
const llm_host = @import("quickgroup_llm_host");

const Error = qs.Error;
const Tensor = qs.Tensor;
const DType = qs.DType;
const hal = qs.backend;

const counting_mock = @import("qs_test_support").counting_mock;
const CountingMock = counting_mock.CountingMock;
const makeBufTensor = counting_mock.makeBufTensor;
const makeStridedTensor = counting_mock.makeStridedTensor;

test "op_contract: Tensor.facts() and llm.preflightOne index_limit integration" {
    const t_buf = makeBufTensor(0x12340, 64, &.{ 2, 4 }, .bfloat16);
    const f_buf = t_buf.facts();
    try std.testing.expectEqual(DType.bfloat16, f_buf.dtype);
    try std.testing.expectEqual(@as(u8, 2), f_buf.ndim);
    try std.testing.expectEqual(@as(usize, 0x12340), f_buf.buffer_id);
    try std.testing.expectEqual(@as(usize, 64), f_buf.byte_offset);
    try std.testing.expectEqual(@as(i32, 2), f_buf.shape[0]);
    try std.testing.expectEqual(@as(i32, 4), f_buf.shape[1]);
    try std.testing.expectEqual(@as(i64, 4), f_buf.strides[0]);
    try std.testing.expectEqual(@as(i64, 1), f_buf.strides[1]);

    var inline_data = [_]u16{ 0, 1, 2, 3 };
    const t_inline = try Tensor.initInline(&inline_data, &.{4}, .bfloat16);
    const f_inline = t_inline.facts();
    try std.testing.expectEqual(@intFromPtr(&inline_data), f_inline.buffer_id);
    try std.testing.expectEqual(@as(usize, 0), f_inline.byte_offset);

    const t_none = try Tensor.initContiguous(null, 0, null, &.{4}, .float32);
    try std.testing.expectEqual(@as(usize, 0), t_none.facts().buffer_id);

    // preflightOne uses op_contract.index_limit (2^32 - 1 accepted; 2^32 refused).
    const ok_req: quickllm.llm.Requirement = .{
        .layer = 0,
        .op = .rms_norm,
        .dtype = .bfloat16,
        .max_shape = try quickllm.llm.Shape.from(&.{ 65535, 65535 }),
    };
    try std.testing.expectEqual(@as(?quickllm.llm.PreflightError, null), quickllm.llm.preflight(.metal, .fast_lossless, &.{ok_req}));

    const over_req: quickllm.llm.Requirement = .{
        .layer = 0,
        .op = .rms_norm,
        .dtype = .bfloat16,
        .max_shape = try quickllm.llm.Shape.from(&.{ 65536, 65536 }),
    };
    const err = quickllm.llm.preflight(.metal, .fast_lossless, &.{over_req}) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(quickllm.llm.PreflightReason.shape_exceeds_limit, err.reason);
}

test "op_contract T1R: ext/llm ops refuse invalid args, forbidden overlaps, and bad backends with zero dispatches" {
    CountingMock.resetAll();
    const vt = CountingMock.makeVTable(.metal);
    const dev: qs.Device = .{ .vt = &vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const stream: qs.Stream = .{ .vt = &vt, .raw = @ptrFromInt(0x2000) };
    var cache = qs.PipelineCache.init(std.testing.allocator);
    defer cache.deinit();

    const cuda_vt = CountingMock.makeVTable(.cuda);
    const cuda_dev: qs.Device = .{ .vt = &cuda_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };
    const hip_vt = CountingMock.makeVTable(.hip);
    const hip_dev: qs.Device = .{ .vt = &hip_vt, .raw = @ptrFromInt(0x1000), .info = .{}, .env = try qs.config.snapshot() };

    var cb = try qs.CommandBuffer.begin(stream, true);
    defer cb.release();
    var enc = try cb.beginCompute();
    defer enc.end();

    // 1. fusedGateUp / fusedSwiglu / fusedGeglu
    {
        const gu = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .bfloat16);
        const out = makeBufTensor(0x20000, 0, &.{ 2, 4 }, .bfloat16);
        const out_alias = makeBufTensor(0x10000, 0, &.{ 2, 4 }, .bfloat16);
        const gu_odd = makeBufTensor(0x10000, 0, &.{ 2, 7 }, .bfloat16);
        const gu_f32 = makeBufTensor(0x10000, 0, &.{ 2, 8 }, .float32);
        const gu_strided = makeStridedTensor(0x10000, 0, &.{ 2, 8 }, &.{ 16, 1 }, .bfloat16);

        // Fails on main: Metal fusedGateUp previously accepted overlapping gate_up/out.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.fusedSwiglu(dev, &cache, &enc, gu, out_alias));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.fusedGeglu(dev, &cache, &enc, gu_odd, out));
        try std.testing.expectError(Error.InvalidDType, llm_host.llm.fusedSwiglu(dev, &cache, &enc, gu_f32, out));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.fusedSwiglu(dev, &cache, &enc, gu_strided, out));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.fusedSwiglu(hip_dev, &cache, &enc, gu, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // CUDA route checks: unaligned byte_offset, overlapping output, inline tensor, and valid dispatch.
        const out_unaligned = makeBufTensor(0x20000, 1, &.{ 2, 4 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.fusedSwiglu(cuda_dev, &cache, &enc, gu, out_unaligned));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.fusedGeglu(cuda_dev, &cache, &enc, gu, out_alias));
        var inline_buf: [16]u16 = @splat(0);
        const gu_inline = try Tensor.initInline(&inline_buf, &.{ 2, 8 }, .bfloat16);
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.fusedSwiglu(cuda_dev, &cache, &enc, gu_inline, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try llm_host.llm.fusedSwiglu(dev, &cache, &enc, gu, out);
        try llm_host.llm.fusedGeglu(cuda_dev, &cache, &enc, gu, out);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_fus__llm_fused_gate_up_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_llm_fused_gate_up_bf16", CountingMock.boundPipelines()[1]);
    }

    // 2. KvPool + Step pagedAppend, ropePagedAppend, and pagedAttention contracts
    {
        const alloc = std.testing.allocator;
        var prof: qs.quickdevice.DeviceProfile = .{};
        defer prof.deinit(alloc);
        try prof.setField(alloc, .os, .macos, .host);
        try prof.setField(alloc, .unified_memory, true, .host);
        try prof.setField(alloc, .page_size, 16384, .host);
        try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
        try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
        try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
        const kv_facts = try qs.device_facts.initForTest(&prof);
        defer qs.device_facts.deinitForTest(kv_facts);

        var kv_vt = CountingMock.makeVTable(.metal);
        kv_vt.cmdAddCompletedHandler = struct {
            fn f(_: *anyopaque, cb_fn: hal.CmdCompletedFn, cb_ctx: ?*anyopaque) Error!void {
                CountingMock.pending_cb_fn = cb_fn;
                CountingMock.pending_cb_ctx = cb_ctx;
            }
        }.f;
        kv_vt.cmdCommitAsync = struct {
            fn f(_: *anyopaque) Error!void {
                if (CountingMock.pending_cb_fn) |cb_fn| {
                    const cb_ctx = CountingMock.pending_cb_ctx;
                    CountingMock.pending_cb_fn = null;
                    cb_fn(cb_ctx, 0);
                }
            }
        }.f;

        var kv_ctx = try qs.Context.initForTest(alloc, &kv_vt, kv_facts);
        defer kv_ctx.deinit();
        var kv_arena = try kv_ctx.createArena(65536);
        defer kv_arena.deinit();

        var ledger = try quickcache.Ledger.init(alloc, .{
            .max_slots = 4,
            .num_pages = 4,
            .page_size = 4,
            .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = 1, .head_dim = 8 }, 4),
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer ledger.deinit();
        var pool = try quickllm.kv_pool.KvPool.init(alloc, &kv_ctx, &ledger, .{
            .num_layers = 1,
            .num_kv_heads = 1,
            .head_dim = 8,
        });
        defer pool.deinit();
        const seq = try pool.open();

        var qkv_buf = try kv_ctx.allocBuffer(2 * 32 * 2);
        defer qkv_buf.deinit();
        var qnw_buf = try kv_ctx.allocBuffer(8 * 2);
        defer qnw_buf.deinit();
        var knw_buf = try kv_ctx.allocBuffer(8 * 2);
        defer knw_buf.deinit();
        var pos_buf = try kv_ctx.allocBuffer(2 * 4);
        defer pos_buf.deinit();
        var k_in_buf = try kv_ctx.allocBuffer(2 * 1 * 8 * 2);
        defer k_in_buf.deinit();
        var v_in_buf = try kv_ctx.allocBuffer(2 * 1 * 8 * 2);
        defer v_in_buf.deinit();
        var q_attn_buf = try kv_ctx.allocBuffer(1 * 2 * 2 * 8 * 2);
        defer q_attn_buf.deinit();

        const qkv = try qkv_buf.asTensor(&.{ 2, 32 }, .bfloat16);
        const qnw = try qnw_buf.asTensor(&.{8}, .bfloat16);
        const knw = try knw_buf.asTensor(&.{8}, .bfloat16);
        const pos = try pos_buf.asTensor(&.{2}, .int32);
        const pos_strided = makeStridedTensor(0x13000, 0, &.{2}, &.{2}, .int32);
        const qnw_strided = makeStridedTensor(0x11000, 0, &.{8}, &.{2}, .bfloat16);
        const k_in = try k_in_buf.asTensor(&.{ 2, 1, 8 }, .bfloat16);
        const v_in = try v_in_buf.asTensor(&.{ 2, 1, 8 }, .bfloat16);
        const v_strided = makeStridedTensor(0x15000, 0, &.{ 2, 1, 8 }, &.{ 16, 16, 2 }, .bfloat16);
        const q_attn = try q_attn_buf.asTensor(&.{ 1, 2, 2, 8 }, .bfloat16);
        const rcfg: quickllm.kv_pool.RopeAppendConfig = .{ .hq = 2, .rope_dims = 8 };
        const acfg: quickllm.kv_pool.PagedAttentionConfig = .{ .scale = 0.25 };
        const toks2 = [_]i32{ 1, 2 };

        // Contract refusals on Step.ropePagedAppend (non-finite config, strided inputs, bad dtype, overflow hq).
        const rope_bad_cases = [_]struct {
            pos_t: Tensor,
            qnw_t: ?Tensor,
            knw_t: ?Tensor,
            cfg: quickllm.kv_pool.RopeAppendConfig,
            want: Error,
        }{
            .{ .pos_t = pos_strided, .qnw_t = qnw, .knw_t = knw, .cfg = rcfg, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw_strided, .knw_t = knw, .cfg = rcfg, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = 2, .rope_dims = 8, .rope_theta = std.math.nan(f64) }, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = 2, .rope_dims = 8, .rope_theta = std.math.inf(f64) }, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = 2, .rope_dims = 8, .pos_scale = std.math.nan(f32) }, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = 2, .rope_dims = 8, .eps = std.math.inf(f32) }, .want = Error.InvalidShape },
            .{ .pos_t = pos, .qnw_t = qnw, .knw_t = knw, .cfg = .{ .hq = std.math.maxInt(u32), .rope_dims = 8 }, .want = Error.InvalidShape },
            .{ .pos_t = makeBufTensor(0x13000, 0, &.{2}, .float32), .qnw_t = null, .knw_t = null, .cfg = rcfg, .want = Error.InvalidDType },
        };
        CountingMock.resetCounts();
        for (rope_bad_cases) |bc| {
            var st = try quickllm.llm.Step.begin(&kv_ctx, &kv_arena);
            defer st.deinit();
            const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
            try std.testing.expectError(bc.want, st.ropePagedAppend(lease, 0, qkv, bc.qnw_t, bc.knw_t, bc.pos_t, bc.cfg));
            try st.finish();
        }
        // Contract refusals on Step.pagedAppend (strided v, dtype mismatch, shape mismatch).
        {
            var st = try quickllm.llm.Step.begin(&kv_ctx, &kv_arena);
            defer st.deinit();
            const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
            try std.testing.expectError(Error.InvalidShape, st.pagedAppend(lease, 0, k_in, v_strided));
            try st.finish();
        }
        // Contract refusals on Step.pagedAttention (non-finite scale/softcap, negative softcap).
        for ([_]quickllm.kv_pool.PagedAttentionConfig{
            .{ .scale = std.math.nan(f32) },
            .{ .scale = 0.25, .softcap = std.math.inf(f32) },
            .{ .scale = 0.25, .softcap = -1.0 },
        }) |bad_acfg| {
            var st = try quickllm.llm.Step.begin(&kv_ctx, &kv_arena);
            defer st.deinit();
            const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
            try std.testing.expectError(Error.InvalidShape, st.pagedAttention(lease, 0, q_attn, bad_acfg));
            try st.finish();
        }
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        // Valid dispatches through KvPool + Step emit exact single-owner kernels.
        CountingMock.resetCounts();
        {
            var st = try quickllm.llm.Step.begin(&kv_ctx, &kv_arena);
            defer st.deinit();
            const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
            _ = try st.ropePagedAppend(lease, 0, qkv, qnw, knw, pos, rcfg);
            try st.pagedAppend(lease, 0, k_in, v_in);
            _ = try st.pagedAttention(lease, 0, q_attn, acfg);
            try st.submit();
            _ = try st.wait();
        }
        try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_fus__llm_rope_paged_kv_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_fus__llm_paged_kv_append_bf16", CountingMock.boundPipelines()[1]);
        try std.testing.expectEqualStrings("qs_fus__llm_paged_gqa_attn_bf16", CountingMock.boundPipelines()[2]);

        _ = try pool.end(seq, 0, null);
        try pool.close();
        try ledger.close();

        // CUDA backend refusal at KvPool.init BEFORE allocating persistent K/V buffers or binding ledger (#111).
        var kv_cuda_vt = CountingMock.makeVTable(.cuda);
        var cuda_ctx = try qs.Context.initForTest(alloc, &kv_cuda_vt, kv_facts);
        defer cuda_ctx.deinit();
        var cuda_ledger = try quickcache.Ledger.init(alloc, .{
            .max_slots = 2,
            .num_pages = 4,
            .page_size = 4,
            .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = 1, .head_dim = 8 }, 4),
            .state_kinds = .attention_only,
            .enforce_owner_thread = true,
        });
        defer cuda_ledger.deinit();
        CountingMock.resetCounts();
        try std.testing.expectError(Error.UnsupportedOperation, quickllm.kv_pool.KvPool.init(alloc, &cuda_ctx, &cuda_ledger, .{
            .num_layers = 1,
            .num_kv_heads = 1,
            .head_dim = 8,
        }));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
        // Ledger remains cleanly unbound because KvPool.init refused before allocating or binding.
        try cuda_ledger.checkBindPool(cuda_ctx.queueId(), cuda_ledger.config().bytes_per_page);
        try cuda_ledger.close();

        // Direct route-level CUDA 0-dispatch checks for the 3 paged KV kernels (N5 / T1R).
        const kc_mock = makeBufTensor(0x28000, 0, &.{ 16, 1, 8 }, .bfloat16);
        const vc_mock = makeBufTensor(0x29000, 0, &.{ 16, 1, 8 }, .bfloat16);
        const slot_mock = makeBufTensor(0x2a000, 0, &.{2}, .int32);
        const q_out_mock = makeBufTensor(0x2b000, 0, &.{ 2, 2, 8 }, .bfloat16);
        const bt_mock = makeBufTensor(0x2c000, 0, &.{ 1, 4 }, .int32);
        const sl_mock = makeBufTensor(0x2d000, 0, &.{1}, .int32);
        const attn_out_mock = makeBufTensor(0x2e000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.kv.dispatchRopePagedAppend(
            cuda_dev,
            &cache,
            &enc,
            qkv,
            qnw,
            knw,
            pos,
            slot_mock,
            q_out_mock,
            kc_mock,
            vc_mock,
            .{ .hq = rcfg.hq, .hkv = 1, .head_dim = 8, .rope_dims = rcfg.rope_dims },
        ));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.kv.dispatchPagedAppend(
            cuda_dev,
            &cache,
            &enc,
            k_in,
            v_in,
            slot_mock,
            kc_mock,
            vc_mock,
        ));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.kv.dispatchPagedGqaAttention(
            cuda_dev,
            &cache,
            &enc,
            q_attn,
            kc_mock,
            vc_mock,
            bt_mock,
            sl_mock,
            attn_out_mock,
            .{ .scale = acfg.scale, .page_size = 4, .is_causal = acfg.is_causal },
        ));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);
    }

    // 4. moeRouteTopK
    {
        const cfg: llm_host.llm.MoeRouteConfig = .{ .top_k = 2 };
        const logits = makeBufTensor(0x30000, 0, &.{ 2, 8 }, .bfloat16);
        const bias = makeBufTensor(0x31000, 0, &.{8}, .float32);
        const ids = makeBufTensor(0x32000, 0, &.{ 2, 2 }, .int32);
        const w_f32 = makeBufTensor(0x33000, 0, &.{ 2, 2 }, .float32);
        const w_bf16 = makeBufTensor(0x34000, 0, &.{ 2, 2 }, .bfloat16);
        const w_alias = makeBufTensor(0x32000, 0, &.{ 2, 2 }, .float32);

        // Fails on main: out_ids overlapping out_weights was not checked.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_alias, cfg));
        try std.testing.expectError(Error.InvalidDType, llm_host.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_bf16, .{ .top_k = 2, .use_sigmoid = true }));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.moeRouteTopK(cuda_dev, &cache, &enc, logits, bias, ids, w_f32, cfg));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try llm_host.llm.moeRouteTopK(dev, &cache, &enc, logits, bias, ids, w_f32, cfg);
        try llm_host.llm.moeRouteTopK(dev, &cache, &enc, logits, null, ids, w_bf16, cfg);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_fus__llm_moe_route_topk_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_fus__llm_moe_route_topk_bf16_out_bf16", CountingMock.boundPipelines()[1]);
    }

    // 5. greedyArgmax
    {
        const logits_bf = makeBufTensor(0x40000, 0, &.{ 2, 16 }, .bfloat16);
        const logits_f32 = makeBufTensor(0x41000, 0, &.{ 2, 16 }, .float32);
        const ids = makeBufTensor(0x42000, 0, &.{2}, .int32);
        const vals = makeBufTensor(0x43000, 0, &.{2}, .float32);
        const vals_alias = makeBufTensor(0x42000, 0, &.{2}, .float32);

        // Fails on main: out_ids overlapping out_vals was not checked.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.greedyArgmax(dev, &cache, &enc, logits_bf, ids, vals_alias));
        try std.testing.expectError(Error.InvalidDType, llm_host.llm.greedyArgmax(dev, &cache, &enc, makeBufTensor(0x40000, 0, &.{ 2, 16 }, .float16), ids, vals));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.greedyArgmax(cuda_dev, &cache, &enc, logits_bf, ids, vals));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try llm_host.llm.greedyArgmax(dev, &cache, &enc, logits_bf, ids, vals);
        try llm_host.llm.greedyArgmax(dev, &cache, &enc, logits_f32, ids, vals);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_fus__llm_greedy_argmax_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_fus__llm_greedy_argmax_f32", CountingMock.boundPipelines()[1]);
    }

    // 6. gdnStep
    {
        const q = makeBufTensor(0x50000, 0, &.{ 1, 2, 8 }, .bfloat16);
        const k = makeBufTensor(0x51000, 0, &.{ 1, 2, 8 }, .bfloat16);
        const v = makeBufTensor(0x52000, 0, &.{ 1, 2, 4 }, .bfloat16);
        const decay = makeBufTensor(0x53000, 0, &.{ 1, 2 }, .float32);
        const beta = makeBufTensor(0x54000, 0, &.{ 1, 2 }, .float32);
        const state = makeBufTensor(0x55000, 0, &.{ 1, 2, 4, 8 }, .float32);
        const out = makeBufTensor(0x56000, 0, &.{ 1, 2, 4 }, .bfloat16);

        // Fails on main: strided decay and out == v overlap were not checked.
        const decay_strided = makeStridedTensor(0x53000, 0, &.{ 1, 2 }, &.{ 4, 2 }, .float32);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.gdnStep(dev, &cache, &enc, q, k, v, decay_strided, beta, state, out));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, beta, state, v));
        try std.testing.expectError(Error.InvalidDType, llm_host.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, makeBufTensor(0x54000, 0, &.{ 1, 2 }, .bfloat16), state, out));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.gdnStep(cuda_dev, &cache, &enc, q, k, v, decay, beta, state, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try llm_host.llm.gdnStep(dev, &cache, &enc, q, k, v, decay, beta, state, out);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_fus__llm_gdn_step_bf16", CountingMock.boundPipelines()[0]);
    }

    // 7. dispatchGrouped
    {
        const x = makeBufTensor(0x60000, 0, &.{ 2, 64 }, .bfloat16);
        const w_bf = makeBufTensor(0x61000, 0, &.{ 4, 16, 64 }, .bfloat16);
        const w_q4 = makeBufTensor(0x62000, 0, &.{ 4, 16, 8 }, .uint32);
        const scales = makeBufTensor(0x63000, 0, &.{ 4, 16, 1 }, .bfloat16);
        const biases = makeBufTensor(0x64000, 0, &.{ 4, 16, 1 }, .bfloat16);
        const ids = makeBufTensor(0x65000, 0, &.{ 2, 2 }, .int32);
        const out = makeBufTensor(0x66000, 0, &.{ 2, 2, 16 }, .bfloat16);
        const out_alias = makeBufTensor(0x60000, 0, &.{ 2, 2, 16 }, .bfloat16);

        // Fails on main: dispatchGrouped had no validation on dtype, layout, shape, E > 0, x/ids dim match, or alias.
        const x_bad_m = makeBufTensor(0x60000, 0, &.{ 1, 64 }, .bfloat16);
        const x3_bad_m = makeBufTensor(0x60000, 0, &.{ 1, 2, 64 }, .bfloat16);
        const x3_bad_r = makeBufTensor(0x60000, 0, &.{ 2, 1, 64 }, .bfloat16);
        const out_bad_m = makeBufTensor(0x66000, 0, &.{ 1, 2, 16 }, .bfloat16);
        const w_zero_e = makeBufTensor(0x61000, 0, &.{ 0, 16, 64 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out_alias));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchGrouped(dev, &cache, &enc, x_bad_m, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchGrouped(dev, &cache, &enc, x3_bad_m, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchGrouped(dev, &cache, &enc, x3_bad_r, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out_bad_m));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_zero_e }, ids, out));
        try std.testing.expectError(Error.InvalidDType, llm_host.llm.dispatchGrouped(dev, &cache, &enc, makeBufTensor(0x60000, 0, &.{ 2, 64 }, .float32), .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = null, .biases = biases }, ids, out));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.dispatchGrouped(cuda_dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try llm_host.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .bf16_nt, .weight = w_bf }, ids, out);
        try llm_host.llm.dispatchGrouped(dev, &cache, &enc, x, .{ .format = .q4_g64_affine, .weight = w_q4, .scales = scales, .biases = biases }, ids, out);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_fus__elem_gather_mm_bf16", CountingMock.boundPipelines()[0]);
        try std.testing.expectEqualStrings("qs_fus__elem_gather_qmm_affine_bf16", CountingMock.boundPipelines()[1]);
    }

    // 8. dispatchCombine
    {
        const x = makeBufTensor(0x70000, 0, &.{ 2, 2, 16 }, .bfloat16);
        const w = makeBufTensor(0x71000, 0, &.{ 2, 2 }, .float32);
        const out = makeBufTensor(0x72000, 0, &.{ 2, 16 }, .bfloat16);
        const out_alias = makeBufTensor(0x70000, 0, &.{ 2, 16 }, .bfloat16);

        // Fails on main: dispatchCombine had no validation on dtype, shape, or alias.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchCombine(dev, &cache, &enc, x, w, out_alias));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 1, 2 }, .float32), out));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 2, 3 }, .float32), out));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchCombine(dev, &cache, &enc, x, w, makeBufTensor(0x72000, 0, &.{ 1, 16 }, .bfloat16)));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.dispatchCombine(dev, &cache, &enc, x, w, makeBufTensor(0x72000, 0, &.{ 2, 8 }, .bfloat16)));
        try std.testing.expectError(Error.InvalidDType, llm_host.llm.dispatchCombine(dev, &cache, &enc, x, makeBufTensor(0x71000, 0, &.{ 2, 2 }, .bfloat16), out));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.dispatchCombine(cuda_dev, &cache, &enc, x, w, out));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try llm_host.llm.dispatchCombine(dev, &cache, &enc, x, w, out);
        try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);
        try std.testing.expectEqualStrings("qs_fus__llm_combine_bf16", CountingMock.boundPipelines()[0]);
    }

    // 9. ropePositions
    {
        const cfg: llm_host.llm.RopePositionsConfig = .{ .dims = 8 };
        const x_bf = makeBufTensor(0x80000, 0, &.{ 1, 2, 3, 8 }, .bfloat16);
        const x_f32 = makeBufTensor(0x81000, 0, &.{ 1, 2, 3, 8 }, .float32);
        const pos = makeBufTensor(0x82000, 0, &.{ 1, 3 }, .int32);
        const out_bf = makeBufTensor(0x83000, 0, &.{ 1, 2, 3, 8 }, .bfloat16);
        const out_f32 = makeBufTensor(0x84000, 0, &.{ 1, 2, 3, 8 }, .float32);

        // Fails on main: partial out/x overlap and out/positions overlap were not checked.
        // Exact-same-view in-place (out == x) is explicitly allowed via in_place_with.
        const out_partial = makeBufTensor(0x80000, 2, &.{ 1, 2, 3, 8 }, .bfloat16);
        const out_on_pos = makeBufTensor(0x82000, 0, &.{ 1, 2, 3, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_partial, cfg));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_on_pos, cfg));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, .{ .dims = 8, .base = std.math.nan(f32) }));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, .{ .dims = 8, .scale = std.math.inf(f32) }));
        try std.testing.expectError(Error.InvalidDType, llm_host.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_f32, cfg));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.ropePositions(cuda_dev, &cache, &enc, x_bf, pos, out_bf, cfg));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        CountingMock.resetCounts();
        try llm_host.llm.ropePositions(dev, &cache, &enc, x_bf, pos, x_bf, cfg);
        try llm_host.llm.ropePositions(dev, &cache, &enc, x_bf, pos, out_bf, cfg);
        try llm_host.llm.ropePositions(dev, &cache, &enc, x_f32, pos, out_f32, cfg);
        try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatch_calls);
        try std.testing.expectEqual(@as(usize, 3), CountingMock.dispatchedPipelines().len);
        try std.testing.expectEqualStrings("qs_fus__llm_rope_positions_bf16", CountingMock.dispatchedPipelines()[0]);
        try std.testing.expectEqualStrings("qs_fus__llm_rope_positions_bf16", CountingMock.dispatchedPipelines()[1]);
        try std.testing.expectEqualStrings("qs_fus__llm_rope_positions_f32", CountingMock.dispatchedPipelines()[2]);
        // Consecutive identical BF16 PSO binds are deduplicated.
        const rope_binds = CountingMock.boundPipelines();
        try std.testing.expectEqual(@as(usize, 2), rope_binds.len);
        try std.testing.expectEqualStrings("qs_fus__llm_rope_positions_bf16", rope_binds[0]);
        try std.testing.expectEqualStrings("qs_fus__llm_rope_positions_f32", rope_binds[1]);
    }

    // 10. denseGqaAttention
    {
        const cfg: llm_host.llm.DenseAttnConfig = .{ .scale = 0.25 };
        const q = makeBufTensor(0x90000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);
        const k = makeBufTensor(0x91000, 0, &.{ 1, 1, 4, 8 }, .bfloat16);
        const v = makeBufTensor(0x92000, 0, &.{ 1, 1, 4, 8 }, .bfloat16);
        const out = makeBufTensor(0x93000, 0, &.{ 1, 2, 2, 8 }, .bfloat16);

        // Fails on main: out == q overlap was not checked; also covers window rule and non-finite config.
        CountingMock.resetCounts();
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, q, cfg));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .is_causal = false, .window_size = 2 }));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = std.math.nan(f32) }));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .softcap = std.math.inf(f32) }));
        try std.testing.expectError(Error.InvalidShape, llm_host.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, .{ .scale = 0.25, .softcap = -1.0 }));
        try std.testing.expectError(Error.InvalidDType, llm_host.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, makeBufTensor(0x93000, 0, &.{ 1, 2, 2, 8 }, .float32), cfg));
        try std.testing.expectError(Error.UnsupportedOperation, llm_host.llm.denseGqaAttention(cuda_dev, &cache, &enc, q, k, v, out, cfg));
        try std.testing.expectEqual(@as(usize, 0), CountingMock.dispatch_calls);

        const q_sq1 = makeBufTensor(0x90000, 0, &.{ 1, 2, 1, 8 }, .bfloat16);
        const out_sq1 = makeBufTensor(0x93000, 0, &.{ 1, 2, 1, 8 }, .bfloat16);
        CountingMock.resetCounts();
        try llm_host.llm.denseGqaAttention(dev, &cache, &enc, q, k, v, out, cfg);
        try llm_host.llm.denseGqaAttention(dev, &cache, &enc, q_sq1, k, v, out_sq1, .{ .scale = 0.25, .is_causal = false, .window_size = 2 });
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatch_calls);
        try std.testing.expectEqual(@as(usize, 2), CountingMock.dispatchedPipelines().len);
        try std.testing.expectEqualStrings("qs_fus__llm_dense_gqa_attn_bf16", CountingMock.dispatchedPipelines()[0]);
        try std.testing.expectEqualStrings("qs_fus__llm_dense_gqa_attn_bf16", CountingMock.dispatchedPipelines()[1]);
        const dense_binds = CountingMock.boundPipelines();
        try std.testing.expectEqual(@as(usize, 1), dense_binds.len);
        try std.testing.expectEqualStrings("qs_fus__llm_dense_gqa_attn_bf16", dense_binds[0]);
    }
}

test "#409 K11: Ledger refuses a second KvPool (live or after pool1.deinit)" {
    const alloc = std.testing.allocator;
    var prof = qs.quickdevice.DeviceProfile{};
    defer prof.deinit(alloc);
    try prof.setField(alloc, .vendor, .apple, .host);
    try prof.setField(alloc, .os, .macos, .host);
    try prof.setField(alloc, .unified_memory, true, .host);
    try prof.setField(alloc, .page_size, 16384, .host);
    try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    const kv_facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(kv_facts);

    var kv_vt = CountingMock.makeVTable(.metal);
    var kv_ctx = try qs.Context.initForTest(alloc, &kv_vt, kv_facts);
    defer kv_ctx.deinit();

    var ledger = try quickcache.Ledger.init(alloc, .{
        .max_slots = 4,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = 1, .head_dim = 8 }, 4),
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    const pool_cfg: quickllm.kv_pool.KvPoolConfig = .{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim = 8,
    };

    // Failed init (bad shape / unsupported dtype) must leave the ledger cleanly unbound.
    try std.testing.expectError(Error.InvalidShape, quickllm.kv_pool.KvPool.init(alloc, &kv_ctx, &ledger, .{
        .num_layers = 0,
        .num_kv_heads = 1,
        .head_dim = 8,
    }));
    try std.testing.expectError(Error.UnsupportedDType, quickllm.kv_pool.KvPool.init(alloc, &kv_ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim = 8,
        .dtype = .float32,
    }));
    // The ledger counts pages of one layer, so a pool with two layers is refused (#1869).
    try std.testing.expectError(quickcache.Error.InvalidConfig, quickllm.kv_pool.KvPool.init(alloc, &kv_ctx, &ledger, .{
        .num_layers = 2,
        .num_kv_heads = 1,
        .head_dim = 8,
    }));
    try std.testing.expect(!ledger.pool_bound);

    var pool1 = try quickllm.kv_pool.KvPool.init(alloc, &kv_ctx, &ledger, pool_cfg);
    {
        // K11a: a second live KvPool on the same Ledger must be refused.
        const res_live = quickllm.kv_pool.KvPool.init(alloc, &kv_ctx, &ledger, pool_cfg);
        if (res_live) |*p2| {
            var tmp = p2.*;
            tmp.deinit();
            return error.TestExpectedError;
        } else |err| {
            try std.testing.expectEqual(quickcache.Error.InvalidState, err);
        }
    }
    try pool1.close();
    try pool1.deinitChecked();
    pool1.deinit(); // idempotent after deinitChecked

    // K11b: after pool1.deinit(), a second KvPool on the same Ledger must still be refused
    // (pool1 owned the GPU page bytes for this ledger's lifetime).
    const res_after = quickllm.kv_pool.KvPool.init(alloc, &kv_ctx, &ledger, pool_cfg);
    if (res_after) |*p2| {
        var tmp = p2.*;
        tmp.deinit();
        return error.TestExpectedError;
    } else |err| {
        try std.testing.expectEqual(quickcache.Error.InvalidState, err);
    }
    try ledger.close();
}

test "#409 K12: KvPool.close and deinitChecked refuse while live or capture Steps hold pool bindings" {
    const alloc = std.testing.allocator;
    var prof = qs.quickdevice.DeviceProfile{};
    defer prof.deinit(alloc);
    try prof.setField(alloc, .vendor, .apple, .host);
    try prof.setField(alloc, .os, .macos, .host);
    try prof.setField(alloc, .unified_memory, true, .host);
    try prof.setField(alloc, .page_size, 16384, .host);
    try prof.setField(alloc, .max_buffer_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .total_memory_bytes, 64 * 1024 * 1024, .host);
    try prof.setField(alloc, .recommended_working_set_bytes, 64 * 1024 * 1024, .host);
    const kv_facts = try qs.device_facts.initForTest(&prof);
    defer qs.device_facts.deinitForTest(kv_facts);

    var kv_vt = CountingMock.makeVTable(.metal);
    kv_vt.cmdAddCompletedHandler = struct {
        fn f(_: *anyopaque, cb_fn: hal.CmdCompletedFn, cb_ctx: ?*anyopaque) Error!void {
            CountingMock.pending_cb_fn = cb_fn;
            CountingMock.pending_cb_ctx = cb_ctx;
        }
    }.f;
    kv_vt.cmdCommitAsync = struct {
        fn f(_: *anyopaque) Error!void {
            if (CountingMock.pending_cb_fn) |cb_fn| {
                const cb_ctx = CountingMock.pending_cb_ctx;
                CountingMock.pending_cb_fn = null;
                cb_fn(cb_ctx, 0);
            }
        }
    }.f;

    var kv_ctx = try qs.Context.initForTest(alloc, &kv_vt, kv_facts);
    defer kv_ctx.deinit();
    var kv_arena = try kv_ctx.createArena(65536);
    defer kv_arena.deinit();

    var ledger = try quickcache.Ledger.init(alloc, .{
        .max_slots = 2,
        .num_pages = 4,
        .page_size = 4,
        .bytes_per_page = try quickllm.kv_pool.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = 1, .head_dim = 8 }, 4),
        .state_kinds = .attention_only,
        .enforce_owner_thread = true,
    });
    defer ledger.deinit();

    var pool = try quickllm.kv_pool.KvPool.init(alloc, &kv_ctx, &ledger, .{
        .num_layers = 1,
        .num_kv_heads = 1,
        .head_dim = 8,
    });
    defer pool.deinit();

    // 1. Capture Step binding: close() and deinitChecked() refuse non-destructively until finish().
    var graph = qs.ReplayGraph.init(alloc);
    defer graph.deinit();
    {
        var cap = try quickllm.llm.Step.beginCapture(&kv_ctx, &kv_arena, &graph);
        defer cap.deinit();
        _ = try cap.bindKvForCapture(&pool, .{
            .batch_size = 1,
            .slot_mapping_len = 1,
            .max_pages = 2,
            .reserved_patch_base = 0,
        });
        try std.testing.expectEqual(@as(u32, 1), pool.activeStepBindings());
        try std.testing.expectError(quickcache.Error.ActiveLease, pool.close());
        try std.testing.expectError(quickcache.Error.ActiveLease, pool.deinitChecked());
        try std.testing.expect(!pool.closed);
        try cap.finish();
        try std.testing.expectEqual(@as(u32, 0), pool.activeStepBindings());
    }

    // 2. Live Step lease: close() and deinitChecked() refuse non-destructively; Step continues
    //    safely (no UAF) and releases its binding on wait().
    const seq = try pool.open();
    var k_in_buf = try kv_ctx.allocBuffer(2 * 1 * 8 * 2);
    defer k_in_buf.deinit();
    var v_in_buf = try kv_ctx.allocBuffer(2 * 1 * 8 * 2);
    defer v_in_buf.deinit();
    const k_in = try k_in_buf.asTensor(&.{ 2, 1, 8 }, .bfloat16);
    const v_in = try v_in_buf.asTensor(&.{ 2, 1, 8 }, .bfloat16);
    const toks2 = [_]i32{ 1, 2 };

    CountingMock.resetCounts();
    {
        var st = try quickllm.llm.Step.begin(&kv_ctx, &kv_arena);
        defer st.deinit();
        const lease = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
        try std.testing.expectEqual(@as(u32, 1), pool.activeStepBindings());
        try std.testing.expectError(quickcache.Error.ActiveLease, pool.close());
        try std.testing.expectError(quickcache.Error.ActiveLease, pool.deinitChecked());
        try std.testing.expect(!pool.closed);

        // Pool buffers remain live and usable after refused deinitChecked().
        try st.pagedAppend(lease, 0, k_in, v_in);
        try st.submit();
        _ = try st.wait();
        try std.testing.expectEqual(@as(u32, 0), pool.activeStepBindings());
    }
    try std.testing.expectEqual(@as(usize, 1), CountingMock.dispatch_calls);

    // 3. Moved Step (submitAndTakeForScheduler) keeps binding count == 1 across move, drops to 0 on wait().
    {
        var st = try quickllm.llm.Step.begin(&kv_ctx, &kv_arena);
        defer st.deinit();
        _ = try st.bindKv(&pool, &.{.{ .seq = seq, .append = 2, .tokens = &toks2 }}, .{});
        var moved = try st.submitAndTakeForScheduler(null, 0);
        defer moved.deinit();
        try std.testing.expectEqual(@as(u32, 1), pool.activeStepBindings());
        try std.testing.expectError(quickcache.Error.ActiveLease, pool.deinitChecked());
        _ = try moved.wait();
        try std.testing.expectEqual(@as(u32, 0), pool.activeStepBindings());
    }

    // 4. Once idle, deinitChecked() succeeds and subsequent defer pool.deinit() is idempotent.
    _ = try pool.end(seq, 0, null);
    try pool.close();
    try pool.deinitChecked();
    try pool.deinitChecked();
    try ledger.close();
}

test "op_contract: contract-table alignment probe covers every quickllm KgdagLinearId contract" {
    const op_contract = qs.op_contract;
    const linear_mod = quickllm.llm.linear_mod;
    inline for (std.enums.values(linear_mod.KgdagLinearId)) |kid| {
        const c = comptime linear_mod.kgdagLinearContract(kid);
        try op_contract.probeContractAlignment(&c);
    }
}
