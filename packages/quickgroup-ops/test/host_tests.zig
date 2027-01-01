// SPDX-License-Identifier: Apache-2.0
//! Headless tests of the route choices in `quickgroup_ops_host`.

const std = @import("std");
const qs = @import("quicksilver");
const catalog = @import("quickgroup_catalog");
const ops_host = @import("quickgroup_ops_host");

// The ops part of the getter mode check in the `metal_units` test of packages/quicksilver-core/tests.zig (#922 PR 1a / #1210 / #919 / #520 MM-2a).
test "quickgroup_ops_host: the SDPA bundle has the primary math mode of its unit" {
    const mu = catalog.metal_units;
    try std.testing.expectEqual(
        mu.primaryMode(.kg_ops_sdpa),
        ops_host.ops.groupOpsSdpaBundleForTest("qs_sdpa_prefill_bf16_d64").math_mode,
    );
    try std.testing.expectEqual(
        qs.MathMode.mlx_safe,
        ops_host.ops.groupOpsSdpaBundleForTest("qs_sdpa_prefill_bf16_d64").math_mode,
    );
}

test "mlx_nax_gemm & mlx_nax_sdpa: headless dispatch tests" {
    _ = ops_host.mlx_nax_gemm;
    _ = ops_host.mlx_nax_sdpa;
    try std.testing.expectEqual(ops_host.mlx_nax_gemm.DispatchKind.thin, ops_host.mlx_nax_gemm.selectKind(17724, 32, 2048, true));
    try std.testing.expectEqual(ops_host.mlx_nax_gemm.DispatchKind.splitk, ops_host.mlx_nax_gemm.selectKind(8, 256, 2048, false));
    try std.testing.expectEqual(ops_host.mlx_nax_gemm.DispatchKind.fused, ops_host.mlx_nax_gemm.selectKind(17724, 256, 2048, false));
    try std.testing.expect(ops_host.mlx_nax_sdpa.supportsFullNax(256));
    try std.testing.expect(ops_host.mlx_nax_sdpa.supportsFullNax(128));
    try std.testing.expect(ops_host.mlx_nax_sdpa.supportsFullNax(64));
    try std.testing.expect(!ops_host.mlx_nax_sdpa.supportsFullNax(96));
}

test "#858 PR 3: DeviceInfo.skuTier unifies mlx_nax_gemm, mlx_nax_qmm, mlx_nax_sdpa, and mlx SDPA 2-pass" {
    const Case = struct {
        name: []const u8,
        want_sku: qs.capability.SkuTier,
        want_gemm: ops_host.mlx_nax_gemm.DeviceClass,
        want_qmm: ops_host.mlx_nax_qmm.DeviceClass,
        want_sdpa_tgs: u32,
        want_2pass_1024: bool,
        want_2pass_blocks_16k: u32,
    };
    const cases = [_]Case{
        .{ .name = "Apple M5 Ultra", .want_sku = .ultra, .want_gemm = .ultra, .want_qmm = .ultra, .want_sdpa_tgs = 320, .want_2pass_1024 = true, .want_2pass_blocks_16k = 512 },
        .{ .name = "Apple M5 Max", .want_sku = .max, .want_gemm = .max_or_pro, .want_qmm = .max, .want_sdpa_tgs = 320, .want_2pass_1024 = true, .want_2pass_blocks_16k = 256 },
        .{ .name = "Apple M4 Pro", .want_sku = .pro, .want_gemm = .max_or_pro, .want_qmm = .pro, .want_sdpa_tgs = 320, .want_2pass_1024 = false, .want_2pass_blocks_16k = 64 },
        .{ .name = "Apple M4", .want_sku = .base, .want_gemm = .base, .want_qmm = .base, .want_sdpa_tgs = 160, .want_2pass_1024 = false, .want_2pass_blocks_16k = 64 },
    };

    for (cases) |tc| {
        // 1. Observation-backed DeviceInfo (real Metal & plugin path).
        var obs: qs.qd_observe.QdObservation = .{};
        obs.setName(tc.name);
        const info_obs = qs.DeviceInfo.fromMetalObservation(obs);
        try std.testing.expectEqual(tc.want_sku, info_obs.skuTier());
        try std.testing.expectEqual(tc.want_gemm, ops_host.mlx_nax_gemm.detectDeviceClassFromInfo(info_obs));
        try std.testing.expectEqual(tc.want_qmm, ops_host.mlx_nax_qmm.detectDeviceClassFromInfo(info_obs));
        try std.testing.expectEqual(tc.want_sdpa_tgs, ops_host.mlx_sdpa_stock.targetTgsForInfo(info_obs));
        try std.testing.expectEqual(tc.want_2pass_1024, ops_host.mlx_sdpa_stock.stockShouldUseSdpa2Pass(ops_host.mlx_sdpa_stock.stockArchChar(info_obs), 8, 8, 1, 1024, -1, false));
        try std.testing.expectEqual(tc.want_2pass_blocks_16k, ops_host.mlx_sdpa_stock.stockSdpa2PassBlocks(ops_host.mlx_sdpa_stock.stockArchChar(info_obs), 8, 1, 16384, -1, false));

        // 2. Name-only DeviceInfo fallback (headless mock path) agrees identically.
        var info_nm: qs.DeviceInfo = .{ .backend = .metal };
        @memcpy(info_nm.name_buf[0..tc.name.len], tc.name);
        info_nm.name_len = tc.name.len;
        try std.testing.expectEqual(tc.want_sku, info_nm.skuTier());
        try std.testing.expectEqual(tc.want_gemm, ops_host.mlx_nax_gemm.detectDeviceClassFromInfo(info_nm));
        try std.testing.expectEqual(tc.want_qmm, ops_host.mlx_nax_qmm.detectDeviceClassFromInfo(info_nm));
        try std.testing.expectEqual(tc.want_sdpa_tgs, ops_host.mlx_sdpa_stock.targetTgsForInfo(info_nm));
        try std.testing.expectEqual(tc.want_2pass_1024, ops_host.mlx_sdpa_stock.stockShouldUseSdpa2Pass(ops_host.mlx_sdpa_stock.stockArchChar(info_nm), 8, 8, 1, 1024, -1, false));
        try std.testing.expectEqual(tc.want_2pass_blocks_16k, ops_host.mlx_sdpa_stock.stockSdpa2PassBlocks(ops_host.mlx_sdpa_stock.stockArchChar(info_nm), 8, 1, 16384, -1, false));
    }
}

fn sdpaTestDeviceInfo(name: []const u8, arch: []const u8, nax: bool) qs.backend.DeviceInfo {
    var info: qs.backend.DeviceInfo = .{
        .backend = .metal,
        .matrix_accel = if (nax) .apple_nax else .apple_simdgroup,
    };
    const nlen = @min(name.len, info.name_buf.len);
    @memcpy(info.name_buf[0..nlen], name[0..nlen]);
    info.name_len = nlen;
    const alen = @min(arch.len, info.arch_name_buf.len);
    @memcpy(info.arch_name_buf[0..alen], arch[0..alen]);
    info.arch_name_len = alen;
    info.observation.setName(name);
    info.observation.setArchName(arch);
    return info;
}

test "mlx_sdpa_stock (#1302, #1345): single-owner stockSdpaChoice + plan + full branch matrix" {
    const stock = ops_host.mlx_sdpa_stock;
    const Plan = stock.StockSdpaPlan;

    // 1. visible_keys (`scaled_dot_product_attention.cpp:712-718`, owned by `mlx_sdpa_stock.stockVisibleKeys`)
    try std.testing.expectEqual(@as(u32, 4096), stock.stockVisibleKeys(4096, 1, -1, false));
    try std.testing.expectEqual(@as(u32, 512), stock.stockVisibleKeys(4096, 1, 256, false));
    try std.testing.expectEqual(@as(u32, 259), stock.stockVisibleKeys(4096, 4, 256, true));
    try std.testing.expectEqual(@as(u32, 515), stock.stockVisibleKeys(4096, 4, 256, false));

    const m5_max = sdpaTestDeviceInfo("Apple M5 Max", "applegpu_g17s", true);
    const m5_base = sdpaTestDeviceInfo("Apple M5", "applegpu_g17g", true);
    const m4_max = sdpaTestDeviceInfo("Apple M4 Max", "applegpu_g16s", false);
    const m3_ultra = sdpaTestDeviceInfo("Apple M3 Ultra", "applegpu_g15d", false);
    const pv_gpu = sdpaTestDeviceInfo("Apple Paravirtual device", "", false);

    // 2. 2-pass blocks (single owner `mlx_sdpa_stock.stockSdpa2PassBlocks`)
    try std.testing.expectEqual(@as(u32, 64), stock.stockSdpa2PassBlocks('s', 4, 1, 4099, -1, false));
    try std.testing.expectEqual(@as(u32, 128), stock.stockSdpa2PassBlocks('s', 5, 1, 4099, -1, false));
    try std.testing.expectEqual(@as(u32, 64), stock.stockSdpa2PassBlocks('g', 4, 3, 4099, -1, false));
    try std.testing.expectEqual(@as(u32, 32), stock.stockSdpa2PassBlocks('g', 2, 1, 4099, -1, false));
    try std.testing.expectEqual(@as(u32, 128), stock.stockSdpa2PassBlocks('d', 3, 1, 4096, -1, true));
    try std.testing.expectEqual(@as(u32, 128), stock.stockSdpa2PassBlocks('d', 7, 1, 4096, -1, true));
    try std.testing.expectEqual(@as(u32, 512), stock.stockSdpa2PassBlocks('d', 7, 1, 16384, -1, true));
    try std.testing.expectEqual(@as(u32, 512), stock.stockSdpa2PassBlocks('d', 8, 1, 16384, -1, true));

    const base_shape: stock.StockSdpaShape = .{
        .B = 1,
        .H = 24,
        .kvH = 8,
        .qL = 1,
        .kL = 512,
        .D = 128,
        .V_D = 128,
        .dtype = .float16,
    };

    // 3. Llama 3.2 1-pass & 2-pass
    {
        const p = stock.plan(m5_max, base_shape, .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_1pass, std.meta.activeTag(p));
        try std.testing.expect(!p.vector_1pass.csl);
    }
    {
        var sh = base_shape;
        sh.kL = 4099;
        const p = stock.plan(m5_max, sh, .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_2pass, std.meta.activeTag(p));
        try std.testing.expectEqual(@as(u32, 64), p.vector_2pass.blocks);
    }
    // 4. Windowed SK=4096, w=256 -> visibleKeys=512 < 1024 -> 1-pass!
    {
        var sh = base_shape;
        sh.H = 2;
        sh.kvH = 2;
        sh.kL = 4096;
        const p = stock.plan(m5_max, sh, .{ .window_size = 256 });
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_1pass, std.meta.activeTag(p));
    }
    // 5. Paravirtual (arch_gen=0 < 15 -> max_vector_rows=8) SQ=3, gqa=4 -> rows=12 > 8 -> split_steel!
    //    Whereas SQ=2, gqa=4 -> rows=8 <= 8 -> vector_2pass with blocks=64 and csl=true!
    {
        var sh = base_shape;
        sh.H = 8;
        sh.kvH = 2;
        sh.qL = 3;
        sh.kL = 4099;
        const p_split = stock.plan(pv_gpu, sh, .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(Plan).split_steel, std.meta.activeTag(p_split));

        sh.qL = 2;
        const p_vec2 = stock.plan(pv_gpu, sh, .{ .is_causal = true });
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_2pass, std.meta.activeTag(p_vec2));
        try std.testing.expectEqual(@as(u32, 64), p_vec2.vector_2pass.blocks);
        try std.testing.expect(p_vec2.vector_2pass.csl);
    }
    // 6. Split NAX on M5, split Steel on non-NAX M4 HKV>1, unfused on non-NAX HKV==1
    {
        var sh = base_shape;
        sh.H = 16;
        sh.kvH = 2;
        sh.qL = 6;
        sh.kL = 256;
        try std.testing.expectEqual(std.meta.Tag(Plan).split_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        try std.testing.expectEqual(std.meta.Tag(Plan).split_steel, std.meta.activeTag(stock.plan(m4_max, sh, .{ .is_causal = true })));
        sh.H = 8;
        sh.kvH = 1;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m4_max, sh, .{ .is_causal = true })));
    }
    // 7. Sinks with SQ*gqa > 32 -> unfused (never vector!)
    {
        var sh = base_shape;
        sh.H = 16;
        sh.kvH = 2;
        sh.qL = 6;
        sh.kL = 64;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true, .has_sinks = true })));
    }
    // 8. Masked prefill SQ=16 -> full_nax on M5, full_steel on non-NAX
    {
        var sh = base_shape;
        sh.qL = 16;
        sh.kL = 64;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .has_arr_mask = true })));
        try std.testing.expectEqual(std.meta.Tag(Plan).full_steel, std.meta.activeTag(stock.plan(m4_max, sh, .{ .has_arr_mask = true })));
    }
    // 9. D=72 prefill -> full_steel even on NAX; D=192 -> unfused; D=256 f16 SQ=512 BH=8 -> full_nax, f32 SQ=512 -> unfused, f32 SQ=1024 -> full_nax
    {
        var sh = base_shape;
        sh.qL = 41;
        sh.kL = 67;
        sh.D = 72;
        sh.V_D = 72;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_steel, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        sh.D = 192;
        sh.V_D = 192;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        sh.D = 256;
        sh.V_D = 256;
        sh.H = 8;
        sh.kvH = 2;
        sh.qL = 512;
        sh.kL = 512;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        sh.dtype = .float32;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        sh.qL = 1024;
        sh.kL = 1024;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
    }
    // 10. force_fused with SQ > SK causal -> refuse_force_fused; CPU stream -> unfused (or refuse_force_fused)
    {
        var sh = base_shape;
        sh.qL = 32;
        sh.kL = 16;
        try std.testing.expectEqual(std.meta.Tag(Plan).refuse_force_fused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true, .force_fused = true })));
        sh.qL = 16;
        sh.kL = 16;
        try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_gpu_stream = false })));
        try std.testing.expectEqual(std.meta.Tag(Plan).refuse_force_fused, std.meta.activeTag(stock.plan(m5_max, sh, .{ .force_fused = true, .is_gpu_stream = false })));
    }
    // 11. pad96 (f16/bf16 D=72/80 qL=kL=512 non-causal on NAX) -> .full_nax_pad96 (#1468 Row 5).
    {
        stock.resetSdpaStockUnavailableCounts();
        var sh = base_shape;
        sh.H = 8;
        sh.kvH = 8;
        sh.qL = 512;
        sh.kL = 512;
        sh.D = 80;
        sh.V_D = 80;
        sh.dtype = .float16;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax_pad96, std.meta.activeTag(stock.plan(m5_max, sh, .{})));
        sh.D = 72;
        sh.V_D = 72;
        sh.dtype = .bfloat16;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax_pad96, std.meta.activeTag(stock.plan(m5_max, sh, .{})));
        try std.testing.expectEqual(@as(u64, 0), stock.sdpaStockUnavailableCount(.full_nax_pad96));
    }
    // 12. Asymmetric (96, 64) and (192, 128) head sizes (#1468 Row 5).
    {
        var sh = base_shape;
        sh.H = 8;
        sh.kvH = 4;
        sh.qL = 1;
        sh.kL = 128;
        sh.D = 192;
        sh.V_D = 128;
        sh.dtype = .bfloat16;
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_1pass, std.meta.activeTag(stock.plan(m5_max, sh, .{})));
        sh.kL = 2048;
        try std.testing.expectEqual(std.meta.Tag(Plan).vector_2pass, std.meta.activeTag(stock.plan(m5_max, sh, .{})));
        sh.D = 96;
        sh.V_D = 64;
        sh.qL = 32;
        sh.kL = 64;
        try std.testing.expectEqual(std.meta.Tag(Plan).full_nax, std.meta.activeTag(stock.plan(m5_max, sh, .{ .is_causal = true })));
        try std.testing.expectEqual(std.meta.Tag(Plan).full_steel, std.meta.activeTag(stock.plan(m4_max, sh, .{ .is_causal = true })));
    }
    // 13. Exhaustive Cartesian branch matrix: single-pass `plan` MUST agree 1:1 with Stock MLX
    //     Layer-1 (`forceFusedRefusalReason` + `stockSdpaChoice`) across every device, dtype,
    //     head dim pair, GQA ratio, qL, kL, mask/causal/sinks/window/force_fused/tf32 combination.
    {
        const devs = [_]qs.device.DeviceInfo{ m5_max, m5_base, m4_max, m3_ultra, pv_gpu };
        const dts = [_]qs.DType{ .float16, .bfloat16, .float32 };
        const dims = [_][2]u32{
            .{ 32, 32 },   .{ 64, 64 },   .{ 72, 72 },   .{ 80, 80 },
            .{ 96, 96 },   .{ 96, 64 },   .{ 128, 128 }, .{ 192, 192 },
            .{ 192, 128 }, .{ 256, 256 }, .{ 512, 512 },
        };
        const heads = [_][2]u32{ .{ 4, 4 }, .{ 8, 2 }, .{ 16, 2 }, .{ 8, 1 } };
        const q_lens = [_]u32{ 1, 2, 6, 12, 512, 1024, 2048 };
        const k_lens = [_]u32{ 8, 64, 128, 512, 1024, 2048, 8192 };
        const mode_opts = [_]struct { causal: bool, mask: bool, sinks: bool, win: i32, ff: bool, tf32: bool }{
            .{ .causal = false, .mask = false, .sinks = false, .win = -1, .ff = false, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = false, .win = -1, .ff = false, .tf32 = true },
            .{ .causal = false, .mask = true, .sinks = false, .win = -1, .ff = false, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = true, .win = -1, .ff = false, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = false, .win = 256, .ff = false, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = false, .win = -1, .ff = true, .tf32 = true },
            .{ .causal = true, .mask = false, .sinks = false, .win = -1, .ff = false, .tf32 = false },
        };
        for (devs) |dev_i| {
            for (dts) |dt| {
                for (dims) |dm| {
                    for (heads) |hd| {
                        for (q_lens) |ql| {
                            for (k_lens) |kl| {
                                const sh: stock.StockSdpaShape = .{
                                    .B = 1,
                                    .H = hd[0],
                                    .kvH = hd[1],
                                    .qL = ql,
                                    .kL = kl,
                                    .D = dm[0],
                                    .V_D = dm[1],
                                    .dtype = dt,
                                };
                                for (mode_opts) |mo| {
                                    const p = stock.plan(dev_i, sh, .{
                                        .is_causal = mo.causal,
                                        .has_arr_mask = mo.mask,
                                        .has_sinks = mo.sinks,
                                        .window_size = mo.win,
                                        .force_fused = mo.ff,
                                        .enable_tf32 = mo.tf32,
                                        .is_gpu_stream = true,
                                    });
                                    const has_mask = mo.causal or mo.mask;
                                    if (mo.ff) {
                                        if (stock.forceFusedRefusalReason(dev_i, sh, has_mask, mo.mask, mo.causal, mo.sinks, mo.win, false, mo.tf32)) |reason| {
                                            try std.testing.expectEqual(std.meta.Tag(Plan).refuse_force_fused, std.meta.activeTag(p));
                                            try std.testing.expectEqualStrings(reason, p.refuse_force_fused);
                                            continue;
                                        }
                                    }
                                    const ch = stock.stockSdpaChoice(dev_i, sh, has_mask, mo.mask, mo.causal, mo.sinks, mo.win, false, mo.ff, mo.tf32);
                                    switch (ch) {
                                        .unfused => try std.testing.expectEqual(std.meta.Tag(Plan).unfused, std.meta.activeTag(p)),
                                        .split_nax => try std.testing.expect(std.meta.activeTag(p) == .split_nax or (std.meta.activeTag(p) == .unavailable and p.unavailable == .split_nax)),
                                        .split_metal => try std.testing.expect(std.meta.activeTag(p) == .split_steel or (std.meta.activeTag(p) == .unavailable and p.unavailable == .split_metal)),
                                        .vector_2pass => try std.testing.expect(std.meta.activeTag(p) == .vector_2pass or (std.meta.activeTag(p) == .unavailable and p.unavailable == .vector_2pass)),
                                        .vector => try std.testing.expect(std.meta.activeTag(p) == .vector_1pass or (std.meta.activeTag(p) == .unavailable and p.unavailable == .vector)),
                                        .full_nax => try std.testing.expect(std.meta.activeTag(p) == .full_nax or (std.meta.activeTag(p) == .unavailable and p.unavailable == .full_nax)),
                                        .full_steel => try std.testing.expect(std.meta.activeTag(p) == .full_steel or (std.meta.activeTag(p) == .unavailable and p.unavailable == .full_steel)),
                                        .full_blocked_d512 => try std.testing.expect(std.meta.activeTag(p) == .full_blocked_d512 or (std.meta.activeTag(p) == .unavailable and p.unavailable == .full_blocked_d512)),
                                        .full_nax_pad96 => try std.testing.expect(std.meta.activeTag(p) == .full_nax_pad96 or (std.meta.activeTag(p) == .unavailable and p.unavailable == .full_nax_pad96)),
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
