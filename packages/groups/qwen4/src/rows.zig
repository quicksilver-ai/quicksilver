// SPDX-License-Identifier: Apache-2.0
//! Single-source 29-row Qwen4 class-A + FUS-4 acceptance suite parameterized by `Runner`
//! (`harness.ParityRunner` for `qwen4-fus-parity`, `BenchRunner` for `qwen4-fus-bench`).
//!
//! Covers all 26 class-A rows from `davidtai/llm-test-infra#16` (`470993c`) plus the 3 FUS-4
//! NAX fused GEMM rows (`LIN-02`, `LIN-04`, `MOE-11`):
//!   - 24 non-`.mlx` rows running copied bespoke Metal controls AND Quicksilver candidates
//!     (real DAG candidates for FUS-4 `LIN-02`/`LIN-03`/`LIN-04`/`MOE-11`; explicit
//!     `candidate_stub` until each FUS-2 PR swaps in its DAG kernel) through
//!     Quicksilver's `PipelineCache` + `Encoder` (zero MLX at build or run time).
//!   - 5 `.mlx`-order rows (`DRF-01`, `DRF-02`, `DRF-10`, `DRF-11`, `MTP-01`) + `MOE-02/gemv`
//!     remain listed in `ALL_CLASS_A_IDS` / `QWEN4_FUS_MISSING` until `#525` wires the
//!     independent stock MLX wheel oracle (no placeholder skip tests).

const std = @import("std");
const qs = @import("quicksilver");
const h = @import("harness.zig");
const ctl = @import("controls.zig");
const cand1b = @import("candidates_pr1b.zig");
const pr2 = @import("candidates_pr2.zig");
const pr3a = @import("candidates_pr3a.zig");
const pr3b = @import("candidates_pr3b.zig");

pub fn Rows(comptime Runner: type) type {
    // Parity tests both `.normal` and `.wide` dynamic ranges (0-ULP bit-exactness, ~8s total).
    // Bench times `.normal` once per served shape (same GPU work, halves wall time under budget).
    const PARITY_DISTS = [_]h.Dist{ .normal, .wide };
    const BENCH_DISTS = [_]h.Dist{.normal};
    const active_dists: []const h.Dist = if (Runner.is_bench) &BENCH_DISTS else &PARITY_DISTS;

    return struct {
        // ── 1. EPI-01: attnGateMulRot ────────────────────────────────────────
        pub fn runEpi01(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("EPI-01");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;

            inline for ([_]struct { owner_tag: []const u8, m_rows: i32, h_count: i32, q_stride: i32 }{
                .{ .owner_tag = "M1", .m_rows = 1, .h_count = 16, .q_stride = 9856 },
                .{ .owner_tag = "M8", .m_rows = 8, .h_count = 16, .q_stride = 9856 },
                .{ .owner_tag = "M16", .m_rows = 16, .h_count = 16, .q_stride = 9856 },
                .{ .owner_tag = "M32", .m_rows = 32, .h_count = 16, .q_stride = 9856 },
                .{ .owner_tag = "M5_H12_S6400", .m_rows = 5, .h_count = 12, .q_stride = 6400 },
            }) |sh| {
                const m_rows = sh.m_rows;
                const h_count = sh.h_count;
                const q_stride = sh.q_stride;
                const owner = comptime cand1b.fus2Pr1bOwner("EPI-01", sh.owner_tag);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var attn_out = try h.makeBf16(&qctx, &.{ 1, h_count, m_rows, 256 }, 0xE01_0000 +% seed_idx * 17, dist);
                    defer attn_out.deinit();
                    var q_proj = try h.makeBf16(&qctx, &.{ 1, m_rows, q_stride }, 0xE01_9000 +% seed_idx * 31, dist);
                    defer q_proj.deinit();
                    var out_a = try h.allocZeroOut(&qctx, &.{ m_rows, h_count * 256 }, .bfloat16);
                    defer out_a.deinit();
                    var out_b = try h.allocZeroOut(&qctx, &.{ m_rows, h_count * 256 }, .bfloat16);
                    defer out_b.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        attn: qs.Tensor,
                        qp: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        h_c: i32,
                        m: i32,
                        qs_s: i32,

                        fn runA(self: *@This()) anyerror!void {
                            try h.submitOne(self.q, self, struct {
                                fn enc(p: *@This().Self, e: *qs.Encoder) anyerror!void {
                                    try ctl.launchAttnGateMulRot(p.alloc, p.q.dev, &p.q.pipelines, e, p.attn, p.qp, p.oa.tensor, p.h_c, p.m, p.qs_s);
                                }
                                const Self = @TypeOf(self.*);
                            }.enc);
                        }
                        fn runB(self: *@This()) anyerror!void {
                            try h.submitOne(self.q, self, struct {
                                fn enc(s: *@This().Self, e: *qs.Encoder) anyerror!void {
                                    if (comptime owner == .fused_dag) {
                                        try cand1b.launchEpi01(s.q.dev, &s.q.pipelines, e, s.attn, s.qp, s.ob.tensor, s.h_c, s.m, s.qs_s);
                                    } else {
                                        try ctl.launchAttnGateMulRot(s.alloc, s.q.dev, &s.q.pipelines, e, s.attn, s.qp, s.ob.tensor, s.h_c, s.m, s.qs_s);
                                    }
                                }
                                const Self = @TypeOf(self.*);
                            }.enc);
                        }
                        fn check(self: *@This()) h.BitCmp {
                            return h.compareTensorsBitExact(self.oa, self.ob);
                        }
                    };
                    var c: Ctx = .{
                        .alloc = allocator,
                        .q = &qctx,
                        .attn = attn_out.tensor,
                        .qp = q_proj.tensor,
                        .oa = out_a,
                        .ob = out_b,
                        .h_c = h_count,
                        .m = m_rows,
                        .qs_s = q_stride,
                    };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "EPI-01/M{d}_H{d}_S{d}_{s}", .{ m_rows, h_count, q_stride, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("EPI-01");
        }

        // ── 2. LIN-01: rotateH8X + gemvH8PreRotated (served FAST=4) ──────────
        pub const Lin01Part = enum { all, rotate, gemv };

        pub fn runLin01(allocator: std.mem.Allocator) !void {
            try runLin01Part(allocator, .all);
        }

        pub fn runLin01Part(allocator: std.mem.Allocator, comptime part: Lin01Part) !void {
            if (comptime part == .all) {
                try Runner.beginRow("LIN-01");
            } else if (comptime part == .rotate) {
                try Runner.beginRowSlice("LIN-01-rot", "LIN-01", "LIN-01/rotate_");
            } else {
                try Runner.beginRowSlice("LIN-01-gemv", "LIN-01", "LIN-01/gemv_");
            }
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;

            // Part A: rotateH8X at served K in {1024, 2048, 4096}, M in {1, 8, 16}
            if (comptime part != .gemv) {
                inline for (.{
                .{ .k = @as(i32, 1024), .m = @as(i32, 1), .otag = "rotate_M1_K1024" },
                .{ .k = @as(i32, 1024), .m = @as(i32, 8), .otag = "rotate_M8_K1024" },
                .{ .k = @as(i32, 1024), .m = @as(i32, 16), .otag = "rotate_M16_K1024" },
                .{ .k = @as(i32, 2048), .m = @as(i32, 1), .otag = "rotate_M1_K2048" },
                .{ .k = @as(i32, 2048), .m = @as(i32, 8), .otag = "rotate_M8_K2048" },
                .{ .k = @as(i32, 2048), .m = @as(i32, 16), .otag = "rotate_M16_K2048" },
                .{ .k = @as(i32, 4096), .m = @as(i32, 1), .otag = "rotate_M1_K4096" },
                .{ .k = @as(i32, 4096), .m = @as(i32, 8), .otag = "rotate_M8_K4096" },
                .{ .k = @as(i32, 4096), .m = @as(i32, 16), .otag = "rotate_M16_K4096" },
            }) |rs| {
                const owner = comptime pr3a.fus2Pr3aOwner("LIN-01", rs.otag);
                const k_dim = rs.k;
                const m_rows = rs.m;
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var x = try h.makeBf16(&qctx, &.{ m_rows, k_dim }, 0x101_0000 +% seed_idx * 17, dist);
                    defer x.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ m_rows, k_dim }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ m_rows, k_dim }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        x: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        m: i32,
                        k: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchRotateH8X(p.alloc, p.q.dev, &p.q.pipelines, e, p.x, p.oa.tensor, p.m, p.k);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr3a.launchDagLin01Rotate(@intCast(k_dim), p.q.dev, &p.q.pipelines, e, p.x, p.ob.tensor, @intCast(p.m));
                            } else {
                                try ctl.launchRotateH8X(p.alloc, p.q.dev, &p.q.pipelines, e, p.x, p.ob.tensor, p.m, p.k);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .x = x.tensor, .oa = oa, .ob = ob, .m = m_rows, .k = k_dim };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "LIN-01/rotate_M{d}_K{d}_{s}", .{ m_rows, k_dim, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            }

            // Part B: gemvH8PreRotated at all served Qwen4 shapes under FAST=4
            if (comptime part != .rotate) {
                inline for (.{
                .{ .tag = "qkvi_b256f", .otag = "qkvi_b256f_M1", .m = @as(i32, 1), .n = @as(i32, 9856), .k = @as(i32, 2048), .row_scale = false },
                .{ .tag = "qkvi_b256f", .otag = "qkvi_b256f_M8", .m = @as(i32, 8), .n = @as(i32, 9856), .k = @as(i32, 2048), .row_scale = false },
                .{ .tag = "qkvi_b256f", .otag = "qkvi_b256f_M16", .m = @as(i32, 16), .n = @as(i32, 9856), .k = @as(i32, 2048), .row_scale = false },
                .{ .tag = "qkvz_b256f", .otag = "qkvz_b256f_M1", .m = @as(i32, 1), .n = @as(i32, 12288), .k = @as(i32, 2048), .row_scale = false },
                .{ .tag = "qkvz_b256f", .otag = "qkvz_b256f_M8", .m = @as(i32, 8), .n = @as(i32, 12288), .k = @as(i32, 2048), .row_scale = false },
                .{ .tag = "qkvz_b256f", .otag = "qkvz_b256f_M16", .m = @as(i32, 16), .n = @as(i32, 12288), .k = @as(i32, 2048), .row_scale = false },
                .{ .tag = "oproj_b256f", .otag = "oproj_b256f_M1", .m = @as(i32, 1), .n = @as(i32, 2048), .k = @as(i32, 4096), .row_scale = false },
                .{ .tag = "oproj_b256f", .otag = "oproj_b256f_M8", .m = @as(i32, 8), .n = @as(i32, 2048), .k = @as(i32, 4096), .row_scale = false },
                .{ .tag = "oproj_b256f", .otag = "oproj_b256f_M16", .m = @as(i32, 16), .n = @as(i32, 2048), .k = @as(i32, 4096), .row_scale = false },
                .{ .tag = "oproj_rf", .otag = "oproj_rf_M1", .m = @as(i32, 1), .n = @as(i32, 2048), .k = @as(i32, 4096), .row_scale = true },
                .{ .tag = "oproj_rf", .otag = "oproj_rf_M8", .m = @as(i32, 8), .n = @as(i32, 2048), .k = @as(i32, 4096), .row_scale = true },
                .{ .tag = "ple_kv_b256f", .otag = "ple_kv_b256f_M1", .m = @as(i32, 1), .n = @as(i32, 10240), .k = @as(i32, 1024), .row_scale = false },
                .{ .tag = "ple_kv_b256f", .otag = "ple_kv_b256f_M8", .m = @as(i32, 8), .n = @as(i32, 10240), .k = @as(i32, 1024), .row_scale = false },
                .{ .tag = "ple_kv_b256f", .otag = "ple_kv_b256f_M16", .m = @as(i32, 16), .n = @as(i32, 10240), .k = @as(i32, 1024), .row_scale = false },
                .{ .tag = "mtp_fc_b256f", .otag = "mtp_fc_b256f_M1", .m = @as(i32, 1), .n = @as(i32, 2048), .k = @as(i32, 2048), .row_scale = false },
                .{ .tag = "mtp_fc_b256f", .otag = "mtp_fc_b256f_M2", .m = @as(i32, 2), .n = @as(i32, 2048), .k = @as(i32, 2048), .row_scale = false },
            }) |gs| {
                const owner = comptime pr3a.fus2Pr3aOwner("LIN-01", gs.otag);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var xr = try h.makeBf16(&qctx, &.{ gs.m, gs.k }, 0x101_5000 +% seed_idx * 19, dist);
                    defer xr.deinit();
                    var wq = try h.makeInt8(&qctx, &.{ gs.n, gs.k }, 0x101_7000 +% seed_idx * 23);
                    defer wq.deinit();
                    var ws = if (gs.row_scale)
                        try h.makePositiveScaleF32(&qctx, &.{gs.n}, 0x101_9000 +% seed_idx * 29, dist)
                    else
                        try h.makePositiveScaleF32(&qctx, &.{ @divExact(gs.k, 256), gs.n }, 0x101_9000 +% seed_idx * 29, dist);
                    defer ws.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ gs.m, gs.n }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ gs.m, gs.n }, .bfloat16);
                    defer ob.deinit();

                    const nsg: i32 = if (gs.n <= 512) 2 else 4;
                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        xr: qs.Tensor,
                        wq: qs.Tensor,
                        ws: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        m: i32,
                        n: i32,
                        k: i32,
                        nsg: i32,
                        row_scale: bool,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchGemvH8PreRotatedServed(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.wq, p.ws, p.oa.tensor, p.m, p.n, p.k, p.nsg, p.row_scale);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr3a.launchDagLin01Gemv(@intCast(gs.m), @intCast(gs.n), @intCast(gs.k), gs.row_scale, p.q.dev, &p.q.pipelines, e, p.xr, p.wq, p.ws, p.ob.tensor);
                            } else {
                                try ctl.launchGemvH8PreRotatedServed(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.wq, p.ws, p.ob.tensor, p.m, p.n, p.k, p.nsg, p.row_scale);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .xr = xr.tensor, .wq = wq.tensor, .ws = ws.tensor, .oa = oa, .ob = ob, .m = gs.m, .n = gs.n, .k = gs.k, .nsg = nsg, .row_scale = gs.row_scale };
                    var kbuf: [112]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "LIN-01/gemv_{s}_M{d}_N{d}_K{d}_fast4_{s}", .{ gs.tag, gs.m, gs.n, gs.k, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, if (gs.row_scale) "hint8_rf" else "hint8_b256f", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, if (gs.row_scale) "hint8_rf" else "hint8_b256f", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            }
            if (comptime part == .all) {
                try Runner.endRow("LIN-01");
            } else if (comptime part == .rotate) {
                try Runner.endRowSlice("LIN-01", "LIN-01/rotate_");
            } else {
                try Runner.endRowSlice("LIN-01", "LIN-01/gemv_");
            }
        }

        // ── 3. LIN-03: gemvW8a16B256PreRotated (NAX MPP) ─────────────────────
        pub fn runLin03(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("LIN-03");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;
            inline for (.{
                .{ .tag = "qkvi", .owner_tag = "qkvi_M16", .m = 16, .n = 9856, .k = 2048 },
                .{ .tag = "qkvi", .owner_tag = "qkvi_M32", .m = 32, .n = 9856, .k = 2048 },
                .{ .tag = "qkvz", .owner_tag = "qkvz_M16", .m = 16, .n = 12288, .k = 2048 },
                .{ .tag = "qkvz", .owner_tag = "qkvz_M32", .m = 32, .n = 12288, .k = 2048 },
                .{ .tag = "oproj", .owner_tag = "oproj_M16", .m = 16, .n = 2048, .k = 4096 },
                .{ .tag = "oproj", .owner_tag = "oproj_M32", .m = 32, .n = 2048, .k = 4096 },
                .{ .tag = "tail", .owner_tag = "tail_M19", .m = 19, .n = 300, .k = 512 },
            }) |sh| {
                const owner = comptime ctl.fus4Owner("LIN-03", sh.owner_tag);
                const bn: i32 = if (sh.n <= 4096) 32 else 64;
                const ks: i32 = if (sh.n <= 4096) 4 else 2;
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var xr = try h.makeBf16(&qctx, &.{ sh.m, sh.k }, 0x103_0000 +% seed_idx * 17, dist);
                    defer xr.deinit();
                    var wq = try h.makeInt8(&qctx, &.{ sh.n, sh.k }, 0x103_4000 +% seed_idx * 23);
                    defer wq.deinit();
                    var ws = try h.makePositiveScaleF32(&qctx, &.{ @divExact(sh.k, 256), sh.n }, 0x103_8000 +% seed_idx * 29, dist);
                    defer ws.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ sh.m, sh.n }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ sh.m, sh.n }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        xr: qs.Tensor,
                        wq: qs.Tensor,
                        ws: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        m: i32,
                        n: i32,
                        k: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchGemvW8a16B256PreRotated(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.wq, p.ws, p.oa.tensor, p.m, p.n);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .matmul_core) {
                                try ctl.launchDagLin03(p.q.dev, &p.q.pipelines, e, p.xr, p.wq, p.ws, p.ob.tensor, @intCast(p.m), @intCast(p.n), @intCast(p.k));
                            } else {
                                try ctl.launchGemvW8a16B256PreRotated(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.wq, p.ws, p.ob.tensor, p.m, p.n);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encA);
                        }
                        fn runB(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encB);
                        }
                        fn check(p: *@This()) h.BitCmp {
                            return h.compareTensorsBitExact(p.oa, p.ob);
                        }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .xr = xr.tensor, .wq = wq.tensor, .ws = ws.tensor, .oa = oa, .ob = ob, .m = sh.m, .n = sh.n, .k = sh.k };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "LIN-03/{s}_M{d}_N{d}_K{d}_bn{d}_ks{d}_{s}", .{ sh.tag, sh.m, sh.n, sh.k, bn, ks, dist.tag() });
                    if (comptime owner == .matmul_core) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("LIN-03");
        }

        // ── 3b. LIN-02: served gemmI8NarrowB256F / BlkMajorXs (16xBN NSG=4 WS_BLK_MAJOR=1) ─
        pub fn runLin02(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("LIN-02");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;
            inline for (.{
                .{ .tag = "gdn_qkvz", .m = 32, .n = 12288, .k = 2048, .xs_bm = false },
                .{ .tag = "q_proj", .m = 32, .n = 9856, .k = 2048, .xs_bm = false },
                .{ .tag = "o_proj", .m = 32, .n = 2048, .k = 4096, .xs_bm = false },
                .{ .tag = "narrow_m24_xsbm", .m = 24, .n = 4096, .k = 2048, .xs_bm = true },
                .{ .tag = "o_proj_m19_xsbm", .m = 19, .n = 2048, .k = 4096, .xs_bm = true },
            }) |sh| {
                const owner = comptime ctl.fus4Owner("LIN-02", sh.tag);
                const nb: i32 = @divExact(sh.k, 256);
                const bn: i32 = if (sh.n <= 2048) 32 else 64;
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var xq = try h.makeInt8(&qctx, &.{ sh.m, sh.k }, 0x102_0000 +% seed_idx * 17);
                    defer xq.deinit();
                    var wq = try h.makeInt8(&qctx, &.{ sh.n, sh.k }, 0x102_2000 +% seed_idx * 19);
                    defer wq.deinit();
                    var xs = if (sh.xs_bm)
                        try h.makePositiveScaleF32(&qctx, &.{ nb, sh.m }, 0x102_4000 +% seed_idx * 23, dist)
                    else
                        try h.makePositiveScaleF32(&qctx, &.{ sh.m, nb }, 0x102_4000 +% seed_idx * 23, dist);
                    defer xs.deinit();
                    var ws = try h.makePositiveScaleF32(&qctx, &.{ nb, sh.n }, 0x102_6000 +% seed_idx * 29, dist);
                    defer ws.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ sh.m, sh.n }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ sh.m, sh.n }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        xq: qs.Tensor,
                        wq: qs.Tensor,
                        xs: qs.Tensor,
                        ws: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        m: i32,
                        n: i32,
                        k: i32,
                        xs_bm: bool,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchGemmI8NarrowB256F(p.alloc, p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.oa.tensor, p.m, p.n, p.xs_bm);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .matmul_core) {
                                try ctl.launchDagLin02(p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.ob.tensor, @intCast(p.m), @intCast(p.n), @intCast(p.k), p.xs_bm);
                            } else {
                                try ctl.launchGemmI8NarrowB256F(p.alloc, p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.ob.tensor, p.m, p.n, p.xs_bm);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encA);
                        }
                        fn runB(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encB);
                        }
                        fn check(p: *@This()) h.BitCmp {
                            return h.compareTensorsBitExact(p.oa, p.ob);
                        }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .xq = xq.tensor, .wq = wq.tensor, .xs = xs.tensor, .ws = ws.tensor, .oa = oa, .ob = ob, .m = sh.m, .n = sh.n, .k = sh.k, .xs_bm = sh.xs_bm };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "LIN-02/{s}_M{d}_N{d}_K{d}_bn{d}_{s}", .{ sh.tag, sh.m, sh.n, sh.k, bn, dist.tag() });
                    if (comptime owner == .matmul_core) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("LIN-02");
        }

        // ── 3c. LIN-04: gemmI8Block (128x64 SWZ=3, 64x128 SWZ=2, B/R, X7 Split-K=2) ─
        pub fn runLin04(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("LIN-04");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;

            // Single-stage MODE 2 variants (B256F 128x64 SWZ=3, B256F 64x128 SWZ=2, B/R 64x128 SWZ=2).
            inline for (.{
                .{ .tag = "gdn_qkvz_128x64", .variant = ctl.Lin04Variant.b256f_128x64_swz3, .m = 512, .n = 12288, .k = 2048 },
                .{ .tag = "q_proj_128x64", .variant = ctl.Lin04Variant.b256f_128x64_swz3, .m = 512, .n = 9856, .k = 2048 },
                .{ .tag = "o_proj_128x64", .variant = ctl.Lin04Variant.b256f_128x64_swz3, .m = 512, .n = 2048, .k = 4096 },
                .{ .tag = "tail_128x64", .variant = ctl.Lin04Variant.b256f_128x64_swz3, .m = 131, .n = 320, .k = 2560 },
                .{ .tag = "gdn_qkvz_64x128", .variant = ctl.Lin04Variant.b256f_64x128_swz2, .m = 512, .n = 12288, .k = 2048 },
                .{ .tag = "tail_64x128", .variant = ctl.Lin04Variant.b256f_64x128_swz2, .m = 77, .n = 320, .k = 2560 },
                .{ .tag = "o_proj_br", .variant = ctl.Lin04Variant.br_64x128_swz2, .m = 512, .n = 2048, .k = 4096 },
                .{ .tag = "tail_br", .variant = ctl.Lin04Variant.br_64x128_swz2, .m = 77, .n = 320, .k = 768 },
            }) |sh| {
                const owner = comptime ctl.fus4Owner("LIN-04", sh.tag);
                const nb: i32 = @divExact(sh.k, 256);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var xq = try h.makeInt8(&qctx, &.{ sh.m, sh.k }, 0x104_0000 +% seed_idx * 17);
                    defer xq.deinit();
                    var wq = try h.makeInt8(&qctx, &.{ sh.n, sh.k }, 0x104_2000 +% seed_idx * 19);
                    defer wq.deinit();
                    var xs = try h.makePositiveScaleF32(&qctx, &.{ nb, sh.m }, 0x104_4000 +% seed_idx * 23, dist);
                    defer xs.deinit();
                    var ws = if (sh.variant == .br_64x128_swz2)
                        try h.makePositiveScaleF32(&qctx, &.{sh.n}, 0x104_6000 +% seed_idx * 29, dist)
                    else
                        try h.makePositiveScaleF32(&qctx, &.{ nb, sh.n }, 0x104_6000 +% seed_idx * 29, dist);
                    defer ws.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ sh.m, sh.n }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ sh.m, sh.n }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        xq: qs.Tensor,
                        wq: qs.Tensor,
                        xs: qs.Tensor,
                        ws: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        m: i32,
                        n: i32,
                        k: i32,
                        variant: ctl.Lin04Variant,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchGemmI8Block(p.alloc, p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.oa.tensor, p.m, p.n, p.k, p.variant);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .matmul_core) {
                                try ctl.launchDagLin04(p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.ob.tensor, @intCast(p.m), @intCast(p.n), @intCast(p.k), p.variant);
                            } else {
                                try ctl.launchGemmI8Block(p.alloc, p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.ob.tensor, p.m, p.n, p.k, p.variant);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encA);
                        }
                        fn runB(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encB);
                        }
                        fn check(p: *@This()) h.BitCmp {
                            return h.compareTensorsBitExact(p.oa, p.ob);
                        }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .xq = xq.tensor, .wq = wq.tensor, .xs = xs.tensor, .ws = ws.tensor, .oa = oa, .ob = ob, .m = sh.m, .n = sh.n, .k = sh.k, .variant = sh.variant };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "LIN-04/{s}_M{d}_N{d}_K{d}_{s}", .{ sh.tag, sh.m, sh.n, sh.k, dist.tag() });
                    if (comptime owner == .matmul_core) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }

            // X7 TwoStage Split-K=2 (MatmulCore partials -> MapCore reduce).
            inline for (.{
                .{ .tag = "o_proj_splitk2", .m = 128, .n = 2048, .k = 4096 },
                .{ .tag = "tail_splitk2", .m = 77, .n = 320, .k = 1536 },
            }) |sh| {
                const owner = comptime ctl.fus4Owner("LIN-04", sh.tag);
                const nb: i32 = @divExact(sh.k, 256);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var xq = try h.makeInt8(&qctx, &.{ sh.m, sh.k }, 0x104_8000 +% seed_idx * 17);
                    defer xq.deinit();
                    var wq = try h.makeInt8(&qctx, &.{ sh.n, sh.k }, 0x104_A000 +% seed_idx * 19);
                    defer wq.deinit();
                    var xs = try h.makePositiveScaleF32(&qctx, &.{ nb, sh.m }, 0x104_C000 +% seed_idx * 23, dist);
                    defer xs.deinit();
                    var ws = try h.makePositiveScaleF32(&qctx, &.{ nb, sh.n }, 0x104_E000 +% seed_idx * 29, dist);
                    defer ws.deinit();
                    var pa = try h.allocZeroOut(&qctx, &.{ 2 * sh.m, sh.n }, .float32);
                    defer pa.deinit();
                    var pb = try h.allocZeroOut(&qctx, &.{ 2 * sh.m, sh.n }, .float32);
                    defer pb.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ sh.m, sh.n }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ sh.m, sh.n }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        xq: qs.Tensor,
                        wq: qs.Tensor,
                        xs: qs.Tensor,
                        ws: qs.Tensor,
                        pa: qs.Tensor,
                        pb: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        m: i32,
                        n: i32,
                        k: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchGemmI8BlockSplitK2(p.alloc, p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.pa, p.oa.tensor, p.m, p.n, p.k);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .matmul_core) {
                                try ctl.launchDagLin04SplitK2(p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.pb, p.ob.tensor, @intCast(p.m), @intCast(p.n), @intCast(p.k));
                            } else {
                                try ctl.launchGemmI8BlockSplitK2(p.alloc, p.q.dev, &p.q.pipelines, e, p.xq, p.wq, p.xs, p.ws, p.pb, p.ob.tensor, p.m, p.n, p.k);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encA);
                        }
                        fn runB(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encB);
                        }
                        fn check(p: *@This()) h.BitCmp {
                            return h.compareTensorsBitExact(p.oa, p.ob);
                        }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .xq = xq.tensor, .wq = wq.tensor, .xs = xs.tensor, .ws = ws.tensor, .pa = pa.tensor, .pb = pb.tensor, .oa = oa, .ob = ob, .m = sh.m, .n = sh.n, .k = sh.k };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "LIN-04/{s}_M{d}_N{d}_K{d}_{s}", .{ sh.tag, sh.m, sh.n, sh.k, dist.tag() });
                    if (comptime owner == .matmul_core) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }

            try Runner.endRow("LIN-04");
        }

        // ── 3d. MOE-11: gemmI8BlockSwigluQuant (paired gate/up X10 + SwiGLU + FWHT256 + quant X1) ─
        pub fn runMoe11(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("MOE-11");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;
            inline for (.{
                .{ .tag = "shared_mlp", .m = 512, .inter = 1024, .k = 2048 },
                .{ .tag = "dense_m64", .m = 64, .inter = 1024, .k = 2048 },
                .{ .tag = "tail_m77", .m = 77, .inter = 512, .k = 1536 },
            }) |sh| {
                const owner = comptime ctl.fus4Owner("MOE-11", sh.tag);
                const nb_k: i32 = @divExact(sh.k, 256);
                const nb_i: i32 = @divExact(sh.inter, 256);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var xq = try h.makeInt8(&qctx, &.{ sh.m, sh.k }, 0x111_0000 +% seed_idx * 17);
                    defer xq.deinit();
                    var w_gu = try h.makeInt8(&qctx, &.{ 2 * sh.inter, sh.k }, 0x111_2000 +% seed_idx * 19);
                    defer w_gu.deinit();
                    var xs = try h.makePositiveScaleF32(&qctx, &.{ nb_k, sh.m }, 0x111_4000 +% seed_idx * 23, dist);
                    defer xs.deinit();
                    var ws_gu = try h.makePositiveScaleF32(&qctx, &.{ nb_k, 2 * sh.inter }, 0x111_6000 +% seed_idx * 29, dist);
                    defer ws_gu.deinit();
                    var aq_a = try h.allocZeroOut(&qctx, &.{ sh.m, sh.inter }, .int8);
                    defer aq_a.deinit();
                    var aq_b = try h.allocZeroOut(&qctx, &.{ sh.m, sh.inter }, .int8);
                    defer aq_b.deinit();
                    var as_a = try h.allocZeroOut(&qctx, &.{ nb_i, sh.m }, .float32);
                    defer as_a.deinit();
                    var as_b = try h.allocZeroOut(&qctx, &.{ nb_i, sh.m }, .float32);
                    defer as_b.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        xq: qs.Tensor,
                        w_gu: qs.Tensor,
                        xs: qs.Tensor,
                        ws_gu: qs.Tensor,
                        aq_a: h.OwnedTensor,
                        aq_b: h.OwnedTensor,
                        as_a: h.OwnedTensor,
                        as_b: h.OwnedTensor,
                        m: i32,
                        inter: i32,
                        k: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchGemmI8BlockSwigluQuant(p.alloc, p.q.dev, &p.q.pipelines, e, p.xq, p.w_gu, p.xs, p.ws_gu, p.aq_a.tensor, p.as_a.tensor, p.m, p.inter, p.k);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .matmul_core) {
                                try ctl.launchDagMoe11(p.q.dev, &p.q.pipelines, e, p.xq, p.w_gu, p.xs, p.ws_gu, p.aq_b.tensor, p.as_b.tensor, @intCast(p.m), @intCast(p.inter), @intCast(p.k));
                            } else {
                                try ctl.launchGemmI8BlockSwigluQuant(p.alloc, p.q.dev, &p.q.pipelines, e, p.xq, p.w_gu, p.xs, p.ws_gu, p.aq_b.tensor, p.as_b.tensor, p.m, p.inter, p.k);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encA);
                        }
                        fn runB(p: *@This()) anyerror!void {
                            try h.submitOne(p.q, p, encB);
                        }
                        fn check(p: *@This()) h.BitCmp {
                            const cq = h.compareTensorsBitExact(p.aq_a, p.aq_b);
                            const cs = h.compareTensorsBitExact(p.as_a, p.as_b);
                            var hasher = std.crypto.hash.sha2.Sha256.init(.{});
                            hasher.update(p.aq_a.bytes());
                            hasher.update(p.as_a.bytes());
                            var digest: [32]u8 = undefined;
                            hasher.final(&digest);
                            if (!cq.same) return .{ .same = false, .total_bytes = cq.total_bytes + cs.total_bytes, .first_mismatch_byte = cq.first_mismatch_byte, .ctrl_sha = digest };
                            if (!cs.same) return .{ .same = false, .total_bytes = cq.total_bytes + cs.total_bytes, .first_mismatch_byte = cq.total_bytes + cs.first_mismatch_byte.?, .ctrl_sha = digest };
                            return .{ .same = true, .total_bytes = cq.total_bytes + cs.total_bytes, .first_mismatch_byte = null, .ctrl_sha = digest };
                        }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .xq = xq.tensor, .w_gu = w_gu.tensor, .xs = xs.tensor, .ws_gu = ws_gu.tensor, .aq_a = aq_a, .aq_b = aq_b, .as_a = as_a, .as_b = as_b, .m = sh.m, .inter = sh.inter, .k = sh.k };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "MOE-11/{s}_M{d}_I{d}_K{d}_{s}", .{ sh.tag, sh.m, sh.inter, sh.k, dist.tag() });
                    if (comptime owner == .matmul_core) {
                        try Runner.runCandidatePair(key, "i8+f32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "i8+f32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("MOE-11");
        }

        // ── 4. MOE-02: routerGemv + moeRouterTopK (kit) ──────────────────────
        pub fn runMoe02(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("MOE-02");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const e_cnt: i32 = 256;
            const k_dim: i32 = 2048;
            const topk: i32 = 8;
            var seed_idx: u64 = 0;

            inline for (.{
                .{ .m = @as(i32, 1), .mtag = "M1" },
                .{ .m = @as(i32, 8), .mtag = "M8" },
                .{ .m = @as(i32, 16), .mtag = "M16" },
                .{ .m = @as(i32, 32), .mtag = "M32" },
            }) |ms| {
                const m = ms.m;
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var x = try h.makeBf16(&qctx, &.{ m, k_dim }, 0x202_0000 +% seed_idx * 17, dist);
                    defer x.deinit();
                    var gw = try h.makeBf16(&qctx, &.{k_dim}, 0x202_4000 +% seed_idx * 23, dist);
                    defer gw.deinit();
                    var kbuf: [96]u8 = undefined;

                    // Unfused router GEMV (`MOE-02/gemv`) dispatches `mlx_matmul` (.mlx-order) in
                    // `plugins@14cc232:plugins/qwen4_hint8/src/hint8_moe.zig:L4142,L4607,L4694` ->
                    // `hint8_linear.zig:L1148-L1155` and is gated on `#525`'s stock MLX wheel oracle.
                    // Run the 16 bespoke kit `moeRouterTopK` keys (`topk` + `topk_gate`, M in {1,8,16,32}).
                    var logits = try h.makeBf16(&qctx, &.{ m, e_cnt }, 0x202_6000 +% seed_idx * 29, dist);
                    defer logits.deinit();
                    inline for (.{ false, true }) |with_gate| {
                        const otag = (if (with_gate) "topk_gate_" else "topk_") ++ ms.mtag;
                        const owner = comptime pr3b.fus2Pr3bOwner("MOE-02", otag);
                        var ia = try h.allocZeroOut(&qctx, &.{ m, topk }, .uint32);
                        defer ia.deinit();
                        var ib = try h.allocZeroOut(&qctx, &.{ m, topk }, .uint32);
                        defer ib.deinit();
                        var sa = try h.allocZeroOut(&qctx, &.{ m, topk }, .bfloat16);
                        defer sa.deinit();
                        var sb = try h.allocZeroOut(&qctx, &.{ m, topk }, .bfloat16);
                        defer sb.deinit();
                        var ga = try h.allocZeroOut(&qctx, &.{m}, .bfloat16);
                        defer ga.deinit();
                        var gb = try h.allocZeroOut(&qctx, &.{m}, .bfloat16);
                        defer gb.deinit();

                        const TopkCtx = struct {
                            alloc: std.mem.Allocator,
                            q: *qs.Context,
                            logits: qs.Tensor,
                            gx: ?qs.Tensor,
                            gw: ?qs.Tensor,
                            ia: h.OwnedTensor,
                            ib: h.OwnedTensor,
                            sa: h.OwnedTensor,
                            sb: h.OwnedTensor,
                            ga: h.OwnedTensor,
                            gb: h.OwnedTensor,
                            with_gate: bool,
                            m: i32,
                            fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                                try ctl.launchMoeRouterTopK(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.gx, p.gw, p.ia.tensor, p.sa.tensor, if (p.with_gate) p.ga.tensor else null, p.m, e_cnt, topk, k_dim);
                            }
                            fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                                if (comptime owner == .fused_dag) {
                                    try pr3b.launchDagMoe02(with_gate, p.q.dev, &p.q.pipelines, e, p.logits, p.gx, p.gw, p.ib.tensor, p.sb.tensor, if (with_gate) p.gb.tensor else null, @intCast(p.m));
                                } else {
                                    try ctl.launchMoeRouterTopK(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.gx, p.gw, p.ib.tensor, p.sb.tensor, if (p.with_gate) p.gb.tensor else null, p.m, e_cnt, topk, k_dim);
                                }
                            }
                            fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                            fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                            fn check(p: *@This()) h.BitCmp {
                                var cmp = h.mergeCmp(h.compareTensorsBitExact(p.ia, p.ib), h.compareTensorsBitExact(p.sa, p.sb));
                                if (p.with_gate) cmp = h.mergeCmp(cmp, h.compareTensorsBitExact(p.ga, p.gb));
                                return cmp;
                            }
                        };
                        var tc: TopkCtx = .{
                            .alloc = allocator,
                            .q = &qctx,
                            .logits = logits.tensor,
                            .gx = if (with_gate) x.tensor else null,
                            .gw = if (with_gate) gw.tensor else null,
                            .ia = ia,
                            .ib = ib,
                            .sa = sa,
                            .sb = sb,
                            .ga = ga,
                            .gb = gb,
                            .with_gate = with_gate,
                            .m = m,
                        };
                        const tkey = try std.fmt.bufPrint(&kbuf, "MOE-02/{s}_M{d}_E256_{s}", .{ if (with_gate) "topk_gate" else "topk", m, dist.tag() });
                        if (comptime owner == .fused_dag) {
                            try Runner.runCandidatePair(tkey, "bf16", &tc, TopkCtx.runA, TopkCtx.runB, TopkCtx.check);
                        } else {
                            try Runner.runPair(tkey, "bf16", &tc, TopkCtx.runA, TopkCtx.runB, TopkCtx.check);
                        }
                    }
                }
            }
            try Runner.endRow("MOE-02");
        }

        // ── 5. MOE-06: moeGemvStage1B256 ─────────────────────────────────────
        pub fn runMoe06(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("MOE-06");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const e_cnt: i32 = 256;
            const k_dim: i32 = 2048;
            const n_out: i32 = 1024;
            const topk: i32 = 8;
            var w_gu = try h.makeInt8(&qctx, &.{ e_cnt, n_out, k_dim }, 0x606_1111);
            defer w_gu.deinit();

            var seed_idx: u64 = 0;

            for (active_dists) |dist| {
                var ws_gu = try h.makePositiveScaleF32(&qctx, &.{ e_cnt, n_out, @divExact(k_dim, 256) }, 0x606_2222 +% @as(u64, @intFromEnum(dist)), dist);
                defer ws_gu.deinit();

                inline for (.{
                    .{ .m = @as(i32, 1), .otag = "M1" },
                    .{ .m = @as(i32, 8), .otag = "M8" },
                    .{ .m = @as(i32, 16), .otag = "M16" },
                    .{ .m = @as(i32, 32), .otag = "M32" },
                }) |ms| {
                    const owner = comptime pr3a.fus2Pr3aOwner("MOE-06", ms.otag);
                    const m_rows = ms.m;
                    seed_idx += 1;
                    var xr = try h.makeBf16(&qctx, &.{ m_rows, k_dim }, 0x606_5000 +% seed_idx * 17, dist);
                    defer xr.deinit();
                    var inds = try h.makeUniqueTopkIndsU32(&qctx, m_rows, topk, @intCast(e_cnt), 0x606_8000 +% seed_idx * 31);
                    defer inds.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ m_rows * topk, n_out }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ m_rows * topk, n_out }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        xr: qs.Tensor,
                        w: qs.Tensor,
                        ws: qs.Tensor,
                        inds: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        m: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchMoeGemvStage1B256(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.w, p.ws, p.inds, p.oa.tensor, p.m, k_dim, n_out, topk);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr3a.launchDagMoe06(p.q.dev, &p.q.pipelines, e, p.xr, p.w, p.ws, p.inds, p.ob.tensor, @intCast(p.m * topk));
                            } else {
                                try ctl.launchMoeGemvStage1B256(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.w, p.ws, p.inds, p.ob.tensor, p.m, k_dim, n_out, topk);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .xr = xr.tensor, .w = w_gu.tensor, .ws = ws_gu.tensor, .inds = inds.tensor, .oa = oa, .ob = ob, .m = m_rows };
                    var kbuf: [112]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "MOE-06/M{d}_E{d}_N{d}_K{d}_nsg8_rsg1_{s}", .{ m_rows, e_cnt, n_out, k_dim, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "hint8_b256f", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "hint8_b256f", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("MOE-06");
        }

        // ── 6. MOE-15: moeGroupedGemvHint4lB256 (served GRP_FAST=1/S2_REUSE=2/CNT1) ──
        pub fn runMoe15(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("MOE-15");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const e_cnt: i32 = 256;
            const topk: i32 = 8;
            var seed_idx: u64 = 0;

            const Stage = struct { tag: []const u8, n: i32, k: i32, is_s1: bool };
            inline for ([_]Stage{
                .{ .tag = "s1", .n = 1024, .k = 2048, .is_s1 = true },
                .{ .tag = "s2", .n = 2048, .k = 512, .is_s1 = false },
            }) |st| {
                var w = try h.makeU8(&qctx, &.{ e_cnt, st.n, @divExact(st.k, 2) }, 0xF15_1000 +% @as(u64, @intCast(st.n)));
                defer w.deinit();
                var ms = try h.makeU64(&qctx, &.{ e_cnt, st.n, @divExact(st.k, 256) }, 0xF15_2000 +% @as(u64, @intCast(st.k)));
                defer ms.deinit();

                for (active_dists) |dist| {
                    var ws = try h.makePositiveScaleF32(&qctx, &.{ e_cnt, st.n, @divExact(st.k, 256) }, 0xF15_3000 +% @as(u64, @intFromEnum(dist)), dist);
                    defer ws.deinit();

                    inline for (.{
                        .{ .m = @as(i32, 4), .otag = st.tag ++ "_M4", .key_tag = st.tag, .hot = false },
                        .{ .m = @as(i32, 16), .otag = st.tag ++ "_M16", .key_tag = st.tag, .hot = false },
                        .{ .m = @as(i32, 16), .otag = st.tag ++ "_M16_hot", .key_tag = st.tag ++ "_hot", .hot = true },
                    }) |ms_row| {
                        if (comptime ms_row.hot and !st.is_s1) continue;
                        const owner = comptime pr3a.fus2Pr3aOwner("MOE-15", ms_row.otag);
                        const m_rows = ms_row.m;
                        const row_seed: u64 = if (comptime !ms_row.hot) blk: {
                            seed_idx += 1;
                            break :blk seed_idx;
                        } else 0x5000 +% @as(u64, @intFromEnum(dist)) * 37;
                        const total_pairs = m_rows * topk;
                        const max_u = @min(e_cnt, total_pairs);
                        var inds = try h.makeUniqueTopkIndsU32(&qctx, m_rows, topk, @intCast(e_cnt), 0xF15_4000 +% row_seed * 31);
                        defer inds.deinit();
                        if (comptime ms_row.hot) {
                            // Concentrate experts 7 and 19 onto 12 distinct rows (12 pairs >= 8)
                            // while keeping every row's 8 expert IDs unique, exercising the 8-pair
                            // batch loop (`p0 + 8 <= p_hi`) in `pr3a_hint4l_moe_core.qkh.hpp`.
                            const ids_s = inds.tensor.hostSlice(u32).?;
                            const tk_u: usize = @intCast(topk);
                            for (0..12) |r| {
                                const row_ids = ids_s[r * tk_u .. (r + 1) * tk_u];
                                const hot_exps = [_]u32{ 7, 19 };
                                for (hot_exps, 0..) |he, hi| {
                                    var has_he = false;
                                    for (row_ids) |v| {
                                        if (v == he) {
                                            has_he = true;
                                            break;
                                        }
                                    }
                                    if (!has_he) {
                                        const slot_k = (r + hi * 3) % tk_u;
                                        const alt_slot = if (row_ids[slot_k] == hot_exps[1 - hi]) (slot_k + 1) % tk_u else slot_k;
                                        row_ids[alt_slot] = he;
                                    }
                                }
                            }
                        }
                        var active_exp = try h.allocZeroOut(&qctx, &.{max_u}, .uint32);
                        defer active_exp.deinit();
                        var exp_off = try h.allocZeroOut(&qctx, &.{max_u + 1}, .uint32);
                        defer exp_off.deinit();
                        var num_active = try h.allocZeroOut(&qctx, &.{1}, .uint32);
                        defer num_active.deinit();
                        var sorted_pair = try h.allocZeroOut(&qctx, &.{total_pairs}, .uint32);
                        defer sorted_pair.deinit();

                        // Run moeGroupSmallM once to populate grouping tables on GPU.
                        const GrpArgs = struct {
                            alloc: std.mem.Allocator,
                            q: *qs.Context,
                            inds: qs.Tensor,
                            ae: qs.Tensor,
                            eo: qs.Tensor,
                            na: qs.Tensor,
                            sp: qs.Tensor,
                            fn enc(p: @This(), e: *qs.Encoder) anyerror!void {
                                try ctl.launchMoeGroupSmallM(p.alloc, p.q.dev, &p.q.pipelines, e, p.inds, p.ae, p.eo, p.na, p.sp, e_cnt);
                            }
                        };
                        try h.submitOne(&qctx, GrpArgs{
                            .alloc = allocator,
                            .q = &qctx,
                            .inds = inds.tensor,
                            .ae = active_exp.tensor,
                            .eo = exp_off.tensor,
                            .na = num_active.tensor,
                            .sp = sorted_pair.tensor,
                        }, GrpArgs.enc);

                        const x_rows: i32 = if (st.is_s1) m_rows else total_pairs;
                        var xr = try h.makeBf16(&qctx, &.{ x_rows, st.k }, 0xF15_6000 +% row_seed * 17, dist);
                        defer xr.deinit();
                        var scores = if (!st.is_s1)
                            try h.makePositiveScaleF32(&qctx, &.{total_pairs}, 0xF15_8000 +% row_seed * 19, dist)
                        else
                            try h.makeF32Scalar(&qctx, 1.0);
                        defer scores.deinit();
                        var oa = try h.allocZeroOut(&qctx, &.{ total_pairs, st.n }, .bfloat16);
                        defer oa.deinit();
                        var ob = try h.allocZeroOut(&qctx, &.{ total_pairs, st.n }, .bfloat16);
                        defer ob.deinit();

                        const Ctx = struct {
                            alloc: std.mem.Allocator,
                            q: *qs.Context,
                            xr: qs.Tensor,
                            w: qs.Tensor,
                            ms: qs.Tensor,
                            ws: qs.Tensor,
                            ae: qs.Tensor,
                            eo: qs.Tensor,
                            na: qs.Tensor,
                            sp: qs.Tensor,
                            sc: qs.Tensor,
                            oa: h.OwnedTensor,
                            ob: h.OwnedTensor,
                            n: i32,
                            k: i32,
                            total_pairs: i32,
                            max_u: i32,
                            is_s1: bool,
                            fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                                try ctl.launchMoeGroupedGemvHint4lB256Served(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.w, p.ms, p.ws, p.ae, p.eo, p.na, p.sp, p.sc, p.oa.tensor, p.n, p.k, topk, p.total_pairs, p.max_u, p.is_s1, !p.is_s1);
                            }
                            fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                                if (comptime owner == .fused_dag) {
                                    try pr3a.launchDagMoe15(st.is_s1, p.q.dev, &p.q.pipelines, e, p.xr, p.w, p.ms, p.ws, p.ae, p.eo, p.na, p.sp, p.sc, p.ob.tensor, @intCast(p.max_u));
                                } else {
                                    try ctl.launchMoeGroupedGemvHint4lB256Served(p.alloc, p.q.dev, &p.q.pipelines, e, p.xr, p.w, p.ms, p.ws, p.ae, p.eo, p.na, p.sp, p.sc, p.ob.tensor, p.n, p.k, topk, p.total_pairs, p.max_u, p.is_s1, !p.is_s1);
                                }
                            }
                            fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                            fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                            fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                        };
                        var c: Ctx = .{
                            .alloc = allocator,
                            .q = &qctx,
                            .xr = xr.tensor,
                            .w = w.tensor,
                            .ms = ms.tensor,
                            .ws = ws.tensor,
                            .ae = active_exp.tensor,
                            .eo = exp_off.tensor,
                            .na = num_active.tensor,
                            .sp = sorted_pair.tensor,
                            .sc = scores.tensor,
                            .oa = oa,
                            .ob = ob,
                            .n = st.n,
                            .k = st.k,
                            .total_pairs = total_pairs,
                            .max_u = max_u,
                            .is_s1 = st.is_s1,
                        };
                        var kbuf: [112]u8 = undefined;
                        const key = try std.fmt.bufPrint(&kbuf, "MOE-15/{s}_M{d}_N{d}_K{d}_gf1_r2_i2_{s}", .{ ms_row.key_tag, m_rows, st.n, st.k, dist.tag() });
                        if (comptime owner == .fused_dag) {
                            try Runner.runCandidatePair(key, "hint4l_g16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                        } else {
                            try Runner.runPair(key, "hint4l_g16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                        }
                    }
                }
            }
            try Runner.endRow("MOE-15");
        }

        // ── 7. MOE-19: unpackHint4lMoeToI8 (served UNPACK_V4=3) ──────────────
        pub fn runMoe19(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("MOE-19");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;
            inline for (.{
                .{ .tag = "gate_up", .e = @as(i32, 256), .n = @as(i32, 1024), .k = @as(i32, 2048) },
                .{ .tag = "down", .e = @as(i32, 256), .n = @as(i32, 2048), .k = @as(i32, 512) },
                .{ .tag = "tail", .e = @as(i32, 5), .n = @as(i32, 131), .k = @as(i32, 256) },
            }) |sh| {
                const owner = comptime pr2.fus2Pr2Owner("MOE-19", sh.tag);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var w = try h.makeU8(&qctx, &.{ sh.e, sh.n, @divExact(sh.k, 2) }, 0xF19_0000 +% seed_idx * 17);
                    defer w.deinit();
                    var ms = try h.makeU64(&qctx, &.{ sh.e, sh.n, @divExact(sh.k, 256) }, 0xF19_5000 +% seed_idx * 23 +% @as(u64, @intFromEnum(dist)) * 0x5555);
                    defer ms.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ sh.e, sh.n, sh.k }, .int8);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ sh.e, sh.n, sh.k }, .int8);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        w: qs.Tensor,
                        ms: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        e: i32,
                        n: i32,
                        k: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchUnpackHint4lMoeToI8Served(p.alloc, p.q.dev, &p.q.pipelines, e, p.w, p.ms, p.oa.tensor, p.e, p.n, p.k);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr2.launchDagMoe19(p.q.dev, &p.q.pipelines, e, p.w, p.ms, p.ob.tensor, @intCast(p.e), @intCast(p.n), @intCast(p.k));
                            } else {
                                try ctl.launchUnpackHint4lMoeToI8Served(p.alloc, p.q.dev, &p.q.pipelines, e, p.w, p.ms, p.ob.tensor, p.e, p.n, p.k);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .w = w.tensor, .ms = ms.tensor, .oa = oa, .ob = ob, .e = sh.e, .n = sh.n, .k = sh.k };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "MOE-19/{s}_E{d}_N{d}_K{d}_v4_3_{s}", .{ sh.tag, sh.e, sh.n, sh.k, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "i8", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "i8", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("MOE-19");
        }

        // ── 8. ATT-02: qsaPrepIdxQ ───────────────────────────────────────────
        pub fn runAtt02(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("ATT-02");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const theta_bits: i32 = @bitCast(@as(f32, 10_000_000.0));
            const eps_bits: i32 = @bitCast(@as(f32, 1e-6));
            var seed_idx: u64 = 0;

            inline for ([_]struct { owner_tag: []const u8, tag: []const u8, n_q: i32, use_pos: bool, offset: i32 }{
                .{ .owner_tag = "posarr_Q1", .tag = "posarr", .n_q = 1, .use_pos = true, .offset = 0 },
                .{ .owner_tag = "posarr_Q16", .tag = "posarr", .n_q = 16, .use_pos = true, .offset = 0 },
                .{ .owner_tag = "offset_Q64", .tag = "offset", .n_q = 64, .use_pos = false, .offset = 256 },
                .{ .owner_tag = "offset_Q512", .tag = "offset", .n_q = 512, .use_pos = false, .offset = 4096 },
            }) |cs| {
                const owner = comptime cand1b.fus2Pr1bOwner("ATT-02", cs.owner_tag);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var qk = try h.makeBf16(&qctx, &.{ 1, cs.n_q, 9856 }, 0xA02_0000 +% seed_idx * 17, dist);
                    defer qk.deinit();
                    var q_norm = try h.makeBf16(&qctx, &.{128}, 0xA02_4000 +% seed_idx * 23, dist);
                    defer q_norm.deinit();
                    var pos = if (cs.use_pos)
                        try h.makeI32Positions(&qctx, cs.n_q, 1, 2048, 0xA02_6000 +% seed_idx * 29)
                    else
                        try h.makeI32Slice(&qctx, &.{1}, &.{0});
                    defer pos.deinit();
                    const pvals = [_]i32{ cs.n_q, 64, theta_bits, eps_bits, if (!cs.use_pos) 1 else 0, cs.offset };
                    var params_t = try h.makeI32Slice(&qctx, &.{6}, &pvals);
                    defer params_t.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 1, 4, cs.n_q, 128 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 1, 4, cs.n_q, 128 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        qk: qs.Tensor,
                        qn: qs.Tensor,
                        pos: qs.Tensor,
                        pt: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        n_q: i32,
                        use_offset: bool,
                        offset: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchQsaPrepIdxQ(p.alloc, p.q.dev, &p.q.pipelines, e, p.qk, p.qn, p.pos, p.pt, p.oa.tensor, p.n_q);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try cand1b.launchAtt02(p.q.dev, &p.q.pipelines, e, p.qk, p.qn, p.pos, p.ob.tensor, p.n_q, 64, p.use_offset, p.offset, 10_000_000.0, 1e-6, 9856);
                            } else {
                                try ctl.launchQsaPrepIdxQ(p.alloc, p.q.dev, &p.q.pipelines, e, p.qk, p.qn, p.pos, p.pt, p.ob.tensor, p.n_q);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .qk = qk.tensor, .qn = q_norm.tensor, .pos = pos.tensor, .pt = params_t.tensor, .oa = oa, .ob = ob, .n_q = cs.n_q, .use_offset = !cs.use_pos, .offset = cs.offset };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "ATT-02/{s}_Q{d}_{s}", .{ cs.tag, cs.n_q, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("ATT-02");
        }

        // ── 9. ATT-04: qsaQuantPooledK ───────────────────────────────────────
        pub fn runAtt04(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("ATT-04");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var eps_sc = try h.makeF32Scalar0D(&qctx, 1e-20);
            defer eps_sc.deinit();
            var seed_idx: u64 = 0;

            inline for ([_]struct { owner_tag: []const u8, num_blk: i32, zero_row: ?usize }{
                .{ .owner_tag = "B64", .num_blk = 64, .zero_row = null },
                .{ .owner_tag = "B512", .num_blk = 512, .zero_row = null },
                .{ .owner_tag = "B2048", .num_blk = 2048, .zero_row = null },
                .{ .owner_tag = "B67", .num_blk = 67, .zero_row = 13 },
            }) |sh| {
                const num_blk = sh.num_blk;
                const owner = comptime cand1b.fus2Pr1bOwner("ATT-04", sh.owner_tag);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var pk = try h.makeBf16(&qctx, &.{ 1, 1, num_blk, 128 }, 0xA04_0000 +% seed_idx * 17, dist);
                    defer pk.deinit();
                    if (sh.zero_row) |zr| {
                        // All-zero row forces `amax == 0` so `max(amax, eps) / 127.0f` is observable.
                        @memset(pk.tensor.hostSlice(u16).?[zr * 128 .. (zr + 1) * 128], 0);
                    }
                    var qa = try h.allocZeroOut(&qctx, &.{ 1, 1, num_blk, 128 }, .int8);
                    defer qa.deinit();
                    var qb = try h.allocZeroOut(&qctx, &.{ 1, 1, num_blk, 128 }, .int8);
                    defer qb.deinit();
                    var sa = try h.allocZeroOut(&qctx, &.{num_blk}, .float32);
                    defer sa.deinit();
                    var sb = try h.allocZeroOut(&qctx, &.{num_blk}, .float32);
                    defer sb.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        pk: qs.Tensor,
                        eps: qs.Tensor,
                        qa: h.OwnedTensor,
                        qb: h.OwnedTensor,
                        sa: h.OwnedTensor,
                        sb: h.OwnedTensor,
                        nb: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchQsaQuantPooledK(p.alloc, p.q.dev, &p.q.pipelines, e, p.pk, p.eps, p.qa.tensor, p.sa.tensor, p.nb);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try cand1b.launchAtt04(p.q.dev, &p.q.pipelines, e, p.pk, p.qb.tensor, p.sb.tensor, p.nb, 1e-20);
                            } else {
                                try ctl.launchQsaQuantPooledK(p.alloc, p.q.dev, &p.q.pipelines, e, p.pk, p.eps, p.qb.tensor, p.sb.tensor, p.nb);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp {
                            return h.mergeCmp(h.compareTensorsBitExact(p.qa, p.qb), h.compareTensorsBitExact(p.sa, p.sb));
                        }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .pk = pk.tensor, .eps = eps_sc.tensor, .qa = qa, .qb = qb, .sa = sa, .sb = sb, .nb = num_blk };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "ATT-04/B{d}_D128_{s}", .{ num_blk, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "i8_f32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "i8_f32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("ATT-04");
        }

        // ── 10. ATT-17: qsaTailCommitBatch ───────────────────────────────────
        pub fn runAtt17(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("ATT-17");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const ratio: i32 = 4;
            const dim: i32 = 128;
            const tail_cap: i32 = ratio - 1;
            var seed_idx: u64 = 0;

            inline for (.{
                .{ .n_lanes = @as(i32, 8), .otag = "K8" },
                .{ .n_lanes = @as(i32, 24), .otag = "K24" },
            }) |ls| {
                const owner = comptime pr3b.fus2Pr3bOwner("ATT-17", ls.otag);
                const n_lanes = ls.n_lanes;
                for (active_dists) |dist| {
                    seed_idx += 1;

                    var meta_vals: [4 + ctl.QSA_TAIL_COMMIT_MAX_SLOTS * 6]i32 = @splat(0);
                    var tail_bufs: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]?h.OwnedTensor = @splat(null);
                    defer for (&tail_bufs) |*tb| if (tb.*) |*ot| ot.deinit();
                    var tail_tensors: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]qs.Tensor = undefined;
                    var new_tls: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]i32 = @splat(0);

                    var qb: i32 = 0;
                    var chunk_blk_rows: i32 = 0;
                    var max_cat_len: i32 = tail_cap;
                    for (0..@intCast(n_lanes)) |bi| {
                        const l_c: i32 = @intCast((bi % 5) + 1);
                        const old_tl: i32 = @intCast(bi % 4);
                        const cat_len = old_tl + l_c;
                        const n_new = @divTrunc(cat_len, ratio);
                        const n_new_rows = n_new * ratio;
                        const new_tl = @rem(cat_len, ratio);
                        new_tls[bi] = new_tl;
                        if (old_tl > 0) {
                            tail_bufs[bi] = try h.makeBf16(&qctx, &.{ 1, old_tl, dim }, 0xA17_2000 +% seed_idx * 131 +% @as(u64, bi), dist);
                            tail_tensors[bi] = tail_bufs[bi].?.tensor;
                        }
                        const mb = 4 + bi * 6;
                        meta_vals[mb + 0] = qb;
                        meta_vals[mb + 1] = l_c;
                        meta_vals[mb + 2] = old_tl;
                        meta_vals[mb + 3] = n_new_rows;
                        meta_vals[mb + 4] = chunk_blk_rows;
                        meta_vals[mb + 5] = new_tl;
                        qb += l_c;
                        chunk_blk_rows += n_new_rows;
                        max_cat_len = @max(max_cat_len, cat_len);
                    }
                    var raw_k_all = try h.makeBf16(&qctx, &.{ 1, qb, dim }, 0xA17_9000 +% seed_idx * 17, dist);
                    defer raw_k_all.deinit();
                    for (0..@intCast(n_lanes)) |bi| {
                        if (tail_bufs[bi] == null) tail_tensors[bi] = raw_k_all.tensor;
                    }
                    for (@as(usize, @intCast(n_lanes))..ctl.QSA_TAIL_COMMIT_MAX_SLOTS) |bi| {
                        tail_tensors[bi] = raw_k_all.tensor;
                    }
                    meta_vals[0] = chunk_blk_rows;
                    meta_vals[1] = n_lanes;
                    var meta = try h.makeI32Slice(&qctx, &.{@intCast(meta_vals.len)}, &meta_vals);
                    defer meta.deinit();

                    const out_fk_rows = @max(@as(i32, 1), chunk_blk_rows);
                    var fka = try h.allocZeroOut(&qctx, &.{ 1, out_fk_rows, dim }, .bfloat16);
                    defer fka.deinit();
                    var fkb = try h.allocZeroOut(&qctx, &.{ 1, out_fk_rows, dim }, .bfloat16);
                    defer fkb.deinit();
                    var nta = try h.allocZeroOut(&qctx, &.{ n_lanes, tail_cap, dim }, .bfloat16);
                    defer nta.deinit();
                    var ntb = try h.allocZeroOut(&qctx, &.{ n_lanes, tail_cap, dim }, .bfloat16);
                    defer ntb.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        raw: qs.Tensor,
                        meta: qs.Tensor,
                        tails: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]qs.Tensor,
                        fka: h.OwnedTensor,
                        fkb: h.OwnedTensor,
                        nta: h.OwnedTensor,
                        ntb: h.OwnedTensor,
                        new_tls: [ctl.QSA_TAIL_COMMIT_MAX_SLOTS]i32,
                        max_cat: i32,
                        k_cnt: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchQsaTailCommitBatch(p.alloc, p.q.dev, &p.q.pipelines, e, p.raw, p.meta, p.tails, p.fka.tensor, p.nta.tensor, dim, p.max_cat, p.k_cnt, ratio);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr3b.launchDagAtt17(p.q.dev, &p.q.pipelines, e, p.raw, p.meta, p.tails, p.fkb.tensor, p.ntb.tensor, @intCast(p.max_cat), @intCast(p.k_cnt));
                            } else {
                                try ctl.launchQsaTailCommitBatch(p.alloc, p.q.dev, &p.q.pipelines, e, p.raw, p.meta, p.tails, p.fkb.tensor, p.ntb.tensor, dim, p.max_cat, p.k_cnt, ratio);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp {
                            // Compare strictly the written prefix [0..new_tail_len) per lane, then merge with full_k.
                            const ba = p.nta.bytes();
                            const bb = p.ntb.bytes();
                            const row_b: usize = @intCast(dim * 2);
                            const lane_b: usize = @as(usize, @intCast(tail_cap)) * row_b;
                            var h_nt = std.crypto.hash.sha2.Sha256.init(.{});
                            var total_nt: usize = 0;
                            var nt_same = true;
                            var first_mm: ?usize = null;
                            for (0..@intCast(p.k_cnt)) |li| {
                                const ntl: usize = @intCast(p.new_tls[li]);
                                if (ntl == 0) continue;
                                const off = li * lane_b;
                                const len = ntl * row_b;
                                h_nt.update(ba[off .. off + len]);
                                if (nt_same and !std.mem.eql(u8, ba[off .. off + len], bb[off .. off + len])) {
                                    nt_same = false;
                                    first_mm = total_nt;
                                }
                                total_nt += len;
                            }
                            var nt_sha: [32]u8 = undefined;
                            h_nt.final(&nt_sha);
                            const c_nt: h.BitCmp = .{
                                .same = nt_same,
                                .first_mismatch_byte = first_mm,
                                .total_bytes = total_nt,
                                .ctrl_sha = nt_sha,
                            };
                            return h.mergeCmp(c_nt, h.compareTensorsBitExact(p.fka, p.fkb));
                        }
                    };
                    var c: Ctx = .{
                        .alloc = allocator,
                        .q = &qctx,
                        .raw = raw_k_all.tensor,
                        .meta = meta.tensor,
                        .tails = tail_tensors,
                        .fka = fka,
                        .fkb = fkb,
                        .nta = nta,
                        .ntb = ntb,
                        .new_tls = new_tls,
                        .max_cat = max_cat_len,
                        .k_cnt = n_lanes,
                    };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "ATT-17/L{d}_R{d}_D{d}_{s}", .{ n_lanes, ratio, dim, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("ATT-17");
        }

        // ── 11. HEAD-04: h8ToQ2Q4G64 ─────────────────────────────────────────
        pub fn runHead04(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("HEAD-04");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const vocab: i32 = 248_320;
            const k_dim: i32 = 2048;
            var wq = try h.makeInt8(&qctx, &.{ vocab, k_dim }, 0x404_1111);
            defer wq.deinit();

            for (active_dists) |dist| {
                var ws = try h.makePositiveScaleF32(&qctx, &.{ @divExact(k_dim, 256), vocab }, 0x404_2222 +% @as(u64, @intFromEnum(dist)), dist);
                defer ws.deinit();

                // Q2-G64
                var q2a = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 4) }, .uint8);
                defer q2a.deinit();
                var q2b = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 4) }, .uint8);
                defer q2b.deinit();
                var s2a = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 64) }, .float16);
                defer s2a.deinit();
                var s2b = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 64) }, .float16);
                defer s2b.deinit();
                var b2a = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 64) }, .float16);
                defer b2a.deinit();
                var b2b = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 64) }, .float16);
                defer b2b.deinit();

                const q2_owner = comptime pr2.fus2Pr2Owner("HEAD-04", "q2_g64");
                const Q2Ctx = struct {
                    alloc: std.mem.Allocator,
                    q: *qs.Context,
                    wq: qs.Tensor,
                    ws: qs.Tensor,
                    qa: h.OwnedTensor,
                    qb: h.OwnedTensor,
                    sa: h.OwnedTensor,
                    sb: h.OwnedTensor,
                    ba: h.OwnedTensor,
                    bb: h.OwnedTensor,
                    fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                        try ctl.launchQuantizeHint8ToQ2G64(p.alloc, p.q.dev, &p.q.pipelines, e, p.wq, p.ws, p.qa.tensor, p.sa.tensor, p.ba.tensor, vocab, k_dim);
                    }
                    fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                        if (comptime q2_owner == .fused_dag) {
                            try pr2.launchDagHead04Q2(p.q.dev, &p.q.pipelines, e, p.wq, p.ws, p.qb.tensor, p.sb.tensor, p.bb.tensor, @intCast(vocab), @intCast(k_dim));
                        } else {
                            try ctl.launchQuantizeHint8ToQ2G64(p.alloc, p.q.dev, &p.q.pipelines, e, p.wq, p.ws, p.qb.tensor, p.sb.tensor, p.bb.tensor, vocab, k_dim);
                        }
                    }
                    fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                    fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                    fn check(p: *@This()) h.BitCmp {
                        return h.mergeCmp(h.compareTensorsBitExact(p.qa, p.qb), h.mergeCmp(h.compareTensorsBitExact(p.sa, p.sb), h.compareTensorsBitExact(p.ba, p.bb)));
                    }
                };
                var c2: Q2Ctx = .{ .alloc = allocator, .q = &qctx, .wq = wq.tensor, .ws = ws.tensor, .qa = q2a, .qb = q2b, .sa = s2a, .sb = s2b, .ba = b2a, .bb = b2b };
                var kbuf: [96]u8 = undefined;
                const k2 = try std.fmt.bufPrint(&kbuf, "HEAD-04/q2_g64_V{d}_K{d}_{s}", .{ vocab, k_dim, dist.tag() });
                if (comptime q2_owner == .fused_dag) {
                    try Runner.runCandidatePair(k2, "u8_f16", &c2, Q2Ctx.runA, Q2Ctx.runB, Q2Ctx.check);
                } else {
                    try Runner.runPair(k2, "u8_f16", &c2, Q2Ctx.runA, Q2Ctx.runB, Q2Ctx.check);
                }

                // Q4-G64
                var q4a = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 2) }, .uint8);
                defer q4a.deinit();
                var q4b = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 2) }, .uint8);
                defer q4b.deinit();
                var s4a = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 64) }, .float16);
                defer s4a.deinit();
                var s4b = try h.allocZeroOut(&qctx, &.{ vocab, @divExact(k_dim, 64) }, .float16);
                defer s4b.deinit();

                const q4_owner = comptime pr2.fus2Pr2Owner("HEAD-04", "q4_g64");
                const Q4Ctx = struct {
                    alloc: std.mem.Allocator,
                    q: *qs.Context,
                    wq: qs.Tensor,
                    ws: qs.Tensor,
                    qa: h.OwnedTensor,
                    qb: h.OwnedTensor,
                    sa: h.OwnedTensor,
                    sb: h.OwnedTensor,
                    fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                        try ctl.launchQuantizeHint8ToQ4G64(p.alloc, p.q.dev, &p.q.pipelines, e, p.wq, p.ws, p.qa.tensor, p.sa.tensor, vocab, k_dim);
                    }
                    fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                        if (comptime q4_owner == .fused_dag) {
                            try pr2.launchDagHead04Q4(p.q.dev, &p.q.pipelines, e, p.wq, p.ws, p.qb.tensor, p.sb.tensor, @intCast(vocab), @intCast(k_dim));
                        } else {
                            try ctl.launchQuantizeHint8ToQ4G64(p.alloc, p.q.dev, &p.q.pipelines, e, p.wq, p.ws, p.qb.tensor, p.sb.tensor, vocab, k_dim);
                        }
                    }
                    fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                    fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                    fn check(p: *@This()) h.BitCmp {
                        return h.mergeCmp(h.compareTensorsBitExact(p.qa, p.qb), h.compareTensorsBitExact(p.sa, p.sb));
                    }
                };
                var c4: Q4Ctx = .{ .alloc = allocator, .q = &qctx, .wq = wq.tensor, .ws = ws.tensor, .qa = q4a, .qb = q4b, .sa = s4a, .sb = s4b };
                const k4 = try std.fmt.bufPrint(&kbuf, "HEAD-04/q4_g64_V{d}_K{d}_{s}", .{ vocab, k_dim, dist.tag() });
                if (comptime q4_owner == .fused_dag) {
                    try Runner.runCandidatePair(k4, "u8_f16", &c4, Q4Ctx.runA, Q4Ctx.runB, Q4Ctx.check);
                } else {
                    try Runner.runPair(k4, "u8_f16", &c4, Q4Ctx.runA, Q4Ctx.runB, Q4Ctx.check);
                }
            }
            try Runner.endRow("HEAD-04");
        }

        // ── 12. KIT-02: cacheOpsAppend ───────────────────────────────────────
        pub fn runKit02(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("KIT-02");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const hkv: i32 = 2;
            const d_dim: i32 = 256;
            const cap: i32 = 320;
            const prefix_len: i32 = 64;
            var seed_idx: u64 = 0;

            inline for (.{
                .{ .tag = "T1", .t_new = @as(i32, 1) },
                .{ .tag = "T8", .t_new = @as(i32, 8) },
                .{ .tag = "T16", .t_new = @as(i32, 16) },
            }) |sh| {
                const t_new = sh.t_new;
                const owner = comptime pr2.fus2Pr2Owner("KIT-02", sh.tag);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var k_init = try h.makeBf16(&qctx, &.{ 1, hkv, prefix_len, d_dim }, 0xC02_0000 +% seed_idx * 17, dist);
                    defer k_init.deinit();
                    var v_init = try h.makeBf16(&qctx, &.{ 1, hkv, prefix_len, d_dim }, 0xC02_2000 +% seed_idx * 19, dist);
                    defer v_init.deinit();
                    var k_new = try h.makeBf16(&qctx, &.{ 1, hkv, t_new, d_dim }, 0xC02_4000 +% seed_idx * 23, dist);
                    defer k_new.deinit();
                    var v_new = try h.makeBf16(&qctx, &.{ 1, hkv, t_new, d_dim }, 0xC02_6000 +% seed_idx * 29, dist);
                    defer v_new.deinit();
                    var ka = try h.allocZeroOut(&qctx, &.{ 1, hkv, cap, d_dim }, .bfloat16);
                    defer ka.deinit();
                    var kb = try h.allocZeroOut(&qctx, &.{ 1, hkv, cap, d_dim }, .bfloat16);
                    defer kb.deinit();
                    var va = try h.allocZeroOut(&qctx, &.{ 1, hkv, cap, d_dim }, .bfloat16);
                    defer va.deinit();
                    var vb = try h.allocZeroOut(&qctx, &.{ 1, hkv, cap, d_dim }, .bfloat16);
                    defer vb.deinit();

                    // Pre-populate prefix [0..prefix_len) outside timed append (matching kit KVCache.update prefix fill).
                    const InitArgs = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        ki: qs.Tensor,
                        vi: qs.Tensor,
                        ka: qs.Tensor,
                        kb: qs.Tensor,
                        va: qs.Tensor,
                        vb: qs.Tensor,
                        fn enc(p: @This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchKvAppend4D(p.alloc, p.q.dev, &p.q.pipelines, e, p.ki, p.ka, 1, hkv, prefix_len, cap, d_dim, 0);
                            try ctl.launchKvAppend4D(p.alloc, p.q.dev, &p.q.pipelines, e, p.ki, p.kb, 1, hkv, prefix_len, cap, d_dim, 0);
                            try ctl.launchKvAppend4D(p.alloc, p.q.dev, &p.q.pipelines, e, p.vi, p.va, 1, hkv, prefix_len, cap, d_dim, 0);
                            try ctl.launchKvAppend4D(p.alloc, p.q.dev, &p.q.pipelines, e, p.vi, p.vb, 1, hkv, prefix_len, cap, d_dim, 0);
                        }
                    };
                    try h.submitOne(&qctx, InitArgs{
                        .alloc = allocator,
                        .q = &qctx,
                        .ki = k_init.tensor,
                        .vi = v_init.tensor,
                        .ka = ka.tensor,
                        .kb = kb.tensor,
                        .va = va.tensor,
                        .vb = vb.tensor,
                    }, InitArgs.enc);

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        kn: qs.Tensor,
                        vn: qs.Tensor,
                        ka: h.OwnedTensor,
                        kb: h.OwnedTensor,
                        va: h.OwnedTensor,
                        vb: h.OwnedTensor,
                        t_new: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchKvAppend4D(p.alloc, p.q.dev, &p.q.pipelines, e, p.kn, p.ka.tensor, 1, hkv, p.t_new, cap, d_dim, prefix_len);
                            try ctl.launchKvAppend4D(p.alloc, p.q.dev, &p.q.pipelines, e, p.vn, p.va.tensor, 1, hkv, p.t_new, cap, d_dim, prefix_len);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr2.launchDagKit02(p.q.dev, &p.q.pipelines, e, p.kn, p.vn, p.kb.tensor, p.vb.tensor, @intCast(hkv), @intCast(p.t_new), @intCast(cap), @intCast(prefix_len));
                            } else {
                                try ctl.launchKvAppend4D(p.alloc, p.q.dev, &p.q.pipelines, e, p.kn, p.kb.tensor, 1, hkv, p.t_new, cap, d_dim, prefix_len);
                                try ctl.launchKvAppend4D(p.alloc, p.q.dev, &p.q.pipelines, e, p.vn, p.vb.tensor, 1, hkv, p.t_new, cap, d_dim, prefix_len);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn cmpView(a: h.OwnedTensor, b: h.OwnedTensor, valid_len: i32) h.BitCmp {
                            const ab = a.bytes();
                            const bb = b.bytes();
                            const head_stride: usize = @intCast(cap * d_dim * 2);
                            const valid_bytes: usize = @intCast(valid_len * d_dim * 2);
                            var h_sha = std.crypto.hash.sha2.Sha256.init(.{});
                            var same = true;
                            var first_mm: ?usize = null;
                            var total: usize = 0;
                            for (0..@intCast(hkv)) |hi| {
                                const off = hi * head_stride;
                                h_sha.update(ab[off .. off + valid_bytes]);
                                if (same and !std.mem.eql(u8, ab[off .. off + valid_bytes], bb[off .. off + valid_bytes])) {
                                    same = false;
                                    first_mm = total;
                                }
                                total += valid_bytes;
                            }
                            var digest: [32]u8 = undefined;
                            h_sha.final(&digest);
                            return .{ .same = same, .first_mismatch_byte = first_mm, .total_bytes = total, .ctrl_sha = digest };
                        }
                        fn check(p: *@This()) h.BitCmp {
                            const valid_len = prefix_len + p.t_new;
                            return h.mergeCmp(cmpView(p.ka, p.kb, valid_len), cmpView(p.va, p.vb, valid_len));
                        }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .kn = k_new.tensor, .vn = v_new.tensor, .ka = ka, .kb = kb, .va = va, .vb = vb, .t_new = t_new };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "KIT-02/trunk_H{d}_D{d}_T{d}_{s}", .{ hkv, d_dim, t_new, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("KIT-02");
        }

        // ── 13. SMP-05: sampleTopkShard ──────────────────────────────────────
        pub fn runSmp05(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("SMP-05");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const vocab: i32 = 248_320;
            const shards: i32 = 16;
            const k_cap: i32 = 64;
            var lparams_b1 = try h.makeF32Slice(&qctx, &.{ 1, 4 }, &.{ 0.7, 50.0, 0.95, 0.0 });
            defer lparams_b1.deinit();
            var lparams_b2 = try h.makeF32Slice(&qctx, &.{ 2, 4 }, &.{
                0.7, 50.0, 0.95, 0.0,
                1.4, 24.0, 0.85, 0.02,
            });
            defer lparams_b2.deinit();
            var mask_off = try h.makeBoolZeros(&qctx, vocab);
            defer mask_off.deinit();
            var mask_on = try h.makeBoolMask(&qctx, vocab, 0x505_AAAA);
            defer mask_on.deinit();

            var seed_idx: u64 = 0;
            inline for (.{
                .{ .tag = "bf16_W1_M0", .dt = qs.DType.bfloat16, .dt_name = "bf16", .batch = @as(i32, 1), .w = @as(i32, 1), .use_mask = false },
                .{ .tag = "bf16_W8_M1", .dt = qs.DType.bfloat16, .dt_name = "bf16", .batch = @as(i32, 1), .w = @as(i32, 8), .use_mask = true },
                .{ .tag = "f32_W1_M0", .dt = qs.DType.float32, .dt_name = "f32", .batch = @as(i32, 1), .w = @as(i32, 1), .use_mask = false },
                .{ .tag = "f32_W8_M1", .dt = qs.DType.float32, .dt_name = "f32", .batch = @as(i32, 1), .w = @as(i32, 8), .use_mask = true },
                .{ .tag = "bf16_B2_W8_M1", .dt = qs.DType.bfloat16, .dt_name = "bf16", .batch = @as(i32, 2), .w = @as(i32, 8), .use_mask = true },
            }) |v| {
                const owner = comptime pr2.fus2Pr2Owner("SMP-05", v.tag);
                const rows: i32 = v.batch * v.w;
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var logits = if (comptime v.dt == .bfloat16)
                        try h.makeBf16(&qctx, &.{ rows, vocab }, 0x505_0000 +% seed_idx * 17, dist)
                    else
                        try h.makeF32(&qctx, &.{ rows, vocab }, 0x505_0000 +% seed_idx * 17, dist);
                    defer logits.deinit();
                    var va = try h.allocZeroOut(&qctx, &.{ rows, shards, k_cap }, .float32);
                    defer va.deinit();
                    var vb = try h.allocZeroOut(&qctx, &.{ rows, shards, k_cap }, .float32);
                    defer vb.deinit();
                    var ia = try h.allocZeroOut(&qctx, &.{ rows, shards, k_cap }, .int32);
                    defer ia.deinit();
                    var ib = try h.allocZeroOut(&qctx, &.{ rows, shards, k_cap }, .int32);
                    defer ib.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        logits: qs.Tensor,
                        mask: qs.Tensor,
                        lp: qs.Tensor,
                        va: h.OwnedTensor,
                        vb: h.OwnedTensor,
                        ia: h.OwnedTensor,
                        ib: h.OwnedTensor,
                        rows: i32,
                        w: i32,
                        use_mask: bool,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchSampleTopkShard(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.va.tensor, p.ia.tensor, p.rows, p.w, vocab, vocab, shards, p.use_mask, k_cap);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr2.launchDagSmp05(v.dt == .bfloat16, v.use_mask, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.vb.tensor, p.ib.tensor, @intCast(p.rows), @intCast(shards));
                            } else {
                                try ctl.launchSampleTopkShard(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.vb.tensor, p.ib.tensor, p.rows, p.w, vocab, vocab, shards, p.use_mask, k_cap);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp {
                            return h.mergeCmp(h.compareTensorsBitExact(p.va, p.vb), h.compareTensorsBitExact(p.ia, p.ib));
                        }
                    };
                    var c: Ctx = .{
                        .alloc = allocator,
                        .q = &qctx,
                        .logits = logits.tensor,
                        .mask = if (v.use_mask) mask_on.tensor else mask_off.tensor,
                        .lp = if (v.batch == 1) lparams_b1.tensor else lparams_b2.tensor,
                        .va = va,
                        .vb = vb,
                        .ia = ia,
                        .ib = ib,
                        .rows = rows,
                        .w = v.w,
                        .use_mask = v.use_mask,
                    };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "SMP-05/{s}_{s}", .{ v.tag, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, v.dt_name, &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, v.dt_name, &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("SMP-05");
        }

        // ── 14. SMP-06: sampleTopkMerge ──────────────────────────────────────
        pub fn runSmp06(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("SMP-06");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const vocab: i32 = 248_320;
            const shards: i32 = 16;
            const k_cap: i32 = 64;
            var lparams_b1 = try h.makeF32Slice(&qctx, &.{ 1, 4 }, &.{ 0.7, 50.0, 0.95, 0.0 });
            defer lparams_b1.deinit();
            var lparams_b2 = try h.makeF32Slice(&qctx, &.{ 2, 4 }, &.{
                0.7, 50.0, 0.95, 0.0,
                1.4, 24.0, 0.85, 0.02,
            });
            defer lparams_b2.deinit();
            var mask_off = try h.makeBoolZeros(&qctx, vocab);
            defer mask_off.deinit();

            var seed_idx: u64 = 0;

            inline for (.{
                .{ .tag = "W1_D0", .batch = @as(i32, 1), .w = @as(i32, 1), .has_draft = @as(i32, 0) },
                .{ .tag = "W8_D1", .batch = @as(i32, 1), .w = @as(i32, 8), .has_draft = @as(i32, 1) },
                .{ .tag = "B2_W8_D1", .batch = @as(i32, 2), .w = @as(i32, 8), .has_draft = @as(i32, 1) },
            }) |v| {
                const owner = comptime pr2.fus2Pr2Owner("SMP-06", v.tag);
                const rows: i32 = v.batch * v.w;
                const lp_t = if (v.batch == 1) lparams_b1.tensor else lparams_b2.tensor;
                var dtoks = try h.makeI32UniqueRange(&qctx, rows, 0, vocab, 0x506_8000 +% @as(u64, @intCast(rows)) * 31 +% @as(u64, @intCast(v.batch)) * 97);
                defer dtoks.deinit();
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var logits = try h.makeBf16(&qctx, &.{ rows, vocab }, 0x506_0000 +% seed_idx * 17, dist);
                    defer logits.deinit();
                    if (v.has_draft != 0) {
                        // Boost each row's draft token into the top-K kept set (plus a second
                        // nearby token so accept_p[r] is strictly in (0, 1) and distinct per row)
                        // so `DRAFT_TOKS[row] -> DRAFT_TOKS[0]` is killed.
                        const log_s = logits.tensor.hostSlice(u16).?;
                        const dt_s = dtoks.tensor.hostSlice(i32).?;
                        const v_u: usize = @intCast(vocab);
                        for (0..@intCast(rows)) |r| {
                            const row_slice = log_s[r * v_u .. (r + 1) * v_u];
                            var rmax: f32 = -std.math.inf(f32);
                            for (row_slice) |bits| {
                                const fv = qs.bf16ToF32(bits);
                                if (std.math.isFinite(fv) and fv > rmax) rmax = fv;
                            }
                            const dt_idx: usize = @intCast(dt_s[r]);
                            const alt_idx: usize = (dt_idx + 7) % v_u;
                            row_slice[dt_idx] = qs.f32ToBf16(rmax + 0.5 + 0.125 * @as(f32, @floatFromInt(r % 7)));
                            row_slice[alt_idx] = qs.f32ToBf16(rmax + 0.25);
                        }
                    }
                    var sh_vals = try h.allocZeroOut(&qctx, &.{ rows, shards, k_cap }, .float32);
                    defer sh_vals.deinit();
                    var sh_ids = try h.allocZeroOut(&qctx, &.{ rows, shards, k_cap }, .int32);
                    defer sh_ids.deinit();

                    const ShardArgs = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        logits: qs.Tensor,
                        mask: qs.Tensor,
                        lp: qs.Tensor,
                        sv: qs.Tensor,
                        si: qs.Tensor,
                        rows: i32,
                        w: i32,
                        fn enc(p: @This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchSampleTopkShard(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.sv, p.si, p.rows, p.w, vocab, vocab, shards, false, k_cap);
                        }
                    };
                    try h.submitOne(&qctx, ShardArgs{
                        .alloc = allocator,
                        .q = &qctx,
                        .logits = logits.tensor,
                        .mask = mask_off.tensor,
                        .lp = lp_t,
                        .sv = sh_vals.tensor,
                        .si = sh_ids.tensor,
                        .rows = rows,
                        .w = v.w,
                    }, ShardArgs.enc);

                    var ia = try h.allocZeroOut(&qctx, &.{ rows, k_cap }, .int32);
                    defer ia.deinit();
                    var ib = try h.allocZeroOut(&qctx, &.{ rows, k_cap }, .int32);
                    defer ib.deinit();
                    var pa = try h.allocZeroOut(&qctx, &.{ rows, k_cap }, .float32);
                    defer pa.deinit();
                    var pb = try h.allocZeroOut(&qctx, &.{ rows, k_cap }, .float32);
                    defer pb.deinit();
                    var aa = try h.allocZeroOut(&qctx, &.{rows}, .float32);
                    defer aa.deinit();
                    var ab = try h.allocZeroOut(&qctx, &.{rows}, .float32);
                    defer ab.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        sv: qs.Tensor,
                        si: qs.Tensor,
                        lp: qs.Tensor,
                        dt: qs.Tensor,
                        ia: h.OwnedTensor,
                        ib: h.OwnedTensor,
                        pa: h.OwnedTensor,
                        pb: h.OwnedTensor,
                        aa: h.OwnedTensor,
                        ab: h.OwnedTensor,
                        rows: i32,
                        w: i32,
                        has_draft: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchSampleTopkMerge(p.alloc, p.q.dev, &p.q.pipelines, e, p.sv, p.si, p.lp, p.dt, p.ia.tensor, p.pa.tensor, p.aa.tensor, p.rows, p.w, shards, k_cap, p.has_draft);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr2.launchDagSmp06(v.has_draft != 0, p.q.dev, &p.q.pipelines, e, p.sv, p.si, p.lp, p.dt, p.ib.tensor, p.pb.tensor, p.ab.tensor, @intCast(p.rows));
                            } else {
                                try ctl.launchSampleTopkMerge(p.alloc, p.q.dev, &p.q.pipelines, e, p.sv, p.si, p.lp, p.dt, p.ib.tensor, p.pb.tensor, p.ab.tensor, p.rows, p.w, shards, k_cap, p.has_draft);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp {
                            return h.mergeCmp(h.compareTensorsBitExact(p.ia, p.ib), h.mergeCmp(h.compareTensorsBitExact(p.pa, p.pb), h.compareTensorsBitExact(p.aa, p.ab)));
                        }
                    };
                    var c: Ctx = .{
                        .alloc = allocator,
                        .q = &qctx,
                        .sv = sh_vals.tensor,
                        .si = sh_ids.tensor,
                        .lp = lp_t,
                        .dt = dtoks.tensor,
                        .ia = ia,
                        .ib = ib,
                        .pa = pa,
                        .pb = pb,
                        .aa = aa,
                        .ab = ab,
                        .rows = rows,
                        .w = v.w,
                        .has_draft = v.has_draft,
                    };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "SMP-06/{s}_{s}", .{ v.tag, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "f32_i32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "f32_i32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("SMP-06");
        }

        // ── 15. SMP-07: sampleMass ───────────────────────────────────────────
        pub fn runSmp07(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("SMP-07");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const vocab: i32 = 248_320;
            const shards: i32 = 16;
            var lparams_b1 = try h.makeF32Slice(&qctx, &.{ 1, 4 }, &.{ 0.7, 0.0, 0.95, 0.05 });
            defer lparams_b1.deinit();
            var lparams_b2 = try h.makeF32Slice(&qctx, &.{ 2, 4 }, &.{
                0.7, 0.0, 0.95, 0.05,
                1.4, 0.0, 0.85, 0.02,
            });
            defer lparams_b2.deinit();
            var mask_off = try h.makeBoolZeros(&qctx, vocab);
            defer mask_off.deinit();
            var mask_on = try h.makeBoolMask(&qctx, vocab, 0x507_AAAA);
            defer mask_on.deinit();

            var seed_idx: u64 = 0;
            inline for (.{
                .{ .tag = "bf16_W1_M0", .dt = qs.DType.bfloat16, .dt_name = "bf16", .batch = @as(i32, 1), .w = @as(i32, 1), .use_mask = false },
                .{ .tag = "bf16_W8_M1", .dt = qs.DType.bfloat16, .dt_name = "bf16", .batch = @as(i32, 1), .w = @as(i32, 8), .use_mask = true },
                .{ .tag = "f32_W8_M1", .dt = qs.DType.float32, .dt_name = "f32", .batch = @as(i32, 1), .w = @as(i32, 8), .use_mask = true },
                .{ .tag = "bf16_B2_W8_M1", .dt = qs.DType.bfloat16, .dt_name = "bf16", .batch = @as(i32, 2), .w = @as(i32, 8), .use_mask = true },
            }) |v| {
                const owner = comptime pr2.fus2Pr2Owner("SMP-07", v.tag);
                const rows: i32 = v.batch * v.w;
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var logits = if (comptime v.dt == .bfloat16)
                        try h.makeBf16(&qctx, &.{ rows, vocab }, 0x507_0000 +% seed_idx * 17, dist)
                    else
                        try h.makeF32(&qctx, &.{ rows, vocab }, 0x507_0000 +% seed_idx * 17, dist);
                    defer logits.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ rows, shards, 4 }, .float32);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ rows, shards, 4 }, .float32);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        logits: qs.Tensor,
                        mask: qs.Tensor,
                        lp: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        rows: i32,
                        w: i32,
                        use_mask: bool,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchSampleMass(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.oa.tensor, p.rows, p.w, vocab, vocab, shards, p.use_mask);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try pr2.launchDagSmp07(v.dt == .bfloat16, v.use_mask, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.ob.tensor, @intCast(p.rows), @intCast(shards));
                            } else {
                                try ctl.launchSampleMass(p.alloc, p.q.dev, &p.q.pipelines, e, p.logits, p.mask, p.lp, p.ob.tensor, p.rows, p.w, vocab, vocab, shards, p.use_mask);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{
                        .alloc = allocator,
                        .q = &qctx,
                        .logits = logits.tensor,
                        .mask = if (v.use_mask) mask_on.tensor else mask_off.tensor,
                        .lp = if (v.batch == 1) lparams_b1.tensor else lparams_b2.tensor,
                        .oa = oa,
                        .ob = ob,
                        .rows = rows,
                        .w = v.w,
                        .use_mask = v.use_mask,
                    };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "SMP-07/{s}_{s}", .{ v.tag, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, v.dt_name, &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, v.dt_name, &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("SMP-07");
        }

        // ── 16. DRF-04: q4dflash2Swiglu ──────────────────────────────────────
        pub fn runDrf04(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("DRF-04");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const inter: i32 = 6144;
            var seed_idx: u64 = 0;

            inline for ([_]struct { owner_tag: []const u8, b_len: i32 }{
                .{ .owner_tag = "B1", .b_len = 1 },
                .{ .owner_tag = "B8", .b_len = 8 },
            }) |sh| {
                const b_len = sh.b_len;
                const owner = comptime cand1b.fus2Pr1bOwner("DRF-04", sh.owner_tag);
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var gu = try h.makeBf16(&qctx, &.{ 1, b_len, 2 * inter }, 0xD04_0000 +% seed_idx * 17, dist);
                    defer gu.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 1, b_len, inter }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 1, b_len, inter }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        gu: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        b_len: i32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchDflash2Swiglu(p.alloc, p.q.dev, &p.q.pipelines, e, p.gu, p.oa.tensor, p.b_len, inter);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try cand1b.launchDrf04(p.q.dev, &p.q.pipelines, e, p.gu, p.ob.tensor, p.b_len, inter);
                            } else {
                                try ctl.launchDflash2Swiglu(p.alloc, p.q.dev, &p.q.pipelines, e, p.gu, p.ob.tensor, p.b_len, inter);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .gu = gu.tensor, .oa = oa, .ob = ob, .b_len = b_len };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "DRF-04/B{d}_I{d}_{s}", .{ b_len, inter, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("DRF-04");
        }

        // ── 17. DRF-05: q4dflash2QkvNormRope (solo + batch) ──────────────────
        pub fn runDrf05(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("DRF-05");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const hq: i32 = 16;
            const hkv: i32 = 2;
            const d_dim: i32 = 128;
            const q_len: i32 = 8;
            var fmeta = try h.makeF32Slice(&qctx, &.{2}, &.{ 1e-6, @log(@as(f32, 10_000_000.0)) });
            defer fmeta.deinit();

            const Mode = struct { owner_tag: []const u8, tag: []const u8, batch: i32, is_batch: bool };
            var seed_idx: u64 = 0;

            inline for ([_]Mode{
                .{ .owner_tag = "solo_B1", .tag = "solo", .batch = 1, .is_batch = false },
                .{ .owner_tag = "batch_B4", .tag = "batch", .batch = 4, .is_batch = true },
            }) |m| {
                const owner = comptime cand1b.fus2Pr1bOwner("DRF-05", m.owner_tag);
                var pos_arr = try h.makeI32Positions(&qctx, m.batch, 1, 1024, 0xD05_6000 +% @as(u64, @intCast(m.batch)) * 29);
                defer pos_arr.deinit();
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var qkv = try h.makeBf16(&qctx, &.{ m.batch, q_len, (hq + 2 * hkv) * d_dim }, 0xD05_0000 +% seed_idx * 17, dist);
                    defer qkv.deinit();
                    var qn = try h.makeBf16(&qctx, &.{d_dim}, 0xD05_2000 +% seed_idx * 19, dist);
                    defer qn.deinit();
                    var kn = try h.makeBf16(&qctx, &.{d_dim}, 0xD05_4000 +% seed_idx * 23, dist);
                    defer kn.deinit();

                    var qa = try h.allocZeroOut(&qctx, &.{ m.batch, hq, q_len, d_dim }, .bfloat16);
                    defer qa.deinit();
                    var qb = try h.allocZeroOut(&qctx, &.{ m.batch, hq, q_len, d_dim }, .bfloat16);
                    defer qb.deinit();
                    var ka = try h.allocZeroOut(&qctx, &.{ m.batch, hkv, q_len, d_dim }, .bfloat16);
                    defer ka.deinit();
                    var kb = try h.allocZeroOut(&qctx, &.{ m.batch, hkv, q_len, d_dim }, .bfloat16);
                    defer kb.deinit();
                    var va = try h.allocZeroOut(&qctx, &.{ m.batch, hkv, q_len, d_dim }, .bfloat16);
                    defer va.deinit();
                    var vb = try h.allocZeroOut(&qctx, &.{ m.batch, hkv, q_len, d_dim }, .bfloat16);
                    defer vb.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        is_batch: bool,
                        batch: i32,
                        qkv: qs.Tensor,
                        qn: qs.Tensor,
                        kn: qs.Tensor,
                        pos: qs.Tensor,
                        fm: qs.Tensor,
                        qa: h.OwnedTensor,
                        qb: h.OwnedTensor,
                        ka: h.OwnedTensor,
                        kb: h.OwnedTensor,
                        va: h.OwnedTensor,
                        vb: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchDflash2QkvNormRope(p.alloc, p.q.dev, &p.q.pipelines, e, p.is_batch, p.qkv, p.qn, p.kn, p.pos, p.fm, p.qa.tensor, p.ka.tensor, p.va.tensor, p.batch, q_len, hq, hkv, d_dim);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try cand1b.launchDrf05(p.q.dev, &p.q.pipelines, e, p.qkv, p.qn, p.kn, p.pos, p.qb.tensor, p.kb.tensor, p.vb.tensor, p.batch, q_len, hq, hkv, d_dim, 1e-6, @log(@as(f32, 10_000_000.0)));
                            } else {
                                try ctl.launchDflash2QkvNormRope(p.alloc, p.q.dev, &p.q.pipelines, e, p.is_batch, p.qkv, p.qn, p.kn, p.pos, p.fm, p.qb.tensor, p.kb.tensor, p.vb.tensor, p.batch, q_len, hq, hkv, d_dim);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp {
                            return h.mergeCmp(h.compareTensorsBitExact(p.qa, p.qb), h.mergeCmp(h.compareTensorsBitExact(p.ka, p.kb), h.compareTensorsBitExact(p.va, p.vb)));
                        }
                    };
                    var c: Ctx = .{
                        .alloc = allocator,
                        .q = &qctx,
                        .is_batch = m.is_batch,
                        .batch = m.batch,
                        .qkv = qkv.tensor,
                        .qn = qn.tensor,
                        .kn = kn.tensor,
                        .pos = pos_arr.tensor,
                        .fm = fmeta.tensor,
                        .qa = qa,
                        .qb = qb,
                        .ka = ka,
                        .kb = kb,
                        .va = va,
                        .vb = vb,
                    };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "DRF-05/{s}_B{d}_Q{d}_{s}", .{ m.tag, m.batch, q_len, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }
            try Runner.endRow("DRF-05");
        }

        // ── 18. DRF-06: q4dflash2KvNormRopeRing ──────────────────────────────
        pub fn runDrf06(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("DRF-06");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const hkv: i32 = 2;
            const d_dim: i32 = 128;
            const ring_cap: i32 = 2048;
            var fmeta = try h.makeF32Slice(&qctx, &.{2}, &.{ 1e-6, @log(@as(f32, 10_000_000.0)) });
            defer fmeta.deinit();
            var dep_in = try h.makeI32Scalar(&qctx, 5);
            defer dep_in.deinit();

            var seed_idx: u64 = 0;

            // Sub-test 1 & 2: seq + posarr at B in {1, 8}
            inline for ([_]struct { owner_tag: []const u8, tag: []const u8, b_len: i32, pos_is_array: bool }{
                .{ .owner_tag = "seq_B1", .tag = "seq", .b_len = 1, .pos_is_array = false },
                .{ .owner_tag = "seq_B8", .tag = "seq", .b_len = 8, .pos_is_array = false },
                .{ .owner_tag = "posarr_B1", .tag = "posarr", .b_len = 1, .pos_is_array = true },
                .{ .owner_tag = "posarr_B8", .tag = "posarr", .b_len = 8, .pos_is_array = true },
            }) |m| {
                const owner = comptime cand1b.fus2Pr1bOwner("DRF-06", m.owner_tag);
                var pos_arr = if (m.pos_is_array)
                    try h.makeI32Positions(&qctx, m.b_len, 1, 1024, 0xD06_3000 +% @as(u64, @intCast(m.b_len)) * 29)
                else
                    try h.makeI32Slice(&qctx, &.{2}, &.{ 128, m.b_len });
                defer pos_arr.deinit();

                for (active_dists) |dist| {
                    seed_idx += 1;
                    var kv = try h.makeBf16(&qctx, &.{ 1, m.b_len, 2 * hkv * d_dim }, 0xD06_0000 +% seed_idx * 17, dist);
                    defer kv.deinit();
                    var kn = try h.makeBf16(&qctx, &.{d_dim}, 0xD06_2000 +% seed_idx * 19, dist);
                    defer kn.deinit();
                    var ka = try h.allocZeroOut(&qctx, &.{ 1, hkv, m.b_len, d_dim }, .bfloat16);
                    defer ka.deinit();
                    var kb = try h.allocZeroOut(&qctx, &.{ 1, hkv, m.b_len, d_dim }, .bfloat16);
                    defer kb.deinit();
                    var va = try h.allocZeroOut(&qctx, &.{ 1, hkv, m.b_len, d_dim }, .bfloat16);
                    defer va.deinit();
                    var vb = try h.allocZeroOut(&qctx, &.{ 1, hkv, m.b_len, d_dim }, .bfloat16);
                    defer vb.deinit();

                    const Ctx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        pos_is_array: bool,
                        b_len: i32,
                        kv: qs.Tensor,
                        kn: qs.Tensor,
                        pos: qs.Tensor,
                        fm: qs.Tensor,
                        ka: h.OwnedTensor,
                        kb: h.OwnedTensor,
                        va: h.OwnedTensor,
                        vb: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchDflash2KvNormRope(p.alloc, p.q.dev, &p.q.pipelines, e, p.pos_is_array, p.kv, p.kn, p.pos, p.fm, p.ka.tensor, p.va.tensor, p.b_len, hkv, d_dim);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime owner == .fused_dag) {
                                try cand1b.launchDrf06Split(p.q.dev, &p.q.pipelines, e, p.pos_is_array, p.kv, p.kn, p.pos, p.kb.tensor, p.vb.tensor, p.b_len, hkv, d_dim, 1e-6, @log(@as(f32, 10_000_000.0)));
                            } else {
                                try ctl.launchDflash2KvNormRope(p.alloc, p.q.dev, &p.q.pipelines, e, p.pos_is_array, p.kv, p.kn, p.pos, p.fm, p.kb.tensor, p.vb.tensor, p.b_len, hkv, d_dim);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp {
                            return h.mergeCmp(h.compareTensorsBitExact(p.ka, p.kb), h.compareTensorsBitExact(p.va, p.vb));
                        }
                    };
                    var c: Ctx = .{ .alloc = allocator, .q = &qctx, .pos_is_array = m.pos_is_array, .b_len = m.b_len, .kv = kv.tensor, .kn = kn.tensor, .pos = pos_arr.tensor, .fm = fmeta.tensor, .ka = ka, .kb = kb, .va = va, .vb = vb };
                    var kbuf: [96]u8 = undefined;
                    const key = try std.fmt.bufPrint(&kbuf, "DRF-06/{s}_B{d}_{s}", .{ m.tag, m.b_len, dist.tag() });
                    if (comptime owner == .fused_dag) {
                        try Runner.runCandidatePair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    } else {
                        try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                    }
                }
            }

            // Sub-test 3: posarr unified + Sub-test 4: ring_write_inplace at B in {1, 8}
            inline for ([_]struct { b_len: i32, u_tag: []const u8, r_tag: []const u8 }{
                .{ .b_len = 1, .u_tag = "posarr_u_B1", .r_tag = "ring_write_inplace_B1" },
                .{ .b_len = 8, .u_tag = "posarr_u_B8", .r_tag = "ring_write_inplace_B8" },
            }) |sh| {
                const b_len = sh.b_len;
                const u_owner = comptime cand1b.fus2Pr1bOwner("DRF-06", sh.u_tag);
                const r_owner = comptime cand1b.fus2Pr1bOwner("DRF-06", sh.r_tag);
                var pos_u = try h.makeI32Positions(&qctx, b_len, 1, 1024, 0xD06_4000 +% @as(u64, @intCast(b_len)) * 31);
                defer pos_u.deinit();
                var meta = try h.makeI32Slice(&qctx, &.{3}, &.{ ring_cap - 4, b_len, ring_cap }); // wraps across cap=2048 when b_len=8
                defer meta.deinit();
                for (active_dists) |dist| {
                    seed_idx += 1;
                    var kv = try h.makeBf16(&qctx, &.{ 1, b_len, 2 * hkv * d_dim }, 0xD06_5000 +% seed_idx * 17, dist);
                    defer kv.deinit();
                    var kn = try h.makeBf16(&qctx, &.{d_dim}, 0xD06_6000 +% seed_idx * 19, dist);
                    defer kn.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 2, hkv, b_len, d_dim }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 2, hkv, b_len, d_dim }, .bfloat16);
                    defer ob.deinit();

                    const UCtx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        b_len: i32,
                        kv: qs.Tensor,
                        kn: qs.Tensor,
                        pos: qs.Tensor,
                        fm: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchDflash2KvNormRopePosArrUnified(p.alloc, p.q.dev, &p.q.pipelines, e, p.kv, p.kn, p.pos, p.fm, p.oa.tensor, p.b_len, hkv, d_dim);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime u_owner == .fused_dag) {
                                try cand1b.launchDrf06Unified(p.q.dev, &p.q.pipelines, e, p.kv, p.kn, p.pos, p.ob.tensor, p.b_len, hkv, d_dim, 1e-6, @log(@as(f32, 10_000_000.0)));
                            } else {
                                try ctl.launchDflash2KvNormRopePosArrUnified(p.alloc, p.q.dev, &p.q.pipelines, e, p.kv, p.kn, p.pos, p.fm, p.ob.tensor, p.b_len, hkv, d_dim);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var uc: UCtx = .{ .alloc = allocator, .q = &qctx, .b_len = b_len, .kv = kv.tensor, .kn = kn.tensor, .pos = pos_u.tensor, .fm = fmeta.tensor, .oa = oa, .ob = ob };
                    var kbuf: [96]u8 = undefined;
                    const ku = try std.fmt.bufPrint(&kbuf, "DRF-06/posarr_u_B{d}_{s}", .{ b_len, dist.tag() });
                    if (comptime u_owner == .fused_dag) {
                        try Runner.runCandidatePair(ku, "bf16", &uc, UCtx.runA, UCtx.runB, UCtx.check);
                    } else {
                        try Runner.runPair(ku, "bf16", &uc, UCtx.runA, UCtx.runB, UCtx.check);
                    }

                    // ring_write_inplace
                    var kv_in = try h.makeBf16(&qctx, &.{ 2, hkv, b_len, d_dim }, 0xD06_7000 +% seed_idx * 23, dist);
                    defer kv_in.deinit();
                    var ring_a = try h.makeBf16(&qctx, &.{ 2, hkv, ring_cap, d_dim }, 0xD06_8000 +% seed_idx * 29, dist);
                    defer ring_a.deinit();
                    var ring_b = try h.makeBf16(&qctx, &.{ 2, hkv, ring_cap, d_dim }, 0xD06_8000 +% seed_idx * 29, dist);
                    defer ring_b.deinit();
                    var dep_a = try h.allocZeroOut(&qctx, &.{1}, .int32);
                    defer dep_a.deinit();
                    var dep_b = try h.allocZeroOut(&qctx, &.{1}, .int32);
                    defer dep_b.deinit();

                    const RCtx = struct {
                        alloc: std.mem.Allocator,
                        q: *qs.Context,
                        b_len: i32,
                        kv_in: qs.Tensor,
                        ra: h.OwnedTensor,
                        rb: h.OwnedTensor,
                        dep_in: qs.Tensor,
                        meta: qs.Tensor,
                        da: h.OwnedTensor,
                        db: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            try ctl.launchDflash2RingWriteInplace(p.alloc, p.q.dev, &p.q.pipelines, e, p.kv_in, p.ra.tensor, p.dep_in, p.meta, p.da.tensor, hkv, d_dim, p.b_len);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (comptime r_owner == .fused_dag) {
                                try cand1b.launchDrf06RingWriteInplace(p.q.dev, &p.q.pipelines, e, p.kv_in, p.rb.tensor, p.dep_in, p.meta, p.db.tensor, hkv, d_dim, p.b_len, ring_cap);
                            } else {
                                try ctl.launchDflash2RingWriteInplace(p.alloc, p.q.dev, &p.q.pipelines, e, p.kv_in, p.rb.tensor, p.dep_in, p.meta, p.db.tensor, hkv, d_dim, p.b_len);
                            }
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                        fn check(p: *@This()) h.BitCmp {
                            return h.mergeCmp(h.compareTensorsBitExact(p.da, p.db), h.compareTensorsBitExact(p.ra, p.rb));
                        }
                    };
                    var rc: RCtx = .{ .alloc = allocator, .q = &qctx, .b_len = b_len, .kv_in = kv_in.tensor, .ra = ring_a, .rb = ring_b, .dep_in = dep_in.tensor, .meta = meta.tensor, .da = dep_a, .db = dep_b };
                    const kr = try std.fmt.bufPrint(&kbuf, "DRF-06/ring_write_inplace_B{d}_{s}", .{ b_len, dist.tag() });
                    if (comptime r_owner == .fused_dag) {
                        try Runner.runCandidatePair(kr, "bf16", &rc, RCtx.runA, RCtx.runB, RCtx.check);
                    } else {
                        try Runner.runPair(kr, "bf16", &rc, RCtx.runA, RCtx.runB, RCtx.check);
                    }
                }
            }
            try Runner.endRow("DRF-06");
        }

        // ── 19. DRF-07: q4dflash2RingWriteBatch + pool import/export ─────────
        pub fn runDrf07(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("DRF-07");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            const hkv: i32 = 2;
            const d_dim: i32 = 128;
            const n_slots: i32 = 4;
            const ring_cap: i32 = 2048;
            const m_acc: i32 = 8;
            var seed_idx: u64 = 0;

            var dep = try h.makeI32Scalar(&qctx, 7);
            defer dep.deinit();
            const dst_meta_vals = [_]i32{ 0, 10, 0, 11, 1, 200, 1, 201, 2, 2047, 2, 0, 3, 512, 3, 513 };
            var dst_meta = try h.makeI32Slice(&qctx, &.{16}, &dst_meta_vals);
            defer dst_meta.deinit();
            // `src_head=200 + len=128 = 328 >= src_cap=256` and `src_head=1980 + len=128 = 2108 >= ring_cap=2048`
            // both exercise the ring wrap-around branch in `drf07_hooks.qkh.hpp`.
            var imp_meta = try h.makeI32Slice(&qctx, &.{8}, &.{ 1, 200, 128, 256, ring_cap, 0, 0, 0 });
            defer imp_meta.deinit();
            var exp_meta = try h.makeI32Slice(&qctx, &.{8}, &.{ 1, 1980, 128, ring_cap, 0, 0, 0, 0 });
            defer exp_meta.deinit();

            const wb_owner = comptime cand1b.fus2Pr1bOwner("DRF-07", "ring_write_M8");
            const imp_owner = comptime cand1b.fus2Pr1bOwner("DRF-07", "pool_import_L128");
            const exp_owner = comptime cand1b.fus2Pr1bOwner("DRF-07", "pool_export_R2048");

            for (active_dists) |dist| {
                seed_idx += 1;
                // 1. ring_write_batch
                var pa = try h.makeBf16(&qctx, &.{ n_slots, 2, hkv, ring_cap, d_dim }, 0xD07_0000 +% seed_idx * 17, dist);
                defer pa.deinit();
                var pb = try h.makeBf16(&qctx, &.{ n_slots, 2, hkv, ring_cap, d_dim }, 0xD07_0000 +% seed_idx * 17, dist);
                defer pb.deinit();
                var kv_all = try h.makeBf16(&qctx, &.{ 2, hkv, m_acc, d_dim }, 0xD07_2000 +% seed_idx * 19, dist);
                defer kv_all.deinit();
                var sa = try h.allocZeroOut(&qctx, &.{1}, .int32);
                defer sa.deinit();
                var sb = try h.allocZeroOut(&qctx, &.{1}, .int32);
                defer sb.deinit();

                const WBCtx = struct {
                    alloc: std.mem.Allocator,
                    q: *qs.Context,
                    kv: qs.Tensor,
                    pa: h.OwnedTensor,
                    pb: h.OwnedTensor,
                    dep: qs.Tensor,
                    meta: qs.Tensor,
                    sa: h.OwnedTensor,
                    sb: h.OwnedTensor,
                    fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                        try ctl.launchDflash2RingWriteBatch(p.alloc, p.q.dev, &p.q.pipelines, e, p.kv, p.pa.tensor, p.dep, p.meta, p.sa.tensor, hkv, d_dim, ring_cap, m_acc);
                    }
                    fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                        if (comptime wb_owner == .fused_dag) {
                            try cand1b.launchDrf07RingCopySync(p.q.dev, &p.q.pipelines, e, 0, p.kv, p.pb.tensor, p.dep, p.meta, p.sb.tensor, hkv, d_dim, ring_cap, m_acc);
                        } else {
                            try ctl.launchDflash2RingWriteBatch(p.alloc, p.q.dev, &p.q.pipelines, e, p.kv, p.pb.tensor, p.dep, p.meta, p.sb.tensor, hkv, d_dim, ring_cap, m_acc);
                        }
                    }
                    fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                    fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                    fn check(p: *@This()) h.BitCmp {
                        return h.mergeCmp(h.compareTensorsBitExact(p.sa, p.sb), h.compareTensorsBitExact(p.pa, p.pb));
                    }
                };
                var wbc: WBCtx = .{ .alloc = allocator, .q = &qctx, .kv = kv_all.tensor, .pa = pa, .pb = pb, .dep = dep.tensor, .meta = dst_meta.tensor, .sa = sa, .sb = sb };
                var kbuf: [96]u8 = undefined;
                const kw = try std.fmt.bufPrint(&kbuf, "DRF-07/ring_write_M{d}_{s}", .{ m_acc, dist.tag() });
                if (comptime wb_owner == .fused_dag) {
                    try Runner.runCandidatePair(kw, "bf16", &wbc, WBCtx.runA, WBCtx.runB, WBCtx.check);
                } else {
                    try Runner.runPair(kw, "bf16", &wbc, WBCtx.runA, WBCtx.runB, WBCtx.check);
                }

                // 2. pool_import_row
                var src_kv = try h.makeBf16(&qctx, &.{ 2, hkv, 256, d_dim }, 0xD07_4000 +% seed_idx * 23, dist);
                defer src_kv.deinit();
                const ImpCtx = struct {
                    alloc: std.mem.Allocator,
                    q: *qs.Context,
                    src: qs.Tensor,
                    pa: h.OwnedTensor,
                    pb: h.OwnedTensor,
                    dep: qs.Tensor,
                    meta: qs.Tensor,
                    sa: h.OwnedTensor,
                    sb: h.OwnedTensor,
                    fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                        try ctl.launchDflash2PoolImportRow(p.alloc, p.q.dev, &p.q.pipelines, e, p.src, p.pa.tensor, p.dep, p.meta, p.sa.tensor, hkv, d_dim, 128);
                    }
                    fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                        if (comptime imp_owner == .fused_dag) {
                            try cand1b.launchDrf07RingCopySync(p.q.dev, &p.q.pipelines, e, 1, p.src, p.pb.tensor, p.dep, p.meta, p.sb.tensor, hkv, d_dim, ring_cap, 128);
                        } else {
                            try ctl.launchDflash2PoolImportRow(p.alloc, p.q.dev, &p.q.pipelines, e, p.src, p.pb.tensor, p.dep, p.meta, p.sb.tensor, hkv, d_dim, 128);
                        }
                    }
                    fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                    fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                    fn check(p: *@This()) h.BitCmp {
                        return h.mergeCmp(h.compareTensorsBitExact(p.sa, p.sb), h.compareTensorsBitExact(p.pa, p.pb));
                    }
                };
                var ic: ImpCtx = .{ .alloc = allocator, .q = &qctx, .src = src_kv.tensor, .pa = pa, .pb = pb, .dep = dep.tensor, .meta = imp_meta.tensor, .sa = sa, .sb = sb };
                const ki = try std.fmt.bufPrint(&kbuf, "DRF-07/pool_import_L128_{s}", .{dist.tag()});
                if (comptime imp_owner == .fused_dag) {
                    try Runner.runCandidatePair(ki, "bf16", &ic, ImpCtx.runA, ImpCtx.runB, ImpCtx.check);
                } else {
                    try Runner.runPair(ki, "bf16", &ic, ImpCtx.runA, ImpCtx.runB, ImpCtx.check);
                }

                // 3. pool_export_row
                var oa = try h.allocZeroOut(&qctx, &.{ 2, hkv, ring_cap, d_dim }, .bfloat16);
                defer oa.deinit();
                var ob = try h.allocZeroOut(&qctx, &.{ 2, hkv, ring_cap, d_dim }, .bfloat16);
                defer ob.deinit();
                const ExpCtx = struct {
                    alloc: std.mem.Allocator,
                    q: *qs.Context,
                    pool: qs.Tensor,
                    dep: qs.Tensor,
                    meta: qs.Tensor,
                    oa: h.OwnedTensor,
                    ob: h.OwnedTensor,
                    fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                        try ctl.launchDflash2PoolExportRow(p.alloc, p.q.dev, &p.q.pipelines, e, p.pool, p.dep, p.meta, p.oa.tensor, hkv, d_dim, ring_cap);
                    }
                    fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                        if (comptime exp_owner == .fused_dag) {
                            try cand1b.launchDrf07PoolExportRow(p.q.dev, &p.q.pipelines, e, p.pool, p.meta, p.ob.tensor, hkv, d_dim, ring_cap);
                        } else {
                            try ctl.launchDflash2PoolExportRow(p.alloc, p.q.dev, &p.q.pipelines, e, p.pool, p.dep, p.meta, p.ob.tensor, hkv, d_dim, ring_cap);
                        }
                    }
                    fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                    fn runB(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encB); }
                    fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                };
                var ec: ExpCtx = .{ .alloc = allocator, .q = &qctx, .pool = pa.tensor, .dep = dep.tensor, .meta = exp_meta.tensor, .oa = oa, .ob = ob };
                const ke = try std.fmt.bufPrint(&kbuf, "DRF-07/pool_export_R{d}_{s}", .{ ring_cap, dist.tag() });
                if (comptime exp_owner == .fused_dag) {
                    try Runner.runCandidatePair(ke, "bf16", &ec, ExpCtx.runA, ExpCtx.runB, ExpCtx.check);
                } else {
                    try Runner.runPair(ke, "bf16", &ec, ExpCtx.runA, ExpCtx.runB, ExpCtx.check);
                }
            }
            try Runner.endRow("DRF-07");
        }

        // ── 20. QS-01: qsExtLlmFused (Quicksilver production ext.llm ops) ────
        // Note: QS-01 and QS-02 currently invoke live in-tree Quicksilver ops as controls;
        // any future FUS PR replacing one of those ops MUST freeze a reference copy first
        // so control and candidate never alias the same implementation.
        pub fn runQs01(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("QS-01");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;

            for (active_dists) |dist| {
                seed_idx += 1;
                var kbuf: [96]u8 = undefined;

                // 1. rmsNormResidual ([8, 2048] bf16)
                {
                    var x = try h.makeBf16(&qctx, &.{ 8, 2048 }, 0x901_0000 +% seed_idx * 17, dist);
                    defer x.deinit();
                    var r = try h.makeBf16(&qctx, &.{ 8, 2048 }, 0x901_1000 +% seed_idx * 19, dist);
                    defer r.deinit();
                    var w = try h.makeBf16(&qctx, &.{2048}, 0x901_2000 +% seed_idx * 23, dist);
                    defer w.deinit();
                    var ax = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer ax.deinit();
                    var bx = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer bx.deinit();
                    var an = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer an.deinit();
                    var bn = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer bn.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        x: qs.Tensor,
                        r: qs.Tensor,
                        w: qs.Tensor,
                        ax: h.OwnedTensor,
                        bx: h.OwnedTensor,
                        an: h.OwnedTensor,
                        bn: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.rmsNormResidual(p.q.dev, &p.q.pipelines, e, p.x, p.r, p.w, p.ax.tensor, p.an.tensor, 1e-6); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.rmsNormResidual(p.q.dev, &p.q.pipelines, e, p.x, p.r, p.w, p.bx.tensor, p.bn.tensor, 1e-6); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-01/rmsres", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.mergeCmp(h.compareTensorsBitExact(p.ax, p.bx), h.compareTensorsBitExact(p.an, p.bn)); }
                    };
                    var c: Ctx = .{ .q = &qctx, .x = x.tensor, .r = r.tensor, .w = w.tensor, .ax = ax, .bx = bx, .an = an, .bn = bn };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-01/rmsnorm_residual_M8_H2048_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 2. fusedGateUp (SwiGLU + GeGLU, [1, 8, 12288] -> [1, 8, 6144])
                for ([_]bool{ false, true }) |is_geglu| {
                    var gu = try h.makeBf16(&qctx, &.{ 1, 8, 12288 }, 0x901_3000 +% seed_idx * 17, dist);
                    defer gu.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 1, 8, 6144 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 1, 8, 6144 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        gu: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        geglu: bool,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (p.geglu) try qs.ext.llm.fusedGeglu(p.q.dev, &p.q.pipelines, e, p.gu, p.oa.tensor) else try qs.ext.llm.fusedSwiglu(p.q.dev, &p.q.pipelines, e, p.gu, p.oa.tensor);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            if (p.geglu) try qs.ext.llm.fusedGeglu(p.q.dev, &p.q.pipelines, e, p.gu, p.ob.tensor) else try qs.ext.llm.fusedSwiglu(p.q.dev, &p.q.pipelines, e, p.gu, p.ob.tensor);
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-01/gateup", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .gu = gu.tensor, .oa = oa, .ob = ob, .geglu = is_geglu };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-01/{s}_M8_I6144_{s}", .{ if (is_geglu) "fused_geglu" else "fused_swiglu", dist.tag() });
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 3. Step.ropePagedAppend (HQ=16, HKV=2, D=256, M=8) via KvPool
                // Re-pinned in CTRL_FIDELITY.tsv under #225: hashes q_out + full K/V cache
                // read back via KvPool.readLayerKv (196608 bytes = 65536 q + 65536 K + 65536 V).
                {
                    const hq: i32 = 16;
                    const hkv: i32 = 2;
                    const d: i32 = 256;
                    const m: i32 = 8;
                    const rcfg: qs.kv.RopeAppendConfig = .{ .hq = @intCast(hq), .rope_dims = 64, .rope_theta = 10_000_000.0, .eps = 1e-6 };
                    var qkv = try h.makeBf16(&qctx, &.{ m, (hq + 2 * hkv) * d }, 0x901_4000 +% seed_idx * 17, dist);
                    defer qkv.deinit();
                    var qn = try h.makeBf16(&qctx, &.{d}, 0x901_4100 +% seed_idx * 19, dist);
                    defer qn.deinit();
                    var kn = try h.makeBf16(&qctx, &.{d}, 0x901_4200 +% seed_idx * 23, dist);
                    defer kn.deinit();
                    var pos = try h.makeI32Positions(&qctx, m, 1, 512, 0x901_4300 +% seed_idx * 27);
                    defer pos.deinit();
                    var qa = try h.allocZeroOut(&qctx, &.{ m, hq, d }, .bfloat16);
                    defer qa.deinit();
                    var qb = try h.allocZeroOut(&qctx, &.{ m, hq, d }, .bfloat16);
                    defer qb.deinit();
                    var ka = try h.allocZeroOut(&qctx, &.{ 4, 16, hkv, d }, .bfloat16);
                    defer ka.deinit();
                    var kb = try h.allocZeroOut(&qctx, &.{ 4, 16, hkv, d }, .bfloat16);
                    defer kb.deinit();
                    var va = try h.allocZeroOut(&qctx, &.{ 4, 16, hkv, d }, .bfloat16);
                    defer va.deinit();
                    var vb = try h.allocZeroOut(&qctx, &.{ 4, 16, hkv, d }, .bfloat16);
                    defer vb.deinit();

                    const bpp = try qs.kv.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = @intCast(hkv), .head_dim = @intCast(d) }, 16);
                    var led_a = try qs.kv.Ledger.init(allocator, .{ .max_slots = 2, .num_pages = 4, .page_size = 16, .bytes_per_page = bpp, .state_kinds = .attention_only, .enforce_owner_thread = true });
                    defer led_a.deinit();
                    var pool_a = try qs.kv.KvPool.init(allocator, &qctx, &led_a, .{ .num_layers = 1, .num_kv_heads = @intCast(hkv), .head_dim = @intCast(d) });
                    defer pool_a.deinit();
                    var led_b = try qs.kv.Ledger.init(allocator, .{ .max_slots = 2, .num_pages = 4, .page_size = 16, .bytes_per_page = bpp, .state_kinds = .attention_only, .enforce_owner_thread = true });
                    defer led_b.deinit();
                    var pool_b = try qs.kv.KvPool.init(allocator, &qctx, &led_b, .{ .num_layers = 1, .num_kv_heads = @intCast(hkv), .head_dim = @intCast(d) });
                    defer pool_b.deinit();
                    var arena_a = try h.allocArena(&qctx, 4 * 1024 * 1024);
                    defer arena_a.deinit();
                    var arena_b = try h.allocArena(&qctx, 4 * 1024 * 1024);
                    defer arena_b.deinit();
                    const seq_a = try pool_a.open();
                    defer _ = pool_a.end(seq_a, 0, null) catch {};
                    const seq_b = try pool_b.open();
                    defer _ = pool_b.end(seq_b, 0, null) catch {};
                    const toks = [_]i32{ 1, 2, 3, 4, 5, 6, 7, 8 };

                    const Ctx = struct {
                        q: *qs.Context,
                        pool_a: *qs.kv.KvPool,
                        pool_b: *qs.kv.KvPool,
                        arena_a: *qs.Arena,
                        arena_b: *qs.Arena,
                        seq_a: qs.kv.SeqHandle,
                        seq_b: qs.kv.SeqHandle,
                        toks: []const i32,
                        qkv: qs.Tensor,
                        qn: qs.Tensor,
                        kn: qs.Tensor,
                        pos: qs.Tensor,
                        qa: h.OwnedTensor,
                        qb: h.OwnedTensor,
                        ka: h.OwnedTensor,
                        kb: h.OwnedTensor,
                        va: h.OwnedTensor,
                        vb: h.OwnedTensor,
                        cfg: qs.kv.RopeAppendConfig,
                        fn runA(p: *@This()) anyerror!void {
                            _ = try p.pool_a.rewind(p.seq_a, 0);
                            var st = try qs.llm.Step.begin(p.q, p.arena_a);
                            defer st.deinit();
                            const l = try st.bindKv(p.pool_a, &.{.{ .seq = p.seq_a, .append = 8, .tokens = p.toks }}, .{});
                            const q_rot = try st.ropePagedAppend(l, 0, p.qkv, p.qn, p.kn, p.pos, p.cfg);
                            try st.submit();
                            _ = try st.wait();
                            @memcpy(p.qa.tensor.hostSlice(u16).?, q_rot.hostSlice(u16).?);
                            try p.pool_a.readLayerKv(0, p.ka.bytesMut(), p.va.bytesMut());
                        }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-01/rope_kv", p, struct {
                                fn go(s: *@This().P) anyerror!void {
                                    _ = try s.pool_b.rewind(s.seq_b, 0);
                                    var st = try qs.llm.Step.begin(s.q, s.arena_b);
                                    defer st.deinit();
                                    const l = try st.bindKv(s.pool_b, &.{.{ .seq = s.seq_b, .append = 8, .tokens = s.toks }}, .{});
                                    const q_rot = try st.ropePagedAppend(l, 0, s.qkv, s.qn, s.kn, s.pos, s.cfg);
                                    try st.submit();
                                    _ = try st.wait();
                                    @memcpy(s.qb.tensor.hostSlice(u16).?, q_rot.hostSlice(u16).?);
                                    try s.pool_b.readLayerKv(0, s.kb.bytesMut(), s.vb.bytesMut());
                                }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp {
                            return h.mergeCmp(h.compareTensorsBitExact(p.qa, p.qb), h.mergeCmp(h.compareTensorsBitExact(p.ka, p.kb), h.compareTensorsBitExact(p.va, p.vb)));
                        }
                    };
                    var c: Ctx = .{ .q = &qctx, .pool_a = &pool_a, .pool_b = &pool_b, .arena_a = &arena_a, .arena_b = &arena_b, .seq_a = seq_a, .seq_b = seq_b, .toks = &toks, .qkv = qkv.tensor, .qn = qn.tensor, .kn = kn.tensor, .pos = pos.tensor, .qa = qa, .qb = qb, .ka = ka, .kb = kb, .va = va, .vb = vb, .cfg = rcfg };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-01/rope_paged_kv_M8_D256_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 4. Step.pagedAttention (B=1, SQ=1, HQ=16, HKV=2, D=256, page_size=16, seq=64) via KvPool
                {
                    const d: i32 = 256;
                    const pcfg: qs.kv.PagedAttentionConfig = .{ .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d))), .is_causal = true };
                    var qt = try h.makeBf16(&qctx, &.{ 1, 1, 16, d }, 0x901_5000 +% seed_idx * 17, dist);
                    defer qt.deinit();
                    var kp = try h.makeBf16(&qctx, &.{ 4, 16, 2, d }, 0x901_5100 +% seed_idx * 19, dist);
                    defer kp.deinit();
                    var vp = try h.makeBf16(&qctx, &.{ 4, 16, 2, d }, 0x901_5200 +% seed_idx * 23, dist);
                    defer vp.deinit();
                    var kp_seq = try h.allocZeroOut(&qctx, &.{ 64, 2, d }, .bfloat16);
                    defer kp_seq.deinit();
                    var vp_seq = try h.allocZeroOut(&qctx, &.{ 64, 2, d }, .bfloat16);
                    defer vp_seq.deinit();
                    // Reorder physical pages {2, 0, 3, 1} into logical token order [0..64) so KvPool
                    // holds the exact same logical K/V sequence as the pinned CTRL_FIDELITY.tsv golden.
                    const page_order = [_]usize{ 2, 0, 3, 1 };
                    const page_elems: usize = 16 * 2 * @as(usize, @intCast(d));
                    const kp_src = kp.tensor.hostSlice(u16).?;
                    const vp_src = vp.tensor.hostSlice(u16).?;
                    const kp_dst = kp_seq.tensor.hostSlice(u16).?;
                    const vp_dst = vp_seq.tensor.hostSlice(u16).?;
                    for (page_order, 0..) |pg, li| {
                        @memcpy(kp_dst[li * page_elems .. (li + 1) * page_elems], kp_src[pg * page_elems .. (pg + 1) * page_elems]);
                        @memcpy(vp_dst[li * page_elems .. (li + 1) * page_elems], vp_src[pg * page_elems .. (pg + 1) * page_elems]);
                    }
                    var oa = try h.allocZeroOut(&qctx, &.{ 1, 1, 16, d }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 1, 1, 16, d }, .bfloat16);
                    defer ob.deinit();

                    const bpp = try qs.kv.KvPool.bytesPerPage(.{ .num_layers = 1, .num_kv_heads = 2, .head_dim = @intCast(d) }, 16);
                    var led_a = try qs.kv.Ledger.init(allocator, .{ .max_slots = 2, .num_pages = 4, .page_size = 16, .bytes_per_page = bpp, .state_kinds = .attention_only, .enforce_owner_thread = true });
                    defer led_a.deinit();
                    var pool_a = try qs.kv.KvPool.init(allocator, &qctx, &led_a, .{ .num_layers = 1, .num_kv_heads = 2, .head_dim = @intCast(d) });
                    defer pool_a.deinit();
                    var led_b = try qs.kv.Ledger.init(allocator, .{ .max_slots = 2, .num_pages = 4, .page_size = 16, .bytes_per_page = bpp, .state_kinds = .attention_only, .enforce_owner_thread = true });
                    defer led_b.deinit();
                    var pool_b = try qs.kv.KvPool.init(allocator, &qctx, &led_b, .{ .num_layers = 1, .num_kv_heads = 2, .head_dim = @intCast(d) });
                    defer pool_b.deinit();
                    var arena_a = try h.allocArena(&qctx, 4 * 1024 * 1024);
                    defer arena_a.deinit();
                    var arena_b = try h.allocArena(&qctx, 4 * 1024 * 1024);
                    defer arena_b.deinit();
                    const seq_a = try pool_a.open();
                    defer _ = pool_a.end(seq_a, 0, null) catch {};
                    const seq_b = try pool_b.open();
                    defer _ = pool_b.end(seq_b, 0, null) catch {};
                    var toks64: [64]i32 = undefined;
                    for (&toks64, 0..) |*t, i| t.* = @intCast(i + 1);
                    {
                        var st = try qs.llm.Step.begin(&qctx, &arena_a);
                        defer st.deinit();
                        const l = try st.bindKv(&pool_a, &.{.{ .seq = seq_a, .append = 64, .tokens = &toks64 }}, .{});
                        try st.pagedAppend(l, 0, kp_seq.tensor, vp_seq.tensor);
                        try st.submit();
                        _ = try st.wait();
                    }
                    {
                        var st = try qs.llm.Step.begin(&qctx, &arena_b);
                        defer st.deinit();
                        const l = try st.bindKv(&pool_b, &.{.{ .seq = seq_b, .append = 64, .tokens = &toks64 }}, .{});
                        try st.pagedAppend(l, 0, kp_seq.tensor, vp_seq.tensor);
                        try st.submit();
                        _ = try st.wait();
                    }

                    const Ctx = struct {
                        q: *qs.Context,
                        pool_a: *qs.kv.KvPool,
                        pool_b: *qs.kv.KvPool,
                        arena_a: *qs.Arena,
                        arena_b: *qs.Arena,
                        seq_a: qs.kv.SeqHandle,
                        seq_b: qs.kv.SeqHandle,
                        qt: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        cfg: qs.kv.PagedAttentionConfig,
                        fn runA(p: *@This()) anyerror!void {
                            var st = try qs.llm.Step.begin(p.q, p.arena_a);
                            defer st.deinit();
                            const l = try st.bindKv(p.pool_a, &.{.{ .seq = p.seq_a, .append = 0 }}, .{});
                            const out = try st.pagedAttention(l, 0, p.qt, p.cfg);
                            try st.submit();
                            _ = try st.wait();
                            @memcpy(p.oa.tensor.hostSlice(u16).?, out.hostSlice(u16).?);
                        }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-01/paged_gqa", p, struct {
                                fn go(s: *@This().P) anyerror!void {
                                    var st = try qs.llm.Step.begin(s.q, s.arena_b);
                                    defer st.deinit();
                                    const l = try st.bindKv(s.pool_b, &.{.{ .seq = s.seq_b, .append = 0 }}, .{});
                                    const out = try st.pagedAttention(l, 0, s.qt, s.cfg);
                                    try st.submit();
                                    _ = try st.wait();
                                    @memcpy(s.ob.tensor.hostSlice(u16).?, out.hostSlice(u16).?);
                                }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp {
                            return h.compareTensorsBitExact(p.oa, p.ob);
                        }
                    };
                    var c: Ctx = .{ .q = &qctx, .pool_a = &pool_a, .pool_b = &pool_b, .arena_a = &arena_a, .arena_b = &arena_b, .seq_a = seq_a, .seq_b = seq_b, .qt = qt.tensor, .oa = oa, .ob = ob, .cfg = pcfg };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-01/paged_gqa_attn_S64_D256_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 5. moeRouteTopK ([8, 256] bf16 -> ids [8, 8] i32 + weights [8, 8] f32)
                {
                    const mcfg: qs.ext.llm.MoeRouteConfig = .{ .top_k = 8, .use_sigmoid = false, .renorm = true, .route_scale = 1.0 };
                    var logits = try h.makeBf16(&qctx, &.{ 8, 256 }, 0x901_6000 +% seed_idx * 17, dist);
                    defer logits.deinit();
                    var ia = try h.allocZeroOut(&qctx, &.{ 8, 8 }, .int32);
                    defer ia.deinit();
                    var ib = try h.allocZeroOut(&qctx, &.{ 8, 8 }, .int32);
                    defer ib.deinit();
                    var wa = try h.allocZeroOut(&qctx, &.{ 8, 8 }, .float32);
                    defer wa.deinit();
                    var wb = try h.allocZeroOut(&qctx, &.{ 8, 8 }, .float32);
                    defer wb.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        l: qs.Tensor,
                        ia: h.OwnedTensor,
                        ib: h.OwnedTensor,
                        wa: h.OwnedTensor,
                        wb: h.OwnedTensor,
                        cfg: qs.ext.llm.MoeRouteConfig,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.moeRouteTopK(p.q.dev, &p.q.pipelines, e, p.l, null, p.ia.tensor, p.wa.tensor, p.cfg); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.moeRouteTopK(p.q.dev, &p.q.pipelines, e, p.l, null, p.ib.tensor, p.wb.tensor, p.cfg); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-01/route", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.mergeCmp(h.compareTensorsBitExact(p.ia, p.ib), h.compareTensorsBitExact(p.wa, p.wb)); }
                    };
                    var c: Ctx = .{ .q = &qctx, .l = logits.tensor, .ia = ia, .ib = ib, .wa = wa, .wb = wb, .cfg = mcfg };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-01/moe_route_topk_M8_E256_{s}", .{dist.tag()});
                    try Runner.runPair(key, "i32_f32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 6. greedyArgmax ([8, 248320] bf16)
                {
                    var logits = try h.makeBf16(&qctx, &.{ 8, 248_320 }, 0x901_7000 +% seed_idx * 17, dist);
                    defer logits.deinit();
                    var ia = try h.allocZeroOut(&qctx, &.{8}, .int32);
                    defer ia.deinit();
                    var ib = try h.allocZeroOut(&qctx, &.{8}, .int32);
                    defer ib.deinit();
                    var va = try h.allocZeroOut(&qctx, &.{8}, .float32);
                    defer va.deinit();
                    var vb = try h.allocZeroOut(&qctx, &.{8}, .float32);
                    defer vb.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        l: qs.Tensor,
                        ia: h.OwnedTensor,
                        ib: h.OwnedTensor,
                        va: h.OwnedTensor,
                        vb: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.greedyArgmax(p.q.dev, &p.q.pipelines, e, p.l, p.ia.tensor, p.va.tensor); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.greedyArgmax(p.q.dev, &p.q.pipelines, e, p.l, p.ib.tensor, p.vb.tensor); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-01/argmax", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.mergeCmp(h.compareTensorsBitExact(p.ia, p.ib), h.compareTensorsBitExact(p.va, p.vb)); }
                    };
                    var c: Ctx = .{ .q = &qctx, .l = logits.tensor, .ia = ia, .ib = ib, .va = va, .vb = vb };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-01/greedy_argmax_M8_V248320_{s}", .{dist.tag()});
                    try Runner.runPair(key, "i32_f32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 7. gdnStep (H=32, D=128)
                {
                    var qt = try h.makeBf16(&qctx, &.{ 1, 32, 128 }, 0x901_8000 +% seed_idx * 17, dist);
                    defer qt.deinit();
                    var kt = try h.makeBf16(&qctx, &.{ 1, 32, 128 }, 0x901_8100 +% seed_idx * 19, dist);
                    defer kt.deinit();
                    var vt = try h.makeBf16(&qctx, &.{ 1, 32, 128 }, 0x901_8200 +% seed_idx * 23, dist);
                    defer vt.deinit();
                    var dec = try h.makeF32Range(&qctx, &.{ 1, 32 }, 0.5, 0.99, 0x901_8300 +% seed_idx * 25);
                    defer dec.deinit();
                    var bet = try h.makeF32Range(&qctx, &.{ 1, 32 }, 0.05, 0.5, 0x901_8400 +% seed_idx * 27);
                    defer bet.deinit();
                    var s_init = try h.makeF32(&qctx, &.{ 1, 32, 128, 128 }, 0x901_8500 +% seed_idx * 29, dist);
                    defer s_init.deinit();
                    var sa = try h.allocZeroOut(&qctx, &.{ 1, 32, 128, 128 }, .float32);
                    defer sa.deinit();
                    var sb = try h.allocZeroOut(&qctx, &.{ 1, 32, 128, 128 }, .float32);
                    defer sb.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 1, 32, 128 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 1, 32, 128 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        qt: qs.Tensor,
                        kt: qs.Tensor,
                        vt: qs.Tensor,
                        dec: qs.Tensor,
                        bet: qs.Tensor,
                        s_init: []const u8,
                        sa: h.OwnedTensor,
                        sb: h.OwnedTensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            @memcpy(p.sa.bytesMut(), p.s_init);
                            try qs.ext.llm.gdnStep(p.q.dev, &p.q.pipelines, e, p.qt, p.kt, p.vt, p.dec, p.bet, p.sa.tensor, p.oa.tensor);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            @memcpy(p.sb.bytesMut(), p.s_init);
                            try qs.ext.llm.gdnStep(p.q.dev, &p.q.pipelines, e, p.qt, p.kt, p.vt, p.dec, p.bet, p.sb.tensor, p.ob.tensor);
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-01/gdn", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.mergeCmp(h.compareTensorsBitExact(p.sa, p.sb), h.compareTensorsBitExact(p.oa, p.ob)); }
                    };
                    var c: Ctx = .{ .q = &qctx, .qt = qt.tensor, .kt = kt.tensor, .vt = vt.tensor, .dec = dec.tensor, .bet = bet.tensor, .s_init = s_init.bytes(), .sa = sa, .sb = sb, .oa = oa, .ob = ob };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-01/gdn_step_H32_D128_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16_f32", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 8. dispatchCombine (M=8, K=8, H=2048)
                {
                    var x = try h.makeBf16(&qctx, &.{ 8, 8, 2048 }, 0x901_9000 +% seed_idx * 17, dist);
                    defer x.deinit();
                    var w = try h.makePositiveScaleF32(&qctx, &.{ 8, 8 }, 0x901_9100 +% seed_idx * 19, dist);
                    defer w.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        x: qs.Tensor,
                        w: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.dispatchCombine(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.oa.tensor); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.dispatchCombine(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.ob.tensor); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-01/combine", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-01/combine_M8_K8_H2048_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }
            }
            try Runner.endRow("QS-01");
        }

        // ── 21. QS-02: qsBridgeOps (Quicksilver core ops) ────────────────────
        pub fn runQs02(allocator: std.mem.Allocator) !void {
            try Runner.beginRow("QS-02");
            var qctx = try qs.Context.init(allocator);
            defer qctx.deinit();

            var seed_idx: u64 = 0;

            for (active_dists) |dist| {
                seed_idx += 1;
                var kbuf: [96]u8 = undefined;

                // 1. embedTake (M=8, V=248320, H=2048)
                {
                    const vocab: i32 = 248_320;
                    var tab = try h.makeBf16(&qctx, &.{ vocab, 2048 }, 0x902_1000 +% seed_idx * 17, dist);
                    defer tab.deinit();
                    var ids = try h.makeI32Mod(&qctx, &.{8}, @intCast(vocab), 0x902_1100 +% seed_idx * 19);
                    defer ids.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        tab: qs.Tensor,
                        ids: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ops.embedTake(p.q.dev, &p.q.pipelines, e, p.tab, p.ids, p.oa.tensor); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ops.embedTake(p.q.dev, &p.q.pipelines, e, p.tab, p.ids, p.ob.tensor); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-02/embed", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .tab = tab.tensor, .ids = ids.tensor, .oa = oa, .ob = ob };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-02/embed_take_M8_V248320_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 2. rmsNorm (M=8, H=2048)
                {
                    var x = try h.makeBf16(&qctx, &.{ 8, 2048 }, 0x902_2000 +% seed_idx * 17, dist);
                    defer x.deinit();
                    var w = try h.makeBf16(&qctx, &.{2048}, 0x902_2100 +% seed_idx * 19, dist);
                    defer w.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        x: qs.Tensor,
                        w: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ops.rmsNorm(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.oa.tensor, 1e-6, p.q.dev.defaultOrder()); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ops.rmsNorm(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.ob.tensor, 1e-6, p.q.dev.defaultOrder()); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-02/rms", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-02/rms_norm_M8_H2048_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 3. q4G64Gemm + q2G64Gemm (served DFlash2 qkv/o + Qwen4 LM head)
                for ([_]struct { tag: []const u8, is_q2: bool, m: i32, n: i32, k: i32 }{
                    .{ .tag = "q4_g64_qkv", .is_q2 = false, .m = 1, .n = 2560, .k = 2048 },
                    .{ .tag = "q4_g64_qkv", .is_q2 = false, .m = 8, .n = 2560, .k = 2048 },
                    .{ .tag = "q4_g64_o", .is_q2 = false, .m = 1, .n = 2048, .k = 2048 },
                    .{ .tag = "q4_g64_o", .is_q2 = false, .m = 8, .n = 2048, .k = 2048 },
                    .{ .tag = "q2_g64_lm", .is_q2 = true, .m = 1, .n = 248_320, .k = 2048 },
                }) |cs| {
                    const words_per_row = if (cs.is_q2) @divExact(cs.k, 16) else @divExact(cs.k, 8);
                    var w = try h.makeU32(&qctx, &.{ cs.n, words_per_row }, 0x902_3000 +% seed_idx * 17 +% @as(u64, @intCast(cs.n)));
                    defer w.deinit();
                    var sc = try h.makeBf16(&qctx, &.{ cs.n, @divExact(cs.k, 64) }, 0x902_3200 +% seed_idx * 23 +% @as(u64, @intCast(cs.n)), dist);
                    defer sc.deinit();
                    var bi = try h.makeBf16(&qctx, &.{ cs.n, @divExact(cs.k, 64) }, 0x902_3300 +% seed_idx * 29 +% @as(u64, @intCast(cs.n)), dist);
                    defer bi.deinit();
                    var x = try h.makeBf16(&qctx, &.{ cs.m, cs.k }, 0x902_3500 +% seed_idx * 31 +% @as(u64, @intCast(cs.m)), dist);
                    defer x.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ cs.m, cs.n }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ cs.m, cs.n }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        x: qs.Tensor,
                        w: qs.Tensor,
                        sc: qs.Tensor,
                        bi: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        is_q2: bool,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void {
                            const order = p.q.dev.defaultOrder();
                            if (p.is_q2) try qs.ops.q2G64Gemm(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.sc, p.bi, p.oa.tensor, order) else try qs.ops.q4G64Gemm(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.sc, p.bi, p.oa.tensor, order);
                        }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void {
                            const order = p.q.dev.defaultOrder();
                            if (p.is_q2) try qs.ops.q2G64Gemm(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.sc, p.bi, p.ob.tensor, order) else try qs.ops.q4G64Gemm(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.sc, p.bi, p.ob.tensor, order);
                        }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-02/qgemm", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .x = x.tensor, .w = w.tensor, .sc = sc.tensor, .bi = bi.tensor, .oa = oa, .ob = ob, .is_q2 = cs.is_q2 };
                    var qkbuf: [112]u8 = undefined;
                    const key = try std.fmt.bufPrint(&qkbuf, "QS-02/{s}_M{d}_N{d}_K{d}_{s}", .{ cs.tag, cs.m, cs.n, cs.k, dist.tag() });
                    try Runner.runPair(key, if (cs.is_q2) "q2_g64_affine" else "q4_g64_affine", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 4. denseSdpaBf16 (SQ=8, SK=64, HQ=16, HKV=2, D=256)
                // Re-pinned in CTRL_FIDELITY.tsv under #568: native `denseSdpaBf16` now dispatches
                // `qs_dense_sdpa_mlx_bf16` (BN=32 `k += 32` MLX reduction order), shifting 5/32768
                // (`_norm`) and 2/32768 (`_wide`) elements by max 1 bf16 ULP vs the removed serial kernel.
                {
                    const scale: f32 = 1.0 / @sqrt(@as(f32, 256.0));
                    var qt = try h.makeBf16(&qctx, &.{ 1, 16, 8, 256 }, 0x902_4000 +% seed_idx * 17, dist);
                    defer qt.deinit();
                    var kt = try h.makeBf16(&qctx, &.{ 1, 2, 64, 256 }, 0x902_4100 +% seed_idx * 19, dist);
                    defer kt.deinit();
                    var vt = try h.makeBf16(&qctx, &.{ 1, 2, 64, 256 }, 0x902_4200 +% seed_idx * 23, dist);
                    defer vt.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 1, 16, 8, 256 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 1, 16, 8, 256 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        qt: qs.Tensor,
                        kt: qs.Tensor,
                        vt: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        scale: f32,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ops.denseSdpaBf16(p.q.dev, &p.q.pipelines, e, p.qt, p.kt, p.vt, p.oa.tensor, p.scale, true, 56); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ops.denseSdpaBf16(p.q.dev, &p.q.pipelines, e, p.qt, p.kt, p.vt, p.ob.tensor, p.scale, true, 56); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-02/sdpa", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .qt = qt.tensor, .kt = kt.tensor, .vt = vt.tensor, .oa = oa, .ob = ob, .scale = scale };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-02/dense_sdpa_SQ8_SK64_D256_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 5. elemwiseBf16 (add + silu_mul, M=8, H=2048)
                for ([_]bool{ false, true }) |is_silu| {
                    var a = try h.makeBf16(&qctx, &.{ 8, 2048 }, 0x902_5000 +% seed_idx * 17, dist);
                    defer a.deinit();
                    var b = try h.makeBf16(&qctx, &.{ 8, 2048 }, 0x902_5100 +% seed_idx * 19, dist);
                    defer b.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 8, 2048 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        a: qs.Tensor,
                        b: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        silu: bool,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ops.elemwiseBf16(p.q.dev, &p.q.pipelines, e, p.a, p.b, p.oa.tensor, if (p.silu) .silu_mul else .add); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ops.elemwiseBf16(p.q.dev, &p.q.pipelines, e, p.a, p.b, p.ob.tensor, if (p.silu) .silu_mul else .add); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-02/elem", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .a = a.tensor, .b = b.tensor, .oa = oa, .ob = ob, .silu = is_silu };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-02/elemwise_{s}_M8_H2048_{s}", .{ if (is_silu) "silu_mul" else "add", dist.tag() });
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 6. gather_qmm_affine (qs.ext.llm.dispatchGrouped Q4-G64, E=256, N=1024, K=2048, M=8, topk=8)
                {
                    const e_cnt: i32 = 256;
                    var x = try h.makeBf16(&qctx, &.{ 8, 2048 }, 0x902_6000 +% seed_idx * 17, dist);
                    defer x.deinit();
                    var w = try h.makeU32(&qctx, &.{ e_cnt, 1024, 256 }, 0x902_6100 +% seed_idx * 19);
                    defer w.deinit();
                    var sc = try h.makeBf16(&qctx, &.{ e_cnt, 1024, 32 }, 0x902_6200 +% seed_idx * 23, dist);
                    defer sc.deinit();
                    var bi = try h.makeBf16(&qctx, &.{ e_cnt, 1024, 32 }, 0x902_6300 +% seed_idx * 29, dist);
                    defer bi.deinit();
                    var ids = try h.makeI32Mod(&qctx, &.{ 8, 8 }, @intCast(e_cnt), 0x902_6400 +% seed_idx * 31);
                    defer ids.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 8, 8, 1024 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 8, 8, 1024 }, .bfloat16);
                    defer ob.deinit();

                    const bank: qs.ext.llm.QuantWeight = .{
                        .format = .q4_g64_affine,
                        .weight = w.tensor,
                        .scales = sc.tensor,
                        .biases = bi.tensor,
                    };
                    const Ctx = struct {
                        q: *qs.Context,
                        x: qs.Tensor,
                        bank: qs.ext.llm.QuantWeight,
                        ids: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.dispatchGrouped(p.q.dev, &p.q.pipelines, e, p.x, p.bank, p.ids, p.oa.tensor); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.ext.llm.dispatchGrouped(p.q.dev, &p.q.pipelines, e, p.x, p.bank, p.ids, p.ob.tensor); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-02/gather_qmm", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .x = x.tensor, .bank = bank, .ids = ids.tensor, .oa = oa, .ob = ob };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-02/gather_qmm_affine_M8_E256_N1024_{s}", .{dist.tag()});
                    try Runner.runPair(key, "q4_g64_affine", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }

                // 7. NAX GEMM (M=16, N=2048, K=4096)
                {
                    var x = try h.makeBf16(&qctx, &.{ 16, 4096 }, 0x902_7000 +% seed_idx * 17, dist);
                    defer x.deinit();
                    var w = try h.makeBf16(&qctx, &.{ 2048, 4096 }, 0x902_7100 +% seed_idx * 19, dist);
                    defer w.deinit();
                    var oa = try h.allocZeroOut(&qctx, &.{ 16, 2048 }, .bfloat16);
                    defer oa.deinit();
                    var ob = try h.allocZeroOut(&qctx, &.{ 16, 2048 }, .bfloat16);
                    defer ob.deinit();

                    const Ctx = struct {
                        q: *qs.Context,
                        x: qs.Tensor,
                        w: qs.Tensor,
                        oa: h.OwnedTensor,
                        ob: h.OwnedTensor,
                        fn encA(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.mlx_nax_gemm.bf16GemmMlxNax(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.oa.tensor, null, true, p.q.dev.defaultOrder()); }
                        fn encB(p: *@This(), e: *qs.Encoder) anyerror!void { try qs.mlx_nax_gemm.bf16GemmMlxNax(p.q.dev, &p.q.pipelines, e, p.x, p.w, p.ob.tensor, null, true, p.q.dev.defaultOrder()); }
                        fn runA(p: *@This()) anyerror!void { try h.submitOne(p.q, p, encA); }
                        fn runB(p: *@This()) anyerror!void {
                            try h.candidateStubSubmit("QS-02/nax_gemm", p, struct {
                                fn go(s: *@This().P) anyerror!void { try h.submitOne(s.q, s, encB); }
                                const P = @TypeOf(p.*);
                            }.go);
                        }
                        fn check(p: *@This()) h.BitCmp { return h.compareTensorsBitExact(p.oa, p.ob); }
                    };
                    var c: Ctx = .{ .q = &qctx, .x = x.tensor, .w = w.tensor, .oa = oa, .ob = ob };
                    const key = try std.fmt.bufPrint(&kbuf, "QS-02/nax_gemm_M16_N2048_K4096_{s}", .{dist.tag()});
                    try Runner.runPair(key, "bf16", &c, Ctx.runA, Ctx.runB, Ctx.check);
                }
            }
            try Runner.endRow("QS-02");
        }

    };
}
