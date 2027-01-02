//! Standard KL-divergence & perplexity scorer for `MSLGT001` prompt-logits dumps.
//!
//! Implements both methods used by the standard KLD evaluation suite:
//! - `.yaqa` (default): scores every row `0 .. n_ctx - 2` of each window in `f64` from `f32`
//!   logits, reports per-window SEs (`ddof = 1`), and prints the second-half summary block.
//! - `.llamacpp`: line-for-line port of `llama.cpp` `tools/perplexity/perplexity.cpp`
//!   (`713fee7fb05c`, `--kl-divergence-base` + `--kl-divergence`), scoring rows
//!   `n_ctx / 2 .. n_ctx - 2` with the `uint16` reference base quantization and 16-nat floor.
//!   Copyright (c) 2023-2026 The ggml authors (MIT, see NOTICE).
//!
//! Both methods stream `MSLGT001` records directly from files or byte slices with O(vocab)
//! working memory and emit the exact statistics block format parsed by the standard summary tool.

const std = @import("std");
const fsopen = @import("fsopen");

const Allocator = std.mem.Allocator;

pub const MSLGT_MAGIC = "MSLGT001";

pub const Method = enum {
    yaqa,
    llamacpp,

    pub fn parse(s: []const u8) ?Method {
        if (std.mem.eql(u8, s, "yaqa")) return .yaqa;
        if (std.mem.eql(u8, s, "llamacpp")) return .llamacpp;
        return null;
    }

    pub fn name(self: Method) []const u8 {
        return switch (self) {
            .yaqa => "yaqa",
            .llamacpp => "llamacpp",
        };
    }
};

pub const Error = error{
    InvalidContextSize,
    InvalidIdsFile,
    IdsNotMultipleOfCtx,
    EmptyDump,
    BadDumpHeader,
    TruncatedDump,
    VocabMismatch,
    RowCountMismatch,
    WindowRecordMisaligned,
    TargetOutOfBounds,
    NonFiniteLogit,
    OutOfMemory,
} || fsopen.Error;

pub const DumpSide = enum { ref, arm };

pub const ErrorDetail = struct {
    side: DumpSide = .ref,
    window: usize = 0,
    got_rows: usize = 0,
    expected_rows: usize = 0,
};

pub const MeanSe = struct {
    mean: f64,
    se: f64,
};

pub const Percentiles = struct {
    max: f64,
    p999: f64,
    p990: f64,
    p950: f64,
    p900: f64,
    p750: f64,
    median: f64,
    p250: f64,
    p100: f64,
    p050: f64,
    p010: f64,
    p001: f64,
    min: f64,
};

pub const BlockStats = struct {
    positions: usize,
    ppl_q: MeanSe,
    ppl_base: MeanSe,
    cor_pct: f64,
    ln_ratio: MeanSe,
    ppl_ratio: MeanSe,
    ppl_diff: MeanSe,
    kld: MeanSe,
    kld_pct: Percentiles,
    dp: MeanSe,
    dp_pct: Percentiles,
    rms_dp: MeanSe,
    same_top: MeanSe,
    spec_acc: MeanSe,
    kld_win_se: f64,
    same_top_win_se: f64,
    ln_ratio_win_se: f64,
    ppl_ratio_win_se: f64,
};

pub const Report = struct {
    method: Method,
    n_ctx: usize,
    windows: usize,
    rows_per_window: usize,
    vocab: usize,
    total_ids: usize,
    main: BlockStats,
    half: ?BlockStats,

    pub fn formatReport(
        self: Report,
        allocator: Allocator,
        text_label: []const u8,
        text_sha256: [64]u8,
    ) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        const safe_label = sanitizeLabel(text_label);
        switch (self.method) {
            .yaqa => {
                try w.print(
                    "Method: yaqa (every row 0..{d} of each window, {d} of YAQA's {d}: the server dumps no row {d}; float64 from float32 logits; live reference)\n",
                    .{ self.n_ctx - 2, self.n_ctx - 1, self.n_ctx, self.n_ctx - 1 },
                );
                try w.print(
                    "Text: {s} sha256 {s} tokens {d} add_bos false\n",
                    .{ safe_label, text_sha256[0..], self.total_ids },
                );
                try w.print(
                    "n_ctx: {d}   windows: {d} of {d}   rows per window: {d}\n",
                    .{ self.n_ctx, self.windows, self.windows, self.rows_per_window },
                );
            },
            .llamacpp => {
                try w.print(
                    "n_ctx: {d}   windows: {d}   rows per window: {d}\n",
                    .{ self.n_ctx, self.windows, self.rows_per_window },
                );
            },
        }

        const m = self.main;
        try w.print("\n({d} positions, {d} chunks, 0 s)\n\n", .{ m.positions, self.windows });
        try w.print("====== Perplexity statistics ======\n", .{});
        try w.print("Mean PPL(Q)                   : {d: >10.6} ± {d: >10.6}\n", .{ m.ppl_q.mean, m.ppl_q.se });
        try w.print("Mean PPL(base)                : {d: >10.6} ± {d: >10.6}\n", .{ m.ppl_base.mean, m.ppl_base.se });
        try w.print("Cor(ln(PPL(Q)), ln(PPL(base))): {d: >6.2}%\n", .{m.cor_pct});
        try w.print("Mean ln(PPL(Q)/PPL(base))     : {d: >10.6} ± {d: >10.6}\n", .{ m.ln_ratio.mean, m.ln_ratio.se });
        try w.print("Mean PPL(Q)/PPL(base)         : {d: >10.6} ± {d: >10.6}\n", .{ m.ppl_ratio.mean, m.ppl_ratio.se });
        try w.print("Mean PPL(Q)-PPL(base)         : {d: >10.6} ± {d: >10.6}\n", .{ m.ppl_diff.mean, m.ppl_diff.se });

        try w.print("\n====== KL divergence statistics ======\n", .{});
        try w.print("Mean    KLD: {d: >10.6} ± {d: >10.6}\n", .{ m.kld.mean, m.kld.se });
        try w.print("Maximum KLD: {d: >10.6}\n", .{m.kld_pct.max});
        try w.print("99.9%   KLD: {d: >10.6}\n", .{m.kld_pct.p999});
        try w.print("99.0%   KLD: {d: >10.6}\n", .{m.kld_pct.p990});
        try w.print("95.0%   KLD: {d: >10.6}\n", .{m.kld_pct.p950});
        try w.print("90.0%   KLD: {d: >10.6}\n", .{m.kld_pct.p900});
        try w.print("Median  KLD: {d: >10.6}\n", .{m.kld_pct.median});
        try w.print("10.0%   KLD: {d: >10.6}\n", .{m.kld_pct.p100});
        try w.print(" 5.0%   KLD: {d: >10.6}\n", .{m.kld_pct.p050});
        try w.print(" 1.0%   KLD: {d: >10.6}\n", .{m.kld_pct.p010});
        try w.print(" 0.1%   KLD: {d: >10.6}\n", .{m.kld_pct.p001});
        try w.print("Minimum KLD: {d: >10.6}\n", .{m.kld_pct.min});

        try w.print("\n====== Token probability statistics ======\n", .{});
        try w.print("Mean    Δp: {d: >6.3} ± {d: >5.3} %\n", .{ 100.0 * m.dp.mean, 100.0 * m.dp.se });
        try w.print("Maximum Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.max});
        if (self.method == .llamacpp) {
            try w.print("99.9%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p999});
            try w.print("99.0%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p990});
            try w.print("95.0%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p950});
            try w.print("90.0%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p900});
            try w.print("75.0%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p750});
        }
        try w.print("Median  Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.median});
        if (self.method == .llamacpp) {
            try w.print("25.0%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p250});
            try w.print("10.0%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p100});
            try w.print(" 5.0%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p050});
            try w.print(" 1.0%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p010});
            try w.print(" 0.1%   Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.p001});
        }
        try w.print("Minimum Δp: {d: >6.3}%\n", .{100.0 * m.dp_pct.min});
        try w.print("RMS Δp    : {d: >6.3} ± {d: >5.3} %\n", .{ 100.0 * m.rms_dp.mean, 100.0 * m.rms_dp.se });
        try w.print("Same top p: {d: >6.3} ± {d: >5.3} %\n", .{ 100.0 * m.same_top.mean, 100.0 * m.same_top.se });
        try w.print("Spec Accept (1-TV): {d: >6.3} ± {d: >5.3} %\n", .{ 100.0 * m.spec_acc.mean, 100.0 * m.spec_acc.se });

        if (self.method == .yaqa) {
            try w.print(
                "\n====== Per-window SE ({d} windows; the ± above treat positions as independent and understate) ======\n",
                .{self.windows},
            );
            try w.print("Window SE KLD                 : {d: >10.6}\n", .{m.kld_win_se});
            try w.print("Window SE same top p          : {d: >6.3} %\n", .{100.0 * m.same_top_win_se});
            try w.print("Window SE ln(PPL(Q)/PPL(base)): {d: >10.6}\n", .{m.ln_ratio_win_se});
            try w.print("Window SE PPL(Q)/PPL(base)    : {d: >10.6}\n", .{m.ppl_ratio_win_se});

            if (self.half) |h| {
                const first = self.n_ctx / 2;
                try w.print(
                    "\n====== Second half: llama.cpp's rows {d}..{d} of the same windows (this text, a float32 reference; not the llamacpp method's number) ======\n",
                    .{ first, self.n_ctx - 2 },
                );
                try w.print("Half positions                : {d}\n", .{h.positions});
                try w.print(
                    "Half Mean KLD                 : {d: >10.6} ± {d: >10.6}   window SE {d: >10.6}\n",
                    .{ h.kld.mean, h.kld.se, h.kld_win_se },
                );
                try w.print(
                    "Half Same top p               : {d: >6.3} ± {d: >5.3} %   window SE {d: >6.3} %\n",
                    .{ 100.0 * h.same_top.mean, 100.0 * h.same_top.se, 100.0 * h.same_top_win_se },
                );
                try w.print(
                    "Half PPL(Q)/PPL(base)         : {d: >10.6} ± {d: >10.6}   window SE {d: >10.6}\n",
                    .{ h.ppl_ratio.mean, h.ppl_ratio.se, h.ppl_ratio_win_se },
                );
            }
            try w.print("vocab {d}\n", .{self.vocab});
        }

        return aw.toOwnedSlice();
    }
};

fn sanitizeLabel(raw: []const u8) []const u8 {
    if (raw.len == 0) return "ids.u32";
    var has_ws = false;
    for (raw) |c| {
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') {
            has_ws = true;
            break;
        }
    }
    if (!has_ws) return raw;
    const base = if (std.mem.lastIndexOfScalar(u8, raw, '/')) |idx| raw[idx + 1 ..] else raw;
    if (base.len == 0) return "ids.u32";
    for (base) |c| {
        if (c == ' ' or c == '\t' or c == '\n' or c == '\r') return "ids.u32";
    }
    return base;
}

/// IEEE-754 round-half-to-even (`nearbyintf` / `std::rint` / `np.rint`).
pub fn roundHalfToEvenF32(x: f32) f32 {
    if (x < 0.0) return -roundHalfToEvenF32(-x);
    if (x >= 8388608.0 or !std.math.isFinite(x)) return x;
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1.0;
    if (diff < 0.5) return f;
    const fi: u32 = @intFromFloat(f);
    return if ((fi & 1) == 0) f else f + 1.0;
}

/// `perplexity.cpp:1758-1766` mean and SE (SE = 0 when `n <= 10`).
pub fn meanAndUncertainty(sum: f64, sum2: f64, n: usize) MeanSe {
    if (n < 1) return .{ .mean = 0.0, .se = 0.0 };
    const nf: f64 = @floatFromInt(n);
    const f = sum / nf;
    var df = sum2 / nf - f * f;
    df = if (df > 0.0 and n > 10) @sqrt(df / @as(f64, @floatFromInt(n - 1))) else 0.0;
    return .{ .mean = f, .se = df };
}

/// `perplexity.cpp:1767-1774` covariance (0 when `n < 10`).
pub fn covariance(a: f64, b: f64, ab: f64, n: usize) f64 {
    if (n < 10) return 0.0;
    const nf: f64 = @floatFromInt(n);
    return (ab / nf - (a / nf) * (b / nf)) / @as(f64, @floatFromInt(n - 1));
}

/// `perplexity.cpp:1934-1940` percentile on sorted ascending values (index interpolated in `f32`).
pub fn percentile(sorted: []const f64, fraction: f64) f64 {
    std.debug.assert(sorted.len > 0);
    if (fraction <= 0.0) return sorted[0];
    if (fraction >= 1.0) return sorted[sorted.len - 1];
    const p_f32: f32 = @as(f32, @floatCast(fraction)) * @as(f32, @floatFromInt(sorted.len - 1));
    const ip: usize = @intFromFloat(p_f32);
    const frac: f64 = @as(f64, p_f32) - @as(f64, @floatFromInt(ip));
    const next_idx = @min(ip + 1, sorted.len - 1);
    return (1.0 - frac) * sorted[ip] + frac * sorted[next_idx];
}

/// `perplexity.cpp:1931-1932` median on sorted ascending values.
pub fn median(sorted: []const f64) f64 {
    std.debug.assert(sorted.len > 0);
    const n = sorted.len;
    return if ((n % 2) == 0)
        0.5 * (sorted[n / 2] + sorted[n / 2 - 1])
    else
        sorted[n / 2];
}

fn computePercentiles(sorted: []const f64) Percentiles {
    return .{
        .max = sorted[sorted.len - 1],
        .p999 = percentile(sorted, 0.999),
        .p990 = percentile(sorted, 0.990),
        .p950 = percentile(sorted, 0.950),
        .p900 = percentile(sorted, 0.900),
        .p750 = percentile(sorted, 0.750),
        .median = median(sorted),
        .p250 = percentile(sorted, 0.250),
        .p100 = percentile(sorted, 0.100),
        .p050 = percentile(sorted, 0.050),
        .p010 = percentile(sorted, 0.010),
        .p001 = percentile(sorted, 0.001),
        .min = sorted[0],
    };
}

fn windowSe(means: []const f64) f64 {
    if (means.len <= 1) return 0.0;
    const wf: f64 = @floatFromInt(means.len);
    var sum: f64 = 0.0;
    for (means) |m| sum += m;
    const mean = sum / wf;
    var sq_diff: f64 = 0.0;
    for (means) |m| {
        const d = m - mean;
        sq_diff += d * d;
    }
    const sample_var = sq_diff / @as(f64, @floatFromInt(means.len - 1));
    return @sqrt(sample_var) / @sqrt(wf);
}

const Accum = struct {
    sum_nll: f64 = 0.0,
    sum_nll2: f64 = 0.0,
    sum_nll_base: f64 = 0.0,
    sum_nll_base2: f64 = 0.0,
    sum_nll_nll_base: f64 = 0.0,
    sum_kld: f64 = 0.0,
    sum_kld2: f64 = 0.0,
    sum_p_diff: f64 = 0.0,
    sum_p_diff2: f64 = 0.0,
    sum_p_diff4: f64 = 0.0,
    sum_spec_acc: f64 = 0.0,
    sum_spec_acc2: f64 = 0.0,
    n_same_top: usize = 0,
    count: usize = 0,

    kld_values: std.ArrayListUnmanaged(f64) = .empty,
    p_diff_values: std.ArrayListUnmanaged(f64) = .empty,

    // Per-window tracking (for yaqa window SEs).
    win_kld_means: std.ArrayListUnmanaged(f64) = .empty,
    win_top_means: std.ArrayListUnmanaged(f64) = .empty,
    win_lr_means: std.ArrayListUnmanaged(f64) = .empty,
    cur_win_kld: f64 = 0.0,
    cur_win_top: usize = 0,
    cur_win_lr: f64 = 0.0,
    cur_win_count: usize = 0,

    fn deinit(self: *Accum, allocator: Allocator) void {
        self.kld_values.deinit(allocator);
        self.p_diff_values.deinit(allocator);
        self.win_kld_means.deinit(allocator);
        self.win_top_means.deinit(allocator);
        self.win_lr_means.deinit(allocator);
    }

    fn record(
        self: *Accum,
        allocator: Allocator,
        kld_f64: f64,
        kld_for_pct: f64,
        nll: f64,
        nll_base: f64,
        p_diff: f64,
        spec_acc: f64,
        same_top: bool,
    ) !void {
        self.sum_nll += nll;
        self.sum_nll2 += nll * nll;
        self.sum_nll_base += nll_base;
        self.sum_nll_base2 += nll_base * nll_base;
        self.sum_nll_nll_base += nll * nll_base;
        self.sum_kld += kld_f64;
        self.sum_kld2 += kld_f64 * kld_f64;
        self.sum_p_diff += p_diff;
        const pd2 = p_diff * p_diff;
        self.sum_p_diff2 += pd2;
        self.sum_p_diff4 += pd2 * pd2;
        self.sum_spec_acc += spec_acc;
        self.sum_spec_acc2 += spec_acc * spec_acc;
        if (same_top) self.n_same_top += 1;
        self.count += 1;

        self.cur_win_kld += kld_f64;
        if (same_top) self.cur_win_top += 1;
        self.cur_win_lr += (nll - nll_base);
        self.cur_win_count += 1;

        try self.kld_values.append(allocator, kld_for_pct);
        try self.p_diff_values.append(allocator, p_diff);
    }

    fn finishWindow(self: *Accum, allocator: Allocator) !void {
        if (self.cur_win_count == 0) return;
        const cf: f64 = @floatFromInt(self.cur_win_count);
        try self.win_kld_means.append(allocator, self.cur_win_kld / cf);
        try self.win_top_means.append(allocator, @as(f64, @floatFromInt(self.cur_win_top)) / cf);
        try self.win_lr_means.append(allocator, self.cur_win_lr / cf);
        self.cur_win_kld = 0.0;
        self.cur_win_top = 0;
        self.cur_win_lr = 0.0;
        self.cur_win_count = 0;
    }

    fn finalize(self: *Accum) BlockStats {
        const n = self.count;
        std.sort.pdq(f64, self.kld_values.items, {}, std.sort.asc(f64));
        std.sort.pdq(f64, self.p_diff_values.items, {}, std.sort.asc(f64));

        const lp = meanAndUncertainty(self.sum_nll, self.sum_nll2, n);
        const lpb = meanAndUncertainty(self.sum_nll_base, self.sum_nll_base2, n);
        const cov = covariance(self.sum_nll, self.sum_nll_base, self.sum_nll_nll_base, n);

        const ppl = @exp(lp.mean);
        const ppl_unc = ppl * lp.se;
        const pplb = @exp(lpb.mean);
        const pplb_unc = pplb * lpb.se;

        const cor_pct = if (lp.se != 0.0 and lpb.se != 0.0)
            100.0 * cov / (lp.se * lpb.se)
        else
            0.0;

        const lr = lp.mean - lpb.mean;
        const lr_unc = @sqrt(@max(lp.se * lp.se + lpb.se * lpb.se - 2.0 * cov, 0.0));
        const ppl_ratio = @exp(lr);
        const ppl_ratio_unc = ppl_ratio * lr_unc;

        const pc = ppl * pplb * cov;
        const ppl_diff_unc = @sqrt(@max(ppl_unc * ppl_unc + pplb_unc * pplb_unc - 2.0 * pc, 0.0));

        const kd = meanAndUncertainty(self.sum_kld, self.sum_kld2, n);
        const dp = meanAndUncertainty(self.sum_p_diff, self.sum_p_diff2, n);
        const mse = meanAndUncertainty(self.sum_p_diff2, self.sum_p_diff4, n);
        const rms = @sqrt(@max(mse.mean, 0.0));
        const rms_unc = if (rms != 0.0) 0.5 / rms * mse.se else 0.0;

        const top = @as(f64, @floatFromInt(self.n_same_top)) / @as(f64, @floatFromInt(n));
        const top_unc = if (n > 1)
            @sqrt(@max(top * (1.0 - top) / @as(f64, @floatFromInt(n - 1)), 0.0))
        else
            0.0;

        const sa = meanAndUncertainty(self.sum_spec_acc, self.sum_spec_acc2, n);

        const kld_w = windowSe(self.win_kld_means.items);
        const top_w = windowSe(self.win_top_means.items);
        const lr_w = windowSe(self.win_lr_means.items);

        return .{
            .positions = n,
            .ppl_q = .{ .mean = ppl, .se = ppl_unc },
            .ppl_base = .{ .mean = pplb, .se = pplb_unc },
            .cor_pct = cor_pct,
            .ln_ratio = .{ .mean = lr, .se = lr_unc },
            .ppl_ratio = .{ .mean = ppl_ratio, .se = ppl_ratio_unc },
            .ppl_diff = .{ .mean = ppl - pplb, .se = ppl_diff_unc },
            .kld = kd,
            .kld_pct = computePercentiles(self.kld_values.items),
            .dp = dp,
            .dp_pct = computePercentiles(self.p_diff_values.items),
            .rms_dp = .{ .mean = rms, .se = rms_unc },
            .same_top = .{ .mean = top, .se = top_unc },
            .spec_acc = sa,
            .kld_win_se = kld_w,
            .same_top_win_se = top_w,
            .ln_ratio_win_se = lr_w,
            .ppl_ratio_win_se = ppl_ratio * lr_w,
        };
    }
};

const BaseQuantHeader = struct {
    scale: f32,
    min_log_prob: f32,
};

/// `perplexity.cpp:79-107` reference row quantization into uint16 with 16-nat floor.
pub fn quantizeBaseRow(ref_logits: []const f32, out_u16: []u16) Error!BaseQuantHeader {
    std.debug.assert(ref_logits.len > 0 and ref_logits.len == out_u16.len);
    var max_logit: f32 = -std.math.inf(f32);
    var min_logit: f32 = std.math.inf(f32);
    for (ref_logits) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogit;
        if (v > max_logit) max_logit = v;
        if (v < min_logit) min_logit = v;
    }
    min_logit = @max(min_logit, max_logit - @as(f32, 16.0));

    var sum_exp: f64 = 0.0;
    for (ref_logits) |v| {
        const e: f32 = @exp(v - max_logit);
        sum_exp += @as(f64, e);
    }
    const log_sum_exp: f32 = @floatCast(@log(sum_exp));
    const min_log_prob: f32 = (min_logit - max_logit) - log_sum_exp;
    const scale: f32 = (max_logit - min_logit) / @as(f32, 65535.0);

    if (scale != 0.0) {
        const inv_scale: f32 = @as(f32, 1.0) / scale;
        for (ref_logits, 0..) |v, i| {
            if (v > min_logit) {
                const q = roundHalfToEvenF32(inv_scale * (v - min_logit));
                const clamped = std.math.clamp(q, @as(f32, 0.0), @as(f32, 65535.0));
                out_u16[i] = @intFromFloat(clamped);
            } else {
                out_u16[i] = 0;
            }
        }
    } else {
        @memset(out_u16, 0);
    }
    return .{ .scale = scale, .min_log_prob = min_log_prob };
}

fn scoreLlamaCppRow(
    allocator: Allocator,
    ref_row: []const f32,
    arm_row: []const f32,
    tok: usize,
    base_u16: []u16,
    acc: *Accum,
) Error!void {
    const hdr = try quantizeBaseRow(ref_row, base_u16);

    var imax: usize = 0;
    var max_logit: f32 = -std.math.inf(f32);
    for (arm_row, 0..) |v, i| {
        if (!std.math.isFinite(v)) return error.NonFiniteLogit;
        if (i == 0 or v > max_logit) {
            max_logit = v;
            imax = i;
        }
    }

    var sum_exp: f64 = 0.0;
    for (arm_row) |v| {
        const e: f32 = @exp(v - max_logit);
        sum_exp += @as(f64, e);
    }
    const log_sum_exp: f32 = @floatCast(@log(sum_exp));

    const nll_f32: f32 = (max_logit + log_sum_exp) - arm_row[tok];
    const nll: f64 = @as(f64, nll_f32);
    const base_tok_lp: f32 = hdr.scale * @as(f32, @floatFromInt(base_u16[tok])) + hdr.min_log_prob;
    const nll_base: f64 = @as(f64, -base_tok_lp);

    const shift: f32 = max_logit + log_sum_exp;
    var imax_base: usize = 0;
    var p_log_base_max: f32 = -std.math.inf(f32);
    var s_kld: f64 = 0.0;
    var spec_acc: f64 = 0.0;

    for (arm_row, 0..) |arm_v, i| {
        const p_log_base: f32 = hdr.scale * @as(f32, @floatFromInt(base_u16[i])) + hdr.min_log_prob;
        if (i == 0 or p_log_base > p_log_base_max) {
            p_log_base_max = p_log_base;
            imax_base = i;
        }
        if (p_log_base > @as(f32, -16.0)) {
            const p_b: f32 = @exp(p_log_base);
            const term: f32 = p_b * ((p_log_base - arm_v) + shift);
            s_kld += @as(f64, term);
            const p_q: f32 = @exp(arm_v - shift);
            spec_acc += @as(f64, @min(p_q, p_b));
        }
    }

    const p_base: f64 = @exp(-nll_base);
    const p_q_tok: f64 = @exp(-nll);
    const p_diff: f64 = @as(f64, @as(f32, @floatCast(p_q_tok)) - @as(f32, @floatCast(p_base)));
    const kld_for_pct: f64 = @as(f64, @as(f32, @floatCast(s_kld)));

    try acc.record(allocator, s_kld, kld_for_pct, nll, nll_base, p_diff, spec_acc, imax == imax_base);
}

fn scoreYaqaRow(
    allocator: Allocator,
    ref_row: []const f32,
    arm_row: []const f32,
    tok: usize,
    in_half: bool,
    full_acc: *Accum,
    half_acc: *Accum,
) Error!void {
    var imax_r: usize = 0;
    var max_r_f32: f32 = -std.math.inf(f32);
    var imax_a: usize = 0;
    var max_a_f32: f32 = -std.math.inf(f32);
    for (ref_row, 0..) |rv, i| {
        const av = arm_row[i];
        if (!std.math.isFinite(rv) or !std.math.isFinite(av)) return error.NonFiniteLogit;
        if (i == 0 or rv > max_r_f32) {
            max_r_f32 = rv;
            imax_r = i;
        }
        if (i == 0 or av > max_a_f32) {
            max_a_f32 = av;
            imax_a = i;
        }
    }
    const max_r: f64 = @as(f64, max_r_f32);
    const max_a: f64 = @as(f64, max_a_f32);

    var sum_exp_r: f64 = 0.0;
    var sum_exp_a: f64 = 0.0;
    for (ref_row, 0..) |rv, i| {
        sum_exp_r += @exp(@as(f64, rv) - max_r);
        sum_exp_a += @exp(@as(f64, arm_row[i]) - max_a);
    }
    const lse_r = max_r + @log(sum_exp_r);
    const lse_a = max_a + @log(sum_exp_a);

    var kl: f64 = 0.0;
    var tv1: f64 = 0.0;
    for (ref_row, 0..) |rv, i| {
        const lpr = @as(f64, rv) - lse_r;
        const lpa = @as(f64, arm_row[i]) - lse_a;
        const pr = @exp(lpr);
        const pa = @exp(lpa);
        kl += pr * (lpr - lpa);
        tv1 += @min(pr, pa);
    }

    const nll_ref = -(@as(f64, ref_row[tok]) - lse_r);
    const nll_arm = -(@as(f64, arm_row[tok]) - lse_a);
    const p_diff = @exp(-nll_arm) - @exp(-nll_ref);
    const same_top = (imax_r == imax_a);

    try full_acc.record(allocator, kl, kl, nll_arm, nll_ref, p_diff, tv1, same_top);
    if (in_half) {
        try half_acc.record(allocator, kl, kl, nll_arm, nll_ref, p_diff, tv1, same_top);
    }
}

const ByteSource = union(enum) {
    slice: struct {
        data: []const u8,
        pos: u64 = 0,
    },
    file: struct {
        fd: fsopen.Fd,
        size: u64,
        pos: u64 = 0,
    },

    fn totalSize(self: ByteSource) u64 {
        return switch (self) {
            .slice => |s| @intCast(s.data.len),
            .file => |f| f.size,
        };
    }

    fn remaining(self: ByteSource) u64 {
        return self.totalSize() - self.pos();
    }

    fn pos(self: ByteSource) u64 {
        return switch (self) {
            .slice => |s| s.pos,
            .file => |f| f.pos,
        };
    }

    fn readExact(self: *ByteSource, dst: []u8) Error!void {
        if (self.remaining() < dst.len) return error.TruncatedDump;
        switch (self.*) {
            .slice => |*s| {
                const start: usize = @intCast(s.pos);
                @memcpy(dst, s.data[start .. start + dst.len]);
                s.pos += dst.len;
            },
            .file => |*f| {
                try fsopen.preadExact(f.fd, f.pos, dst);
                f.pos += dst.len;
            },
        }
    }
};

const MslgtReader = struct {
    src: ByteSource,
    vocab: usize = 0,
    rows_left_in_record: usize = 0,
    window_record_rows: usize = 0,
    raw_row_buf: []u8 = &.{},

    fn init(src: ByteSource) Error!MslgtReader {
        var r = MslgtReader{ .src = src };
        if (r.src.totalSize() == 0) return error.EmptyDump;
        const opened = try r.openNextRecord();
        if (!opened) return error.EmptyDump;
        return r;
    }

    fn deinit(self: *MslgtReader, allocator: Allocator) void {
        if (self.raw_row_buf.len > 0) allocator.free(self.raw_row_buf);
    }

    fn beginWindow(self: *MslgtReader, window_idx: usize) Error!void {
        if (window_idx == 0) {
            // `init()` opened record 0 at byte 0 with 0 rows consumed yet.
            return;
        }
        if (self.rows_left_in_record != 0) return error.WindowRecordMisaligned;
        self.window_record_rows = 0;
    }

    fn endWindow(self: *const MslgtReader, expected_rows: usize) Error!void {
        if (self.rows_left_in_record != 0 or self.window_record_rows != expected_rows) {
            return error.WindowRecordMisaligned;
        }
    }

    fn openNextRecord(self: *MslgtReader) Error!bool {
        const rem = self.src.remaining();
        if (rem == 0) return false;
        if (rem < 16) return error.BadDumpHeader;
        var hdr: [16]u8 = undefined;
        try self.src.readExact(&hdr);
        if (!std.mem.eql(u8, hdr[0..8], MSLGT_MAGIC)) return error.BadDumpHeader;
        const rows_u32 = std.mem.readInt(u32, hdr[8..12], .little);
        const vocab_u32 = std.mem.readInt(u32, hdr[12..16], .little);
        if (rows_u32 == 0 or vocab_u32 == 0) return error.BadDumpHeader;

        const rows: usize = @intCast(rows_u32);
        const vocab: usize = @intCast(vocab_u32);
        if (self.vocab == 0) {
            self.vocab = vocab;
        } else if (self.vocab != vocab) {
            return error.VocabMismatch;
        }

        const elems = std.math.mul(u64, rows, vocab) catch return error.BadDumpHeader;
        const payload_bytes = std.math.mul(u64, elems, 4) catch return error.BadDumpHeader;
        if (self.src.remaining() < payload_bytes) return error.TruncatedDump;

        self.rows_left_in_record = rows;
        self.window_record_rows = std.math.add(usize, self.window_record_rows, rows) catch return error.BadDumpHeader;
        return true;
    }

    fn nextRow(self: *MslgtReader, allocator: Allocator, dst: []f32) Error!bool {
        std.debug.assert(dst.len == self.vocab);
        if (self.rows_left_in_record == 0) {
            const opened = try self.openNextRecord();
            if (!opened) return false;
        }
        const byte_len = std.math.mul(usize, self.vocab, 4) catch return error.BadDumpHeader;
        if (self.raw_row_buf.len != byte_len) {
            if (self.raw_row_buf.len > 0) allocator.free(self.raw_row_buf);
            self.raw_row_buf = try allocator.alloc(u8, byte_len);
        }
        try self.src.readExact(self.raw_row_buf);
        self.rows_left_in_record -= 1;
        for (0..self.vocab) |i| {
            const bits = std.mem.readInt(u32, self.raw_row_buf[i * 4 ..][0..4], .little);
            dst[i] = @bitCast(bits);
        }
        return true;
    }

    fn expectEof(self: *MslgtReader) Error!void {
        if (self.rows_left_in_record > 0) return error.RowCountMismatch;
        if (self.src.remaining() == 0) return;
        // Validate whether remaining bytes are a malformed header or extra records.
        const has_more = try self.openNextRecord();
        if (has_more) return error.RowCountMismatch;
    }
};

fn evalSources(
    allocator: Allocator,
    method: Method,
    n_ctx: usize,
    ids_bytes: []const u8,
    ref_src: ByteSource,
    arm_src: ByteSource,
    detail: ?*ErrorDetail,
) Error!Report {
    if (n_ctx < 3) return error.InvalidContextSize;
    if (ids_bytes.len == 0 or (ids_bytes.len % 4) != 0) return error.InvalidIdsFile;
    const total_ids = ids_bytes.len / 4;
    if ((total_ids % n_ctx) != 0) return error.IdsNotMultipleOfCtx;
    const n_win = total_ids / n_ctx;
    const first_half = n_ctx / 2;
    const rows_per_dump_win = n_ctx - 1;

    var ref_reader = try MslgtReader.init(ref_src);
    defer ref_reader.deinit(allocator);
    var arm_reader = try MslgtReader.init(arm_src);
    defer arm_reader.deinit(allocator);

    if (ref_reader.vocab != arm_reader.vocab) return error.VocabMismatch;
    const vocab = ref_reader.vocab;

    const ref_row = try allocator.alloc(f32, vocab);
    defer allocator.free(ref_row);
    const arm_row = try allocator.alloc(f32, vocab);
    defer allocator.free(arm_row);
    const base_u16: []u16 = if (method == .llamacpp) try allocator.alloc(u16, vocab) else &.{};
    defer if (method == .llamacpp) allocator.free(base_u16);

    var main_acc: Accum = .{};
    defer main_acc.deinit(allocator);
    var half_acc: Accum = .{};
    defer half_acc.deinit(allocator);

    for (0..n_win) |w| {
        ref_reader.beginWindow(w) catch |err| {
            if (detail) |d| d.* = .{ .side = .ref, .window = w, .got_rows = ref_reader.window_record_rows, .expected_rows = rows_per_dump_win };
            return err;
        };
        arm_reader.beginWindow(w) catch |err| {
            if (detail) |d| d.* = .{ .side = .arm, .window = w, .got_rows = arm_reader.window_record_rows, .expected_rows = rows_per_dump_win };
            return err;
        };

        for (0..rows_per_dump_win) |j| {
            const got_ref = try ref_reader.nextRow(allocator, ref_row);
            const got_arm = try arm_reader.nextRow(allocator, arm_row);
            if (!got_ref or !got_arm) return error.RowCountMismatch;

            const tok_off = (w * n_ctx + j + 1) * 4;
            const tok_u32 = std.mem.readInt(u32, ids_bytes[tok_off..][0..4], .little);
            const tok: usize = @intCast(tok_u32);
            if (tok >= vocab) return error.TargetOutOfBounds;

            switch (method) {
                .yaqa => {
                    try scoreYaqaRow(allocator, ref_row, arm_row, tok, j >= first_half, &main_acc, &half_acc);
                },
                .llamacpp => {
                    if (j >= first_half) {
                        try scoreLlamaCppRow(allocator, ref_row, arm_row, tok, base_u16, &main_acc);
                    }
                },
            }
        }

        ref_reader.endWindow(rows_per_dump_win) catch |err| {
            if (detail) |d| d.* = .{ .side = .ref, .window = w, .got_rows = ref_reader.window_record_rows, .expected_rows = rows_per_dump_win };
            return err;
        };
        arm_reader.endWindow(rows_per_dump_win) catch |err| {
            if (detail) |d| d.* = .{ .side = .arm, .window = w, .got_rows = arm_reader.window_record_rows, .expected_rows = rows_per_dump_win };
            return err;
        };

        try main_acc.finishWindow(allocator);
        if (method == .yaqa) {
            try half_acc.finishWindow(allocator);
        }
    }

    try ref_reader.expectEof();
    try arm_reader.expectEof();

    return .{
        .method = method,
        .n_ctx = n_ctx,
        .windows = n_win,
        .rows_per_window = if (method == .yaqa) rows_per_dump_win else (rows_per_dump_win - first_half),
        .vocab = vocab,
        .total_ids = total_ids,
        .main = main_acc.finalize(),
        .half = if (method == .yaqa) half_acc.finalize() else null,
    };
}

/// Evaluates two in-memory `MSLGT001` dumps against little-endian `u32` window token ids.
pub fn evalSlices(
    allocator: Allocator,
    method: Method,
    n_ctx: usize,
    ids_bytes: []const u8,
    ref_dump: []const u8,
    arm_dump: []const u8,
) Error!Report {
    return evalSlicesWithDiag(allocator, method, n_ctx, ids_bytes, ref_dump, arm_dump, null);
}

/// Same as `evalSlices`, populating `detail` on `error.WindowRecordMisaligned`.
pub fn evalSlicesWithDiag(
    allocator: Allocator,
    method: Method,
    n_ctx: usize,
    ids_bytes: []const u8,
    ref_dump: []const u8,
    arm_dump: []const u8,
    detail: ?*ErrorDetail,
) Error!Report {
    return evalSources(
        allocator,
        method,
        n_ctx,
        ids_bytes,
        .{ .slice = .{ .data = ref_dump } },
        .{ .slice = .{ .data = arm_dump } },
        detail,
    );
}

/// Streams two opened `MSLGT001` dump files against little-endian `u32` window token ids.
pub fn evalFiles(
    allocator: Allocator,
    method: Method,
    n_ctx: usize,
    ids_bytes: []const u8,
    ref_file: fsopen.File,
    arm_file: fsopen.File,
) Error!Report {
    return evalFilesWithDiag(allocator, method, n_ctx, ids_bytes, ref_file, arm_file, null);
}

/// Same as `evalFiles`, populating `detail` on `error.WindowRecordMisaligned`.
pub fn evalFilesWithDiag(
    allocator: Allocator,
    method: Method,
    n_ctx: usize,
    ids_bytes: []const u8,
    ref_file: fsopen.File,
    arm_file: fsopen.File,
    detail: ?*ErrorDetail,
) Error!Report {
    return evalSources(
        allocator,
        method,
        n_ctx,
        ids_bytes,
        .{ .file = .{ .fd = ref_file.fd, .size = ref_file.size } },
        .{ .file = .{ .fd = arm_file.fd, .size = arm_file.size } },
        detail,
    );
}

/// Appends one `MSLGT001` record (`rows × vocab` little-endian `f32`) to `out`.
pub fn appendMslgtRecord(
    allocator: Allocator,
    out: *std.ArrayListUnmanaged(u8),
    rows: u32,
    vocab: u32,
    logits: []const f32,
) !void {
    std.debug.assert(logits.len == @as(usize, rows) * @as(usize, vocab));
    try out.appendSlice(allocator, MSLGT_MAGIC);
    var hdr_ints: [8]u8 = undefined;
    std.mem.writeInt(u32, hdr_ints[0..4], rows, .little);
    std.mem.writeInt(u32, hdr_ints[4..8], vocab, .little);
    try out.appendSlice(allocator, &hdr_ints);
    var buf: [4]u8 = undefined;
    for (logits) |v| {
        std.mem.writeInt(u32, &buf, @bitCast(v), .little);
        try out.appendSlice(allocator, &buf);
    }
}
