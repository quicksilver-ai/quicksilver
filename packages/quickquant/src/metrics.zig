//! Weight-reconstruction error metrics for quantization codecs (`quick-quant`).
//!
//! Computes exact `f64` RMSE, max absolute error, SNR (dB), and cosine similarity
//! for weight rows used by `repackRow`, GPTQ, and the Safetensors/GGUF converters.
//! Model-level KLD/PPL evaluation lives in `kld.zig` (`qquant eval-kld`).

const std = @import("std");
const qf = @import("quickformats");

const Allocator = std.mem.Allocator;

pub const ErrorMetrics = struct {
    rmse: f64,
    max_abs: f64,
    snr_db: f64,
    cosine_sim: f64,
};

pub fn computeErrorMetrics(ref: []const f32, approx: []const f32) ErrorMetrics {
    const n = @min(ref.len, approx.len);
    if (n == 0) return .{ .rmse = 0, .max_abs = 0, .snr_db = 999.0, .cosine_sim = 1.0 };

    var mse_sum: f64 = 0.0;
    var sig_sum: f64 = 0.0;
    var app_sum: f64 = 0.0;
    var dot_sum: f64 = 0.0;
    var max_err: f64 = 0.0;
    for (0..n) |i| {
        const r: f64 = ref[i];
        const a: f64 = approx[i];
        const d = r - a;
        const ad = @abs(d);
        if (ad > max_err) max_err = ad;
        mse_sum += d * d;
        sig_sum += r * r;
        app_sum += a * a;
        dot_sum += r * a;
    }
    const rmse = @sqrt(mse_sum / @as(f64, @floatFromInt(n)));
    const snr_db = if (mse_sum <= 1e-30) 999.0 else 10.0 * @log10(sig_sum / mse_sum);
    const denom = @sqrt(sig_sum * app_sum);
    const cos = if (denom <= 1e-30) 1.0 else dot_sum / denom;
    return .{
        .rmse = rmse,
        .max_abs = max_err,
        .snr_db = snr_db,
        .cosine_sim = cos,
    };
}

pub const RepackResult = struct {
    bytes_written: usize,
    metrics: ErrorMetrics,
};

/// Cross-format row repacker returning written byte length and reconstruction error metrics.
pub fn repackRow(
    allocator: Allocator,
    src_fmt: qf.QuantFormat,
    src_bytes: []const u8,
    dst_fmt: qf.QuantFormat,
    dst_bytes: []u8,
    num_elems: usize,
) !RepackResult {
    const tmp_src = try allocator.alloc(f32, num_elems);
    defer allocator.free(tmp_src);
    const written = try qf.repackRowWithScratch(src_fmt, src_bytes, dst_fmt, dst_bytes, tmp_src);
    const tmp_dst = try allocator.alloc(f32, num_elems);
    defer allocator.free(tmp_dst);
    try qf.dequantizeRow(dst_fmt, dst_bytes[0..written], tmp_dst);
    return .{
        .bytes_written = written,
        .metrics = computeErrorMetrics(tmp_src, tmp_dst),
    };
}
