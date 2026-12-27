//! End-to-end Safetensors / GGUF model inspection, quantization planning, and streaming quantization
//! converter across ALL 27 `quickquant` formats.

const std = @import("std");
const fsopen = @import("fsopen");
const qs = @import("quicksilver");
const qf = @import("quickformats");
const quickweights = @import("quickweights");
const gguf = qf.gguf;
const eval_metrics = @import("metrics.zig");
const st_writer = @import("safetensors_writer.zig");
const plans = @import("plans.zig");

const Allocator = std.mem.Allocator;

/// Formats the CLI error message for a failed `fsopen.replaceFileTracked` output write (#1860).
/// When `renamed` is true, the target file was already atomically replaced and only the
/// trailing parent-directory sync failed.
pub fn formatWriteError(buf: []u8, out_path: []const u8, renamed: bool, err: fsopen.Error) []const u8 {
    var w = std.Io.Writer.fixed(buf);
    if (renamed) {
        w.print("qquant convert: '{s}' written, folder sync failed: {s}", .{ out_path, @errorName(err) }) catch {};
    } else {
        w.print("qquant convert: failed to write '{s}': {s}", .{ out_path, @errorName(err) }) catch {};
    }
    return buf[0..w.end];
}

pub const InspectSummary = struct {
    num_tensors: usize = 0,
    total_params: u64 = 0,
    current_bytes: u64 = 0,
    quantizable_2d_params: u64 = 0,
    kept_non2d_bytes: u64 = 0,

    pub fn estimateBytes(self: InspectSummary, fmt: qf.QuantFormat) u64 {
        return self.kept_non2d_bytes +| plans.estimateTensorBytes(fmt, self.quantizable_2d_params);
    }
};

fn isFloatDType(dt: ?qs.DType) bool {
    const d = dt orelse return false;
    return d == .bfloat16 or d == .float16 or d == .float32;
}

/// Inspects a mapped `SafetensorsFile` and estimates model footprints across all `quickquant` formats.
pub fn inspectSafetensors(st: *const quickweights.SafetensorsFile) InspectSummary {
    var sum: InspectSummary = .{};
    var it = st.entries.valueIterator();
    while (it.next()) |m| {
        sum.num_tensors += 1;
        var elems: u64 = 1;
        for (0..m.ndim) |i| elems *|= @intCast(m.shape[i]);
        const nb: u64 = @intCast(m.data_end - m.data_start);
        sum.total_params +|= elems;
        sum.current_bytes +|= nb;
        if (m.ndim == 2 and isFloatDType(m.dtype) and m.shape[1] >= 256) {
            sum.quantizable_2d_params +|= elems;
        } else {
            sum.kept_non2d_bytes +|= nb;
        }
    }
    return sum;
}

/// Build a deterministic per-tensor quantization plan for a `SafetensorsFile` under `plan`.
pub fn buildQuantPlan(
    allocator: Allocator,
    st: *const quickweights.SafetensorsFile,
    plan: plans.QuantPlan,
) ![]plans.PlanEntry {
    var list: std.ArrayListUnmanaged(plans.PlanEntry) = .empty;
    errdefer list.deinit(allocator);

    var it = st.entries.valueIterator();
    while (it.next()) |m| {
        if (m.dtype == null) return error.UnsupportedDType;
        var elems: u64 = 1;
        for (0..m.ndim) |i| elems *|= @intCast(m.shape[i]);
        const last_dim: usize = if (m.ndim > 0) @intCast(m.shape[m.ndim - 1]) else 0;
        const src_bytes: u64 = @intCast(m.data_end - m.data_start);
        const is_float_wt = isFloatDType(m.dtype);
        const dec = if (is_float_wt)
            plans.resolveTensorFormat(plan, m.name, m.ndim, last_dim)
        else
            plans.TensorDecision{ .format = .bf16, .use_gptq = false, .use_awq = false };
        const dst_bytes = if (is_float_wt) plans.estimateTensorBytes(dec.format, elems) else src_bytes;

        try list.append(allocator, .{
            .name = m.name,
            .ndim = m.ndim,
            .num_params = elems,
            .src_bytes = src_bytes,
            .dst_bytes = dst_bytes,
            .format = dec.format,
            .use_gptq = dec.use_gptq,
            .use_awq = dec.use_awq,
        });
    }

    const lessThan = struct {
        fn cmp(_: void, a: plans.PlanEntry, b: plans.PlanEntry) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    }.cmp;
    std.mem.sort(plans.PlanEntry, list.items, {}, lessThan);
    return list.toOwnedSlice(allocator);
}

/// Packed quantized matrix in ANY `QuantFormat` alongside round-trip error metrics.
pub const QuantizedMatrix = struct {
    format: qf.QuantFormat,
    rows: usize,
    cols: usize,
    data: []u8,
    metrics: eval_metrics.ErrorMetrics,

    pub fn deinit(self: *QuantizedMatrix, a: Allocator) void {
        a.free(self.data);
    }
};

/// Quantize a BF16 `[rows, cols]` matrix into ANY of the 27 `QuantFormat` targets (`cols % blockSize == 0`).
pub fn quantizeBf16Matrix(
    allocator: Allocator,
    src_bf16: []const u16,
    rows: usize,
    cols: usize,
    fmt: qf.QuantFormat,
) !QuantizedMatrix {
    const total_elems = std.math.mul(usize, rows, cols) catch return error.InvalidShape;
    if (rows == 0 or cols == 0 or (cols % fmt.blockSize()) != 0) return error.InvalidShape;
    if (src_bf16.len < total_elems) return error.InvalidShape;

    const row_bytes = try qf.serializedBytes(fmt, cols);
    const total_bytes = std.math.mul(usize, rows, row_bytes) catch return error.InvalidShape;
    const out = try allocator.alloc(u8, total_bytes);
    errdefer allocator.free(out);

    const row_src = try allocator.alloc(f32, cols);
    defer allocator.free(row_src);
    const row_deq = try allocator.alloc(f32, cols);
    defer allocator.free(row_deq);

    var mse_sum: f64 = 0.0;
    var sig_sum: f64 = 0.0;
    var app_sum: f64 = 0.0;
    var dot_sum: f64 = 0.0;
    var max_err: f64 = 0.0;

    for (0..rows) |r| {
        const src_row = src_bf16[r * cols .. (r + 1) * cols];
        for (0..cols) |c| row_src[c] = qf.bf16ToF32(src_row[c]);

        const dst_slice = out[r * row_bytes .. (r + 1) * row_bytes];
        _ = try qf.quantizeRow(fmt, row_src, dst_slice);
        try qf.dequantizeRow(fmt, dst_slice, row_deq);

        for (0..cols) |c| {
            const rv: f64 = row_src[c];
            const av: f64 = row_deq[c];
            const d = rv - av;
            const ad = @abs(d);
            if (ad > max_err) max_err = ad;
            mse_sum += d * d;
            sig_sum += rv * rv;
            app_sum += av * av;
            dot_sum += rv * av;
        }
    }
    const n_tot: f64 = @floatFromInt(total_elems);
    const denom = @sqrt(sig_sum * app_sum);
    return .{
        .format = fmt,
        .rows = rows,
        .cols = cols,
        .data = out,
        .metrics = .{
            .rmse = @sqrt(mse_sum / n_tot),
            .max_abs = max_err,
            .snr_db = if (mse_sum <= 1e-30) 999.0 else 10.0 * @log10(sig_sum / mse_sum),
            .cosine_sim = if (denom <= 1e-30) 1.0 else dot_sum / denom,
        },
    };
}

/// Separate-buffer MLX Affine Q4-G64 layout (`weights [N, K/8] u32`, `scales [N, K/64] bf16`, `biases [N, K/64] bf16`)
/// matching `quickgroup_ops_host.ops.q4G64Gemm` directly.
pub const QuantizedQ4Matrix = struct {
    weights_u32: []u32,
    scales_bf16: []u16,
    biases_bf16: []u16,
    metrics: eval_metrics.ErrorMetrics,

    pub fn deinit(self: *QuantizedQ4Matrix, a: Allocator) void {
        a.free(self.weights_u32);
        a.free(self.scales_bf16);
        a.free(self.biases_bf16);
    }
};

pub fn quantizeBf16MatrixQ4G64(
    allocator: Allocator,
    src_bf16: []const u16,
    n_rows: usize,
    k_cols: usize,
) !QuantizedQ4Matrix {
    var packed_q4 = try qf.packBf16MatrixQ4G64(allocator, src_bf16, n_rows, k_cols);
    errdefer packed_q4.deinit(allocator);

    const total_elems = n_rows * k_cols;
    const total_groups = total_elems / 64;

    var mse_sum: f64 = 0.0;
    var sig_sum: f64 = 0.0;
    var app_sum: f64 = 0.0;
    var dot_sum: f64 = 0.0;
    var max_err: f64 = 0.0;

    for (0..total_groups) |g| {
        var blk: qf.AffineQ4Block = .{
            .packed_u32 = undefined,
            .scale_bf16 = packed_q4.scales_bf16[g],
            .bias_bf16 = packed_q4.biases_bf16[g],
        };
        @memcpy(&blk.packed_u32, packed_q4.weights_u32[g * 8 .. (g + 1) * 8]);
        var deq: [64]f32 = undefined;
        qf.dequantizeAffineQ4G64(blk, &deq);
        for (0..64) |k| {
            const r: f64 = qf.bf16ToF32(src_bf16[g * 64 + k]);
            const a: f64 = deq[k];
            const d = r - a;
            if (@abs(d) > max_err) max_err = @abs(d);
            mse_sum += d * d;
            sig_sum += r * r;
            app_sum += a * a;
            dot_sum += r * a;
        }
    }
    const n_tot: f64 = @floatFromInt(total_elems);
    const denom = @sqrt(sig_sum * app_sum);
    return .{
        .weights_u32 = packed_q4.weights_u32,
        .scales_bf16 = packed_q4.scales_bf16,
        .biases_bf16 = packed_q4.biases_bf16,
        .metrics = .{
            .rmse = @sqrt(mse_sum / n_tot),
            .max_abs = max_err,
            .snr_db = if (mse_sum <= 1e-30) 999.0 else 10.0 * @log10(sig_sum / mse_sum),
            .cosine_sim = if (denom <= 1e-30) 1.0 else dot_sum / denom,
        },
    };
}

// ── End-to-End File Conversion Helpers (Safetensors <-> GGUF / Safetensors) ──

pub fn isGgufOutputPath(out_path: []const u8) bool {
    return std.mem.endsWith(u8, out_path, ".gguf");
}

/// The model name for `general.name`: the name of the input file without its folder and without `.safetensors`.
/// A folder in it would publish a local path, and the output would depend on how the path was typed (#1879).
pub fn modelNameFromPath(in_path: []const u8) []const u8 {
    const base = in_path[if (std.mem.lastIndexOfAny(u8, in_path, "/\\")) |i| i + 1 else 0..];
    const ext = ".safetensors";
    return if (base.len > ext.len and std.mem.endsWith(u8, base, ext)) base[0 .. base.len - ext.len] else base;
}

/// Validate `qquant convert` target path and plan options.
/// GGUF conversion emits a single uniform format and does not apply per-tensor plans,
/// so passing `--plan` with a `.gguf` output path fails closed instead of silently
/// falling back to uniform `gguf_q4_k`.
pub fn validateConvertOptions(
    out_path: []const u8,
    plan: ?plans.QuantPlan,
) error{PlanUnsupportedForGguf}!void {
    if (plan != null and isGgufOutputPath(out_path)) {
        return error.PlanUnsupportedForGguf;
    }
}

/// The first format that `format` or `plan` asks for and `qquant convert` does not write.
/// These are the HINT formats: their rows do not match what the served kernels read (#1895).
pub fn unsupportedConvertFormat(plan: ?plans.QuantPlan, format: ?qf.QuantFormat) ?qf.QuantFormat {
    if (format) |f| if (qf.grid.isHintFormat(f)) return f;
    if (plan) |p| {
        if (qf.grid.isHintFormat(p.default_format)) return p.default_format;
        for (p.rules) |r| if (qf.grid.isHintFormat(r.format)) return r.format;
    }
    return null;
}

pub const ConvertReport = struct {
    tensors_converted: usize = 0,
    tensors_copied: usize = 0,
    src_bytes: u64 = 0,
    dst_bytes: u64 = 0,
    avg_snr_db: f64 = 0.0,
};

fn decodeFloatTensorToF32(allocator: Allocator, dtype: qs.DType, raw: []const u8, elems: usize) ![]f32 {
    const float_dt: qf.FloatDType = switch (dtype) {
        .bfloat16 => .bfloat16,
        .float16 => .float16,
        .float32 => .float32,
        else => return error.InvalidDType,
    };
    const out = try allocator.alloc(f32, elems);
    errdefer allocator.free(out);
    try qf.decodeFloatBytesToF32(float_dt, raw, out);
    return out;
}

const FloatConvertResult = struct {
    bytes: []u8,
    snr_db: ?f64,
};

fn targetFloatDType(fmt: qf.QuantFormat) ?qs.DType {
    return switch (fmt) {
        .fp32 => .float32,
        .fp16 => .float16,
        .bf16 => .bfloat16,
        else => null,
    };
}

fn toQuickformatsFloatDType(dt: qs.DType) qf.FloatDType {
    return switch (dt) {
        .float32 => .float32,
        .float16 => .float16,
        .bfloat16 => .bfloat16,
        else => unreachable,
    };
}

/// Shared IEEE float-to-float tensor converter used by both GGUF and Safetensors paths.
/// Delegates `.float16` to the single IEEE `qf.f32ToF16Bits` owner, `.bfloat16` to `qf.f32ToBf16`,
/// and `.float32` to exact little-endian IEEE binary32 bits (preserving NaN, +-inf, overflow, -0.0,
/// and subnormals).
fn convertFloatBytes(
    allocator: Allocator,
    src_dt: qs.DType,
    dst_dt: qs.DType,
    raw: []const u8,
    elems: usize,
) !FloatConvertResult {
    const src_elem_bytes: usize = if (src_dt == .float32) 4 else 2;
    const dst_elem_bytes: usize = if (dst_dt == .float32) 4 else 2;
    const need_src_bytes = std.math.mul(usize, elems, src_elem_bytes) catch return error.InvalidShape;
    if (raw.len < need_src_bytes) return error.InvalidShape;
    const out_len = std.math.mul(usize, elems, dst_elem_bytes) catch return error.InvalidShape;
    const out_buf = try allocator.alloc(u8, out_len);
    errdefer allocator.free(out_buf);

    if (src_dt == dst_dt) {
        @memcpy(out_buf, raw[0..out_len]);
        return .{ .bytes = out_buf, .snr_db = null };
    }

    const src_fdt = toQuickformatsFloatDType(src_dt);
    const chunk_cap: usize = 4096;
    var f32_chunk: [chunk_cap]f32 = undefined;
    var offset: usize = 0;
    var tensor_sig: f64 = 0.0;
    var tensor_mse: f64 = 0.0;
    var all_finite = true;
    while (offset < elems) {
        const n = @min(chunk_cap, elems - offset);
        try qf.decodeFloatBytesToF32(
            src_fdt,
            raw[offset * src_elem_bytes .. (offset + n) * src_elem_bytes],
            f32_chunk[0..n],
        );
        const dst_chunk = out_buf[offset * dst_elem_bytes .. (offset + n) * dst_elem_bytes];
        for (0..n) |i| {
            const src_v = f32_chunk[i];
            const deq_v: f32 = switch (dst_dt) {
                .float32 => blk: {
                    std.mem.writeInt(u32, dst_chunk[i * 4 ..][0..4], @bitCast(src_v), .little);
                    break :blk src_v;
                },
                .float16 => blk: {
                    const bits = qf.f32ToF16Bits(src_v);
                    std.mem.writeInt(u16, dst_chunk[i * 2 ..][0..2], bits, .little);
                    break :blk qf.bitsToF16(bits);
                },
                .bfloat16 => blk: {
                    const bits = qf.f32ToBf16(src_v);
                    std.mem.writeInt(u16, dst_chunk[i * 2 ..][0..2], bits, .little);
                    break :blk qf.bf16ToF32(bits);
                },
                else => unreachable,
            };
            if (all_finite) {
                if (std.math.isFinite(src_v) and std.math.isFinite(deq_v)) {
                    const r: f64 = src_v;
                    const d: f64 = r - @as(f64, deq_v);
                    tensor_sig += r * r;
                    tensor_mse += d * d;
                } else {
                    all_finite = false;
                }
            }
        }
        offset += n;
    }

    var snr_opt: ?f64 = null;
    if (all_finite and elems > 0 and tensor_mse > 1e-30) {
        const snr = 10.0 * @log10(tensor_sig / tensor_mse);
        if (std.math.isFinite(snr) and snr < 900.0) snr_opt = snr;
    }
    return .{ .bytes = out_buf, .snr_db = snr_opt };
}

/// Convert a mapped `SafetensorsFile` into a quantized GGUF v3 binary buffer using `target_fmt`
/// (must be a GGUF-native format: `fp32`, `fp16`, `bf16`, `gguf_q8_0`, `gguf_q6_k`, `gguf_q5_k`,
/// `gguf_q4_k`, `gguf_q4_0`, `gguf_q3_k`, `gguf_q2_k`). Non-2D or unaligned float tensors keep
/// their source dtype (F32/F16/BF16) verbatim.
/// Fails closed with `InvalidShape` for 0-D or >4-D tensors and `UnsupportedDType` for non-float tensors.
pub fn convertSafetensorsToGgufBytes(
    allocator: Allocator,
    st: *const quickweights.SafetensorsFile,
    target_fmt: qf.QuantFormat,
    model_name: []const u8,
) !struct { bytes: []u8, report: ConvertReport } {
    const target_ggml = gguf.GgmlType.fromQuantFormat(target_fmt) orelse return error.InvalidDType;

    var gw = gguf.GgufWriter.init(allocator);
    defer gw.deinit();
    try gw.addMetadataString("general.name", model_name);
    try gw.addMetadataString("general.quantized_by", "quickquant");
    try gw.addMetadataString("quickquant.format", target_fmt.name());

    // Keep quantized payload buffers alive until `gw.toBytes()` completes.
    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
    }

    var rep: ConvertReport = .{};
    var snr_sum: f64 = 0.0;
    var snr_cnt: usize = 0;

    // Sort tensor names lexicographically for 100% deterministic GGUF output.
    var names: std.ArrayListUnmanaged([]const u8) = .empty;
    defer names.deinit(allocator);
    var kit = st.entries.keyIterator();
    while (kit.next()) |kp| try names.append(allocator, kp.*);
    const lessStr = struct {
        fn cmp(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.cmp;
    std.mem.sort([]const u8, names.items, {}, lessStr);

    for (names.items) |tname| {
        const m = st.getMeta(tname) orelse continue;
        const dt = m.dtype orelse return error.UnsupportedDType;
        const raw = st.getBytes(tname) orelse continue;
        rep.src_bytes +|= raw.len;

        if (m.ndim == 0 or m.ndim > gguf.MAX_GGUF_DIMS) return error.InvalidShape;
        var elems: usize = 1;
        for (0..m.ndim) |i| elems = std.math.mul(usize, elems, @intCast(m.shape[i])) catch return error.InvalidShape;

        // GGUF stores dims innermost-first (`dims[0] = cols`, `dims[1] = rows`).
        var gdims: [gguf.MAX_GGUF_DIMS]u64 = @splat(1);
        for (0..m.ndim) |i| gdims[i] = @intCast(m.shape[m.ndim - 1 - i]);
        const cols: usize = @intCast(gdims[0]);

        const is_float = (dt == .bfloat16 or dt == .float16 or dt == .float32);
        const can_quant = is_float and m.ndim == 2 and m.shape[0] > 0 and cols > 0 and (cols % target_fmt.blockSize()) == 0;
        if (can_quant) {
            if (targetFloatDType(target_fmt)) |out_dt| {
                if (dt == out_dt) {
                    try gw.addTensor(.{
                        .name = tname,
                        .dims = gdims[0..m.ndim],
                        .ggml_type = target_ggml,
                        .data = raw,
                    });
                    rep.tensors_copied += 1;
                    rep.dst_bytes +|= raw.len;
                } else {
                    const conv = try convertFloatBytes(allocator, dt, out_dt, raw, elems);
                    errdefer allocator.free(conv.bytes);
                    if (conv.snr_db) |snr| {
                        snr_sum += snr;
                        snr_cnt += 1;
                    }
                    try owned_bufs.ensureUnusedCapacity(allocator, 1);
                    try gw.addTensor(.{
                        .name = tname,
                        .dims = gdims[0..m.ndim],
                        .ggml_type = target_ggml,
                        .data = conv.bytes,
                    });
                    owned_bufs.appendAssumeCapacity(conv.bytes);
                    rep.tensors_converted += 1;
                    rep.dst_bytes +|= conv.bytes.len;
                }
            } else {
                const f32_vals = try decodeFloatTensorToF32(allocator, dt, raw, elems);
                defer allocator.free(f32_vals);
                const rows: usize = @intCast(m.shape[0]);
                const row_bytes = try qf.serializedBytes(target_fmt, cols);
                const packed_len = std.math.mul(usize, rows, row_bytes) catch return error.InvalidShape;
                const packed_buf = try allocator.alloc(u8, packed_len);
                errdefer allocator.free(packed_buf);

                const deq_row = try allocator.alloc(f32, cols);
                defer allocator.free(deq_row);
                for (0..rows) |r| {
                    const sr = f32_vals[r * cols .. (r + 1) * cols];
                    const dr = packed_buf[r * row_bytes .. (r + 1) * row_bytes];
                    _ = try qf.quantizeRow(target_fmt, sr, dr);
                    if (r == 0) {
                        try qf.dequantizeRow(target_fmt, dr, deq_row);
                        const em = eval_metrics.computeErrorMetrics(sr, deq_row);
                        if (std.math.isFinite(em.snr_db) and em.snr_db < 900.0) {
                            snr_sum += em.snr_db;
                            snr_cnt += 1;
                        }
                    }
                }
                try owned_bufs.ensureUnusedCapacity(allocator, 1);
                try gw.addTensor(.{
                    .name = tname,
                    .dims = gdims[0..m.ndim],
                    .ggml_type = target_ggml,
                    .data = packed_buf,
                });
                owned_bufs.appendAssumeCapacity(packed_buf);
                rep.tensors_converted += 1;
                rep.dst_bytes +|= packed_buf.len;
            }
        } else if (is_float) {
            const keep_ggml: gguf.GgmlType = switch (dt) {
                .float32 => .f32,
                .float16 => .f16,
                .bfloat16 => .bf16,
                else => unreachable,
            };
            try gw.addTensor(.{
                .name = tname,
                .dims = gdims[0..m.ndim],
                .ggml_type = keep_ggml,
                .data = raw,
            });
            rep.tensors_copied += 1;
            rep.dst_bytes +|= raw.len;
        } else {
            return error.UnsupportedDType;
        }
    }

    if (snr_cnt > 0) rep.avg_snr_db = snr_sum / @as(f64, @floatFromInt(snr_cnt));
    const bytes = try gw.toBytes(allocator);
    return .{ .bytes = bytes, .report = rep };
}

/// Convert a mapped `SafetensorsFile` into a quantized Safetensors v1 binary buffer under `plan`
/// (or a single uniform `override_fmt`). Quantized 2D tensors are emitted as `U8` packed blocks
/// (`[rows, row_bytes]`) with format metadata recorded in `"__metadata__"`.
pub fn convertSafetensorsBytes(
    allocator: Allocator,
    st: *const quickweights.SafetensorsFile,
    plan: ?plans.QuantPlan,
    override_fmt: ?qf.QuantFormat,
) !struct { bytes: []u8, report: ConvertReport } {
    var sw = st_writer.SafetensorsWriter.init(allocator);
    defer sw.deinit();
    try sw.addMetadata("format", "quicksilver");
    try sw.addMetadata("quantized_by", "quickquant");
    if (plan) |p| try sw.addMetadata("plan", p.name);
    if (override_fmt) |f| try sw.addMetadata("format_override", f.name());

    var owned_bufs: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (owned_bufs.items) |b| allocator.free(b);
        owned_bufs.deinit(allocator);
    }

    var rep: ConvertReport = .{};
    var snr_sum: f64 = 0.0;
    var snr_cnt: usize = 0;

    var it = st.entries.valueIterator();
    while (it.next()) |m| {
        const dt = m.dtype orelse return error.UnsupportedDType;
        const raw = st.getBytes(m.name) orelse continue;
        rep.src_bytes +|= raw.len;
        var shape_u: [qs.types.MAX_DIMS]usize = @splat(0);
        var elems: usize = 1;
        for (0..m.ndim) |i| {
            shape_u[i] = @intCast(m.shape[i]);
            elems = std.math.mul(usize, elems, shape_u[i]) catch return error.InvalidShape;
        }

        const is_float = (dt == .bfloat16 or dt == .float16 or dt == .float32);
        const chosen_fmt: qf.QuantFormat = if (override_fmt) |f|
            f
        else if (plan) |p|
            plans.resolveTensorFormat(p, m.name, m.ndim, if (m.ndim > 0) shape_u[m.ndim - 1] else 0).format
        else
            .bf16;

        const target_float_dt: ?qs.DType = if (is_float) targetFloatDType(chosen_fmt) else null;

        const do_quant = is_float and m.ndim == 2 and shape_u[0] > 0 and shape_u[1] > 0 and
            target_float_dt == null and
            (shape_u[1] % chosen_fmt.blockSize()) == 0;

        if (do_quant) {
            const f32_vals = try decodeFloatTensorToF32(allocator, dt, raw, elems);
            defer allocator.free(f32_vals);
            const rows = shape_u[0];
            const cols = shape_u[1];
            const row_bytes = try qf.serializedBytes(chosen_fmt, cols);
            const packed_len = std.math.mul(usize, rows, row_bytes) catch return error.InvalidShape;
            const packed_buf = try allocator.alloc(u8, packed_len);
            errdefer allocator.free(packed_buf);
            const deq_row = try allocator.alloc(f32, cols);
            defer allocator.free(deq_row);
            for (0..rows) |r| {
                const sr = f32_vals[r * cols .. (r + 1) * cols];
                const dr = packed_buf[r * row_bytes .. (r + 1) * row_bytes];
                _ = try qf.quantizeRow(chosen_fmt, sr, dr);
                if (r == 0) {
                    try qf.dequantizeRow(chosen_fmt, dr, deq_row);
                    const em = eval_metrics.computeErrorMetrics(sr, deq_row);
                    if (std.math.isFinite(em.snr_db) and em.snr_db < 900.0) {
                        snr_sum += em.snr_db;
                        snr_cnt += 1;
                    }
                }
            }
            const q_shape = [_]usize{ rows, row_bytes };
            try owned_bufs.ensureUnusedCapacity(allocator, 1);
            try sw.addTensor(m.name, "U8", &q_shape, packed_buf);
            owned_bufs.appendAssumeCapacity(packed_buf);
            rep.tensors_converted += 1;
            rep.dst_bytes +|= packed_buf.len;
        } else if (target_float_dt != null and target_float_dt.? != dt) {
            const out_dt = target_float_dt.?;
            const conv = try convertFloatBytes(allocator, dt, out_dt, raw, elems);
            errdefer allocator.free(conv.bytes);
            if (conv.snr_db) |snr| {
                snr_sum += snr;
                snr_cnt += 1;
            }
            try owned_bufs.ensureUnusedCapacity(allocator, 1);
            try sw.addTensor(m.name, qs.types.dtypeToTag(out_dt).name(), shape_u[0..m.ndim], conv.bytes);
            owned_bufs.appendAssumeCapacity(conv.bytes);
            rep.tensors_converted += 1;
            rep.dst_bytes +|= conv.bytes.len;
        } else {
            const dt_s = qs.types.dtypeToTag(dt).name();
            try sw.addTensor(m.name, dt_s, shape_u[0..m.ndim], raw);
            rep.tensors_copied += 1;
            rep.dst_bytes +|= raw.len;
        }
    }

    if (snr_cnt > 0) rep.avg_snr_db = snr_sum / @as(f64, @floatFromInt(snr_cnt));
    const bytes = try sw.toBytes(allocator);
    return .{ .bytes = bytes, .report = rep };
}
