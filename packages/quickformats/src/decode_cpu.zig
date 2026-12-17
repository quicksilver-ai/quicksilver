//! One borrowed weight matrix CPU reference decoder. Callers supply one row of scratch space.

const std = @import("std");
const registry = @import("registry.zig");
const gguf = @import("containers/gguf.zig");
const float_fp8 = @import("codecs/float_fp8.zig");
const row_codec = @import("codecs/row_codec.zig");

pub const WeightPlan = struct {
    pub const Layout = union(enum) { f32_le, blocks: registry.QuantFormat };
    layout: Layout,
    bytes: []const u8,
    width: usize,
    rows: usize,
    row_bytes: usize,

    pub fn init(layout: Layout, width: usize, bytes: []const u8) !WeightPlan {
        if (width == 0 or bytes.len == 0) return error.InvalidShape;
        const stride = switch (layout) {
            .f32_le => std.math.mul(usize, width, 4) catch return error.InvalidShape,
            .blocks => |f| try row_codec.serializedBytes(f, width),
        };
        if (bytes.len % stride != 0) return error.InvalidShape;
        return .{ .layout = layout, .width = width, .bytes = bytes, .rows = bytes.len / stride, .row_bytes = stride };
    }

    pub fn fromGguf(file: *const gguf.GgufFile, name: []const u8) !WeightPlan {
        const m = file.getTensor(name) orelse return error.MissingTensor;
        if (m.n_dims == 0) return error.InvalidShape;
        const layout: Layout = if (m.ggml_type == .f32)
            .f32_le
        else
            .{ .blocks = m.ggml_type.toQuantFormat() orelse return error.UnsupportedFormat };
        return init(layout, std.math.cast(usize, m.dims[0]) orelse return error.InvalidShape, file.tensorBytes(name) orelse return error.InvalidShape);
    }

    /// Construct a `WeightPlan` from a scalar dtype tag (`"float32"`, `"float16"`, `"bfloat16"`,
    /// or Safetensors strings `"F32"`, `"F16"`, `"BF16"`). Rejects packed/integer dtypes as ambiguous.
    pub fn fromDTypeTag(dtype_tag: []const u8, width: usize, bytes: []const u8) !WeightPlan {
        const layout: Layout = if (std.mem.eql(u8, dtype_tag, "float32") or std.mem.eql(u8, dtype_tag, "F32"))
            .f32_le
        else if (std.mem.eql(u8, dtype_tag, "float16") or std.mem.eql(u8, dtype_tag, "F16"))
            .{ .blocks = .fp16 }
        else if (std.mem.eql(u8, dtype_tag, "bfloat16") or std.mem.eql(u8, dtype_tag, "BF16"))
            .{ .blocks = .bf16 }
        else
            return error.AmbiguousFormat;
        return init(layout, width, bytes);
    }

    /// Construct a `WeightPlan` from any Safetensors reader exposing `getMeta(name)` and `getBytes(name)`.
    pub fn fromSafetensors(file: anytype, name: []const u8) !WeightPlan {
        const m = file.getMeta(name) orelse return error.MissingTensor;
        if (m.ndim == 0) return error.InvalidShape;
        const dt = m.dtype orelse return error.UnsupportedDType;
        const raw = file.getBytes(name) orelse return error.InvalidShape;
        const width = std.math.cast(usize, m.shape[m.ndim - 1]) orelse return error.InvalidShape;
        return fromDTypeTag(@tagName(dt), width, raw);
    }

    fn unpack(self: WeightPlan, row: usize, tmp: []f32) ![]f32 {
        if (row >= self.rows or tmp.len < self.width) return error.InvalidShape;
        const src = self.bytes[row * self.row_bytes ..][0..self.row_bytes];
        const out = tmp[0..self.width];
        switch (self.layout) {
            .blocks => |f| try row_codec.dequantizeRow(f, src, out),
            .f32_le => for (out, 0..) |*v, i| {
                v.* = @bitCast(std.mem.readInt(u32, src[4 * i ..][0..4], .little));
            },
        }
        return out;
    }

    pub fn bf16(self: WeightPlan, row: usize, dst: []u16, scratch: []f32) !void {
        if (dst.len != self.width) return error.InvalidShape;
        for (try self.unpack(row, scratch), dst) |v, *b| b.* = float_fp8.f32ToBf16(v);
    }

    /// Symmetric groups (`group_size > 0`) or per-row (`group_size == 0`, 1 scale)
    /// with zero point 0 and nearest-even codes in [-127,127].
    pub fn int8(self: WeightPlan, row: usize, dst: []i8, group_size: usize, scales: []f32, scratch: []f32) !void {
        const eff_group: usize = if (group_size == 0) self.width else group_size;
        const expected_scales = (self.width - 1) / eff_group + 1;
        if (dst.len != self.width or scales.len != expected_scales) return error.InvalidShape;
        const values = try self.unpack(row, scratch);
        for (values) |v| if (!std.math.isFinite(v)) return error.NonFinite;
        for (scales, 0..) |*scale, g| {
            const start = g * eff_group;
            const group = values[start..][0..@min(eff_group, self.width - start)];
            var peak: f32 = 0;
            for (group) |v| peak = @max(peak, @abs(v));
            scale.* = if (peak == 0) 1 else @max(peak / 127, std.math.floatTrueMin(f32));
            for (group, 0..) |v, i| {
                const code = std.math.clamp(v / scale.*, -127, 127);
                const lower = @floor(code);
                const base: i16 = @intFromFloat(lower);
                const frac = code - lower;
                dst[start + i] = @intCast(if (frac > 0.5 or (frac == 0.5 and @mod(base, 2) != 0)) base + 1 else base);
            }
        }
    }
};
