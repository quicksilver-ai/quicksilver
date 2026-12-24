//! Stock MLX's array text (`mlx_array_tostring`): what `std::ostream << array` writes in MLX
//! 0.33 with the default print options.
//!
//! - The text is `array(<values>, dtype=<name>)`; a 0-d array writes its one value.
//! - Each axis is a bracketed, comma-separated list. An axis longer than `2 * edge_items` writes
//!   its first and last `edge_items` entries around `...`. The threshold is per axis, not a total.
//! - The last axis separates its values with ", ". Every other axis puts each entry after the
//!   first on a new line, indented by 7 + axis spaces (the width of `array([` plus the nesting).
//! - Values print with C++ ostream defaults: integers in decimal, bool as true/false
//!   (`std::boolalpha`), and every float as a double at precision 6 in the general notation,
//!   which is C's "%.6g" in the C locale. The C library rounds the exact binary value to nearest,
//!   ties to even, and writes a NaN without its sign.

const std = @import("std");
const ext = @import("../ext/root.zig");
const mlx = @import("mlx.zig");

/// The entries kept at each end of a summarized axis.
pub const edge_items = 3;
/// The significant digits of a float (the ostream default precision).
const precision = 6;

/// One array to print: `base` addresses element 0 and `strides` count elements.
pub const View = struct {
    dtype: mlx.mlx_dtype,
    shape: []const i32,
    strides: []const i64,
    base: [*]const u8,
};

pub fn write(out: *std.ArrayListUnmanaged(u8), gpa: std.mem.Allocator, v: View) std.mem.Allocator.Error!void {
    try out.appendSlice(gpa, "array(");
    if (v.shape.len == 0) try writeValue(out, gpa, v, 0) else try writeAxis(out, gpa, v, 0, 0);
    try out.appendSlice(gpa, ", dtype=");
    try out.appendSlice(gpa, dtypeName(v.dtype));
    try out.append(gpa, ')');
}

fn writeAxis(out: *std.ArrayListUnmanaged(u8), gpa: std.mem.Allocator, v: View, axis: usize, offset: i64) std.mem.Allocator.Error!void {
    const n: usize = @intCast(v.shape[axis]);
    const last = axis + 1 == v.shape.len;
    try out.append(gpa, '[');
    var i: usize = 0;
    while (i < n) : (i += 1) {
        if (i > 0 and !last) try out.appendNTimes(gpa, ' ', 7 + axis);
        if (n > 2 * edge_items and i == edge_items) {
            try out.appendSlice(gpa, "...");
            i = n - edge_items - 1;
        } else {
            const at = offset + @as(i64, @intCast(i)) * v.strides[axis];
            if (last) try writeValue(out, gpa, v, at) else try writeAxis(out, gpa, v, axis + 1, at);
        }
        if (i + 1 < n) try out.appendSlice(gpa, if (last) ", " else ",\n");
    }
    try out.append(gpa, ']');
}

fn writeValue(out: *std.ArrayListUnmanaged(u8), gpa: std.mem.Allocator, v: View, at: i64) std.mem.Allocator.Error!void {
    const elem_bytes: i64 = @intCast(mlx.mlx_dtype_size(v.dtype));
    const bytes: i64 = at * elem_bytes;
    const p: [*]const u8 = if (bytes >= 0) v.base + @as(usize, @intCast(bytes)) else v.base - @as(usize, @intCast(-bytes));
    var buf: [32]u8 = undefined;
    const text: []const u8 = switch (v.dtype) {
        .bool_ => if (p[0] != 0) "true" else "false",
        .uint8 => decimal(&buf, p[0]),
        .int8 => decimal(&buf, @as(i8, @bitCast(p[0]))),
        .uint16 => decimal(&buf, std.mem.readInt(u16, p[0..2], .little)),
        .int16 => decimal(&buf, std.mem.readInt(i16, p[0..2], .little)),
        .uint32 => decimal(&buf, std.mem.readInt(u32, p[0..4], .little)),
        .int32 => decimal(&buf, std.mem.readInt(i32, p[0..4], .little)),
        .uint64 => decimal(&buf, std.mem.readInt(u64, p[0..8], .little)),
        .int64 => decimal(&buf, std.mem.readInt(i64, p[0..8], .little)),
        .float16 => formatFloat(&buf, @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, p[0..2], .little))))),
        .bfloat16 => formatFloat(&buf, ext.bf16ToF32(std.mem.readInt(u16, p[0..2], .little))),
        .float32 => formatFloat(&buf, @bitCast(std.mem.readInt(u32, p[0..4], .little))),
        .float64 => formatDouble(&buf, @bitCast(std.mem.readInt(u64, p[0..8], .little))),
        .complex64 => {
            // print(complex64_t), utils.cpp:105: a sign always, and a NaN imaginary part takes '+'.
            try out.appendSlice(gpa, formatFloat(&buf, @bitCast(std.mem.readInt(u32, p[0..4], .little))));
            const imag: f32 = @bitCast(std.mem.readInt(u32, p[4..8], .little));
            const minus = imag < 0;
            try out.append(gpa, if (minus) '-' else '+');
            try out.appendSlice(gpa, formatFloat(&buf, if (minus) -imag else imag));
            return out.append(gpa, 'j');
        },
    };
    try out.appendSlice(gpa, text);
}

fn formatDouble(buf: *[32]u8, x: f64) []const u8 {
    const bits: u64 = @bitCast(x);
    const biased: i32 = @intCast((bits >> 52) & 0x7ff);
    const fraction: u64 = bits & 0x000f_ffff_ffff_ffff;
    if (biased == 0x7ff) {
        if (fraction != 0) return copy(buf, "nan");
        return copy(buf, if (bits >> 63 != 0) "-inf" else "inf");
    }
    const neg = (bits >> 63) != 0;
    if (biased == 0 and fraction == 0) {
        if (neg) {
            buf[0] = '-';
            buf[1] = '0';
            return buf[0..2];
        }
        buf[0] = '0';
        return buf[0..1];
    }
    const mantissa: u64 = if (biased == 0) fraction else fraction | (@as(u64, 1) << 52);
    const exp2: i32 = (if (biased == 0) 1 else biased) - 1075;
    return formatExact(buf, neg, mantissa, exp2);
}

fn decimal(buf: *[32]u8, x: anytype) []const u8 {
    return std.fmt.bufPrint(buf, "{d}", .{x}) catch unreachable;
}

pub fn dtypeName(dt: mlx.mlx_dtype) []const u8 {
    return switch (dt) {
        .bool_ => "bool",
        inline else => |tag| @tagName(tag),
    };
}

/// `x` in C's "%.6g": 6 significant digits, rounded to nearest with ties to even on the exact
/// value, in fixed notation when the decimal exponent X is in [-4, 6), else as d.ddddde±XX;
/// trailing zeros and a trailing point are dropped.
pub fn formatFloat(buf: *[32]u8, x: f32) []const u8 {
    const bits: u32 = @bitCast(x);
    const biased: i32 = @intCast((bits >> 23) & 0xff);
    const fraction: u64 = bits & 0x7f_ffff;
    if (biased == 0xff) {
        if (fraction != 0) return copy(buf, "nan");
        return copy(buf, if (bits >> 31 != 0) "-inf" else "inf");
    }
    const neg = (bits >> 31) != 0;
    if (biased == 0 and fraction == 0) {
        if (neg) {
            buf[0] = '-';
            buf[1] = '0';
            return buf[0..2];
        }
        buf[0] = '0';
        return buf[0..1];
    }
    const mantissa: u64 = if (biased == 0) fraction else fraction | (1 << 23);
    const exp2: i32 = (if (biased == 0) 1 else biased) - 150;
    return formatExact(buf, neg, mantissa, exp2);
}

fn formatExact(buf: *[32]u8, neg: bool, mantissa: u64, exp2: i32) []const u8 {
    var len: usize = 0;
    if (neg) {
        buf[0] = '-';
        len = 1;
    }

    // |x| = mantissa * 2^exp2 exactly; as a decimal integer times a power of ten, that is
    // mantissa * 2^exp2 for exp2 >= 0 and mantissa * 5^-exp2 * 10^exp2 below.
    var exact = Decimal.init(mantissa);
    var point: i32 = 0;
    if (exp2 >= 0) {
        exact.mulPow(2, @intCast(exp2));
    } else {
        exact.mulPow(5, @intCast(-exp2));
        point = exp2;
    }
    var digits_buf: [Decimal.max_digits]u8 = undefined;
    const digits = exact.digits(&digits_buf);
    var exp10: i32 = @as(i32, @intCast(digits.len)) + point - 1;

    var sig: [precision]u8 = @splat('0');
    const kept = @min(digits.len, precision);
    @memcpy(sig[0..kept], digits[0..kept]);
    if (digits.len > precision) {
        const next = digits[precision];
        const beyond = for (digits[precision + 1 ..]) |d| {
            if (d != '0') break true;
        } else false;
        const odd = (sig[precision - 1] - '0') % 2 == 1;
        if (next > '5' or (next == '5' and (beyond or odd))) {
            var k: usize = precision;
            while (k > 0) {
                k -= 1;
                if (sig[k] != '9') {
                    sig[k] += 1;
                    break;
                }
                sig[k] = '0';
            } else {
                sig[0] = '1';
                exp10 += 1;
            }
        }
    }
    var used: usize = precision;
    while (used > 1 and sig[used - 1] == '0') used -= 1;

    if (exp10 >= -4 and exp10 < precision) {
        if (exp10 >= 0) {
            const whole: usize = @intCast(exp10 + 1);
            len += copy(buf[len..], sig[0..whole]).len;
            if (used > whole) {
                buf[len] = '.';
                len += 1;
                len += copy(buf[len..], sig[whole..used]).len;
            }
        } else {
            len += copy(buf[len..], "0.").len;
            const zeros: usize = @intCast(-exp10 - 1);
            @memset(buf[len..][0..zeros], '0');
            len += zeros;
            len += copy(buf[len..], sig[0..used]).len;
        }
        return buf[0..len];
    }
    buf[len] = sig[0];
    len += 1;
    if (used > 1) {
        buf[len] = '.';
        len += 1;
        len += copy(buf[len..], sig[1..used]).len;
    }
    buf[len] = 'e';
    buf[len + 1] = if (exp10 < 0) '-' else '+';
    len += 2;
    const magnitude: u32 = @abs(exp10);
    if (magnitude < 10) {
        buf[len] = '0';
        len += 1;
    }
    len += (std.fmt.bufPrint(buf[len..], "{d}", .{magnitude}) catch unreachable).len;
    return buf[0..len];
}

fn copy(dst: []u8, src: []const u8) []const u8 {
    @memcpy(dst[0..src.len], src);
    return dst[0..src.len];
}

/// An exact non-negative integer in base 10^9 limbs, least significant first. Covers all IEEE-754
/// float32 and float64 values: smallest float64 subnormal is 2^-1074 (767 decimal digits <= 810).
const Decimal = struct {
    const base: u64 = 1_000_000_000;
    const max_limbs = 90;
    const max_digits = max_limbs * 9;

    limbs: [max_limbs]u32 = @splat(0),
    len: usize = 1,

    fn init(value: u64) Decimal {
        var d: Decimal = .{};
        d.limbs[0] = @intCast(value % base);
        d.limbs[1] = @intCast(value / base);
        d.len = if (d.limbs[1] != 0) 2 else 1;
        return d;
    }

    fn mulSmall(self: *Decimal, factor: u32) void {
        var carry: u64 = 0;
        for (self.limbs[0..self.len]) |*limb| {
            const wide = @as(u64, limb.*) * factor + carry;
            limb.* = @intCast(wide % base);
            carry = wide / base;
        }
        while (carry != 0) : (carry /= base) {
            self.limbs[self.len] = @intCast(carry % base);
            self.len += 1;
        }
    }

    /// Multiplies by radix^count for radix 2 or 5, in steps that keep each product in a u64.
    fn mulPow(self: *Decimal, comptime radix: u32, count: u32) void {
        const step = if (radix == 2) 29 else 13; // 2^29 and 5^13 are below 2^32
        var left = count;
        while (left > 0) {
            const n = @min(left, step);
            var factor: u32 = 1;
            for (0..n) |_| factor *= radix;
            self.mulSmall(factor);
            left -= n;
        }
    }

    fn digits(self: *const Decimal, buf: *[max_digits]u8) []const u8 {
        var len = (std.fmt.bufPrint(buf, "{d}", .{self.limbs[self.len - 1]}) catch unreachable).len;
        var i = self.len - 1;
        while (i > 0) {
            i -= 1;
            len += (std.fmt.bufPrint(buf[len..], "{d:0>9}", .{self.limbs[i]}) catch unreachable).len;
        }
        return buf[0..len];
    }
};
