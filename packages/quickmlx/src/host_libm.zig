// SPDX-License-Identifier: Apache-2.0
//! Single owner of host `libSystem` / `libm` transcendental, SIMD math, and complex
//! arithmetic calls for `packages/quickmlx/src/` (`#1484`).
//!
//! Invariant: on macOS, `libquicksilver.dylib` and test binaries build with
//! `bundle_compiler_rt = false`, so every `extern "c"` math symbol declared here binds
//! directly to Apple `libSystem` (never Zig's private `compiler_rt` implementations).
//! Enforced by:
//!   - `FS-N5` (`tools/zigcheck/rows/fs.zig`): sole `packages/quickmlx/src/` owner of `libm` / `_simd_*` / `__mulsc3` externs.
//!   - `MLX-MATH-1` / `MLX-MATH-2` (`tools/zigcheck/rows/tns.zig`): forbids `@sin`/`@cos`/`@exp`/`@log`/etc.
//!     and `std.math` transcendental calls elsewhere in `packages/quickmlx/src/`.
//!   - `ext-cabi-audit` (`packages/quickmlx/src/cabi_audit_tool.zig`): runs `nm` on `libquicksilver.dylib`
//!     and fails closed if any forbidden math symbol is defined inside the dylib.

const std = @import("std");
const builtin = @import("builtin");

pub const C64 = extern struct { re: f32, im: f32 };
pub const SincosF32 = struct { s: f32, c: f32 };

const sys = if (builtin.os.tag == .macos) struct {
    const Float2 = extern struct { sinval: f32, cosval: f32 };

    // Apple libSystem scalar libm (direct bindings; never shadowed when bundle_compiler_rt = false).
    extern "c" fn sinf(x: f32) f32;
    extern "c" fn cosf(x: f32) f32;
    extern "c" fn sinhf(x: f32) f32;
    extern "c" fn coshf(x: f32) f32;
    extern "c" fn expf(x: f32) f32;
    extern "c" fn logf(x: f32) f32;
    extern "c" fn log2f(x: f32) f32;
    extern "c" fn log1pf(x: f32) f32;
    extern "c" fn logbf(x: f32) f32;
    extern "c" fn scalbnf(x: f32, n: c_int) f32;
    extern "c" fn hypotf(x: f32, y: f32) f32;
    extern "c" fn atan2f(y: f32, x: f32) f32;
    extern "c" fn rintf(x: f32) f32;

    extern "c" fn sin(x: f64) f64;
    extern "c" fn cos(x: f64) f64;
    extern "c" fn tan(x: f64) f64;
    extern "c" fn acos(x: f64) f64;
    extern "c" fn asin(x: f64) f64;
    extern "c" fn atan(x: f64) f64;
    extern "c" fn atan2(y: f64, x: f64) f64;
    extern "c" fn sinh(x: f64) f64;
    extern "c" fn cosh(x: f64) f64;
    extern "c" fn tanh(x: f64) f64;
    extern "c" fn acosh(x: f64) f64;
    extern "c" fn asinh(x: f64) f64;
    extern "c" fn atanh(x: f64) f64;
    extern "c" fn exp(x: f64) f64;
    extern "c" fn expm1(x: f64) f64;
    extern "c" fn log(x: f64) f64;
    extern "c" fn log2(x: f64) f64;
    extern "c" fn log10(x: f64) f64;
    extern "c" fn log1p(x: f64) f64;
    extern "c" fn pow(x: f64, y: f64) f64;
    extern "c" fn erf(x: f64) f64;
    extern "c" fn rint(x: f64) f64;
    extern "c" fn fmod(x: f64, y: f64) f64;
    extern "c" fn remainder(x: f64, y: f64) f64;

    // Apple libSystem sincos_stret (exact helper emitted by Apple clang++ -O3 for std::complex<float>).
    extern "c" fn __sincosf_stret(x: f32) Float2;

    // Apple libSystem SIMD math matching Stock MLX `mlx/backend/cpu/simd/accelerate_simd.h`.
    extern "c" fn _simd_log_f4(x: @Vector(4, f32)) @Vector(4, f32);
    extern "c" fn qs_simd_precise_rsqrt_f4(in4: *const [4]f32, out4: *[4]f32) void;
    extern "c" fn _simd_acos_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_acosh_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_asin_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_asinh_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_atan_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_atanh_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_atan2_d2(y: @Vector(2, f64), x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_cosh_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_expm1_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_log_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_log2_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_log10_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_log1p_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_pow_d2(x: @Vector(2, f64), y: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_remainder_d2(x: @Vector(2, f64), y: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_sinh_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_tan_d2(x: @Vector(2, f64)) @Vector(2, f64);
    extern "c" fn _simd_tanh_d2(x: @Vector(2, f64)) @Vector(2, f64);

    // Apple libSystem complex multiplication (`(undefined) external ___mulsc3 (from libSystem)`).
    extern "c" fn __mulsc3(a: f32, b: f32, c: f32, d: f32) C64;
} else struct {
    extern "c" fn acos(x: f64) f64;
    extern "c" fn acosh(x: f64) f64;
    extern "c" fn asin(x: f64) f64;
    extern "c" fn asinh(x: f64) f64;
    extern "c" fn atan(x: f64) f64;
    extern "c" fn atanh(x: f64) f64;
    extern "c" fn atan2(y: f64, x: f64) f64;
    extern "c" fn cosh(x: f64) f64;
    extern "c" fn expm1(x: f64) f64;
    extern "c" fn log1p(x: f64) f64;
    extern "c" fn pow(x: f64, y: f64) f64;
    extern "c" fn erf(x: f64) f64;
    extern "c" fn rint(x: f64) f64;
    extern "c" fn fmod(x: f64, y: f64) f64;
    extern "c" fn remainder(x: f64, y: f64) f64;
    extern "c" fn sinh(x: f64) f64;
    extern "c" fn tan(x: f64) f64;
    extern "c" fn tanh(x: f64) f64;
};

pub inline fn sinF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.sinf(x);
    return @sin(x);
}

pub inline fn cosF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.cosf(x);
    return @cos(x);
}

pub inline fn sincosF32(x: f32) SincosF32 {
    if (comptime builtin.os.tag == .macos) {
        const sc = sys.__sincosf_stret(x);
        return .{ .s = sc.sinval, .c = sc.cosval };
    }
    return .{ .s = @sin(x), .c = @cos(x) };
}

pub inline fn sinhF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.sinhf(x);
    return std.math.sinh(x);
}

pub inline fn coshF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.coshf(x);
    return std.math.cosh(x);
}

pub inline fn expF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.expf(x);
    return @exp(x);
}

pub inline fn logF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.logf(x);
    return @log(x);
}

pub inline fn log2F32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.log2f(x);
    return @log2(x);
}

pub inline fn log1pF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.log1pf(x);
    return std.math.log1p(x);
}

pub inline fn logbF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.logbf(x);
    if (std.math.isNan(x)) return x;
    if (std.math.isInf(x)) return std.math.inf(f32);
    if (x == 0.0) return -std.math.inf(f32);
    const fr = std.math.frexp(x);
    return @floatFromInt(fr.exponent - 1);
}

pub inline fn scalbnF32(x: f32, n: c_int) f32 {
    if (comptime builtin.os.tag == .macos) return sys.scalbnf(x, n);
    return std.math.scalbn(x, n);
}

pub inline fn hypotF32(x: f32, y: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.hypotf(x, y);
    return std.math.hypot(x, y);
}

pub inline fn atan2F32(y: f32, x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.atan2f(y, x);
    return std.math.atan2(y, x);
}

pub inline fn rintF32(x: f32) f32 {
    if (comptime builtin.os.tag == .macos) return sys.rintf(x);
    if (!std.math.isFinite(x) or @abs(x) >= 8388608.0) return x;
    const f = @floor(x);
    const diff = x - f;
    if (diff > 0.5) return f + 1.0;
    if (diff < 0.5) return std.math.copysign(f, x);
    const fi: i32 = @intFromFloat(f);
    return if ((fi & 1) == 0) std.math.copysign(f, x) else f + 1.0;
}

pub inline fn sinF64(x: f64) f64 {
    if (comptime builtin.os.tag == .macos) return sys.sin(x);
    return @sin(x);
}

pub inline fn cosF64(x: f64) f64 {
    if (comptime builtin.os.tag == .macos) return sys.cos(x);
    return @cos(x);
}

pub inline fn tanF64(x: f64) f64 {
    return sys.tan(x);
}

pub inline fn acosF64(x: f64) f64 {
    return sys.acos(x);
}

pub inline fn asinF64(x: f64) f64 {
    return sys.asin(x);
}

pub inline fn atanF64(x: f64) f64 {
    return sys.atan(x);
}

pub inline fn atan2F64(y: f64, x: f64) f64 {
    return sys.atan2(y, x);
}

pub inline fn sinhF64(x: f64) f64 {
    return sys.sinh(x);
}

pub inline fn coshF64(x: f64) f64 {
    return sys.cosh(x);
}

pub inline fn tanhF64(x: f64) f64 {
    return sys.tanh(x);
}

pub inline fn acoshF64(x: f64) f64 {
    return sys.acosh(x);
}

pub inline fn asinhF64(x: f64) f64 {
    return sys.asinh(x);
}

pub inline fn atanhF64(x: f64) f64 {
    return sys.atanh(x);
}

pub inline fn expF64(x: f64) f64 {
    if (comptime builtin.os.tag == .macos) return sys.exp(x);
    return @exp(x);
}

pub inline fn expm1F64(x: f64) f64 {
    return sys.expm1(x);
}

pub inline fn logF64(x: f64) f64 {
    if (comptime builtin.os.tag == .macos) return sys.log(x);
    return @log(x);
}

pub inline fn log2F64(x: f64) f64 {
    if (comptime builtin.os.tag == .macos) return sys.log2(x);
    return @log2(x);
}

pub inline fn log10F64(x: f64) f64 {
    if (comptime builtin.os.tag == .macos) return sys.log10(x);
    return @log10(x);
}

pub inline fn log1pF64(x: f64) f64 {
    if (comptime builtin.os.tag == .macos) return sys.log1p(x);
    return std.math.log1p(x);
}

pub inline fn powF64(x: f64, y: f64) f64 {
    return sys.pow(x, y);
}

pub inline fn erfF64(x: f64) f64 {
    return sys.erf(x);
}

pub inline fn rintF64(x: f64) f64 {
    return sys.rint(x);
}

pub inline fn fmodF64(x: f64, y: f64) f64 {
    return sys.fmod(x, y);
}

pub inline fn remainderF64(x: f64, y: f64) f64 {
    return sys.remainder(x, y);
}

pub inline fn simdLogF4(x: @Vector(4, f32)) @Vector(4, f32) {
    if (comptime builtin.os.tag == .macos) return sys._simd_log_f4(x);
    return .{ @log(x[0]), @log(x[1]), @log(x[2]), @log(x[3]) };
}

pub inline fn simdPreciseRsqrtF4(x: [4]f32) [4]f32 {
    if (comptime builtin.os.tag == .macos) {
        var out: [4]f32 = undefined;
        sys.qs_simd_precise_rsqrt_f4(&x, &out);
        return out;
    }
    return .{ 1.0 / @sqrt(x[0]), 1.0 / @sqrt(x[1]), 1.0 / @sqrt(x[2]), 1.0 / @sqrt(x[3]) };
}

pub inline fn simdAcosD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_acos_d2(x);
    return .{ sys.acos(x[0]), sys.acos(x[1]) };
}

pub inline fn simdAcoshD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_acosh_d2(x);
    return .{ sys.acosh(x[0]), sys.acosh(x[1]) };
}

pub inline fn simdAsinD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_asin_d2(x);
    return .{ sys.asin(x[0]), sys.asin(x[1]) };
}

pub inline fn simdAsinhD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_asinh_d2(x);
    return .{ sys.asinh(x[0]), sys.asinh(x[1]) };
}

pub inline fn simdAtanD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_atan_d2(x);
    return .{ sys.atan(x[0]), sys.atan(x[1]) };
}

pub inline fn simdAtanhD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_atanh_d2(x);
    return .{ sys.atanh(x[0]), sys.atanh(x[1]) };
}

pub inline fn simdAtan2D2(y: @Vector(2, f64), x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_atan2_d2(y, x);
    return .{ sys.atan2(y[0], x[0]), sys.atan2(y[1], x[1]) };
}

pub inline fn simdCoshD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_cosh_d2(x);
    return .{ sys.cosh(x[0]), sys.cosh(x[1]) };
}

pub inline fn simdExpm1D2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_expm1_d2(x);
    return .{ sys.expm1(x[0]), sys.expm1(x[1]) };
}

pub inline fn simdLogD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_log_d2(x);
    return .{ @log(x[0]), @log(x[1]) };
}

pub inline fn simdLog2D2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_log2_d2(x);
    return .{ @log2(x[0]), @log2(x[1]) };
}

pub inline fn simdLog10D2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_log10_d2(x);
    return .{ @log10(x[0]), @log10(x[1]) };
}

pub inline fn simdLog1pD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_log1p_d2(x);
    return .{ sys.log1p(x[0]), sys.log1p(x[1]) };
}

pub inline fn simdPowD2(x: @Vector(2, f64), y: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_pow_d2(x, y);
    return .{ sys.pow(x[0], y[0]), sys.pow(x[1], y[1]) };
}

pub inline fn simdRemainderD2(x: @Vector(2, f64), y: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_remainder_d2(x, y);
    return .{ sys.remainder(x[0], y[0]), sys.remainder(x[1], y[1]) };
}

pub inline fn simdSinhD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_sinh_d2(x);
    return .{ sys.sinh(x[0]), sys.sinh(x[1]) };
}

pub inline fn simdTanD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_tan_d2(x);
    return .{ sys.tan(x[0]), sys.tan(x[1]) };
}

pub inline fn simdTanhD2(x: @Vector(2, f64)) @Vector(2, f64) {
    if (comptime builtin.os.tag == .macos) return sys._simd_tanh_d2(x);
    return .{ sys.tanh(x[0]), sys.tanh(x[1]) };
}

pub inline fn mulComplex64(a: C64, b: C64) C64 {
    if (comptime builtin.os.tag == .macos) return sys.__mulsc3(a.re, a.im, b.re, b.im);
    return .{ .re = a.re * b.re - a.im * b.im, .im = a.re * b.im + a.im * b.re };
}

/// IEEE-754 / C99 Annex G complex64 division matching Apple `libclang_rt.osx.a`'s
/// FMA-fused `___divsc3` (`llvm-project/compiler-rt/lib/builtins/divsc3.c` compiled at `-O2`
/// on arm64) bit-for-bit without pulling `___divsc3` into `libquicksilver.dylib` (on arm64
/// macOS, `libSystem.B.dylib` does not export `___divsc3`).
pub fn divComplex64(num: C64, den: C64) C64 {
    var a = num.re;
    var b = num.im;
    var c = den.re;
    var d = den.im;

    var ilogbw: c_int = 0;
    const ac = @abs(c);
    const ad = @abs(d);
    const max_cd = if (std.math.isNan(ac)) ad else if (std.math.isNan(ad)) ac else @max(ac, ad);
    const logbw = logbF32(max_cd);
    if (std.math.isFinite(logbw)) {
        ilogbw = @intFromFloat(logbw);
        c = scalbnF32(c, -ilogbw);
        d = scalbnF32(d, -ilogbw);
    }

    const denom = @mulAdd(f32, c, c, d * d);
    var x = scalbnF32(@mulAdd(f32, a, c, b * d) / denom, -ilogbw);
    var y = scalbnF32(@mulAdd(f32, b, c, -(a * d)) / denom, -ilogbw);

    if (std.math.isNan(x) and std.math.isNan(y)) {
        const inf = std.math.inf(f32);
        if (denom == 0.0 and (!std.math.isNan(a) or !std.math.isNan(b))) {
            const s = std.math.copysign(inf, c);
            x = s * a;
            y = s * b;
        } else if ((std.math.isInf(a) or std.math.isInf(b)) and std.math.isFinite(c) and std.math.isFinite(d)) {
            a = std.math.copysign(if (std.math.isInf(a)) @as(f32, 1.0) else @as(f32, 0.0), a);
            b = std.math.copysign(if (std.math.isInf(b)) @as(f32, 1.0) else @as(f32, 0.0), b);
            x = inf * @mulAdd(f32, a, c, b * d);
            y = inf * @mulAdd(f32, b, c, -(a * d));
        } else if (std.math.isInf(logbw) and logbw > 0.0 and std.math.isFinite(a) and std.math.isFinite(b)) {
            c = std.math.copysign(if (std.math.isInf(c)) @as(f32, 1.0) else @as(f32, 0.0), c);
            d = std.math.copysign(if (std.math.isInf(d)) @as(f32, 1.0) else @as(f32, 0.0), d);
            x = 0.0 * @mulAdd(f32, a, c, b * d);
            y = 0.0 * @mulAdd(f32, b, c, -(a * d));
        }
    }
    return .{ .re = x, .im = y };
}
