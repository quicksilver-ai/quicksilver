// SPDX-License-Identifier: Apache-2.0
//! Minimal non-math UBSan float-extension helpers (`__extenddftf2`, `__extendxftf2`)
//! required on macOS Debug/ReleaseSafe builds when `bundle_compiler_rt = false`
//! (`ubsan_rt.Value.getFloat` formats `f64`/`f80` as `f128`, while Apple's `libSystem`
//! provides every other compiler-rt builtin without shadowing `libm` / complex math).
//!
//! Ported verbatim from Zig's `lib/compiler_rt/extendf.zig` (IEEE-754 bit re-biasing only;
//! zero transcendental or complex math).
//!
//! Link-time shim, not part of any library's source set: it lives outside
//! `packages/quickdevice/src/` (the C-ABI module set audited by `quickdevice-cabi-audit`) and is
//! linked only into macOS Debug/ReleaseSafe artifacts (`buildExportControlledSharedLib` and
//! `addQsTest`); Linux never compiles it. Both symbols are weak and hidden, so they never reach a
//! library's export table (the cabi audits' `nm` step checks that table on the built dylib).

const std = @import("std");
const builtin = @import("builtin");

// On macOS arm64, `long double` is 64-bit so Zig's compiler_rt passes `f80` and `f128` via soft
// ABI structs; on macOS x86_64, `long double` is 80-bit and `f128` uses hard ABI.
const hard_f80_f128 = builtin.cpu.arch == .x86_64;

const F80Abi = if (hard_f80_f128) f80 else extern struct { mantissa: u64, exponent: u16 };
const F128Abi = if (hard_f80_f128) f128 else extern struct { lo: u64, hi: u64 };

inline fn f80FromAbi(abi: F80Abi) f80 {
    if (comptime hard_f80_f128) return abi;
    const Repr = packed struct { mantissa: u64, exponent: u16 };
    return @bitCast(Repr{ .mantissa = abi.mantissa, .exponent = abi.exponent });
}

inline fn f128ToAbi(raw: f128) F128Abi {
    if (comptime hard_f80_f128) return raw;
    const Repr = packed struct { lo: u64, hi: u64 };
    const repr: Repr = @bitCast(raw);
    return .{ .lo = repr.lo, .hi = repr.hi };
}

fn extenddftf2Impl(a: f64) callconv(.c) F128Abi {
    return f128ToAbi(extendF64ToF128(a));
}

fn extendxftf2Impl(a: F80Abi) callconv(.c) F128Abi {
    return f128ToAbi(extendF80ToF128(f80FromAbi(a)));
}

comptime {
    @export(&extenddftf2Impl, .{ .name = "__extenddftf2", .linkage = .weak, .visibility = .hidden });
    @export(&extendxftf2Impl, .{ .name = "__extendxftf2", .linkage = .weak, .visibility = .hidden });
}

fn extendF64ToF128(f: f64) f128 {
    const src_sig_bits = std.math.floatMantissaBits(f64);
    const dst_sig_bits = std.math.floatMantissaBits(f128);
    const src_bits = @bitSizeOf(f64);
    const src_exp_bits = src_bits - src_sig_bits - 1;
    const src_inf_exp: u64 = (1 << src_exp_bits) - 1;
    const src_exp_bias: u64 = src_inf_exp >> 1;

    const src_min_normal: u64 = 1 << src_sig_bits;
    const src_infinity: u64 = src_inf_exp << src_sig_bits;
    const src_sign_mask: u64 = 1 << (src_sig_bits + src_exp_bits);
    const src_abs_mask: u64 = src_sign_mask - 1;
    const src_qnan: u64 = 1 << (src_sig_bits - 1);
    const src_nan_code: u64 = src_qnan - 1;

    const dst_bits = @bitSizeOf(f128);
    const dst_exp_bits = dst_bits - dst_sig_bits - 1;
    const dst_inf_exp: u128 = (1 << dst_exp_bits) - 1;
    const dst_exp_bias: u128 = dst_inf_exp >> 1;
    const dst_min_normal: u128 = @as(u128, 1) << dst_sig_bits;

    const a_rep: u64 = @bitCast(f);
    const a_abs: u64 = a_rep & src_abs_mask;
    const sign: u64 = a_rep & src_sign_mask;
    var abs_result: u128 = undefined;

    if (a_abs -% src_min_normal < src_infinity - src_min_normal) {
        abs_result = @as(u128, a_abs) << (dst_sig_bits - src_sig_bits);
        abs_result += (dst_exp_bias - src_exp_bias) << dst_sig_bits;
    } else if (a_abs >= src_infinity) {
        abs_result = dst_inf_exp << dst_sig_bits;
        abs_result |= @as(u128, a_abs & src_qnan) << (dst_sig_bits - src_sig_bits);
        abs_result |= @as(u128, a_abs & src_nan_code) << (dst_sig_bits - src_sig_bits);
    } else if (a_abs != 0) {
        const scale: u32 = @clz(a_abs) - @clz(src_min_normal);
        abs_result = @as(u128, a_abs) << @intCast(dst_sig_bits - src_sig_bits + scale);
        abs_result ^= dst_min_normal;
        const result_exponent: u32 = @intCast(dst_exp_bias - src_exp_bias - scale + 1);
        abs_result |= @as(u128, result_exponent) << dst_sig_bits;
    } else {
        abs_result = 0;
    }

    const result: u128 = abs_result | (@as(u128, sign) << (dst_bits - src_bits));
    return @bitCast(result);
}

fn extendF80ToF128(a: f80) f128 {
    const src_int_bit: u64 = 0x8000000000000000;
    const src_sig_mask = ~src_int_bit;
    const src_sig_bits = std.math.floatMantissaBits(f80) - 1;
    const dst_sig_bits = std.math.floatMantissaBits(f128);
    const dst_bits = @bitSizeOf(f128);

    var a_rep: std.math.F80 = .fromFloat(a);
    const sign = a_rep.exp & 0x8000;
    a_rep.exp &= 0x7FFF;
    var abs_result: u128 = undefined;

    if (a_rep.exp == 0 and a_rep.fraction == 0) {
        abs_result = 0;
    } else if (a_rep.exp == 0x7FFF) {
        abs_result = @as(u128, a_rep.fraction) << (dst_sig_bits - src_sig_bits);
        abs_result |= @as(u128, a_rep.exp) << dst_sig_bits;
    } else if (a_rep.fraction & src_int_bit != 0) {
        abs_result = @as(u128, a_rep.fraction & src_sig_mask) << (dst_sig_bits - src_sig_bits);
        abs_result |= @as(u128, a_rep.exp) << dst_sig_bits;
    } else {
        abs_result = @as(u128, a_rep.fraction) << (dst_sig_bits - src_sig_bits);
    }

    const result: u128 = abs_result | (@as(u128, sign) << (dst_bits - 16));
    return @bitCast(result);
}
