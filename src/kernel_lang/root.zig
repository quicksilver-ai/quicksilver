// SPDX-License-Identifier: Apache-2.0
//! `quicksilver.kernel_lang` — Phase A experiment record (#209: Clang-C++ portable header + llvmlean #215).

const std = @import("std");
const types = @import("../types.zig");

pub const validators = @import("validators.zig");
pub const llvmlean = @import("llvmlean/extract.zig");
pub const artifacts = @import("quickkernel_artifacts");

pub const CPP_KERNEL_HEADER: []const u8 = @embedFile("cpp/qs_kernel.h");
pub const CPP_RMSNORM_SOURCE: []const u8 = @embedFile("cpp/rmsnorm.qk.hpp");

/// Assemble a standalone Metal MSL string for the single-source Clang C++ RMSNorm kernel
/// by inlining `qs_kernel.h` in place of `#include "qs_kernel.h"`. Zero AST translator needed.
pub fn assembleCppRmsNormMsl(allocator: std.mem.Allocator) error{OutOfMemory}![]u8 {
    const marker = "#include \"qs_kernel.h\"";
    const idx = std.mem.indexOf(u8, CPP_RMSNORM_SOURCE, marker) orelse {
        return std.fmt.allocPrint(allocator, "{s}\n{s}", .{ CPP_KERNEL_HEADER, CPP_RMSNORM_SOURCE });
    };
    return std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{
        CPP_RMSNORM_SOURCE[0..idx],
        CPP_KERNEL_HEADER,
        CPP_RMSNORM_SOURCE[idx + marker.len ..],
    });
}

pub const RmsNormParams = extern struct {
    rows: u32,
    width: u32,
    epsilon: f32,
    weighted: u32,
};

comptime {
    if (@sizeOf(RmsNormParams) != 16) @compileError("RmsNormParams ABI size mismatch");
}

/// CPU reference matching the exact strict-FP reduction and BF16 cast order of `cpp/rmsnorm.qk.hpp`.
pub fn rmsNormBf16CpuRef(
    x: []const u16,
    w: ?[]const u16,
    out: []u16,
    rows: u32,
    width: u32,
    epsilon: f32,
) void {
    @setFloatMode(.strict);
    for (0..rows) |r| {
        const base = r * width;
        var sum_sq: f32 = 0.0;
        for (0..width) |c| {
            const v = types.bf16ToF32(x[base + c]);
            sum_sq = sum_sq + v * v;
        }
        const inv_rms: f32 = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(width)) + epsilon);
        for (0..width) |c| {
            const scaled = types.f32ToBf16(types.bf16ToF32(x[base + c]) * inv_rms);
            out[base + c] = if (w) |wt| types.f32ToBf16(types.bf16ToF32(wt[c]) * types.bf16ToF32(scaled)) else scaled;
        }
    }
}

pub fn rmsNormF32CpuRef(
    x: []const f32,
    w: ?[]const f32,
    out: []f32,
    rows: u32,
    width: u32,
    epsilon: f32,
) void {
    @setFloatMode(.strict);
    for (0..rows) |r| {
        const base = r * width;
        var sum_sq: f32 = 0.0;
        for (0..width) |c| {
            const v = x[base + c];
            sum_sq = sum_sq + v * v;
        }
        const inv_rms: f32 = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(width)) + epsilon);
        for (0..width) |c| {
            const scaled = x[base + c] * inv_rms;
            out[base + c] = if (w) |wt| scaled * wt[c] else scaled;
        }
    }
}
