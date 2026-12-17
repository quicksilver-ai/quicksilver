// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-common` — Portable C++14 kernel header (`qs_kernel.h`) and smoke kernels
//! for Kernel Groups (#221) and Zero-Overhead Fusion (#223).

const std = @import("std");

pub const QS_KERNEL_HEADER: []const u8 = @embedFile("qs_kernel.h");
pub const QS_SMOKE_KERNEL_SRC: []const u8 = @embedFile("qs_smoke_kernel.qk.hpp");
pub const QS_SMOKE_SM86_PTX: []const u8 = @embedFile("qs_smoke_sm86.ptx");

pub const SmokeParams = extern struct {
    rows: u32,
    width: u32,
    scale: f32,
    pad: u32 = 0,
};

comptime {
    if (@sizeOf(SmokeParams) != 16) @compileError("SmokeParams ABI size mismatch");
}

/// Inline `qs_kernel.h` into a portable `.qk.hpp` source for Metal runtime compilation
/// (`MTLDevice.newLibraryWithSource:`) with zero AST translator.
pub fn assemblePortableMsl(
    allocator: std.mem.Allocator,
    header_src: []const u8,
    kernel_src: []const u8,
) error{OutOfMemory}![]u8 {
    const marker = "#include \"qs_kernel.h\"";
    if (std.mem.indexOf(u8, kernel_src, marker)) |idx| {
        return std.fmt.allocPrint(allocator, "{s}{s}\n{s}", .{
            kernel_src[0..idx],
            header_src,
            kernel_src[idx + marker.len ..],
        });
    }
    return std.fmt.allocPrint(allocator, "{s}\n{s}", .{ header_src, kernel_src });
}

pub fn assembleSmokeMsl(allocator: std.mem.Allocator) error{OutOfMemory}![]u8 {
    return assemblePortableMsl(allocator, QS_KERNEL_HEADER, QS_SMOKE_KERNEL_SRC);
}

test "quickgroup-common: assemblePortableMsl and AOT sm_86 PTX emission" {
    const msl = try assembleSmokeMsl(std.testing.allocator);
    defer std.testing.allocator.free(msl);
    try std.testing.expect(std.mem.indexOf(u8, msl, "#include \"qs_kernel.h\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "#define QS_KERNEL") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "QS_KERNEL qs_common_smoke_bf16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "QS_KERNEL qs_common_smoke_identity_bf16(") != null);
    try std.testing.expect(std.mem.indexOf(u8, msl, "QS_KERNEL qs_common_smoke_sync_u32(") != null);

    // Confirm freestanding NVPTX compilation emitted PTX for the smoke kernels.
    try std.testing.expect(QS_SMOKE_SM86_PTX.len > 0);
    try std.testing.expect(std.mem.indexOf(u8, QS_SMOKE_SM86_PTX, ".target sm_86") != null);
    try std.testing.expect(std.mem.indexOf(u8, QS_SMOKE_SM86_PTX, "qs_common_smoke_bf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, QS_SMOKE_SM86_PTX, "qs_common_smoke_identity_bf16") != null);
    try std.testing.expect(std.mem.indexOf(u8, QS_SMOKE_SM86_PTX, "qs_common_smoke_sync_u32") != null);
}
