// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-common` — Portable C++14 kernel header (`qs_kernel.h`) and smoke kernels
//! for Kernel Groups (#221) and Zero-Overhead Fusion (#223).

const std = @import("std");

pub const validators = @import("validators.zig");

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

pub const PortableUnit = struct {
    name: []const u8,
    source: []const u8,
};

pub const AssembleError = error{
    OutOfMemory,
    EmptyUnitName,
    InvalidUnitName,
    DuplicateUnitName,
    MissingTrailingNewline,
    TrailingBackslash,
    ForbiddenLocalInclude,
    ForbiddenPragmaOnce,
};

/// Concatenate pre-ordered portable C++14/Metal source units into a single self-contained
/// translation unit (no include flattener, no C preprocessor lexing).
/// Refuses empty/duplicate/malformed unit names, units without a trailing `\n` or ending in a
/// line-continuation `\`, and any raw occurrence of `#include "` or `#pragma once`.
pub fn assemblePortableUnits(
    allocator: std.mem.Allocator,
    units: []const PortableUnit,
) AssembleError![]u8 {
    for (units, 0..) |unit, i| {
        if (unit.name.len == 0) return AssembleError.EmptyUnitName;
        for (unit.name) |ch| {
            if (ch == '\\' or ch == '"' or ch == '\n' or ch == '\r') {
                return AssembleError.InvalidUnitName;
            }
        }
        for (units[0..i]) |prev| {
            if (std.mem.eql(u8, prev.name, unit.name)) return AssembleError.DuplicateUnitName;
        }
        if (unit.source.len == 0 or unit.source[unit.source.len - 1] != '\n') {
            return AssembleError.MissingTrailingNewline;
        }
        const line_end = if (unit.source.len >= 2 and unit.source[unit.source.len - 2] == '\r')
            unit.source.len - 2
        else
            unit.source.len - 1;
        if (line_end > 0 and unit.source[line_end - 1] == '\\') {
            return AssembleError.TrailingBackslash;
        }
        if (std.mem.indexOf(u8, unit.source, "#include \"") != null) {
            return AssembleError.ForbiddenLocalInclude;
        }
        if (std.mem.indexOf(u8, unit.source, "#pragma once") != null) {
            return AssembleError.ForbiddenPragmaOnce;
        }
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    for (units) |unit| {
        try out.appendSlice(allocator, "#line 1 \"");
        try out.appendSlice(allocator, unit.name);
        try out.appendSlice(allocator, "\"\n");
        try out.appendSlice(allocator, unit.source);
    }
    return out.toOwnedSlice(allocator);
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

test "quickgroup-common: assemblePortableUnits concatenates with #line and fails closed" {
    const unit_a = "#if defined(__METAL_VERSION__)\n#include <metal_stdlib>\n#endif\nstruct A {};\n";
    const unit_b = "struct B { A a; };\n";
    const joined = try assemblePortableUnits(std.testing.allocator, &.{
        .{ .name = "qs_kernel.h", .source = QS_KERNEL_HEADER },
        .{ .name = "a.qkh.hpp", .source = unit_a },
        .{ .name = "b.qkh.hpp", .source = unit_b },
    });
    defer std.testing.allocator.free(joined);

    try std.testing.expect(std.mem.startsWith(u8, joined, "#line 1 \"qs_kernel.h\"\n"));
    try std.testing.expect(std.mem.indexOf(u8, joined, "#line 1 \"a.qkh.hpp\"\n" ++ unit_a) != null);
    try std.testing.expect(std.mem.indexOf(u8, joined, "#line 1 \"b.qkh.hpp\"\n" ++ unit_b) != null);
    try std.testing.expect(std.mem.indexOf(u8, joined, "#include <metal_stdlib>") != null);

    // Empty, duplicate, and malformed unit names fail closed.
    try std.testing.expectError(
        AssembleError.EmptyUnitName,
        assemblePortableUnits(std.testing.allocator, &.{.{ .name = "", .source = "int x;\n" }}),
    );
    try std.testing.expectError(
        AssembleError.DuplicateUnitName,
        assemblePortableUnits(std.testing.allocator, &.{
            .{ .name = "dup.hpp", .source = "int a;\n" },
            .{ .name = "dup.hpp", .source = "int b;\n" },
        }),
    );
    for ([_][]const u8{ "a\\b.hpp", "a\"b.hpp", "a\nb.hpp", "a\rb.hpp" }) |bad_name| {
        try std.testing.expectError(
            AssembleError.InvalidUnitName,
            assemblePortableUnits(std.testing.allocator, &.{.{ .name = bad_name, .source = "int x;\n" }}),
        );
    }

    // Missing trailing newline and trailing line-continuation backslash fail closed.
    try std.testing.expectError(
        AssembleError.MissingTrailingNewline,
        assemblePortableUnits(std.testing.allocator, &.{.{ .name = "empty.hpp", .source = "" }}),
    );
    try std.testing.expectError(
        AssembleError.MissingTrailingNewline,
        assemblePortableUnits(std.testing.allocator, &.{.{ .name = "nonl.hpp", .source = "int x;" }}),
    );
    try std.testing.expectError(
        AssembleError.TrailingBackslash,
        assemblePortableUnits(std.testing.allocator, &.{.{ .name = "bs_lf.hpp", .source = "#define X 1 \\\n" }}),
    );
    try std.testing.expectError(
        AssembleError.TrailingBackslash,
        assemblePortableUnits(std.testing.allocator, &.{.{ .name = "bs_crlf.hpp", .source = "#define X 1 \\\r\n" }}),
    );

    // Raw-byte `#include "` refusal covers all former flattener bypass shapes (F1-F4):
    // F1a raw string, F1b backslash-continued string, F2 char-literal quote + block comment,
    // F3 same-line after code/directive, F4 >512-byte padded line.
    try std.testing.expectError(
        AssembleError.ForbiddenLocalInclude,
        assemblePortableUnits(std.testing.allocator, &.{.{
            .name = "f1_raw.hpp",
            .source = "const char* s = R\"(\n#include \"a.hpp\"\n)\";\n",
        }}),
    );
    try std.testing.expectError(
        AssembleError.ForbiddenLocalInclude,
        assemblePortableUnits(std.testing.allocator, &.{.{
            .name = "f1_cont.hpp",
            .source = "const char* s = \"hello \\\n#include \\\"a.hpp\\\"\\n\";\n#include \"a.hpp\"\n",
        }}),
    );
    try std.testing.expectError(
        AssembleError.ForbiddenLocalInclude,
        assemblePortableUnits(std.testing.allocator, &.{.{
            .name = "f2_char.hpp",
            .source = "const char q = '\"'; /*\n#include \"a.hpp\"\n*/\n",
        }}),
    );
    try std.testing.expectError(
        AssembleError.ForbiddenLocalInclude,
        assemblePortableUnits(std.testing.allocator, &.{.{
            .name = "f3_sameline.hpp",
            .source = "#if 1\n#endif #include \"a.hpp\"\n",
        }}),
    );
    var f4_buf: [620]u8 = @splat(' ');
    const f4_tail = "#include \"a.hpp\"\n";
    @memcpy(f4_buf[600 .. 600 + f4_tail.len], f4_tail);
    try std.testing.expectError(
        AssembleError.ForbiddenLocalInclude,
        assemblePortableUnits(std.testing.allocator, &.{.{
            .name = "f4_long.hpp",
            .source = f4_buf[0 .. 600 + f4_tail.len],
        }}),
    );

    // `#pragma once` fails closed anywhere in a unit.
    try std.testing.expectError(
        AssembleError.ForbiddenPragmaOnce,
        assemblePortableUnits(std.testing.allocator, &.{.{
            .name = "pragma.hpp",
            .source = "#pragma once\nstruct P {};\n",
        }}),
    );
}

test {
    _ = validators;
    _ = @import("validate_cli.zig");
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
