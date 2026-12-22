// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-common` — Portable C++14 kernel header (`qs_kernel.h`) and smoke kernels
//! for Kernel Groups (#221) and Zero-Overhead Fusion (#223).

const std = @import("std");
const common_header = @import("quickgroup_common_header");
const smoke_msl = @import("quickgroup_common_smoke_msl");

pub const metal_verify_record = @import("metal_verify_record");
pub const validators = @import("validators.zig");
pub const hsaco_validator = @import("hsaco_validator.zig");
pub const backends_tsv = common_header.backends_tsv;

pub const QS_KERNEL_HEADER = common_header.QS_KERNEL_HEADER;
pub const assembleStaticMsl = common_header.assembleStaticMsl;
pub const assemblePortableMsl = common_header.assemblePortableMsl;
pub const QS_SMOKE_KERNEL_SRC: []const u8 = smoke_msl.QS_SMOKE_KERNEL_SRC;
pub const SMOKE_MSL: []const u8 = smoke_msl.SMOKE_MSL;
pub const QS_OWNER_PROBE_SRC: []const u8 = smoke_msl.QS_OWNER_PROBE_SRC;
pub const OWNER_PROBE_MSL: []const u8 = smoke_msl.OWNER_PROBE_MSL;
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

pub const PortableUnit = common_header.PortableUnit;
pub const AssembleError = common_header.AssembleError;
pub const assemblePortableUnits = common_header.assemblePortableUnits;

pub fn assembleSmokeMsl(allocator: std.mem.Allocator) error{OutOfMemory}![]u8 {
    return allocator.dupe(u8, SMOKE_MSL);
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
    _ = backends_tsv;
    _ = validators;
    _ = hsaco_validator;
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

test "quickgroup-common: qs_tnx_sign_bits[512] and qs_hint4_lut_g16_m8[4096] match reference bit-for-bit" {
    // 1. Verify every single one of the 16,384 bits in qs_tnx_sign_bits[512] against SplitMix64.
    const sign_anchor = "qs_tnx_sign_bits[512] = {";
    const sign_pos = std.mem.indexOf(u8, QS_KERNEL_HEADER, sign_anchor) orelse return error.TestUnexpectedResult;
    const sign_after = QS_KERNEL_HEADER[sign_pos + sign_anchor.len ..];
    const sign_end = std.mem.indexOf(u8, sign_after, "};") orelse return error.TestUnexpectedResult;
    const sign_body = sign_after[0..sign_end];

    var word_count: usize = 0;
    var it = std.mem.tokenizeAny(u8, sign_body, " \t\r\n,");
    while (it.next()) |tok| {
        if (!std.mem.startsWith(u8, tok, "0x")) continue;
        const hex_part = if (std.mem.endsWith(u8, tok, "u")) tok[2 .. tok.len - 1] else tok[2..];
        const got_word = try std.fmt.parseInt(u32, hex_part, 16);
        var want_word: u32 = 0;
        const base_k: u64 = @as(u64, @intCast(word_count)) * 32;
        for (0..32) |bit_idx| {
            var z: u64 = (base_k + @as(u64, @intCast(bit_idx))) +% 0x9E3779B97F4A7C15;
            z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
            z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
            z = z ^ (z >> 31);
            want_word |= @as(u32, @truncate(z & 1)) << @as(u5, @intCast(bit_idx));
        }
        try std.testing.expectEqual(want_word, got_word);
        word_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 512), word_count);

    // 2. Verify all 4,096 int8 entries of qs_hint4_lut_g16_m8[4096] against g16-m8-v1 SHA-256.
    const m8_anchor = "qs_hint4_lut_g16_m8[4096]";
    const m8_pos = std.mem.indexOf(u8, QS_KERNEL_HEADER, m8_anchor) orelse return error.TestUnexpectedResult;
    const m8_endif = std.mem.indexOfPos(u8, QS_KERNEL_HEADER, m8_pos, "#endif\n") orelse return error.TestUnexpectedResult;
    const m8_after = QS_KERNEL_HEADER[m8_endif + "#endif\n".len ..];
    const m8_end = std.mem.indexOf(u8, m8_after, "};") orelse return error.TestUnexpectedResult;
    const m8_body = m8_after[0..m8_end];

    var raw: [4096]u8 = undefined;
    var m8_count: usize = 0;
    var m8_it = std.mem.tokenizeAny(u8, m8_body, " \t\r\n,");
    while (m8_it.next()) |tok| {
        const v = try std.fmt.parseInt(i8, tok, 10);
        try std.testing.expect(m8_count < raw.len);
        raw[m8_count] = @bitCast(v);
        m8_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 4096), m8_count);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(&raw, &digest, .{});
    const hex = std.fmt.bytesToHex(digest, .lower);
    try std.testing.expectEqualStrings("5cce5a5b38e18face23b78ce6d3c4cdc6789b6e736924a7b72293bfc9fdccafc", &hex);
}
