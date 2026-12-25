// SPDX-License-Identifier: Apache-2.0
//! `quickgroup-common` — Portable C++14 kernel header (`qs_kernel.h`) and smoke kernels
//! for Kernel Groups (#221) and Zero-Overhead Fusion (#223).

const std = @import("std");
const common_header = @import("quickgroup_common_header");
const smoke_msl = @import("quickgroup_common_smoke_msl");

pub const metal_verify_record = @import("metal_verify_record");
pub const validators = @import("validators.zig");
pub const hsaco_validator = @import("hsaco_validator.zig");
pub const hsa_loader = @import("hsa_loader.zig");
pub const transcendental_table = @import("transcendental_table.zig");
pub const backends_tsv = common_header.backends_tsv;

pub const QS_KERNEL_HEADER = common_header.QS_KERNEL_HEADER;
pub const InlineHeader = common_header.InlineHeader;
pub const assembleStaticMsl = common_header.assembleStaticMsl;
pub const assemblePortableMsl = common_header.assemblePortableMsl;
pub const assemblePortableMslWithHeaders = common_header.assemblePortableMslWithHeaders;
pub const QS_SMOKE_KERNEL_SRC: []const u8 = smoke_msl.QS_SMOKE_KERNEL_SRC;
pub const SMOKE_MSL: []const u8 = smoke_msl.SMOKE_MSL;
pub const QS_OWNER_PROBE_SRC: []const u8 = smoke_msl.QS_OWNER_PROBE_SRC;
pub const OWNER_PROBE_MSL: []const u8 = smoke_msl.OWNER_PROBE_MSL;
pub const QS_SMOKE_SM86_PTX: []const u8 = @embedFile("qs_smoke_sm86.ptx");

pub const SmokeParams = common_header.smoke_abi.SmokeParams;
pub const OwnerProbeParams = common_header.smoke_abi.OwnerProbeParams;
pub const SMOKE_ABI_HEADER_FILE: []const u8 = smoke_msl.SMOKE_ABI_HEADER_FILE;

pub const PortableUnit = common_header.PortableUnit;
pub const AssembleError = common_header.AssembleError;
pub const assemblePortableUnits = common_header.assemblePortableUnits;

pub fn assembleSmokeMsl(allocator: std.mem.Allocator) error{OutOfMemory}![]u8 {
    return allocator.dupe(u8, SMOKE_MSL);
}

test "quickgroup-common: qs_smoke_abi.h matches Zig leaf byte-for-byte (#519 D1)" {
    try std.testing.expectEqualStrings(common_header.smoke_abi.PORTABLE_HEADER, SMOKE_ABI_HEADER_FILE);
    try std.testing.expect(std.mem.indexOf(u8, QS_SMOKE_KERNEL_SRC, "struct QsSmokeParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, QS_OWNER_PROBE_SRC, "struct QsOwnerProbeParams") == null);
    try std.testing.expect(std.mem.indexOf(u8, SMOKE_MSL, common_header.smoke_abi.PORTABLE_HEADER) != null);
    try std.testing.expect(std.mem.indexOf(u8, OWNER_PROBE_MSL, common_header.smoke_abi.PORTABLE_HEADER) != null);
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
    _ = hsa_loader;
    _ = transcendental_table;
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
