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

pub const NamedInclude = struct {
    path: []const u8,
    source: []const u8,
};

pub const AssembleError = error{
    OutOfMemory,
    UnresolvedInclude,
    DuplicateInclude,
    IncludeCycle,
    IncludeDepthExceeded,
    ConditionalLocalInclude,
};

const MAX_INCLUDE_DEPTH: usize = 8;

fn lookupInclude(path: []const u8, header_src: []const u8, includes: []const NamedInclude) ?NamedInclude {
    if (std.mem.eql(u8, path, "qs_kernel.h")) return .{ .path = "qs_kernel.h", .source = header_src };
    for (includes) |inc| {
        if (std.mem.eql(u8, inc.path, path)) return inc;
    }
    return null;
}

/// Parse a local quoted preprocessor include (`#include "path"`, allowing optional spaces/tabs
/// after `#` and after `include`). Returns `null` for non-include lines and `<...>` system includes,
/// or `AssembleError.UnresolvedInclude` for a malformed quoted include without a closing `"`.
fn parseQuotedInclude(trimmed: []const u8) AssembleError!?[]const u8 {
    if (trimmed.len == 0 or trimmed[0] != '#') return null;
    const after_hash = std.mem.trimStart(u8, trimmed[1..], " \t");
    if (!std.mem.startsWith(u8, after_hash, "include")) return null;
    const after_kw = after_hash["include".len..];
    if (after_kw.len == 0 or (after_kw[0] != ' ' and after_kw[0] != '\t' and after_kw[0] != '"')) return null;
    const after_ws = std.mem.trimStart(u8, after_kw, " \t");
    if (after_ws.len == 0 or after_ws[0] != '"') return null;
    const rest = after_ws[1..];
    const end_quote = std.mem.indexOfScalar(u8, rest, '"') orelse return AssembleError.UnresolvedInclude;
    const inc_path = rest[0..end_quote];
    if (inc_path.len == 0) return AssembleError.UnresolvedInclude;
    return inc_path;
}

fn containsStr(list: []const []const u8, target: []const u8) bool {
    for (list) |item| {
        if (std.mem.eql(u8, item, target)) return true;
    }
    return false;
}

fn parseDirectiveKeyword(trimmed: []const u8) ?[]const u8 {
    if (trimmed.len == 0 or trimmed[0] != '#') return null;
    const after_hash = std.mem.trimStart(u8, trimmed[1..], " \t");
    var end: usize = 0;
    while (end < after_hash.len and ((after_hash[end] >= 'a' and after_hash[end] <= 'z') or
        (after_hash[end] >= 'A' and after_hash[end] <= 'Z') or after_hash[end] == '_')) : (end += 1)
    {}
    if (end == 0) return null;
    return after_hash[0..end];
}

/// Strip block comments (`/* ... */`) and line comments (`// ...`) from a single source line
/// while updating `in_block_comment` across lines, returning whether any non-comment code
/// precedes a preprocessor `#` on this line and the stripped code slice for directive checks.
fn scanLineForDirective(line: []const u8, in_block_comment: *bool, scratch: []u8) []const u8 {
    var out_len: usize = 0;
    var i: usize = 0;
    var in_str = false;
    while (i < line.len) {
        if (in_block_comment.*) {
            if (i + 1 < line.len and line[i] == '*' and line[i + 1] == '/') {
                in_block_comment.* = false;
                i += 2;
            } else {
                i += 1;
            }
            continue;
        }
        if (in_str) {
            if (out_len < scratch.len) {
                scratch[out_len] = line[i];
                out_len += 1;
            }
            if (line[i] == '\\' and i + 1 < line.len) {
                i += 1;
                if (out_len < scratch.len) {
                    scratch[out_len] = line[i];
                    out_len += 1;
                }
            } else if (line[i] == '"') {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if (i + 1 < line.len and line[i] == '/' and line[i + 1] == '/') {
            break;
        }
        if (i + 1 < line.len and line[i] == '/' and line[i + 1] == '*') {
            in_block_comment.* = true;
            i += 2;
            continue;
        }
        if (line[i] == '"') in_str = true;
        if (out_len < scratch.len) {
            scratch[out_len] = line[i];
            out_len += 1;
        }
        i += 1;
    }
    return std.mem.trim(u8, scratch[0..out_len], " \t");
}

fn expandIncludesRecursive(
    allocator: std.mem.Allocator,
    out: *std.ArrayList(u8),
    active: *std.ArrayList([]const u8),
    done: *std.ArrayList([]const u8),
    header_src: []const u8,
    includes: []const NamedInclude,
    src: []const u8,
    depth: usize,
) AssembleError!void {
    if (depth >= MAX_INCLUDE_DEPTH) return AssembleError.IncludeDepthExceeded;

    var lines = std.mem.splitScalar(u8, src, '\n');
    var first = true;
    var in_block_comment = false;
    var cond_depth: usize = 0;
    var dir_buf: [512]u8 = undefined;
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        const code_trimmed = scanLineForDirective(line, &in_block_comment, &dir_buf);

        if (parseDirectiveKeyword(code_trimmed)) |kw| {
            if (std.mem.eql(u8, kw, "if") or std.mem.eql(u8, kw, "ifdef") or std.mem.eql(u8, kw, "ifndef")) {
                cond_depth += 1;
            } else if (std.mem.eql(u8, kw, "endif")) {
                if (cond_depth > 0) cond_depth -= 1;
            }
        }

        if (try parseQuotedInclude(code_trimmed)) |inc_path| {
            if (cond_depth > 0) return AssembleError.ConditionalLocalInclude;
            if (containsStr(active.items, inc_path)) return AssembleError.IncludeCycle;
            if (!containsStr(done.items, inc_path)) {
                const inc = lookupInclude(inc_path, header_src, includes) orelse
                    return AssembleError.UnresolvedInclude;
                try active.append(allocator, inc.path);
                defer _ = active.pop();
                if (!first) try out.append(allocator, '\n');
                first = false;
                try expandIncludesRecursive(allocator, out, active, done, header_src, includes, inc.source, depth + 1);
                try done.append(allocator, inc.path);
            }
            continue;
        }
        // Strip `#pragma once` when flattening into a single translation unit.
        if (std.mem.eql(u8, code_trimmed, "#pragma once")) continue;
        if (!first) try out.append(allocator, '\n');
        first = false;
        try out.appendSlice(allocator, line);
    }
}

/// Inline `qs_kernel.h` and all named local `"..."` includes into a single self-contained
/// portable Metal MSL source (single include-resolution owner for both `quickgroup-common`
/// and `quickgroup-fusion`). Fails closed on unresolved, duplicate, cyclic, conditional
/// (`#if`-guarded), or overly deep local includes, and ignores commented-out includes.
pub fn assemblePortableMslWithIncludes(
    allocator: std.mem.Allocator,
    header_src: []const u8,
    includes: []const NamedInclude,
    kernel_src: []const u8,
) AssembleError![]u8 {
    for (includes, 0..) |inc, i| {
        if (std.mem.eql(u8, inc.path, "qs_kernel.h")) return AssembleError.DuplicateInclude;
        for (includes[0..i]) |prev| {
            if (std.mem.eql(u8, prev.path, inc.path)) return AssembleError.DuplicateInclude;
        }
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var active: std.ArrayList([]const u8) = .empty;
    defer active.deinit(allocator);
    var done: std.ArrayList([]const u8) = .empty;
    defer done.deinit(allocator);

    try expandIncludesRecursive(allocator, &out, &active, &done, header_src, includes, kernel_src, 0);
    return out.toOwnedSlice(allocator);
}

/// Inline `qs_kernel.h` into a portable `.qk.hpp` source for Metal runtime compilation
/// (`PipelineCache.getOrCompileBundle`) with zero AST translator, delegating to the single
/// `assemblePortableMslWithIncludes` expander. Prepends `header_src` when `kernel_src` does
/// not contain an explicit top-level `#include "qs_kernel.h"`.
pub fn assemblePortableMsl(
    allocator: std.mem.Allocator,
    header_src: []const u8,
    kernel_src: []const u8,
) AssembleError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    var active: std.ArrayList([]const u8) = .empty;
    defer active.deinit(allocator);
    var done: std.ArrayList([]const u8) = .empty;
    defer done.deinit(allocator);

    try expandIncludesRecursive(allocator, &out, &active, &done, header_src, &.{}, kernel_src, 0);
    if (!containsStr(done.items, "qs_kernel.h")) {
        const body = try out.toOwnedSlice(allocator);
        defer allocator.free(body);
        return std.fmt.allocPrint(allocator, "{s}\n{s}", .{ header_src, body });
    }
    return out.toOwnedSlice(allocator);
}

pub fn assembleSmokeMsl(allocator: std.mem.Allocator) AssembleError![]u8 {
    return assemblePortableMsl(allocator, QS_KERNEL_HEADER, QS_SMOKE_KERNEL_SRC);
}

test "quickgroup-common: assemblePortableMslWithIncludes flattens, deduplicates, and fails closed" {
    const hdr = "// QS_HDR\n";
    const inc_a = "#pragma once\n#  include   \"qs_kernel.h\"\nstruct A {};\n";
    const inc_b = "#pragma once\n#include \"a.hpp\"\nstruct B { A a; };\n";
    const kern = "#include \"qs_kernel.h\"\n#include \"a.hpp\"\n#include \"b.hpp\"\nB make_b() { return {}; }\n";

    const flat = try assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{
        .{ .path = "a.hpp", .source = inc_a },
        .{ .path = "b.hpp", .source = inc_b },
    }, kern);
    defer std.testing.allocator.free(flat);

    try std.testing.expect(std.mem.indexOf(u8, flat, "#include \"") == null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "#pragma once") == null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "struct A {};") != null);
    try std.testing.expect(std.mem.indexOf(u8, flat, "struct B { A a; };") != null);
    // Include-once deduplication: `struct A {};` appears exactly once.
    const first_a = std.mem.indexOf(u8, flat, "struct A {};").?;
    try std.testing.expect(std.mem.indexOf(u8, flat[first_a + 1 ..], "struct A {};") == null);

    // Fail closed on unresolved quoted include (and malformed unclosed quote).
    try std.testing.expectError(
        AssembleError.UnresolvedInclude,
        assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{}, "#include \"missing_header.hpp\"\n"),
    );
    try std.testing.expectError(
        AssembleError.UnresolvedInclude,
        assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{}, "#include \"unclosed.hpp\n"),
    );

    // Fail closed on duplicate include path or overriding qs_kernel.h.
    try std.testing.expectError(
        AssembleError.DuplicateInclude,
        assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{
            .{ .path = "a.hpp", .source = "" },
            .{ .path = "a.hpp", .source = "" },
        }, kern),
    );
    try std.testing.expectError(
        AssembleError.DuplicateInclude,
        assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{
            .{ .path = "qs_kernel.h", .source = "" },
        }, kern),
    );

    // Fail closed on cyclic include (a -> b -> a).
    try std.testing.expectError(
        AssembleError.IncludeCycle,
        assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{
            .{ .path = "c1.hpp", .source = "#include \"c2.hpp\"\n" },
            .{ .path = "c2.hpp", .source = "#include \"c1.hpp\"\n" },
        }, "#include \"c1.hpp\"\n"),
    );

    // Fail closed on include nesting depth >= MAX_INCLUDE_DEPTH.
    try std.testing.expectError(
        AssembleError.IncludeDepthExceeded,
        assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{
            .{ .path = "d1.hpp", .source = "#include \"d2.hpp\"\n" },
            .{ .path = "d2.hpp", .source = "#include \"d3.hpp\"\n" },
            .{ .path = "d3.hpp", .source = "#include \"d4.hpp\"\n" },
            .{ .path = "d4.hpp", .source = "#include \"d5.hpp\"\n" },
            .{ .path = "d5.hpp", .source = "#include \"d6.hpp\"\n" },
            .{ .path = "d6.hpp", .source = "#include \"d7.hpp\"\n" },
            .{ .path = "d7.hpp", .source = "#include \"d8.hpp\"\n" },
            .{ .path = "d8.hpp", .source = "int leaf;\n" },
        }, "#include \"d1.hpp\"\n"),
    );

    // Commented-out #include inside `/* ... */` or `//` is NOT expanded and must not suppress
    // the later real `#include "a.hpp"`.
    const commented = try assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{
        .{ .path = "a.hpp", .source = "struct RealA {};\n" },
    }, "/*\n#include \"a.hpp\"\n*/\n// #include \"a.hpp\"\n#include \"a.hpp\"\n");
    defer std.testing.allocator.free(commented);
    try std.testing.expect(std.mem.indexOf(u8, commented, "struct RealA {};") != null);

    // Fail closed on local `#include "..."` inside `#if`/`#ifdef`/`#ifndef` (while system
    // `#include <...>` inside `#if` stays untouched).
    try std.testing.expectError(
        AssembleError.ConditionalLocalInclude,
        assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{
            .{ .path = "a.hpp", .source = "struct A {};\n" },
        }, "#if 0\n#include \"a.hpp\"\n#endif\n#include \"a.hpp\"\n"),
    );
    const sys_inc = try assemblePortableMslWithIncludes(std.testing.allocator, hdr, &.{}, "#if defined(__METAL_VERSION__)\n#include <metal_stdlib>\n#endif\n");
    defer std.testing.allocator.free(sys_inc);
    try std.testing.expect(std.mem.indexOf(u8, sys_inc, "#include <metal_stdlib>") != null);

    // assemblePortableMsl prepends header_src when `#include "qs_kernel.h"` is absent.
    const prepended = try assemblePortableMsl(std.testing.allocator, "// PREPENDED_HDR", "void k() {}\n");
    defer std.testing.allocator.free(prepended);
    try std.testing.expect(std.mem.startsWith(u8, prepended, "// PREPENDED_HDR\nvoid k() {}"));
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
