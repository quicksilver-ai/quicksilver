// SPDX-License-Identifier: Apache-2.0
//! Objective-C source guard complementing `qs_no_observe.h` (NAX-eligibility N3).
//!
//! Poison headers cannot catch string-based ObjC dispatch (`NSSelectorFromString`,
//! `sel_registerName`, `valueForKey:`) or `@available(macOS 26...` checks.
//! This host-independent test scans every `*.m` file under the source roots of `tools/zigcheck/roots.tsv`
//! outside the single observer (`packages/quickdevice/src/c/qd_observe.m`) and fails
//! closed on any forbidden bypass pattern.

const std = @import("std");
const fsopen = @import("fsopen");
const repo_roots = @import("repo_roots");

const ALLOWED_OBSERVER_PATH = "packages/quickdevice/src/c/qd_observe.m";

const DYNAMIC_DISPATCH_API = [_][]const u8{
    "NSSelectorFromString",
    "sel_registerName",
    "valueForKey",
};

const FORBIDDEN_OBSERVE_NAMES = [_][]const u8{
    "supportsFamily",
    "architecture",
    "operatingSystemVersion",
    "maxBufferLength",
    "recommendedMaxWorkingSetSize",
    "maxThreadgroupMemoryLength",
    "maxThreadsPerThreadgroup",
    "hasUnifiedMemory",
};

const FORBIDDEN_DIRECT_CAP_TOKENS = [_][]const u8{
    "sysctlbyname",
    "\"hw.memsize\"",
    "\"hw.ncpu\"",
    "\"iogpu.rsrc_limit\"",
    "\"kern.osproductversion\"",
    "maxBufferLength",
    "recommendedMaxWorkingSetSize",
    "maxThreadgroupMemoryLength",
    "maxThreadsPerThreadgroup",
    "hasUnifiedMemory",
};

const FORBIDDEN_CHIP_STRSTR_LITERALS = [_][]const u8{
    "\"M1\"",
    "\"M2\"",
    "\"M3\"",
    "\"M4\"",
    "\"M5\"",
    "\"Ultra\"",
    "\"Max\"",
    "\"Pro\"",
};

pub const Violation = struct {
    line: usize,
    reason: []const u8,
};

fn isAsciiSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

/// Checks whether `text` contains `@available(macOS 26...` or `@available(macOS 27...`
/// (tolerating arbitrary ASCII whitespace between tokens).
fn containsAvailableMacos26Plus(text: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, "@available")) |idx| {
        var i = idx + "@available".len;
        while (i < text.len and isAsciiSpace(text[i])) : (i += 1) {}
        if (i < text.len and text[i] == '(') {
            i += 1;
            while (i < text.len and isAsciiSpace(text[i])) : (i += 1) {}
            if (std.mem.startsWith(u8, text[i..], "macOS")) {
                i += "macOS".len;
                while (i < text.len and isAsciiSpace(text[i])) : (i += 1) {}
                if (i + 1 < text.len and text[i] == '2' and text[i + 1] >= '6' and text[i + 1] <= '9') {
                    return true;
                }
                if (i + 1 < text.len and text[i] >= '3' and text[i] <= '9' and text[i + 1] >= '0' and text[i + 1] <= '9') {
                    return true;
                }
            }
        }
        pos = idx + "@available".len;
    }
    return false;
}

/// Scans one Objective-C source string outside `qd_observe.m` for string-dispatch bypasses
/// or `@available(macOS 26+` checks. Returns the first violation, or `null` if clean.
pub fn scanObjcSource(src: []const u8) ?Violation {
    // 1. Check file-wide for `@available(macOS 26+` (handles multi-line formatting).
    if (containsAvailableMacos26Plus(src)) {
        var line_no: usize = 1;
        var lines = std.mem.splitScalar(u8, src, '\n');
        while (lines.next()) |line| : (line_no += 1) {
            if (std.mem.indexOf(u8, line, "@available") != null) {
                return .{ .line = line_no, .reason = "forbidden @available(macOS 26+) outside qd_observe.m" };
            }
        }
        return .{ .line = 1, .reason = "forbidden @available(macOS 26+) outside qd_observe.m" };
    }

    // 2. Check for direct forbidden capability / sysctl / chip-name strstr queries outside qd_observe.m (#304).
    {
        var line_no: usize = 1;
        var lines = std.mem.splitScalar(u8, src, '\n');
        while (lines.next()) |line| : (line_no += 1) {
            for (FORBIDDEN_DIRECT_CAP_TOKENS) |tok| {
                if (std.mem.indexOf(u8, line, tok) != null) {
                    return .{ .line = line_no, .reason = "forbidden device capability / sysctl query outside qd_observe.m (#304)" };
                }
            }
            if (std.mem.indexOf(u8, line, "strstr(") != null) {
                for (FORBIDDEN_CHIP_STRSTR_LITERALS) |lit| {
                    if (std.mem.indexOf(u8, line, lit) != null) {
                        return .{ .line = line_no, .reason = "forbidden chip-name strstr heuristic outside qd_observe.m (#304)" };
                    }
                }
            }
        }
    }

    // 3. Check for string-based selector/KVC dispatch targeting poisoned capability names.
    var has_dynamic_api = false;
    for (DYNAMIC_DISPATCH_API) |api| {
        if (std.mem.indexOf(u8, src, api) != null) {
            has_dynamic_api = true;
            break;
        }
    }
    if (has_dynamic_api) {
        var line_no: usize = 1;
        var lines = std.mem.splitScalar(u8, src, '\n');
        while (lines.next()) |line| : (line_no += 1) {
            for (FORBIDDEN_OBSERVE_NAMES) |name| {
                if (std.mem.indexOf(u8, line, name) != null) {
                    return .{ .line = line_no, .reason = "forbidden string-based ObjC dispatch for observed capability outside qd_observe.m" };
                }
            }
        }
    }
    return null;
}

const WalkSummary = struct {
    seen_observer: bool = false,
    seen_qs_metal: bool = false,
    checked_other_m: usize = 0,
};

fn walkDirForObjc(
    allocator: std.mem.Allocator,
    dir_fd: fsopen.Fd,
    rel_prefix: []const u8,
    summary: *WalkSummary,
) !void {
    var it = try fsopen.iterate(allocator, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (std.mem.eql(u8, ent.name, ".zig-cache") or
            std.mem.eql(u8, ent.name, "zig-out") or
            std.mem.eql(u8, ent.name, ".git"))
        {
            continue;
        }
        const rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, ent.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, ent.name });
        defer allocator.free(rel);

        if (ent.kind == .directory) {
            var sub = try fsopen.openDirBeneath(allocator, dir_fd, ent.name);
            defer sub.close();
            try walkDirForObjc(allocator, sub.fd, rel, summary);
        } else if (ent.kind == .file and std.mem.endsWith(u8, ent.name, ".m")) {
            if (std.mem.eql(u8, rel, ALLOWED_OBSERVER_PATH)) {
                summary.seen_observer = true;
                continue;
            }
            if (std.mem.eql(u8, rel, "packages/quicksilver-core/c/qs_metal.m")) {
                summary.seen_qs_metal = true;
            }
            const bytes = try fsopen.readAlloc(allocator, dir_fd, ent.name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
            defer allocator.free(bytes);
            if (scanObjcSource(bytes)) |v| {
                std.debug.print(
                    "[objc-observe-grep-check] FAIL {s}:{d}: {s}\n",
                    .{ rel, v.line, v.reason },
                );
                return error.ForbiddenObjcObservation;
            }
            summary.checked_other_m += 1;
        }
    }
}

test "objc-observe-grep-check: refuses string-based ObjC dispatch and @available(macOS 26+) fixtures" {
    try std.testing.expect(scanObjcSource(
        \\#import <Foundation/Foundation.h>
        \\SEL f(void) { return NSSelectorFromString(@"supportsFamily:"); }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\#import <objc/runtime.h>
        \\SEL f(void) { return sel_registerName("architecture"); }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\#import <Foundation/Foundation.h>
        \\id f(id x) { return [x valueForKey:@"operatingSystemVersion"]; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\int f(void) { if (@available(macOS 26.2, *)) return 1; return 0; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\int f(void) { if (@available( macOS  26 , * )) return 1; return 0; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\int f(void) { if (@available(macOS 27, *)) return 1; return 0; }
    ) != null);
    // #304 direct capability / sysctl / chip-name strstr rejections outside qd_observe.m:
    try std.testing.expect(scanObjcSource(
        \\uint64_t f(id<MTLDevice> d) { return d.maxBufferLength; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\uint64_t f(id<MTLDevice> d) { return d.recommendedMaxWorkingSetSize; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\uint32_t f(id<MTLDevice> d) { return (uint32_t)d.maxThreadgroupMemoryLength; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\uint32_t f(id<MTLDevice> d) { return (uint32_t)d.maxThreadsPerThreadgroup.width; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\int f(id<MTLDevice> d) { return d.hasUnifiedMemory ? 1 : 0; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\int f(void) { uint64_t v = 0; size_t l = sizeof(v); return sysctlbyname("hw.memsize", &v, &l, NULL, 0); }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\int f(const char* nm) { return strstr(nm, "M5") != NULL; }
    ) != null);
    try std.testing.expect(scanObjcSource(
        \\int f(const char* nm) { return strstr(nm, "Ultra") != NULL; }
    ) != null);
    // Clean macOS 15 residency check and debug-layer strstr pass:
    try std.testing.expect(scanObjcSource(
        \\int f(void) { if (@available(macOS 15, *)) return 1; return 0; }
    ) == null);
    try std.testing.expect(scanObjcSource(
        \\int f(const char* cls) { return strstr(cls, "MTLDebug") != NULL; }
    ) == null);
}

test "objc-observe-grep-check: all repo .m files outside qd_observe.m are clean" {
    const a = std.testing.allocator;
    var root_dir = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .project, .max_bytes = 0 });
    defer root_dir.close();

    var summary: WalkSummary = .{};
    for (repo_roots.source_roots) |sub_name| {
        var sub = try fsopen.openDirBeneath(a, root_dir.fd, sub_name);
        defer sub.close();
        try walkDirForObjc(a, sub.fd, sub_name, &summary);
    }

    // Fail closed if expected .m files were not visited.
    try std.testing.expect(summary.seen_observer);
    try std.testing.expect(summary.seen_qs_metal);
    try std.testing.expect(summary.checked_other_m >= 1);
}

// ── fc-specialize single-owner scan over all .m / .mm / .swift files ──────────

const FC_SPECIALIZE_OWNER = "packages/quicksilver-core/c/qs_metal.m";
/// Developer tools outside the library, by exact path.
const FC_SPECIALIZE_EXCEPTIONS = [_][]const u8{
    "scripts/qpk-metal-probe.m",
    // Records the kernels that MLX or Quicksilver bind: it names these methods only to hook them, and
    // forwards every call.
    "scripts/abi/kernel-trace.m",
};

fn isFcSpecializeException(rel: []const u8) bool {
    for (FC_SPECIALIZE_EXCEPTIONS) |path| {
        if (std.mem.eql(u8, rel, path)) return true;
    }
    return false;
}
const FC_SPECIALIZE_POISON_PRAGMA =
    "#pragma GCC poison newFunctionWithName newFunctionWithDescriptor newComputePipelineStateWithDescriptor newComputePipelineStateWithFunction";

const FORBIDDEN_FC_METAL_CALLS = [_][]const u8{
    "newFunctionWith",
    "newComputePipelineState",
    "makeFunction",
    "makeComputePipelineState",
};

pub fn scanFcSpecializeSource(src: []const u8) ?Violation {
    var line_no: usize = 1;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |line| : (line_no += 1) {
        for (FORBIDDEN_FC_METAL_CALLS) |needle| {
            if (std.mem.indexOf(u8, line, needle) != null) {
                return .{
                    .line = line_no,
                    .reason = "forbidden Metal function lookup or pipeline creation outside packages/quicksilver-core/c/qs_metal.m (fc-specialize)",
                };
            }
        }
    }
    return null;
}

const FcWalkSummary = struct {
    seen_owner: bool = false,
    checked_other_files: usize = 0,
};

fn isObjcOrSwiftExt(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".m") or
        std.mem.endsWith(u8, name, ".mm") or
        std.mem.endsWith(u8, name, ".swift");
}

fn walkRepoForFcSpecialize(
    allocator: std.mem.Allocator,
    dir_fd: fsopen.Fd,
    rel_prefix: []const u8,
    summary: *FcWalkSummary,
) !void {
    var it = try fsopen.iterate(allocator, dir_fd);
    defer it.deinit();
    while (try it.next()) |ent| {
        if (std.mem.eql(u8, ent.name, ".zig-cache") or
            std.mem.eql(u8, ent.name, "zig-out") or
            std.mem.eql(u8, ent.name, ".git") or
            std.mem.eql(u8, ent.name, ".quickpack") or
            std.mem.eql(u8, ent.name, "toolchain") or
            std.mem.eql(u8, ent.name, "node_modules"))
        {
            continue;
        }
        const rel = if (rel_prefix.len == 0)
            try allocator.dupe(u8, ent.name)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ rel_prefix, ent.name });
        defer allocator.free(rel);

        if (ent.kind == .directory) {
            var sub = try fsopen.openDirBeneath(allocator, dir_fd, ent.name);
            defer sub.close();
            try walkRepoForFcSpecialize(allocator, sub.fd, rel, summary);
        } else if (ent.kind == .file and isObjcOrSwiftExt(ent.name)) {
            const bytes = try fsopen.readAlloc(allocator, dir_fd, ent.name, .{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
            defer allocator.free(bytes);
            if (std.mem.eql(u8, rel, FC_SPECIALIZE_OWNER)) {
                summary.seen_owner = true;
                if (std.mem.indexOf(u8, bytes, FC_SPECIALIZE_POISON_PRAGMA) == null) {
                    std.debug.print(
                        "[fc-specialize-scan] FAIL {s}: missing poison pragma `{s}`\n",
                        .{ rel, FC_SPECIALIZE_POISON_PRAGMA },
                    );
                    return error.MissingFcPoisonPragma;
                }
                continue;
            }
            if (isFcSpecializeException(rel)) {
                continue;
            }
            if (scanFcSpecializeSource(bytes)) |v| {
                std.debug.print(
                    "[fc-specialize-scan] FAIL {s}:{d}: {s}\n",
                    .{ rel, v.line, v.reason },
                );
                return error.ForbiddenMetalSpecializeCall;
            }
            summary.checked_other_files += 1;
        }
    }
}

test "fc-specialize scan: refuses Metal function lookup and pipeline creation fixtures" {
    try std.testing.expect(scanFcSpecializeSource("id fn = [lib newFunctionWithName:ns];") != null);
    try std.testing.expect(scanFcSpecializeSource("id fn = [lib newFunctionWithDescriptor:desc error:&err];") != null);
    try std.testing.expect(scanFcSpecializeSource("id p = [dev newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&e];") != null);
    try std.testing.expect(scanFcSpecializeSource("id p = [dev newComputePipelineStateWithFunction:f error:&e];") != null);
    try std.testing.expect(scanFcSpecializeSource("let f = lib.makeFunction(name: \"k\")") != null);
    try std.testing.expect(scanFcSpecializeSource("let p = try dev.makeComputePipelineState(function: f)") != null);
    try std.testing.expect(scanFcSpecializeSource("id<MTLDevice> dev = MTLCreateSystemDefaultDevice();") == null);
}

test "fc-specialize scan: exceptions are exact paths, not directories or patterns" {
    try std.testing.expect(isFcSpecializeException("scripts/abi/kernel-trace.m"));
    for ([_][]const u8{
        "scripts/abi/other.m",
        "scripts/abi/kernel-trace.mm",
        "scripts/abi/sub/kernel-trace.m",
        "scripts/abi/",
        "src/scripts/abi/kernel-trace.m",
        "kernel-trace.m",
    }) |rel| try std.testing.expect(!isFcSpecializeException(rel));
}

test "fc-specialize scan: no .m, .mm, or .swift file outside qs_metal.m and the listed tools creates functions or pipelines" {
    const a = std.testing.allocator;
    var root_dir = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .project, .max_bytes = 0 });
    defer root_dir.close();

    var summary: FcWalkSummary = .{};
    try walkRepoForFcSpecialize(a, root_dir.fd, "", &summary);

    try std.testing.expect(summary.seen_owner);
    try std.testing.expect(summary.checked_other_files >= 1);
}
