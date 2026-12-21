// SPDX-License-Identifier: Apache-2.0
//! Objective-C source guard complementing `qs_no_observe.h` (NAX-eligibility N3).
//!
//! Poison headers cannot catch string-based ObjC dispatch (`NSSelectorFromString`,
//! `sel_registerName`, `valueForKey:`) or `@available(macOS 26...` checks.
//! This host-independent test scans every `*.m` file under `src/` and `packages/`
//! outside the single observer (`packages/quickdevice/src/c/qd_observe.m`) and fails
//! closed on any forbidden bypass pattern.

const std = @import("std");
const fsopen = @import("fsopen");

test {
    _ = @import("objc_autoreleasepool_check.zig");
}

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

    // 2. Check for string-based selector/KVC dispatch targeting poisoned capability names.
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
            if (std.mem.eql(u8, rel, "src/c/qs_metal.m")) {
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
    // Clean macOS 15 residency check passes:
    try std.testing.expect(scanObjcSource(
        \\int f(void) { if (@available(macOS 15, *)) return 1; return 0; }
    ) == null);
}

test "objc-observe-grep-check: all repo .m files outside qd_observe.m are clean" {
    const a = std.testing.allocator;
    var root_dir = try fsopen.openDir(a, fsopen.CWD, ".", .{ .source = .project, .max_bytes = 0 });
    defer root_dir.close();

    var summary: WalkSummary = .{};
    for ([_][]const u8{ "src", "packages" }) |sub_name| {
        var sub = try fsopen.openDirBeneath(a, root_dir.fd, sub_name);
        defer sub.close();
        try walkDirForObjc(a, sub.fd, sub_name, &summary);
    }

    // Fail closed if expected .m files were not visited.
    try std.testing.expect(summary.seen_observer);
    try std.testing.expect(summary.seen_qs_metal);
    try std.testing.expect(summary.checked_other_m >= 1);
}
