// SPDX-License-Identifier: Apache-2.0
//! Root-only `security.waive` policy schema for `quickpack.yaml` (`qpk publish`).
//!
//! Kept separate from `scanner.zig` so read-only consumers of `quickpack_lookup`
//! (such as `qsrv`) can parse manifests without pulling heuristic scanner pattern
//! definitions into their source closure.

const std = @import("std");
const qsyaml = @import("qsyaml");

const Allocator = std.mem.Allocator;

pub const SecurityWaiver = struct {
    path: []u8,
    sha256: []u8,
    reason: []u8,

    pub const WAIVER_KEYS = [_][]const u8{ "path", "sha256", "reason" };

    pub fn deinit(self: *SecurityWaiver, a: Allocator) void {
        a.free(self.path);
        a.free(self.sha256);
        a.free(self.reason);
    }
};

fn isWaiverHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!std.ascii.isHex(c)) return false;
    }
    return true;
}

fn isSafeSecurityWaiverRelPath(path: []const u8) bool {
    if (path.len == 0 or path[0] == '/' or path[path.len - 1] == '/') return false;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

pub const SecurityPolicy = struct {
    waive: std.ArrayListUnmanaged(SecurityWaiver) = .empty,

    pub const POLICY_KEYS = [_][]const u8{"waive"};

    pub fn deinit(self: *SecurityPolicy, a: Allocator) void {
        for (self.waive.items) |*w| w.deinit(a);
        self.waive.deinit(a);
    }

    pub fn hasWaiverForPath(self: *const SecurityPolicy, rel_path: []const u8) bool {
        for (self.waive.items) |*w| {
            if (std.mem.eql(u8, w.path, rel_path)) return true;
        }
        return false;
    }

    pub fn findMatchingWaiver(
        self: *const SecurityPolicy,
        rel_path: []const u8,
        sha256_hex: []const u8,
    ) ?*const SecurityWaiver {
        for (self.waive.items) |*w| {
            if (std.mem.eql(u8, w.path, rel_path) and
                std.ascii.eqlIgnoreCase(w.sha256, sha256_hex))
            {
                return w;
            }
        }
        return null;
    }

    pub fn parseFromMap(a: Allocator, map: *const qsyaml.Map) !SecurityPolicy {
        var pol: SecurityPolicy = .{};
        errdefer pol.deinit(a);

        map.expectOnly(&POLICY_KEYS, null) catch return error.InvalidManifest;

        if (map.getOptionalList("waive", null) catch return error.InvalidManifest) |arr| {
            for (arr) |item| {
                const wm = item.asMap("waive", null) catch return error.InvalidManifest;
                wm.expectOnly(&SecurityWaiver.WAIVER_KEYS, null) catch return error.InvalidManifest;
                const path_raw = (wm.getOptionalString("path", null) catch return error.InvalidManifest) orelse return error.InvalidManifest;
                const sha_raw = (wm.getOptionalString("sha256", null) catch return error.InvalidManifest) orelse return error.InvalidManifest;
                const reason_raw = (wm.getOptionalString("reason", null) catch return error.InvalidManifest) orelse return error.InvalidManifest;

                const path_s = std.mem.trim(u8, path_raw, " \t");
                const sha_s = std.mem.trim(u8, sha_raw, " \t");
                const reason_s = std.mem.trim(u8, reason_raw, " \t");
                if (!isSafeSecurityWaiverRelPath(path_s) or !isWaiverHex64(sha_s) or reason_s.len == 0) {
                    return error.InvalidManifest;
                }
                const path_dup = try a.dupe(u8, path_s);
                errdefer a.free(path_dup);
                const sha_dup = try a.dupe(u8, sha_s);
                errdefer a.free(sha_dup);
                const reason_dup = try a.dupe(u8, reason_s);
                errdefer a.free(reason_dup);
                try pol.waive.append(a, .{
                    .path = path_dup,
                    .sha256 = sha_dup,
                    .reason = reason_dup,
                });
            }
        }
        return pol;
    }

    pub fn serializeInto(self: *const SecurityPolicy, w: *std.Io.Writer, a: Allocator) !void {
        _ = a;
        try w.writeAll("\nsecurity:\n");
        if (self.waive.items.len > 0) {
            try w.writeAll("  waive:\n");
            for (self.waive.items) |*wv| {
                try w.writeAll("    - path: ");
                try qsyaml.writeScalar(w, wv.path);
                try w.writeAll("\n      sha256: ");
                try qsyaml.writeScalar(w, wv.sha256);
                try w.writeAll("\n      reason: ");
                try qsyaml.writeScalar(w, wv.reason);
                try w.writeByte('\n');
            }
        }
    }
};

test "error-path: SecurityPolicy.parseFromMap, SecurityPolicy.serializeInto" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;

    const good_yaml =
        \\waive:
        \\  - path: src/scanner.zig
        \\    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef
        \\    reason: scanner pattern definitions
        \\
    ;
    var doc = try qsyaml.parse(gpa, good_yaml, .{});
    defer doc.deinit();
    const root_map = try doc.root.asMap("security", null);
    var pol = try SecurityPolicy.parseFromMap(gpa, root_map);
    defer pol.deinit(gpa);
    try std.testing.expect(pol.hasWaiverForPath("src/scanner.zig"));
    try std.testing.expect(pol.findMatchingWaiver("src/scanner.zig", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef") != null);
    try std.testing.expect(pol.findMatchingWaiver("src/scanner.zig", "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff") == null);

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try pol.serializeInto(&out.writer, gpa);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "security:\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, out.written(), "src/scanner.zig") != null);

    const bad_yamls = [_][]const u8{
        "unknown_key: true\n",
        "waive:\n  - path: ../escape.zig\n    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n    reason: bad\n",
        "waive:\n  - path: /abs.zig\n    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n    reason: bad\n",
        "waive:\n  - path: src/ok.zig\n    sha256: nothex\n    reason: bad\n",
        "waive:\n  - path: src/ok.zig\n    sha256: 0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\n    reason: \"\"\n",
    };
    for (bad_yamls) |by| {
        var bdoc = try qsyaml.parse(gpa, by, .{});
        defer bdoc.deinit();
        const bmap = try bdoc.root.asMap("security", null);
        try std.testing.expectError(error.InvalidManifest, SecurityPolicy.parseFromMap(gpa, bmap));
    }

    const runs = try qsgate.run(struct {
        fn check(a: Allocator, m: *const qsyaml.Map) !void {
            var p = try SecurityPolicy.parseFromMap(a, m);
            defer p.deinit(a);
            var w: std.Io.Writer.Allocating = .init(a);
            defer w.deinit();
            try p.serializeInto(&w.writer, a);
        }
    }.check, .{root_map});
    try std.testing.expect(runs >= 2);
}
