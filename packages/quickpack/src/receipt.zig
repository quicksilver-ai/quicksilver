// SPDX-License-Identifier: Apache-2.0
//! Single owner for the machine-local generation receipt (`.quickpack/.qpk-receipt`).
//!
//! Portable `quickpack.lock` (v5) carries only portable inputs (`source_sha256`, `prepared_sha256`)
//! and never records machine-local post-build output hashes. For packages that ran a build step,
//! this receipt lives inside `.quickpack/` alongside `.qpk-lock` and `.qpk-previous` (so
//! transactional publish and `qpk rollback` keep it atomic with the installed generation) and
//! records `(build_key, prepared_sha256, built_tree_sha256)` so `qpk verify` catches any
//! post-install tampering of built packages.
const std = @import("std");
const fsopen = @import("fsopen");
const qsyaml = @import("qsyaml");
const manifest = @import("manifest.zig");
const approval = @import("approval.zig");

const Allocator = std.mem.Allocator;

pub const RECEIPT_FILE = @import("store.zig").RECEIPT_NAME;
pub const RECEIPT_FORMAT: i64 = 1;
pub const RECEIPT_MAX_BYTES: usize = 2 * 1024 * 1024;

pub const Error = error{
    OutOfMemory,
    InvalidReceipt,
    PathEscape,
    IoFailed,
};

pub const BuildMode = enum {
    built,
    prebuilt,

    pub fn label(self: BuildMode) []const u8 {
        return switch (self) {
            .built => "built",
            .prebuilt => "prebuilt",
        };
    }

    pub fn parse(raw: []const u8) ?BuildMode {
        if (std.mem.eql(u8, raw, "built")) return .built;
        if (std.mem.eql(u8, raw, "prebuilt")) return .prebuilt;
        return null;
    }
};

pub const Entry = struct {
    kind: manifest.DepKind,
    name: []u8,
    build_key: [64]u8,
    prepared_sha256: [64]u8,
    built_tree_sha256: [64]u8,
    /// `approval.inputsDigest` of the build, set by `resolution.recordBuildInputs`.
    build_inputs_sha256: ?[64]u8 = null,
    /// What the machine gave the build. Null: an older qpk wrote this entry.
    machine: ?approval.Machine = null,
    build_mode: BuildMode = .built,
    prebuilt_asset: ?[]u8 = null,
    prebuilt_sha256: ?[64]u8 = null,

    pub fn deinit(self: *Entry, a: Allocator) void {
        if (self.machine) |*m| m.deinit(a);
        a.free(self.name);
        if (self.prebuilt_asset) |pa| a.free(pa);
    }

    pub fn clone(self: *const Entry, a: Allocator) Allocator.Error!Entry {
        const name_dup = try a.dupe(u8, self.name);
        errdefer a.free(name_dup);
        const pa_dup = if (self.prebuilt_asset) |pa| try a.dupe(u8, pa) else null;
        errdefer if (pa_dup) |pa| a.free(pa);
        return .{
            .machine = if (self.machine) |*m| try m.clone(a) else null,
            .kind = self.kind,
            .name = name_dup,
            .build_key = self.build_key,
            .prepared_sha256 = self.prepared_sha256,
            .built_tree_sha256 = self.built_tree_sha256,
            .build_inputs_sha256 = self.build_inputs_sha256,
            .build_mode = self.build_mode,
            .prebuilt_asset = pa_dup,
            .prebuilt_sha256 = self.prebuilt_sha256,
        };
    }
};

const ROOT_KEYS = [_][]const u8{ "format", "packages" };
const ENTRY_KEYS = [_][]const u8{
    "build_key",
    "prepared_sha256",
    "built_tree_sha256",
    "build_inputs_sha256",
    "machine",
    "build_mode",
    "prebuilt_asset",
    "prebuilt_sha256",
};

fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

/// Every build leaves a receipt, so a missing one means that no build ran. This reads no files;
/// `fetcher.verifyLockedDigest` also checks them.
pub fn lacksBuild(entry: *const manifest.LockEntry, receipt_opt: ?*const Receipt) bool {
    const rec = receipt_opt orelse return entry.built;
    return entry.built and rec.find(entry.kind, entry.name) == null;
}

pub const Receipt = struct {
    allocator: Allocator,
    entries: std.ArrayListUnmanaged(Entry) = .empty,

    pub fn init(allocator: Allocator) Receipt {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Receipt) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
    }

    pub fn find(self: *const Receipt, kind: manifest.DepKind, name: []const u8) ?*const Entry {
        for (self.entries.items) |*e| {
            if (e.kind == kind and std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn remove(self: *Receipt, kind: manifest.DepKind, name: []const u8) void {
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            const e = &self.entries.items[i];
            if (e.kind == kind and std.mem.eql(u8, e.name, name)) {
                var removed = self.entries.orderedRemove(i);
                removed.deinit(self.allocator);
            }
        }
    }

    pub fn upsert(
        self: *Receipt,
        kind: manifest.DepKind,
        name: []const u8,
        build_key: [64]u8,
        prepared_sha256: [64]u8,
        built_tree_sha256: [64]u8,
        machine: ?*const approval.Machine,
    ) Allocator.Error!void {
        var own_machine = if (machine) |m| try m.clone(self.allocator) else null;
        errdefer if (own_machine) |*m| m.deinit(self.allocator);
        for (self.entries.items) |*e| {
            if (e.kind == kind and std.mem.eql(u8, e.name, name)) {
                if (e.machine) |*m| m.deinit(self.allocator);
                e.machine = own_machine;
                e.build_key = build_key;
                e.prepared_sha256 = prepared_sha256;
                e.built_tree_sha256 = built_tree_sha256;
                e.build_inputs_sha256 = null;
                e.build_mode = .built;
                if (e.prebuilt_asset) |old_pa| {
                    self.allocator.free(old_pa);
                    e.prebuilt_asset = null;
                }
                e.prebuilt_sha256 = null;
                return;
            }
        }
        const name_dup = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(name_dup);
        try self.entries.append(self.allocator, .{
            .kind = kind,
            .name = name_dup,
            .build_key = build_key,
            .prepared_sha256 = prepared_sha256,
            .built_tree_sha256 = built_tree_sha256,
            .machine = own_machine,
        });
    }

    pub fn upsertPrebuilt(
        self: *Receipt,
        kind: manifest.DepKind,
        name: []const u8,
        build_key: [64]u8,
        prepared_sha256: [64]u8,
        built_tree_sha256: [64]u8,
        prebuilt_asset: []const u8,
        prebuilt_sha256: [64]u8,
    ) Allocator.Error!void {
        const asset_dup = try self.allocator.dupe(u8, prebuilt_asset);
        errdefer self.allocator.free(asset_dup);
        for (self.entries.items) |*e| {
            if (e.kind == kind and std.mem.eql(u8, e.name, name)) {
                e.build_key = build_key;
                e.prepared_sha256 = prepared_sha256;
                e.built_tree_sha256 = built_tree_sha256;
                e.build_inputs_sha256 = null;
                if (e.machine) |*m| m.deinit(self.allocator);
                e.machine = null;
                e.build_mode = .prebuilt;
                if (e.prebuilt_asset) |old_pa| self.allocator.free(old_pa);
                e.prebuilt_asset = asset_dup;
                e.prebuilt_sha256 = prebuilt_sha256;
                return;
            }
        }
        const name_dup = try self.allocator.dupe(u8, name);
        errdefer self.allocator.free(name_dup);
        try self.entries.append(self.allocator, .{
            .kind = kind,
            .name = name_dup,
            .build_key = build_key,
            .prepared_sha256 = prepared_sha256,
            .built_tree_sha256 = built_tree_sha256,
            .build_mode = .prebuilt,
            .prebuilt_asset = asset_dup,
            .prebuilt_sha256 = prebuilt_sha256,
        });
    }

    pub fn parse(allocator: Allocator, text: []const u8) Error!Receipt {
        var doc = qsyaml.parse(allocator, text, .{ .max_bytes = RECEIPT_MAX_BYTES }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidReceipt,
        };
        defer doc.deinit();

        const root_map = doc.asMap(null) catch return error.InvalidReceipt;
        root_map.expectOnly(&ROOT_KEYS, null) catch return error.InvalidReceipt;
        const fmt_ver = root_map.getInt(i64, "format", null) catch return error.InvalidReceipt;
        if (fmt_ver != RECEIPT_FORMAT) return error.InvalidReceipt;

        const pkgs = root_map.getMap("packages", null) catch return error.InvalidReceipt;
        var out = Receipt.init(allocator);
        errdefer out.deinit();

        var it = pkgs.entries.iterator();
        while (it.next()) |kv| {
            const key = kv.key_ptr.*;
            const slash = std.mem.indexOfScalar(u8, key, '/') orelse return error.InvalidReceipt;
            const kind_s = key[0..slash];
            const name_s = key[slash + 1 ..];
            if (std.mem.indexOfScalar(u8, name_s, '/') != null) return error.InvalidReceipt;
            const kind = manifest.DepKind.fromString(kind_s) orelse return error.InvalidReceipt;
            if (!manifest.isSafeName(name_s)) return error.InvalidReceipt;

            const tbl = kv.value_ptr.asMap(key, null) catch return error.InvalidReceipt;
            tbl.expectOnly(&ENTRY_KEYS, null) catch return error.InvalidReceipt;
            const bk = tbl.getString("build_key", null) catch return error.InvalidReceipt;
            const prep = tbl.getString("prepared_sha256", null) catch return error.InvalidReceipt;
            const built = tbl.getString("built_tree_sha256", null) catch return error.InvalidReceipt;
            if (!isLowerHex64(bk) or !isLowerHex64(prep) or !isLowerHex64(built)) {
                return error.InvalidReceipt;
            }
            const inputs = tbl.getOptionalString("build_inputs_sha256", null) catch return error.InvalidReceipt;
            if (inputs) |s| if (!isLowerHex64(s)) return error.InvalidReceipt;
            const bm_raw = tbl.getOptionalString("build_mode", null) catch return error.InvalidReceipt;
            const build_mode: BuildMode = if (bm_raw) |s| (BuildMode.parse(s) orelse return error.InvalidReceipt) else .built;
            const pa_raw = tbl.getOptionalString("prebuilt_asset", null) catch return error.InvalidReceipt;
            const ps_raw = tbl.getOptionalString("prebuilt_sha256", null) catch return error.InvalidReceipt;
            var pa_dup: ?[]u8 = null;
            errdefer if (pa_dup) |s| allocator.free(s);
            var ps_arr: ?[64]u8 = null;
            switch (build_mode) {
                .built => {
                    if (pa_raw != null or ps_raw != null) return error.InvalidReceipt;
                },
                .prebuilt => {
                    if (inputs != null or tbl.get("machine") != null) return error.InvalidReceipt;
                    const pa = pa_raw orelse return error.InvalidReceipt;
                    const ps = ps_raw orelse return error.InvalidReceipt;
                    if (!manifest.isSafeName(pa) or !isLowerHex64(ps)) return error.InvalidReceipt;
                    pa_dup = try allocator.dupe(u8, pa);
                    ps_arr = ps[0..64].*;
                },
            }
            if (out.find(kind, name_s) != null) return error.InvalidReceipt;
            var machine: ?approval.Machine = null;
            errdefer if (machine) |*m| m.deinit(allocator);
            if (tbl.getOptionalMap("machine", null) catch return error.InvalidReceipt) |recorded| {
                machine = .{};
                var values = recorded.entries.iterator();
                while (values.next()) |v| {
                    const text_v = v.value_ptr.asString(v.key_ptr.*, null) catch return error.InvalidReceipt;
                    try machine.?.putFmt(allocator, v.key_ptr.*, "{s}", .{text_v});
                }
            }
            const name_dup = try allocator.dupe(u8, name_s);
            errdefer allocator.free(name_dup);
            try out.entries.append(allocator, .{
                .kind = kind,
                .name = name_dup,
                .build_key = bk[0..64].*,
                .prepared_sha256 = prep[0..64].*,
                .built_tree_sha256 = built[0..64].*,
                .build_inputs_sha256 = if (inputs) |s| s[0..64].* else null,
                .machine = machine,
                .build_mode = build_mode,
                .prebuilt_asset = pa_dup,
                .prebuilt_sha256 = ps_arr,
            });
        }
        return out;
    }

    pub fn serialize(self: *const Receipt, allocator: Allocator) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("# Machine-local Quickpack generation receipt. Do not edit manually.\nformat: 1\n");
        if (self.entries.items.len == 0) {
            try w.writeAll("packages: {}\n");
            return aw.toOwnedSlice();
        }

        const order = try allocator.alloc(usize, self.entries.items.len);
        defer allocator.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, self.entries.items, struct {
            fn less(items: []const Entry, a: usize, b: usize) bool {
                const c = std.mem.order(u8, items[a].kind.sectionPrefix(), items[b].kind.sectionPrefix());
                if (c != .eq) return c == .lt;
                return std.mem.lessThan(u8, items[a].name, items[b].name);
            }
        }.less);

        try w.writeAll("packages:\n");
        for (order) |idx| {
            const e = &self.entries.items[idx];
            const key = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ e.kind.sectionPrefix(), e.name });
            defer allocator.free(key);
            try w.writeAll("  ");
            try qsyaml.writeScalar(w, key);
            try w.print(
                ":\n    build_key: \"{s}\"\n    prepared_sha256: \"{s}\"\n    built_tree_sha256: \"{s}\"\n",
                .{ &e.build_key, &e.prepared_sha256, &e.built_tree_sha256 },
            );
            if (e.build_inputs_sha256) |s| try w.print("    build_inputs_sha256: \"{s}\"\n", .{&s});
            if (e.machine) |*m| {
                try w.writeAll(if (m.values.count() == 0) "    machine: {}\n" else "    machine:\n");
                for (m.values.keys(), m.values.values()) |name, value| {
                    try w.writeAll("      ");
                    try qsyaml.writeScalar(w, name);
                    try w.writeAll(": ");
                    try qsyaml.writeScalar(w, value);
                    try w.writeByte('\n');
                }
            }
            if (e.build_mode == .prebuilt) {
                try w.writeAll("    build_mode: prebuilt\n");
                if (e.prebuilt_asset) |pa| {
                    try w.writeAll("    prebuilt_asset: ");
                    try qsyaml.writeScalar(w, pa);
                    try w.writeByte('\n');
                }
                if (e.prebuilt_sha256) |ps| {
                    try w.print("    prebuilt_sha256: \"{s}\"\n", .{&ps});
                }
            }
        }
        return aw.toOwnedSlice();
    }

    /// Reads `.qpk-receipt` from an already-opened `.quickpack` store directory handle
    /// without following symlinks. Returns an empty receipt when absent.
    pub fn readOptionalFromStoreFd(allocator: Allocator, store_fd: fsopen.Fd) Error!Receipt {
        const bytes_opt = fsopen.readOptional(allocator, store_fd, RECEIPT_FILE, .{
            .source = .project,
            .max_bytes = RECEIPT_MAX_BYTES,
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            fsopen.Error.IsSymlink, fsopen.Error.PathEscape, fsopen.Error.NotRegular, fsopen.Error.Changed => return error.PathEscape,
            fsopen.Error.TooLarge => return error.InvalidReceipt,
            else => return error.IoFailed,
        };
        const bytes = bytes_opt orelse return Receipt.init(allocator);
        defer allocator.free(bytes);
        return parse(allocator, bytes);
    }
};

test "receipt: round-trip serialize/parse and fail-closed validation" {
    const a = std.testing.allocator;
    var r = Receipt.init(a);
    defer r.deinit();
    const bk: [64]u8 = "1111111111111111111111111111111111111111111111111111111111111111".*;
    const prep: [64]u8 = "2222222222222222222222222222222222222222222222222222222222222222".*;
    const built: [64]u8 = "3333333333333333333333333333333333333333333333333333333333333333".*;
    var machine: approval.Machine = .{};
    defer machine.deinit(a);
    try machine.putFmt(a, "Xcode", "17A1 /X: y", .{});
    try machine.putFmt(a, "git url.https://host/.insteadOf", "abc", .{});
    try r.upsert(.kernel, "kdemo", bk, prep, built, &machine);
    try r.upsert(.backend, "quickmetal", bk, prep, built, null);
    try r.upsert(.lib, "plain", bk, prep, built, &.{});
    r.entries.items[0].build_inputs_sha256 = bk;

    const bytes = try r.serialize(a);
    defer a.free(bytes);

    var parsed = try Receipt.parse(a, bytes);
    defer parsed.deinit();
    try std.testing.expectEqual(@as(usize, 3), parsed.entries.items.len);
    const e = parsed.find(.kernel, "kdemo").?;
    try std.testing.expect(e.machine.?.changeSince(&machine) == null);
    // An entry of an older qpk has no machine part; a new entry has one, also if it is empty.
    try std.testing.expect(parsed.find(.backend, "quickmetal").?.machine == null);
    try std.testing.expectEqual(@as(usize, 0), parsed.find(.lib, "plain").?.machine.?.values.count());
    try std.testing.expectEqualStrings(&bk, &e.build_key);
    try std.testing.expectEqualStrings(&prep, &e.prepared_sha256);
    try std.testing.expectEqualStrings(&built, &e.built_tree_sha256);
    try std.testing.expectEqualStrings(&bk, &e.build_inputs_sha256.?);
    try std.testing.expect(parsed.find(.backend, "quickmetal").?.build_inputs_sha256 == null);

    // Malformed / unknown format / bad hex / traversal name refused.
    for ([_][]const u8{
        "format: 2\npackages: {}\n",
        "format: 1\nextra: 1\npackages: {}\n",
        "format: 1\npackages:\n  libs/bad:\n    build_key: \"short\"\n    prepared_sha256: \"" ++ prep ++ "\"\n    built_tree_sha256: \"" ++ built ++ "\"\n",
        "format: 1\npackages:\n  libs/../escape:\n    build_key: \"" ++ bk ++ "\"\n    prepared_sha256: \"" ++ prep ++ "\"\n    built_tree_sha256: \"" ++ built ++ "\"\n",
    }) |bad| {
        try std.testing.expectError(error.InvalidReceipt, Receipt.parse(a, bad));
    }
}

test "error-path: Entry.clone" {
    const qsgate = @import("qsgate");
    const bk: [64]u8 = "1111111111111111111111111111111111111111111111111111111111111111".*;
    const prep: [64]u8 = "2222222222222222222222222222222222222222222222222222222222222222".*;
    const built: [64]u8 = "3333333333333333333333333333333333333333333333333333333333333333".*;
    const sample: Entry = .{
        .kind = .lib,
        .name = @constCast("demo"),
        .build_key = bk,
        .prepared_sha256 = prep,
        .built_tree_sha256 = built,
    };
    const runs = try qsgate.run(struct {
        fn runClone(a: Allocator, e: *const Entry) !void {
            var machine: approval.Machine = .{};
            defer machine.deinit(a);
            try machine.putFmt(a, "Zig", "1", .{});
            var with_machine = e.*;
            with_machine.machine = machine;
            var c = try Entry.clone(&with_machine, a);
            c.deinit(a);
        }
    }.runClone, .{&sample});
    try std.testing.expect(runs >= 1);
}

test "error-path: Receipt.upsert" {
    const qsgate = @import("qsgate");
    const bk: [64]u8 = "1111111111111111111111111111111111111111111111111111111111111111".*;
    const prep: [64]u8 = "2222222222222222222222222222222222222222222222222222222222222222".*;
    const built: [64]u8 = "3333333333333333333333333333333333333333333333333333333333333333".*;
    const runs = try qsgate.run(struct {
        fn runUpsert(a: Allocator, b: [64]u8, p: [64]u8, bt: [64]u8) !void {
            var r = Receipt.init(a);
            defer r.deinit();
            var machine: approval.Machine = .{};
            defer machine.deinit(a);
            try machine.putFmt(a, "Zig", "1", .{});
            try Receipt.upsert(&r, .kernel, "kdemo", b, p, bt, &machine);
            try Receipt.upsert(&r, .kernel, "kdemo", b, p, bt, &machine);
            try Receipt.upsertPrebuilt(&r, .backend, "quickmetal", b, p, bt, "quickmetal-0.1.0-darwin-arm64-metal.tar.gz", p);
            try Receipt.upsertPrebuilt(&r, .backend, "quickmetal", b, p, bt, "quickmetal-0.1.0-darwin-arm64-metal.tar.gz", bt);
        }
    }.runUpsert, .{ bk, prep, built });
    try std.testing.expect(runs >= 1);
}

test "error-path: Receipt.upsertPrebuilt" {
    const qsgate = @import("qsgate");
    const bk: [64]u8 = "1111111111111111111111111111111111111111111111111111111111111111".*;
    const prep: [64]u8 = "2222222222222222222222222222222222222222222222222222222222222222".*;
    const built: [64]u8 = "3333333333333333333333333333333333333333333333333333333333333333".*;
    const runs = try qsgate.run(struct {
        fn runPre(a: Allocator, b: [64]u8, p: [64]u8, bt: [64]u8) !void {
            var r = Receipt.init(a);
            defer r.deinit();
            try Receipt.upsertPrebuilt(&r, .model, "qwen4", b, p, bt, "qwen4-0.1.0-darwin-arm64-metal-apple10.tar.gz", p);
            const txt = try r.serialize(a);
            defer a.free(txt);
            var parsed = try Receipt.parse(a, txt);
            defer parsed.deinit();
            const got = parsed.find(.model, "qwen4").?;
            try std.testing.expectEqual(BuildMode.prebuilt, got.build_mode);
            try std.testing.expectEqualStrings("qwen4-0.1.0-darwin-arm64-metal-apple10.tar.gz", got.prebuilt_asset.?);
        }
    }.runPre, .{ bk, prep, built });
    try std.testing.expect(runs >= 1);
}

test "error-path: Receipt.parse" {
    const qsgate = @import("qsgate");
    const sample =
        \\format: 1
        \\packages:
        \\  kernels/kdemo:
        \\    build_key: "1111111111111111111111111111111111111111111111111111111111111111"
        \\    prepared_sha256: "2222222222222222222222222222222222222222222222222222222222222222"
        \\    built_tree_sha256: "3333333333333333333333333333333333333333333333333333333333333333"
        \\    machine:
        \\      Zig: "1"
        \\
    ;
    try std.testing.expectError(error.InvalidReceipt, Receipt.parse(std.testing.allocator, "format: 99\npackages: {}\n"));
    const runs = try qsgate.run(struct {
        fn runParse(a: Allocator, text: []const u8) !void {
            var r = try Receipt.parse(a, text);
            r.deinit();
        }
    }.runParse, .{sample});
    try std.testing.expect(runs >= 1);
}

test "error-path: Receipt.serialize" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const bk: [64]u8 = "1111111111111111111111111111111111111111111111111111111111111111".*;
    const prep: [64]u8 = "2222222222222222222222222222222222222222222222222222222222222222".*;
    const built: [64]u8 = "3333333333333333333333333333333333333333333333333333333333333333".*;
    var r = Receipt.init(a0);
    defer r.deinit();
    try r.upsert(.kernel, "kdemo", bk, prep, built, &.{});
    const runs = try qsgate.run(struct {
        fn runSer(a: Allocator, rec: *const Receipt) !void {
            const bytes = try Receipt.serialize(rec, a);
            a.free(bytes);
        }
    }.runSer, .{&r});
    try std.testing.expect(runs >= 1);
}

test "error-path: Receipt.readOptionalFromStoreFd" {
    const qsgate = @import("qsgate");
    const a0 = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a0);
    defer a0.free(tmp_abs);
    var dir = try fsopen.openDir(a0, fsopen.CWD, tmp_abs, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    const sample =
        \\format: 1
        \\packages:
        \\  libs/demo:
        \\    build_key: "1111111111111111111111111111111111111111111111111111111111111111"
        \\    prepared_sha256: "2222222222222222222222222222222222222222222222222222222222222222"
        \\    built_tree_sha256: "3333333333333333333333333333333333333333333333333333333333333333"
        \\
    ;
    try fsopen.replaceFile(a0, dir.fd, RECEIPT_FILE, sample, .{ .source = .project, .max_bytes = 0 });
    const runs = try qsgate.run(struct {
        fn runRead(a: Allocator, fd: fsopen.Fd) !void {
            var rec = try Receipt.readOptionalFromStoreFd(a, fd);
            rec.deinit();
        }
    }.runRead, .{dir.fd});
    try std.testing.expect(runs >= 1);
}
