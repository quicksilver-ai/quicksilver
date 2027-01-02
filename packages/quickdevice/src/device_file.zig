//! Writes device files for `quickdevice init` and `quickdevice declare` (#2362).
//!
//! The file of the user and the file of a project hold only what the user says. What the probe finds is
//! never saved there: it would get old, and one file is used for every GPU of the computer. Before a file
//! is replaced, the code of the probe applies the new text to every GPU. If a GPU refuses it, or if a
//! value would change that the user did not declare, the old file stays.

const std = @import("std");
const fsopen = @import("fsopen");
const prof = @import("profile.zig");
const yaml = @import("yaml.zig");
const probe = @import("probe.zig");

const Allocator = std.mem.Allocator;
const DeviceProfile = prof.DeviceProfile;
const ProfileOverlay = yaml.ProfileOverlay;
const Diagnostic = yaml.ProfileDiagnostic;

pub const USER_HEADER =
    \\# What quickdevice cannot find out about this computer. It detects everything else at every start.
    \\# `quickdevice declare` changes this file. You can also edit it, for example:
    \\#   name: my computer
    \\#   add_tags: [fast]
    \\#   remove_features: [bf16]
    \\# To save everything that was detected: quickdevice probe --no-overlay > <file>
    \\
;

const PROJECT_HEADER =
    \\# This project's changes to what quickdevice detects. They may only take something away, set `name`
    \\# or set `overrides`. Examples:
    \\#   remove_features: [bf16]
    \\#   remove_endpoints: [cpu]
    \\
;

/// Writes a device file to `path` that changes nothing yet and explains what it can hold.
pub fn init(allocator: Allocator, path: []const u8, host: *const probe.HostProbe, diag: *Diagnostic) !void {
    return writeOverlay(allocator, path, &.{ .schema_version = prof.CURRENT_SCHEMA_VERSION }, host, diag);
}

/// Adds `flags` to the user's device file at `path` and keeps what it holds already.
pub fn declare(
    allocator: Allocator,
    path: []const u8,
    flags: prof.DeclareFlags,
    host: *const probe.HostProbe,
    diag: *Diagnostic,
    bad_flag: *[]const u8,
) !void {
    try prof.checkDeclareFlags(flags, bad_flag);
    var ov: ProfileOverlay = (try probe.loadOverlayWithSource(allocator, path, .user, diag)) orelse .{};
    defer ov.deinit(allocator);
    ov.schema_version = prof.CURRENT_SCHEMA_VERSION;
    try addFlags(allocator, &ov, flags);
    return writeOverlay(allocator, path, &ov, host, diag);
}

/// True if `path` is the user's device file `user_path`, however it is written: relative, through a
/// link, or before the file or its folder exists. That file is for `declare`, never for `writeComplete`.
pub fn isUserFile(allocator: Allocator, path: []const u8, user_path: []const u8) fsopen.Error!bool {
    if (try sameFile(allocator, path, user_path)) return true;
    // `missing/../device.yaml` can be written too, but the system finds nothing under this name yet.
    const plain = try std.fs.path.resolve(allocator, &.{path});
    defer allocator.free(plain);
    return sameFile(allocator, plain, user_path);
}

fn sameFile(allocator: Allocator, x: []const u8, y: []const u8) fsopen.Error!bool {
    const a = try statOrNull(allocator, x);
    const b = try statOrNull(allocator, y);
    if (a != null and b != null) return a.?.dev == b.?.dev and a.?.ino == b.?.ino;
    if (a != null or b != null) return false;
    // Neither exists: they will be the same file if the names fit in the same folder. The case of the
    // letters does not count, because it does not on a Mac.
    if (!std.ascii.eqlIgnoreCase(std.fs.path.basename(x), std.fs.path.basename(y))) return false;
    return sameFile(allocator, std.fs.path.dirname(x) orelse ".", std.fs.path.dirname(y) orelse ".");
}

fn statOrNull(allocator: Allocator, path: []const u8) fsopen.Error!?fsopen.Stat {
    return fsopen.statFollow(allocator, fsopen.CWD, path) catch |err| switch (err) {
        fsopen.Error.NotFound, fsopen.Error.NotDir => null,
        else => return err,
    };
}

/// Writes `p` to `path` as a complete profile, which can describe another computer.
pub fn writeComplete(allocator: Allocator, path: []const u8, p: *const DeviceProfile, diag: *Diagnostic) !void {
    const text = try yaml.serializeYaml(allocator, p);
    defer allocator.free(text);
    try fsopen.replaceVerifiedFile(allocator, fsopen.CWD, path, text, .{
        .source = .output,
        .max_bytes = yaml.COMPLETE_PROFILE_MAX_BYTES,
    }, CompleteCheck{ .want = p, .diag = diag });
}

fn writeOverlay(allocator: Allocator, path: []const u8, ov: *const ProfileOverlay, host: *const probe.HostProbe, diag: *Diagnostic) !void {
    const project = probe.isProjectOverlayName(path);
    const text = try yaml.serializeOverlay(allocator, if (project) PROJECT_HEADER else USER_HEADER, ov);
    defer allocator.free(text);
    try fsopen.replaceVerifiedFile(allocator, fsopen.CWD, path, text, .{
        .source = .output,
        .max_bytes = yaml.OVERLAY_MAX_BYTES,
    }, HostCheck{ .want = ov, .origin = if (project) .project else .user, .host = host, .diag = diag });
}

// ── Flags of `declare` ──────────────────────────────────────────────────────

fn addFlags(allocator: Allocator, ov: *ProfileOverlay, flags: prof.DeclareFlags) !void {
    inline for (prof.DECLARE_SCALAR_FLAGS) |entry| {
        if (flags.getScalar(entry.field)) |val| {
            const slot = &@field(ov, @tagName(entry.field));
            if (prof.ScalarFieldType(entry.field) == []const u8) {
                try yaml.setOptionalStr(allocator, slot, val);
            } else {
                slot.* = val;
            }
        }
    }
    for (flags.endpoints) |e| try addItem(allocator, &ov.add_endpoints, &ov.remove_endpoints, e);
    for (flags.features) |f| try addItem(allocator, &ov.add_features, &ov.remove_features, f);
    for (flags.tags) |t| try addItem(allocator, &ov.add_tags, &ov.remove_tags, t);
    for (flags.overrides) |kv| {
        const eq = std.mem.indexOfScalar(u8, kv, '=').?; // checkDeclareFlags
        try setOverride(allocator, ov, kv[0..eq], kv[eq + 1 ..]);
    }
}

/// Puts `raw` into `add`, and takes it out of `remove`, which would win over `add`.
fn addItem(allocator: Allocator, add: *[]const []const u8, remove: *[]const []const u8, raw: []const u8) !void {
    const item = std.mem.trim(u8, raw, " \t\r\n");
    if (item.len == 0) return;
    if (holds(remove.*, item)) {
        var left: []const []const u8 = &.{};
        errdefer prof.freeStrList(allocator, left);
        for (remove.*) |have| {
            if (!std.ascii.eqlIgnoreCase(have, item)) try yaml.appendToListField(allocator, &left, have);
        }
        prof.freeStrList(allocator, remove.*);
        remove.* = left;
    }
    if (!holds(add.*, item)) try yaml.appendToListField(allocator, add, item);
}

fn setOverride(allocator: Allocator, ov: *ProfileOverlay, key: []const u8, value: []const u8) !void {
    for (ov.overrides, 0..) |kv, i| {
        if (!std.mem.eql(u8, kv.key, key)) continue;
        const copy = try prof.dupStr(allocator, value);
        prof.freeStr(allocator, kv.value);
        @constCast(ov.overrides)[i].value = copy; // `appendKvField` allocated the list.
        return;
    }
    try yaml.appendKvField(allocator, &ov.overrides, key, value);
}

fn holds(list: []const []const u8, item: []const u8) bool {
    for (list) |have| if (std.ascii.eqlIgnoreCase(have, item)) return true;
    return false;
}

// ── Checks before a file is replaced ────────────────────────────────────────

fn refuse(diag: *Diagnostic, key: []const u8, comptime fmt: []const u8, args: anytype) error{DeviceFileRefused} {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    w.print(fmt, args) catch {}; // A long name is cut off.
    diag.set(key, w.buffered());
    return error.DeviceFileRefused;
}

/// The new text is the only device file of this computer. Every GPU must take it, and nothing may
/// change that it does not name.
pub const HostCheck = struct {
    want: *const ProfileOverlay,
    origin: prof.Origin,
    host: *const probe.HostProbe,
    diag: *Diagnostic,

    pub fn verify(self: HostCheck, allocator: Allocator, text: []const u8) !void {
        var ov = try yaml.parseOverlayYamlWithMode(allocator, text, .overlay, self.diag);
        defer ov.deinit(allocator);
        if (otherKey(ProfileOverlay, self.want, &ov)) |key| return refuse(self.diag, key, "would be read back as another value", .{});

        const gpus = self.host.gpus;
        if (gpus.len == 0) return self.onDevice(allocator, &self.host.host_profile, &ov);
        for (gpus[1..]) |*g| {
            inline for (std.enums.values(prof.ScalarField)) |f| {
                // A lower memory limit is checked per GPU and can be right for different ones.
                if (comptime prof.isNarrowOnlyCapacityField(f)) continue;
                if (ov.getField(f) != null and !sameValue(f, gpus[0].profile.getField(f), g.profile.getField(f))) {
                    return refuse(self.diag, @tagName(f), "this computer has different GPUs ({s}, {s}), and this file is used for all of them", .{ gpus[0].profile.chip, g.profile.chip });
                }
            }
        }
        for (gpus) |*g| try self.onDevice(allocator, &g.profile, &ov);
    }

    fn onDevice(self: HostCheck, allocator: Allocator, probed: *const DeviceProfile, ov: *const ProfileOverlay) !void {
        var got = probe.withDeviceFile(allocator, probed, ov, self.origin) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.OverlayCapacityElevation, error.OverlayPageSizeMismatch => return self.refuseSize(probed, ov),
            else => return refuse(self.diag, "<document>", "the probe refuses it: {s}", .{@errorName(err)}),
        };
        defer got.deinit(allocator);
        try yaml.validateCompleteProfile(&got, self.diag);

        inline for (std.enums.values(prof.ScalarField)) |f| {
            const now = got.getField(f);
            if (ov.getField(f)) |want| {
                if (!sameValue(f, want, now)) return refuse(self.diag, @tagName(f), "would have no effect", .{});
            } else if (!sameValue(f, probed.getField(f), now)) {
                // What the probe itself derives from a declared name or device id, and no other field.
                const follows = switch (f) {
                    .name, .device_id, .chip, .memory_bandwidth_gbs => got.getOrigin(f) == .derived or got.getOrigin(f) == .catalog,
                    else => false,
                };
                if (!follows) return refuse(self.diag, @tagName(f), "would change, although it is not declared", .{});
            }
        }
        try self.onList("endpoints", probed.endpoints, got.endpoints, ov.endpoints, ov.add_endpoints, ov.remove_endpoints);
        try self.onList("features", probed.features, got.features, ov.features, ov.add_features, ov.remove_features);
        try self.onList("tags", probed.tags, got.tags, ov.tags, ov.add_tags, ov.remove_tags);
        for (ov.overrides) |kv| {
            if (!std.mem.eql(u8, got.getOverride(kv.key) orelse "", kv.value)) return refuse(self.diag, kv.key, "would have no effect", .{});
        }
    }

    fn onList(
        self: HostCheck,
        key: []const u8,
        before: []const []const u8,
        now: []const []const u8,
        replaced: []const []const u8,
        added: []const []const u8,
        removed: []const []const u8,
    ) error{DeviceFileRefused}!void {
        for ([_][]const []const u8{ replaced, added }) |declared| {
            for (declared) |item| {
                if (holds(removed, item) or holds(now, item)) continue;
                if (prof.isAttestedFeature(item)) return refuse(self.diag, key, "'{s}' can only come from the computer itself, not from a file", .{item});
                return refuse(self.diag, key, "'{s}' would have no effect", .{item});
            }
        }
        for (now) |item| {
            if (holds(removed, item) or !(holds(before, item) or holds(replaced, item) or holds(added, item))) {
                return refuse(self.diag, key, "'{s}' would be there, although it is not declared", .{item});
            }
        }
        if (replaced.len == 0) for (before) |item| {
            if (!holds(now, item) and !holds(removed, item)) return refuse(self.diag, key, "'{s}' would be gone, although it is not declared", .{item});
        };
    }

    fn refuseSize(self: HostCheck, probed: *const DeviceProfile, ov: *const ProfileOverlay) error{DeviceFileRefused} {
        inline for (std.enums.values(prof.ScalarField)) |f| {
            const narrow = comptime prof.isNarrowOnlyCapacityField(f);
            if (comptime !narrow and !prof.isNeverOverriddenCapacityField(f) and f != .vram_gb) continue;
            if (ov.getField(f)) |want| {
                const have = probed.getField(f);
                const fits = if (narrow) want <= have else want == have;
                if (!fits) return refuse(self.diag, @tagName(f), "{d} does not fit: {s} has {d}", .{ want, probed.chip, have });
            }
        }
        return refuse(self.diag, "<document>", "a memory size in it does not fit this computer", .{});
    }
};

pub const CompleteCheck = struct {
    want: *const DeviceProfile,
    diag: *Diagnostic,

    pub fn verify(self: CompleteCheck, allocator: Allocator, text: []const u8) !void {
        var back = try yaml.parseCompleteProfile(allocator, text, self.diag);
        defer back.deinit(allocator);
        if (otherKey(DeviceProfile, self.want, &back)) |key| return refuse(self.diag, key, "would be read back as another value", .{});
    }
};

/// The first key that `x` and `y` do not both have with the same value, for two overlays or two profiles.
pub fn otherKey(comptime T: type, x: *const T, y: *const T) ?[]const u8 {
    inline for (@typeInfo(T).@"struct".field_names) |name| {
        if (comptime isAboutOrigin(name)) continue;
        const a = @field(x, name);
        const b = @field(y, name);
        const same = switch (@TypeOf(a)) {
            []const u8 => std.mem.eql(u8, a, b),
            ?[]const u8 => if (a) |s| b != null and std.mem.eql(u8, s, b.?) else b == null,
            []const []const u8 => a.len == b.len and for (a, b) |s, t| {
                if (!std.mem.eql(u8, s, t)) break false;
            } else true,
            []const prof.KeyValue => a.len == b.len and for (a, b) |s, t| {
                if (!std.mem.eql(u8, s.key, t.key) or !std.mem.eql(u8, s.value, t.value)) break false;
            } else true,
            u32, u64, bool, prof.Vendor, prof.Arch, prof.Os => a == b,
            ?u32, ?u64, ?bool, ?prof.Vendor, ?prof.Arch, ?prof.Os => std.meta.eql(a, b),
            else => @compileError("otherKey: no comparison for the type of " ++ name),
        };
        if (!same) return name;
    }
    return null;
}

/// Fields that say where a value is from, or that its key was there (then its list is not empty).
fn isAboutOrigin(comptime name: []const u8) bool {
    for ([_][]const u8{ "_set", "_origins" }) |end| if (std.mem.endsWith(u8, name, end)) return true;
    for ([_][]const u8{ "provenance", "narrowed_by", "standalone", "source" }) |field| if (std.mem.eql(u8, name, field)) return true;
    return false;
}

fn sameValue(comptime f: prof.ScalarField, x: prof.ScalarFieldType(f), y: prof.ScalarFieldType(f)) bool {
    return if (prof.ScalarFieldType(f) == []const u8) std.mem.eql(u8, x, y) else x == y;
}

test "error-path: init, declare, isUserFile, sameFile, statOrNull, writeComplete, writeOverlay, addFlags, addItem, setOverride, HostCheck.verify, HostCheck.onDevice, CompleteCheck.verify" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var host: probe.HostProbe = .{};
    defer host.deinit(gpa);
    host.host_profile.source = .host;
    try host.host_profile.setField(gpa, .chip, "a card", .host);
    try host.host_profile.addFeature(gpa, "fp8");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/device.yaml", .{&tmp.sub_path});
    defer gpa.free(path);

    const runs = try qsgate.run(struct {
        fn check(a: Allocator, file: []const u8, h: *const probe.HostProbe) !void {
            var diag: Diagnostic = .{};
            var bad_flag: []const u8 = "";
            try init(a, file, h, &diag);
            try std.testing.expect(try isUserFile(a, file, file));
            try std.testing.expect(try sameFile(a, "missing/x", "./missing/x"));
            try std.testing.expectEqual(null, try statOrNull(a, "missing/x"));
            try declare(a, file, .{ .name = "card", .tags = &.{"lab"}, .overrides = &.{"TILE=64"} }, h, &diag, &bad_flag);

            var ov: ProfileOverlay = .{};
            defer ov.deinit(a);
            try addFlags(a, &ov, .{ .name = "card" });
            try yaml.appendToListField(a, &ov.remove_features, "fp8");
            try yaml.appendToListField(a, &ov.remove_features, "wave32");
            try addItem(a, &ov.add_features, &ov.remove_features, "FP8");
            try setOverride(a, &ov, "TILE", "32");
            try setOverride(a, &ov, "TILE", "64");
            try std.testing.expectEqual(@as(usize, 1), ov.remove_features.len);
            try std.testing.expectEqualStrings("64", ov.overrides[0].value);
            ov.schema_version = prof.CURRENT_SCHEMA_VERSION;
            try writeOverlay(a, file, &ov, h, &diag);
            const text = try yaml.serializeOverlay(a, "", &ov);
            defer a.free(text);
            const on_host: HostCheck = .{ .want = &ov, .origin = .user, .host = h, .diag = &diag };
            try HostCheck.verify(on_host, a, text);
            try HostCheck.onDevice(on_host, a, &h.host_profile, &ov);

            var p = try probe.withDeviceFile(a, &h.host_profile, &ov, .user);
            defer p.deinit(a);
            try writeComplete(a, file, &p, &diag);
            const complete = try yaml.serializeYaml(a, &p);
            defer a.free(complete);
            try CompleteCheck.verify(.{ .want = &p, .diag = &diag }, a, complete);
        }
    }.check, .{ path, &host });
    try std.testing.expect(runs >= 2);
}
