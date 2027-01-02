//! Tests of `device_file.zig`: what `quickdevice init` and `declare` write, read back by the code that
//! every program runs at its start (#2362). No GPU is needed: the computers are made up.

const std = @import("std");
const qd = @import("quickdevice");

const probe = qd.probe;
const device_file = qd.device_file;
const GIB: u64 = 1 << 30;

const Card = struct { device: u16, vram: u64, simds: []const u8 = "128" };

const r9700: Card = .{ .device = 0x7551, .vram = 32 * GIB };
const r9700_16gb: Card = .{ .device = 0x7551, .vram = 16 * GIB };
const rx9060: Card = .{ .device = 0x7590, .vram = 16 * GIB, .simds = "64" };
const rx9070xt: Card = .{ .device = 0x7550, .vram = 16 * GIB };
/// Two models have this PCI ID, and nothing else was measured that tells them apart.
const unnamed_card: Card = .{ .device = 0x7550, .vram = 16 * GIB, .simds = "" };

fn linuxHost(a: std.mem.Allocator, cards: []const Card) !qd.HostProbe {
    var list: [2]qd.LinuxDrmCard = undefined;
    for (cards, 0..) |c, i| {
        var buf: [128]u8 = undefined;
        const family = if (c.device == rx9060.device) "120000" else "120001";
        const kfd = try std.fmt.bufPrint(&buf, "gfx_target_version {s}\nsimd_per_cu 2\nsimd_count {s}\n", .{ family, c.simds });
        list[i] = .{
            .card_index = @intCast(i),
            .pci_slot = if (i == 0) "0000:03:00.0" else "0000:04:00.0",
            .pci_vendor = 0x1002,
            .pci_device = c.device,
            .vram_bytes = c.vram,
            .kfd = if (c.simds.len > 0) probe.parseKfdProperties(kfd) else null,
        };
    }
    return qd.buildLinuxHostProbeWithMem(a, .{ .cpu_cores = 16, .model_name = "a processor" }, "6.12", "", .x86_64, 64 * GIB, list[0..cards.len]);
}

fn macHost(a: std.mem.Allocator, memory: u64, os: []const u8) !qd.HostProbe {
    var obs: qd.QdObservation = .{
        .registry_id = 0x100000123,
        .memory_size_bytes = memory,
        .max_buffer_length = memory / 4 * 3,
        .recommended_working_set_size = memory / 8 * 7,
        .has_unified_memory = 1,
        .supports_apple10 = 1,
        .supports_metal3 = 1,
        .os_at_least_macos_15 = 1,
        .os_at_least_macos_26 = 1,
        .os_at_least_macos_26_2 = 1,
    };
    obs.setName("Apple M5 Max");
    obs.setArchName("applegpu_g17s");
    return probe.buildMacOsHostProbe(a, "Apple M5 Max", 16, memory, os, .arm64, &.{obs});
}

/// What a start of any of our programs makes of `probed`, with the device file in the folder `home`.
fn start(a: std.mem.Allocator, home: []const u8, probed: *const qd.DeviceProfile) !qd.DeviceProfile {
    var p = try probed.clone(a);
    errdefer p.deinit(a);
    try probe.applyOverlaysToProfile(a, &p, .{ .overlays = .{ .home = home, .env_file = null } }, null, null);
    return p;
}

fn expectSameDevice(want: *const qd.DeviceProfile, got: *const qd.DeviceProfile) !void {
    if (device_file.otherKey(qd.DeviceProfile, want, got)) |key| {
        std.debug.print("'{s}' changed\n", .{key});
        return error.TestExpectedEqual;
    }
}

/// The user's device file, below a home folder.
const user_file = ".quickdevice/device.yaml";

test "device file: init changes nothing on any GPU, and a full profile is refused where it would" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const Row = struct { cards: ?[]const Card, full_profile_fits: bool };
    for ([_]Row{
        .{ .cards = &.{ r9700, rx9060 }, .full_profile_fits = false },
        .{ .cards = &.{ r9700_16gb, rx9070xt }, .full_profile_fits = false },
        .{ .cards = &.{ rx9070xt, rx9070xt }, .full_profile_fits = true },
        .{ .cards = &.{rx9070xt}, .full_profile_fits = true },
        .{ .cards = &.{}, .full_profile_fits = true },
        .{ .cards = null, .full_profile_fits = true }, // a Mac
    }) |row| {
        var host = if (row.cards) |cards| try linuxHost(a, cards) else try macHost(a, 128 * GIB, "26.2");
        defer host.deinit(a);
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const home = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(home);
        const path = (try qd.userOverlayPath(a, home)).?;
        defer a.free(path);

        var diag: qd.ProfileDiagnostic = .{};
        try device_file.init(a, path, &host, &diag);
        for (host.gpus) |*g| {
            var after = try start(a, home, &g.profile);
            defer after.deinit(a);
            try expectSameDevice(&g.profile, &after);
        }

        // Before #2362, `init` wrote this text.
        const full = try qd.serializeYaml(a, &host.host_profile);
        defer a.free(full);
        var ov = try qd.parseOverlayYaml(a, full);
        defer ov.deinit(a);
        const check: device_file.HostCheck = .{ .want = &ov, .origin = .user, .host = &host, .diag = &diag };
        if (row.full_profile_fits) try check.verify(a, full) else try std.testing.expectError(error.DeviceFileRefused, check.verify(a, full));
    }
}

test "device file: what init wrote still fits after a change of the memory and the system" {
    const a = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(home);
    const path = (try qd.userOverlayPath(a, home)).?;
    defer a.free(path);

    var before = try macHost(a, 128 * GIB, "26.2");
    defer before.deinit(a);
    var diag: qd.ProfileDiagnostic = .{};
    try device_file.init(a, path, &before, &diag);

    var later = try macHost(a, 64 * GIB, "26.3");
    defer later.deinit(a);
    var p = try start(a, home, &later.gpus[0].profile);
    defer p.deinit(a);
    try expectSameDevice(&later.gpus[0].profile, &p);
}

test "device file: declare writes what every GPU takes, and refuses the rest without a change" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var mac = try macHost(a, 128 * GIB, "26.2");
    defer mac.deinit(a);
    var different = try linuxHost(a, &.{ r9700, rx9060 });
    defer different.deinit(a);
    var equal = try linuxHost(a, &.{ rx9070xt, rx9070xt });
    defer equal.deinit(a);

    const Row = struct { host: *const qd.HostProbe, flags: qd.DeclareFlags, refused: ?[]const u8 = null, has: []const u8 = "" };
    for ([_]Row{
        .{ .host = &mac, .flags = .{ .vram_gb = 64 }, .refused = "vram_gb" },
        .{ .host = &mac, .flags = .{ .vram_gb = 128 }, .has = "vram_gb: 128\n" },
        .{ .host = &mac, .flags = .{ .features = &.{"metal4"} }, .has = "add_features:\n  - metal4\n" },
        .{ .host = &mac, .flags = .{ .name = "my computer" }, .has = "name: my computer\n" },
        .{ .host = &mac, .flags = .{ .endpoints = &.{"default"} }, .refused = "endpoints" },
        .{ .host = &equal, .flags = .{ .features = &.{"metal4"} }, .refused = "features" },
        .{ .host = &equal, .flags = .{ .name = "card" }, .has = "name: card\n" },
        .{ .host = &different, .flags = .{ .name = "card" }, .refused = "name" },
        .{ .host = &different, .flags = .{ .chip = "card" }, .refused = "chip" },
        .{ .host = &different, .flags = .{ .device_id = "amd-r9700-rdna4" }, .refused = "device_id" },
        .{ .host = &different, .flags = .{ .vram_gb = 32 }, .refused = "vram_gb" },
        .{ .host = &different, .flags = .{ .tags = &.{"lab"}, .features = &.{"fp8"}, .endpoints = &.{"vulkan"}, .overrides = &.{"TILE=32"} }, .has = "add_tags:\n  - lab\noverrides:\n  TILE: " },
    }) |row| {
        for ([_]?[]const u8{ null, "# mine\nremove_features: [wave32]\n" }) |old| {
            var tmp = std.testing.tmpDir(.{});
            defer tmp.cleanup();
            const home = try tmp.dir.realPathFileAlloc(io, ".", a);
            defer a.free(home);
            const path = (try qd.userOverlayPath(a, home)).?;
            defer a.free(path);
            try tmp.dir.createDirPath(io, ".quickdevice");
            if (old) |text| try tmp.dir.writeFile(io, .{ .sub_path = user_file, .data = text });

            var diag: qd.ProfileDiagnostic = .{};
            var bad_flag: []const u8 = "";
            const result = device_file.declare(a, path, row.flags, row.host, &diag, &bad_flag);
            if (row.refused) |key| {
                if (result) |_| return error.TestUnexpectedResult else |_| {}
                try std.testing.expectEqualStrings(key, diag.key());
                try std.testing.expect(diag.reason().len > 0);
                if (old) |text| {
                    const now = try tmp.dir.readFileAlloc(io, user_file, a, .limited(1 << 20));
                    defer a.free(now);
                    try std.testing.expectEqualStrings(text, now);
                } else try std.testing.expectError(error.FileNotFound, tmp.dir.access(io, user_file, .{}));
                continue;
            }
            try result;
            const now = try tmp.dir.readFileAlloc(io, user_file, a, .limited(1 << 20));
            defer a.free(now);
            try std.testing.expect(std.mem.indexOf(u8, now, row.has) != null);
            try std.testing.expectEqual(old != null, std.mem.indexOf(u8, now, "remove_features:\n  - wave32\n") != null);
            // What the computer reports itself is not in the file.
            try std.testing.expect(std.mem.indexOf(u8, now, "total_memory_bytes") == null);
            for (row.host.gpus) |*g| {
                var p = try start(a, home, &g.profile);
                defer p.deinit(a);
                for (row.flags.tags) |t| try std.testing.expect(p.hasTag(t));
                for (row.flags.features) |f| try std.testing.expect(p.hasFeature(f));
                for (row.flags.endpoints) |e| try std.testing.expect(p.hasEndpoint(e));
                if (row.flags.name) |n| try std.testing.expectEqualStrings(n, p.name);
                try std.testing.expectEqual(g.profile.total_memory_bytes, p.total_memory_bytes);
            }
        }
    }
}

test "device file: a later declare wins over an earlier one and over a removal" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var host = try linuxHost(a, &.{rx9070xt});
    defer host.deinit(a);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/device.yaml", .{&tmp.sub_path});
    defer a.free(path);
    try tmp.dir.writeFile(io, .{
        .sub_path = "device.yaml",
        .data = "remove_features: [WAVE32, fp8]\nadd_tags: [lab]\noverrides: {TILE: 32, KEEP: kept}\nname: old\n",
    });

    var diag: qd.ProfileDiagnostic = .{};
    var bad_flag: []const u8 = "";
    const again: qd.DeclareFlags = .{ .features = &.{"wave32"}, .tags = &.{"lab"}, .overrides = &.{"TILE=big"}, .name = "new" };
    for (0..2) |_| {
        try device_file.declare(a, path, again, &host, &diag, &bad_flag);
        const now = try tmp.dir.readFileAlloc(io, "device.yaml", a, .limited(1 << 20));
        defer a.free(now);
        var ov = try qd.parseOverlayYaml(a, now);
        defer ov.deinit(a);
        try std.testing.expect(std.mem.startsWith(u8, now, device_file.USER_HEADER));
        try std.testing.expectEqual(null, device_file.otherKey(qd.ProfileOverlay, &.{
            .schema_version = 1,
            .name = "new",
            .add_features = &.{"wave32"},
            .remove_features = &.{"fp8"},
            .add_tags = &.{"lab"},
            .overrides = &.{ .{ .key = "TILE", .value = "big" }, .{ .key = "KEEP", .value = "kept" } },
        }, &ov));
    }
    try std.testing.expectError(error.UnsetFlagValue, device_file.declare(a, path, .{ .gpu_cores = 0 }, &host, &diag, &bad_flag));
    try std.testing.expectEqualStrings("--gpu-cores", bad_flag);
    const before = try tmp.dir.readFileAlloc(io, "device.yaml", a, .limited(1 << 20));
    defer a.free(before);
    for ([_][]const u8{ " =1", "bad-key=1" }) |raw| {
        try std.testing.expectError(error.InvalidOverrideKey, device_file.declare(a, path, .{ .overrides = &.{raw} }, &host, &diag, &bad_flag));
        try std.testing.expectEqualStrings(raw[0..std.mem.indexOfScalar(u8, raw, '=').?], bad_flag);
    }
    const after = try tmp.dir.readFileAlloc(io, "device.yaml", a, .limited(1 << 20));
    defer a.free(after);
    try std.testing.expectEqualStrings(before, after);
}

test "device file: a device id names a card that the probe cannot name, and changes no memory size" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const Row = struct { card: Card = unnamed_card, id: []const u8, chip: []const u8, name: []const u8, bandwidth: u32 };
    for ([_]Row{
        .{ .id = "amd-rx-9070-xt-rdna4", .chip = "AMD Radeon RX 9070 XT", .name = "amd-rx-9070-xt-rdna4", .bandwidth = 640 },
        // Its catalog entry has another memory size. The detected one stays.
        .{ .id = "amd-r9700-rdna4", .chip = "AMD Radeon AI PRO R9700", .name = "amd-r9700-rdna4", .bandwidth = 640 },
        // Another chip family, and an id that is not in the catalog: only the id changes.
        .{ .id = "amd-rx-9060-xt-rdna4", .chip = "AMD gfx1201 GPU", .name = "amd-gfx1201-gpu", .bandwidth = 0 },
        .{ .id = "my-card", .chip = "AMD gfx1201 GPU", .name = "amd-gfx1201-gpu", .bandwidth = 0 },
        // A card that has a name keeps it.
        .{ .card = rx9070xt, .id = "amd-r9700-rdna4", .chip = "AMD Radeon RX 9070 XT", .name = "amd-rx-9070-xt-rdna4", .bandwidth = 640 },
    }) |row| {
        var host = try linuxHost(a, &.{row.card});
        defer host.deinit(a);
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const home = try tmp.dir.realPathFileAlloc(io, ".", a);
        defer a.free(home);
        const path = (try qd.userOverlayPath(a, home)).?;
        defer a.free(path);

        var diag: qd.ProfileDiagnostic = .{};
        var bad_flag: []const u8 = "";
        try device_file.declare(a, path, .{ .device_id = row.id }, &host, &diag, &bad_flag);
        var p = try start(a, home, &host.gpus[0].profile);
        defer p.deinit(a);
        try std.testing.expectEqualStrings(row.id, p.device_id);
        try std.testing.expectEqualStrings(row.chip, p.chip);
        try std.testing.expectEqualStrings(row.name, p.name);
        try std.testing.expectEqual(row.bandwidth, p.memory_bandwidth_gbs);
        try std.testing.expectEqual(16 * GIB, p.total_memory_bytes);
        try std.testing.expectEqual(@as(u32, 16), p.vram_gb);
    }
}

test "device file: the user's file is known under every path, before and after it exists" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const home = try std.fmt.allocPrint(a, "{s}/home", .{root});
    defer a.free(home);
    const user_path = (try qd.userOverlayPath(a, home)).?;
    defer a.free(user_path);
    try tmp.dir.createDirPath(io, "home");
    try tmp.dir.symLink(io, "home", "link", .{ .is_directory = true });

    // No folder, then the folder, then the file.
    for (0..3) |step| {
        if (step == 1) try tmp.dir.createDirPath(io, "home/.quickdevice");
        if (step == 2) try tmp.dir.writeFile(io, .{ .sub_path = "home/.quickdevice/device.yaml", .data = "schema_version: 1\n" });
        for ([_]struct { []const u8, bool }{
            .{ "home/.quickdevice/device.yaml", true },
            .{ "home//.quickdevice/./device.yaml", true },
            .{ "home/nope/../.quickdevice/device.yaml", true },
            .{ "link/.quickdevice/device.yaml", true },
            .{ "home/.quickdevice/other.yaml", false },
            .{ "home/device.yaml", false },
            .{ "other/.quickdevice/device.yaml", false },
        }) |row| {
            const absolute = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, row[0] });
            defer a.free(absolute);
            const relative = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, row[0] });
            defer a.free(relative);
            for ([_][]const u8{ absolute, relative }) |path| {
                errdefer std.debug.print("step {d}: {s}\n", .{ step, path });
                try std.testing.expectEqual(row[1], try device_file.isUserFile(a, path, user_path));
            }
        }
    }
}

test "device file: a complete profile is read back before it replaces a file" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/other.yaml", .{&tmp.sub_path});
    defer a.free(path);

    var diag: qd.ProfileDiagnostic = .{};
    var p = try qd.catalogEntryToProfile(a, qd.findCatalogEntryById("amd-r9700-rdna4").?);
    defer p.deinit(a);
    try qd.applyDeclareFlags(&p, a, .{}, null); // as `declare --file` does before it writes
    try device_file.writeComplete(a, path, &p, &diag);
    var back = try qd.readCompleteProfileFile(a, path, &diag);
    defer back.deinit(a);
    try expectSameDevice(&p, &back);

    const old = try tmp.dir.readFileAlloc(io, "other.yaml", a, .limited(1 << 20));
    defer a.free(old);
    try p.setField(a, .chip, "other", .declared);
    const check: device_file.CompleteCheck = .{ .want = &p, .diag = &diag };
    try std.testing.expectError(error.DeviceFileRefused, check.verify(a, old));
    try std.testing.expectEqualStrings("chip", diag.key());
    try p.addEndpoint(a, "default");
    try std.testing.expectError(error.InvalidValue, device_file.writeComplete(a, path, &p, &diag));
    const now = try tmp.dir.readFileAlloc(io, "other.yaml", a, .limited(1 << 20));
    defer a.free(now);
    try std.testing.expectEqualStrings(old, now);
}
