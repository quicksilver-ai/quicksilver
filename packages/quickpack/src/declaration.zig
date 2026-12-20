//! Single owner for the user's target/recipe declaration across process boundaries (#695).
//!
//! Responsibilities:
//! 1. Define every target input and runner output environment variable name ONCE (`RESERVED_KEYS`).
//! 2. Classify CLI flags + inherited environment variables into a lossless `Declaration`
//!    (`endpoint`, `device` as `.none | .id | .file`, and deduped lexically-absolute `recipes`).
//! 3. Export a `Declaration` into a child environment (`exportTo`) after clearing all five
//!    target/device variables so stale inherited values never survive.
//! 4. Own `QPK_OUTPUT_KEYS`: record non-target runner outputs and strip them in a nested
//!    `qpk run` right after cloning the environment (beside `#688`'s unconditional
//!    `QPK_SETTING_NAX` strip).

const std = @import("std");
const fsopen = @import("fsopen");
const qsenv = @import("qsenv");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;

// ── Environment Variable Names (owned by `qsenv.TABLE`) ──────────────────────

pub const ENDPOINT_VAR: [:0]const u8 = qsenv.name(.endpoint);
pub const DEVICE_VAR: [:0]const u8 = qsenv.name(.qpk_device);
pub const DEVICE_FILE_VAR: [:0]const u8 = qsenv.name(.qpk_device_file);
pub const RECIPES_VAR: [:0]const u8 = qsenv.name(.qpk_recipes);
pub const DEVICE_ID_VAR: [:0]const u8 = qsenv.name(.qpk_device_id);

pub const OUTPUT_ENDPOINT_VAR: [:0]const u8 = qsenv.name(.qpk_endpoint);
pub const QUICKPACK_ROOT_VAR: [:0]const u8 = qsenv.name(.quickpack_root);
pub const QUICKPACK_HOME_VAR: [:0]const u8 = qsenv.name(.quickpack_home);
pub const QUICKSILVER_HOME_VAR: [:0]const u8 = qsenv.name(.quicksilver_home);
pub const QUICKSILVER_BACKEND_PATH_VAR: [:0]const u8 = qsenv.name(.backend_path);
pub const OUTPUT_KEYS_VAR: [:0]const u8 = qsenv.name(.qpk_output_keys);
pub const HF_TOKEN_VAR: [:0]const u8 = qsenv.name(.hf_token);

/// The five boundary declaration/device variables cleared before `Declaration.exportTo`.
pub const TARGET_VARS = [_][:0]const u8{
    ENDPOINT_VAR,
    DEVICE_VAR,
    DEVICE_FILE_VAR,
    RECIPES_VAR,
    DEVICE_ID_VAR,
};

/// Single reserved-key set refused in recipe `env:`, profile `overrides:` (with the
/// single exception of `QUICKSILVER_ENDPOINT`, which stays a profile preference and is
/// never exported), and adapter `env:`.
///
/// `QPK_SETTING_*` is intentionally NOT reserved (#688 accepts `env.QPK_SETTING_NAX`).
/// `PATH` is intentionally NOT reserved (toolchain recipes prepend to it).
pub const RESERVED_KEYS = [_][:0]const u8{
    ENDPOINT_VAR,
    DEVICE_VAR,
    DEVICE_FILE_VAR,
    RECIPES_VAR,
    DEVICE_ID_VAR,
    OUTPUT_ENDPOINT_VAR,
    QUICKPACK_ROOT_VAR,
    QUICKPACK_HOME_VAR,
    QUICKSILVER_HOME_VAR,
    QUICKSILVER_BACKEND_PATH_VAR,
    OUTPUT_KEYS_VAR,
};

pub fn isEndpointVar(key: []const u8) bool {
    return std.mem.eql(u8, key, ENDPOINT_VAR);
}

pub fn isReservedKey(key: []const u8) bool {
    for (RESERVED_KEYS) |reserved| {
        if (std.mem.eql(u8, key, reserved)) return true;
    }
    return false;
}

pub fn checkNotReservedKey(
    key: []const u8,
    kind_label: []const u8,
    source_path_opt: ?[]const u8,
) error{ReservedOutputKey}!void {
    if (!isReservedKey(key)) return;
    std.debug.print("qpk: reserved key '{s}' cannot be set in {s} '{s}' (owned by qpk)\n", .{
        key,
        kind_label,
        source_path_opt orelse "<inline>",
    });
    return error.ReservedOutputKey;
}

// ── Declaration Model ────────────────────────────────────────────────────────

pub const Device = union(enum) {
    none,
    id: []u8,
    file: []u8,

    pub fn deinit(self: *Device, allocator: Allocator) void {
        switch (self.*) {
            .none => {},
            .id => |s| allocator.free(s),
            .file => |s| allocator.free(s),
        }
        self.* = .none;
    }

    pub fn eql(a: Device, b: Device) bool {
        return switch (a) {
            .none => b == .none,
            .id => |sa| switch (b) {
                .id => |sb| std.mem.eql(u8, sa, sb),
                else => false,
            },
            .file => |sa| switch (b) {
                .file => |sb| std.mem.eql(u8, sa, sb),
                else => false,
            },
        };
    }
};

pub const Flags = struct {
    endpoint: ?[]const u8 = null,
    device: ?[]const u8 = null,
    recipes: []const []const u8 = &.{},
};

pub const Declaration = struct {
    /// Explicit endpoint declared by `--endpoint` or `QUICKSILVER_ENDPOINT`, normalized
    /// to lowercase. `null` when no explicit endpoint was declared (never stores the host default).
    endpoint: ?[]u8 = null,
    /// Declared device: `.none`, bare `.id`, or lexically-absolute `.file`.
    device: Device = .none,
    /// Deduped, lexically-absolute recipe paths in env-then-flags order (first occurrence kept).
    recipes: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *Declaration, allocator: Allocator) void {
        if (self.endpoint) |ep| allocator.free(ep);
        self.device.deinit(allocator);
        for (self.recipes.items) |r| allocator.free(r);
        self.recipes.deinit(allocator);
        self.* = .{};
    }

    /// Returns true iff the user declared any endpoint, device, or recipe (via flags or env).
    pub fn hasAny(self: *const Declaration) bool {
        return self.endpoint != null or self.device != .none or self.recipes.items.len > 0;
    }

    /// Returns the declared endpoint or the build host default (`metal` on macOS, `cpu` elsewhere).
    pub fn activeEndpoint(self: *const Declaration) []const u8 {
        return self.endpoint orelse manifest.defaultHostEndpoint();
    }

    pub fn eql(self: *const Declaration, other: *const Declaration) bool {
        const ep_eq = if (self.endpoint) |a|
            (if (other.endpoint) |b| std.mem.eql(u8, a, b) else false)
        else
            other.endpoint == null;
        if (!ep_eq) return false;
        if (!self.device.eql(other.device)) return false;
        if (self.recipes.items.len != other.recipes.items.len) return false;
        for (self.recipes.items, other.recipes.items) |a, b| {
            if (!std.mem.eql(u8, a, b)) return false;
        }
        return true;
    }

    /// Clears all five `TARGET_VARS` from `env_map` and writes this `Declaration` losslessly
    /// for a child script or hook process.
    ///
    /// - `QUICKSILVER_ENDPOINT` is written only when an explicit endpoint was declared.
    /// - `QPK_DEVICE` carries an `.id` declaration (never a file's id).
    /// - `QPK_DEVICE_FILE` carries a `.file` declaration's lexically-absolute path.
    /// - `QPK_DEVICE_ID` carries `resolved_device_id` when a device was declared (output for scripts).
    /// - `QPK_RECIPES` carries the deduped recipe list joined by `:`.
    pub fn exportTo(
        self: *const Declaration,
        allocator: Allocator,
        env_map: *std.process.Environ.Map,
        resolved_device_id: ?[]const u8,
    ) Allocator.Error!void {
        for (TARGET_VARS) |key| {
            _ = env_map.swapRemove(key);
        }

        if (self.endpoint) |ep| {
            try env_map.put(ENDPOINT_VAR, ep);
        }

        switch (self.device) {
            .none => {},
            .id => |id| {
                if (id.len > 0) {
                    try env_map.put(DEVICE_VAR, id);
                    const out_id = if (resolved_device_id) |rid|
                        (if (rid.len > 0) rid else id)
                    else
                        id;
                    try env_map.put(DEVICE_ID_VAR, out_id);
                }
            },
            .file => |path| {
                try env_map.put(DEVICE_FILE_VAR, path);
                if (resolved_device_id) |rid| {
                    if (rid.len > 0) try env_map.put(DEVICE_ID_VAR, rid);
                }
            },
        }

        if (self.recipes.items.len > 0) {
            const joined = try std.mem.join(allocator, ":", self.recipes.items);
            defer allocator.free(joined);
            try env_map.put(RECIPES_VAR, joined);
        }
    }
};

// ── Classification (Single Reader) ───────────────────────────────────────────

fn recipeDedupeKeyAlloc(allocator: Allocator, abs_path: []const u8) Allocator.Error![]u8 {
    if (fsopen.statFollow(allocator, fsopen.CWD, abs_path)) |st| {
        return std.fmt.allocPrint(allocator, "ino:{x}:{x}", .{ st.dev, st.ino });
    } else |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return std.fmt.allocPrint(allocator, "path:{s}", .{abs_path}),
    }
}

pub const EnvInput = struct {
    endpoint: ?[]const u8 = null,
    device: ?[]const u8 = null,
    device_file: ?[]const u8 = null,
    recipes: ?[]const u8 = null,
};

fn nonEmptyOpt(val: ?[]const u8) ?[]const u8 {
    const s = val orelse return null;
    return if (s.len > 0) s else null;
}

fn looksLikeDevicePath(s: []const u8) bool {
    return std.mem.endsWith(u8, s, ".yaml") or
        std.mem.endsWith(u8, s, ".yml") or
        std.mem.indexOfScalar(u8, s, '/') != null;
}

/// Joins a relative path with `cwd` lexically without calling `realpath` or folding `..`,
/// so leaf-name checks see the same filename in parent and child.
pub fn lexicalAbsPath(allocator: Allocator, cwd: []const u8, raw: []const u8) Allocator.Error![]u8 {
    if (raw.len > 0 and raw[0] == '/') return allocator.dupe(u8, raw);
    if (cwd.len == 0) return allocator.dupe(u8, raw);
    if (std.mem.eql(u8, cwd, "/")) return std.fmt.allocPrint(allocator, "/{s}", .{raw});
    const base = std.mem.trimEnd(u8, cwd, "/");
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ base, raw });
}

fn appendRecipeDeduped(
    allocator: Allocator,
    cwd: []const u8,
    raw: []const u8,
    seen: *std.StringHashMapUnmanaged(void),
    out: *std.ArrayListUnmanaged([]u8),
) !void {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    if (trimmed.len == 0) return;
    if (std.mem.indexOfAny(u8, trimmed, ":,") != null) {
        std.debug.print("qpk: recipe path '{s}' cannot contain ':' or ',' ({s} delimiter)\n", .{
            trimmed,
            RECIPES_VAR,
        });
        return error.InvalidRecipePath;
    }
    const abs_path = try lexicalAbsPath(allocator, cwd, trimmed);
    errdefer allocator.free(abs_path);
    if (std.mem.indexOfAny(u8, abs_path, ":,") != null) {
        std.debug.print("qpk: recipe path '{s}' cannot contain ':' or ',' ({s} delimiter)\n", .{
            abs_path,
            RECIPES_VAR,
        });
        return error.InvalidRecipePath;
    }

    const dedupe_key = try recipeDedupeKeyAlloc(allocator, abs_path);
    if (seen.contains(dedupe_key)) {
        allocator.free(dedupe_key);
        allocator.free(abs_path);
        return;
    }
    errdefer allocator.free(dedupe_key);
    try seen.put(allocator, dedupe_key, {});
    try out.append(allocator, abs_path);
}

/// Classifies CLI flags and environment variables into one raw `Declaration`.
///
/// Precedence:
/// - Endpoint: `flags.endpoint` > `QUICKSILVER_ENDPOINT` > `null` (host default resolved later).
/// - Device: `flags.device` overrides both `QPK_DEVICE` and `QPK_DEVICE_FILE`. Without a flag,
///   setting both `QPK_DEVICE` and `QPK_DEVICE_FILE` is refused (`ConflictingDeviceProfile`, D2).
///   A path in `--device` or `QPK_DEVICE` (ending in `.yaml`/`.yml` or containing `/`) is
///   classified as `.file`.
/// - Recipes: `QPK_RECIPES` (split on `:` / `,`) followed by `flags.recipes`, lexically joined
///   with `cwd`, deduped by `realpath` (fallback lexical path) keeping the first occurrence.
///   Any recipe path containing `:` or `,` is refused (`InvalidRecipePath`).
pub fn classify(
    allocator: Allocator,
    flags: Flags,
    env_input: EnvInput,
    cwd: []const u8,
) !Declaration {
    var decl: Declaration = .{};
    errdefer decl.deinit(allocator);

    // 1. Explicit endpoint (flag > env > none).
    if (flags.endpoint) |ep| {
        if (ep.len > 0) {
            decl.endpoint = try manifest.normalizeEndpointAlloc(allocator, ep);
        }
    } else if (nonEmptyOpt(env_input.endpoint)) |ep| {
        decl.endpoint = try manifest.normalizeEndpointAlloc(allocator, ep);
    }

    // 2. Device (flag > env; env cannot declare both QPK_DEVICE and QPK_DEVICE_FILE).
    if (flags.device) |raw_dev| {
        const trimmed = std.mem.trim(u8, raw_dev, " \t\r\n");
        if (trimmed.len > 0) {
            if (looksLikeDevicePath(trimmed)) {
                decl.device = .{ .file = try lexicalAbsPath(allocator, cwd, trimmed) };
            } else {
                decl.device = .{ .id = try allocator.dupe(u8, trimmed) };
            }
        }
    } else {
        const env_dev = if (nonEmptyOpt(env_input.device)) |v| std.mem.trim(u8, v, " \t\r\n") else "";
        const env_file = if (nonEmptyOpt(env_input.device_file)) |v| std.mem.trim(u8, v, " \t\r\n") else "";
        if (env_dev.len > 0 and env_file.len > 0) {
            std.debug.print(
                "qpk: cannot set both {s} and {s} in the environment (declare a device id or a profile file, never both)\n",
                .{ DEVICE_VAR, DEVICE_FILE_VAR },
            );
            return error.ConflictingDeviceProfile;
        } else if (env_file.len > 0) {
            decl.device = .{ .file = try lexicalAbsPath(allocator, cwd, env_file) };
        } else if (env_dev.len > 0) {
            if (looksLikeDevicePath(env_dev)) {
                decl.device = .{ .file = try lexicalAbsPath(allocator, cwd, env_dev) };
            } else {
                decl.device = .{ .id = try allocator.dupe(u8, env_dev) };
            }
        }
    }

    // 3. Recipes (QPK_RECIPES first, then CLI --recipe flags; deduped keeping first occurrence).
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var kit = seen.keyIterator();
        while (kit.next()) |kp| allocator.free(kp.*);
        seen.deinit(allocator);
    }

    if (nonEmptyOpt(env_input.recipes)) |env_val| {
        var it = std.mem.tokenizeAny(u8, env_val, ":,");
        while (it.next()) |raw| {
            try appendRecipeDeduped(allocator, cwd, raw, &seen, &decl.recipes);
        }
    }
    for (flags.recipes) |rp| {
        try appendRecipeDeduped(allocator, cwd, rp, &seen, &decl.recipes);
    }

    return decl;
}

// ── Parent Runner Output Tracking (`QPK_OUTPUT_KEYS`, D3a) ───────────────────

/// Tracks non-target keys written by `runner.zig` (recipe `env:`, `QPK_SETTING_*`,
/// `QPK_<KIND>_*`, `QPK_ENTRY_*`) so a nested `qpk run` can strip stale parent outputs
/// before reading `PATH` or applying its own target.
pub const OutputKeys = struct {
    keys: std.StringArrayHashMapUnmanaged(void) = .empty,

    pub fn deinit(self: *OutputKeys, allocator: Allocator) void {
        for (self.keys.keys()) |k| allocator.free(k);
        self.keys.deinit(allocator);
    }

    pub fn record(self: *OutputKeys, allocator: Allocator, key: []const u8) Allocator.Error!void {
        if (key.len == 0 or isReservedKey(key)) return;
        if (self.keys.contains(key)) return;
        const owned = try allocator.dupe(u8, key);
        errdefer allocator.free(owned);
        try self.keys.put(allocator, owned, {});
    }

    pub fn writeTo(
        self: *const OutputKeys,
        allocator: Allocator,
        env_map: *std.process.Environ.Map,
    ) Allocator.Error!void {
        _ = env_map.swapRemove(OUTPUT_KEYS_VAR);
        if (self.keys.count() == 0) return;
        const joined = try std.mem.join(allocator, ":", self.keys.keys());
        defer allocator.free(joined);
        try env_map.put(OUTPUT_KEYS_VAR, joined);
    }
};

/// Removes every key listed in an inherited `QPK_OUTPUT_KEYS` from `env_map`, plus
/// `QPK_OUTPUT_KEYS` itself. Called by `runner.zig` immediately after cloning `base_env`
/// (before `PATH` or anything else is read), beside `#688`'s unconditional `QPK_SETTING_NAX` strip.
pub fn stripInheritedOutputs(
    allocator: Allocator,
    env_map: *std.process.Environ.Map,
) Allocator.Error!void {
    if (env_map.get(OUTPUT_KEYS_VAR)) |raw| {
        const copy = try allocator.dupe(u8, raw);
        defer allocator.free(copy);
        var it = std.mem.tokenizeAny(u8, copy, ":, \t\r\n");
        while (it.next()) |key| {
            if (key.len == 0) continue;
            _ = env_map.swapRemove(key);
        }
    }
    _ = env_map.swapRemove(OUTPUT_KEYS_VAR);
}

// ── Unit & Round-Trip Property Tests ─────────────────────────────────────────

test "declaration: round-trip property across endpoint x device x recipes with stale env" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    const recipe_mod = @import("recipe.zig");
    const resolution = @import("resolution.zig");

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const cwd_root = try std.process.currentPathAlloc(io, alloc);
    defer alloc.free(cwd_root);
    const dir_abs = try std.fmt.allocPrint(alloc, "{s}/.zig-cache/tmp/{s}", .{ cwd_root, &tmp.sub_path });
    defer alloc.free(dir_abs);

    // Create fixture profiles and recipes on disk so realpath dedupe, profile load,
    // and resolution.prepare fingerprint inputs are all exercised end-to-end.
    try tmp.dir.writeFile(io, .{
        .sub_path = "plain.yaml",
        .data = "schema_version: 1\ndevice_id: spark-1\nvendor: nvidia\nendpoints: [cuda, cpu]\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "split.yaml",
        .data = "schema_version: 1\nname: foo-box\nchip: foo-chip\ndevice_id: bar-id\nvendor: nvidia\nendpoints: [cuda, cpu]\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "slash.yaml",
        .data = "schema_version: 1\ndevice_id: acme/gpu\nvendor: nvidia\nendpoints: [cuda, cpu]\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "r1.yaml",
        .data = "recipe:\n  name: r1\ntarget:\n  endpoint: cuda\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "r2.yaml",
        .data = "recipe:\n  name: r2\ntarget:\n  endpoint: cuda\n",
    });

    const plain_rel = "plain.yaml";
    const split_rel = "split.yaml";
    const slash_rel = "slash.yaml";
    const r1_abs = try std.fmt.allocPrint(alloc, "{s}/r1.yaml", .{dir_abs});
    defer alloc.free(r1_abs);
    const r2_abs = try std.fmt.allocPrint(alloc, "{s}/r2.yaml", .{dir_abs});
    defer alloc.free(r2_abs);

    const EpCase = enum { none, explicit };
    const DevCase = enum { none, id, file_plain, file_split, file_slash };
    const RecCase = enum { none, env_only, flag_only, both_same, both_distinct };

    var m = try manifest.Manifest.parseFromYaml(alloc, "package:\n  name: rt-prop\n  version: 0.1.0\n");
    defer m.deinit();

    for ([_]EpCase{ .none, .explicit }) |ep_case| {
        for ([_]DevCase{ .none, .id, .file_plain, .file_split, .file_slash }) |dev_case| {
            for ([_]RecCase{ .none, .env_only, .flag_only, .both_same, .both_distinct }) |rec_case| {

                var parent_env: EnvInput = .{};
                // Seed stale values for flags that should override them.
                if (ep_case == .explicit) parent_env.endpoint = "stale-ep";
                if (dev_case != .none) parent_env.device_file = "/nonexistent/stale.yaml";

                var flags: Flags = .{};
                if (ep_case == .explicit) flags.endpoint = "cuda";
                switch (dev_case) {
                    .none => {},
                    .id => flags.device = "bare-gpu-1",
                    .file_plain => flags.device = plain_rel,
                    .file_split => flags.device = split_rel,
                    .file_slash => flags.device = slash_rel,
                }
                const flag_r1 = [_][]const u8{"r1.yaml"};
                const flag_r2 = [_][]const u8{"r2.yaml"};
                switch (rec_case) {
                    .none => {},
                    .env_only => parent_env.recipes = "r1.yaml",
                    .flag_only => flags.recipes = &flag_r1,
                    .both_same => {
                        parent_env.recipes = r1_abs;
                        flags.recipes = &flag_r1;
                    },
                    .both_distinct => {
                        parent_env.recipes = "r1.yaml";
                        flags.recipes = &flag_r2;
                    },
                }

                var parent_decl = try classify(alloc, flags, parent_env, dir_abs);
                defer parent_decl.deinit(alloc);

                // Dedupe invariant: same file in env + flag yields exactly 1 recipe.
                if (rec_case == .both_same) {
                    try std.testing.expectEqual(@as(usize, 1), parent_decl.recipes.items.len);
                } else if (rec_case == .both_distinct) {
                    try std.testing.expectEqual(@as(usize, 2), parent_decl.recipes.items.len);
                    try std.testing.expectEqualStrings(r1_abs, parent_decl.recipes.items[0]);
                    try std.testing.expectEqualStrings(r2_abs, parent_decl.recipes.items[1]);
                }

                var parent_probe = try recipe_mod.resolveDeclarationWithIoAlloc(alloc, io, &parent_decl);
                defer parent_probe.deinit(alloc);
                var parent_digests: std.ArrayListUnmanaged([64]u8) = .empty;
                defer parent_digests.deinit(alloc);
                for (parent_decl.recipes.items) |rp| {
                    var loaded = try recipe_mod.Recipe.loadFromFileWithDigest(alloc, io, rp);
                    defer loaded.recipe.deinit();
                    try parent_digests.append(alloc, loaded.sha256);
                }
                const parent_inputs = try resolution.prepareWithRecipeDigests(&m, parent_digests.items, &.{});

                // Export into a child env pre-populated with stale values of EVERY target var.
                var child_env = std.process.Environ.Map.init(alloc);
                defer child_env.deinit();
                try child_env.put(ENDPOINT_VAR, "stale-child-ep");
                try child_env.put(DEVICE_VAR, "stale-child-dev");
                try child_env.put(DEVICE_FILE_VAR, "/stale/child.yaml");
                try child_env.put(RECIPES_VAR, "/stale/r.yaml");
                try child_env.put(DEVICE_ID_VAR, "stale-child-id");

                try parent_decl.exportTo(alloc, &child_env, parent_probe.device_id orelse parent_probe.device);

                // Verify no stale values survived.
                if (ep_case == .none) {
                    try std.testing.expect(child_env.get(ENDPOINT_VAR) == null);
                } else {
                    try std.testing.expectEqualStrings("cuda", child_env.get(ENDPOINT_VAR).?);
                }
                switch (dev_case) {
                    .none => {
                        try std.testing.expect(child_env.get(DEVICE_VAR) == null);
                        try std.testing.expect(child_env.get(DEVICE_FILE_VAR) == null);
                        try std.testing.expect(child_env.get(DEVICE_ID_VAR) == null);
                    },
                    .id => {
                        try std.testing.expectEqualStrings("bare-gpu-1", child_env.get(DEVICE_VAR).?);
                        try std.testing.expect(child_env.get(DEVICE_FILE_VAR) == null);
                        try std.testing.expectEqualStrings("bare-gpu-1", child_env.get(DEVICE_ID_VAR).?);
                    },
                    .file_plain, .file_split, .file_slash => {
                        try std.testing.expect(child_env.get(DEVICE_VAR) == null);
                        try std.testing.expect(child_env.get(DEVICE_FILE_VAR) != null);
                        try std.testing.expectEqualStrings(
                            (parent_probe.device_id orelse parent_probe.device).?,
                            child_env.get(DEVICE_ID_VAR).?,
                        );
                    },
                }
                if (rec_case == .none) {
                    try std.testing.expect(child_env.get(RECIPES_VAR) == null);
                }

                // Child classifies from a DIFFERENT cwd with NO flags and must recover identical state.
                const child_input: EnvInput = .{
                    .endpoint = child_env.get(ENDPOINT_VAR),
                    .device = child_env.get(DEVICE_VAR),
                    .device_file = child_env.get(DEVICE_FILE_VAR),
                    .recipes = child_env.get(RECIPES_VAR),
                };
                var child_decl = try classify(alloc, .{}, child_input, "/some/other/cwd");
                defer child_decl.deinit(alloc);
                try std.testing.expect(parent_decl.eql(&child_decl));

                var child_probe = try recipe_mod.resolveDeclarationWithIoAlloc(alloc, io, &child_decl);
                defer child_probe.deinit(alloc);
                try std.testing.expectEqualStrings(parent_probe.endpoint, child_probe.endpoint);
                if (parent_probe.device) |pd| {
                    try std.testing.expectEqualStrings(pd, child_probe.device.?);
                } else {
                    try std.testing.expect(child_probe.device == null);
                }
                if (parent_probe.device_id) |pid| {
                    try std.testing.expectEqualStrings(pid, child_probe.device_id.?);
                } else {
                    try std.testing.expect(child_probe.device_id == null);
                }
                if (parent_probe.chip) |pchip| {
                    try std.testing.expectEqualStrings(pchip, child_probe.chip.?);
                } else {
                    try std.testing.expect(child_probe.chip == null);
                }

                var child_digests: std.ArrayListUnmanaged([64]u8) = .empty;
                defer child_digests.deinit(alloc);
                for (child_decl.recipes.items) |rp| {
                    var loaded = try recipe_mod.Recipe.loadFromFileWithDigest(alloc, io, rp);
                    defer loaded.recipe.deinit();
                    try child_digests.append(alloc, loaded.sha256);
                }
                const child_inputs = try resolution.prepareWithRecipeDigests(&m, child_digests.items, &.{});
                try std.testing.expectEqualSlices(u8, &parent_inputs, &child_inputs);
            }
        }
    }

    // Delimiter refusal: ':' and ',' in recipe path must be refused.
    {
        const colon_flags = [_][]const u8{"bad:recipe.yaml"};
        try std.testing.expectError(error.InvalidRecipePath, classify(alloc, .{ .recipes = &colon_flags }, .{}, dir_abs));
        const comma_flags = [_][]const u8{"bad,recipe.yaml"};
        try std.testing.expectError(error.InvalidRecipePath, classify(alloc, .{ .recipes = &comma_flags }, .{}, dir_abs));
    }
}

test "declaration: D2 dual env device refusal, lexical join without '..' folding, and OutputKeys strip" {
    const alloc = std.testing.allocator;

    // 1. Lexical join preserves '..' and leaf name without calling realpath.
    const joined = try lexicalAbsPath(alloc, "/proj/sub", "../quickdevice.yaml");
    defer alloc.free(joined);
    try std.testing.expectEqualStrings("/proj/sub/../quickdevice.yaml", joined);

    // 2. D2: QPK_DEVICE + QPK_DEVICE_FILE in env refused for both id and path forms.
    {
        const env: EnvInput = .{ .device = "spark-1", .device_file = "spark.yaml" };
        try std.testing.expectError(error.ConflictingDeviceProfile, classify(alloc, .{}, env, "/proj"));
        // Flag overrides both env vars cleanly.
        var ok = try classify(alloc, .{ .device = "override-id" }, env, "/proj");
        defer ok.deinit(alloc);
        try std.testing.expectEqualStrings("override-id", ok.device.id);
    }
    {
        const env: EnvInput = .{ .device = "other.yaml", .device_file = "spark.yaml" };
        try std.testing.expectError(error.ConflictingDeviceProfile, classify(alloc, .{}, env, "/proj"));
    }

    // 3. QPK_OUTPUT_KEYS records non-reserved keys and strips them in child env.
    {
        var env = std.process.Environ.Map.init(alloc);
        defer env.deinit();
        try env.put("FOO", "1");
        try env.put("QPK_SETTING_TILE", "64");
        try env.put("KEEP_ME", "yes");

        var ok: OutputKeys = .{};
        defer ok.deinit(alloc);
        try ok.record(alloc, "FOO");
        try ok.record(alloc, "QPK_SETTING_TILE");
        try ok.record(alloc, ENDPOINT_VAR); // reserved keys are never recorded
        try ok.writeTo(alloc, &env);
        try std.testing.expectEqualStrings("FOO:QPK_SETTING_TILE", env.get(OUTPUT_KEYS_VAR).?);

        try stripInheritedOutputs(alloc, &env);
        try std.testing.expect(env.get("FOO") == null);
        try std.testing.expect(env.get("QPK_SETTING_TILE") == null);
        try std.testing.expect(env.get(OUTPUT_KEYS_VAR) == null);
        try std.testing.expectEqualStrings("yes", env.get("KEEP_ME").?);
    }

    // 4. RESERVED_KEYS exact membership (11 keys; QPK_SETTING_NAX and PATH are NOT reserved).
    try std.testing.expectEqual(@as(usize, 11), RESERVED_KEYS.len);
    for (RESERVED_KEYS) |k| try std.testing.expect(isReservedKey(k));
    try std.testing.expect(!isReservedKey("QPK_SETTING_NAX"));
    try std.testing.expect(!isReservedKey("PATH"));
    try std.testing.expect(!isReservedKey("qpk_device"));
}

test "declaration (D1 name parity): TARGET_VARS, RESERVED_KEYS, and output keys match exported qsenv.TABLE rows" {
    const checkInExportedTable = struct {
        fn run(key: [:0]const u8) !void {
            for (qsenv.TABLE) |row| {
                if (std.mem.eql(u8, row.name, key)) {
                    try std.testing.expect(row.direction.isExported());
                    return;
                }
            }
            return error.MissingFromQsenvTable;
        }
    }.run;

    for (TARGET_VARS) |k| try checkInExportedTable(k);
    for (RESERVED_KEYS) |k| try checkInExportedTable(k);
    for ([_][:0]const u8{
        DEVICE_ID_VAR,
        OUTPUT_ENDPOINT_VAR,
        QUICKPACK_ROOT_VAR,
        QUICKSILVER_HOME_VAR,
        OUTPUT_KEYS_VAR,
    }) |k| {
        try checkInExportedTable(k);
    }

    // Conversely, every exported row in qsenv.TABLE must appear in RESERVED_KEYS.
    for (qsenv.TABLE) |row| {
        if (row.direction.isExported()) {
            try std.testing.expect(isReservedKey(row.name));
        }
    }
}
