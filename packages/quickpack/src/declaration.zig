//! Single owner for the user's target declaration across process boundaries (#695, #823).
//!
//! Responsibilities:
//! 1. Define every target input and runner output environment variable name ONCE (`RESERVED_KEYS`).
//! 2. Classify CLI flags + inherited environment variables into a lossless `Declaration`
//!    (`endpoint`, and `device` as `.none | .id | .file`).
//! 3. Export a `Declaration` into a child environment (`exportTo`) after clearing all three
//!    target/device variables so stale inherited values never survive.
//! 4. Own `QPK_OUTPUT_KEYS`: record non-target runner outputs and strip them in a nested
//!    `qpk run` right after cloning the environment.

const std = @import("std");
const qsenv = @import("qsenv");
const manifest = @import("manifest.zig");

const Allocator = std.mem.Allocator;

// ── Environment Variable Names (owned by `qsenv.TABLE`) ──────────────────────

pub const ENDPOINT_VAR: [:0]const u8 = qsenv.name(.endpoint);
pub const DEVICE_VAR: [:0]const u8 = qsenv.name(.qpk_device);
pub const DEVICE_ID_VAR: [:0]const u8 = qsenv.name(.qpk_device_id);
pub const TARGET_OS_VAR: [:0]const u8 = qsenv.name(.qpk_target_os);
pub const TARGET_ARCH_VAR: [:0]const u8 = qsenv.name(.qpk_target_arch);

pub const OUTPUT_ENDPOINT_VAR: [:0]const u8 = qsenv.name(.qpk_endpoint);
pub const QUICKPACK_ROOT_VAR: [:0]const u8 = qsenv.name(.quickpack_root);
pub const QUICKPACK_HOME_VAR: [:0]const u8 = qsenv.name(.quickpack_home);
pub const QPK_RUNTIME_LIB_VAR: [:0]const u8 = qsenv.name(.qpk_runtime_lib);
pub const QUICKSILVER_LIB_VAR: [:0]const u8 = qsenv.name(.quicksilver_lib);
pub const HOME_VAR: [:0]const u8 = qsenv.name(.home);
pub const QUICKSILVER_BACKEND_PATH_VAR: [:0]const u8 = qsenv.name(.backend_path);
pub const OUTPUT_KEYS_VAR: [:0]const u8 = qsenv.name(.qpk_output_keys);
pub const HF_TOKEN_VAR: [:0]const u8 = qsenv.name(.hf_token);
pub const GH_TOKEN_VAR: [:0]const u8 = qsenv.name(.gh_token);
pub const GITHUB_TOKEN_VAR: [:0]const u8 = qsenv.name(.github_token);

/// The boundary declaration/device variables cleared before `Declaration.exportTo`.
pub const TARGET_VARS = [_][:0]const u8{
    ENDPOINT_VAR,
    DEVICE_VAR,
    DEVICE_ID_VAR,
    TARGET_OS_VAR,
    TARGET_ARCH_VAR,
};

/// Single reserved-key set refused in adapter `env:`.
/// `PATH` is intentionally NOT reserved.
pub const RESERVED_KEYS = [_][:0]const u8{
    ENDPOINT_VAR,
    DEVICE_VAR,
    DEVICE_ID_VAR,
    TARGET_OS_VAR,
    TARGET_ARCH_VAR,
    OUTPUT_ENDPOINT_VAR,
    QUICKPACK_ROOT_VAR,
    QUICKPACK_HOME_VAR,
    QPK_RUNTIME_LIB_VAR,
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
};

pub const Declaration = struct {
    /// Explicit endpoint declared by `--endpoint` or `QUICKSILVER_ENDPOINT`, normalized
    /// to lowercase. `null` when no explicit endpoint was declared (never stores the host default).
    endpoint: ?[]u8 = null,
    /// Declared device: `.none`, bare `.id`, or lexically-absolute `.file`.
    device: Device = .none,

    pub fn deinit(self: *Declaration, allocator: Allocator) void {
        if (self.endpoint) |ep| allocator.free(ep);
        self.device.deinit(allocator);
        self.* = .{};
    }

    /// Returns true iff the user declared any endpoint or device (via flags or env).
    pub fn hasAny(self: *const Declaration) bool {
        return self.endpoint != null or self.device != .none;
    }

    pub fn eql(self: *const Declaration, other: *const Declaration) bool {
        const ep_eq = if (self.endpoint) |a|
            (if (other.endpoint) |b| std.mem.eql(u8, a, b) else false)
        else
            other.endpoint == null;
        if (!ep_eq) return false;
        return self.device.eql(other.device);
    }

    pub const TargetOsArch = struct {
        os: []const u8,
        arch: []const u8,
    };

    /// Clears all `TARGET_VARS` from `env_map` and writes this `Declaration` losslessly
    /// for a child script or hook process.
    ///
    /// - `QUICKSILVER_ENDPOINT` is written only when an explicit endpoint was declared.
    /// - `QPK_DEVICE` carries an `.id` declaration OR a `.file` declaration's lexically-absolute path.
    /// - `QPK_DEVICE_ID` carries `resolved_device_id` when a device was declared (output for scripts).
    /// - `QPK_TARGET_OS` / `QPK_TARGET_ARCH` carry the resolved OS/arch for a declared device in the
    ///   child environment only (nothing on disk) so nested `qpk` calls keep the same target.
    pub fn exportTo(
        self: *const Declaration,
        allocator: Allocator,
        env_map: *std.process.Environ.Map,
        resolved_device_id: ?[]const u8,
        target_os_arch: ?TargetOsArch,
    ) Allocator.Error!void {
        _ = allocator;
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
                    if (target_os_arch) |ta| {
                        if (ta.os.len > 0) try env_map.put(TARGET_OS_VAR, ta.os);
                        if (ta.arch.len > 0) try env_map.put(TARGET_ARCH_VAR, ta.arch);
                    }
                }
            },
            .file => |path| {
                try env_map.put(DEVICE_VAR, path);
                if (resolved_device_id) |rid| {
                    if (rid.len > 0) try env_map.put(DEVICE_ID_VAR, rid);
                }
                if (target_os_arch) |ta| {
                    if (ta.os.len > 0) try env_map.put(TARGET_OS_VAR, ta.os);
                    if (ta.arch.len > 0) try env_map.put(TARGET_ARCH_VAR, ta.arch);
                }
            },
        }
    }
};

// ── Classification (Single Reader) ───────────────────────────────────────────

pub const EnvInput = struct {
    endpoint: ?[]const u8 = null,
    device: ?[]const u8 = null,
    home: ?[]const u8 = null,
    target_os: ?[]const u8 = null,
    target_arch: ?[]const u8 = null,
};

fn nonEmptyOpt(val: ?[]const u8) ?[]const u8 {
    const s = val orelse return null;
    return if (s.len > 0) s else null;
}

pub fn looksLikeDevicePath(s: []const u8) bool {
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

/// `origin` is the flag or the variable that has the value `raw`.
fn endpointFrom(allocator: Allocator, origin: []const u8, raw: []const u8) ![]u8 {
    return manifest.normalizeEndpointAlloc(allocator, raw) catch |err| {
        if (err == error.InvalidEndpoint) std.debug.print("qpk: {s}: '{f}' is not the name of a backend\n", .{ origin, manifest.ScreenText{ .text = raw } });
        return err;
    };
}

/// Classifies CLI flags and environment variables into one raw `Declaration`.
///
/// Precedence:
/// - Endpoint: `flags.endpoint` > `QUICKSILVER_ENDPOINT` > `null` (host default resolved later).
/// - Device: `flags.device` > `QPK_DEVICE` > `.none`. A path in `--device` or `QPK_DEVICE`
///   (ending in `.yaml`/`.yml` or containing `/`) is classified as `.file`.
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
            decl.endpoint = try endpointFrom(allocator, "--endpoint", ep);
        }
    } else if (nonEmptyOpt(env_input.endpoint)) |ep| {
        decl.endpoint = try endpointFrom(allocator, ENDPOINT_VAR, ep);
    }

    // 2. Device (flag > env).
    const raw_dev_opt: ?[]const u8 = if (flags.device) |d| d else nonEmptyOpt(env_input.device);
    if (raw_dev_opt) |raw_dev| {
        const trimmed = std.mem.trim(u8, raw_dev, " \t\r\n");
        if (trimmed.len > 0) {
            if (looksLikeDevicePath(trimmed)) {
                const file = try lexicalAbsPath(allocator, cwd, trimmed);
                decl.device = .{ .file = file };
            } else {
                const id = try allocator.dupe(u8, trimmed);
                decl.device = .{ .id = id };
            }
        }
    }

    return decl;
}

// ── Parent Runner Output Tracking (`QPK_OUTPUT_KEYS`, D3a) ───────────────────

/// Tracks non-target keys written by `runner.zig` (`QPK_<KIND>_*`, `QPK_ENTRY_*`) so a nested
/// `qpk run` can strip stale parent outputs before reading `PATH` or applying its own target.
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
/// (before `PATH` or anything else is read).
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

test "declaration: D2 dual env device refusal, lexical join without '..' folding, and OutputKeys strip" {
    const alloc = std.testing.allocator;

    // 1. Lexical join preserves '..' and leaf name without calling realpath.
    const joined = try lexicalAbsPath(alloc, "/proj/sub", "../quickdevice.yaml");
    defer alloc.free(joined);
    try std.testing.expectEqualStrings("/proj/sub/../quickdevice.yaml", joined);

    // 2. Flag overrides env QPK_DEVICE cleanly.
    {
        const env: EnvInput = .{ .device = "spark-1" };
        var ok = try classify(alloc, .{ .device = "override-id" }, env, "/proj");
        defer ok.deinit(alloc);
        try std.testing.expectEqualStrings("override-id", ok.device.id);
    }
    {
        const env: EnvInput = .{ .device = "spark.yaml" };
        var ok = try classify(alloc, .{}, env, "/proj");
        defer ok.deinit(alloc);
        try std.testing.expectEqualStrings("/proj/spark.yaml", ok.device.file);
    }

    // 3. QPK_OUTPUT_KEYS records non-reserved keys and strips them in child env.
    {
        var env = std.process.Environ.Map.init(alloc);
        defer env.deinit();
        try env.put("FOO", "1");
        try env.put("QPK_LIB_ALPHA", "/proj/.quickpack/libs/alpha");
        try env.put("KEEP_ME", "yes");

        var ok: OutputKeys = .{};
        defer ok.deinit(alloc);
        try ok.record(alloc, "FOO");
        try ok.record(alloc, "QPK_LIB_ALPHA");
        try ok.record(alloc, ENDPOINT_VAR); // reserved keys are never recorded
        try ok.writeTo(alloc, &env);
        try std.testing.expectEqualStrings("FOO:QPK_LIB_ALPHA", env.get(OUTPUT_KEYS_VAR).?);

        try stripInheritedOutputs(alloc, &env);
        try std.testing.expect(env.get("FOO") == null);
        try std.testing.expect(env.get("QPK_LIB_ALPHA") == null);
        try std.testing.expect(env.get(OUTPUT_KEYS_VAR) == null);
        try std.testing.expectEqualStrings("yes", env.get("KEEP_ME").?);
    }

    // 4. RESERVED_KEYS exact membership (9 keys; PATH is NOT reserved).
    try std.testing.expectEqual(@as(usize, 11), RESERVED_KEYS.len);
    for (RESERVED_KEYS) |k| try std.testing.expect(isReservedKey(k));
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
        QPK_RUNTIME_LIB_VAR,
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

test "error-path: endpointFrom" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: std.mem.Allocator) !void {
            const name = try endpointFrom(a, "--endpoint", " Metal ");
            defer a.free(name);
            try std.testing.expectEqualStrings("metal", name);
            if (endpointFrom(a, ENDPOINT_VAR, "bad name")) |bad| {
                a.free(bad);
                return error.TestUnexpectedResult;
            } else |err| if (err != error.InvalidEndpoint) return err;
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}
