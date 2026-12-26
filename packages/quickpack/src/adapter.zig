//! Package Adapter Layer for `quickpack` (`qpk`).
//!
//! Allows `qpk` to pull in, synthesize manifests for, build, and expose non-Quicksilver
//! upstream packages (Cargo/Rust, CMake/C/C++/HIP/CUDA, Zig `build.zig`/`build.zig.zon`,
//! Make, HuggingFace weights/tokenizers, or raw C-ABI libraries) WITHOUT forking upstream repos.
//!
//! 3-Tier Adaptation Pipeline (`detectAndSynthesize`):
//! - Tier 1: Native `quickpack.yaml` inside the package (when no forced overlay is provided) -> `.native_quickpack`
//! - Tier 2: Explicit `AdapterOverlay` (inline `adapter:` YAML map in `quickpack.yaml` or external adapter overlay YAML)
//! - Tier 3: Zero-config auto-detection (`Cargo.toml`, `CMakeLists.txt`, `build.zig`/`build.zig.zon`,
//!           `Makefile`, HF `config.json` + weights/tokenizer, or `.raw_asset` fallback)

const std = @import("std");
const devmatch = @import("quickdevice").devmatch;
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const qsyaml = @import("qsyaml");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
const patchsrc = @import("patchsrc.zig");
const semver = @import("semver.zig");
const store = @import("store.zig");
const license = @import("license.zig");
const toml = @import("toml.zig");

const Allocator = std.mem.Allocator;

pub const adapter_max_bytes: usize = 2 * 1024 * 1024;
pub const ADAPTER_SCHEMA_VERSION: u32 = 1;

const ADAPTER_KEYS = [_][]const u8{
    "schema",
    "kind",
    "language",
    "build",
    "library",
    "symbol",
    "shutdown_symbol",
    "include",
    "header",
    "shim",
    "env",
    "entrypoints",
    "extra_deps",
};

const EXTRA_DEP_KEYS = [_][]const u8{
    "kind",
    "source",
    "repo",
    "url",
    "path",
    "subdir",
    "version",
    "rev",
    "sha256",
    "build",
};

pub const ADAPTED_MANIFEST_FILE = ".quickpack-adapted.yaml";

pub const AdapterKind = enum {
    native_quickpack,
    overlay,
    cargo,
    cmake,
    zig_pkg,
    make,
    hf_model,
    raw_asset,

    pub fn asString(self: AdapterKind) []const u8 {
        return switch (self) {
            .native_quickpack => "native_quickpack",
            .overlay => "overlay",
            .cargo => "cargo",
            .cmake => "cmake",
            .zig_pkg => "zig_pkg",
            .make => "make",
            .hf_model => "hf_model",
            .raw_asset => "raw_asset",
        };
    }

    pub fn fromString(s: []const u8) ?AdapterKind {
        if (std.mem.eql(u8, s, "native_quickpack") or std.mem.eql(u8, s, "native")) return .native_quickpack;
        if (std.mem.eql(u8, s, "overlay") or std.mem.eql(u8, s, "custom")) return .overlay;
        if (std.mem.eql(u8, s, "cargo") or std.mem.eql(u8, s, "rust")) return .cargo;
        if (std.mem.eql(u8, s, "cmake") or std.mem.eql(u8, s, "cpp") or std.mem.eql(u8, s, "c++")) return .cmake;
        if (std.mem.eql(u8, s, "zig_pkg") or std.mem.eql(u8, s, "zig")) return .zig_pkg;
        if (std.mem.eql(u8, s, "make")) return .make;
        if (std.mem.eql(u8, s, "hf_model") or std.mem.eql(u8, s, "hf")) return .hf_model;
        if (std.mem.eql(u8, s, "raw_asset") or std.mem.eql(u8, s, "raw")) return .raw_asset;
        return null;
    }
};

fn isSafeLanguageName(s: []const u8) bool {
    if (s.len == 0 or s.len > 32) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '+')) return false;
    }
    return true;
}

const isSafeEnvValue = devmatch.isSafeEnvVal;

fn dirHasWeightFile(allocator: Allocator, dir_fd: fsopen.Fd) bool {
    var it = fsopen.iterate(allocator, dir_fd) catch return false;
    defer it.deinit();
    while (it.next() catch null) |ent| {
        if (std.ascii.endsWithIgnoreCase(ent.name, ".safetensors") or std.ascii.endsWithIgnoreCase(ent.name, ".gguf")) {
            return true;
        }
    }
    return false;
}

fn hasRegularMarker(allocator: Allocator, dir_fd: fsopen.Fd, dir_display: []const u8, filename: []const u8) !bool {
    const st_opt = fsopen.statOptional(allocator, dir_fd, filename, .{
        .source = .project,
        .max_bytes = 0,
    }, .file) catch |err| {
        if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
        std.debug.print("qpk adapt: cannot inspect '{s}/{s}': {s}\n", .{ dir_display, filename, @errorName(err) });
        return err;
    };
    return st_opt != null;
}

// ── Extra Synthetic Transitive Dependencies ──────────────────────────────────

pub const ExtraDep = struct {
    name: []u8,
    kind: manifest.DepKind = .lib,
    source: manifest.SourceKind = .github,
    repo: ?[]u8 = null,
    url: ?[]u8 = null,
    path: ?[]u8 = null,
    subdir: ?[]u8 = null,
    version: ?[]u8 = null,
    rev: ?[]u8 = null,
    sha256: ?[]u8 = null,
    build_cmd: ?[]u8 = null,

    pub fn deinit(self: *ExtraDep, a: Allocator) void {
        a.free(self.name);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.rev) |s| a.free(s);
        if (self.sha256) |s| a.free(s);
        if (self.build_cmd) |s| a.free(s);
    }

    fn orderOptSlice(x: ?[]const u8, y: ?[]const u8) std.math.Order {
        if (x == null and y == null) return .eq;
        if (x == null) return .lt;
        if (y == null) return .gt;
        return std.mem.order(u8, x.?, y.?);
    }

    /// Total order over every serialized/hashed field of `ExtraDep` so sorting
    /// same-name entries appended across a recipe chain is completely order-independent.
    pub fn order(x: *const ExtraDep, y: *const ExtraDep) std.math.Order {
        var o = std.mem.order(u8, x.name, y.name);
        if (o != .eq) return o;
        if (x.kind != y.kind) return std.math.order(@backingInt(x.kind), @backingInt(y.kind));
        if (x.source != y.source) return std.math.order(@backingInt(x.source), @backingInt(y.source));
        o = orderOptSlice(x.repo, y.repo);
        if (o != .eq) return o;
        o = orderOptSlice(x.url, y.url);
        if (o != .eq) return o;
        o = orderOptSlice(x.path, y.path);
        if (o != .eq) return o;
        o = orderOptSlice(x.subdir, y.subdir);
        if (o != .eq) return o;
        o = orderOptSlice(x.version, y.version);
        if (o != .eq) return o;
        o = orderOptSlice(x.rev, y.rev);
        if (o != .eq) return o;
        o = orderOptSlice(x.sha256, y.sha256);
        if (o != .eq) return o;
        return orderOptSlice(x.build_cmd, y.build_cmd);
    }

    pub fn clone(self: *const ExtraDep, a: Allocator) Allocator.Error!ExtraDep {
        const name_d = try a.dupe(u8, self.name);
        errdefer a.free(name_d);
        const repo_d = if (self.repo) |s| try a.dupe(u8, s) else null;
        errdefer if (repo_d) |s| a.free(s);
        const url_d = if (self.url) |s| try a.dupe(u8, s) else null;
        errdefer if (url_d) |s| a.free(s);
        const path_d = if (self.path) |s| try a.dupe(u8, s) else null;
        errdefer if (path_d) |s| a.free(s);
        const sub_d = if (self.subdir) |s| try a.dupe(u8, s) else null;
        errdefer if (sub_d) |s| a.free(s);
        const ver_d = if (self.version) |s| try a.dupe(u8, s) else null;
        errdefer if (ver_d) |s| a.free(s);
        const rev_d = if (self.rev) |s| try a.dupe(u8, s) else null;
        errdefer if (rev_d) |s| a.free(s);
        const sha_d = if (self.sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (sha_d) |s| a.free(s);
        const build_d = if (self.build_cmd) |s| try a.dupe(u8, s) else null;
        return .{
            .name = name_d,
            .kind = self.kind,
            .source = self.source,
            .repo = repo_d,
            .url = url_d,
            .path = path_d,
            .subdir = sub_d,
            .version = ver_d,
            .rev = rev_d,
            .sha256 = sha_d,
            .build_cmd = build_d,
        };
    }

    pub fn toDepSpec(self: *const ExtraDep, a: Allocator) Allocator.Error!manifest.DepSpec {
        const name_d = try a.dupe(u8, self.name);
        errdefer a.free(name_d);
        const repo_d = if (self.repo) |s| try a.dupe(u8, s) else null;
        errdefer if (repo_d) |s| a.free(s);
        const url_d = if (self.url) |s| try a.dupe(u8, s) else null;
        errdefer if (url_d) |s| a.free(s);
        const path_d = if (self.path) |s| try a.dupe(u8, s) else null;
        errdefer if (path_d) |s| a.free(s);
        const sub_d = if (self.subdir) |s| try a.dupe(u8, s) else null;
        errdefer if (sub_d) |s| a.free(s);
        const ver_d = if (self.version) |s| try a.dupe(u8, s) else null;
        errdefer if (ver_d) |s| a.free(s);
        const rev_d = if (self.rev) |s| try a.dupe(u8, s) else null;
        errdefer if (rev_d) |s| a.free(s);
        const sha_d = if (self.sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (sha_d) |s| a.free(s);
        const build_d = if (self.build_cmd) |s| try manifest.BuildSpec.fromShellAlloc(a, s) else null;
        return .{
            .name = name_d,
            .kind = self.kind,
            .source = self.source,
            .repo = repo_d,
            .url = url_d,
            .path = path_d,
            .subdir = sub_d,
            .version = ver_d,
            .rev = rev_d,
            .sha256 = sha_d,
            .build_cmd = build_d,
        };
    }

    fn fromDepSpec(a: Allocator, d: *const manifest.DepSpec) Allocator.Error!ExtraDep {
        const name_d = try a.dupe(u8, d.name);
        errdefer a.free(name_d);
        const repo_d = if (d.repo) |s| try a.dupe(u8, s) else null;
        errdefer if (repo_d) |s| a.free(s);
        const url_d = if (d.url) |s| try a.dupe(u8, s) else null;
        errdefer if (url_d) |s| a.free(s);
        const path_d = if (d.path) |s| try a.dupe(u8, s) else null;
        errdefer if (path_d) |s| a.free(s);
        const sub_d = if (d.subdir) |s| try a.dupe(u8, s) else null;
        errdefer if (sub_d) |s| a.free(s);
        const ver_d = if (d.version) |s| try a.dupe(u8, s) else null;
        errdefer if (ver_d) |s| a.free(s);
        const rev_d = if (d.rev) |s| try a.dupe(u8, s) else null;
        errdefer if (rev_d) |s| a.free(s);
        const sha_d = if (d.sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (sha_d) |s| a.free(s);
        const build_d = if (d.build_cmd) |*b| if (b.legacyShell()) |s| try a.dupe(u8, s) else null else null;
        return .{
            .name = name_d,
            .kind = d.kind,
            .source = d.source,
            .repo = repo_d,
            .url = url_d,
            .path = path_d,
            .subdir = sub_d,
            .version = ver_d,
            .rev = rev_d,
            .sha256 = sha_d,
            .build_cmd = build_d,
        };
    }
};

fn parseExtraDepFromMap(a: Allocator, dep_name: []const u8, dmap: *const qsyaml.Map) !ExtraDep {
    dmap.expectOnly(&EXTRA_DEP_KEYS, null) catch return error.InvalidAdapter;
    var kind: manifest.DepKind = .lib;
    if (dmap.getOptionalString("kind", null) catch return error.InvalidAdapter) |ks| {
        kind = manifest.DepKind.fromString(ks) orelse return error.InvalidAdapter;
    }

    var ed_ref_from_default = false;
    var ed: ExtraDep = blk_ed: {
        if (dmap.getOptionalString("source", null) catch return error.InvalidSource) |ss| {
            if (manifest.SourceKind.fromString(ss)) |sk| {
                break :blk_ed .{
                    .name = try a.dupe(u8, dep_name),
                    .kind = kind,
                    .source = sk,
                };
            }
            if (manifest.looksLikeShorthandSpec(ss)) {
                var ds = try manifest.parseShorthandSpec(a, ss, dep_name, kind);
                defer ds.deinit(a);
                ed_ref_from_default = ds.ref_from_default;
                break :blk_ed try ExtraDep.fromDepSpec(a, &ds);
            }
            return error.InvalidSource;
        } else if (dmap.get("path") != null) {
            break :blk_ed .{ .name = try a.dupe(u8, dep_name), .kind = kind, .source = .path };
        } else if (dmap.get("url") != null) {
            break :blk_ed .{ .name = try a.dupe(u8, dep_name), .kind = kind, .source = .url };
        } else {
            break :blk_ed .{ .name = try a.dupe(u8, dep_name), .kind = kind, .source = .github };
        }
    };
    errdefer ed.deinit(a);

    if (dmap.getOptionalString("repo", null) catch return error.InvalidAdapter) |s| {
        const d = try a.dupe(u8, s);
        if (ed.repo) |old| a.free(old);
        ed.repo = d;
    }
    if (dmap.getOptionalString("url", null) catch return error.InvalidAdapter) |s| {
        const d = try a.dupe(u8, s);
        if (ed.url) |old| a.free(old);
        ed.url = d;
    }
    if (dmap.getOptionalString("path", null) catch return error.InvalidAdapter) |s| {
        const d = try a.dupe(u8, s);
        if (ed.path) |old| a.free(old);
        ed.path = d;
    }
    if (dmap.getOptionalNullableString("subdir", null) catch return error.InvalidSubdir) |s| {
        if (!manifest.isSafeSubdir(s)) return error.InvalidSubdir;
        const d = try a.dupe(u8, s);
        if (ed.subdir) |old| a.free(old);
        ed.subdir = d;
    }
    const explicit_version = dmap.getOptionalNullableString("version", null) catch return error.InvalidVersion;
    const explicit_rev = dmap.getOptionalString("rev", null) catch return error.InvalidAdapter;
    try manifest.applyExplicitSelectors(a, &ed.version, &ed.rev, &ed_ref_from_default, explicit_version, null, explicit_rev);
    if (dmap.getOptionalString("sha256", null) catch return error.InvalidAdapter) |s| {
        const d = try a.dupe(u8, s);
        if (ed.sha256) |old| a.free(old);
        ed.sha256 = d;
    }
    if (dmap.getOptionalString("build", null) catch return error.InvalidAdapter) |s| {
        const d = try a.dupe(u8, s);
        if (ed.build_cmd) |old| a.free(old);
        ed.build_cmd = d;
    }
    return ed;
}

// ── AdapterOverlay (Inline YAML Map or External Overlay File) ────────────────

pub const AdapterOverlay = struct {
    kind: ?[]u8 = null,
    language: ?[]u8 = null,
    build: ?[]u8 = null,
    library: ?[]u8 = null,
    symbol: ?[]u8 = null,
    shutdown_symbol: ?[]u8 = null,
    include: ?[]u8 = null,
    header: ?[]u8 = null,
    shim: ?[]u8 = null,
    env: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    entrypoints: manifest.EntrypointMap = .empty,
    extra_deps: std.ArrayListUnmanaged(ExtraDep) = .empty,

    pub fn deinit(self: *AdapterOverlay, a: Allocator) void {
        if (self.kind) |s| a.free(s);
        if (self.language) |s| a.free(s);
        if (self.build) |s| a.free(s);
        if (self.library) |s| a.free(s);
        if (self.symbol) |s| a.free(s);
        if (self.shutdown_symbol) |s| a.free(s);
        if (self.include) |s| a.free(s);
        if (self.header) |s| a.free(s);
        if (self.shim) |s| a.free(s);
        var env_it = self.env.iterator();
        while (env_it.next()) |kv| {
            a.free(kv.key_ptr.*);
            a.free(kv.value_ptr.*);
        }
        self.env.deinit(a);
        manifest.deinitEntrypointMap(&self.entrypoints, a);
        for (self.extra_deps.items) |*ed| ed.deinit(a);
        self.extra_deps.deinit(a);
    }

    /// Returns indices into `self.extra_deps` sorted by `ExtraDep.order` (total order
    /// over all fields). Shared by serialization, synthesis, and `baseIdentityDigest`.
    pub fn sortedExtraDepIndices(self: *const AdapterOverlay, a: Allocator) Allocator.Error![]usize {
        const order = try a.alloc(usize, self.extra_deps.items.len);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, self.extra_deps.items, struct {
            fn lessThan(items: []const ExtraDep, x: usize, y: usize) bool {
                return ExtraDep.order(&items[x], &items[y]) == .lt;
            }
        }.lessThan);
        return order;
    }

    pub fn clone(self: *const AdapterOverlay, a: Allocator) Allocator.Error!AdapterOverlay {
        var out: AdapterOverlay = .{};
        errdefer out.deinit(a);

        if (self.kind) |s| out.kind = try a.dupe(u8, s);
        if (self.language) |s| out.language = try a.dupe(u8, s);
        if (self.build) |s| out.build = try a.dupe(u8, s);
        if (self.library) |s| out.library = try a.dupe(u8, s);
        if (self.symbol) |s| out.symbol = try a.dupe(u8, s);
        if (self.shutdown_symbol) |s| out.shutdown_symbol = try a.dupe(u8, s);
        if (self.include) |s| out.include = try a.dupe(u8, s);
        if (self.header) |s| out.header = try a.dupe(u8, s);
        if (self.shim) |s| out.shim = try a.dupe(u8, s);

        var env_it = self.env.iterator();
        while (env_it.next()) |kv| {
            const k = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(k);
            const v = try a.dupe(u8, kv.value_ptr.*);
            errdefer a.free(v);
            try out.env.put(a, k, v);
        }

        var ep_it = self.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            const k = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(k);
            var spec = try kv.value_ptr.clone(a);
            errdefer spec.deinit(a);
            try out.entrypoints.put(a, k, spec);
        }

        for (self.extra_deps.items) |*ed| {
            var c = try ed.clone(a);
            errdefer c.deinit(a);
            try out.extra_deps.append(a, c);
        }
        return out;
    }

    pub fn parseFromMap(a: Allocator, map: *const qsyaml.Map) !AdapterOverlay {
        return parseFromMapAt(a, map, null);
    }

    pub fn parseFromMapAt(a: Allocator, map: *const qsyaml.Map, source_path_opt: ?[]const u8) !AdapterOverlay {
        map.expectOnly(&ADAPTER_KEYS, null) catch return error.InvalidAdapter;
        if (map.getOptionalInt(u32, "schema", null) catch return error.InvalidAdapter) |sv| {
            if (sv == 0 or sv > ADAPTER_SCHEMA_VERSION) {
                std.debug.print("qpk: unsupported adapter schema {d} (upgrade qpk)\n", .{sv});
                return error.InvalidAdapter;
            }
        }

        var ov: AdapterOverlay = .{};
        errdefer ov.deinit(a);

        if (map.getOptionalNullableString("kind", null) catch return error.InvalidAdapter) |s| {
            if (AdapterKind.fromString(s) == null) return error.InvalidAdapter;
            ov.kind = try a.dupe(u8, s);
        }
        if (map.getOptionalNullableString("language", null) catch return error.InvalidAdapter) |s| {
            if (!isSafeLanguageName(s)) return error.InvalidAdapter;
            ov.language = try a.dupe(u8, s);
        }
        if (map.getOptionalNullableString("build", null) catch return error.InvalidAdapter) |s| {
            ov.build = try a.dupe(u8, s);
        }
        if (map.getOptionalNullableString("library", null) catch return error.InvalidAdapter) |s| {
            if (!manifest.isSafeRelPath(s)) return error.InvalidAdapter;
            ov.library = try a.dupe(u8, s);
        }
        if (map.getOptionalNullableString("symbol", null) catch return error.InvalidAdapter) |s| {
            if (!manifest.isSafeCIdent(s)) return error.InvalidAdapter;
            ov.symbol = try a.dupe(u8, s);
        }
        if (map.getOptionalNullableString("shutdown_symbol", null) catch return error.InvalidAdapter) |s| {
            if (!manifest.isSafeCIdent(s)) return error.InvalidAdapter;
            ov.shutdown_symbol = try a.dupe(u8, s);
        }
        if (map.getOptionalNullableString("include", null) catch return error.InvalidAdapter) |s| {
            if (!manifest.isSafeRelPath(s)) return error.InvalidAdapter;
            ov.include = try a.dupe(u8, s);
        }
        if (map.getOptionalNullableString("header", null) catch return error.InvalidAdapter) |s| {
            if (!manifest.isSafeRelPath(s)) return error.InvalidAdapter;
            ov.header = try a.dupe(u8, s);
        }
        if (map.getOptionalNullableString("shim", null) catch return error.InvalidAdapter) |s| {
            if (!manifest.isSafeRelPath(s)) return error.InvalidAdapter;
            if (manifest.hasGitMetadataSegment(s)) return error.GitMetadataPath;
            ov.shim = try a.dupe(u8, s);
        }
        if (map.get("env")) |env_val| {
            if (!env_val.isNull()) {
                const env_m = env_val.asMap("env", null) catch return error.InvalidAdapter;
                var env_it = env_m.entries.iterator();
                while (env_it.next()) |kv| {
                    const k_raw = kv.key_ptr.*;
                    if (!manifest.isSafeCIdent(k_raw)) return error.InvalidAdapter;
                    try declaration.checkNotReservedKey(k_raw, "adapter", source_path_opt);
                    const v_raw = kv.value_ptr.asString(k_raw, null) catch return error.InvalidAdapter;
                    if (!isSafeEnvValue(v_raw)) return error.InvalidAdapter;
                    const k_dup = try a.dupe(u8, k_raw);
                    errdefer a.free(k_dup);
                    const v_dup = try a.dupe(u8, v_raw);
                    errdefer a.free(v_dup);
                    try ov.env.put(a, k_dup, v_dup);
                }
            }
        }
        if (map.get("entrypoints")) |ep_val| {
            if (!ep_val.isNull()) {
                const ep_m = ep_val.asMap("entrypoints", null) catch return error.InvalidEntrypoint;
                try manifest.parseEntrypointsMap(a, ep_m, &ov.entrypoints);
            }
        }
        if (map.get("extra_deps")) |ed_val| {
            if (!ed_val.isNull()) {
                const ed_map = ed_val.asMap("extra_deps", null) catch return error.InvalidAdapter;
                var it = ed_map.entries.iterator();
                while (it.next()) |kv| {
                    const dep_name = kv.key_ptr.*;
                    if (manifest.isGitMetadataSegment(dep_name)) return error.GitMetadataPath;
                    if (!manifest.isSafeName(dep_name)) return error.InvalidName;
                    switch (kv.value_ptr.*) {
                        .scalar => {
                            const shorthand = kv.value_ptr.asString(dep_name, null) catch return error.InvalidAdapter;
                            var ds = try manifest.parseShorthandSpec(a, shorthand, dep_name, .lib);
                            defer ds.deinit(a);
                            var ed = try ExtraDep.fromDepSpec(a, &ds);
                            errdefer ed.deinit(a);
                            try ov.extra_deps.append(a, ed);
                        },
                        .map => |*dmap| {
                            var ed = try parseExtraDepFromMap(a, dep_name, dmap);
                            errdefer ed.deinit(a);
                            try ov.extra_deps.append(a, ed);
                        },
                        else => return error.InvalidAdapter,
                    }
                }
            }
        }
        return ov;
    }

    pub fn parseFromYaml(a: Allocator, text: []const u8) !AdapterOverlay {
        return parseFromYamlAt(a, text, null);
    }

    pub fn parseFromYamlAt(a: Allocator, text: []const u8, source_path_opt: ?[]const u8) !AdapterOverlay {
        var doc = qsyaml.parse(a, text, .{ .max_bytes = adapter_max_bytes }) catch |err| {
            return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidAdapter;
        };
        defer doc.deinit();
        const root_map = doc.asMap(null) catch return error.InvalidAdapter;
        if (root_map.getOptionalInt(u32, "schema", null) catch return error.InvalidAdapter) |sv| {
            if (sv == 0 or sv > ADAPTER_SCHEMA_VERSION) {
                std.debug.print("qpk: unsupported adapter schema {d} (upgrade qpk)\n", .{sv});
                return error.InvalidAdapter;
            }
        }
        if (root_map.get("adapter") != null) {
            root_map.expectOnly(&.{ "schema", "adapter" }, null) catch return error.InvalidAdapter;
            const nested = root_map.getMap("adapter", null) catch return error.InvalidAdapter;
            return parseFromMapAt(a, nested, source_path_opt);
        }
        // A device recipe in the adapter slot must not silently opt into auto-build.
        if (root_map.get("target") != null or root_map.get("overrides") != null or
            root_map.get("recipe") != null) return error.InvalidAdapter;
        return parseFromMapAt(a, root_map, source_path_opt);
    }

    fn validateOverlayFieldFile(a: Allocator, anchor_fd: fsopen.Fd, rel_path: []const u8, max_bytes: usize) !void {
        if (fsopen.openFile(a, anchor_fd, rel_path, .{
            .source = .field,
            .max_bytes = max_bytes,
        })) |fh_val| {
            var fh = fh_val;
            fh.close();
        } else |err| switch (err) {
            fsopen.Error.NotFound => {},
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            fsopen.Error.IsSymlink, fsopen.Error.PathEscape => return error.PathEscape,
            fsopen.Error.NotRegular, fsopen.Error.NotDir => return fsopen.Error.NotRegular,
            fsopen.Error.TooLarge => return fsopen.Error.TooLarge,
            else => return error.InvalidAdapter,
        }
    }

    fn validateOverlayFieldDir(a: Allocator, anchor_fd: fsopen.Fd, rel_path: []const u8) !void {
        if (fsopen.openDir(a, anchor_fd, rel_path, .{
            .source = .field,
            .max_bytes = 0,
        })) |dh_val| {
            var dh = dh_val;
            dh.close();
        } else |err| switch (err) {
            fsopen.Error.NotFound => {},
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            fsopen.Error.IsSymlink, fsopen.Error.PathEscape => return error.PathEscape,
            fsopen.Error.NotDir => return fsopen.Error.NotRegular,
            else => return error.InvalidAdapter,
        }
    }

    /// Loads a content-derived adapter overlay file (`adapter: <path>` in `quickpack.yaml`)
    /// through `patchsrc` using `.field` semantics.
    pub fn loadOverlayFile(a: Allocator, io: std.Io, overlay_path: []const u8) !AdapterOverlay {
        _ = io;
        var src = patchsrc.readWithMax(a, fsopen.CWD, overlay_path, adapter_max_bytes) catch |err| switch (err) {
            patchsrc.Error.OutOfMemory => return error.OutOfMemory,
            patchsrc.Error.PathEscape => return error.PathEscape,
            else => return error.InvalidAdapter,
        };
        defer src.deinit(a);
        return parseFromYamlAt(a, src.bytes, overlay_path);
    }

    /// Loads an operator-typed `--overlay <path>` CLI argument via `.typed`
    /// (`/abs`, `../x`, and symlinks in the typed path are allowed, matching `--recipe`).
    /// Content-derived fields inside the overlay are validated at their actual consumer:
    /// `include:`/`header:` against the adapted package tree in `detectAndSynthesize`,
    /// and `shim:` against the project directory via `patchsrc` `.field` at install time.
    pub fn loadTypedOverlayFile(a: Allocator, overlay_path: []const u8) !AdapterOverlay {
        var opened = patchsrc.openTypedFile(a, overlay_path, adapter_max_bytes) catch |err| switch (err) {
            patchsrc.Error.OutOfMemory => return error.OutOfMemory,
            patchsrc.Error.PathEscape => return error.PathEscape,
            patchsrc.Error.NotRegular => return fsopen.Error.NotRegular,
            patchsrc.Error.TooLarge => return fsopen.Error.TooLarge,
            patchsrc.Error.NotFound => return fsopen.Error.NotFound,
            else => return error.InvalidAdapter,
        };
        defer opened.deinit(a);

        return parseFromYamlAt(a, opened.bytes, overlay_path);
    }

    pub fn serializeInto(self: *const AdapterOverlay, w: *std.Io.Writer, a: Allocator, base_indent: []const u8) !void {
        if (self.kind) |s| {
            try w.print("{s}  kind: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.language) |s| {
            try w.print("{s}  language: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.build) |s| {
            try w.print("{s}  build: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.library) |s| {
            try w.print("{s}  library: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.symbol) |s| {
            try w.print("{s}  symbol: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.shutdown_symbol) |s| {
            try w.print("{s}  shutdown_symbol: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.include) |s| {
            try w.print("{s}  include: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.header) |s| {
            try w.print("{s}  header: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.shim) |s| {
            try w.print("{s}  shim: ", .{base_indent});
            try qsyaml.writeScalar(w, s);
            try w.writeByte('\n');
        }
        if (self.env.count() > 0) {
            const keys = try a.alloc([]const u8, self.env.count());
            defer a.free(keys);
            var ki: usize = 0;
            var it = self.env.iterator();
            while (it.next()) |kv| {
                keys[ki] = kv.key_ptr.*;
                ki += 1;
            }
            std.mem.sort([]const u8, keys, {}, struct {
                fn lessThan(_: void, x: []const u8, y: []const u8) bool {
                    return std.mem.lessThan(u8, x, y);
                }
            }.lessThan);
            try w.print("{s}  env:\n", .{base_indent});
            for (keys) |k| {
                try w.print("{s}    ", .{base_indent});
                try qsyaml.writeScalar(w, k);
                try w.writeAll(": ");
                try qsyaml.writeScalar(w, self.env.get(k).?);
                try w.writeByte('\n');
            }
        }
        if (self.entrypoints.count() > 0) {
            try w.print("{s}  entrypoints:\n", .{base_indent});
            const ep_indent = try std.fmt.allocPrint(a, "{s}  ", .{base_indent});
            defer a.free(ep_indent);
            try manifest.writeSortedEntrypoints(w, a, &self.entrypoints, ep_indent);
        }
        if (self.extra_deps.items.len > 0) {
            const order = try self.sortedExtraDepIndices(a);
            defer a.free(order);

            try w.print("{s}  extra_deps:\n", .{base_indent});
            for (order) |idx| {
                const ed = &self.extra_deps.items[idx];
                try w.print("{s}    ", .{base_indent});
                try qsyaml.writeScalar(w, ed.name);
                try w.print(":\n{s}      kind: ", .{base_indent});
                try qsyaml.writeScalar(w, ed.kind.sectionPrefix());
                try w.print("\n{s}      source: ", .{base_indent});
                try qsyaml.writeScalar(w, ed.source.asString());
                try w.writeByte('\n');
                if (ed.repo) |r| {
                    try w.print("{s}      repo: ", .{base_indent});
                    try qsyaml.writeScalar(w, r);
                    try w.writeByte('\n');
                }
                if (ed.url) |u| {
                    try w.print("{s}      url: ", .{base_indent});
                    try qsyaml.writeScalar(w, u);
                    try w.writeByte('\n');
                }
                if (ed.path) |p| {
                    try w.print("{s}      path: ", .{base_indent});
                    try qsyaml.writeScalar(w, p);
                    try w.writeByte('\n');
                }
                if (ed.subdir) |sd| {
                    try w.print("{s}      subdir: ", .{base_indent});
                    try qsyaml.writeScalar(w, sd);
                    try w.writeByte('\n');
                }
                if (ed.version) |ver| {
                    try w.print("{s}      version: ", .{base_indent});
                    try qsyaml.writeScalar(w, ver);
                    try w.writeByte('\n');
                }
                if (ed.rev) |rv| {
                    try w.print("{s}      rev: ", .{base_indent});
                    try qsyaml.writeScalar(w, rv);
                    try w.writeByte('\n');
                }
                if (ed.sha256) |sh| {
                    try w.print("{s}      sha256: ", .{base_indent});
                    try qsyaml.writeScalar(w, sh);
                    try w.writeByte('\n');
                }
                if (ed.build_cmd) |bc| {
                    try w.print("{s}      build: ", .{base_indent});
                    try qsyaml.writeScalar(w, bc);
                    try w.writeByte('\n');
                }
            }
        }
    }
};

// ── Lightweight Ecosystem Metadata Parsers ───────────────────────────────────

pub const CargoMeta = struct {
    pkg_name: ?[]u8 = null,
    lib_name: ?[]u8 = null,
    version: ?[]u8 = null,
    has_cdylib: bool = false,
    has_dylib: bool = false,
    has_staticlib: bool = false,

    pub fn deinit(self: *CargoMeta, a: Allocator) void {
        if (self.pkg_name) |s| a.free(s);
        if (self.lib_name) |s| a.free(s);
        if (self.version) |s| a.free(s);
    }
};

pub fn parseCargoToml(a: Allocator, text: []const u8) (Allocator.Error || error{InvalidAdapter})!CargoMeta {
    var doc = toml.parse(a, text, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAdapter,
    };
    defer doc.deinit();

    var meta: CargoMeta = .{};
    errdefer meta.deinit(a);

    if (doc.stringField("package", "name")) |pn| {
        meta.pkg_name = try a.dupe(u8, pn);
    }
    if (doc.field("package", "version")) |vf| {
        switch (vf.*) {
            .string => |v| meta.version = try a.dupe(u8, v),
            .table => |*vt| {
                if (vt.entries.count() == 1 and vt.getBool("workspace") == true) {
                    if (doc.stringField("workspace.package", "version")) |wv| {
                        meta.version = try a.dupe(u8, wv);
                    }
                }
            },
            else => {},
        }
    }
    if (doc.stringField("lib", "name")) |ln| {
        meta.lib_name = try a.dupe(u8, ln);
    }
    if (doc.field("lib", "crate-type") orelse doc.field("lib", "crate_type")) |ct| {
        switch (ct.*) {
            .array => |*arr| {
                for (arr.items.items) |*item| {
                    if (item.* == .string) {
                        const s = item.string;
                        if (std.mem.eql(u8, s, "cdylib")) meta.has_cdylib = true;
                        if (std.mem.eql(u8, s, "dylib")) meta.has_dylib = true;
                        if (std.mem.eql(u8, s, "staticlib")) meta.has_staticlib = true;
                    }
                }
            },
            else => return error.InvalidAdapter,
        }
    }
    return meta;
}

const CmakeMeta = struct {
    name: ?[]u8 = null,
    version: ?[]u8 = null,

    fn deinit(self: *CmakeMeta, a: Allocator) void {
        if (self.name) |s| a.free(s);
        if (self.version) |s| a.free(s);
    }
};

fn parseCmakeProject(a: Allocator, text: []const u8) Allocator.Error!CmakeMeta {
    var meta: CmakeMeta = .{};
    errdefer meta.deinit(a);

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (line.len > 8 and std.ascii.eqlIgnoreCase(line[0..7], "project")) {
            var pos: usize = 7;
            while (pos < line.len and (line[pos] == ' ' or line[pos] == '\t')) : (pos += 1) {}
            if (pos >= line.len or line[pos] != '(') continue;
            const end = std.mem.indexOfScalarPos(u8, line, pos + 1, ')') orelse line.len;
            const inner = line[pos + 1 .. end];
            var tok_it = std.mem.tokenizeAny(u8, inner, " \t\"'");
            if (tok_it.next()) |proj_name| {
                if (manifest.isSafeName(proj_name)) {
                    meta.name = try a.dupe(u8, proj_name);
                }
            }
            while (tok_it.next()) |tok| {
                if (std.ascii.eqlIgnoreCase(tok, "VERSION")) {
                    if (tok_it.next()) |ver| {
                        if (semver.Version.parse(ver)) |pv| {
                            meta.version = try pv.formatAlloc(a);
                        } else |_| {}
                    }
                    break;
                }
            }
            break;
        }
    }
    return meta;
}

pub const ZigZonMeta = struct {
    name: ?[]u8 = null,
    version: ?[]u8 = null,

    pub fn deinit(self: *ZigZonMeta, a: Allocator) void {
        if (self.name) |s| a.free(s);
        if (self.version) |s| a.free(s);
    }
};

/// Parses top-level `.name` (enum literal or string literal) and `.version` from `build.zig.zon`
/// using Zig's standard `std.zig.Ast` / `std.zig.ZonGen` ZON parser (no hand line scanning).
pub fn parseZigZon(a: Allocator, text: []const u8) (Allocator.Error || error{InvalidAdapter})!ZigZonMeta {
    if (std.mem.indexOfScalar(u8, text, 0) != null) return error.InvalidAdapter;
    const text_z = try a.dupeSentinel(u8, text, 0);
    defer a.free(text_z);

    var ast = try std.zig.Ast.parse(a, text_z, .{ .mode = .zon });
    defer ast.deinit(a);
    var zoir = try std.zig.ZonGen.generate(a, ast, .{ .parse_str_lits = true });
    defer zoir.deinit(a);
    if (zoir.hasCompileErrors()) return error.InvalidAdapter;

    var meta: ZigZonMeta = .{};
    errdefer meta.deinit(a);

    switch (std.zig.Zoir.Node.Index.root.get(&zoir)) {
        .empty_literal => return meta,
        .struct_literal => |sl| {
            for (sl.names, 0..) |name_nt, idx| {
                const fname = name_nt.get(&zoir);
                const val_node = sl.vals.at(@intCast(idx)).get(&zoir);
                if (std.mem.eql(u8, fname, "name") and meta.name == null) {
                    const raw_name: ?[]const u8 = switch (val_node) {
                        .enum_literal => |el| el.get(&zoir),
                        .string_literal => |s| s,
                        else => null,
                    };
                    if (raw_name) |rn| {
                        if (manifest.isSafeName(rn)) meta.name = try a.dupe(u8, rn);
                    }
                } else if (std.mem.eql(u8, fname, "version") and meta.version == null) {
                    switch (val_node) {
                        .string_literal => |s| {
                            if (semver.Version.parse(s)) |pv| {
                                meta.version = try pv.formatAlloc(a);
                            } else |_| {}
                        },
                        else => {},
                    }
                }
            }
            return meta;
        },
        else => return error.InvalidAdapter,
    }
}

fn toSnakeLibNameAlloc(a: Allocator, raw: []const u8) Allocator.Error![]u8 {
    const out = try a.alloc(u8, raw.len);
    for (raw, 0..) |c, i| {
        out[i] = if (std.ascii.isAlphanumeric(c) or c == '_') c else '_';
    }
    return out;
}

// ── Adapted Package Output & 3-Tier Synthesis ────────────────────────────────

pub const AdaptedPackage = struct {
    kind: AdapterKind,
    language: ?[]u8 = null,
    include: ?[]u8 = null,
    header: ?[]u8 = null,
    shim: ?[]u8 = null,
    manifest: ?manifest.Manifest = null,
    synthesized_yaml: ?[]u8 = null,

    pub fn deinit(self: *AdaptedPackage, a: Allocator) void {
        if (self.language) |s| a.free(s);
        if (self.include) |s| a.free(s);
        if (self.header) |s| a.free(s);
        if (self.shim) |s| a.free(s);
        if (self.manifest) |*m| m.deinit();
        if (self.synthesized_yaml) |s| a.free(s);
    }
};

fn prefixClosureRelPathAlloc(a: Allocator, subdir: []const u8, rel: []const u8) Allocator.Error![]u8 {
    const clean_sub = std.mem.trimEnd(u8, subdir, "/");
    const clean_rel = std.mem.trimStart(u8, rel, "./");
    return try std.fmt.allocPrint(a, "{s}/{s}", .{ clean_sub, clean_rel });
}

fn wrapBuildCommandInSubdir(a: Allocator, subdir: []const u8, cmd: *const manifest.BuildCommand) Allocator.Error!manifest.BuildCommand {
    const clean_sub = std.mem.trimEnd(u8, subdir, "/");
    return switch (cmd.*) {
        .shell => |sh| .{ .shell = try std.fmt.allocPrint(a, "cd {s} && {s}", .{ clean_sub, sh }) },
        .exec => |exec_parts| blk_ex: {
            var buf: std.ArrayListUnmanaged(u8) = .empty;
            errdefer buf.deinit(a);
            try buf.appendSlice(a, "cd ");
            try buf.appendSlice(a, clean_sub);
            try buf.appendSlice(a, " &&");
            for (exec_parts) |arg| {
                try buf.appendSlice(a, " '");
                for (arg) |c| {
                    if (c == '\'') {
                        try buf.appendSlice(a, "'\\''");
                    } else {
                        try buf.append(a, c);
                    }
                }
                try buf.append(a, '\'');
            }
            break :blk_ex .{ .shell = try buf.toOwnedSlice(a) };
        },
    };
}

fn wrapBuildSpecInSubdir(a: Allocator, subdir: []const u8, bs: *const manifest.BuildSpec) Allocator.Error!manifest.BuildSpec {
    return switch (bs.*) {
        .direct => |*bc| .{ .direct = try wrapBuildCommandInSubdir(a, subdir, bc) },
        .by_os => |*os_map| blk_os: {
            var out: manifest.BuildSpec = .{ .by_os = .{} };
            errdefer out.deinit(a);
            if (os_map.macos) |*c| out.by_os.macos = try wrapBuildCommandInSubdir(a, subdir, c);
            if (os_map.linux) |*c| out.by_os.linux = try wrapBuildCommandInSubdir(a, subdir, c);
            if (os_map.default) |*c| out.by_os.default = try wrapBuildCommandInSubdir(a, subdir, c);
            break :blk_os out;
        },
    };
}

/// Synthesizes `.quickpack-adapted.yaml` at the root of an extracted same-commit monorepo
/// closure (`dep.files` + `dep.subdir`), rewriting `<subdir>/quickpack.yaml`'s `bin:`,
/// `entrypoints:`, and `scripts.build` paths to run from `<subdir>`, satisfying bundled
/// same-repo sibling deps in-tree, and hoisting any external deps declared by `<subdir>`
/// or its bundled siblings (e.g. `packages/quicktok/quickpack.yaml`'s `mlx_serve_text`).
/// Returns `null` if `<pkg_dir>/<subdir>/quickpack.yaml` does not exist.
pub fn synthesizeFromMonorepoClosure(
    allocator: Allocator,
    pkg_dir: []const u8,
    subdir: []const u8,
    repo_slug_opt: ?[]const u8,
) !?AdaptedPackage {
    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    const clean_sub = std.mem.trim(u8, subdir, "/");
    if (clean_dir.len == 0 or clean_sub.len == 0 or !manifest.isSafeSubdir(clean_sub)) return error.InvalidAdapter;

    var pkg_dir_h = store.Dir.openPath(allocator, clean_dir) catch return error.InvalidAdapter;
    defer pkg_dir_h.close();

    // Only apply when the closure root itself does not carry a top-level `quickpack.yaml`.
    if (try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, manifest.MANIFEST_FILE)) {
        return null;
    }

    const sub_manifest_rel = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_sub, manifest.MANIFEST_FILE });
    defer allocator.free(sub_manifest_rel);
    const sub_yaml = (fsopen.readOptional(allocator, pkg_dir_h.fd, sub_manifest_rel, .{
        .source = .project,
        .max_bytes = manifest.manifest_max_bytes,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        fsopen.Error.IsSymlink, fsopen.Error.PathEscape => return error.PathEscape,
        else => return error.InvalidAdapter,
    }) orelse return null;
    defer allocator.free(sub_yaml);

    var sub_m = manifest.Manifest.parseFromYaml(allocator, sub_yaml) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAdapter,
    };
    defer sub_m.deinit();

    var out_m = manifest.Manifest.initDefault(allocator, sub_m.name) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAdapter,
    };
    errdefer out_m.deinit();

    out_m.has_explicit_name = true;
    if (sub_m.version) |v| {
        out_m.version = try allocator.dupe(u8, v);
        out_m.has_explicit_version = true;
    }
    if (sub_m.description) |d| out_m.description = try allocator.dupe(u8, d);
    if (sub_m.license) |l| out_m.license = try allocator.dupe(u8, l);
    if (sub_m.tag_prefix) |tp| out_m.tag_prefix = try allocator.dupe(u8, tp);
    out_m.package_kind = sub_m.package_kind;
    out_m.publishable = sub_m.publishable;
    out_m.standalone = sub_m.standalone;

    var bit = sub_m.bin.iterator();
    while (bit.next()) |kv| {
        const k = try allocator.dupe(u8, kv.key_ptr.*);
        errdefer allocator.free(k);
        const v = try prefixClosureRelPathAlloc(allocator, clean_sub, kv.value_ptr.*);
        errdefer allocator.free(v);
        try out_m.bin.put(allocator, k, v);
    }

    var epit = sub_m.entrypoints.iterator();
    while (epit.next()) |kv| {
        const k = try allocator.dupe(u8, kv.key_ptr.*);
        errdefer allocator.free(k);
        const ep_lib = try prefixClosureRelPathAlloc(allocator, clean_sub, kv.value_ptr.library);
        errdefer allocator.free(ep_lib);
        const ep_sym = if (kv.value_ptr.symbol) |s| try allocator.dupe(u8, s) else null;
        errdefer if (ep_sym) |s| allocator.free(s);
        const ep_shut = if (kv.value_ptr.shutdown_symbol) |s| try allocator.dupe(u8, s) else null;
        errdefer if (ep_shut) |s| allocator.free(s);
        var ep_build = if (kv.value_ptr.build) |*b| try wrapBuildSpecInSubdir(allocator, clean_sub, b) else null;
        errdefer if (ep_build) |*b| b.deinit(allocator);
        try out_m.entrypoints.put(allocator, k, .{
            .library = ep_lib,
            .symbol = ep_sym,
            .shutdown_symbol = ep_shut,
            .build = ep_build,
        });
    }

    if (sub_m.build_script) |*bs| {
        out_m.build_script = try wrapBuildSpecInSubdir(allocator, clean_sub, bs);
    }

    // Walk `<subdir>` and any bundled same-repo sibling manifests present in `pkg_dir` so
    // bundled same-commit siblings are satisfied in-tree and their external deps are hoisted.
    var visited_subdirs: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var vit = visited_subdirs.keyIterator();
        while (vit.next()) |kp| allocator.free(kp.*);
        visited_subdirs.deinit(allocator);
    }
    var seen_external: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var sit = seen_external.keyIterator();
        while (sit.next()) |kp| allocator.free(kp.*);
        seen_external.deinit(allocator);
    }
    var queue: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (queue.items) |q| allocator.free(q);
        queue.deinit(allocator);
    }
    {
        const root_sub_k = try allocator.dupe(u8, clean_sub);
        errdefer allocator.free(root_sub_k);
        try visited_subdirs.put(allocator, root_sub_k, {});
    }

    var qi: usize = 0;
    while (true) {
        var loaded_sib: ?manifest.Manifest = null;
        defer if (loaded_sib) |*lm| lm.deinit();
        const cur_m: *const manifest.Manifest = if (qi == 0) &sub_m else blk_sib: {
            const sib_sub = queue.items[qi - 1];
            const sib_rel = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ sib_sub, manifest.MANIFEST_FILE });
            defer allocator.free(sib_rel);
            const sib_yaml_opt = fsopen.readOptional(allocator, pkg_dir_h.fd, sib_rel, .{
                .source = .project,
                .max_bytes = manifest.manifest_max_bytes,
            }) catch |err| switch (err) {
                fsopen.Error.OutOfMemory => return error.OutOfMemory,
                fsopen.Error.IsSymlink, fsopen.Error.PathEscape => return error.PathEscape,
                else => return error.InvalidAdapter,
            };
            const sib_yaml = sib_yaml_opt orelse {
                qi += 1;
                if (qi > queue.items.len) break;
                continue;
            };
            defer allocator.free(sib_yaml);
            loaded_sib = manifest.Manifest.parseFromYaml(allocator, sib_yaml) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return error.InvalidAdapter,
            };
            break :blk_sib &loaded_sib.?;
        };

        for (cur_m.deps.items) |*d| {
            const is_bundled_sibling = blk_bs: {
                if (d.source != .github) break :blk_bs false;
                const dr = d.repo orelse break :blk_bs false;
                const rr = repo_slug_opt orelse break :blk_bs false;
                const ds = d.subdir orelse break :blk_bs false;
                if (!std.ascii.eqlIgnoreCase(dr, rr)) break :blk_bs false;
                if (!manifest.isSafeSubdir(ds)) break :blk_bs false;
                const st_opt = fsopen.statOptional(allocator, pkg_dir_h.fd, ds, .{
                    .source = .project,
                    .max_bytes = 0,
                }, .directory) catch |err| switch (err) {
                    fsopen.Error.OutOfMemory => return error.OutOfMemory,
                    fsopen.Error.IsSymlink, fsopen.Error.PathEscape => return error.PathEscape,
                    else => return error.InvalidAdapter,
                };
                break :blk_bs st_opt != null;
            };
            if (is_bundled_sibling) {
                const sib_clean = std.mem.trim(u8, d.subdir.?, "/");
                if (!visited_subdirs.contains(sib_clean)) {
                    {
                        const k_dup = try allocator.dupe(u8, sib_clean);
                        errdefer allocator.free(k_dup);
                        try visited_subdirs.put(allocator, k_dup, {});
                    }
                    const q_dup = try allocator.dupe(u8, sib_clean);
                    errdefer allocator.free(q_dup);
                    try queue.append(allocator, q_dup);
                }
            } else if (!seen_external.contains(d.name)) {
                {
                    const seen_k = try allocator.dupe(u8, d.name);
                    errdefer allocator.free(seen_k);
                    try seen_external.put(allocator, seen_k, {});
                }
                var cloned = try d.clone(allocator);
                errdefer cloned.deinit(allocator);
                try out_m.deps.append(allocator, cloned);
            }
        }

        qi += 1;
        if (qi > queue.items.len) break;
    }

    const yaml = try out_m.serialize(allocator);
    return .{
        .kind = .overlay,
        .manifest = out_m,
        .synthesized_yaml = yaml,
    };
}

/// Inspects `pkg_dir`, applies any explicit `AdapterOverlay` (Tier 2) or ecosystem auto-detection
/// (Tier 3: Cargo, CMake, Zig, Make, HF model, raw asset), and synthesizes a deterministic
/// `Manifest` + YAML ready to write as `.quickpack-adapted.yaml` or `quickpack.yaml`.
pub fn detectAndSynthesize(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    dep_name: []const u8,
    dep_kind: manifest.DepKind,
    overlay_opt: ?*const AdapterOverlay,
) !AdaptedPackage {
    _ = io;
    _ = dep_kind;
    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    if (clean_dir.len == 0) return error.InvalidAdapter;

    var pkg_dir_h = fsopen.openDir(allocator, fsopen.CWD, clean_dir, .{
        .source = .typed,
        .max_bytes = 0,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAdapter,
    };
    defer pkg_dir_h.close();

    // Tier 1: Native `quickpack.yaml` wins when no forced overlay was provided (A01: refuse symlinks/dirs).
    if (overlay_opt == null and try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, manifest.MANIFEST_FILE)) {
        return .{ .kind = .native_quickpack };
    }

    // Tier 3: Auto-detect upstream build/ecosystem markers in `pkg_dir`.
    var detected_kind: AdapterKind = .raw_asset;
    var pkg_name_owned: ?[]u8 = null;
    defer if (pkg_name_owned) |s| allocator.free(s);
    var version_owned: ?[]u8 = null;
    defer if (version_owned) |s| allocator.free(s);
    var lang_owned: ?[]u8 = null;
    defer if (lang_owned) |s| allocator.free(s);
    var build_owned: ?[]u8 = null;
    defer if (build_owned) |s| allocator.free(s);
    var lib_owned: ?[]u8 = null;
    defer if (lib_owned) |s| allocator.free(s);
    var sym_owned: ?[]u8 = null;
    defer if (sym_owned) |s| allocator.free(s);
    var shut_owned: ?[]u8 = null;
    defer if (shut_owned) |s| allocator.free(s);
    var inc_owned: ?[]u8 = null;
    defer if (inc_owned) |s| allocator.free(s);
    var hdr_owned: ?[]u8 = null;
    defer if (hdr_owned) |s| allocator.free(s);
    var shim_owned: ?[]u8 = null;
    defer if (shim_owned) |s| allocator.free(s);

    const fallback_base = if (dep_name.len > 0 and manifest.isSafeName(dep_name))
        dep_name
    else blk_b: {
        const b = if (std.mem.lastIndexOfScalar(u8, clean_dir, '/')) |idx| clean_dir[idx + 1 ..] else clean_dir;
        break :blk_b if (manifest.isSafeName(b)) b else "external_pkg";
    };

    const lib_ext = manifest.LIB_EXT_PLACEHOLDER;

    if (acceptsMarker(overlay_opt, .cargo) and
        try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, "Cargo.toml"))
    {
        detected_kind = .cargo;
        const cargo_txt = fsopen.readAlloc(allocator, pkg_dir_h.fd, "Cargo.toml", .{
            .source = .project,
            .max_bytes = manifest.manifest_max_bytes,
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidAdapter,
        };
        defer allocator.free(cargo_txt);
        var cmeta = try parseCargoToml(allocator, cargo_txt);
        defer cmeta.deinit(allocator);
        const raw_crate = cmeta.lib_name orelse cmeta.pkg_name orelse fallback_base;
        const crate_snake = try toSnakeLibNameAlloc(allocator, raw_crate);
        defer allocator.free(crate_snake);
        const ext = if (cmeta.has_staticlib and !cmeta.has_cdylib and !cmeta.has_dylib) ".a" else lib_ext;

        if (cmeta.pkg_name) |pn| {
            if (manifest.isSafeName(pn)) pkg_name_owned = try allocator.dupe(u8, pn);
        }
        if (cmeta.version) |v| {
            if (semver.Version.parse(v)) |pv| {
                version_owned = try pv.formatAlloc(allocator);
            } else |_| {}
        }
        lang_owned = try allocator.dupe(u8, "rust");
        build_owned = try allocator.dupe(u8, "cargo build --release");
        lib_owned = try std.fmt.allocPrint(allocator, "target/release/lib{s}{s}", .{ crate_snake, ext });
    } else if (acceptsMarker(overlay_opt, .cmake) and
        try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, "CMakeLists.txt"))
    {
        detected_kind = .cmake;
        var cm: CmakeMeta = .{};
        defer cm.deinit(allocator);
        const cm_txt_opt = fsopen.readOptional(allocator, pkg_dir_h.fd, "CMakeLists.txt", .{
            .source = .project,
            .max_bytes = manifest.manifest_max_bytes,
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidAdapter,
        };
        if (cm_txt_opt) |cm_txt| {
            defer allocator.free(cm_txt);
            cm = try parseCmakeProject(allocator, cm_txt);
        }
        const raw_name = cm.name orelse fallback_base;
        const snake = try toSnakeLibNameAlloc(allocator, raw_name);
        defer allocator.free(snake);
        if (cm.name) |cn| pkg_name_owned = try allocator.dupe(u8, cn);
        if (cm.version) |cv| version_owned = try allocator.dupe(u8, cv);
        lang_owned = try allocator.dupe(u8, "cpp");
        build_owned = try allocator.dupe(u8, "cmake -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build");
        lib_owned = try std.fmt.allocPrint(allocator, "build/lib{s}{s}", .{ snake, lib_ext });
    } else if (acceptsMarker(overlay_opt, .zig_pkg) and
        (try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, "build.zig") or
            try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, "build.zig.zon")))
    {
        detected_kind = .zig_pkg;
        var zm: ZigZonMeta = .{};
        defer zm.deinit(allocator);
        const zon_txt_opt = fsopen.readOptional(allocator, pkg_dir_h.fd, "build.zig.zon", .{
            .source = .project,
            .max_bytes = manifest.manifest_max_bytes,
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidAdapter,
        };
        if (zon_txt_opt) |zon_txt| {
            defer allocator.free(zon_txt);
            zm = try parseZigZon(allocator, zon_txt);
        }
        const raw_name = zm.name orelse fallback_base;
        const snake = try toSnakeLibNameAlloc(allocator, raw_name);
        defer allocator.free(snake);
        if (zm.name) |zn| pkg_name_owned = try allocator.dupe(u8, zn);
        if (zm.version) |zv| version_owned = try allocator.dupe(u8, zv);
        lang_owned = try allocator.dupe(u8, "zig");
        build_owned = try allocator.dupe(u8, "zig build -Doptimize=ReleaseFast");
        lib_owned = try std.fmt.allocPrint(allocator, "zig-out/lib/lib{s}{s}", .{ snake, lib_ext });
    } else if (acceptsMarker(overlay_opt, .make) and
        (try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, "Makefile") or
            try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, "GNUmakefile")))
    {
        detected_kind = .make;
        const snake = try toSnakeLibNameAlloc(allocator, fallback_base);
        defer allocator.free(snake);
        lang_owned = try allocator.dupe(u8, "c");
        build_owned = try allocator.dupe(u8, "make");
        lib_owned = try std.fmt.allocPrint(allocator, "lib{s}{s}", .{ snake, lib_ext });
    } else if (acceptsMarker(overlay_opt, .hf_model) and
        try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, "config.json") and
        (try hasRegularMarker(allocator, pkg_dir_h.fd, clean_dir, "tokenizer.json") or dirHasWeightFile(allocator, pkg_dir_h.fd)))
    {
        detected_kind = .hf_model;
    }

    // Tier 2: Apply explicit `AdapterOverlay` overrides if supplied.
    var final_kind = detected_kind;
    if (overlay_opt) |ov| {
        if (ov.kind) |k_str| {
            final_kind = AdapterKind.fromString(k_str) orelse .overlay;
        } else {
            final_kind = .overlay;
        }
        if (ov.language) |l| {
            const d = try allocator.dupe(u8, l);
            if (lang_owned) |old| allocator.free(old);
            lang_owned = d;
        }
        if (ov.build) |b| {
            const d = try allocator.dupe(u8, b);
            if (build_owned) |old| allocator.free(old);
            build_owned = d;
        }
        if (ov.library) |lib| {
            if (!manifest.isSafeRelPath(lib)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, lib);
            if (lib_owned) |old| allocator.free(old);
            lib_owned = d;
        }
        if (ov.symbol) |sym| {
            if (!manifest.isSafeCIdent(sym)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, sym);
            if (sym_owned) |old| allocator.free(old);
            sym_owned = d;
        }
        if (ov.shutdown_symbol) |sh| {
            if (!manifest.isSafeCIdent(sh)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, sh);
            if (shut_owned) |old| allocator.free(old);
            shut_owned = d;
        }
        if (ov.include != null or ov.header != null) {
            if (ov.include) |inc| {
                if (!manifest.isSafeRelPath(inc)) return error.InvalidAdapter;
                try AdapterOverlay.validateOverlayFieldDir(allocator, pkg_dir_h.fd, inc);
                const d = try allocator.dupe(u8, inc);
                if (inc_owned) |old| allocator.free(old);
                inc_owned = d;
            }
            if (ov.header) |hdr| {
                if (!manifest.isSafeRelPath(hdr)) return error.InvalidAdapter;
                try AdapterOverlay.validateOverlayFieldFile(allocator, pkg_dir_h.fd, hdr, adapter_max_bytes);
                const d = try allocator.dupe(u8, hdr);
                if (hdr_owned) |old| allocator.free(old);
                hdr_owned = d;
            }
        }
        if (ov.shim) |sh| {
            if (!manifest.isSafeRelPath(sh)) return error.InvalidAdapter;
            const d = try allocator.dupe(u8, sh);
            if (shim_owned) |old| allocator.free(old);
            shim_owned = d;
        }
    }

    // Build synthesized deterministic `Manifest`.
    const final_name = if (dep_name.len > 0 and manifest.isSafeName(dep_name))
        dep_name
    else
        (pkg_name_owned orelse fallback_base);

    var synth: manifest.Manifest = blk_m: {
        const n_dup = try allocator.dupe(u8, final_name);
        errdefer allocator.free(n_dup);
        const v_dup = if (version_owned) |v| try allocator.dupe(u8, v) else null;
        break :blk_m .{
            .allocator = allocator,
            .name = n_dup,
            .version = v_dup,
        };
    };
    errdefer synth.deinit();

    // Informative description capturing adapter provenance (kind, language, include, header).
    synth.description = blk_desc: {
        var desc_aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer desc_aw.deinit();
        const dw = &desc_aw.writer;
        try dw.print("Synthesized by quickpack adapter (adapter={s}", .{final_kind.asString()});
        if (lang_owned) |l| try dw.print(", language={s}", .{l});
        if (inc_owned) |inc| try dw.print(", include={s}", .{inc});
        if (hdr_owned) |hdr| try dw.print(", header={s}", .{hdr});
        try dw.writeByte(')');
        break :blk_desc try desc_aw.toOwnedSlice();
    };

    // Synthesize `default` entrypoint whenever a library path is known (code packages / overlays).
    if (lib_owned) |lib_path| {
        const ep_key = try allocator.dupe(u8, "default");
        errdefer allocator.free(ep_key);
        var ep_spec: manifest.EntrypointSpec = blk_ep: {
            const lib_d = try allocator.dupe(u8, lib_path);
            errdefer allocator.free(lib_d);
            const sym_d = if (sym_owned) |s| try allocator.dupe(u8, s) else null;
            errdefer if (sym_d) |s| allocator.free(s);
            const shut_d = if (shut_owned) |sh| try allocator.dupe(u8, sh) else null;
            errdefer if (shut_d) |sh| allocator.free(sh);
            const bld_d = if (build_owned) |b| try manifest.BuildSpec.fromShellAlloc(allocator, b) else null;
            break :blk_ep .{
                .library = lib_d,
                .symbol = sym_d,
                .shutdown_symbol = shut_d,
                .build = bld_d,
            };
        };
        errdefer ep_spec.deinit(allocator);
        try synth.entrypoints.put(allocator, ep_key, ep_spec);
    }

    // Merge explicit per-endpoint `entrypoints:` and `extra_deps` from `overlay_opt`.
    if (overlay_opt) |ov| {
        var ep_it = ov.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            if (synth.entrypoints.getPtr(kv.key_ptr.*)) |existing_ep| {
                const cloned = try kv.value_ptr.clone(allocator);
                existing_ep.deinit(allocator);
                existing_ep.* = cloned;
            } else {
                const k_dup = try allocator.dupe(u8, kv.key_ptr.*);
                errdefer allocator.free(k_dup);
                var spec_dup = try kv.value_ptr.clone(allocator);
                errdefer spec_dup.deinit(allocator);
                try synth.entrypoints.put(allocator, k_dup, spec_dup);
            }
        }
        if (ov.extra_deps.items.len > 0) {
            const ed_order = try ov.sortedExtraDepIndices(allocator);
            defer allocator.free(ed_order);
            for (ed_order) |idx| {
                const ed = &ov.extra_deps.items[idx];
                var ds = try ed.toDepSpec(allocator);
                errdefer ds.deinit(allocator);
                try synth.deps.append(allocator, ds);
            }
        }
    }

    // Read declared root license label so synthesized manifests carry `package.license`
    // without running the publish-time license gate. Do NOT promote a weaker README.md
    // frontmatter license into `.quickpack-adapted.yaml`, so `qpk licenses` and `qpk notices`
    // continue reporting it as `(from README.md)`.
    var decl_lic = try license.declaredLicenseAt(allocator, clean_dir);
    defer decl_lic.deinit();
    if (decl_lic.primary != null and !decl_lic.primary_from_readme) {
        synth.license = try allocator.dupe(u8, decl_lic.primary.?);
    }

    const yaml_out = try synth.serialize(allocator);
    errdefer allocator.free(yaml_out);

    const out_lang = if (lang_owned) |s| try allocator.dupe(u8, s) else null;
    errdefer if (out_lang) |s| allocator.free(s);
    const out_inc = if (inc_owned) |s| try allocator.dupe(u8, s) else null;
    errdefer if (out_inc) |s| allocator.free(s);
    const out_hdr = if (hdr_owned) |s| try allocator.dupe(u8, s) else null;
    errdefer if (out_hdr) |s| allocator.free(s);
    const out_shim = if (shim_owned) |s| try allocator.dupe(u8, s) else null;

    return .{
        .kind = final_kind,
        .language = out_lang,
        .include = out_inc,
        .header = out_hdr,
        .shim = out_shim,
        .manifest = synth,
        .synthesized_yaml = yaml_out,
    };
}

/// Persists `adapted.synthesized_yaml` to `<pkg_dir>/.quickpack-adapted.yaml`.
pub fn writeAdaptedManifest(allocator: Allocator, io: std.Io, pkg_dir: []const u8, adapted: *const AdaptedPackage) !void {
    _ = io;
    const data = adapted.synthesized_yaml orelse return;
    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    var d = try fsopen.openDir(allocator, fsopen.CWD, clean_dir, .{ .source = .typed, .max_bytes = 0 });
    defer d.close();
    try fsopen.replaceFile(allocator, d.fd, ADAPTED_MANIFEST_FILE, data, .{
        .source = .project,
        .max_bytes = 0,
    });
}

/// Persists `adapted.synthesized_yaml` to `<pkg_dir>/quickpack.yaml` (used by `qpk adapt <dir> --write`).
pub fn writeStandaloneManifest(allocator: Allocator, io: std.Io, pkg_dir: []const u8, adapted: *const AdaptedPackage) !void {
    _ = io;
    const data = adapted.synthesized_yaml orelse return;
    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    var d = try fsopen.openDir(allocator, fsopen.CWD, clean_dir, .{ .source = .typed, .max_bytes = 0 });
    defer d.close();
    try fsopen.replaceFile(allocator, d.fd, manifest.MANIFEST_FILE, data, .{
        .source = .project,
        .max_bytes = 0,
    });
}

test "external adapter rejects device recipes and malformed wrappers" {
    const a = std.testing.allocator;
    try std.testing.expectError(error.InvalidAdapter, AdapterOverlay.parseFromYaml(a, "adapter: invalid\n"));
    try std.testing.expectError(error.InvalidAdapter, AdapterOverlay.parseFromYaml(a, "recipe:\n  name: device\ntarget:\n  endpoint: metal\n"));
}

test "explicit source overlays suppress unrelated build markers" {
    var raw = try AdapterOverlay.parseFromYaml(std.testing.allocator, "adapter:\n  kind: raw_asset\n  include: src\n");
    defer raw.deinit(std.testing.allocator);
    try std.testing.expect(!acceptsMarker(&raw, .make));
    try std.testing.expect(!acceptsMarker(&raw, .zig_pkg));
    var cmake = try AdapterOverlay.parseFromYaml(std.testing.allocator, "kind: cmake\n");
    defer cmake.deinit(std.testing.allocator);
    try std.testing.expect(!acceptsMarker(&cmake, .cargo));
    try std.testing.expect(acceptsMarker(&cmake, .cmake));
    try std.testing.expect(acceptsMarker(null, .cargo));
}

test "loadTypedOverlayFile allows /abs, ../, and symlinks while enforcing .field on overlay contents" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const rel_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(rel_root);
    var abs_buf: [std.posix.PATH_MAX]u8 = undefined;
    const abs_len = try std.Io.Dir.cwd().realPathFile(io, rel_root, &abs_buf);
    const abs_root = abs_buf[0..abs_len];

    try tmp.dir.createDirPath(io, "overlays/shims");
    try tmp.dir.createDirPath(io, "outside");
    try tmp.dir.createDirPath(io, "work/sub");
    try tmp.dir.createDirPath(io, "upstream/include");
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/secret.c", .data = "int secret(void) { return 0; }\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "outside/secret.h", .data = "int secret(void);\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "overlays/shims/good.c", .data = "int ok(void) { return 0; }\n" });
    try tmp.dir.symLink(io, "../../outside/secret.c", "overlays/shims/bad_leaf.c", .{});
    try tmp.dir.symLink(io, "../outside", "overlays/sym_shims", .{});
    try tmp.dir.writeFile(io, .{ .sub_path = "upstream/LICENSE", .data = "MIT License\nPermission is hereby granted, free of charge, without restriction.\n" });
    try tmp.dir.symLink(io, "../../outside/secret.h", "upstream/include/sym.h", .{});
    try tmp.dir.symLink(io, "../outside", "upstream/sym_inc", .{});

    try tmp.dir.writeFile(io, .{
        .sub_path = "overlays/ok.yaml",
        .data = "adapter:\n  kind: overlay\n  language: c\n  include: include\n  shim: shims/good.c\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "overlays/bad-leaf-shim.yaml",
        .data = "adapter:\n  kind: overlay\n  language: c\n  shim: shims/bad_leaf.c\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "overlays/bad-dir-shim.yaml",
        .data = "adapter:\n  kind: overlay\n  language: c\n  shim: sym_shims/secret.c\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "overlays/bad-escape-shim.yaml",
        .data = "adapter:\n  kind: overlay\n  language: c\n  shim: ../outside/secret.c\n",
    });
    try tmp.dir.symLink(io, "overlays/ok.yaml", "link-ok.yaml", .{});
    try tmp.dir.symLink(io, "overlays", "link-dir", .{});

    // 1. Operator-typed `--overlay` accepts `/abs`, `..` traversal, leaf symlink, and symlinked dir.
    const abs_ok = try std.fmt.allocPrint(a, "{s}/overlays/ok.yaml", .{abs_root});
    defer a.free(abs_ok);
    const dotdot_ok = try std.fmt.allocPrint(a, "{s}/work/sub/../../overlays/ok.yaml", .{rel_root});
    defer a.free(dotdot_ok);
    const leaf_sym_ok = try std.fmt.allocPrint(a, "{s}/link-ok.yaml", .{rel_root});
    defer a.free(leaf_sym_ok);
    const dir_sym_ok = try std.fmt.allocPrint(a, "{s}/link-dir/ok.yaml", .{rel_root});
    defer a.free(dir_sym_ok);

    for ([_][]const u8{ abs_ok, dotdot_ok, leaf_sym_ok, dir_sym_ok }) |candidate| {
        var ov = try AdapterOverlay.loadTypedOverlayFile(a, candidate);
        defer ov.deinit(a);
        try std.testing.expectEqualStrings("c", ov.language.?);
        try std.testing.expectEqualStrings("shims/good.c", ov.shim.?);
    }

    // 2. Content-derived `loadOverlayFile` (`.field`) STILL refuses `/abs`, `..`, and symlinks.
    try std.testing.expectError(error.InvalidAdapter, AdapterOverlay.loadOverlayFile(a, io, abs_ok));
    try std.testing.expectError(error.InvalidAdapter, AdapterOverlay.loadOverlayFile(a, io, dotdot_ok));
    try std.testing.expectError(error.PathEscape, AdapterOverlay.loadOverlayFile(a, io, leaf_sym_ok));
    try std.testing.expectError(error.PathEscape, AdapterOverlay.loadOverlayFile(a, io, dir_sym_ok));

    // 3. Content-derived `shim:` lexical traversal (`..`) is still refused at parse time,
    //    while unread symlinks at `shim:` inside the overlay directory do not falsely refuse
    //    `loadTypedOverlayFile` (install reads `shim:` from the project dir through `patchsrc`).
    const abs_bad_leaf = try std.fmt.allocPrint(a, "{s}/overlays/bad-leaf-shim.yaml", .{abs_root});
    defer a.free(abs_bad_leaf);
    const abs_bad_dir = try std.fmt.allocPrint(a, "{s}/overlays/bad-dir-shim.yaml", .{abs_root});
    defer a.free(abs_bad_dir);
    const abs_bad_esc = try std.fmt.allocPrint(a, "{s}/overlays/bad-escape-shim.yaml", .{abs_root});
    defer a.free(abs_bad_esc);
    {
        var ov_unread_leaf = try AdapterOverlay.loadTypedOverlayFile(a, abs_bad_leaf);
        defer ov_unread_leaf.deinit(a);
        try std.testing.expectEqualStrings("shims/bad_leaf.c", ov_unread_leaf.shim.?);
    }
    {
        var ov_unread_dir = try AdapterOverlay.loadTypedOverlayFile(a, abs_bad_dir);
        defer ov_unread_dir.deinit(a);
        try std.testing.expectEqualStrings("sym_shims/secret.c", ov_unread_dir.shim.?);
    }
    try std.testing.expectError(error.InvalidAdapter, AdapterOverlay.loadTypedOverlayFile(a, abs_bad_esc));

    // 4. Content-derived `header:` and `include:` inside an overlay are refused when symlinked
    //    inside `pkg_dir`, while an unread symlink at `shim:` inside `pkg_dir` does not block
    //    `detectAndSynthesize` (`shim:` is anchored to the project dir, not `pkg_dir`).
    try tmp.dir.createDirPath(io, "upstream/patches");
    try tmp.dir.symLink(io, "../../outside/secret.c", "upstream/patches/ov.txt", .{});
    const up_dir = try std.fmt.allocPrint(a, "{s}/upstream", .{rel_root});
    defer a.free(up_dir);
    var bad_hdr_ov = try AdapterOverlay.parseFromYaml(a, "adapter:\n  kind: raw_asset\n  header: include/sym.h\n");
    defer bad_hdr_ov.deinit(a);
    try std.testing.expectError(error.PathEscape, detectAndSynthesize(a, io, up_dir, "demo", .lib, &bad_hdr_ov));

    var bad_inc_ov = try AdapterOverlay.parseFromYaml(a, "adapter:\n  kind: raw_asset\n  include: sym_inc\n");
    defer bad_inc_ov.deinit(a);
    try std.testing.expectError(error.PathEscape, detectAndSynthesize(a, io, up_dir, "demo", .lib, &bad_inc_ov));

    var pkg_shim_ov = try AdapterOverlay.parseFromYaml(a, "adapter:\n  kind: overlay\n  language: c\n  shim: patches/ov.txt\n");
    defer pkg_shim_ov.deinit(a);
    var synth_pkg_shim = try detectAndSynthesize(a, io, up_dir, "demo", .lib, &pkg_shim_ov);
    defer synth_pkg_shim.deinit(a);
    try std.testing.expectEqualStrings("patches/ov.txt", synth_pkg_shim.shim.?);
}

// Generic overlays augment detection. Specific adapters select their own ecosystem,
// including raw assets in trees that also contain developer build scripts.
fn acceptsMarker(overlay: ?*const AdapterOverlay, marker: AdapterKind) bool {
    const ov = overlay orelse return true;
    const name = ov.kind orelse return true;
    const kind = AdapterKind.fromString(name) orelse return false;
    return kind == .overlay or kind == marker;
}

test "error-path: prefixClosureRelPathAlloc, wrapBuildCommandInSubdir, wrapBuildSpecInSubdir, synthesizeFromMonorepoClosure" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    try tmp.dir.createDirPath(io, "packages/app");
    try tmp.dir.createDirPath(io, "packages/sib");
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/app/quickpack.yaml",
        .data =
        \\package:
        \\  name: demo-app
        \\  version: 0.1.0
        \\  license: Apache-2.0
        \\bin:
        \\  demo: zig-out/bin/demo
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libdemo{ext}
        \\    build: zig build -Doptimize=ReleaseFast
        \\scripts:
        \\  build: zig build -Doptimize=ReleaseFast
        \\libs:
        \\  sib:
        \\    source: github
        \\    repo: acme/mono
        \\    subdir: packages/sib
        \\    version: "^0.1.0"
        \\
        ,
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/sib/quickpack.yaml",
        .data =
        \\package:
        \\  name: sib
        \\  version: 0.1.0
        \\  standalone: false
        \\  license: Apache-2.0
        \\libs:
        \\  extdep:
        \\    source: github
        \\    repo: other/ext
        \\    rev: "1111111111111111111111111111111111111111"
        \\
        ,
    });

    var res_opt = try synthesizeFromMonorepoClosure(a, tmp_abs, "packages/app", "acme/mono");
    try std.testing.expect(res_opt != null);
    defer res_opt.?.deinit(a);
    const m = &res_opt.?.manifest.?;
    try std.testing.expectEqualStrings("demo-app", m.name);
    try std.testing.expectEqualStrings("packages/app/zig-out/bin/demo", m.bin.get("demo").?);
    try std.testing.expectEqual(@as(usize, 1), m.deps.items.len);
    try std.testing.expectEqualStrings("extdep", m.deps.items[0].name);

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, root_dir: []const u8) !void {
            const pref = try prefixClosureRelPathAlloc(alloc, "packages/app", "zig-out/bin/demo");
            alloc.free(pref);
            const raw_bc: manifest.BuildCommand = .{ .shell = @constCast("zig build") };
            var wrapped_bc = try wrapBuildCommandInSubdir(alloc, "packages/app", &raw_bc);
            wrapped_bc.deinit(alloc);
            const raw_bs: manifest.BuildSpec = .{ .direct = raw_bc };
            var wrapped_bs = try wrapBuildSpecInSubdir(alloc, "packages/app", &raw_bs);
            wrapped_bs.deinit(alloc);
            var r = try synthesizeFromMonorepoClosure(alloc, root_dir, "packages/app", "acme/mono");
            if (r) |*ad| ad.deinit(alloc);
        }
    }.body, .{tmp_abs});
    try std.testing.expect(runs >= 4);
}
