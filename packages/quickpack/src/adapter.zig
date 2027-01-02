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
const qsyaml = @import("qsyaml");
const bin_links = @import("bin_links.zig");
const declaration = @import("declaration.zig");
const manifest = @import("manifest.zig");
const patchsrc = @import("patchsrc.zig");
const semver = @import("semver.zig");
const license = @import("license.zig");
const toml = @import("toml.zig");

const Allocator = std.mem.Allocator;

pub const adapter_max_bytes: usize = 2 * 1024 * 1024;
pub const ADAPTER_SCHEMA_VERSION: u32 = 1;
/// Raise it when `detectAndSynthesize` writes another file for the same source. The shared store then
/// does not reuse what an older one wrote.
pub const ADAPTER_REVISION: u32 = 1;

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

pub const EXTRA_DEP_KEYS = [_][]const u8{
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
    "files",
    "entrypoints",
};

pub const ADAPTED_MANIFEST_FILE = ".quickpack-adapted.yaml";

pub const AdapterKind = enum {
    native_quickpack,
    monorepo_closure,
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
            .monorepo_closure => "monorepo_closure",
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
        if (std.mem.eql(u8, s, "monorepo_closure")) return .monorepo_closure;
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

fn parseExtraDepFromMap(a: Allocator, dep_name: []const u8, dmap: *const qsyaml.Map) !manifest.DepSpec {
    try manifest.refuseLoginIn(dep_name, dmap, null);
    dmap.expectOnly(&EXTRA_DEP_KEYS, null) catch return error.InvalidAdapter;
    var kind: manifest.DepKind = .lib;
    if (dmap.getOptionalString("kind", null) catch return error.InvalidAdapter) |ks| {
        kind = manifest.DepKind.fromString(ks) orelse return error.InvalidAdapter;
    }

    var ed: manifest.DepSpec = blk_ed: {
        if (dmap.getOptionalString("source", null) catch return error.InvalidSource) |ss| {
            if (manifest.SourceKind.fromString(ss)) |sk| {
                break :blk_ed .{
                    .name = try a.dupe(u8, dep_name),
                    .kind = kind,
                    .source = sk,
                };
            }
            if (manifest.looksLikeShorthandSpec(ss)) {
                break :blk_ed try manifest.parseShorthandSpec(a, ss, dep_name, kind);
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
    try manifest.applyExplicitSelectors(a, &ed.version, &ed.rev, &ed.ref_from_default, explicit_version, null, explicit_rev);
    if (dmap.getOptionalString("sha256", null) catch return error.InvalidAdapter) |s| {
        const d = try a.dupe(u8, s);
        if (ed.sha256) |old| a.free(old);
        ed.sha256 = d;
    }
    if (dmap.getOptionalString("build", null) catch return error.InvalidAdapter) |s| {
        const d = try manifest.BuildSpec.fromShellAlloc(a, s);
        if (ed.build_cmd) |*old| old.deinit(a);
        ed.build_cmd = d;
    }
    if (dmap.getOptionalList("files", null) catch return error.InvalidAdapter) |list| try manifest.replaceFiles(a, list, &ed.files);
    if (dmap.getOptionalMap("entrypoints", null) catch return error.InvalidEntrypoint) |map| try manifest.replaceEntrypoints(a, map, &ed.entrypoints);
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
    extra_deps: std.ArrayListUnmanaged(manifest.DepSpec) = .empty,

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

    pub fn namesLocalFolder(self: *const AdapterOverlay) bool {
        for (self.extra_deps.items) |*ed| if (ed.source == .path) return true;
        return false;
    }

    /// Returns indices into `self.extra_deps` sorted by name. The names are the
    /// keys of one map, so each is there once. Shared by serialization, synthesis, and `baseIdentityDigest`.
    pub fn sortedExtraDepIndices(self: *const AdapterOverlay, a: Allocator) Allocator.Error![]usize {
        const order = try a.alloc(usize, self.extra_deps.items.len);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, self.extra_deps.items, struct {
            fn lessThan(items: []const manifest.DepSpec, x: usize, y: usize) bool {
                return std.mem.lessThan(u8, items[x].name, items[y].name);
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
            if (manifest.hasGitMetadataSegment(s)) return error.GitMetadataPath;
            if (!manifest.isSafeSubdir(s)) return error.InvalidAdapter;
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
                            var ed = try manifest.parseShorthandSpec(a, shorthand, dep_name, .lib);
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
        return loadOverlayFileInDir(a, fsopen.CWD, overlay_path);
    }

    /// `loadOverlayFile` for the project in the folder `project_fd`.
    pub fn loadOverlayFileInDir(a: Allocator, project_fd: fsopen.Fd, overlay_path: []const u8) !AdapterOverlay {
        var src = patchsrc.readWithMax(a, project_fd, overlay_path, adapter_max_bytes) catch |err| switch (err) {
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

    pub fn serializeInto(self: *const AdapterOverlay, w: *std.Io.Writer, a: Allocator, base_indent: []const u8, use: manifest.TextUse) !void {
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
            try manifest.writeSortedEntrypoints(w, a, &self.entrypoints, ep_indent, use);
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
                const indent = try std.fmt.allocPrint(a, "{s}      ", .{base_indent});
                defer a.free(indent);
                if (ed.build_cmd) |*bc| try bc.writeYamlField(w, indent, "build", use);
                if (ed.files.items.len > 0) {
                    try w.print("{s}files:\n", .{indent});
                    try manifest.writeConstStringListSorted(w, a, ed.files.items, indent);
                }
                if (ed.entrypoints.count() > 0) {
                    try w.print("{s}entrypoints:\n", .{indent});
                    try manifest.writeSortedEntrypoints(w, a, &ed.entrypoints, indent, use);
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
    /// The files and folders that Zig keeps when it fetches the package. "" is the whole folder.
    paths: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *ZigZonMeta, a: Allocator) void {
        if (self.name) |s| a.free(s);
        if (self.version) |s| a.free(s);
        for (self.paths.items) |s| a.free(s);
        self.paths.deinit(a);
    }

    /// True if a fetch by Zig keeps the file `rel`.
    pub fn keeps(self: *const ZigZonMeta, rel: []const u8) bool {
        for (self.paths.items) |raw| {
            const p = std.mem.trimEnd(u8, raw, "/");
            if (p.len == 0 or std.mem.eql(u8, p, ".") or std.mem.eql(u8, p, rel)) return true;
            if (rel.len > p.len and rel[p.len] == '/' and std.mem.startsWith(u8, rel, p)) return true;
        }
        return false;
    }
};

/// Parses top-level `.name` (enum literal or string literal), `.version` and `.paths` from `build.zig.zon`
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
                } else if (std.mem.eql(u8, fname, "paths") and meta.paths.items.len == 0) {
                    const list = switch (val_node) {
                        .array_literal => |range| range,
                        else => continue,
                    };
                    for (0..list.len) |i| switch (list.at(@intCast(i)).get(&zoir)) {
                        .string_literal => |s| {
                            const path = try a.dupe(u8, s);
                            errdefer a.free(path);
                            try meta.paths.append(a, path);
                        },
                        else => {},
                    };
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
                var ds = try ed.clone(allocator);
                // As it reads back from the generated manifest.
                ds.ref_from_default = false;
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

/// The only writer of the text that says in which folder of a closure a command runs.
/// `splitSubdirCmdAlloc` is the only reader. The text is part of locks and build approvals, so it
/// must not change; a manifest field can replace it the next time the lock format changes.
fn wrapShellCmdForSubdirAlloc(a: Allocator, subdir: []const u8, cmd: []const u8) Allocator.Error![]u8 {
    const quoted = try bin_links.shSingleQuoteAlloc(a, subdir);
    defer a.free(quoted);
    return std.fmt.allocPrint(a, "cd {s} && {s}", .{ quoted, cmd });
}

pub const SubdirCmd = struct {
    /// Owned.
    subdir: []u8,
    /// Points into the text that was split.
    cmd: []const u8,
};

/// Reads back what `wrapShellCmdForSubdirAlloc` wrote. Null for text that does not have this form.
/// The subfolder is as written: the caller refuses one that is not a folder of the package.
pub fn splitSubdirCmdAlloc(a: Allocator, text: []const u8) Allocator.Error!?SubdirCmd {
    const start = "cd '";
    const quote_in_name = "'\\''";
    const end = "' && ";
    if (!std.mem.startsWith(u8, text, start)) return null;
    var subdir: std.ArrayListUnmanaged(u8) = .empty;
    defer subdir.deinit(a);
    var i: usize = start.len;
    while (i < text.len) {
        if (text[i] != '\'') {
            try subdir.append(a, text[i]);
            i += 1;
        } else if (std.mem.startsWith(u8, text[i..], quote_in_name)) {
            try subdir.append(a, '\'');
            i += quote_in_name.len;
        } else break;
    }
    if (!std.mem.startsWith(u8, text[i..], end)) return null;
    return .{ .subdir = try subdir.toOwnedSlice(a), .cmd = text[i + end.len ..] };
}

// The reader takes back exactly what the writer wrote.
test "error-path: splitSubdirCmdAlloc" {
    const gpa = std.testing.allocator;
    for ([_][2][]const u8{
        .{ "packages/subpkg", "zig 'build' '-Dname=it'\\''s'" },
        .{ "packages/it's a 'lib'", "make a && cd 'b' && make c || true" },
        .{ "a && b' && c", "make 'x y' &&\nmake z\n" },
        .{ "line\nbreak", "\n" },
        .{ "../x", "cd 'y' && make" },
        .{ "'", "" },
        .{ "", "make" },
    }) |case| {
        const text = try wrapShellCmdForSubdirAlloc(gpa, case[0], case[1]);
        defer gpa.free(text);
        const got = (try splitSubdirCmdAlloc(gpa, text)) orelse return error.TestUnexpectedResult;
        defer gpa.free(got.subdir);
        try std.testing.expectEqualStrings(case[0], got.subdir);
        try std.testing.expectEqualStrings(case[1], got.cmd);
    }
    for ([_][]const u8{
        "",
        "zig build",
        "cd packages/x && make",
        "cd 'packages/x'",
        "cd 'packages/x",
        "cd 'packages/x'; make",
        "cd 'packages/x'/y && make",
        "cd 'packages/x'  && make",
        " cd 'packages/x' && make",
    }) |text| try std.testing.expect((try splitSubdirCmdAlloc(gpa, text)) == null);

    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            const got = (try splitSubdirCmdAlloc(a, "cd 'packages/it'\\''s' && make")) orelse return error.TestUnexpectedResult;
            a.free(got.subdir);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

fn wrapBuildCommandForSubdirAlloc(a: Allocator, subdir: []const u8, bc: *const manifest.BuildCommand) Allocator.Error!manifest.BuildCommand {
    switch (bc.*) {
        .shell => |s| return .{ .shell = try wrapShellCmdForSubdirAlloc(a, subdir, s) },
        .exec => |args| {
            var cmd: std.ArrayListUnmanaged(u8) = .empty;
            defer cmd.deinit(a);
            for (args, 0..) |arg, idx| {
                if (idx > 0) try cmd.append(a, ' ');
                // Unquoted. This text is part of each saved build approval, so it must not change.
                if (idx == 0 and std.mem.eql(u8, arg, "zig")) {
                    try cmd.appendSlice(a, "zig");
                    continue;
                }
                const quoted = try bin_links.shSingleQuoteAlloc(a, arg);
                defer a.free(quoted);
                try cmd.appendSlice(a, quoted);
            }
            return .{ .shell = try wrapShellCmdForSubdirAlloc(a, subdir, cmd.items) };
        },
    }
}

fn wrapBuildSpecForSubdirAlloc(a: Allocator, subdir: []const u8, bs: *const manifest.BuildSpec) Allocator.Error!manifest.BuildSpec {
    return switch (bs.*) {
        .direct => |*c| .{ .direct = try wrapBuildCommandForSubdirAlloc(a, subdir, c) },
        .by_os => |*m| blk: {
            var out: manifest.BuildSpec.OsMap = .{};
            errdefer {
                if (out.macos) |*c| c.deinit(a);
                if (out.linux) |*c| c.deinit(a);
                if (out.default) |*c| c.deinit(a);
            }
            if (m.macos) |*c| out.macos = try wrapBuildCommandForSubdirAlloc(a, subdir, c);
            if (m.linux) |*c| out.linux = try wrapBuildCommandForSubdirAlloc(a, subdir, c);
            if (m.default) |*c| out.default = try wrapBuildCommandForSubdirAlloc(a, subdir, c);
            break :blk .{ .by_os = out };
        },
    };
}

fn sameRepository(x: *const manifest.DepSpec, y: *const manifest.DepSpec) bool {
    if (x.source != y.source) return false;
    return switch (x.source) {
        .github => std.ascii.eqlIgnoreCase(x.repo orelse return false, y.repo orelse return false),
        .git => std.mem.eql(
            u8,
            std.mem.trimEnd(u8, x.url orelse return false, "/"),
            std.mem.trimEnd(u8, y.url orelse return false, "/"),
        ),
        else => false,
    };
}

/// Whether the field `f` of `dep` asks for other files than its repository has, or for another build.
/// There is no `else`, so a new field needs a decision here. A test compares it with `DEP_FIELDS`.
pub fn asksForChange(dep: *const manifest.DepSpec, f: manifest.DepField) bool {
    return switch (f) {
        .sha256 => dep.sha256 != null,
        .build_cmd => dep.build_cmd != null,
        .adapter_recipe => dep.adapter_recipe != null,
        .adapter_overlay => dep.adapter_overlay != null,
        .patches => dep.patches.items.len > 0,
        .files => dep.files.items.len > 0,
        .pinned_files => dep.pinned_files.items.len > 0,
        .entrypoints => dep.entrypoints.count() > 0,
        // Where the package is.
        .name, .kind, .source, .repo, .url, .path, .subdir => false,
        // For a download, and there is none.
        .archive_limits => false,
        .version, .rev, .ref_from_default, .optional, .source_only, .path_anchored, .local_files => false,
        .files_from, .unusable_file, .size, .size_bytes, .citation, .bibtex, .endpoints => false,
        // Who signs a release. The files of the closure come from the release of the package itself.
        .publisher_keys => false,
    };
}

/// The manifest of the package in the closure that satisfies `dep`, or null. `dep` must ask for the
/// repository of `origin`, for a build only, and for nothing else than a version and endpoints.
fn buildNeighbour(
    a: Allocator,
    _: std.Io,
    closure_dir: []const u8,
    dep: *const manifest.DepSpec,
    origin: *const manifest.DepSpec,
) !?manifest.Manifest {
    if (!dep.source_only or !sameRepository(dep, origin)) return null;
    if (dep.rev != null and !dep.ref_from_default) return null;
    for (std.enums.values(manifest.DepField)) |f| if (asksForChange(dep, f)) return null;

    const subdir = manifest.normalizeRelativeSubdir(dep.subdir orelse return null) orelse return null;
    const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ closure_dir, subdir });
    defer a.free(dir);
    const st = fsopen.statAnyOptional(a, fsopen.CWD, dir, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidAdapter,
    };
    if (st == null) return null;
    var found = (@import("dep_manifest.zig").sourceManifestAt(a, dir) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.PathEscape => return error.PathEscape,
        else => return error.InvalidAdapter,
    }) orelse return null;
    errdefer found.deinit();
    if (dep.version) |range| {
        const fits = if (found.version) |v| semver.satisfies(a, v, range) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidAdapter,
        } else false;
        if (!fits) {
            found.deinit();
            return null;
        }
    }
    return found;
}

/// Removes from `m` the `source_only` dependencies that the closure already holds, and adds what
/// those need from other places, also as `source_only`. A machine that takes a ready-built archive
/// skips every `source_only` dependency, so both kinds of machine write the same lock. A dependency
/// without `source_only` stays for the same reason. Conflicts are looked for at the end, so the
/// order of the dependencies does not matter.
fn dropBuildNeighbours(
    a: Allocator,
    io: std.Io,
    closure_dir: []const u8,
    package_subdir: []const u8,
    m: *manifest.Manifest,
    origin: *const manifest.DepSpec,
) !void {
    var seen: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var it = seen.keyIterator();
        while (it.next()) |k| a.free(k.*);
        seen.deinit(a);
    }
    try seen.ensureUnusedCapacity(a, 1);
    seen.putAssumeCapacity(try a.dupe(u8, package_subdir), {});

    var i: usize = 0;
    while (i < m.deps.items.len) {
        // It stays a package of its own, because what it needs would be installed for every endpoint.
        if (m.deps.items[i].endpoints.items.len > 0) {
            i += 1;
            continue;
        }
        var neighbour = (try buildNeighbour(a, io, closure_dir, &m.deps.items[i], origin)) orelse {
            i += 1;
            continue;
        };
        defer neighbour.deinit();
        var gone = m.deps.orderedRemove(i);
        defer gone.deinit(a);
        const subdir = manifest.normalizeRelativeSubdir(gone.subdir.?).?;
        if (seen.contains(subdir)) continue;
        try seen.ensureUnusedCapacity(a, 1);
        seen.putAssumeCapacity(try a.dupe(u8, subdir), {});

        for (neighbour.deps.items) |*need| {
            // Only libs and kernels take part in a build from source.
            if (need.kind != .lib and need.kind != .kernel) continue;
            var copy = try need.clone(a);
            errdefer copy.deinit(a);
            copy.source_only = true;
            try setFilesFolder(a, &copy, closure_dir, subdir);
            try m.deps.append(a, copy);
        }
    }

    var k: usize = 0;
    while (k < m.deps.items.len) {
        const dep = &m.deps.items[k];
        if (dep.source_only and sameRepository(dep, origin)) {
            const subdir = manifest.normalizeRelativeSubdir(dep.subdir orelse "") orelse "";
            if (seen.contains(subdir)) {
                // Another package needs it for every endpoint.
                if (dep.endpoints.items.len > 0) if (try buildNeighbour(a, io, closure_dir, dep, origin)) |found| {
                    var neighbour = found;
                    neighbour.deinit();
                    var gone = m.deps.orderedRemove(k);
                    gone.deinit(a);
                    continue;
                };
                std.debug.print(
                    "qpk: the closure of '{s}' holds '{s}', but a package in it asks for a different copy\n",
                    .{ m.name, subdir },
                );
                return error.InvalidAdapter;
            }
        }
        const first = m.findDep(dep.name).?;
        if (first == dep) {
            k += 1;
            continue;
        }
        const same = std.mem.eql(u8, &try manifest.baseIdentityDigest(a, first), &try manifest.baseIdentityDigest(a, dep)) and
            optionalEql(first.version, dep.version) and optionalEql(first.rev, dep.rev) and sameKeys(first, dep);
        if (!same) {
            std.debug.print("qpk: packages in the closure of '{s}' ask for different sources of '{s}'\n", .{ m.name, dep.name });
            return error.InvalidAdapter;
        }
        if (!first.coversEndpoints(dep)) {
            // A machine with the ready-built archive has the package's own endpoints in its lock.
            if (!first.source_only) {
                std.debug.print(
                    "qpk: the package '{s}' limits '{s}' to some endpoints, but a package in its closure needs it for others too; the package must list them all\n",
                    .{ m.name, dep.name },
                );
                return error.InvalidAdapter;
            }
            try addEndpoints(a, first, dep);
        }
        var twice = m.deps.orderedRemove(k);
        twice.deinit(a);
    }
}

/// Whether both name the same keys, or neither names one.
fn sameKeys(x: *const manifest.DepSpec, y: *const manifest.DepSpec) bool {
    if (x.publisher_keys.items.len != y.publisher_keys.items.len) return false;
    for (x.publisher_keys.items) |key| {
        for (y.publisher_keys.items) |other| {
            if (std.mem.eql(u8, key, other)) break;
        } else return false;
    }
    return true;
}

/// Makes `dep` cover the endpoints of `other` too.
fn addEndpoints(a: Allocator, dep: *manifest.DepSpec, other: *const manifest.DepSpec) Allocator.Error!void {
    if (other.endpoints.items.len == 0) {
        for (dep.endpoints.items) |ep| a.free(ep);
        dep.endpoints.clearRetainingCapacity();
        return;
    }
    for (other.endpoints.items) |ep| {
        if (dep.matchesEndpoint(ep)) continue;
        const own = try a.dupe(u8, ep);
        errdefer a.free(own);
        try dep.endpoints.append(a, own);
    }
}

/// `dep_manifest.bindToClosureFolder`, for a dependency from the manifest of the package in `folder`.
fn setFilesFolder(a: Allocator, dep: *manifest.DepSpec, closure_dir: []const u8, folder: []const u8) !void {
    // A repository may hold its own file with the name of the generated manifest.
    if (dep.files_from != null) return error.InvalidAdapter;
    if (!dep.namesLocalFiles()) return;
    var closure = try @import("store.zig").Dir.openPath(a, closure_dir);
    defer closure.close();
    try @import("dep_manifest.zig").bindToClosureFolder(a, dep, folder, closure.fd);
}

fn optionalEql(x: ?[]const u8, y: ?[]const u8) bool {
    return std.mem.eql(u8, x orelse return y == null, y orelse return false);
}

/// Single owner for synthesizing a root `.quickpack-adapted.yaml` from a monorepo closure's
/// `<source_subdir>/quickpack.yaml` so scan, `prepared_sha256`, `qpk approve`, `store/src/`,
/// `--rebuild`, `--offline`, `bin:`, and transitive deps operate on the verified closure (#1807).
pub fn synthesizeFromMonorepoClosure(
    allocator: Allocator,
    io: std.Io,
    closure_dir: []const u8,
    source_subdir: []const u8,
    expected_pkg_name: ?[]const u8,
    origin: ?*const manifest.DepSpec,
) !AdaptedPackage {
    const dep_manifest = @import("dep_manifest.zig");
    const norm_sub = manifest.normalizeRelativeSubdir(source_subdir) orelse return error.InvalidAdapter;
    const clean_dir = std.mem.trimEnd(u8, closure_dir, "/");
    const sub_dir = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ clean_dir, norm_sub });
    defer allocator.free(sub_dir);

    var sub_m = (dep_manifest.sourceManifestAt(allocator, sub_dir) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        error.PathEscape => return error.PathEscape,
        else => return error.InvalidAdapter,
    }) orelse {
        std.debug.print(
            "qpk: closure is missing '{s}/quickpack.yaml' for package '{s}'\n",
            .{ norm_sub, expected_pkg_name orelse std.fs.path.basename(norm_sub) },
        );
        return error.InvalidAdapter;
    };
    errdefer sub_m.deinit();

    // A release declares the package name; a commit declares none.
    if (expected_pkg_name) |want| {
        if (!std.mem.eql(u8, sub_m.name, want)) {
            std.debug.print(
                "qpk: closure manifest at '{s}/quickpack.yaml' declares package '{s}', expected '{s}'\n",
                .{ norm_sub, sub_m.name, want },
            );
            return error.InvalidAdapter;
        }
    }
    for (sub_m.deps.items) |*dep| try setFilesFolder(allocator, dep, clean_dir, norm_sub);
    if (origin) |o| try dropBuildNeighbours(allocator, io, clean_dir, norm_sub, &sub_m, o);

    if (sub_m.package_header) |ph| {
        const prefixed = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ norm_sub, ph });
        allocator.free(ph);
        sub_m.package_header = prefixed;
    }
    {
        var bit = sub_m.bin.iterator();
        while (bit.next()) |kv| {
            const prefixed = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ norm_sub, kv.value_ptr.* });
            allocator.free(kv.value_ptr.*);
            kv.value_ptr.* = prefixed;
        }
    }
    {
        var eit = sub_m.entrypoints.iterator();
        while (eit.next()) |kv| {
            const prefixed_lib = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ norm_sub, kv.value_ptr.library });
            allocator.free(kv.value_ptr.library);
            kv.value_ptr.library = prefixed_lib;
            if (kv.value_ptr.build) |*b| {
                const wrapped = try wrapBuildSpecForSubdirAlloc(allocator, norm_sub, b);
                b.deinit(allocator);
                kv.value_ptr.build = wrapped;
            }
        }
    }
    for (sub_m.scripts.items) |*sc| {
        const wrapped = try wrapShellCmdForSubdirAlloc(allocator, norm_sub, sc.script_text);
        allocator.free(sc.script_text);
        sc.script_text = wrapped;
    }
    if (sub_m.build_script) |*bs| {
        const wrapped = try wrapBuildSpecForSubdirAlloc(allocator, norm_sub, bs);
        bs.deinit(allocator);
        sub_m.build_script = wrapped;
    }

    // Paths under `security.waive:` already start at the root of the closure, as a package in a
    // subfolder of its repository writes them for `qpk publish`.

    const yaml_out = try sub_m.serialize(allocator);
    errdefer allocator.free(yaml_out);

    return .{
        .kind = .monorepo_closure,
        .manifest = sub_m,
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
    try fsopen.replaceVerifiedFile(allocator, d.fd, ADAPTED_MANIFEST_FILE, data, .{
        .source = .project,
        .max_bytes = manifest.manifest_max_bytes,
    }, manifest.GeneratedCheck{ .package = adapted.manifest.?.name });
}

/// Writes `<pkg_dir>/quickpack.yaml` (used by `qpk adapt <dir> --write`). Returns false and changes
/// nothing if the file exists.
pub fn writeStandaloneManifest(allocator: Allocator, pkg_dir: []const u8, yaml: []const u8) !bool {
    const clean_dir = std.mem.trimEnd(u8, pkg_dir, "/");
    var d = try fsopen.openDir(allocator, fsopen.CWD, clean_dir, .{ .source = .typed, .max_bytes = 0 });
    defer d.close();
    return fsopen.createNewFile(allocator, d.fd, manifest.MANIFEST_FILE, yaml);
}

test "ADAPTER_REVISION: a change of what an adapter writes needs a new revision" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    // One marker file for each adapter. If a digest changes, raise ADAPTER_REVISION and write the new one here.
    var all = std.crypto.hash.sha2.Sha256.init(.{});
    for ([_]struct { AdapterKind, []const []const u8 }{
        .{ .raw_asset, &.{"table.bin"} },
        .{ .hf_model, &.{ "config.json", "tokenizer.json" } },
        .{ .cargo, &.{"Cargo.toml"} },
        .{ .cmake, &.{"CMakeLists.txt"} },
        .{ .zig_pkg, &.{"build.zig"} },
        .{ .make, &.{"Makefile"} },
    }) |case| {
        const name = case[0].asString();
        try tmp.dir.createDirPath(io, name);
        for (case[1]) |file| {
            const path = try std.fmt.allocPrint(a, "{s}/{s}", .{ name, file });
            defer a.free(path);
            try tmp.dir.writeFile(io, .{ .sub_path = path, .data = "\n" });
        }
        const dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ root, name });
        defer a.free(dir);
        var adapted = try detectAndSynthesize(a, io, dir, "pkg", .lib, null);
        defer adapted.deinit(a);
        try std.testing.expectEqual(case[0], adapted.kind);
        all.update(adapted.synthesized_yaml.?);
    }
    var digest: [32]u8 = undefined;
    all.final(&digest);
    try std.testing.expectEqual(@as(u32, 1), ADAPTER_REVISION);
    try std.testing.expectEqualStrings("a68d33d5d73df8622cb4e33f9474dec59d3bcfa4583851cb4097c25d04e6f84a", &std.fmt.bytesToHex(digest, .lower));
}

test "an adapter whose manifest qpk could not read back is refused before the file is written (#2362)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "Makefile", .data = "all:\n" });
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(dir);
    const near = "kind: make\nbuild: make\nlibrary: l.so\nextra_deps:\n  a-b: {kind: lib, source: github, repo: acme/x, version: \"^1.0.0\"}\n";
    for ([_]struct { []const u8, bool }{
        .{ "kind: make\nbuild: \"\"\nlibrary: l.so\n", false },
        // Two names with the same `QPK_*` variables.
        .{ near ++ "  a_b: {kind: lib, source: github, repo: acme/y, version: \"^1.0.0\"}\n", false },
        .{ near, true },
    }) |case| {
        var overlay = try AdapterOverlay.parseFromYaml(a, case[0]);
        defer overlay.deinit(a);
        var adapted = try detectAndSynthesize(a, io, dir, "pkg", .lib, &overlay);
        defer adapted.deinit(a);
        const written = writeAdaptedManifest(a, io, dir, &adapted);
        if (case[1]) try written else try std.testing.expectError(error.ManifestNotReadBack, written);
        const found = try fsopen.statAnyOptional(a, tmp.dir.handle, ADAPTED_MANIFEST_FILE, .{ .source = .project, .max_bytes = 0 });
        try std.testing.expectEqual(case[1], found != null);
    }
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

test "a closure's generated manifest keeps every dependency field" {
    // One host reads the dependencies from the generated manifest, another from the package's own.
    // Any field lost in between would give the two hosts different locks.
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "packages/demo");
    const text =
        \\package:
        \\  name: demo
        \\  version: 0.1.0
        \\  kind: lib
        \\libs:
        \\  by_version:
        \\    source: github
        \\    repo: acme/tools
        \\    subdir: packages/by_version
        \\    version: "^1.2.0"
        \\    source_only: true
        \\    sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\    limits:
        \\      entries: 10
        \\      bytes: 4096
        \\    endpoints: [cpu, metal]
        \\  by_rev:
        \\    source: github
        \\    repo: acme/files
        \\    rev: 0123456789abcdef0123456789abcdef01234567
        \\    files: [src/a.zig, src/b.zig]
        \\    adapter:
        \\      kind: raw_asset
        \\      language: zig
        \\      include: src
        \\  by_git:
        \\    source: git
        \\    url: https://example.org/x.git
        \\    tag: v1.0.0
        \\    build: make lib
        \\  by_url:
        \\    source: url
        \\    url: https://example.org/x.tar.gz
        \\    sha256: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        \\    entrypoints:
        \\      default:
        \\        library: lib/libx{ext}
        \\        symbol: x_init
        \\weights:
        \\  w:
        \\    source: hf://acme/w@0123456789abcdef0123456789abcdef01234567
        \\    optional: true
        \\    size: 16 MiB
        \\
    ;
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/demo/quickpack.yaml", .data = text });
    const root_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root_path);
    var synth = try synthesizeFromMonorepoClosure(gpa, io, root_path, "packages/demo", "demo", null);
    defer synth.deinit(gpa);

    var own = try manifest.Manifest.parseFromYaml(gpa, text);
    defer own.deinit();
    var generated = try manifest.Manifest.parseFromYaml(gpa, synth.synthesized_yaml.?);
    defer generated.deinit();
    try std.testing.expectEqual(own.deps.items.len, generated.deps.items.len);
    for (own.deps.items) |*want| {
        const got = generated.findDepConst(want.name) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(try manifest.baseIdentityDigest(gpa, want), try manifest.baseIdentityDigest(gpa, got));
        var want_view: [1]manifest.DepSpec = undefined;
        var got_view: [1]manifest.DepSpec = undefined;
        const want_yaml = try own.requestViewForDep(gpa, want, &want_view).serialize(gpa);
        defer gpa.free(want_yaml);
        const got_yaml = try generated.requestViewForDep(gpa, got, &got_view).serialize(gpa);
        defer gpa.free(got_yaml);
        try std.testing.expectEqualStrings(want_yaml, got_yaml);
        try std.testing.expectEqual(want.source_only, got.source_only);
        try std.testing.expectEqual(want.optional, got.optional);
        try std.testing.expectEqualDeep(want.version, got.version);
        try std.testing.expectEqualDeep(want.rev, got.rev);
        try std.testing.expectEqualDeep(want.size, got.size);
    }
}

test "error-path: buildNeighbour, dropBuildNeighbours" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const inside = "    source: github\n    repo: acme/mono\n";
    const ext = "  ext:\n    source: github\n    repo: acme/ext\n    rev: 0123456789abcdef0123456789abcdef01234567\n";
    const near_uses = "libs:\n  far:\n" ++ inside ++ "    subdir: packages/far\n    source_only: true\n";
    const files = [_][2][]const u8{
        .{
            "demo", "package:\n  name: demo\n  version: 1.0.0\nlibs:\n" ++
                "  near:\n" ++ inside ++ "    subdir: packages/near\n    version: \"^1.0.0\"\n    source_only: true\n" ++
                "  runtime:\n" ++ inside ++ "    subdir: packages/runtime\n    version: \"^1.0.0\"\n" ++
                "  too_new:\n" ++ inside ++ "    subdir: packages/runtime\n    version: \"^9.0.0\"\n    source_only: true\n" ++
                "  not_here:\n" ++ inside ++ "    subdir: packages/not_here\n    version: \"^1.0.0\"\n    source_only: true\n",
        },
        .{ "near", "package:\n  name: near\n  version: 1.2.0\n" ++ near_uses ++ ext ++ "weights:\n  w:\n    source: hf://acme/w@0123456789abcdef0123456789abcdef01234567\n" },
        // `far` asks for the package itself again, and for the same `ext`.
        .{ "far", "package:\n  name: far\n  version: 1.0.0\nlibs:\n  demo:\n" ++ inside ++ "    subdir: packages/demo\n    source_only: true\n" ++ ext },
        .{ "runtime", "package:\n  name: runtime\n  version: 1.0.0\n" },
    };
    for (files) |f| {
        const dir = try std.fmt.allocPrint(gpa, "packages/{s}", .{f[0]});
        defer gpa.free(dir);
        try tmp.dir.createDirPath(io, dir);
        const path = try std.fmt.allocPrint(gpa, "{s}/quickpack.yaml", .{dir});
        defer gpa.free(path);
        try tmp.dir.writeFile(io, .{ .sub_path = path, .data = f[1] });
    }
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    const origin: manifest.DepSpec = .{ .name = @constCast("demo"), .kind = .lib, .source = .github, .repo = @constCast("Acme/Mono") };

    var synth = try synthesizeFromMonorepoClosure(gpa, io, root, "packages/demo", "demo", &origin);
    defer synth.deinit(gpa);
    var generated = try manifest.Manifest.parseFromYaml(gpa, synth.synthesized_yaml.?);
    defer generated.deinit();
    // Kept: a runtime dependency, one that the closure cannot satisfy, and what neighbours need from outside.
    try std.testing.expectEqual(@as(usize, 4), generated.deps.items.len);
    try std.testing.expect(!generated.findDepConst("runtime").?.source_only);
    for ([_][]const u8{ "too_new", "not_here", "ext" }) |name| {
        const dep = generated.findDepConst(name) orelse return error.TestUnexpectedResult;
        try std.testing.expect(dep.source_only);
    }

    // Another repository with the same folders satisfies nothing.
    const other: manifest.DepSpec = .{ .name = @constCast("demo"), .kind = .lib, .source = .github, .repo = @constCast("acme/fork") };
    var kept = try synthesizeFromMonorepoClosure(gpa, io, root, "packages/demo", "demo", &other);
    defer kept.deinit(gpa);
    try std.testing.expect(kept.manifest.?.findDepConst("near") != null);
    try std.testing.expect(kept.manifest.?.findDepConst("ext") == null);

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, dir: []const u8, text: []const u8, from: *const manifest.DepSpec) !void {
            var m = try manifest.Manifest.parseFromYaml(a, text);
            defer m.deinit();
            var near = (try buildNeighbour(a, io_h, dir, m.findDepConst("near").?, from)) orelse return error.TestUnexpectedResult;
            near.deinit();
            try dropBuildNeighbours(a, io_h, dir, "packages/demo", &m, from);
            if (m.deps.items.len != 4) return error.TestUnexpectedResult;
        }
    }.body, .{ io, root, files[0][1], &origin });
    try std.testing.expect(runs >= 2);

    // Two packages of one closure must not ask for different sources under one name.
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/far/quickpack.yaml",
        .data = "package:\n  name: far\n  version: 1.0.0\nlibs:\n  ext:\n    source: github\n    repo: acme/ext\n    rev: 89abcdef0123456789abcdef0123456789abcdef\n",
    });
    try std.testing.expectError(error.InvalidAdapter, synthesizeFromMonorepoClosure(gpa, io, root, "packages/demo", "demo", &origin));

    // The result is the same in both orders of the package's own dependencies.
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/far/quickpack.yaml", .data = files[3][1] });
    const own_near = "  near:\n" ++ inside ++ "    subdir: packages/near\n    source_only: true\n";
    const own_far = "  far:\n" ++ inside ++ "    subdir: packages/far\n    version: \"^1.0.0\"\n    source_only: true\n";
    const cases = [_]struct { need: []const u8, ok: bool }{
        .{ .need = "  far:\n" ++ inside ++ "    subdir: packages/far\n    version: \"^9.0.0\"\n", .ok = false },
        .{ .need = "  demo:\n" ++ inside ++ "    subdir: packages/demo\n    version: \"^9.0.0\"\n", .ok = false },
        // Only the name is that of a package in the closure.
        .{ .need = "  far:\n    source: github\n    repo: acme/far\n    rev: 0123456789abcdef0123456789abcdef01234567\n", .ok = true },
    };
    for (cases) |case| {
        const near_yaml = try std.fmt.allocPrint(gpa, "package:\n  name: near\n  version: 1.0.0\nlibs:\n{s}", .{case.need});
        defer gpa.free(near_yaml);
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/near/quickpack.yaml", .data = near_yaml });
        for ([_][]const u8{ own_near ++ own_far, own_far ++ own_near }) |own| {
            const demo_yaml = try std.fmt.allocPrint(gpa, "package:\n  name: demo\n  version: 1.0.0\nlibs:\n{s}", .{own});
            defer gpa.free(demo_yaml);
            try tmp.dir.writeFile(io, .{ .sub_path = "packages/demo/quickpack.yaml", .data = demo_yaml });
            const got = synthesizeFromMonorepoClosure(gpa, io, root, "packages/demo", "demo", &origin);
            if (!case.ok) {
                try std.testing.expectError(error.InvalidAdapter, got);
                continue;
            }
            var closure = try got;
            defer closure.deinit(gpa);
            try std.testing.expectEqual(@as(usize, 1), closure.manifest.?.deps.items.len);
            try std.testing.expectEqualStrings("acme/far", closure.manifest.?.findDepConst("far").?.repo.?);
        }
    }
}

test "a backend under extra_deps keeps the files and the entrypoint of its short form (#2090)" {
    const gpa = std.testing.allocator;
    var ov = try AdapterOverlay.parseFromYaml(gpa, "extra_deps:\n  metal:\n    kind: backend\n    source: backend:metal\n");
    defer ov.deinit(gpa);
    const got = &ov.extra_deps.items[0];
    var want = try manifest.parseShorthandSpec(gpa, "backend:metal", "metal", .backend);
    defer want.deinit(gpa);
    try std.testing.expect(want.files.items.len > 0);
    try std.testing.expectEqualDeep(want.files.items, got.files.items);
    const spec = got.entrypoints.get("metal") orelse return error.TestUnexpectedResult;
    try std.testing.expectEqualStrings(want.entrypoints.get("metal").?.library, spec.library);
}

test "error-path: AdapterOverlay.loadOverlayFileInDir" {
    const qsgate = @import("qsgate");
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "ext.yaml", .data = "kind: overlay\nshim: shim.c\n" });
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, project_fd: fsopen.Fd) !void {
            var overlay = try AdapterOverlay.loadOverlayFileInDir(a, project_fd, "ext.yaml");
            defer overlay.deinit(a);
            try std.testing.expectEqualStrings("shim.c", overlay.shim.?);
        }
    }.body, .{tmp.dir.handle});
    try std.testing.expect(runs >= 2);
    try std.testing.expectError(error.InvalidAdapter, AdapterOverlay.loadOverlayFileInDir(std.testing.allocator, tmp.dir.handle, "missing.yaml"));
}

test "error-path: parseExtraDepFromMap" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var doc = try qsyaml.parse(gpa, "kind: backend\nsource: backend:metal\nbuild: make\nfiles: [b.zig, a.zig]\n" ++
        "entrypoints:\n  metal:\n    library: own.dylib\n  cpu:\n    library: cpu.dylib\n", .{});
    defer doc.deinit();
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, map: *const qsyaml.Map) !void {
            var dep = try parseExtraDepFromMap(a, "metal", map);
            defer dep.deinit(a);
            try std.testing.expectEqualStrings("make", dep.build_cmd.?.direct.shell);
            // They replace those of the short form.
            try std.testing.expectEqual(2, dep.files.items.len);
            try std.testing.expectEqualStrings("b.zig", dep.files.items[0]);
            try std.testing.expectEqual(2, dep.entrypoints.count());
            try std.testing.expectEqualStrings("own.dylib", dep.entrypoints.get("metal").?.library);
        }
    }.body, .{try doc.asMap(null)});
    try std.testing.expect(runs >= 2);
}

test "qpk writes and hashes the files and entrypoints of an extra dependency (#2090)" {
    const gpa = std.testing.allocator;
    const head = "package:\n  name: app\nlibs:\n  up:\n    source: github\n    repo: acme/up\n    adapter:\n      kind: overlay\n      extra_deps:\n" ++
        "        metal:\n          kind: backend\n          source: backend:metal\n";
    {
        const own = "          files: [b.zig, a.zig]\n          entrypoints:\n            cpu:\n              library: cpu.dylib\n              build: make cpu\n";
        var m = try manifest.Manifest.parseFromYaml(gpa, head ++ own);
        defer m.deinit();
        const text = try m.serialize(gpa);
        defer gpa.free(text);
        var back = try manifest.Manifest.parseFromYaml(gpa, text);
        defer back.deinit();
        const digest = try manifest.baseIdentityDigest(gpa, &m.deps.items[0]);
        try std.testing.expectEqual(digest, try manifest.baseIdentityDigest(gpa, &back.deps.items[0]));
    }

    // The lock sees each of the two settings.
    var seen: [3][32]u8 = undefined;
    for ([_][]const u8{ "", "          files: [a.zig]\n", "          entrypoints:\n            metal:\n              library: own.dylib\n" }, 0..) |settings, i| {
        const text = try std.mem.concat(gpa, u8, &.{ head, settings });
        defer gpa.free(text);
        var m = try manifest.Manifest.parseFromYaml(gpa, text);
        defer m.deinit();
        seen[i] = try manifest.baseIdentityDigest(gpa, &m.deps.items[0]);
        for (seen[0..i]) |other| try std.testing.expect(!std.mem.eql(u8, &other, &seen[i]));
    }
}

test "an extra dependency without files and entrypoints keeps the identity it has in older locks (#2090)" {
    const gpa = std.testing.allocator;
    var m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\nlibs:\n  up:\n    source: github\n    repo: acme/up\n    adapter:\n      kind: overlay\n" ++
        "      extra_deps:\n        z:\n          source: github\n          repo: acme/z\n          version: ^1.0\n          build: make z\n        a: \"github:acme/a@v1\"\n");
    defer m.deinit();
    const id = try manifest.baseIdentitySha256(gpa, &m.deps.items[0]);
    defer gpa.free(id);
    try std.testing.expectEqualStrings("qpk-base-inputs-v1:d034f99af1afb3dc1095e14ab54de92422dc189d9c238fa858c18b468b709414", id);
}

test "error-path: addEndpoints" {
    const qsgate = @import("qsgate");
    const cases = [_]struct { first: []const u8, second: []const u8, covered: bool, count: usize }{
        .{ .first = "[metal]", .second = "[metal]", .covered = true, .count = 1 },
        .{ .first = "[metal]", .second = "[cuda, metal, hip]", .covered = false, .count = 3 },
        .{ .first = "[rdna4]", .second = "[rdna4-gfx1201]", .covered = true, .count = 1 },
        .{ .first = "[rdna4-gfx1201]", .second = "[rdna4]", .covered = false, .count = 2 },
        .{ .first = "[metal]", .second = "[]", .covered = false, .count = 0 },
        .{ .first = "[default]", .second = "[]", .covered = true, .count = 1 },
        .{ .first = "[]", .second = "[cuda]", .covered = true, .count = 0 },
    };
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            for (cases) |case| {
                const text = try std.fmt.allocPrint(a, "package:\n  name: app\nlibs:\n  first:\n    repo: acme/x\n    endpoints: {s}\n  second:\n    repo: acme/x\n    endpoints: {s}\n", .{ case.first, case.second });
                defer a.free(text);
                var m = try manifest.Manifest.parseFromYaml(a, text);
                defer m.deinit();
                const first = &m.deps.items[0];
                try std.testing.expectEqual(case.covered, first.coversEndpoints(&m.deps.items[1]));
                if (!case.covered) try addEndpoints(a, first, &m.deps.items[1]);
                try std.testing.expectEqual(case.count, first.endpoints.items.len);
                try std.testing.expect(first.coversEndpoints(&m.deps.items[1]));
            }
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "the endpoints and entrypoints of a source_only dependency count in a closure (#2090)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const near = "  near:\n    source: github\n    repo: acme/mono\n    subdir: packages/near\n    source_only: true\n";
    const far = "  far:\n    source: github\n    repo: acme/mono\n    subdir: packages/far\n    source_only: true\n";
    const ext = "  ext:\n    source: github\n    repo: acme/ext\n    rev: 0123456789abcdef0123456789abcdef01234567\n";
    const metal = "    endpoints: [metal]\n";
    const cuda = "    endpoints: [cuda]\n";
    // The number of endpoints that `near` and `ext` have in the closure of `demo`; null: not there.
    const Kept = struct { near: ?usize = null, ext: ?usize = null };
    const cases = [_]struct { demo: []const u8, near: []const u8, far: []const u8, kept: ?Kept }{
        // The needs of `near` would have no endpoints, so it stays a package of its own.
        .{ .demo = near ++ metal, .near = ext, .far = ext, .kept = .{ .near = 1 } },
        .{ .demo = near ++ "    entrypoints:\n      default:\n        library: lib/libnear{ext}\n", .near = ext, .far = ext, .kept = .{ .near = 0 } },
        // `far` needs `near` for every endpoint, and the closure holds it.
        .{ .demo = near ++ metal ++ far, .near = ext, .far = near, .kept = .{ .ext = 0 } },
        // Two packages need `ext`.
        .{ .demo = near ++ far, .near = ext ++ metal, .far = ext ++ cuda, .kept = .{ .ext = 2 } },
        .{ .demo = near ++ far, .near = ext ++ metal, .far = ext, .kept = .{ .ext = 0 } },
        // A machine with the ready-built archive has the package's own `ext` in its lock, so it cannot grow.
        .{ .demo = near ++ ext ++ metal, .near = ext ++ cuda, .far = ext, .kept = null },
    };
    for (cases) |case| {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        for ([_][2][]const u8{ .{ "demo", case.demo }, .{ "near", case.near }, .{ "far", case.far } }) |pkg| {
            const folder = try std.fmt.allocPrint(gpa, "packages/{s}", .{pkg[0]});
            defer gpa.free(folder);
            try tmp.dir.createDirPath(io, folder);
            const path = try std.fmt.allocPrint(gpa, "{s}/quickpack.yaml", .{folder});
            defer gpa.free(path);
            const text = try std.fmt.allocPrint(gpa, "package:\n  name: {s}\n  version: 1.0.0\nlibs:\n{s}", .{ pkg[0], pkg[1] });
            defer gpa.free(text);
            try tmp.dir.writeFile(io, .{ .sub_path = path, .data = text });
        }
        const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
        defer gpa.free(root);
        const origin: manifest.DepSpec = .{ .name = @constCast("demo"), .kind = .lib, .source = .github, .repo = @constCast("acme/mono") };
        const got = synthesizeFromMonorepoClosure(gpa, io, root, "packages/demo", "demo", &origin);
        const kept = case.kept orelse {
            try std.testing.expectError(error.InvalidAdapter, got);
            continue;
        };
        var closure = try got;
        defer closure.deinit(gpa);
        const m = &closure.manifest.?;
        try std.testing.expectEqual(kept.near, if (m.findDepConst("near")) |dep| dep.endpoints.items.len else null);
        try std.testing.expectEqual(kept.ext, if (m.findDepConst("ext")) |dep| dep.endpoints.items.len else null);
    }
}

test "error-path: setFilesFolder" {
    // One machine reads the generated manifest of a closure, another the package's own manifest from
    // a ready-built archive. Both must find the same files and give the dependency one identity.
    const qsgate = @import("qsgate");
    const dep_manifest = @import("dep_manifest.zig");
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const inside = "    source: github\n    repo: acme/mono\n";
    const uses = "    source: github\n    repo: acme/ext\n    rev: 0123456789abcdef0123456789abcdef01234567\n    patches: [fix.patch]\n    adapter: ext.yaml\n";
    const demo = "package:\n  name: demo\n  version: 1.0.0\nlibs:\n  mine:\n" ++ uses ++
        "  near:\n" ++ inside ++ "    subdir: packages/near\n    source_only: true\n";
    const near = "package:\n  name: near\n  version: 1.0.0\nlibs:\n  theirs:\n" ++ uses;
    for ([_][2][]const u8{ .{ "demo", demo }, .{ "near", near } }) |pkg| {
        const folder = try std.fmt.allocPrint(gpa, "packages/{s}", .{pkg[0]});
        defer gpa.free(folder);
        try tmp.dir.createDirPath(io, folder);
        var dir = try tmp.dir.openDir(io, folder, .{});
        defer dir.close(io);
        try dir.writeFile(io, .{ .sub_path = "quickpack.yaml", .data = pkg[1] });
        try dir.writeFile(io, .{ .sub_path = "fix.patch", .data = pkg[0] });
        try dir.writeFile(io, .{ .sub_path = "shim.c", .data = "int shim;\n" });
        try dir.writeFile(io, .{ .sub_path = "ext.yaml", .data = "kind: make\nshim: shim.c\n" });
    }
    const root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(root);
    var origin_m = try manifest.Manifest.parseFromYaml(gpa, "package:\n  name: app\nlibs:\n  demo:\n" ++ inside ++ "    subdir: packages/demo\n");
    defer origin_m.deinit();
    var synth = try synthesizeFromMonorepoClosure(gpa, io, root, "packages/demo", "demo", &origin_m.deps.items[0]);
    defer synth.deinit(gpa);

    try std.testing.expectError(error.InvalidManifest, manifest.Manifest.parseFromYaml(gpa, synth.synthesized_yaml.?));
    var generated = try manifest.Manifest.parseGenerated(gpa, synth.synthesized_yaml.?);
    defer generated.deinit();
    try dep_manifest.bindToPackage(gpa, &generated, .{ .source = .github, .adapter_kind = "monorepo_closure" }, tmp.dir.handle);
    const mine = generated.findDep("mine").?;
    const theirs = generated.findDep("theirs").?;
    for ([_]*const manifest.DepSpec{ mine, theirs }) |dep| try dep_manifest.checkDeclaredByPackage(dep, "demo");
    try std.testing.expectEqualStrings("demo", mine.findLocalFile("fix.patch").?.bytes);
    try std.testing.expectEqualStrings("near", theirs.findLocalFile("fix.patch").?.bytes);

    var own = try manifest.Manifest.parseFromYaml(gpa, demo);
    defer own.deinit();
    var own_dir = try tmp.dir.openDir(io, "packages/demo", .{});
    defer own_dir.close(io);
    try dep_manifest.bindToPackage(gpa, &own, .{ .source = .github }, own_dir.handle);
    try std.testing.expectEqual(
        try manifest.baseIdentityDigest(gpa, own.findDep("mine").?),
        try manifest.baseIdentityDigest(gpa, mine),
    );

    // Two packages of the closure may give one dependency files with the same content, not others.
    const one_name = try std.mem.replaceOwned(u8, gpa, near, "theirs:", "mine:");
    defer gpa.free(one_name);
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/near/quickpack.yaml", .data = one_name });
    try std.testing.expectError(error.InvalidAdapter, synthesizeFromMonorepoClosure(gpa, io, root, "packages/demo", "demo", &origin_m.deps.items[0]));
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/near/fix.patch", .data = "demo" });
    var merged = try synthesizeFromMonorepoClosure(gpa, io, root, "packages/demo", "demo", &origin_m.deps.items[0]);
    defer merged.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), merged.manifest.?.deps.items.len);

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, dir: []const u8, text: []const u8) !void {
            var m = try manifest.Manifest.parseFromYaml(a, text);
            defer m.deinit();
            const dep = m.findDep("mine").?;
            try setFilesFolder(a, dep, dir, "packages/demo");
            var copy = try dep.clone(a);
            defer copy.deinit(a);
            try std.testing.expectEqualStrings("packages/demo", copy.files_from.?);
        }
    }.body, .{ root, demo });
    try std.testing.expect(runs >= 2);
}

test "error-path: synthesizeFromMonorepoClosure" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    // Root quickpack.yaml belongs to the monorepo root, NOT the target package.
    try tmp.dir.writeFile(io, .{
        .sub_path = "quickpack.yaml",
        .data = "package:\n  name: mono-root\n  version: 0.1.0\n  license: Apache-2.0\n",
    });
    try tmp.dir.createDirPath(io, "packages/subpkg");
    try tmp.dir.writeFile(io, .{
        .sub_path = "packages/subpkg/quickpack.yaml",
        .data =
        \\package:
        \\  name: subpkg
        \\  version: 0.2.0
        \\  kind: lib
        \\  license: Apache-2.0
        \\  header: include/subpkg.h
        \\bin:
        \\  subtool: zig-out/bin/subtool
        \\scripts:
        \\  build: zig build -Doptimize=ReleaseFast
        \\entrypoints:
        \\  default:
        \\    library: zig-out/lib/libsubpkg{ext}
        \\    build:
        \\      macos: [zig, build, "-Dname=it's"]
        \\      linux: make lib
        \\security:
        \\  waive:
        \\    - path: packages/subpkg/tools/setup.sh
        \\      sha256: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\      reason: reviewed
        \\
        ,
    });
    const rel_root = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(rel_root);

    var synth = try synthesizeFromMonorepoClosure(gpa, io, rel_root, "./packages/subpkg/", "subpkg", null);
    defer synth.deinit(gpa);
    try std.testing.expectEqual(AdapterKind.monorepo_closure, synth.kind);
    try std.testing.expectEqualStrings("subpkg", synth.manifest.?.name);
    try std.testing.expectEqualStrings("packages/subpkg/include/subpkg.h", synth.manifest.?.package_header.?);
    try std.testing.expectEqualStrings("packages/subpkg/zig-out/bin/subtool", synth.manifest.?.bin.get("subtool").?);
    try std.testing.expect(std.mem.indexOf(u8, synth.synthesized_yaml.?, "cd 'packages/subpkg' && zig build -Doptimize=ReleaseFast") != null);

    // What a later install reads back from `.quickpack-adapted.yaml`.
    var reread = try manifest.Manifest.parseFromYaml(gpa, synth.synthesized_yaml.?);
    defer reread.deinit();
    try std.testing.expectEqual(manifest.DepKind.lib, reread.package_kind.?);
    try std.testing.expectEqualStrings("packages/subpkg/include/subpkg.h", reread.package_header.?);
    try std.testing.expectEqualStrings("packages/subpkg/tools/setup.sh", reread.security_policy.?.waive.items[0].path);

    const ep = synth.manifest.?.entrypoints.get("default").?;
    try std.testing.expectEqualStrings("packages/subpkg/zig-out/lib/libsubpkg{ext}", ep.library);
    try std.testing.expectEqualStrings(
        "cd 'packages/subpkg' && zig 'build' '-Dname=it'\\''s'",
        ep.build.?.by_os.macos.?.shell,
    );
    try std.testing.expectEqualStrings("cd 'packages/subpkg' && make lib", ep.build.?.by_os.linux.?.shell);

    // Wrong package.name refused (never silently accepts mono-root or another package).
    try std.testing.expectError(error.InvalidAdapter, synthesizeFromMonorepoClosure(gpa, io, rel_root, "packages/subpkg", "other-pkg", null));
    // Missing subdir manifest refused (never falls back to root quickpack.yaml).
    try std.testing.expectError(error.InvalidAdapter, synthesizeFromMonorepoClosure(gpa, io, rel_root, "packages/missing", "mono-root", null));
    // Invalid traversal subdir refused.
    try std.testing.expectError(error.InvalidAdapter, synthesizeFromMonorepoClosure(gpa, io, rel_root, "../escape", "subpkg", null));

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, io_h: std.Io, root: []const u8) !void {
            var ad = try synthesizeFromMonorepoClosure(a, io_h, root, "packages/subpkg", "subpkg", null);
            ad.deinit(a);
        }
    }.body, .{ io, rel_root });
    try std.testing.expect(runs >= 2);
}
