//! `quickpack.yaml` manifest and `quickpack.lock` lockfile schema, per-endpoint module
//! entrypoint resolution, shorthand spec parser, and deterministic YAML serializer.

const std = @import("std");
const builtin = @import("builtin");
const devmatch = @import("quickdevice").devmatch;
const qsyaml = @import("qsyaml");
const qpk_build_opts = @import("qpk_build_opts");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const store = @import("store.zig");

const Allocator = std.mem.Allocator;

pub const manifest_max_bytes: usize = 4 * 1024 * 1024;
pub const lock_max_bytes: usize = 4 * 1024 * 1024;
pub const MANIFEST_SCHEMA_VERSION: i64 = 1;
pub const LOCK_MAX_VERSION: i64 = 2;

pub const MANIFEST_ROOT_KEYS = [_][]const u8{
    "schema",         "package",      "name",         "version",  "description",
    "license",        "publish",      "licenses",     "license_policy", "toolchain", "endpoints",
    "entrypoints",    "scripts",
} ++ DepKind.SECTION_KEYS ++ [_][]const u8{"dependencies"};
pub const PACKAGE_KEYS = [_][]const u8{
    "name", "version", "description", "license", "publish", "kind", "header", "language", "cli",
};
pub const TOOLCHAIN_KEYS = [_][]const u8{ "quicksilver", "repo", "sha256" };
pub const ENTRYPOINT_KEYS = [_][]const u8{ "library", "symbol", "shutdown_symbol", "build", "target", "arch" };
pub const DEP_KEYS = [_][]const u8{
    "kind",       "source",      "repo",        "url",                "path",
    "subdir",     "version",     "tag",         "rev",                "sha256",
    "build",      "limits",      "endpoints",   "adapter",            "patches",
    "files",      "entrypoints", "endpoint_overrides",
};
pub const PATCH_MAP_KEYS = [_][]const u8{ "path", "src", "replace" };
pub const LIMITS_KEYS = [_][]const u8{ "entries", "bytes" };

pub const LOCK_V1_ROOT_KEYS = [_][]const u8{ "version", "packages" };
pub const LOCK_V2_ROOT_KEYS = [_][]const u8{ "version", "resolution", "packages" };
pub const LOCK_ENTRY_KEYS = [_][]const u8{
    "kind",          "source",        "resolved",        "subdir",
    "version",       "identity_sha256", "request_sha256", "git_ref",
    "commit",        "adapter",       "license",         "recipe",
    "patches",       "limits",        "install_path",    "sha256",
    "source_sha256", "prepared_sha256", "transitive",    "required_by",
};
pub const LOCK_PATCH_KEYS = [_][]const u8{ "path", "sha256" };

pub const MANIFEST_FILE = "quickpack.yaml";
pub const ADAPTED_MANIFEST_FILE = ".quickpack-adapted.yaml";
pub const LOCK_FILE = "quickpack.lock";
pub const STORE_DIR = ".quickpack";
pub const DEFAULT_QS_REPO = "https://github.com/quicksilver-ai/quicksilver";

pub const DepKind = enum {
    backend,
    weight,
    kernel,
    model,
    lib,
    asset,

    pub const ALL = [_]DepKind{ .backend, .weight, .kernel, .model, .lib, .asset };

    pub const SECTION_KEYS: [ALL.len][]const u8 = blk: {
        var keys: [ALL.len][]const u8 = undefined;
        for (ALL, 0..) |k, i| keys[i] = k.sectionPrefix();
        break :blk keys;
    };

    comptime {
        std.debug.assert(SECTION_KEYS.len == ALL.len);
    }

    pub fn fromString(s: []const u8) ?DepKind {
        inline for (ALL) |k| {
            if (std.mem.eql(u8, s, @tagName(k)) or std.mem.eql(u8, s, k.sectionPrefix())) return k;
        }
        return null;
    }

    pub fn sectionPrefix(self: DepKind) []const u8 {
        return switch (self) {
            .backend => "backends",
            .weight => "weights",
            .kernel => "kernels",
            .model => "models",
            .lib => "libs",
            .asset => "assets",
        };
    }

    pub fn storeSubdir(self: DepKind) []const u8 {
        return self.sectionPrefix();
    }

    pub fn envPrefix(self: DepKind) []const u8 {
        return switch (self) {
            .backend => "QPK_BACKEND_",
            .weight => "QPK_WEIGHT_",
            .kernel => "QPK_KERNEL_",
            .model => "QPK_MODEL_",
            .lib => "QPK_LIB_",
            .asset => "QPK_ASSET_",
        };
    }
};

pub const SourceKind = enum {
    hf,
    github,
    git,
    url,
    path,

    pub fn fromString(s: []const u8) ?SourceKind {
        if (std.mem.eql(u8, s, "hf") or std.mem.eql(u8, s, "huggingface")) return .hf;
        if (std.mem.eql(u8, s, "github") or std.mem.eql(u8, s, "gh")) return .github;
        if (std.mem.eql(u8, s, "git")) return .git;
        if (std.mem.eql(u8, s, "url") or std.mem.eql(u8, s, "https") or std.mem.eql(u8, s, "http")) return .url;
        if (std.mem.eql(u8, s, "path") or std.mem.eql(u8, s, "local")) return .path;
        return null;
    }

    pub fn asString(self: SourceKind) []const u8 {
        return switch (self) {
            .hf => "hf",
            .github => "github",
            .git => "git",
            .url => "url",
            .path => "path",
        };
    }
};

/// Validates safe single-component names (dep names, runtime versions, filenames):
/// non-empty, ASCII `[A-Za-z0-9._-]`, not `.`/`..`, no `..`, not starting with `-`,
/// and not matching `isGitMetadataSegment`.
pub fn isSafeName(s: []const u8) bool {
    if (s.len == 0 or s.len > 128) return false;
    if (s[0] == '-' or std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..")) return false;
    if (std.mem.indexOf(u8, s, "..") != null) return false;
    if (isGitMetadataSegment(s)) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    }
    return true;
}

/// Validates safe lowercase endpoint identifiers (`default`, `metal`, `rdna4`, `rdna4-gfx1201`, `cuda`, `hip`, `cpu`):
/// non-empty, `<= 64` chars, lowercase ASCII `[a-z0-9_-]`, not starting with `-`.
/// Re-exported from `quickdevice` (`profile.zig`), the single validator owner (#620).
pub const isSafeEndpointName = devmatch.isSafeEndpointName;

/// Validates safe C symbol identifiers (`[A-Za-z_][A-Za-z0-9_]*`).
/// Re-exported from `quickdevice` (`profile.zig`), the single validator owner (#620).
pub const isSafeCIdent = devmatch.isSafeCIdent;

/// Validates a resolved patch source file path (either safe relative path or clean absolute path
/// produced by resolving a relative patch path against an external `--recipe /abs/path/recipe.yaml`).
/// Strictly rejects `..` / `.` traversal segments, `\`, control chars, NUL, and leading `-`.
pub fn isSafePatchSourcePath(p: []const u8) bool {
    if (p.len == 0 or p[0] == '-') return false;
    for (p) |c| {
        if (c == '\\' or c < 0x20 or c == 0x7f) return false;
    }
    const rest = if (p[0] == '/') p[1..] else p;
    if (rest.len == 0) return false;
    var it = std.mem.splitScalar(u8, rest, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

/// Validates safe relative paths inside a repo/store (no leading `/` or `-`, no `\`, no control chars, no `.`/`..` components).
pub fn isSafeRelPath(p: []const u8) bool {
    if (p.len == 0 or p[0] == '/' or p[0] == '-') return false;
    for (p) |c| {
        if (c == '\\' or c < 0x20 or c == 0x7f) return false;
    }
    var it = std.mem.splitScalar(u8, p, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

/// Single owner for matching `.git` metadata directory aliases refused by git itself on
/// case-insensitive / NTFS filesystems: case-insensitive `.git` (with any trailing dots or
/// ASCII spaces, e.g. `.GIT`, `.git.`, `.git `) and 8.3 short names `git~<digits>`
/// (case-insensitive, with optional trailing dots or spaces).
pub fn isGitMetadataSegment(seg: []const u8) bool {
    const trimmed = std.mem.trimEnd(u8, seg, ". ");
    if (std.ascii.eqlIgnoreCase(trimmed, ".git")) return true;
    if (trimmed.len >= 5 and std.ascii.eqlIgnoreCase(trimmed[0..4], "git~")) {
        for (trimmed[4..]) |c| {
            if (!std.ascii.isDigit(c)) return false;
        }
        return true;
    }
    return false;
}

/// Returns true if any `/`- or `\`-separated segment of `p` matches `isGitMetadataSegment`.
pub fn hasGitMetadataSegment(p: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, p, "/\\");
    while (it.next()) |seg| {
        if (isGitMetadataSegment(seg)) return true;
    }
    return false;
}

/// Validates safe monorepo/archive `subdir` paths strictly against path traversal and git pathspec injection:
/// rejects empty/overlong paths, leading `/` or `-`, `\`, NUL/control chars, `:`, empty segments (`//` or trailing `/`),
/// `.` / `..` segments, and `.git` metadata directory targeting (case-insensitive, trailing dots/spaces, and `git~<digits>`).
pub fn isSafeSubdir(p: []const u8) bool {
    if (p.len == 0 or p.len > 512) return false;
    if (p[0] == '/' or p[0] == '-') return false;
    for (p) |c| {
        if (c == 0 or c == '\\' or c == ':' or c < 0x20 or c == 0x7f) return false;
    }
    var it = std.mem.splitScalar(u8, p, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or
            std.mem.eql(u8, seg, ".") or
            std.mem.eql(u8, seg, "..") or
            isGitMetadataSegment(seg))
        {
            return false;
        }
    }
    return true;
}

fn decodeFilePath(a: Allocator, path: []const u8) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var i: usize = 0;
    while (i < path.len) : (i += 1) {
        var c = path[i];
        if (c == '%') {
            if (i + 2 >= path.len or !std.ascii.isHex(path[i+1]) or !std.ascii.isHex(path[i+2])) return error.InvalidSpec;
            c = std.fmt.parseInt(u8, path[i+1..i+3], 16) catch return error.InvalidSpec;
            if (c == '/') return error.InvalidSpec;
            i += 2;
        }
        if (c < 32 or c == 127) return error.InvalidSpec;
        try buf.append(a, c);
    }
    return buf.toOwnedSlice(a);
}

/// Exact tags always use the tags namespace, even if a branch shares the name.
pub fn exactTag(a: Allocator, fields: *const qsyaml.Map) !?[]u8 {
    const tag = (fields.getOptionalString("tag", null) catch return error.InvalidVersion) orelse return null;
    if (fields.get("rev") != null or fields.get("version") != null) return error.ConflictingRevision;
    if (!isSafeSubdir(tag) or std.mem.indexOf(u8, tag, "..") != null or
        std.mem.indexOfAny(u8, tag, " ~^?*[") != null) return error.InvalidVersion;
    return try std.fmt.allocPrint(a, "refs/tags/{s}", .{tag});
}

fn localSpec(s: []const u8) ?[]const u8 {
    if (std.mem.startsWith(u8, s, "path:")) return s[5..];
    if (std.mem.startsWith(u8, s, "file:///")) return s[7..];
    if (std.mem.startsWith(u8, s, "file:") and !std.mem.startsWith(u8, s, "file://")) return s[5..];
    if (std.mem.startsWith(u8, s, "./") or std.mem.startsWith(u8, s, "../") or std.mem.startsWith(u8, s, "/")) return s;
    return null;
}

/// Returns true if `s` looks like a quickpack shorthand dependency specifier (used by `qpk add`, `qpk install`, and YAML `source:`).
pub fn looksLikeShorthandSpec(s: []const u8) bool {
    return localSpec(s) != null or std.mem.startsWith(u8, s, "backend:") or
        std.mem.startsWith(u8, s, "hf://") or
        std.mem.startsWith(u8, s, "github:") or
        std.mem.startsWith(u8, s, "git+") or
        std.mem.startsWith(u8, s, "git:") or
        std.mem.startsWith(u8, s, "path:") or
        std.mem.startsWith(u8, s, "https://") or
        std.mem.startsWith(u8, s, "http://");
}

/// Validates safe Git/HTTPS URLs (rejects leading `-`, whitespace/control chars, and `ext::` helper RCE).
pub fn isSafeGitUrl(u: []const u8) bool {
    if (u.len == 0 or u[0] == '-') return false;
    for (u) |c| {
        if (c <= 0x20 or c == 0x7f) return false;
    }
    return std.mem.startsWith(u8, u, "https://") or
        std.mem.startsWith(u8, u, "http://") or
        std.mem.startsWith(u8, u, "ssh://") or
        std.mem.startsWith(u8, u, "git://") or
        std.mem.startsWith(u8, u, "git@");
}

// ── Per-Endpoint Module Entrypoints ──────────────────────────────────────────

pub const EntrypointSpec = struct {
    library: []u8,
    symbol: ?[]u8 = null,
    shutdown_symbol: ?[]u8 = null,
    build: ?[]u8 = null,

    pub fn deinit(self: *EntrypointSpec, a: Allocator) void {
        a.free(self.library);
        if (self.symbol) |s| a.free(s);
        if (self.shutdown_symbol) |s| a.free(s);
        if (self.build) |b| a.free(b);
    }

    pub fn clone(self: *const EntrypointSpec, a: Allocator) !EntrypointSpec {
        const lib_d = try a.dupe(u8, self.library);
        errdefer a.free(lib_d);
        const sym_d = if (self.symbol) |s| try a.dupe(u8, s) else null;
        errdefer if (sym_d) |s| a.free(s);
        const shut_d = if (self.shutdown_symbol) |s| try a.dupe(u8, s) else null;
        errdefer if (shut_d) |s| a.free(s);
        const build_d = if (self.build) |b| try a.dupe(u8, b) else null;
        return .{
            .library = lib_d,
            .symbol = sym_d,
            .shutdown_symbol = shut_d,
            .build = build_d,
        };
    }
};

pub const EntrypointMap = std.StringArrayHashMapUnmanaged(EntrypointSpec);

pub fn deinitEntrypointMap(map: *EntrypointMap, a: Allocator) void {
    var it = map.iterator();
    while (it.next()) |kv| {
        a.free(kv.key_ptr.*);
        kv.value_ptr.deinit(a);
    }
    map.deinit(a);
}

/// Hierarchical entrypoint resolution:
/// 1. Exact match and progressively shorter `'-'`-delimited prefixes (e.g. `"a-b-c"` -> `"a-b"` -> `"a"`)
/// 2. `"default"`
pub fn resolveEntrypointFromMap(map: *const EntrypointMap, endpoint: []const u8) ?EntrypointSpec {
    if (resolveSpecificEntrypointFromMap(map, endpoint)) |spec| return spec;
    return map.get("default");
}

/// Resolves only an endpoint-specific match by iteratively stripping the last `'-'` segment
/// (e.g. `"a-b-c"` -> `"a-b"` -> `"a"`), excluding `"default"` unless `endpoint` is literally `"default"`.
pub fn resolveSpecificEntrypointFromMap(map: *const EntrypointMap, endpoint: []const u8) ?EntrypointSpec {
    var cur = endpoint;
    while (cur.len > 0) {
        if (map.get(cur)) |spec| return spec;
        if (std.mem.lastIndexOfScalar(u8, cur, '-')) |dash| {
            cur = cur[0..dash];
        } else {
            break;
        }
    }
    return null;
}

pub fn defaultHostEndpoint() []const u8 {
    return if (builtin.os.tag == .macos) "metal" else "cpu";
}

pub fn normalizeEndpointAlloc(allocator: Allocator, raw: []const u8) ![]u8 {
    const trimmed = std.mem.trim(u8, raw, " \t\r\n");
    const lower = try allocator.alloc(u8, trimmed.len);
    errdefer allocator.free(lower);
    for (trimmed, 0..) |c, i| {
        lower[i] = std.ascii.toLower(c);
    }
    if (!isSafeEndpointName(lower)) return error.InvalidEndpoint;
    return lower;
}

/// Determines active endpoint from:
/// 1. `explicit` (CLI `--endpoint`)
/// 2. `QUICKSILVER_ENDPOINT` environment variable
/// 3. Host default (`metal` on macOS, `cpu` otherwise).
pub fn detectActiveEndpointAlloc(
    allocator: Allocator,
    explicit: ?[]const u8,
    env_map: ?*const std.process.Environ.Map,
) ![]u8 {
    if (explicit) |ep| {
        if (ep.len > 0) return normalizeEndpointAlloc(allocator, ep);
    }
    if (env_map) |em| {
        if (em.get("QUICKSILVER_ENDPOINT")) |ep| {
            if (ep.len > 0) return normalizeEndpointAlloc(allocator, ep);
        }
    } else {
        if (std.c.getenv("QUICKSILVER_ENDPOINT")) |ep_c| {
            const ep = std.mem.span(ep_c);
            if (ep.len > 0) return normalizeEndpointAlloc(allocator, ep);
        }
    }
    return allocator.dupe(u8, defaultHostEndpoint());
}

pub fn parseEntrypointsMap(a: Allocator, src_map: *const qsyaml.Map, dst: *EntrypointMap) !void {
    var it = src_map.entries.iterator();
    while (it.next()) |kv| {
        const ep_name = kv.key_ptr.*;
        if (!isSafeEndpointName(ep_name)) return error.InvalidEndpoint;
        if (dst.contains(ep_name)) return error.DuplicateEndpoint;
        const ep_tbl = kv.value_ptr.asMap(ep_name, null) catch return error.InvalidEntrypoint;
        ep_tbl.expectOnly(&ENTRYPOINT_KEYS, null) catch return error.InvalidEntrypoint;

        const lib_raw = ep_tbl.getString("library", null) catch return error.InvalidEntrypoint;
        if (!isSafeRelPath(lib_raw)) return error.InvalidEntrypoint;

        const sym_opt = ep_tbl.getOptionalString("symbol", null) catch return error.InvalidEntrypoint;
        if (sym_opt) |s| {
            if (!isSafeCIdent(s)) return error.InvalidEntrypoint;
        }

        const shut_opt = ep_tbl.getOptionalString("shutdown_symbol", null) catch return error.InvalidEntrypoint;
        if (shut_opt) |sh| {
            if (!isSafeCIdent(sh)) return error.InvalidEntrypoint;
        }
        const build_opt = ep_tbl.getOptionalString("build", null) catch return error.InvalidEntrypoint;
        _ = ep_tbl.getOptionalString("target", null) catch return error.InvalidEntrypoint;
        _ = ep_tbl.getOptionalString("arch", null) catch return error.InvalidEntrypoint;

        const ep_key = try a.dupe(u8, ep_name);
        errdefer a.free(ep_key);
        const lib_d = try a.dupe(u8, lib_raw);
        errdefer a.free(lib_d);
        const sym_d = if (sym_opt) |s| try a.dupe(u8, s) else null;
        errdefer if (sym_d) |s| a.free(s);
        const shut_d = if (shut_opt) |sh| try a.dupe(u8, sh) else null;
        errdefer if (shut_d) |s| a.free(s);
        const build_d = if (build_opt) |bc| try a.dupe(u8, bc) else null;
        errdefer if (build_d) |b| a.free(b);

        try dst.put(a, ep_key, .{
            .library = lib_d,
            .symbol = sym_d,
            .shutdown_symbol = shut_d,
            .build = build_d,
        });
    }
}

pub fn writeSortedEntrypoints(
    w: *std.Io.Writer,
    allocator: Allocator,
    map: *const EntrypointMap,
    base_indent: []const u8,
) !void {
    const n = map.count();
    if (n == 0) return;

    const keys = try allocator.alloc([]const u8, n);
    defer allocator.free(keys);
    var idx: usize = 0;
    var it = map.iterator();
    while (it.next()) |kv| {
        keys[idx] = kv.key_ptr.*;
        idx += 1;
    }
    std.mem.sort([]const u8, keys, {}, struct {
        fn lessThan(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);

    for (keys) |ep_name| {
        const spec = map.get(ep_name).?;
        try w.writeAll(base_indent);
        try w.writeAll("  ");
        try qsyaml.writeScalar(w, ep_name);
        try w.writeAll(":\n");
        try w.print("{s}    library: ", .{base_indent});
        try qsyaml.writeScalar(w, spec.library);
        try w.writeByte('\n');
        if (spec.symbol) |sym| {
            try w.print("{s}    symbol: ", .{base_indent});
            try qsyaml.writeScalar(w, sym);
            try w.writeByte('\n');
        }
        if (spec.shutdown_symbol) |sh| {
            try w.print("{s}    shutdown_symbol: ", .{base_indent});
            try qsyaml.writeScalar(w, sh);
            try w.writeByte('\n');
        }
        if (spec.build) |bc| {
            try w.print("{s}    build: ", .{base_indent});
            try qsyaml.writeScalar(w, bc);
            try w.writeByte('\n');
        }
    }
}

/// Emits an unordered manifest string list in canonical byte order, or in
/// declaration order for compatibility with locks written by older releases.
fn writeStringList(w: *std.Io.Writer, allocator: Allocator, items: []const []u8, sort_lists: bool) !void {
    if (!sort_lists) {
        for (items) |item| {
            try w.writeAll("      - ");
            try qsyaml.writeScalar(w, item);
            try w.writeByte('\n');
        }
        return;
    }
    const order = try allocator.alloc(usize, items.len);
    defer allocator.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, items, struct {
        fn lessThan(all: []const []u8, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, all[a], all[b]);
        }
    }.lessThan);
    for (order) |idx| {
        try w.writeAll("      - ");
        try qsyaml.writeScalar(w, items[idx]);
        try w.writeByte('\n');
    }
}

// ── Manifest Schema ──────────────────────────────────────────────────────────

pub const PatchRef = struct {
    /// Relative path to a unified diff `.patch` file OR source overlay file (when `replace != null`).
    path: []u8,
    /// When non-null, copies `path` directly over `<dep_dir>/<replace>` instead of applying a unified diff.
    replace: ?[]u8 = null,

    pub fn deinit(self: *PatchRef, a: Allocator) void {
        a.free(self.path);
        if (self.replace) |r| a.free(r);
    }

    pub fn clone(self: *const PatchRef, a: Allocator) Allocator.Error!PatchRef {
        const p_d = try a.dupe(u8, self.path);
        errdefer a.free(p_d);
        const r_d = if (self.replace) |r| try a.dupe(u8, r) else null;
        return .{ .path = p_d, .replace = r_d };
    }
};

pub const LockedPatch = struct {
    path: []u8,
    sha256: []u8,

    pub fn deinit(self: *LockedPatch, a: Allocator) void {
        a.free(self.path);
        a.free(self.sha256);
    }
};

pub fn parsePatchList(a: Allocator, list: []const qsyaml.Node, dst: *std.ArrayListUnmanaged(PatchRef)) !void {
    for (list) |item| {
        switch (item) {
            .scalar => {
                const p_str = item.asString("patches", null) catch return error.InvalidPatch;
                if (!isSafeRelPath(p_str)) return error.InvalidPatch;
                const p_d = try a.dupe(u8, p_str);
                errdefer a.free(p_d);
                try dst.append(a, .{ .path = p_d, .replace = null });
            },
            .map => |*pmap| {
                pmap.expectOnly(&PATCH_MAP_KEYS, null) catch return error.InvalidPatch;
                const p_opt = pmap.getOptionalString("path", null) catch return error.InvalidPatch;
                const s_opt = pmap.getOptionalString("src", null) catch return error.InvalidPatch;
                if (p_opt != null and s_opt != null) return error.InvalidPatch;
                const p_str = p_opt orelse s_opt orelse return error.InvalidPatch;
                if (!isSafeRelPath(p_str)) return error.InvalidPatch;
                const rep_opt = pmap.getOptionalString("replace", null) catch return error.InvalidPatch;
                if (rep_opt) |rs| {
                    if (!isSafeRelPath(rs)) return error.InvalidPatch;
                }
                const p_d = try a.dupe(u8, p_str);
                errdefer a.free(p_d);
                const r_d = if (rep_opt) |rs| try a.dupe(u8, rs) else null;
                errdefer if (r_d) |r| a.free(r);
                try dst.append(a, .{ .path = p_d, .replace = r_d });
            },
            else => return error.InvalidPatch,
        }
    }
}

/// Per-dependency archive extraction bounds. `null` fields fall back to the
/// built-in bomb-protection defaults.
pub const DepLimits = struct {
    entries: ?u64 = null,
    bytes: ?u64 = null,
};

fn parseDepLimitsFromMap(m: *const qsyaml.Map) error{InvalidLimits}!DepLimits {
    m.expectOnly(&LIMITS_KEYS, null) catch return error.InvalidLimits;
    var limits: DepLimits = .{};
    if (m.getOptionalInt(u64, "entries", null) catch return error.InvalidLimits) |n| {
        if (n == 0) return error.InvalidLimits;
        limits.entries = n;
    }
    if (m.getOptionalInt(u64, "bytes", null) catch return error.InvalidLimits) |n| {
        if (n == 0) return error.InvalidLimits;
        limits.bytes = n;
    }
    if (limits.entries == null and limits.bytes == null) return error.InvalidLimits;
    return limits;
}

pub const DepSpec = struct {
    name: []u8,
    kind: DepKind = .asset,
    source: SourceKind = .github,
    repo: ?[]u8 = null,
    url: ?[]u8 = null,
    path: ?[]u8 = null,
    subdir: ?[]u8 = null,
    version: ?[]u8 = null,
    rev: ?[]u8 = null,
    ref_from_default: bool = false,
    sha256: ?[]u8 = null,
    build_cmd: ?[]u8 = null,
    archive_limits: ?DepLimits = null,
    endpoints: std.ArrayListUnmanaged([]u8) = .empty,
    adapter_recipe: ?[]u8 = null,
    adapter_overlay: ?adapter.AdapterOverlay = null,
    patches: std.ArrayListUnmanaged(PatchRef) = .empty,
    applied_recipe: ?[]u8 = null,
    files: std.ArrayListUnmanaged([]u8) = .empty,
    entrypoints: EntrypointMap = .empty,

    pub fn deinit(self: *DepSpec, a: Allocator) void {
        a.free(self.name);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.rev) |s| a.free(s);
        if (self.sha256) |s| a.free(s);
        if (self.build_cmd) |s| a.free(s);
        for (self.endpoints.items) |ep| a.free(ep);
        self.endpoints.deinit(a);
        if (self.adapter_recipe) |r| a.free(r);
        if (self.adapter_overlay) |*ov| ov.deinit(a);
        for (self.patches.items) |*p| p.deinit(a);
        self.patches.deinit(a);
        if (self.applied_recipe) |rn| a.free(rn);
        for (self.files.items) |f| a.free(f);
        self.files.deinit(a);
        deinitEntrypointMap(&self.entrypoints, a);
    }

    pub fn resolveEntrypoint(self: *const DepSpec, endpoint: []const u8) ?EntrypointSpec {
        return resolveEntrypointFromMap(&self.entrypoints, endpoint);
    }

    /// Returns true when this dependency applies to `active_endpoint`.
    /// Empty `endpoints:` applies to all endpoints; otherwise matches exact endpoint,
    /// `default`, or hierarchical `'-'` prefix (e.g. `rdna4` matches `rdna4-gfx1201`).
    pub fn matchesEndpoint(self: *const DepSpec, active_endpoint: []const u8) bool {
        if (self.endpoints.items.len == 0) return true;
        for (self.endpoints.items) |ep| {
            if (std.mem.eql(u8, ep, "default") or std.mem.eql(u8, ep, active_endpoint)) return true;
            if (active_endpoint.len > ep.len and
                std.mem.startsWith(u8, active_endpoint, ep) and
                active_endpoint[ep.len] == '-')
            {
                return true;
            }
        }
        return false;
    }
};

pub const ScriptEntry = struct {
    name: []u8,
    cmd: []u8,

    pub fn deinit(self: *ScriptEntry, a: Allocator) void {
        a.free(self.name);
        a.free(self.cmd);
    }
};

pub const ToolchainSpec = struct {
    quicksilver: []u8,
    repo: []u8,
    sha256: ?[]u8 = null,

    pub fn deinit(self: *ToolchainSpec, a: Allocator) void {
        a.free(self.quicksilver);
        a.free(self.repo);
        if (self.sha256) |s| a.free(s);
    }
};

pub const Manifest = struct {
    allocator: Allocator,
    name: []u8,
    version: []u8,
    has_package_section: bool = false,
    has_explicit_name: bool = false,
    has_explicit_version: bool = false,
    publishable: bool = true,
    description: ?[]u8 = null,
    license: ?[]u8 = null,
    license_policy: ?license.LicensePolicy = null,
    toolchain: ?ToolchainSpec = null,
    entrypoints: EntrypointMap = .empty,
    scripts: std.ArrayListUnmanaged(ScriptEntry) = .empty,
    deps: std.ArrayListUnmanaged(DepSpec) = .empty,

    pub fn initDefault(allocator: Allocator, pkg_name: []const u8) !Manifest {
        const name_dup = try allocator.dupe(u8, pkg_name);
        errdefer allocator.free(name_dup);
        const ver_dup = try allocator.dupe(u8, "0.1.0");
        return .{
            .allocator = allocator,
            .name = name_dup,
            .version = ver_dup,
        };
    }

    pub fn deinit(self: *Manifest) void {
        const a = self.allocator;
        a.free(self.name);
        a.free(self.version);
        if (self.description) |d| a.free(d);
        if (self.license) |l| a.free(l);
        if (self.license_policy) |*lp| lp.deinit(a);
        if (self.toolchain) |*tc| tc.deinit(a);
        deinitEntrypointMap(&self.entrypoints, a);
        for (self.scripts.items) |*s| s.deinit(a);
        self.scripts.deinit(a);
        for (self.deps.items) |*d| d.deinit(a);
        self.deps.deinit(a);
    }

    pub fn resolveEntrypoint(self: *const Manifest, endpoint: []const u8) ?EntrypointSpec {
        return resolveEntrypointFromMap(&self.entrypoints, endpoint);
    }

    pub fn findScript(self: *const Manifest, name: []const u8) ?[]const u8 {
        for (self.scripts.items) |s| {
            if (std.mem.eql(u8, s.name, name)) return s.cmd;
        }
        return null;
    }

    pub fn findDep(self: *Manifest, name: []const u8) ?*DepSpec {
        for (self.deps.items) |*d| {
            if (std.mem.eql(u8, d.name, name)) return d;
        }
        return null;
    }

    pub fn findDepConst(self: *const Manifest, name: []const u8) ?*const DepSpec {
        for (self.deps.items) |*d| {
            if (std.mem.eql(u8, d.name, name)) return d;
        }
        return null;
    }

    pub fn removeDep(self: *Manifest, name: []const u8) bool {
        for (self.deps.items, 0..) |*d, i| {
            if (std.mem.eql(u8, d.name, name)) {
                d.deinit(self.allocator);
                _ = self.deps.orderedRemove(i);
                return true;
            }
        }
        return false;
    }

    pub fn parseFromYaml(allocator: Allocator, text: []const u8) !Manifest {
        var doc = qsyaml.parse(allocator, text, .{ .max_bytes = manifest_max_bytes }) catch |err| {
            return if (err == error.EmptyDocument) error.InvalidManifest else err;
        };
        defer doc.deinit();

        var m: Manifest = blk: {
            const default_name = try allocator.dupe(u8, "quicksilver-app");
            errdefer allocator.free(default_name);
            const default_version = try allocator.dupe(u8, "0.1.0");
            break :blk .{
                .allocator = allocator,
                .name = default_name,
                .version = default_version,
            };
        };
        errdefer m.deinit();

        const root_map = doc.asMap(null) catch return error.InvalidManifest;
        root_map.expectOnly(&MANIFEST_ROOT_KEYS, null) catch return error.InvalidManifest;

        if (root_map.getOptionalInt(i64, "schema", null) catch return error.InvalidManifest) |sv| {
            if (sv > MANIFEST_SCHEMA_VERSION) {
                std.debug.print("qpk: manifest schema {d} requires a newer qpk; upgrade qpk\n", .{sv});
                return error.InvalidManifest;
            }
            if (sv != MANIFEST_SCHEMA_VERSION) return error.InvalidManifest;
        }

        // `package:` section (or optional root-level `name`/`version`/`description`/`license`).
        const explicit_pkg_map = root_map.getOptionalMap("package", null) catch return error.InvalidManifest;
        m.has_package_section = explicit_pkg_map != null;
        const pkg_map: *const qsyaml.Map = if (explicit_pkg_map) |pm| blk_pm: {
            pm.expectOnly(&PACKAGE_KEYS, null) catch return error.InvalidManifest;
            _ = pm.getOptionalString("kind", null) catch return error.InvalidManifest;
            _ = pm.getOptionalString("header", null) catch return error.InvalidManifest;
            _ = pm.getOptionalString("language", null) catch return error.InvalidManifest;
            _ = pm.getOptionalString("cli", null) catch return error.InvalidManifest;
            break :blk_pm pm;
        } else root_map;

        if (pkg_map.getOptionalString("name", null) catch return error.InvalidManifest) |n| {
            const dup_n = try allocator.dupe(u8, n);
            allocator.free(m.name);
            m.name = dup_n;
            m.has_explicit_name = explicit_pkg_map != null;
        }
        if (pkg_map.getOptionalString("version", null) catch return error.InvalidManifest) |v| {
            const dup_v = try allocator.dupe(u8, v);
            allocator.free(m.version);
            m.version = dup_v;
            m.has_explicit_version = explicit_pkg_map != null;
        }
        if (pkg_map.getOptionalBool("publish", null) catch return error.InvalidManifest) |pb| {
            m.publishable = pb;
        } else if (root_map.getOptionalBool("publish", null) catch return error.InvalidManifest) |pb| {
            m.publishable = pb;
        }
        if (pkg_map.getOptionalString("description", null) catch return error.InvalidManifest) |d| {
            m.description = try allocator.dupe(u8, d);
        }
        if (pkg_map.getOptionalString("license", null) catch return error.InvalidManifest) |l| {
            m.license = try allocator.dupe(u8, l);
        }

        const lic_a = root_map.get("licenses");
        const lic_b = root_map.get("license_policy");
        if (lic_a != null and lic_b != null) return error.InvalidLicensePolicy;
        if (lic_a orelse lic_b) |lp_val| {
            const lp_map = lp_val.asMap("licenses", null) catch return error.InvalidLicensePolicy;
            m.license_policy = try license.LicensePolicy.parseFromMap(allocator, lp_map);
        }

        if (root_map.getOptionalMap("toolchain", null) catch return error.InvalidManifest) |tc| {
            tc.expectOnly(&TOOLCHAIN_KEYS, null) catch return error.InvalidManifest;
            const qs_ver = (tc.getOptionalString("quicksilver", null) catch return error.InvalidManifest) orelse "main";
            const repo = (tc.getOptionalString("repo", null) catch return error.InvalidManifest) orelse DEFAULT_QS_REPO;
            const qs_d = try allocator.dupe(u8, qs_ver);
            errdefer allocator.free(qs_d);
            const repo_d = try allocator.dupe(u8, repo);
            errdefer allocator.free(repo_d);
            const sha_d = if (tc.getOptionalString("sha256", null) catch return error.InvalidManifest) |h| try allocator.dupe(u8, h) else null;
            m.toolchain = .{
                .quicksilver = qs_d,
                .repo = repo_d,
                .sha256 = sha_d,
            };
        }

        if (root_map.getOptionalList("endpoints", null) catch return error.InvalidEndpoint) |eps| {
            for (eps) |item| {
                const ep_s = item.asString("endpoints", null) catch return error.InvalidEndpoint;
                if (!isSafeEndpointName(ep_s)) return error.InvalidEndpoint;
            }
        }

        if (root_map.getOptionalMap("entrypoints", null) catch return error.InvalidEntrypoint) |ep_map| {
            try parseEntrypointsMap(allocator, ep_map, &m.entrypoints);
        }

        if (root_map.getOptionalMap("scripts", null) catch return error.InvalidManifest) |sc| {
            var it = sc.entries.iterator();
            while (it.next()) |kv| {
                const cmd = kv.value_ptr.asString(kv.key_ptr.*, null) catch return error.InvalidManifest;
                const sn = try allocator.dupe(u8, kv.key_ptr.*);
                errdefer allocator.free(sn);
                const sc_cmd = try allocator.dupe(u8, cmd);
                errdefer allocator.free(sc_cmd);
                try m.scripts.append(allocator, .{ .name = sn, .cmd = sc_cmd });
            }
        }

        for (DepKind.ALL) |kind| {
            try m.parseDepSection(allocator, root_map, kind.sectionPrefix(), kind);
        }
        try m.parseDepSection(allocator, root_map, "dependencies", .asset);

        return m;
    }

    fn parseDepSection(self: *Manifest, allocator: Allocator, root_map: *const qsyaml.Map, key: []const u8, kind: DepKind) !void {
        const tbl = (root_map.getOptionalMap(key, null) catch return error.InvalidManifest) orelse return;
        var ent_it = tbl.entries.iterator();
        while (ent_it.next()) |ekv| {
            switch (ekv.value_ptr.*) {
                .scalar => {
                    const shorthand = ekv.value_ptr.asString(ekv.key_ptr.*, null) catch return error.InvalidManifest;
                    var dep = try parseShorthandSpec(allocator, shorthand, ekv.key_ptr.*, kind);
                    errdefer dep.deinit(allocator);
                    if (self.findDepConst(dep.name) != null) return error.InvalidManifest;
                    try self.deps.append(allocator, dep);
                },
                .map => |*dmap| {
                    var dep = try parseDepFromMap(allocator, ekv.key_ptr.*, kind, dmap);
                    errdefer dep.deinit(allocator);
                    if (self.findDepConst(dep.name) != null) return error.InvalidManifest;
                    try self.deps.append(allocator, dep);
                },
                else => return error.InvalidManifest,
            }
        }
    }

    pub fn serialize(self: *const Manifest, allocator: Allocator) ![]u8 {
        return self.serializeOrder(allocator, true);
    }

    /// `sort_lists` false reproduces the declaration-order serialization used
    /// by locks written before unordered lists were canonicalized.
    pub fn serializeOrder(self: *const Manifest, allocator: Allocator, sort_lists: bool) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("schema: 1\npackage:\n  name: ");
        try qsyaml.writeScalar(w, self.name);
        try w.writeAll("\n  version: ");
        try qsyaml.writeScalar(w, self.version);
        try w.writeByte('\n');
        if (self.description) |d| {
            try w.writeAll("  description: ");
            try qsyaml.writeScalar(w, d);
            try w.writeByte('\n');
        }
        if (self.license) |l| {
            try w.writeAll("  license: ");
            try qsyaml.writeScalar(w, l);
            try w.writeByte('\n');
        }

        if (self.license_policy) |*lp| {
            try lp.serializeInto(w, allocator);
        }

        if (self.toolchain) |tc| {
            try w.writeAll("\ntoolchain:\n  quicksilver: ");
            try qsyaml.writeScalar(w, tc.quicksilver);
            try w.writeAll("\n  repo: ");
            try qsyaml.writeScalar(w, tc.repo);
            try w.writeByte('\n');
            if (tc.sha256) |h| {
                try w.writeAll("  sha256: ");
                try qsyaml.writeScalar(w, h);
                try w.writeByte('\n');
            }
        }

        if (self.entrypoints.count() > 0) {
            try w.writeAll("\nentrypoints:\n");
            try writeSortedEntrypoints(w, allocator, &self.entrypoints, "");
        }

        if (self.scripts.items.len > 0) {
            const order = try allocator.alloc(usize, self.scripts.items.len);
            defer allocator.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.scripts.items, struct {
                fn lessThan(items: []const ScriptEntry, a: usize, b: usize) bool {
                    return std.mem.lessThan(u8, items[a].name, items[b].name);
                }
            }.lessThan);

            try w.writeAll("\nscripts:\n");
            for (order) |si| {
                const s = self.scripts.items[si];
                try w.writeAll("  ");
                try qsyaml.writeScalar(w, s.name);
                try w.writeAll(": ");
                try qsyaml.writeScalar(w, s.cmd);
                try w.writeByte('\n');
            }
        }

        // Group dependencies by `DepKind` in canonical order, sorted by name within each group,
        // so emitted YAML never duplicates top-level mapping keys and is 100% deterministic.
        for (DepKind.ALL) |kind| {
            var indices: std.ArrayListUnmanaged(usize) = .empty;
            defer indices.deinit(allocator);
            for (self.deps.items, 0..) |d, di| {
                if (d.kind == kind) try indices.append(allocator, di);
            }
            if (indices.items.len == 0) continue;
            std.mem.sort(usize, indices.items, self.deps.items, struct {
                fn lessThan(items: []const DepSpec, a: usize, b: usize) bool {
                    return std.mem.lessThan(u8, items[a].name, items[b].name);
                }
            }.lessThan);

            try w.print("\n{s}:\n", .{kind.sectionPrefix()});
            for (indices.items) |di| {
                const d = &self.deps.items[di];
                try w.writeAll("  ");
                try qsyaml.writeScalar(w, d.name);
                try w.writeAll(":\n    source: ");
                try qsyaml.writeScalar(w, d.source.asString());
                try w.writeByte('\n');
                if (d.repo) |r| {
                    try w.writeAll("    repo: ");
                    try qsyaml.writeScalar(w, r);
                    try w.writeByte('\n');
                }
                if (d.url) |u| {
                    try w.writeAll("    url: ");
                    try qsyaml.writeScalar(w, u);
                    try w.writeByte('\n');
                }
                if (d.path) |p| {
                    try w.writeAll("    path: ");
                    try qsyaml.writeScalar(w, p);
                    try w.writeByte('\n');
                }
                if (d.subdir) |sd| {
                    try w.writeAll("    subdir: ");
                    try qsyaml.writeScalar(w, sd);
                    try w.writeByte('\n');
                }
                if (d.version) |ver| {
                    try w.writeAll("    version: ");
                    try qsyaml.writeScalar(w, ver);
                    try w.writeByte('\n');
                }
                if (d.rev) |rv| {
                    try w.writeAll("    rev: ");
                    try qsyaml.writeScalar(w, rv);
                    try w.writeByte('\n');
                }
                if (d.sha256) |h| {
                    try w.writeAll("    sha256: ");
                    try qsyaml.writeScalar(w, h);
                    try w.writeByte('\n');
                }
                if (d.build_cmd) |bc| {
                    try w.writeAll("    build: ");
                    try qsyaml.writeScalar(w, bc);
                    try w.writeByte('\n');
                }
                if (d.archive_limits) |limits| {
                    try w.writeAll("    limits:\n");
                    if (limits.entries) |n| try w.print("      entries: {d}\n", .{n});
                    if (limits.bytes) |n| try w.print("      bytes: {d}\n", .{n});
                }
                if (d.endpoints.items.len > 0) {
                    try w.writeAll("    endpoints:\n");
                    try writeStringList(w, allocator, d.endpoints.items, sort_lists);
                }
                if (d.adapter_recipe) |rec| {
                    try w.writeAll("    adapter: ");
                    try qsyaml.writeScalar(w, rec);
                    try w.writeByte('\n');
                } else if (d.adapter_overlay) |*ov| {
                    try w.writeAll("    adapter:\n");
                    try ov.serializeInto(w, allocator, "    ");
                }
                if (d.patches.items.len > 0) {
                    try w.writeAll("    patches:\n");
                    for (d.patches.items) |p| {
                        if (p.replace) |rep| {
                            try w.writeAll("      - path: ");
                            try qsyaml.writeScalar(w, p.path);
                            try w.writeAll("\n        replace: ");
                            try qsyaml.writeScalar(w, rep);
                            try w.writeByte('\n');
                        } else {
                            try w.writeAll("      - ");
                            try qsyaml.writeScalar(w, p.path);
                            try w.writeByte('\n');
                        }
                    }
                }
                if (d.files.items.len > 0) {
                    try w.writeAll("    files:\n");
                    try writeStringList(w, allocator, d.files.items, sort_lists);
                }
                if (d.entrypoints.count() > 0) {
                    try w.writeAll("    entrypoints:\n");
                    try writeSortedEntrypoints(w, allocator, &d.entrypoints, "    ");
                }
            }
        }

        return aw.toOwnedSlice();
    }

};

fn setOptDup(a: Allocator, slot: *?[]u8, value: []const u8) !void {
    const dup = try a.dupe(u8, value);
    if (slot.*) |old| a.free(old);
    slot.* = dup;
}

fn parseDepFromMap(
    a: Allocator,
    name: []const u8,
    default_kind: DepKind,
    entries: *const qsyaml.Map,
) !DepSpec {
    if (isGitMetadataSegment(name)) {
        std.debug.print("qpk: refusing dependency '{s}': git metadata name is not allowed\n", .{name});
        return error.GitMetadataPath;
    }
    if (!isSafeName(name)) return error.InvalidName;
    entries.expectOnly(&DEP_KEYS, null) catch return error.InvalidManifest;

    var kind = default_kind;
    if (entries.getOptionalString("kind", null) catch return error.InvalidManifest) |ks| {
        kind = DepKind.fromString(ks) orelse return error.InvalidManifest;
    }

    var dep: DepSpec = blk_init: {
        if (entries.getOptionalString("source", null) catch return error.InvalidSource) |ss| {
            if (SourceKind.fromString(ss)) |sk| {
                break :blk_init .{
                    .name = try a.dupe(u8, name),
                    .kind = kind,
                    .source = sk,
                };
            }
            if (looksLikeShorthandSpec(ss)) {
                break :blk_init try parseShorthandSpec(a, ss, name, kind);
            }
            return error.InvalidSource;
        } else if (entries.get("path") != null) {
            break :blk_init .{
                .name = try a.dupe(u8, name),
                .kind = kind,
                .source = .path,
            };
        } else if (entries.get("url") != null) {
            break :blk_init .{
                .name = try a.dupe(u8, name),
                .kind = kind,
                .source = .url,
            };
        } else {
            break :blk_init .{
                .name = try a.dupe(u8, name),
                .kind = kind,
                .source = .github,
            };
        }
    };
    errdefer dep.deinit(a);

    if (entries.getOptionalString("repo", null) catch return error.InvalidManifest) |s| {
        const split = try splitSubdir(s, 0);
        try setOptDup(a, &dep.repo, split.base);
        if (split.subdir) |sd| {
            try setOptDup(a, &dep.subdir, sd);
        }
    }
    if (entries.getOptionalString("url", null) catch return error.InvalidManifest) |s| {
        const start_pos = if (std.mem.indexOf(u8, s, "://")) |si|
            (std.mem.indexOfScalarPos(u8, s, si + 3, '/') orelse s.len)
        else
            0;
        const split = try splitSubdir(s, start_pos);
        try setOptDup(a, &dep.url, split.base);
        if (split.subdir) |sd| {
            try setOptDup(a, &dep.subdir, sd);
        }
    }
    if (entries.getOptionalString("path", null) catch return error.InvalidManifest) |s| try setOptDup(a, &dep.path, s);
    if (entries.getOptionalString("subdir", null) catch return error.InvalidSubdir) |s| {
        if (!isSafeSubdir(s)) return error.InvalidSubdir;
        try setOptDup(a, &dep.subdir, s);
    }
    if (entries.getOptionalString("version", null) catch return error.InvalidVersion) |v| {
        var parsed_range = semver.Range.parse(a, v) catch return error.InvalidVersion;
        parsed_range.deinit(a);
        try setOptDup(a, &dep.version, v);
        if (entries.get("rev") == null) {
            if (dep.rev) |old_rev| {
                a.free(old_rev);
                dep.rev = null;
            }
            dep.ref_from_default = false;
        }
    }
    if (try exactTag(a, entries)) |tag| {
        if (dep.rev) |prev| a.free(prev);
        if (dep.version) |prev| a.free(prev);
        dep.version = null;
        dep.rev = tag;
        dep.ref_from_default = false;
    } else if (entries.getOptionalString("rev", null) catch return error.InvalidVersion) |s| {
        try setOptDup(a, &dep.rev, s);
        dep.ref_from_default = false;
    }
    if (entries.getOptionalString("sha256", null) catch return error.InvalidManifest) |s| try setOptDup(a, &dep.sha256, s);
    if (entries.getOptionalString("build", null) catch return error.InvalidManifest) |s| try setOptDup(a, &dep.build_cmd, s);
    if (entries.getOptionalMap("limits", null) catch return error.InvalidLimits) |lim_map| {
        dep.archive_limits = try parseDepLimitsFromMap(lim_map);
    }
    if (entries.getOptionalList("endpoints", null) catch return error.InvalidEndpoint) |arr| {
        for (arr) |item| {
            const ep_s = item.asString("endpoints", null) catch return error.InvalidEndpoint;
            if (!isSafeEndpointName(ep_s)) return error.InvalidEndpoint;
            const ep_dup = try a.dupe(u8, ep_s);
            errdefer a.free(ep_dup);
            try dep.endpoints.append(a, ep_dup);
        }
    }
    if (entries.get("adapter")) |ad_val| {
        switch (ad_val.*) {
            .scalar => {
                const recipe = ad_val.asString("adapter", null) catch return error.InvalidAdapter;
                if (!isSafeRelPath(recipe)) return error.InvalidAdapter;
                try setOptDup(a, &dep.adapter_recipe, recipe);
            },
            .map => |*amap| {
                dep.adapter_overlay = try adapter.AdapterOverlay.parseFromMap(a, amap);
            },
            else => return error.InvalidAdapter,
        }
    }
    if (entries.getOptionalList("patches", null) catch return error.InvalidPatch) |arr| {
        try parsePatchList(a, arr, &dep.patches);
    }
    if (entries.getOptionalList("files", null) catch return error.InvalidManifest) |arr| {
        for (arr) |item| {
            const fs = item.asString("files", null) catch return error.InvalidManifest;
            const f_dup = try a.dupe(u8, fs);
            errdefer a.free(f_dup);
            try dep.files.append(a, f_dup);
        }
    }
    if (entries.getOptionalMap("entrypoints", null) catch return error.InvalidEntrypoint) |ep_m| {
        try parseEntrypointsMap(a, ep_m, &dep.entrypoints);
    }
    if (entries.getOptionalMap("endpoint_overrides", null) catch return error.InvalidEntrypoint) |ov_m| {
        try parseEntrypointsMap(a, ov_m, &dep.entrypoints);
    }
    return dep;
}

fn sanitizeName(a: Allocator, raw: []const u8) ![]u8 {
    var trimmed = std.mem.trimEnd(u8, raw, "/");
    if (std.mem.endsWith(u8, trimmed, ".git")) trimmed = trimmed[0 .. trimmed.len - 4];
    const base = if (std.mem.lastIndexOfScalar(u8, trimmed, '/')) |idx| trimmed[idx + 1 ..] else trimmed;
    if (base.len == 0) return error.InvalidName;
    const out = try a.alloc(u8, base.len);
    errdefer a.free(out);
    for (base, 0..) |c, i| {
        out[i] = if (std.ascii.isAlphanumeric(c) or c == '_' or c == '-') std.ascii.toLower(c) else '_';
    }
    if (!isSafeName(out)) return error.InvalidName;
    return out;
}

const SplitSubdir = struct {
    base: []const u8,
    subdir: ?[]const u8,
};

fn splitSubdir(raw: []const u8, start_pos: usize) !SplitSubdir {
    if (start_pos <= raw.len) {
        if (std.mem.indexOfPos(u8, raw, start_pos, "//")) |ds| {
            const base = raw[0..ds];
            const sub = raw[ds + 2 ..];
            if (!isSafeSubdir(sub)) return error.InvalidSubdir;
            return .{ .base = base, .subdir = sub };
        }
    }
    return .{ .base = raw, .subdir = null };
}

fn applyShorthandRef(a: Allocator, dep: *DepSpec, ref_opt: ?[]const u8, default_rev: []const u8) !void {
    const ref_str = ref_opt orelse {
        dep.rev = try a.dupe(u8, default_rev);
        dep.ref_from_default = true;
        return;
    };
    if (ref_str.len == 0) return error.InvalidSpec;
    dep.ref_from_default = false;
    const kind = semver.classifyShorthandRef(a, ref_str) catch return error.InvalidVersion;
    switch (kind) {
        .version_range => {
            dep.version = try a.dupe(u8, ref_str);
            dep.rev = null;
        },
        .literal_ref => {
            dep.rev = try a.dupe(u8, ref_str);
            dep.version = null;
        },
    }
}

/// Default git revision for `backend:metal` shorthand: derived at build time from the
/// host checkout (never a hand-maintained commit pin).
pub fn defaultMetalBackendRev() []const u8 {
    return qpk_build_opts.host_metal_backend_rev;
}

/// Minimal repository file subset required to build `libquickmetal.dylib` from source
/// (`zig build quickmetal -Doptimize=ReleaseFast`) without importing unrelated packages
/// or the root `quickpack.yaml`.
pub const metal_backend_files = [_][]const u8{
    "build.zig",
    "build.zig.zon",
    "include",
    "src",
    "packages/backends/quickmetal",
    "packages/fsopen",
    "packages/groups",
    "packages/qsenv",
    "packages/qsyaml",
    "packages/quickdevice",
    "packages/quickformats",
    "scripts/build_graph_audit.zig",
    "scripts/qs_aot.zig",
    "scripts/ci/fetch-pinned.sh",
    "scripts/ci/pins.tsv",
    "THIRD-PARTY-MLX.txt",
};

/// Parses npm/cargo/terraform-style shorthand package specs (with optional `//<subdir>` monorepo subpath
/// and `@<ref_or_semver_range>`):
/// - `backend:<metal|cuda>[@rev|^range]` -> Quicksilver GPU backend extension
/// - `hf://org/model[//subdir][@rev]` -> Hugging Face weight package
/// - `github:owner/repo[//subdir][@ref|^range]` -> GitHub kernel/lib/backend package
/// - `git+https://host/org/repo.git[//subdir][@rev|^range]` or `git:https://...` or `git+ssh://...` -> custom Git server
/// - `https://host/path/file.tar.gz[//subdir][#sha256=<hex>]` -> direct URL asset or archive
/// - `path:../local-pkg[//subdir]` -> local path package
pub fn parseShorthandSpec(
    a: Allocator,
    spec_in: []const u8,
    explicit_name: ?[]const u8,
    explicit_kind: ?DepKind,
) !DepSpec {
    var spec = spec_in;
    var sha_opt: ?[]const u8 = null;
    if (std.mem.indexOf(u8, spec, "#sha256=")) |hash_idx| {
        sha_opt = spec[hash_idx + "#sha256=".len ..];
        spec = spec[0..hash_idx];
    }

    if (explicit_name) |en| {
        if (isGitMetadataSegment(en)) {
            std.debug.print("qpk: refusing dependency '{s}': git metadata name is not allowed\n", .{en});
            return error.GitMetadataPath;
        }
        if (!isSafeName(en)) return error.InvalidName;
    }

    if (std.mem.startsWith(u8, spec, "backend:")) {
        const rest = spec["backend:".len..];
        const at = std.mem.lastIndexOfScalar(u8, rest, '@');
        const bname = if (at) |i| rest[0..i] else rest;
        const ref_opt: ?[]const u8 = if (at) |i| rest[i + 1 ..] else null;
        if (std.mem.eql(u8, bname, "rdna")) {
            return error.UnsupportedBackendRdna;
        }
        const metal = std.mem.eql(u8, bname, "metal");
        if (!(metal or std.mem.eql(u8, bname, "cuda"))) {
            return error.InvalidSpec;
        }
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try std.fmt.allocPrint(a, "quick{s}", .{bname});
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .backend, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, "quicksilver-ai/quicksilver");
        try applyShorthandRef(a, &dep, ref_opt, if (metal) defaultMetalBackendRev() else "main");
        if (metal) {
            for (metal_backend_files) |path| {
                const copy = try a.dupe(u8, path);
                errdefer a.free(copy);
                try dep.files.append(a, copy);
            }
            const ep = try a.dupe(u8, "metal");
            errdefer a.free(ep);
            const lib = try a.dupe(u8, "zig-out/lib/libquickmetal.dylib");
            errdefer a.free(lib);
            const symbol = try a.dupe(u8, "qs_backend_plugin_init");
            errdefer a.free(symbol);
            // Keep compiler caches out of the installed package and its scan, and skip
            // AOT metallib precompilation (the host library owns precompiled shaders;
            // quickmetal only exports the backend vtable).
            dep.build_cmd = try a.dupe(u8,
                \\zig build quickmetal -Doptimize=ReleaseFast -Dprecompile-metal=false --cache-dir "$TMPDIR/zig"
            );
            try dep.entrypoints.put(a, ep, .{ .library = lib, .symbol = symbol });
        } else {
            dep.build_cmd = try std.fmt.allocPrint(a, "zig build quick{s} -Doptimize=ReleaseFast", .{bname});
        }
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "hf://")) {
        const rest = spec["hf://".len..];
        const at = std.mem.lastIndexOfScalar(u8, rest, '@');
        const before_ref = if (at) |i| rest[0..i] else rest;
        const rev = if (at) |i| rest[i + 1 ..] else "main";
        if (rev.len == 0) return error.InvalidSpec;
        const split = try splitSubdir(before_ref, 0);
        if (!isSafeRelPath(split.base)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .weight, .source = .hf };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, split.base);
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        dep.rev = try a.dupe(u8, rev);
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "github:")) {
        const rest = spec["github:".len..];
        const at = std.mem.lastIndexOfScalar(u8, rest, '@');
        const before_ref = if (at) |i| rest[0..i] else rest;
        const ref_opt: ?[]const u8 = if (at) |i| rest[i + 1 ..] else null;
        const split = try splitSubdir(before_ref, 0);
        if (!isSafeRelPath(split.base)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .kernel, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, split.base);
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        try applyShorthandRef(a, &dep, ref_opt, "main");
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "git+") or std.mem.startsWith(u8, spec, "git:")) {
        const rest = spec[4..];
        const path_start: usize = if (std.mem.indexOf(u8, rest, "://")) |si|
            (std.mem.indexOfScalarPos(u8, rest, si + 3, '/') orelse rest.len)
        else if (std.mem.startsWith(u8, rest, "git@"))
            (std.mem.indexOfScalarPos(u8, rest, 4, ':') orelse rest.len)
        else
            return error.InvalidSpec;

        const rev_at: ?usize = if (path_start < rest.len) blk_at: {
            const local_at = std.mem.lastIndexOfScalar(u8, rest[path_start..], '@') orelse break :blk_at null;
            break :blk_at path_start + local_at;
        } else null;

        const before_ref = if (rev_at) |i| rest[0..i] else rest;
        const ref_opt: ?[]const u8 = if (rev_at) |i| rest[i + 1 ..] else null;
        const split = try splitSubdir(before_ref, path_start);
        if (!isSafeGitUrl(split.base)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .kernel, .source = .git };
        errdefer dep.deinit(a);
        dep.url = try a.dupe(u8, split.base);
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        try applyShorthandRef(a, &dep, ref_opt, "HEAD");
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    if (localSpec(spec)) |p| {
        const decoded = if (std.mem.startsWith(u8, spec, "file:")) try decodeFilePath(a, p) else null;
        defer if (decoded) |bytes| a.free(bytes);
        const split = try splitSubdir(decoded orelse p, 0);
        if (split.base.len == 0 or split.base[0] == '-') return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .lib, .source = .path };
        errdefer dep.deinit(a);
        dep.path = try a.dupe(u8, split.base);
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        return dep;
    }

    if (std.mem.startsWith(u8, spec, "https://") or std.mem.startsWith(u8, spec, "http://")) {
        const scheme_end = (std.mem.indexOf(u8, spec, "://") orelse 0) + 3;
        const path_start = std.mem.indexOfScalarPos(u8, spec, scheme_end, '/') orelse spec.len;
        const split = try splitSubdir(spec, path_start);
        if (!isSafeGitUrl(split.base)) return error.InvalidSpec;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try sanitizeName(a, split.subdir orelse split.base);
        var dep: DepSpec = .{ .name = nm, .kind = explicit_kind orelse .asset, .source = .url };
        errdefer dep.deinit(a);
        dep.url = try a.dupe(u8, split.base);
        dep.subdir = if (split.subdir) |sd| try a.dupe(u8, sd) else null;
        dep.sha256 = if (sha_opt) |h| try a.dupe(u8, h) else null;
        return dep;
    }

    return error.InvalidSpec;
}

// ── Deterministic YAML Lockfile (`quickpack.lock`) ───────────────────────────

pub const LockEntry = struct {
    name: []u8,
    kind: DepKind,
    source: SourceKind,
    resolved: []u8,
    subdir: ?[]u8 = null,
    version: ?[]u8 = null,
    commit: ?[]u8 = null,
    adapter: ?[]u8 = null,
    license: ?[]u8 = null,
    recipe: ?[]u8 = null,
    patches: std.ArrayListUnmanaged(LockedPatch) = .empty,
    limits: ?DepLimits = null,
    sha256: []u8,
    /// Independently owned hex digests. Legacy locks only record sha256.
    source_sha256: ?[]u8 = null,
    identity_sha256: ?[64]u8 = null,
    request_sha256: ?[64]u8 = null,
    git_ref: ?[]u8 = null,
    prepared_sha256: ?[]u8 = null,
    transitive: bool = false,
    required_by: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *LockEntry, a: Allocator) void {
        a.free(self.name);
        a.free(self.resolved);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.commit) |s| a.free(s);
        if (self.adapter) |s| a.free(s);
        if (self.license) |s| a.free(s);
        if (self.recipe) |s| a.free(s);
        for (self.patches.items) |*lp| lp.deinit(a);
        self.patches.deinit(a);
        a.free(self.sha256);
        if (self.source_sha256) |digest| a.free(digest);
        if (self.git_ref) |ref| a.free(ref);
        if (self.prepared_sha256) |digest| a.free(digest);
        for (self.required_by.items) |r| a.free(r);
        self.required_by.deinit(a);
    }

    pub fn addRequester(self: *LockEntry, a: Allocator, requester: []const u8) Allocator.Error!void {
        for (self.required_by.items) |existing| {
            if (std.mem.eql(u8, existing, requester)) return;
        }
        const dup = try a.dupe(u8, requester);
        errdefer a.free(dup);
        try self.required_by.append(a, dup);
        std.mem.sort([]u8, self.required_by.items, {}, struct {
            fn lessThan(_: void, x: []u8, y: []u8) bool {
                return std.mem.lessThan(u8, x, y);
            }
        }.lessThan);
    }

    pub fn hasRequester(self: *const LockEntry, requester: []const u8) bool {
        for (self.required_by.items) |existing| {
            if (std.mem.eql(u8, existing, requester)) return true;
        }
        return false;
    }
};

pub const TREE_DIGEST_ALGO = "sha256-tree-v2";
pub const TREE_DIGEST_PREFIX = "sha256-tree-v2:";

pub const TreeDigest = struct {
    pub const Algo = enum { v1_legacy, sha256_tree_v2 };
    algo: Algo,
    hex: []const u8,
};

pub fn validDigest(value: []const u8) bool {
    if (value.len != 64) return false;
    for (value) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

pub fn isFullCommitSha(value: []const u8) bool {
    if (value.len != 40 and value.len != 64) return false;
    for (value) |c| if (!std.ascii.isHex(c)) return false;
    return true;
}

pub fn validContentPin(value: []const u8) bool {
    if (validDigest(value)) return true;
    if (std.mem.startsWith(u8, value, TREE_DIGEST_PREFIX)) {
        return validDigest(value[TREE_DIGEST_PREFIX.len..]);
    }
    return false;
}

/// Validates that a locked entry for a remote source carries an immutable full commit SHA.
pub fn validateLockedCommit(entry: *const LockEntry) error{UnpinnedLockEntry}!void {
    switch (entry.source) {
        .github, .git, .hf => {
            const commit = entry.commit orelse {
                std.debug.print("qpk: locked dependency '{s}' is missing a full commit SHA; run `qpk lock` to refresh {s}\n", .{ entry.name, LOCK_FILE });
                return error.UnpinnedLockEntry;
            };
            if (!isFullCommitSha(commit)) {
                std.debug.print("qpk: locked dependency '{s}' has non-immutable commit '{s}'; run `qpk lock` to refresh {s}\n", .{ entry.name, commit, LOCK_FILE });
                return error.UnpinnedLockEntry;
            }
        },
        .url, .path => {},
    }
}

/// Single owner for validating an immutable locked dependency pin:
/// requires a `sha256-tree-v2` content digest for every entry AND a full commit SHA for
/// remote sources (`.github`, `.git`, `.hf`). Returns the 64-hex tree digest slice.
pub fn validateLockedPin(entry: *const LockEntry) error{ LegacyDigest, UnsupportedDigestAlgorithm, InvalidLockfile, UnpinnedLockEntry }![]const u8 {
    const hex = try requireTreeDigestV2(entry.sha256, entry.name);
    try validateLockedCommit(entry);
    return hex;
}

pub fn parseTreeDigest(raw: []const u8) error{ UnsupportedDigestAlgorithm, InvalidLockfile }!TreeDigest {
    if (std.mem.indexOfScalar(u8, raw, ':')) |colon| {
        const algo = raw[0..colon];
        const hex = raw[colon + 1 ..];
        if (std.mem.eql(u8, algo, TREE_DIGEST_ALGO)) {
            if (!validDigest(hex)) return error.InvalidLockfile;
            return .{ .algo = .sha256_tree_v2, .hex = hex };
        }
        if (std.mem.eql(u8, algo, "sha256-tree-v1")) {
            if (!validDigest(hex)) return error.InvalidLockfile;
            return .{ .algo = .v1_legacy, .hex = hex };
        }
        std.debug.print(
            "qpk: unsupported tree digest algorithm '{s}'; run `rm quickpack.lock && qpk lock` to refresh to {s}\n",
            .{ algo, TREE_DIGEST_ALGO },
        );
        return error.UnsupportedDigestAlgorithm;
    }
    if (!validDigest(raw)) return error.InvalidLockfile;
    return .{ .algo = .v1_legacy, .hex = raw };
}

pub fn formatTreeDigestV2(a: Allocator, hex: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}{s}", .{ TREE_DIGEST_PREFIX, hex });
}

pub fn requireTreeDigestV2(raw: []const u8, pkg_name: []const u8) error{ LegacyDigest, UnsupportedDigestAlgorithm, InvalidLockfile }![]const u8 {
    const td = try parseTreeDigest(raw);
    if (td.algo != .sha256_tree_v2) {
        std.debug.print(
            "qpk: legacy v1 tree digest for '{s}'; run `qpk lock` to refresh quickpack.lock to {s}\n",
            .{ pkg_name, TREE_DIGEST_ALGO },
        );
        return error.LegacyDigest;
    }
    return td.hex;
}

fn optionalLockDigest(a: Allocator, tbl: *const qsyaml.Map, key: []const u8) !?[]u8 {
    const digest = (tbl.getOptionalString(key, null) catch return error.InvalidLockfile) orelse return null;
    if (!validDigest(digest)) return error.InvalidLockfile;
    return try a.dupe(u8, digest);
}

fn optionalTreeDigest(a: Allocator, tbl: *const qsyaml.Map, key: []const u8) !?[]u8 {
    const digest = (tbl.getOptionalString(key, null) catch return error.InvalidLockfile) orelse return null;
    _ = try parseTreeDigest(digest);
    return try a.dupe(u8, digest);
}

/// Frames a single field into a SHA-256 stream as a little-endian u64 byte length
/// followed by the raw bytes. Shared by lockfile resolution fingerprints and approval digests.
pub fn hashField(h: *std.crypto.hash.sha2.Sha256, bytes: []const u8) void {
    var size: [8]u8 = undefined;
    std.mem.writeInt(u64, &size, bytes.len, .little);
    h.update(&size);
    h.update(bytes);
}

pub const BASE_INPUTS_TAG = "qpk-base-inputs-v1";
pub const BASE_INPUTS_PREFIX = "qpk-base-inputs-v1:";

pub const BaseIdentity = struct {
    tag: []const u8,
    hex: []const u8,
};

/// Parses a versioned `base_identity_sha256` string (`"<tag>:<64-hex>"`).
/// Unknown encoding tags fail closed with `error.LegacyLockfile`; malformed syntax
/// or invalid hex fails with `error.InvalidLockfile`.
pub fn parseBaseIdentity(raw: []const u8) error{ LegacyLockfile, InvalidLockfile }!BaseIdentity {
    const colon = std.mem.indexOfScalar(u8, raw, ':') orelse return error.InvalidLockfile;
    const tag = raw[0..colon];
    const hex = raw[colon + 1 ..];
    if (!isSafeName(tag) or hex.len == 0) return error.InvalidLockfile;
    if (!std.mem.eql(u8, tag, BASE_INPUTS_TAG)) return error.LegacyLockfile;
    if (!validDigest(hex)) return error.InvalidLockfile;
    return .{ .tag = tag, .hex = hex };
}

/// Formats a raw 32-byte base-inputs digest as `"qpk-base-inputs-v1:<64-hex>"`.
pub fn formatBaseIdentity(a: Allocator, digest: *const [32]u8) Allocator.Error![]u8 {
    const hex = std.fmt.bytesToHex(digest.*, .lower);
    return std.fmt.allocPrint(a, "{s}{s}", .{ BASE_INPUTS_PREFIX, &hex });
}

fn hashTaggedBytes(h: *std.crypto.hash.sha2.Sha256, tag: []const u8, value: []const u8) void {
    hashField(h, tag);
    hashField(h, value);
}

fn hashTaggedU64(h: *std.crypto.hash.sha2.Sha256, tag: []const u8, value: u64) void {
    var buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &buf, value, .little);
    hashTaggedBytes(h, tag, &buf);
}

fn hashEntrypointMap(
    h: *std.crypto.hash.sha2.Sha256,
    a: Allocator,
    tag: []const u8,
    map: *const EntrypointMap,
) Allocator.Error!void {
    const n = map.count();
    if (n == 0) return;
    const keys = try a.alloc([]const u8, n);
    defer a.free(keys);
    var idx: usize = 0;
    var it = map.iterator();
    while (it.next()) |kv| {
        keys[idx] = kv.key_ptr.*;
        idx += 1;
    }
    std.mem.sort([]const u8, keys, {}, struct {
        fn lessThan(_: void, x: []const u8, y: []const u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lessThan);

    hashTaggedU64(h, tag, n);
    for (keys) |ep_name| {
        const spec = map.get(ep_name).?;
        hashField(h, ep_name);
        hashField(h, spec.library);
        if (spec.symbol) |v| hashTaggedBytes(h, "symbol", v);
        if (spec.shutdown_symbol) |v| hashTaggedBytes(h, "shutdown_symbol", v);
        if (spec.build) |v| hashTaggedBytes(h, "build", v);
        hashField(h, "end");
    }
}

/// Computes the 32-byte SHA-256 digest of a dependency's base inputs under the
/// versioned `qpk-base-inputs-v1` encoding: all install-affecting inputs EXCEPT
/// `version`, `rev`, and `endpoints`, with unordered lists/maps sorted and
/// default/empty optional fields omitted so new optional fields keep old hashes.
pub fn baseIdentityDigest(a: Allocator, dep: *const DepSpec) Allocator.Error![32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashField(&h, BASE_INPUTS_TAG);

    hashTaggedBytes(&h, "name", dep.name);
    hashTaggedBytes(&h, "kind", dep.kind.sectionPrefix());
    hashTaggedBytes(&h, "source", dep.source.asString());

    if (dep.repo) |r| hashTaggedBytes(&h, "repo", r);
    if (dep.url) |u| {
        const norm_u = if (dep.source == .git) std.mem.trimEnd(u8, u, "/") else u;
        hashTaggedBytes(&h, "url", norm_u);
    }
    if (dep.path) |p| {
        const norm_p = if (std.mem.eql(u8, p, "/")) p else std.mem.trimEnd(u8, p, "/");
        hashTaggedBytes(&h, "path", norm_p);
    }
    if (dep.subdir) |sd| hashTaggedBytes(&h, "subdir", sd);
    if (dep.sha256) |s| hashTaggedBytes(&h, "sha256", s);
    if (dep.build_cmd) |bc| hashTaggedBytes(&h, "build", bc);

    if (dep.archive_limits) |lim| {
        if (lim.entries) |n| hashTaggedU64(&h, "limits.entries", n);
        if (lim.bytes) |n| hashTaggedU64(&h, "limits.bytes", n);
    }

    if (dep.adapter_recipe) |rec| {
        hashTaggedBytes(&h, "adapter_recipe", rec);
    } else if (dep.adapter_overlay) |*ov| {
        if (ov.kind) |v| hashTaggedBytes(&h, "adapter.kind", v);
        if (ov.language) |v| hashTaggedBytes(&h, "adapter.language", v);
        if (ov.build) |v| hashTaggedBytes(&h, "adapter.build", v);
        if (ov.library) |v| hashTaggedBytes(&h, "adapter.library", v);
        if (ov.symbol) |v| hashTaggedBytes(&h, "adapter.symbol", v);
        if (ov.shutdown_symbol) |v| hashTaggedBytes(&h, "adapter.shutdown_symbol", v);
        if (ov.include) |v| hashTaggedBytes(&h, "adapter.include", v);
        if (ov.header) |v| hashTaggedBytes(&h, "adapter.header", v);
        if (ov.shim) |v| hashTaggedBytes(&h, "adapter.shim", v);
        if (ov.env.count() > 0) {
            const keys = try a.alloc([]const u8, ov.env.count());
            defer a.free(keys);
            var ki: usize = 0;
            var it = ov.env.iterator();
            while (it.next()) |kv| {
                keys[ki] = kv.key_ptr.*;
                ki += 1;
            }
            std.mem.sort([]const u8, keys, {}, struct {
                fn lessThan(_: void, x: []const u8, y: []const u8) bool {
                    return std.mem.lessThan(u8, x, y);
                }
            }.lessThan);
            hashTaggedU64(&h, "adapter.env", keys.len);
            for (keys) |k| {
                hashField(&h, k);
                hashField(&h, ov.env.get(k).?);
            }
        }
        try hashEntrypointMap(&h, a, "adapter.entrypoints", &ov.entrypoints);
        if (ov.extra_deps.items.len > 0) {
            const order = try a.alloc(usize, ov.extra_deps.items.len);
            defer a.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, ov.extra_deps.items, struct {
                fn lessThan(items: []const adapter.ExtraDep, x: usize, y: usize) bool {
                    const ord = std.mem.order(u8, items[x].name, items[y].name);
                    if (ord != .eq) return ord == .lt;
                    if (items[x].kind != items[y].kind) return @intFromEnum(items[x].kind) < @intFromEnum(items[y].kind);
                    return @intFromEnum(items[x].source) < @intFromEnum(items[y].source);
                }
            }.lessThan);
            hashTaggedU64(&h, "adapter.extra_deps", order.len);
            for (order) |idx| {
                const ed = &ov.extra_deps.items[idx];
                hashField(&h, ed.name);
                hashField(&h, ed.kind.sectionPrefix());
                hashField(&h, ed.source.asString());
                if (ed.repo) |v| hashTaggedBytes(&h, "repo", v);
                if (ed.url) |v| hashTaggedBytes(&h, "url", v);
                if (ed.path) |v| hashTaggedBytes(&h, "path", v);
                if (ed.subdir) |v| hashTaggedBytes(&h, "subdir", v);
                if (ed.version) |v| hashTaggedBytes(&h, "version", v);
                if (ed.rev) |v| hashTaggedBytes(&h, "rev", v);
                if (ed.sha256) |v| hashTaggedBytes(&h, "sha256", v);
                if (ed.build_cmd) |v| hashTaggedBytes(&h, "build", v);
                hashField(&h, "end");
            }
        }
    }

    if (dep.patches.items.len > 0) {
        hashTaggedU64(&h, "patches", dep.patches.items.len);
        for (dep.patches.items) |p| {
            hashField(&h, p.path);
            if (p.replace) |rep| {
                hashField(&h, "replace");
                hashField(&h, rep);
            } else {
                hashField(&h, "diff");
            }
        }
    }

    if (dep.files.items.len > 0) {
        const order = try a.alloc(usize, dep.files.items.len);
        defer a.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, dep.files.items, struct {
            fn lessThan(items: []const []u8, x: usize, y: usize) bool {
                return std.mem.lessThan(u8, items[x], items[y]);
            }
        }.lessThan);
        hashTaggedU64(&h, "files", order.len);
        for (order) |idx| {
            hashField(&h, dep.files.items[idx]);
        }
    }

    try hashEntrypointMap(&h, a, "entrypoints", &dep.entrypoints);

    var digest: [32]u8 = undefined;
    h.final(&digest);
    return digest;
}

/// Computes the versioned base-inputs hash string (`"qpk-base-inputs-v1:<64-hex>"`).
pub fn baseIdentitySha256(a: Allocator, dep: *const DepSpec) Allocator.Error![]u8 {
    const digest = try baseIdentityDigest(a, dep);
    return formatBaseIdentity(a, &digest);
}

pub const Lockfile = struct {
    allocator: Allocator,
    entries: std.ArrayListUnmanaged(LockEntry) = .empty,
    resolution: ?[64]u8 = null,
    /// Set when parsed from a legacy `version: 1` lockfile. A lock written
    /// without a resolution is a current-schema partial lock instead.
    legacy_v1: bool = false,

    // Frame each field so target and device boundaries cannot collide.
    pub fn fingerprint(self: *const Lockfile, m: *const Manifest, endpoint: []const u8, device: ?[]const u8, builds: bool, recipes: [32]u8) ![64]u8 {
        return self.fingerprintOrder(m, endpoint, device, builds, recipes, true);
    }

    pub fn fingerprintOrder(self: *const Lockfile, m: *const Manifest, endpoint: []const u8, device: ?[]const u8, builds: bool, recipes: [32]u8, sort_lists: bool) ![64]u8 {
        const a = self.allocator;
        const project = try m.serializeOrder(a, sort_lists);
        defer a.free(project);
        var graph = self.*;
        graph.resolution = null;
        // Existing resolution fingerprints hash the legacy version 1 graph
        // header with the resolution marker removed.
        const packages = try graph.serializeWithHeader(a, true);
        defer a.free(packages);
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        for ([_][]const u8{ "qpk-resolution-v2", project, endpoint, device orelse "", if (builds) "build" else "no-build", &recipes, packages }) |field| {
            hashField(&hash, field);
        }
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        return std.fmt.bytesToHex(digest, .lower);
    }

    pub fn clearRequesters(self: *Lockfile) void {
        for (self.entries.items) |*e| {
            for (e.required_by.items) |name| self.allocator.free(name);
            e.required_by.clearRetainingCapacity();
        }
    }

    pub fn pruneUnvisited(self: *Lockfile) void {
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            if (self.entries.items[i].required_by.items.len == 0) {
                var stale = self.entries.swapRemove(i);
                stale.deinit(self.allocator);
            }
        }
    }

    pub fn init(allocator: Allocator) Lockfile {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Lockfile) void {
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
    }

    pub fn findEntry(self: *const Lockfile, name: []const u8) ?*const LockEntry {
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn findEntryMut(self: *Lockfile, name: []const u8) ?*LockEntry {
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn upsert(self: *Lockfile, entry: LockEntry) !void {
        for (self.entries.items) |*existing| {
            if (std.mem.eql(u8, existing.name, entry.name)) {
                existing.deinit(self.allocator);
                existing.* = entry;
                return;
            }
        }
        try self.entries.append(self.allocator, entry);
    }

    // Slot names are global across dependency kinds. Treat ASCII case aliases
    // as collisions so a lock remains portable to case-insensitive stores.
    fn validateSlots(self: *const Lockfile, a: Allocator) !void {
        if (self.resolution) |digest| {
            if (!validDigest(&digest)) return error.InvalidLockfile;
        }
        var slots: std.StringArrayHashMapUnmanaged(u8) = .empty;
        defer {
            for (slots.keys()) |key| a.free(key);
            slots.deinit(a);
        }
        for (self.entries.items) |e| {
            if (!isSafeName(e.name)) return error.InvalidLockfile;
            _ = try parseTreeDigest(e.sha256);
            if (e.source_sha256) |digest| {
                _ = try parseTreeDigest(digest);
            }
            if (e.prepared_sha256) |digest| {
                _ = try parseTreeDigest(digest);
            }
            for (e.patches.items) |patch| {
                if (!validDigest(patch.sha256)) return error.InvalidLockfile;
            }
            if (e.limits) |limits| {
                if (limits.entries == null and limits.bytes == null) return error.InvalidLockfile;
                if ((limits.entries orelse 1) == 0 or (limits.bytes orelse 1) == 0) return error.InvalidLockfile;
            }
            const key = try a.dupe(u8, e.name);
            errdefer a.free(key);
            for (key) |*c| c.* = std.ascii.toLower(c.*);
            if (slots.contains(key)) return error.InvalidLockfile;
            try slots.put(a, key, 0);
        }
    }

    pub fn parseFromYaml(allocator: Allocator, text: []const u8) !Lockfile {
        var doc = qsyaml.parse(allocator, text, .{ .max_bytes = lock_max_bytes }) catch |err| {
            return if (err == error.EmptyDocument) error.InvalidLockfile else err;
        };
        defer doc.deinit();

        var lf = Lockfile.init(allocator);
        errdefer lf.deinit();

        const root_map = doc.asMap(null) catch return error.InvalidLockfile;
        const version = root_map.getInt(i64, "version", null) catch return error.InvalidLockfile;
        if (version == 2) {
            root_map.expectOnly(&LOCK_V2_ROOT_KEYS, null) catch return error.InvalidLockfile;
            if (root_map.getNullableString("resolution", null) catch return error.InvalidLockfile) |digest| {
                if (!validDigest(digest)) return error.InvalidLockfile;
                lf.resolution = digest[0..64].*;
            }
        } else if (version == 1) {
            root_map.expectOnly(&LOCK_V1_ROOT_KEYS, null) catch return error.InvalidLockfile;
            lf.legacy_v1 = true;
        } else {
            if (version > LOCK_MAX_VERSION) {
                std.debug.print("qpk: lockfile version {d} requires a newer qpk; upgrade qpk\n", .{version});
            }
            return error.InvalidLockfile;
        }
        const pkgs = root_map.getMap("packages", null) catch return error.InvalidLockfile;

        var it = pkgs.entries.iterator();
        while (it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (isGitMetadataSegment(name)) return error.GitMetadataPath;
            if (!isSafeName(name)) return error.InvalidName;
            const tbl = kv.value_ptr.asMap(name, null) catch return error.InvalidLockfile;
            tbl.expectOnly(&LOCK_ENTRY_KEYS, null) catch return error.InvalidLockfile;

            const kind_s = tbl.getString("kind", null) catch return error.InvalidLockfile;
            const kind = DepKind.fromString(kind_s) orelse return error.InvalidLockfile;
            const src_s = tbl.getString("source", null) catch return error.InvalidLockfile;
            const source = SourceKind.fromString(src_s) orelse return error.InvalidLockfile;
            const n_d = try allocator.dupe(u8, name);
            errdefer allocator.free(n_d);
            const r_d = try allocator.dupe(u8, tbl.getString("resolved", null) catch return error.InvalidLockfile);
            errdefer allocator.free(r_d);

            var sd_d: ?[]u8 = null;
            errdefer if (sd_d) |s| allocator.free(s);
            if (tbl.getOptionalString("subdir", null) catch return error.InvalidSubdir) |sd| {
                if (!isSafeSubdir(sd)) return error.InvalidSubdir;
                sd_d = try allocator.dupe(u8, sd);
            }

            var ver_d: ?[]u8 = null;
            errdefer if (ver_d) |s| allocator.free(s);
            if (tbl.getOptionalString("version", null) catch return error.InvalidLockfile) |ver_s| {
                ver_d = try allocator.dupe(u8, ver_s);
            }

            var com_d: ?[]u8 = null;
            errdefer if (com_d) |s| allocator.free(s);
            if (tbl.getOptionalString("commit", null) catch return error.InvalidLockfile) |com_s| {
                com_d = try allocator.dupe(u8, com_s);
            }

            var ad_d: ?[]u8 = null;
            errdefer if (ad_d) |s| allocator.free(s);
            if (tbl.getOptionalString("adapter", null) catch return error.InvalidLockfile) |ad_s| {
                ad_d = try allocator.dupe(u8, ad_s);
            }

            var lic_d: ?[]u8 = null;
            errdefer if (lic_d) |s| allocator.free(s);
            if (tbl.getOptionalString("license", null) catch return error.InvalidLockfile) |lic_s| {
                lic_d = try allocator.dupe(u8, lic_s);
            }

            var rec_d: ?[]u8 = null;
            errdefer if (rec_d) |s| allocator.free(s);
            if (tbl.getOptionalString("recipe", null) catch return error.InvalidLockfile) |rec_s| {
                rec_d = try allocator.dupe(u8, rec_s);
            }

            var locked_patches: std.ArrayListUnmanaged(LockedPatch) = .empty;
            errdefer {
                for (locked_patches.items) |*lp| lp.deinit(allocator);
                locked_patches.deinit(allocator);
            }
            if (tbl.getOptionalList("patches", null) catch return error.InvalidLockfile) |arr| {
                for (arr) |item| {
                    const pm = item.asMap("patches", null) catch return error.InvalidLockfile;
                    pm.expectOnly(&LOCK_PATCH_KEYS, null) catch return error.InvalidLockfile;
                    const pp = pm.getString("path", null) catch return error.InvalidLockfile;
                    if (!isSafePatchSourcePath(pp)) return error.InvalidPatch;
                    const ps = pm.getString("sha256", null) catch return error.InvalidLockfile;
                    if (!validDigest(ps)) return error.InvalidLockfile;
                    const pp_d = try allocator.dupe(u8, pp);
                    errdefer allocator.free(pp_d);
                    const ps_d = try allocator.dupe(u8, ps);
                    errdefer allocator.free(ps_d);
                    try locked_patches.append(allocator, .{ .path = pp_d, .sha256 = ps_d });
                }
            }

            var locked_limits: ?DepLimits = null;
            if (tbl.getOptionalMap("limits", null) catch return error.InvalidLockfile) |lim_map| {
                locked_limits = parseDepLimitsFromMap(lim_map) catch return error.InvalidLockfile;
            }

            const ip_given = tbl.getString("install_path", null) catch return error.InvalidLockfile;
            const ip_want = try store.lockInstallPath(allocator, kind, name);
            defer allocator.free(ip_want);
            if (!std.mem.eql(u8, ip_want, ip_given)) return error.InvalidLockfile;
            const s_d = try allocator.dupe(u8, tbl.getString("sha256", null) catch return error.InvalidLockfile);
            errdefer allocator.free(s_d);

            if (r_d.len == 0) return error.InvalidLockfile;
            _ = try parseTreeDigest(s_d);
            const source_digest = try optionalTreeDigest(allocator, tbl, "source_sha256");
            errdefer if (source_digest) |digest| allocator.free(digest);
            const identity = try optionalLockDigest(allocator, tbl, "identity_sha256");
            defer if (identity) |digest| allocator.free(digest);
            const request = try optionalLockDigest(allocator, tbl, "request_sha256");
            defer if (request) |digest| allocator.free(digest);
            const git_ref = if (tbl.getOptionalString("git_ref", null) catch return error.InvalidLockfile) |ref| try allocator.dupe(u8, ref) else null;
            errdefer if (git_ref) |ref| allocator.free(ref);
            const prepared_digest = try optionalTreeDigest(allocator, tbl, "prepared_sha256");
            errdefer if (prepared_digest) |digest| allocator.free(digest);
            const transitive = (tbl.getOptionalBool("transitive", null) catch return error.InvalidLockfile) orelse false;

            var req_by: std.ArrayListUnmanaged([]u8) = .empty;
            errdefer {
                for (req_by.items) |r| allocator.free(r);
                req_by.deinit(allocator);
            }
            if (tbl.getOptionalList("required_by", null) catch return error.InvalidLockfile) |arr| {
                for (arr) |item| {
                    const rs = item.asString("required_by", null) catch return error.InvalidLockfile;
                    const r_dup = try allocator.dupe(u8, rs);
                    errdefer allocator.free(r_dup);
                    try req_by.append(allocator, r_dup);
                }
            }

            try lf.entries.append(allocator, .{
                .name = n_d,
                .kind = kind,
                .source = source,
                .resolved = r_d,
                .subdir = sd_d,
                .version = ver_d,
                .commit = com_d,
                .adapter = ad_d,
                .license = lic_d,
                .recipe = rec_d,
                .patches = locked_patches,
                .limits = locked_limits,
                .sha256 = s_d,
                .source_sha256 = source_digest,
                .identity_sha256 = if (identity) |digest| digest[0..64].* else null,
                .request_sha256 = if (request) |digest| digest[0..64].* else null,
                .git_ref = git_ref,
                .prepared_sha256 = prepared_digest,
                .transitive = transitive,
                .required_by = req_by,
            });
        }
        try lf.validateSlots(allocator);
        return lf;
    }

    pub fn serialize(self: *const Lockfile, allocator: Allocator) ![]u8 {
        return self.serializeWithHeader(allocator, false);
    }

    /// Current-schema locks are written as version 2 with either a resolution
    /// digest or an explicit `resolution: null` partial marker. `legacy_header`
    /// reproduces the version 1 graph header hashed by resolution fingerprints.
    fn serializeWithHeader(self: *const Lockfile, allocator: Allocator, legacy_header: bool) ![]u8 {
        try self.validateSlots(allocator);
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("# Auto-generated by quickpack (qpk). Do not edit manually.\n");
        if (legacy_header) {
            try w.writeAll("version: 1\n");
        } else if (self.resolution) |digest| {
            try w.print("version: 2\nresolution: \"{s}\"\n", .{&digest});
        } else {
            try w.writeAll("version: 2\nresolution: null\n");
        }
        if (self.entries.items.len == 0) {
            try w.writeAll("packages: {}\n");
            return aw.toOwnedSlice();
        }

        const order = try allocator.alloc(usize, self.entries.items.len);
        defer allocator.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, self.entries.items, struct {
            fn lessThan(items: []const LockEntry, a: usize, b: usize) bool {
                return std.mem.lessThan(u8, items[a].name, items[b].name);
            }
        }.lessThan);

        try w.writeAll("packages:\n");
        for (order) |ei| {
            const e = &self.entries.items[ei];
            try w.writeAll("  ");
            try qsyaml.writeScalar(w, e.name);
            try w.writeAll(":\n    kind: ");
            try qsyaml.writeScalar(w, e.kind.sectionPrefix());
            try w.writeAll("\n    source: ");
            try qsyaml.writeScalar(w, e.source.asString());
            try w.writeAll("\n    resolved: ");
            try qsyaml.writeScalar(w, e.resolved);
            if (e.subdir) |sd| {
                try w.writeAll("\n    subdir: ");
                try qsyaml.writeScalar(w, sd);
            }
            if (e.version) |ver| {
                try w.writeAll("\n    version: ");
                try qsyaml.writeScalar(w, ver);
            }
            if (e.identity_sha256) |digest| {
                try w.writeAll("\n    identity_sha256: ");
                try qsyaml.writeScalar(w, &digest);
            }
            if (e.request_sha256) |digest| {
                try w.writeAll("\n    request_sha256: ");
                try qsyaml.writeScalar(w, &digest);
            }
            if (e.git_ref) |ref| {
                try w.writeAll("\n    git_ref: ");
                try qsyaml.writeScalar(w, ref);
            }
            if (e.commit) |com| {
                try w.writeAll("\n    commit: ");
                try qsyaml.writeScalar(w, com);
            }
            if (e.adapter) |ad| {
                try w.writeAll("\n    adapter: ");
                try qsyaml.writeScalar(w, ad);
            }
            if (e.license) |lic| {
                try w.writeAll("\n    license: ");
                try qsyaml.writeScalar(w, lic);
            }
            if (e.recipe) |rec| {
                try w.writeAll("\n    recipe: ");
                try qsyaml.writeScalar(w, rec);
            }
            if (e.patches.items.len > 0) {
                try w.writeAll("\n    patches:");
                for (e.patches.items) |lp| {
                    try w.writeAll("\n      - path: ");
                    try qsyaml.writeScalar(w, lp.path);
                    try w.writeAll("\n        sha256: ");
                    try qsyaml.writeScalar(w, lp.sha256);
                }
            }
            if (e.limits) |limits| {
                try w.writeAll("\n    limits:");
                if (limits.entries) |n| try w.print("\n      entries: {d}", .{n});
                if (limits.bytes) |n| try w.print("\n      bytes: {d}", .{n});
            }
            const derived_path = try store.lockInstallPath(allocator, e.kind, e.name);
            defer allocator.free(derived_path);
            try w.writeAll("\n    install_path: ");
            try qsyaml.writeScalar(w, derived_path);
            try w.writeAll("\n    sha256: ");
            try qsyaml.writeScalar(w, e.sha256);
            if (e.source_sha256) |digest| {
                try w.writeAll("\n    source_sha256: ");
                try qsyaml.writeScalar(w, digest);
            }
            if (e.prepared_sha256) |digest| {
                try w.writeAll("\n    prepared_sha256: ");
                try qsyaml.writeScalar(w, digest);
            }
            if (e.transitive) {
                try w.writeAll("\n    transitive: true");
            }
            if (e.required_by.items.len > 0) {
                const rb_order = try allocator.alloc(usize, e.required_by.items.len);
                defer allocator.free(rb_order);
                for (rb_order, 0..) |*slot, i| slot.* = i;
                std.mem.sort(usize, rb_order, e.required_by.items, struct {
                    fn lessThan(items: []const []u8, a: usize, b: usize) bool {
                        return std.mem.lessThan(u8, items[a], items[b]);
                    }
                }.lessThan);
                try w.writeAll("\n    required_by:");
                for (rb_order) |ri| {
                    try w.writeAll("\n      - ");
                    try qsyaml.writeScalar(w, e.required_by.items[ri]);
                }
            }
            try w.writeByte('\n');
        }
        return aw.toOwnedSlice();
    }

    /// Deterministically generates `THIRD_PARTY_NOTICES.md` for all direct + transitive entries in this lockfile.
    /// Reads every package folder through `st`; a missing package folder fails with
    /// `error.PackageNotInstalled` after naming the missing packages.
    pub fn generateNotices(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        st: *const store.Store,
        project_name: []const u8,
        project_version: []const u8,
    ) ![]u8 {
        const inputs = try allocator.alloc(license.NoticeEntryInput, self.entries.items.len);
        defer allocator.free(inputs);
        for (self.entries.items, 0..) |*e, i| {
            inputs[i] = .{
                .name = e.name,
                .kind = e.kind.sectionPrefix(),
                .source = e.source.asString(),
                .resolved = e.resolved,
                .subdir = e.subdir,
                .version = e.version,
                .commit = e.commit,
                .license = e.license,
                .sha256 = e.sha256,
                .transitive = e.transitive,
            };
        }
        return license.generateNotices(allocator, io, st, project_name, project_version, inputs);
    }

    /// Notices text for a lock with no entries (no package folder to open).
    pub fn generateNoticesEmpty(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        project_name: []const u8,
        project_version: []const u8,
    ) ![]u8 {
        _ = io;
        if (self.entries.items.len != 0) return error.NotInstalled;
        return license.generateNoticesEmpty(allocator, project_name, project_version);
    }
};

test "Q1 rejects unsupported schemas and incomplete locks" {
    const a = std.testing.allocator;
    for ([_][]const u8{
        "",
        "version: 1\n",
        "version: 9\npackages: {}\n",
        "version: 1\npackages:\n  foo: {}\n",
        "version: 1\nresolution: null\npackages: {}\n",
        "version: 2\npackages: {}\n",
        "version: 2\nresolution: 1\npackages: {}\n",
        "version: 2\nresolution: \"short\"\npackages: {}\n",
    }) |bad| {
        try std.testing.expectError(error.InvalidLockfile, Lockfile.parseFromYaml(a, bad));
    }
    try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(a, "schema: 9\n"));
}

test "Q1 distinguishes partial v2 locks from legacy v1" {
    const a = std.testing.allocator;
    var v1 = try Lockfile.parseFromYaml(a, "version: 1\npackages: {}\n");
    defer v1.deinit();
    try std.testing.expect(v1.legacy_v1);
    try std.testing.expect(v1.resolution == null);

    // Writers emit the current schema even without a resolution: an explicit
    // `resolution: null` partial marker, distinct from a legacy v1 lock.
    const partial_bytes = try v1.serialize(a);
    defer a.free(partial_bytes);
    try std.testing.expectEqualStrings(
        "# Auto-generated by quickpack (qpk). Do not edit manually.\nversion: 2\nresolution: null\npackages: {}\n",
        partial_bytes,
    );
    var partial = try Lockfile.parseFromYaml(a, partial_bytes);
    defer partial.deinit();
    try std.testing.expect(!partial.legacy_v1);
    try std.testing.expect(partial.resolution == null);
    const again = try partial.serialize(a);
    defer a.free(again);
    try std.testing.expectEqualStrings(partial_bytes, again);

    // Fingerprint graphs keep the legacy v1 header so existing resolutions stay valid.
    var m = try Manifest.parseFromYaml(a, "package:\n  name: demo\n");
    defer m.deinit();
    const recipes: [32]u8 = @splat(0);
    const partial_fp = try partial.fingerprint(&m, "metal", null, true, recipes);
    const v1_fp = try v1.fingerprint(&m, "metal", null, true, recipes);
    try std.testing.expectEqualStrings(&partial_fp, &v1_fp);
    // Golden resolution fingerprint pinned on unmodified base before digest-framing refactor.
    try std.testing.expectEqualStrings(
        "abd605064242a9d5dbbd351773b96bb7fed5133e36208947365c30b8a2f94a3b",
        &v1_fp,
    );
}

test "Q1 migrate v1, bind target and build mode, canonical round trip" {
    const a = std.testing.allocator;
    var lf = try Lockfile.parseFromYaml(a, "version: 1\npackages: {}\n");
    defer lf.deinit();
    try std.testing.expect(lf.resolution == null);
    var m = try Manifest.parseFromYaml(a, "package:\n  name: demo\n");
    defer m.deinit();
    const recipes: [32]u8 = @splat(0);
    lf.resolution = try lf.fingerprint(&m, "metal", null, true, recipes);
    const bytes = try lf.serialize(a);
    defer a.free(bytes);
    var parsed = try Lockfile.parseFromYaml(a, bytes);
    defer parsed.deinit();
    const again = try parsed.serialize(a);
    defer a.free(again);
    try std.testing.expectEqualStrings(bytes, again);
    const same = try parsed.fingerprint(&m, "metal", null, true, recipes);
    const other = try parsed.fingerprint(&m, "cpu", null, true, recipes);
    const skipped = try parsed.fingerprint(&m, "metal", null, false, recipes);
    try std.testing.expectEqualStrings(&parsed.resolution.?, &same);
    try std.testing.expect(!std.mem.eql(u8, &same, &other));
    try std.testing.expect(!std.mem.eql(u8, &same, &skipped));
}

test "Q1 optional source and prepared digests round trip and reject malformed values" {
    const a = std.testing.allocator;
    const source = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const prepared = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const base = "version: 1\npackages:\n  demo:\n    kind: libs\n    source: path\n    resolved: upstream\n    install_path: .quickpack/libs/demo\n    sha256: " ++ prepared ++ "\n";
    const with_source = base ++ "    source_sha256: " ++ source ++ "\n";
    const with_both = with_source ++ "    prepared_sha256: " ++ prepared ++ "\n";
    const prepared_only = base ++ "    prepared_sha256: " ++ prepared ++ "\n";
    for ([_][]const u8{ base, with_source, prepared_only, with_both }, 0..) |fixture, i| {
        var lf = try Lockfile.parseFromYaml(a, fixture);
        defer lf.deinit();
        const bytes = try lf.serialize(a);
        defer a.free(bytes);
        var parsed = try Lockfile.parseFromYaml(a, bytes);
        defer parsed.deinit();
        const entry = parsed.findEntry("demo").?;
        try std.testing.expectEqualStrings(if (i == 1 or i == 3) source else "", entry.source_sha256 orelse "");
        try std.testing.expectEqualStrings(if (i > 1) prepared else "", entry.prepared_sha256 orelse "");
        const again = try parsed.serialize(a);
        defer a.free(again);
        try std.testing.expectEqualStrings(bytes, again);
        if (entry.prepared_sha256) |digest| {
            digest[0] = 'x';
            try std.testing.expectError(error.InvalidLockfile, parsed.serialize(a));
        }
    }
    for ([_][]const u8{
        base ++ "    source_sha256: null\n",
        base ++ "    source_sha256: short\n",
        with_source ++ "    prepared_sha256: " ++ source ++ "a\n",
        with_source ++ "    prepared_sha256: z" ++ source[1..] ++ "\n",
        base ++ "  other:\n    kind: libs\n    source: path\n    resolved: other\n    install_path: .quickpack/libs/demo\n    sha256: " ++ source ++ "\n",
        base ++ "  Demo:\n    kind: libs\n    source: path\n    resolved: other\n    install_path: .quickpack/libs/Demo\n    sha256: " ++ source ++ "\n",
    }) |bad| {
        try std.testing.expectError(error.InvalidLockfile, Lockfile.parseFromYaml(a, bad));
    }

    // Versioned tree digest: v2 accepted, unknown algorithm refused, v1 fails closed in requireTreeDigestV2.
    const v2_hex = "sha256-tree-v2:" ++ prepared;
    const td_v2 = try parseTreeDigest(v2_hex);
    try std.testing.expectEqual(TreeDigest.Algo.sha256_tree_v2, td_v2.algo);
    try std.testing.expectEqualStrings(prepared, try requireTreeDigestV2(v2_hex, "demo"));
    try std.testing.expectError(error.LegacyDigest, requireTreeDigestV2(prepared, "demo"));
    try std.testing.expectError(error.LegacyDigest, requireTreeDigestV2("sha256-tree-v1:" ++ prepared, "demo"));
    try std.testing.expectError(error.UnsupportedDigestAlgorithm, parseTreeDigest("sha256-tree-v9:" ++ prepared));
    const bad_algo_lock = "version: 2\nresolution: null\npackages:\n  demo:\n    kind: libs\n    source: path\n    resolved: upstream\n    install_path: .quickpack/libs/demo\n    sha256: \"sha256-tree-v9:" ++ prepared ++ "\"\n";
    try std.testing.expectError(error.UnsupportedDigestAlgorithm, Lockfile.parseFromYaml(a, bad_algo_lock));
}

test "hashField frames u64 little-endian length then bytes" {
    var actual_h = std.crypto.hash.sha2.Sha256.init(.{});
    hashField(&actual_h, "ab");
    var actual: [32]u8 = undefined;
    actual_h.final(&actual);

    var expected_h = std.crypto.hash.sha2.Sha256.init(.{});
    expected_h.update("\x02\x00\x00\x00\x00\x00\x00\x00ab");
    var expected: [32]u8 = undefined;
    expected_h.final(&expected);

    try std.testing.expectEqualSlices(u8, &expected, &actual);
}

test "DepKind.SECTION_KEYS drives manifest sections, recipe overrides, and fromString" {
    const a = std.testing.allocator;
    const recipe_mod = @import("recipe.zig");
    comptime std.debug.assert(DepKind.SECTION_KEYS.len == DepKind.ALL.len);

    inline for (DepKind.ALL) |kind| {
        const sec = kind.sectionPrefix();
        try std.testing.expectEqual(kind, DepKind.fromString(@tagName(kind)).?);
        try std.testing.expectEqual(kind, DepKind.fromString(sec).?);

        const m_yaml = try std.fmt.allocPrint(a, "{s}:\n  x: path:../x\n", .{sec});
        defer a.free(m_yaml);
        var m = try Manifest.parseFromYaml(a, m_yaml);
        defer m.deinit();
        try std.testing.expectEqual(@as(usize, 1), m.deps.items.len);
        try std.testing.expectEqual(kind, m.deps.items[0].kind);

        const r_yaml = try std.fmt.allocPrint(a, "name: sec-test\nmatch:\n  os: macos\noverrides:\n  {s}:\n    x: path:../x\n", .{sec});
        defer a.free(r_yaml);
        var r = try recipe_mod.Recipe.parseFromYaml(a, r_yaml, null);
        defer r.deinit();
        try std.testing.expectEqual(@as(usize, 1), r.overrides.items.len);
        try std.testing.expectEqual(kind, r.overrides.items[0].kind);
    }

    // `dependencies:` is a manifest-only alias for `.asset` and refused under recipe `overrides:`.
    var dep_m = try Manifest.parseFromYaml(a, "dependencies:\n  x: path:../x\n");
    defer dep_m.deinit();
    try std.testing.expectEqual(@as(usize, 1), dep_m.deps.items.len);
    try std.testing.expectEqual(DepKind.asset, dep_m.deps.items[0].kind);

    try std.testing.expectError(
        error.InvalidRecipe,
        recipe_mod.Recipe.parseFromYaml(a, "name: sec-test\nmatch:\n  os: macos\noverrides:\n  dependencies:\n    x: path:../x\n", null),
    );
    try std.testing.expect(DepKind.fromString("dependencies") == null);
}
