//! `quickpack.yaml` manifest and `quickpack.lock` lockfile schema, per-endpoint module
//! entrypoint resolution, shorthand spec parser, and deterministic YAML serializer.

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const quickdevice = @import("quickdevice");
const devmatch = quickdevice.devmatch;
const backend_catalog = @import("backend_catalog");
const qsyaml = @import("qsyaml");
const qpk_build_opts = @import("qpk_build_opts");
const semver = @import("semver.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const patchsrc = @import("patchsrc.zig");

const Allocator = std.mem.Allocator;

pub const manifest_max_bytes: usize = 4 * 1024 * 1024;
pub const lock_max_bytes: usize = 4 * 1024 * 1024;
pub const MANIFEST_SCHEMA_VERSION: i64 = 1;
pub const LOCK_MAX_VERSION: i64 = 4;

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
    "build",      "limits",      "endpoints",   "target",             "adapter",
    "patches",    "files",       "entrypoints", "endpoint_overrides",
};
pub const PATCH_MAP_KEYS = [_][]const u8{ "path", "src", "replace" };
pub const LIMITS_KEYS = [_][]const u8{ "entries", "bytes" };

pub const LOCK_V1_ROOT_KEYS = [_][]const u8{ "version", "packages" };
pub const LOCK_V2_ROOT_KEYS = [_][]const u8{ "version", "resolution", "packages" };
pub const LOCK_V3_ROOT_KEYS = [_][]const u8{ "version", "resolution", "packages" };
pub const LOCK_V4_ROOT_KEYS = [_][]const u8{ "version", "sections" };
pub const LOCK_V4_SECTION_KEYS = [_][]const u8{
    "backend",           "os",                "arch",            "gpu_family",
    "chip",              "attested_features", "provided_backends", "matched_targets",
    "resolution",        "packages",
};
pub const LOCK_MATCHED_TARGET_KEYS = [_][]const u8{ "kind", "name", "slot" };
pub const LOCK_V1_V2_ENTRY_KEYS = [_][]const u8{
    "kind",          "source",        "resolved",        "subdir",
    "version",       "identity_sha256", "request_sha256", "git_ref",
    "commit",        "adapter",       "license",         "recipe",
    "patches",       "limits",        "install_path",    "sha256",
    "source_sha256", "prepared_sha256", "transitive",    "required_by",
};
pub const LOCK_V3_ENTRY_KEYS = [_][]const u8{
    "kind",                 "source",        "resolved",      "subdir",
    "base_identity_sha256", "commit",        "adapter",       "license",
    "recipe",               "patches",       "limits",        "install_path",
    "sha256",               "source_sha256", "prepared_sha256", "edges",
};
/// Lock v4 drops `license:` (license-gate rev 3 D2(a)) and `recipe:` (Recipes S3, #823).
pub const LOCK_V4_ENTRY_KEYS = [_][]const u8{
    "kind",                 "source",        "resolved",      "subdir",
    "base_identity_sha256", "commit",        "adapter",       "patches",
    "limits",               "install_path",  "sha256",        "source_sha256",
    "prepared_sha256",      "edges",
};
pub const LOCK_EDGE_KEYS = [_][]const u8{ "from", "want", "tag", "request_sha256" };
pub const LOCK_PATCH_KEYS = [_][]const u8{ "path", "sha256" };

pub const ROOT_FROM_PREFIX = "root:";
pub const SLOT_MARKER = "__qpk_";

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

/// Single owner for Decision 10 selector validation across all four dependency parsers
/// (`manifest.zig`, `recipe.zig`, `adapter.zig`, `qpk add`).
/// Applies explicit `version`, `tag`, and/or `rev` selectors onto `(target_version, target_rev)`
/// which may already hold a shorthand-parsed selector and `ref_from_default` flag:
/// - Refuses any combination of two explicit selectors (`version`+`rev`, `version`+`tag`,
///   `rev`+`tag`, or shorthand `@ref`/`@^ver` + explicit `version`/`tag`/`rev`) with
///   `error.ConflictingRevision`.
/// - Validates `version` as a SemVer range and `tag` as an exact git tag name (`error.InvalidVersion`).
/// - Clears a default-filled `rev` (`ref_from_default.* == true`) when an explicit selector is applied.
pub fn applyExplicitSelectors(
    a: Allocator,
    target_version: *?[]u8,
    target_rev: *?[]u8,
    ref_from_default: *bool,
    explicit_version: ?[]const u8,
    explicit_tag: ?[]const u8,
    explicit_rev: ?[]const u8,
) error{ ConflictingRevision, InvalidVersion, OutOfMemory }!void {
    const new_count: u8 =
        @as(u8, @intFromBool(explicit_version != null)) +
        @as(u8, @intFromBool(explicit_tag != null)) +
        @as(u8, @intFromBool(explicit_rev != null));
    if (new_count == 0) return;
    if (new_count > 1) return error.ConflictingRevision;

    const has_explicit_prior = target_version.* != null or (target_rev.* != null and !ref_from_default.*);
    if (has_explicit_prior) return error.ConflictingRevision;

    if (explicit_version) |v| {
        var parsed_range = semver.Range.parse(a, v) catch return error.InvalidVersion;
        parsed_range.deinit(a);
        try setOptDup(a, target_version, v);
        if (target_rev.*) |old_rev| {
            a.free(old_rev);
            target_rev.* = null;
        }
        ref_from_default.* = false;
    } else if (explicit_tag) |t| {
        if (!isSafeSubdir(t) or std.mem.indexOf(u8, t, "..") != null or
            std.mem.indexOfAny(u8, t, " ~^?*[") != null) return error.InvalidVersion;
        const qualified = try std.fmt.allocPrint(a, "refs/tags/{s}", .{t});
        if (target_rev.*) |old_rev| a.free(old_rev);
        target_rev.* = qualified;
        ref_from_default.* = false;
    } else if (explicit_rev) |r| {
        try setOptDup(a, target_rev, r);
        ref_from_default.* = false;
    }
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

pub const ResolvedDepEntrypoint = struct {
    spec: EntrypointSpec,
    source: Source,

    pub const Source = enum {
        consumer_specific,
        package_specific,
        consumer_default,
        package_default,
    };
};

/// Canonical dependency entrypoint selector on `endpoint`:
/// 1. Consumer endpoint-specific (`dep.entrypoints`, exact or `'-'`-prefix match)
/// 2. Package endpoint-specific (`pkg.entrypoints`, exact or `'-'`-prefix match)
/// 3. Consumer `default` (`dep.entrypoints["default"]`)
/// 4. Package `default` (`pkg.entrypoints["default"]`)
///
/// Endpoint-specific matches always outrank `default` so a consumer's fallback
/// `default` never shadows a package's endpoint-specific entrypoint.
pub fn resolveDepEntrypointWithSource(
    dep_opt: ?*const DepSpec,
    pkg_opt: ?*const Manifest,
    endpoint: []const u8,
) ?ResolvedDepEntrypoint {
    if (dep_opt) |dep| {
        if (resolveSpecificEntrypointFromMap(&dep.entrypoints, endpoint)) |spec| {
            return .{ .spec = spec, .source = .consumer_specific };
        }
    }
    if (pkg_opt) |pkg| {
        if (resolveSpecificEntrypointFromMap(&pkg.entrypoints, endpoint)) |spec| {
            return .{ .spec = spec, .source = .package_specific };
        }
    }
    if (dep_opt) |dep| {
        if (dep.entrypoints.get("default")) |spec| {
            return .{ .spec = spec, .source = .consumer_default };
        }
    }
    if (pkg_opt) |pkg| {
        if (pkg.entrypoints.get("default")) |spec| {
            return .{ .spec = spec, .source = .package_default };
        }
    }
    return null;
}

/// Pure wrapper over `resolveDepEntrypointWithSource` returning the selected `EntrypointSpec`.
pub fn resolveDepEntrypoint(
    dep_opt: ?*const DepSpec,
    pkg_opt: ?*const Manifest,
    endpoint: []const u8,
) ?EntrypointSpec {
    return if (resolveDepEntrypointWithSource(dep_opt, pkg_opt, endpoint)) |r| r.spec else null;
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

fn writeConstStringListSorted(w: *std.Io.Writer, allocator: Allocator, items: []const []const u8, indent: []const u8) !void {
    const order = try allocator.alloc(usize, items.len);
    defer allocator.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, items, struct {
        fn lessThan(all: []const []const u8, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, all[a], all[b]);
        }
    }.lessThan);
    for (order) |idx| {
        try w.writeAll(indent);
        try w.writeAll("- ");
        try qsyaml.writeScalar(w, items[idx]);
        try w.writeByte('\n');
    }
}

/// Canonically serializes a dependency `target:` predicate in sorted key and list order
/// so editing any predicate changes `Manifest.serializeOrder` bytes and triggers `ResolutionDrift`.
fn writeCanonicalTarget(w: *std.Io.Writer, allocator: Allocator, t: *const quickdevice.TargetSpec) !void {
    if (t.isEmpty()) return;
    try w.writeAll("    target:\n");
    if (t.arch) |ar| {
        try w.writeAll("      arch: ");
        try qsyaml.writeScalar(w, ar.asString());
        try w.writeByte('\n');
    }
    if (t.chip) |c| {
        try w.writeAll("      chip: ");
        try qsyaml.writeScalar(w, c);
        try w.writeByte('\n');
    }
    if (t.cpu_cores) |n| try w.print("      cpu_cores: {d}\n", .{n});
    if (t.device_id) |d| {
        try w.writeAll("      device_id: ");
        try qsyaml.writeScalar(w, d);
        try w.writeByte('\n');
    }
    if (t.driver_version) |dv| {
        try w.writeAll("      driver_version: ");
        try qsyaml.writeScalar(w, dv);
        try w.writeByte('\n');
    }
    if (t.gpu_cores) |n| try w.print("      gpu_cores: {d}\n", .{n});
    if (t.gpu_family) |gf| {
        try w.writeAll("      gpu_family: ");
        try qsyaml.writeScalar(w, gf);
        try w.writeByte('\n');
    }
    if (t.memory_gb) |n| try w.print("      memory_gb: {d}\n", .{n});
    if (t.os) |o| {
        try w.writeAll("      os: ");
        try qsyaml.writeScalar(w, o.asString());
        try w.writeByte('\n');
    }
    if (t.features.len > 0) {
        try w.writeAll("      required_features:\n");
        try writeConstStringListSorted(w, allocator, t.features, "        ");
    }
    if (t.tags.len > 0) {
        try w.writeAll("      required_tags:\n");
        try writeConstStringListSorted(w, allocator, t.tags, "        ");
    }
    if (t.runtime_abi) |ra| {
        try w.writeAll("      runtime_abi: ");
        try qsyaml.writeScalar(w, ra);
        try w.writeByte('\n');
    }
    if (t.shared_mem_kb) |n| try w.print("      shared_mem_kb: {d}\n", .{n});
    if (t.unified_memory) |um| try w.print("      unified_memory: {s}\n", .{if (um) "true" else "false"});
    if (t.vendor) |v| {
        try w.writeAll("      vendor: ");
        try qsyaml.writeScalar(w, v.asString());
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
    target: ?quickdevice.TargetSpec = null,
    adapter_recipe: ?[]u8 = null,
    adapter_overlay: ?adapter.AdapterOverlay = null,
    patches: std.ArrayListUnmanaged(PatchRef) = .empty,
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
        if (self.target) |*t| t.deinit(a);
        if (self.adapter_recipe) |r| a.free(r);
        if (self.adapter_overlay) |*ov| ov.deinit(a);
        for (self.patches.items) |*p| p.deinit(a);
        self.patches.deinit(a);
        for (self.files.items) |f| a.free(f);
        self.files.deinit(a);
        deinitEntrypointMap(&self.entrypoints, a);
    }

    pub fn clone(self: *const DepSpec, a: Allocator) Allocator.Error!DepSpec {
        var out: DepSpec = .{
            .name = try a.dupe(u8, self.name),
            .kind = self.kind,
            .source = self.source,
            .ref_from_default = self.ref_from_default,
            .archive_limits = self.archive_limits,
        };
        errdefer out.deinit(a);
        if (self.repo) |s| out.repo = try a.dupe(u8, s);
        if (self.url) |s| out.url = try a.dupe(u8, s);
        if (self.path) |s| out.path = try a.dupe(u8, s);
        if (self.subdir) |s| out.subdir = try a.dupe(u8, s);
        if (self.version) |s| out.version = try a.dupe(u8, s);
        if (self.rev) |s| out.rev = try a.dupe(u8, s);
        if (self.sha256) |s| out.sha256 = try a.dupe(u8, s);
        if (self.build_cmd) |s| out.build_cmd = try a.dupe(u8, s);
        for (self.endpoints.items) |ep| {
            const d = try a.dupe(u8, ep);
            errdefer a.free(d);
            try out.endpoints.append(a, d);
        }
        if (self.target) |*t| out.target = try t.clone(a);
        if (self.adapter_recipe) |r| out.adapter_recipe = try a.dupe(u8, r);
        if (self.adapter_overlay) |*ov| out.adapter_overlay = try ov.clone(a);
        for (self.patches.items) |*p| {
            var pc = try p.clone(a);
            errdefer pc.deinit(a);
            try out.patches.append(a, pc);
        }
        for (self.files.items) |f| {
            const d = try a.dupe(u8, f);
            errdefer a.free(d);
            try out.files.append(a, d);
        }
        var ep_it = self.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            const k = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(k);
            var v = try kv.value_ptr.clone(a);
            errdefer v.deinit(a);
            try out.entrypoints.put(a, k, v);
        }
        return out;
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

    /// Single device-matching predicate for a dependency: enforces `endpoints:` AND
    /// optional `target:` through `quickdevice.devmatch.accepts` (strictly checking
    /// `.metal`/`.host` attested origins for attested features such as `nax_int8`).
    pub fn matchesDevice(self: *const DepSpec, endpoint: []const u8, profile: *const quickdevice.DeviceProfile) bool {
        if (!self.matchesEndpoint(endpoint)) return false;
        if (self.target) |*t| {
            const view = devmatch.MatchProfile.fromDeviceProfile(profile);
            return devmatch.accepts(&view, t).matched;
        }
        return true;
    }

    /// The single effective adapter view applied by both the installer and
    /// `baseIdentityDigest`. Matches install precedence: an inline `adapter_overlay`
    /// (including an empty `adapter: {}`, which disables Tier 1 native detection)
    /// takes precedence over `adapter_recipe`.
    pub const EffectiveAdapter = union(enum) {
        none,
        overlay: *const adapter.AdapterOverlay,
        recipe_path: []const u8,
    };

    pub fn effectiveAdapter(self: *const DepSpec) EffectiveAdapter {
        if (self.adapter_overlay) |*ov| return .{ .overlay = ov };
        if (self.adapter_recipe) |rec| return .{ .recipe_path = rec };
        return .none;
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
    endpoints: std.ArrayListUnmanaged([]u8) = .empty,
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
        for (self.endpoints.items) |ep| a.free(ep);
        self.endpoints.deinit(a);
        deinitEntrypointMap(&self.entrypoints, a);
        for (self.scripts.items) |*s| s.deinit(a);
        self.scripts.deinit(a);
        for (self.deps.items) |*d| d.deinit(a);
        self.deps.deinit(a);
    }

    pub fn resolveEntrypoint(self: *const Manifest, endpoint: []const u8) ?EntrypointSpec {
        return resolveEntrypointFromMap(&self.entrypoints, endpoint);
    }

    fn appendCanonicalBackendUnique(a: Allocator, list: *std.ArrayListUnmanaged([]u8), raw: []const u8) Allocator.Error!void {
        const canon_opt: ?[]const u8 = quickdevice.canonicalBackendName(raw) orelse blk_pfx: {
            if (std.mem.indexOfScalar(u8, raw, '-')) |dash| {
                break :blk_pfx quickdevice.canonicalBackendName(raw[0..dash]);
            }
            if (backend_catalog.byLibStem(raw)) |entry| break :blk_pfx entry.shorthand;
            break :blk_pfx null;
        };
        const canon = canon_opt orelse return;
        for (list.items) |existing| {
            if (std.mem.eql(u8, existing, canon)) return;
        }
        try list.append(a, try a.dupe(u8, canon));
    }

    /// Collects the deduplicated, sorted canonical backend names declared by this
    /// manifest's `entrypoints:` and `backends:` dependencies (matching `backend_catalog` / `"cpu"`).
    pub fn providedBackendsAlloc(self: *const Manifest, a: Allocator) Allocator.Error![][]u8 {
        var list: std.ArrayListUnmanaged([]u8) = .empty;
        errdefer {
            for (list.items) |item| a.free(item);
            list.deinit(a);
        }
        var ep_it = self.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            try appendCanonicalBackendUnique(a, &list, kv.key_ptr.*);
        }
        for (self.deps.items) |*d| {
            if (d.kind != .backend) continue;
            try appendCanonicalBackendUnique(a, &list, d.name);
            for (d.endpoints.items) |ep| {
                try appendCanonicalBackendUnique(a, &list, ep);
            }
            var dep_ep_it = d.entrypoints.iterator();
            while (dep_ep_it.next()) |kv| {
                try appendCanonicalBackendUnique(a, &list, kv.key_ptr.*);
            }
            if (d.adapter_overlay) |*ov| {
                var ov_ep_it = ov.entrypoints.iterator();
                while (ov_ep_it.next()) |kv| {
                    try appendCanonicalBackendUnique(a, &list, kv.key_ptr.*);
                }
            }
        }
        std.mem.sort([]u8, list.items, {}, struct {
            fn less(_: void, lhs: []u8, rhs: []u8) bool {
                return std.mem.lessThan(u8, lhs, rhs);
            }
        }.less);
        return list.toOwnedSlice(a);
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
                const dup_ep = try allocator.dupe(u8, ep_s);
                errdefer allocator.free(dup_ep);
                try m.endpoints.append(allocator, dup_ep);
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
                if (d.target) |*t| {
                    try writeCanonicalTarget(w, allocator, t);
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

    var from_shorthand = false;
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
                from_shorthand = true;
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
    const explicit_version = entries.getOptionalString("version", null) catch return error.InvalidVersion;
    const explicit_tag = entries.getOptionalString("tag", null) catch return error.InvalidVersion;
    const explicit_rev = entries.getOptionalString("rev", null) catch return error.InvalidVersion;
    try applyExplicitSelectors(a, &dep.version, &dep.rev, &dep.ref_from_default, explicit_version, explicit_tag, explicit_rev);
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
    if (entries.get("target")) |t_val| {
        const t_map = t_val.asMap("target", null) catch return error.InvalidTarget;
        var parsed_target = devmatch.parseTargetMap(a, t_map) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print("qpk: dependency '{s}' has invalid target: ({s})\n", .{ name, @errorName(err) });
                return error.InvalidTarget;
            },
        };
        errdefer parsed_target.deinit(a);
        if (parsed_target.endpoint != null) {
            std.debug.print("qpk: dependency '{s}' target: must not contain 'endpoint:' (use 'endpoints:' instead)\n", .{name});
            return error.EndpointInDepTarget;
        }
        dep.target = parsed_target;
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
        if (from_shorthand) {
            for (dep.files.items) |f| a.free(f);
            dep.files.clearRetainingCapacity();
        }
        for (arr) |item| {
            const fs = item.asString("files", null) catch return error.InvalidManifest;
            const f_dup = try a.dupe(u8, fs);
            errdefer a.free(f_dup);
            try dep.files.append(a, f_dup);
        }
    }
    const ep_map_opt = entries.getOptionalMap("entrypoints", null) catch return error.InvalidEntrypoint;
    if (ep_map_opt) |ep_m| {
        if (from_shorthand) {
            var it = ep_m.entries.iterator();
            while (it.next()) |kv| {
                if (dep.entrypoints.fetchSwapRemove(kv.key_ptr.*)) |old| {
                    var old_val = old.value;
                    a.free(old.key);
                    old_val.deinit(a);
                }
            }
        }
        try parseEntrypointsMap(a, ep_m, &dep.entrypoints);
    }
    if (entries.getOptionalMap("endpoint_overrides", null) catch return error.InvalidEntrypoint) |ov_m| {
        if (from_shorthand) {
            var it = ov_m.entries.iterator();
            while (it.next()) |kv| {
                const key = kv.key_ptr.*;
                if (ep_map_opt != null and ep_map_opt.?.entries.contains(key)) continue;
                if (dep.entrypoints.fetchSwapRemove(key)) |old| {
                    var old_val = old.value;
                    a.free(old.key);
                    old_val.deinit(a);
                }
            }
        }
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

/// Single owner for validating `qpk_build_opts.host_metal_backend_rev` (`-Dhost-rev` or
/// `qpk-host-rev`): must be `"main"` or a full 40- or 64-character hex commit SHA.
pub fn isValidHostMetalBackendRev(rev: []const u8) bool {
    return std.mem.eql(u8, rev, "main") or isFullCommitSha(rev);
}

comptime {
    const rev = qpk_build_opts.host_metal_backend_rev;
    if (!isValidHostMetalBackendRev(rev)) {
        @compileError("invalid -Dhost-rev='" ++ rev ++ "': expected 'main' or a full 40- or 64-character hex commit SHA");
    }
}

fn applyShorthandRef(a: Allocator, dep: *DepSpec, ref_opt: ?[]const u8, default_rev: []const u8) !void {
    const is_default = (ref_opt == null);
    const ref_str = ref_opt orelse default_rev;
    if (ref_str.len == 0) return error.InvalidSpec;
    const kind = semver.classifyShorthandRef(a, ref_str) catch return error.InvalidVersion;
    if (is_default and kind != .literal_ref) {
        return error.InvalidSpec;
    }
    dep.ref_from_default = is_default;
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
    "packages/quickterm",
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
        if (std.mem.eql(u8, bname, backend_catalog.UNSUPPORTED_RDNA_ALIAS)) {
            return error.UnsupportedBackendRdna;
        }
        const entry = backend_catalog.byShorthand(bname) orelse return error.InvalidSpec;
        if (!entry.qpk_shorthand_supported) {
            return error.InvalidSpec;
        }
        if (explicit_kind) |ek| {
            if (ek != .backend) return error.InvalidKind;
        }
        const metal = entry.kind == .metal;
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try a.dupe(u8, entry.lib_name);
        var dep: DepSpec = .{ .name = nm, .kind = .backend, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, "quicksilver-ai/quicksilver");
        try applyShorthandRef(a, &dep, ref_opt, if (metal) defaultMetalBackendRev() else "main");
        if (metal) {
            for (metal_backend_files) |path| {
                const copy = try a.dupe(u8, path);
                errdefer a.free(copy);
                try dep.files.append(a, copy);
            }
            const ep = try a.dupe(u8, entry.shorthand);
            errdefer a.free(ep);
            const lib = try std.fmt.allocPrint(a, "zig-out/lib/{s}.dylib", .{entry.lib_stem});
            errdefer a.free(lib);
            const symbol = try a.dupe(u8, "qs_backend_plugin_init_v3");
            errdefer a.free(symbol);
            // Keep compiler caches out of the installed package and its scan.
            dep.build_cmd = try std.fmt.allocPrint(a, "zig build {s} -Doptimize=ReleaseFast --cache-dir \"$TMPDIR/zig\"", .{entry.lib_name});
            try dep.entrypoints.put(a, ep, .{ .library = lib, .symbol = symbol });
        } else {
            dep.build_cmd = try std.fmt.allocPrint(a, "zig build {s} -Doptimize=ReleaseFast", .{entry.lib_name});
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
        dep.ref_from_default = (at == null);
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

pub fn isRootFrom(from: []const u8) bool {
    return std.mem.startsWith(u8, from, ROOT_FROM_PREFIX) and from.len > ROOT_FROM_PREFIX.len;
}

pub fn rootProjectName(from: []const u8) ?[]const u8 {
    if (!isRootFrom(from)) return null;
    return from[ROOT_FROM_PREFIX.len..];
}

pub fn formatRootFromAlloc(a: Allocator, project_name: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}{s}", .{ ROOT_FROM_PREFIX, project_name });
}

pub fn displayFrom(from: []const u8) []const u8 {
    return rootProjectName(from) orelse from;
}

/// Returns the unsuffixed base package name for a store slot name (stripping `__qpk_<hex>`).
pub fn packageBaseName(slot_name: []const u8) []const u8 {
    if (std.mem.indexOf(u8, slot_name, SLOT_MARKER)) |idx| {
        return slot_name[0..idx];
    }
    return slot_name;
}

/// Computes the 32-byte slot key `sha256(base_inputs, bound_commit)`.
/// Commit SHAs are lowercased in bounded chunks so case variants produce one key
/// without fixed stack buffer assumptions.
pub fn slotKeyDigest(base_identity: []const u8, commit: ?[]const u8) [32]u8 {
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    hashField(&h, "qpk-slot-key-v1");
    hashField(&h, base_identity);
    if (commit) |c| {
        var size: [8]u8 = undefined;
        std.mem.writeInt(u64, &size, c.len, .little);
        h.update(&size);
        var lower_buf: [64]u8 = undefined;
        var off: usize = 0;
        while (off < c.len) {
            const n = @min(lower_buf.len, c.len - off);
            for (c[off .. off + n], 0..) |ch, i| lower_buf[i] = std.ascii.toLower(ch);
            h.update(lower_buf[0..n]);
            off += n;
        }
    } else {
        hashField(&h, "");
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

/// Formats the deterministic suffixed slot name `<dep_name>__qpk_<24-hex>`.
pub fn formatSuffixedSlotName(buf: *[128]u8, dep_name: []const u8, slot_key: [32]u8) ![]const u8 {
    const hex = std.fmt.bytesToHex(slot_key[0..12], .lower);
    return std.fmt.bufPrint(buf, "{s}" ++ SLOT_MARKER ++ "{s}", .{ dep_name, &hex });
}

pub fn formatEdgeWantAlloc(a: Allocator, dep: *const DepSpec) Allocator.Error![]u8 {
    if (dep.version) |v| return a.dupe(u8, v);
    if (dep.rev) |r| return std.fmt.allocPrint(a, "rev:{s}", .{r});
    return a.dupe(u8, "head");
}

pub const LockEdge = struct {
    /// Requester's slot name for transitive edges, or `"root:<project>"` for root edges.
    from: []u8,
    /// Selector: SemVer range string, `"rev:<ref>"`, or `"head"`.
    want: []u8,
    /// Resolved git tag name (set for git/github range edges only).
    tag: ?[]u8 = null,
    /// Per-root request fingerprint (set for root edges only).
    request_sha256: ?[64]u8 = null,

    pub fn deinit(self: *LockEdge, a: Allocator) void {
        a.free(self.from);
        a.free(self.want);
        if (self.tag) |t| a.free(t);
    }

    pub fn clone(self: *const LockEdge, a: Allocator) Allocator.Error!LockEdge {
        const from_d = try a.dupe(u8, self.from);
        errdefer a.free(from_d);
        const want_d = try a.dupe(u8, self.want);
        errdefer a.free(want_d);
        const tag_d = if (self.tag) |t| try a.dupe(u8, t) else null;
        return .{
            .from = from_d,
            .want = want_d,
            .tag = tag_d,
            .request_sha256 = self.request_sha256,
        };
    }

    pub fn isRoot(self: *const LockEdge) bool {
        return isRootFrom(self.from);
    }

    pub fn isHead(self: *const LockEdge) bool {
        return std.mem.eql(u8, self.want, "head");
    }

    pub fn revRef(self: *const LockEdge) ?[]const u8 {
        if (std.mem.startsWith(u8, self.want, "rev:") and self.want.len > 4) {
            return self.want[4..];
        }
        return null;
    }

    pub fn isRange(self: *const LockEdge) bool {
        return !self.isHead() and self.revRef() == null;
    }

    pub fn isPinned(self: *const LockEdge) bool {
        return self.isHead() or self.revRef() != null;
    }
};

pub const LockEntry = struct {
    name: []u8,
    kind: DepKind,
    source: SourceKind,
    /// Source location only (no subdir, no commit).
    resolved: []u8,
    subdir: ?[]u8 = null,
    /// Versioned base-inputs digest `"qpk-base-inputs-v1:<64-hex>"`. Required in v3; null only on legacy v1/v2.
    base_identity_sha256: ?[]u8 = null,
    /// Full commit SHA for git, github, and hf entries only.
    commit: ?[]u8 = null,
    adapter: ?[]u8 = null,
    patches: std.ArrayListUnmanaged(LockedPatch) = .empty,
    limits: ?DepLimits = null,
    sha256: []u8,
    /// Independently owned hex digests.
    source_sha256: ?[]u8 = null,
    prepared_sha256: ?[]u8 = null,
    /// Incoming dependency edges targeting this slot. Replaces `required_by`, `transitive`,
    /// `request_sha256`, `git_ref`, and `version`.
    edges: std.ArrayListUnmanaged(LockEdge) = .empty,

    pub fn deinit(self: *LockEntry, a: Allocator) void {
        a.free(self.name);
        a.free(self.resolved);
        if (self.subdir) |s| a.free(s);
        if (self.base_identity_sha256) |s| a.free(s);
        if (self.commit) |s| a.free(s);
        if (self.adapter) |s| a.free(s);
        for (self.patches.items) |*lp| lp.deinit(a);
        self.patches.deinit(a);
        a.free(self.sha256);
        if (self.source_sha256) |digest| a.free(digest);
        if (self.prepared_sha256) |digest| a.free(digest);
        for (self.edges.items) |*edge| edge.deinit(a);
        self.edges.deinit(a);
    }

    pub fn clone(self: *const LockEntry, a: Allocator) Allocator.Error!LockEntry {
        const name_d = try a.dupe(u8, self.name);
        errdefer a.free(name_d);
        const res_d = try a.dupe(u8, self.resolved);
        errdefer a.free(res_d);
        const sd_d = if (self.subdir) |s| try a.dupe(u8, s) else null;
        errdefer if (sd_d) |s| a.free(s);
        const base_d = if (self.base_identity_sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (base_d) |s| a.free(s);
        const com_d = if (self.commit) |s| try a.dupe(u8, s) else null;
        errdefer if (com_d) |s| a.free(s);
        const ad_d = if (self.adapter) |s| try a.dupe(u8, s) else null;
        errdefer if (ad_d) |s| a.free(s);
        var patches_d: std.ArrayListUnmanaged(LockedPatch) = .empty;
        errdefer {
            for (patches_d.items) |*lp| lp.deinit(a);
            patches_d.deinit(a);
        }
        for (self.patches.items) |lp| {
            const pp = try a.dupe(u8, lp.path);
            errdefer a.free(pp);
            const ps = try a.dupe(u8, lp.sha256);
            errdefer a.free(ps);
            try patches_d.append(a, .{ .path = pp, .sha256 = ps });
        }
        const sha_d = try a.dupe(u8, self.sha256);
        errdefer a.free(sha_d);
        const src_sha_d = if (self.source_sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (src_sha_d) |s| a.free(s);
        const prep_sha_d = if (self.prepared_sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (prep_sha_d) |s| a.free(s);
        var edges_d: std.ArrayListUnmanaged(LockEdge) = .empty;
        errdefer {
            for (edges_d.items) |*ed| ed.deinit(a);
            edges_d.deinit(a);
        }
        for (self.edges.items) |*ed| {
            try edges_d.append(a, try ed.clone(a));
        }
        return .{
            .name = name_d,
            .kind = self.kind,
            .source = self.source,
            .resolved = res_d,
            .subdir = sd_d,
            .base_identity_sha256 = base_d,
            .commit = com_d,
            .adapter = ad_d,
            .patches = patches_d,
            .limits = self.limits,
            .sha256 = sha_d,
            .source_sha256 = src_sha_d,
            .prepared_sha256 = prep_sha_d,
            .edges = edges_d,
        };
    }

    /// Derived from `edges[].from`: a slot is transitive iff no incoming edge is a root edge.
    pub fn isTransitive(self: *const LockEntry) bool {
        for (self.edges.items) |edge| {
            if (edge.isRoot()) return false;
        }
        return true;
    }

    pub fn rootEdge(self: *const LockEntry) ?*const LockEdge {
        for (self.edges.items) |*edge| {
            if (edge.isRoot()) return edge;
        }
        return null;
    }

    pub fn hasRequester(self: *const LockEntry, requester: []const u8) bool {
        for (self.edges.items) |edge| {
            if (std.mem.eql(u8, edge.from, requester)) return true;
        }
        return false;
    }

    pub fn hasRequesterOrRootProject(self: *const LockEntry, name: []const u8) bool {
        for (self.edges.items) |edge| {
            if (std.mem.eql(u8, edge.from, name)) return true;
            if (rootProjectName(edge.from)) |proj| {
                if (std.mem.eql(u8, proj, name)) return true;
            }
        }
        return false;
    }

    pub fn addEdge(self: *LockEntry, a: Allocator, edge: LockEdge) Allocator.Error!void {
        for (self.edges.items) |*existing| {
            if (std.mem.eql(u8, existing.from, edge.from) and std.mem.eql(u8, existing.want, edge.want)) {
                var incoming = edge;
                if (incoming.tag != null) {
                    if (existing.tag) |old_t| a.free(old_t);
                    existing.tag = incoming.tag;
                    incoming.tag = null;
                }
                if (incoming.request_sha256 != null) {
                    existing.request_sha256 = incoming.request_sha256;
                }
                incoming.deinit(a);
                return;
            }
        }
        try self.edges.append(a, edge);
        sortEdges(self.edges.items);
    }

    pub fn sortEdges(items: []LockEdge) void {
        std.mem.sort(LockEdge, items, {}, struct {
            fn lessThan(_: void, x: LockEdge, y: LockEdge) bool {
                const c1 = std.mem.order(u8, x.from, y.from);
                if (c1 != .eq) return c1 == .lt;
                const c2 = std.mem.order(u8, x.want, y.want);
                if (c2 != .eq) return c2 == .lt;
                return std.mem.lessThan(u8, x.tag orelse "", y.tag orelse "");
            }
        }.lessThan);
    }

    pub fn slotKey(self: *const LockEntry) ?[32]u8 {
        const base = self.base_identity_sha256 orelse return null;
        return slotKeyDigest(base, self.commit);
    }

    /// Display-only version string: highest SemVer tag across `edges[].tag`, or the installed
    /// package manifest version if available. Never used for slot or resolution decisions.
    pub fn displayVersionAlloc(self: *const LockEntry, a: Allocator, st_opt: ?*const store.Store) Allocator.Error!?[]u8 {
        var scope_buf: [2][]const u8 = undefined;
        var scope_len: usize = 0;
        const base_name = packageBaseName(self.name);
        scope_buf[scope_len] = base_name;
        scope_len += 1;
        if (self.subdir) |sd| {
            const sub_base = if (std.mem.lastIndexOfScalar(u8, sd, '/')) |idx| sd[idx + 1 ..] else sd;
            if (sub_base.len > 0 and !std.mem.eql(u8, sub_base, base_name)) {
                scope_buf[scope_len] = sub_base;
                scope_len += 1;
            }
        }

        var best_ver: ?semver.Version = null;
        for (self.edges.items) |edge| {
            const tag = edge.tag orelse continue;
            const parsed = semver.parseTagVersion(tag, scope_buf[0..scope_len], self.subdir == null) orelse continue;
            if (best_ver == null or semver.Version.order(parsed.version, best_ver.?) == .gt) {
                best_ver = parsed.version;
            }
        }
        if (best_ver) |bv| {
            return try bv.formatAlloc(a);
        }

        if (st_opt) |st| {
            var pkg = st.openPackage(self.kind, self.name) catch return null;
            defer pkg.close();
            const prefer_adapted = self.adapter != null;
            const first_file = if (prefer_adapted) ADAPTED_MANIFEST_FILE else MANIFEST_FILE;
            const second_file = if (prefer_adapted) MANIFEST_FILE else ADAPTED_MANIFEST_FILE;
            const text_opt = pkg.readRegular(first_file, manifest_max_bytes) catch
                (pkg.readRegular(second_file, manifest_max_bytes) catch null);
            if (text_opt) |text| {
                defer a.free(text);
                var pm = Manifest.parseFromYaml(a, text) catch return null;
                defer pm.deinit();
                if (pm.version.len > 0) return try a.dupe(u8, pm.version);
            }
        }
        return null;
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

fn isLowerHex64(value: []const u8) bool {
    if (value.len != 64) return false;
    for (value) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

/// Parses a versioned `base_identity_sha256` string (`"<tag>:<64-lower-hex>"`).
/// Compares the encoding tag first so unknown version tags (e.g. `qpk-base-inputs-v2:...`)
/// fail closed with `error.LegacyLockfile`; malformed syntax or non-lowercase/invalid hex
/// fails with `error.InvalidLockfile`.
pub fn parseBaseIdentity(raw: []const u8) error{ LegacyLockfile, InvalidLockfile }!BaseIdentity {
    const colon = std.mem.indexOfScalar(u8, raw, ':') orelse return error.InvalidLockfile;
    const tag = raw[0..colon];
    const hex = raw[colon + 1 ..];
    if (!isSafeName(tag)) return error.InvalidLockfile;
    if (!std.mem.eql(u8, tag, BASE_INPUTS_TAG)) return error.LegacyLockfile;
    if (!isLowerHex64(hex)) return error.InvalidLockfile;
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
/// versioned `qpk-base-inputs-v1` encoding: all manifest install-affecting inputs
/// EXCEPT `version`, `rev`, and `endpoints`, with unordered lists/maps sorted and
/// default/empty optional fields omitted so new optional fields keep old hashes.
///
/// Design note:
/// - Adapter inputs are hashed through `dep.effectiveAdapter()` (the same precedence
///   used by the installer: `adapter_overlay` wins over `adapter_recipe`, and an empty
///   `adapter: {}` overlay is distinguished from `none` because it disables Tier 1
///   native-manifest detection).
/// - Adapter `extra_deps[].version` and `rev` are included because they are the
///   synthetic dependencies' inputs written into `.quickpack-adapted.yaml` (not the
///   parent edge's selectors), ordered with `AdapterOverlay.sortedExtraDepIndices`.
/// - `ref_from_default`, `applied_recipe`, and patch file *content* digests are
///   intentionally excluded: neither `ref_from_default` nor `applied_recipe` changes
///   installed bytes, patch content SHA-256 digests are locked per entry in
///   `LockEntry.patches` (verified bit-for-bit by `preflight`/`verify`), and active
///   recipe file digests are pinned in `Lockfile.resolution` and `approval.digest`
///   while recipe overrides are already reflected in the merged `DepSpec` fields.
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

    switch (dep.effectiveAdapter()) {
        .none => {},
        .recipe_path => |rec| hashTaggedBytes(&h, "adapter_recipe", rec),
        .overlay => |ov| {
            // Presence marker: `adapter: {}` forces Tier 2/3 adaptation instead of
            // Tier 1 native `quickpack.yaml`, so it must not alias `.none`.
            hashField(&h, "adapter_overlay");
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
                const order = try ov.sortedExtraDepIndices(a);
                defer a.free(order);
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
        },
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

/// Normalizes a legacy v1/v2 `resolved` string to source location only by stripping
/// any `@<commit>` suffix and `//<subdir>` suffix, matching v3 `resolved` format so
/// v2 migration can match tier (b) candidates by `(source, resolved, subdir)`.
fn normalizeLegacyResolved(a: Allocator, source: SourceKind, raw: []const u8, subdir: ?[]const u8) Allocator.Error![]u8 {
    var s = raw;
    switch (source) {
        .github, .git, .hf => {
            if (std.mem.lastIndexOfScalar(u8, s, '@')) |at| {
                // Only strip `@...` when it sits after the authority/path (no `/` after `@`).
                if (std.mem.indexOfScalar(u8, s[at + 1 ..], '/') == null) {
                    s = s[0..at];
                }
            }
        },
        .url, .path => {},
    }
    if (subdir) |sd| {
        if (s.len > sd.len + 2 and std.mem.endsWith(u8, s, sd)) {
            const before = s[0 .. s.len - sd.len];
            if (std.mem.endsWith(u8, before, "//")) {
                s = before[0 .. before.len - 2];
            }
        }
    }
    if (source == .git or source == .github) {
        s = std.mem.trimEnd(u8, s, "/");
    }
    return a.dupe(u8, s);
}

fn validateLockEdge(a: Allocator, edge: *const LockEdge) error{ InvalidLockfile, OutOfMemory }!void {
    if (edge.from.len == 0) return error.InvalidLockfile;
    if (isRootFrom(edge.from)) {
        // Root marker with non-empty project name.
    } else if (!isSafeName(edge.from)) {
        return error.InvalidLockfile;
    }
    if (edge.want.len == 0) return error.InvalidLockfile;
    if (edge.isHead()) {
        if (edge.tag != null) return error.InvalidLockfile;
    } else if (edge.revRef() != null) {
        if (edge.tag != null) return error.InvalidLockfile;
    } else {
        var r = semver.Range.parse(a, edge.want) catch return error.InvalidLockfile;
        r.deinit(a);
        if (edge.tag) |t| {
            if (t.len == 0) return error.InvalidLockfile;
        }
    }
    if (edge.request_sha256 != null and !edge.isRoot()) return error.InvalidLockfile;
    if (edge.request_sha256) |req| {
        if (!validDigest(&req)) return error.InvalidLockfile;
    }
}

pub const MatchedTargetRef = struct {
    kind: DepKind,
    name: []u8,
    slot: []u8, // base_identity_sha256

    pub fn deinit(self: *MatchedTargetRef, a: Allocator) void {
        a.free(self.name);
        a.free(self.slot);
    }

    pub fn clone(self: *const MatchedTargetRef, a: Allocator) Allocator.Error!MatchedTargetRef {
        const name_d = try a.dupe(u8, self.name);
        errdefer a.free(name_d);
        const slot_d = try a.dupe(u8, self.slot);
        return .{ .kind = self.kind, .name = name_d, .slot = slot_d };
    }

    pub fn eql(self: *const MatchedTargetRef, other: *const MatchedTargetRef) bool {
        return self.kind == other.kind and
            std.mem.eql(u8, self.name, other.name) and
            std.mem.eql(u8, self.slot, other.slot);
    }
};

pub fn sortMatchedTargets(items: []MatchedTargetRef) void {
    std.mem.sort(MatchedTargetRef, items, {}, struct {
        fn less(_: void, x: MatchedTargetRef, y: MatchedTargetRef) bool {
            const c1 = std.mem.order(u8, x.kind.sectionPrefix(), y.kind.sectionPrefix());
            if (c1 != .eq) return c1 == .lt;
            const c2 = std.mem.order(u8, x.name, y.name);
            if (c2 != .eq) return c2 == .lt;
            return std.mem.lessThan(u8, x.slot, y.slot);
        }
    }.less);
}

pub fn appendUniqueMatchedTarget(
    a: Allocator,
    list: *std.ArrayListUnmanaged(MatchedTargetRef),
    kind: DepKind,
    name: []const u8,
    slot: []const u8,
) Allocator.Error!void {
    for (list.items) |existing| {
        if (existing.kind == kind and std.mem.eql(u8, existing.name, name) and std.mem.eql(u8, existing.slot, slot)) return;
    }
    const name_d = try a.dupe(u8, name);
    errdefer a.free(name_d);
    const slot_d = try a.dupe(u8, slot);
    errdefer a.free(slot_d);
    try list.append(a, .{ .kind = kind, .name = name_d, .slot = slot_d });
}

pub fn appendUniqueOwnedStr(a: Allocator, list: *std.ArrayListUnmanaged([]u8), value: []const u8) Allocator.Error!void {
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, value)) return;
    }
    try list.append(a, try a.dupe(u8, value));
}

pub fn sortOwnedStrings(items: [][]u8) void {
    std.mem.sort([]u8, items, {}, struct {
        fn less(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.less);
}

/// Extracts the 12-hex short digest from `base_identity_sha256` (`"qpk-base-inputs-v1:<64-hex>"`
/// or bare hex), so Lock v4 section keys carry a unique 12-character slot identifier.
pub fn slotShortHash(slot: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, slot, ':')) |colon| {
        const hex = slot[colon + 1 ..];
        return hex[0..@min(hex.len, 12)];
    }
    return slot[0..@min(slot.len, 12)];
}

pub fn profileOsName(profile: *const quickdevice.DeviceProfile) []const u8 {
    if (profile.os != .unknown) return profile.os.asString();
    return switch (builtin.os.tag) {
        .macos => "macos",
        .linux => "linux",
        .windows => "windows",
        else => "unknown",
    };
}

pub fn profileArchName(profile: *const quickdevice.DeviceProfile) []const u8 {
    if (profile.arch != .unknown) return profile.arch.asString();
    return switch (builtin.cpu.arch) {
        .aarch64 => "arm64",
        .x86_64 => "x86_64",
        else => "unknown",
    };
}

/// Formats a canonical Lock v4 section key:
/// - `<backend>/<os>/<arch>` when `matched_targets` is empty
/// - `<backend>/<os>/<arch>+<kind>:<name>@<slot[0..12]>,...` (sorted by `(kind, name, slot)`) when non-empty
pub fn formatSectionKeyAlloc(
    a: Allocator,
    backend: []const u8,
    os: []const u8,
    arch: []const u8,
    matched_targets: []const MatchedTargetRef,
) Allocator.Error![]u8 {
    if (matched_targets.len == 0) {
        return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ backend, os, arch });
    }
    const order = try a.alloc(usize, matched_targets.len);
    defer a.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, matched_targets, struct {
        fn less(all: []const MatchedTargetRef, x: usize, y: usize) bool {
            const c1 = std.mem.order(u8, all[x].kind.sectionPrefix(), all[y].kind.sectionPrefix());
            if (c1 != .eq) return c1 == .lt;
            const c2 = std.mem.order(u8, all[x].name, all[y].name);
            if (c2 != .eq) return c2 == .lt;
            return std.mem.lessThan(u8, all[x].slot, all[y].slot);
        }
    }.less);

    var buf: std.ArrayListUnmanaged(u8) = .empty;
    errdefer buf.deinit(a);
    try buf.print(a, "{s}/{s}/{s}+", .{ backend, os, arch });
    for (order, 0..) |idx, i| {
        if (i > 0) try buf.append(a, ',');
        const ref = &matched_targets[idx];
        try buf.print(a, "{s}:{s}@{s}", .{ ref.kind.sectionPrefix(), ref.name, slotShortHash(ref.slot) });
    }
    return buf.toOwnedSlice(a);
}

pub const DirectTargetSummary = struct {
    matched_targets: std.ArrayListUnmanaged(MatchedTargetRef) = .empty,
    attested_features: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *DirectTargetSummary, a: Allocator) void {
        for (self.matched_targets.items) |*mt| mt.deinit(a);
        self.matched_targets.deinit(a);
        for (self.attested_features.items) |f| a.free(f);
        self.attested_features.deinit(a);
    }
};

/// Collects direct matched `target:` dependencies and the attested features they require.
pub fn collectDirectMatchedTargetsAlloc(
    a: Allocator,
    m: *const Manifest,
    endpoint: []const u8,
    profile: *const quickdevice.DeviceProfile,
) Allocator.Error!DirectTargetSummary {
    var out: DirectTargetSummary = .{};
    errdefer out.deinit(a);
    for (m.deps.items) |*d| {
        const t = d.target orelse continue;
        if (!d.matchesDevice(endpoint, profile)) continue;
        const base_id = try baseIdentitySha256(a, d);
        defer a.free(base_id);
        try appendUniqueMatchedTarget(a, &out.matched_targets, d.kind, d.name, base_id);
        for (t.features) |feat| {
            if (quickdevice.isAttestedFeature(feat)) {
                try appendUniqueOwnedStr(a, &out.attested_features, feat);
            }
        }
    }
    sortMatchedTargets(out.matched_targets.items);
    sortOwnedStrings(out.attested_features.items);
    return out;
}

pub fn validateLockEntries(a: Allocator, entries: []const LockEntry, strict: bool) !void {
    var slots: std.StringArrayHashMapUnmanaged(u8) = .empty;
    defer {
        for (slots.keys()) |key| a.free(key);
        slots.deinit(a);
    }
    for (entries) |e| {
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
        if (strict) {
            const base_id = e.base_identity_sha256 orelse return error.InvalidLockfile;
            _ = try parseBaseIdentity(base_id);
            switch (e.source) {
                .github, .git, .hf => {
                    const c = e.commit orelse return error.InvalidLockfile;
                    if (!isFullCommitSha(c)) return error.InvalidLockfile;
                },
                .url, .path => {
                    if (e.commit != null) return error.InvalidLockfile;
                },
            }
            if (std.mem.indexOf(u8, e.name, SLOT_MARKER)) |marker_idx| {
                if (marker_idx == 0) return error.InvalidLockfile;
                const suffix = e.name[marker_idx + SLOT_MARKER.len ..];
                const sk = slotKeyDigest(base_id, e.commit);
                const expected_suffix = std.fmt.bytesToHex(sk[0..12], .lower);
                if (!std.mem.eql(u8, suffix, &expected_suffix)) return error.InvalidLockfile;
            }
            for (e.edges.items) |*edge| {
                try validateLockEdge(a, edge);
            }
        }
        const key = try a.dupe(u8, e.name);
        errdefer a.free(key);
        for (key) |*c| c.* = std.ascii.toLower(c.*);
        if (slots.contains(key)) return error.InvalidLockfile;
        try slots.put(a, key, 0);
    }
    if (strict) {
        for (entries) |*e| {
            for (e.edges.items) |*edge| {
                if (!edge.isRoot()) {
                    var found = false;
                    for (entries) |*cand| {
                        if (std.mem.eql(u8, cand.name, edge.from)) {
                            found = true;
                            break;
                        }
                    }
                    if (!found) return error.InvalidLockfile;
                }
            }
        }
    }
}

const LockEntrySchema = enum { v1_v2, v3, v4 };

fn parsePackagesMap(
    allocator: Allocator,
    pkgs: *const qsyaml.Map,
    schema: LockEntrySchema,
    out_entries: *std.ArrayListUnmanaged(LockEntry),
) !void {
    const is_strict = schema != .v1_v2;
    var it = pkgs.entries.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        if (isGitMetadataSegment(name)) return error.GitMetadataPath;
        if (!isSafeName(name)) return error.InvalidName;
        const tbl = kv.value_ptr.asMap(name, null) catch return error.InvalidLockfile;
        switch (schema) {
            .v4 => tbl.expectOnly(&LOCK_V4_ENTRY_KEYS, null) catch return error.InvalidLockfile,
            .v3 => tbl.expectOnly(&LOCK_V3_ENTRY_KEYS, null) catch return error.InvalidLockfile,
            .v1_v2 => tbl.expectOnly(&LOCK_V1_V2_ENTRY_KEYS, null) catch return error.InvalidLockfile,
        }

        const kind_s = tbl.getString("kind", null) catch return error.InvalidLockfile;
        const kind = DepKind.fromString(kind_s) orelse return error.InvalidLockfile;
        const src_s = tbl.getString("source", null) catch return error.InvalidLockfile;
        const source = SourceKind.fromString(src_s) orelse return error.InvalidLockfile;
        const n_d = try allocator.dupe(u8, name);
        errdefer allocator.free(n_d);
        const raw_resolved = tbl.getString("resolved", null) catch return error.InvalidLockfile;
        if (raw_resolved.len == 0) return error.InvalidLockfile;

        var sd_d: ?[]u8 = null;
        errdefer if (sd_d) |s| allocator.free(s);
        if (tbl.getOptionalString("subdir", null) catch return error.InvalidSubdir) |sd| {
            if (!isSafeSubdir(sd)) return error.InvalidSubdir;
            sd_d = try allocator.dupe(u8, sd);
        }

        const r_d = if (is_strict)
            try allocator.dupe(u8, raw_resolved)
        else
            try normalizeLegacyResolved(allocator, source, raw_resolved, sd_d);
        errdefer allocator.free(r_d);

        var base_id_d: ?[]u8 = null;
        errdefer if (base_id_d) |s| allocator.free(s);
        if (is_strict) {
            const bid = tbl.getString("base_identity_sha256", null) catch return error.InvalidLockfile;
            _ = try parseBaseIdentity(bid);
            base_id_d = try allocator.dupe(u8, bid);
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

        // Legacy v1/v2/v3 locks may still contain `license:` or `recipe:`; validate scalar type and ignore.
        // Lock v4 refuses both via `LOCK_V4_ENTRY_KEYS` above.
        if (schema != .v4) {
            _ = tbl.getOptionalString("license", null) catch return error.InvalidLockfile;
            _ = tbl.getOptionalString("recipe", null) catch return error.InvalidLockfile;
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
                if (schema == .v4) {
                    if (!isSafeRelPath(pp)) return error.InvalidPatch;
                } else {
                    if (!isSafePatchSourcePath(pp)) return error.InvalidPatch;
                }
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

        _ = try parseTreeDigest(s_d);
        const source_digest = try optionalTreeDigest(allocator, tbl, "source_sha256");
        errdefer if (source_digest) |digest| allocator.free(digest);
        const prepared_digest = try optionalTreeDigest(allocator, tbl, "prepared_sha256");
        errdefer if (prepared_digest) |digest| allocator.free(digest);

        var edges: std.ArrayListUnmanaged(LockEdge) = .empty;
        errdefer {
            for (edges.items) |*ed| ed.deinit(allocator);
            edges.deinit(allocator);
        }
        if (is_strict) {
            const edge_arr = tbl.getList("edges", null) catch return error.InvalidLockfile;
            if (edge_arr.len == 0) return error.InvalidLockfile;
            for (edge_arr) |item| {
                const em = item.asMap("edges", null) catch return error.InvalidLockfile;
                em.expectOnly(&LOCK_EDGE_KEYS, null) catch return error.InvalidLockfile;
                const from_s = em.getString("from", null) catch return error.InvalidLockfile;
                const want_s = em.getString("want", null) catch return error.InvalidLockfile;
                const tag_opt = em.getOptionalString("tag", null) catch return error.InvalidLockfile;
                const req_opt = try optionalLockDigest(allocator, em, "request_sha256");
                defer if (req_opt) |rd| allocator.free(rd);

                const from_d = try allocator.dupe(u8, from_s);
                errdefer allocator.free(from_d);
                const want_d = try allocator.dupe(u8, want_s);
                errdefer allocator.free(want_d);
                const tag_d = if (tag_opt) |ts| try allocator.dupe(u8, ts) else null;
                errdefer if (tag_d) |td| allocator.free(td);
                const edge: LockEdge = .{
                    .from = from_d,
                    .want = want_d,
                    .tag = tag_d,
                    .request_sha256 = if (req_opt) |rd| rd[0..64].* else null,
                };
                try validateLockEdge(allocator, &edge);
                try edges.append(allocator, edge);
            }
        } else {
            _ = tbl.getOptionalString("version", null) catch return error.InvalidLockfile;
            const identity = try optionalLockDigest(allocator, tbl, "identity_sha256");
            if (identity) |digest| allocator.free(digest);
            const request = try optionalLockDigest(allocator, tbl, "request_sha256");
            if (request) |digest| allocator.free(digest);
            _ = tbl.getOptionalString("git_ref", null) catch return error.InvalidLockfile;
            _ = tbl.getOptionalBool("transitive", null) catch return error.InvalidLockfile;
            if (tbl.getOptionalList("required_by", null) catch return error.InvalidLockfile) |arr| {
                for (arr) |item| {
                    const rs = item.asString("required_by", null) catch return error.InvalidLockfile;
                    const from_d = try allocator.dupe(u8, rs);
                    errdefer allocator.free(from_d);
                    const want_d = try allocator.dupe(u8, "head");
                    errdefer allocator.free(want_d);
                    try edges.append(allocator, .{ .from = from_d, .want = want_d });
                }
            }
        }

        try out_entries.append(allocator, .{
            .name = n_d,
            .kind = kind,
            .source = source,
            .resolved = r_d,
            .subdir = sd_d,
            .base_identity_sha256 = base_id_d,
            .commit = com_d,
            .adapter = ad_d,
            .patches = locked_patches,
            .limits = locked_limits,
            .sha256 = s_d,
            .source_sha256 = source_digest,
            .prepared_sha256 = prepared_digest,
            .edges = edges,
        });
    }
}

fn writePackagesMap(
    w: *std.Io.Writer,
    allocator: Allocator,
    entries: []const LockEntry,
    base_indent: []const u8,
) !void {
    if (entries.len == 0) {
        try w.print("{s}packages: {{}}\n", .{base_indent});
        return;
    }

    const order = try allocator.alloc(usize, entries.len);
    defer allocator.free(order);
    for (order, 0..) |*slot, i| slot.* = i;
    std.mem.sort(usize, order, entries, struct {
        fn lessThan(items: []const LockEntry, a: usize, b: usize) bool {
            return std.mem.lessThan(u8, items[a].name, items[b].name);
        }
    }.lessThan);

    try w.print("{s}packages:\n", .{base_indent});
    for (order) |ei| {
        const e = &entries[ei];
        try w.print("{s}  ", .{base_indent});
        try qsyaml.writeScalar(w, e.name);
        try w.print(":\n{s}    kind: ", .{base_indent});
        try qsyaml.writeScalar(w, e.kind.sectionPrefix());
        try w.print("\n{s}    source: ", .{base_indent});
        try qsyaml.writeScalar(w, e.source.asString());
        try w.print("\n{s}    resolved: ", .{base_indent});
        try qsyaml.writeScalar(w, e.resolved);
        if (e.subdir) |sd| {
            try w.print("\n{s}    subdir: ", .{base_indent});
            try qsyaml.writeScalar(w, sd);
        }
        if (e.base_identity_sha256) |bid| {
            try w.print("\n{s}    base_identity_sha256: ", .{base_indent});
            try qsyaml.writeScalar(w, bid);
        }
        if (e.commit) |com| {
            try w.print("\n{s}    commit: ", .{base_indent});
            try qsyaml.writeScalar(w, com);
        }
        if (e.adapter) |ad| {
            try w.print("\n{s}    adapter: ", .{base_indent});
            try qsyaml.writeScalar(w, ad);
        }
        if (e.patches.items.len > 0) {
            try w.print("\n{s}    patches:", .{base_indent});
            for (e.patches.items) |lp| {
                try w.print("\n{s}      - path: ", .{base_indent});
                try qsyaml.writeScalar(w, lp.path);
                try w.print("\n{s}        sha256: ", .{base_indent});
                try qsyaml.writeScalar(w, lp.sha256);
            }
        }
        if (e.limits) |limits| {
            try w.print("\n{s}    limits:", .{base_indent});
            if (limits.entries) |n| try w.print("\n{s}      entries: {d}", .{ base_indent, n });
            if (limits.bytes) |n| try w.print("\n{s}      bytes: {d}", .{ base_indent, n });
        }
        const derived_path = try store.lockInstallPath(allocator, e.kind, e.name);
        defer allocator.free(derived_path);
        try w.print("\n{s}    install_path: ", .{base_indent});
        try qsyaml.writeScalar(w, derived_path);
        try w.print("\n{s}    sha256: ", .{base_indent});
        try qsyaml.writeScalar(w, e.sha256);
        if (e.source_sha256) |digest| {
            try w.print("\n{s}    source_sha256: ", .{base_indent});
            try qsyaml.writeScalar(w, digest);
        }
        if (e.prepared_sha256) |digest| {
            try w.print("\n{s}    prepared_sha256: ", .{base_indent});
            try qsyaml.writeScalar(w, digest);
        }
        if (e.edges.items.len > 0) {
            const edge_order = try allocator.alloc(usize, e.edges.items.len);
            defer allocator.free(edge_order);
            for (edge_order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, edge_order, e.edges.items, struct {
                fn lessThan(items: []const LockEdge, a: usize, b: usize) bool {
                    const c1 = std.mem.order(u8, items[a].from, items[b].from);
                    if (c1 != .eq) return c1 == .lt;
                    const c2 = std.mem.order(u8, items[a].want, items[b].want);
                    if (c2 != .eq) return c2 == .lt;
                    return std.mem.lessThan(u8, items[a].tag orelse "", items[b].tag orelse "");
                }
            }.lessThan);
            try w.print("\n{s}    edges:", .{base_indent});
            for (edge_order) |ri| {
                const edge = &e.edges.items[ri];
                try w.print("\n{s}      - from: ", .{base_indent});
                try qsyaml.writeScalar(w, edge.from);
                try w.print("\n{s}        want: ", .{base_indent});
                try qsyaml.writeScalar(w, edge.want);
                if (edge.tag) |t| {
                    try w.print("\n{s}        tag: ", .{base_indent});
                    try qsyaml.writeScalar(w, t);
                }
                if (edge.request_sha256) |req| {
                    try w.print("\n{s}        request_sha256: ", .{base_indent});
                    try qsyaml.writeScalar(w, &req);
                }
            }
        }
        try w.writeByte('\n');
    }
}

pub fn serializeEntriesCanonical(a: Allocator, entries: []const LockEntry) ![]u8 {
    try validateLockEntries(a, entries, true);
    var aw: std.Io.Writer.Allocating = .init(a);
    errdefer aw.deinit();
    try writePackagesMap(&aw.writer, a, entries, "");
    return aw.toOwnedSlice();
}

pub fn generateNoticesForEntries(
    allocator: Allocator,
    io: std.Io,
    st: *const store.Store,
    project_name: []const u8,
    project_version: []const u8,
    entries: []const LockEntry,
) ![]u8 {
    const inputs = try allocator.alloc(license.NoticeEntryInput, entries.len);
    defer allocator.free(inputs);
    const versions = try allocator.alloc(?[]u8, entries.len);
    defer {
        for (versions) |v| if (v) |s| allocator.free(s);
        allocator.free(versions);
    }
    @memset(versions, null);
    for (entries, 0..) |*e, i| {
        versions[i] = try e.displayVersionAlloc(allocator, st);
        inputs[i] = .{
            .name = e.name,
            .kind = e.kind.sectionPrefix(),
            .source = e.source.asString(),
            .resolved = e.resolved,
            .subdir = e.subdir,
            .version = versions[i],
            .commit = e.commit,
            .license = null,
            .sha256 = e.sha256,
            .transitive = e.isTransitive(),
        };
    }
    return license.generateNotices(allocator, io, st, project_name, project_version, inputs);
}

pub const LockSection = struct {
    key: []u8,
    backend: []u8,
    os: []u8,
    arch: []u8,
    gpu_family: ?[]u8 = null,
    chip: ?[]u8 = null,
    attested_features: std.ArrayListUnmanaged([]u8) = .empty,
    provided_backends: std.ArrayListUnmanaged([]u8) = .empty,
    matched_targets: std.ArrayListUnmanaged(MatchedTargetRef) = .empty,
    resolution: ?[64]u8 = null,
    entries: std.ArrayListUnmanaged(LockEntry) = .empty,

    pub fn deinit(self: *LockSection, a: Allocator) void {
        a.free(self.key);
        a.free(self.backend);
        a.free(self.os);
        a.free(self.arch);
        if (self.gpu_family) |gf| a.free(gf);
        if (self.chip) |c| a.free(c);
        for (self.attested_features.items) |f| a.free(f);
        self.attested_features.deinit(a);
        for (self.provided_backends.items) |b| a.free(b);
        self.provided_backends.deinit(a);
        for (self.matched_targets.items) |*mt| mt.deinit(a);
        self.matched_targets.deinit(a);
        for (self.entries.items) |*e| e.deinit(a);
        self.entries.deinit(a);
    }

    pub fn initCopy(
        a: Allocator,
        key: []const u8,
        backend: []const u8,
        os: []const u8,
        arch: []const u8,
    ) Allocator.Error!LockSection {
        const key_d = try a.dupe(u8, key);
        errdefer a.free(key_d);
        const backend_d = try a.dupe(u8, backend);
        errdefer a.free(backend_d);
        const os_d = try a.dupe(u8, os);
        errdefer a.free(os_d);
        const arch_d = try a.dupe(u8, arch);
        return .{
            .key = key_d,
            .backend = backend_d,
            .os = os_d,
            .arch = arch_d,
        };
    }

    pub fn clone(self: *const LockSection, a: Allocator) Allocator.Error!LockSection {
        var out = try initCopy(a, self.key, self.backend, self.os, self.arch);
        out.resolution = self.resolution;
        errdefer out.deinit(a);
        if (self.gpu_family) |gf| out.gpu_family = try a.dupe(u8, gf);
        if (self.chip) |c| out.chip = try a.dupe(u8, c);
        for (self.attested_features.items) |f| try out.attested_features.append(a, try a.dupe(u8, f));
        for (self.provided_backends.items) |b| try out.provided_backends.append(a, try a.dupe(u8, b));
        for (self.matched_targets.items) |*mt| try out.matched_targets.append(a, try mt.clone(a));
        for (self.entries.items) |*e| try out.entries.append(a, try e.clone(a));
        return out;
    }

    pub fn findEntry(self: *const LockSection, name: []const u8) ?*const LockEntry {
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    pub fn findEntryMut(self: *LockSection, name: []const u8) ?*LockEntry {
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        return null;
    }

    /// Computes the per-section Lock v4 resolution fingerprint (`"qpk-resolution-v4"`),
    /// binding the serialized manifest (including canonical `target:` predicates), `section_key`,
    /// build mode, recipe/adapter digests, and this section's canonical package graph.
    pub fn fingerprint(self: *const LockSection, a: Allocator, m: *const Manifest, builds: bool, recipes: [32]u8) ![64]u8 {
        return self.fingerprintOrder(a, m, builds, recipes, true);
    }

    pub fn fingerprintOrder(
        self: *const LockSection,
        a: Allocator,
        m: *const Manifest,
        builds: bool,
        recipes: [32]u8,
        sort_lists: bool,
    ) ![64]u8 {
        const project = try m.serializeOrder(a, sort_lists);
        defer a.free(project);
        const packages = try serializeEntriesCanonical(a, self.entries.items);
        defer a.free(packages);
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        for ([_][]const u8{
            "qpk-resolution-v4",
            project,
            self.key,
            if (builds) "build" else "no-build",
            &recipes,
            packages,
        }) |field| {
            hashField(&hash, field);
        }
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        return std.fmt.bytesToHex(digest, .lower);
    }

    /// Pure read-only owner for computing the 32-byte adapter_recipe input digest
    /// relative to `project_dir_fd` (zero `fetcher.zig` / CWD dependencies; shared by
    /// `resolution.zig` and S2b's `quickpack_lookup`).
    pub fn prepareInputsInDir(
        m: *Manifest,
        project_dir_fd: fsopen.Fd,
    ) ![32]u8 {
        std.mem.sort(DepSpec, m.deps.items, {}, struct {
            fn less(_: void, lhs: DepSpec, rhs: DepSpec) bool {
                return std.mem.lessThan(u8, lhs.name, rhs.name);
            }
        }.less);

        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        for (m.deps.items, 0..) |d, i| {
            if (i > 0 and std.mem.eql(u8, d.name, m.deps.items[i - 1].name)) return error.DuplicateDependency;
            if (d.adapter_recipe) |path| {
                var src = patchsrc.readWithMax(m.allocator, project_dir_fd, path, adapter.adapter_max_bytes) catch |err| switch (err) {
                    patchsrc.Error.OutOfMemory => return error.OutOfMemory,
                    patchsrc.Error.PathEscape => return error.PathEscape,
                    patchsrc.Error.NotRegular => return fsopen.Error.NotRegular,
                    patchsrc.Error.TooLarge => return fsopen.Error.TooLarge,
                    patchsrc.Error.NotFound => return fsopen.Error.NotFound,
                    else => return error.InvalidAdapter,
                };
                defer src.deinit(m.allocator);
                hash.update(&src.sha256);
            }
        }
        var digest: [32]u8 = undefined;
        hash.final(&digest);
        return digest;
    }

    pub const SectionFingerprintMatch = struct {
        expected: [64]u8,
        inputs: [32]u8,
        sort_lists: bool,
    };

    /// Pure read-only `"qpk-resolution-v4"` fingerprint check for `self` relative to `project_dir_fd`
    /// (zero `fetcher.zig` / CWD dependencies; shared by `resolution.zig` and `quickpack_lookup`).
    pub fn checkFingerprintInDir(
        self: *const LockSection,
        a: Allocator,
        m: *Manifest,
        project_dir_fd: fsopen.Fd,
        fixed_builds: ?bool,
    ) !?SectionFingerprintMatch {
        const locked = self.resolution orelse return error.IncompleteResolution;
        const build_modes: []const bool = if (fixed_builds) |b|
            (if (b) &.{true} else &.{false})
        else
            &.{ false, true };

        const inputs = try prepareInputsInDir(m, project_dir_fd);
        for ([_]bool{ true, false }) |sort_lists| {
            for (build_modes) |builds| {
                const candidate = try self.fingerprintOrder(a, m, builds, inputs, sort_lists);
                if (std.mem.eql(u8, &locked, &candidate)) {
                    return .{
                        .expected = candidate,
                        .inputs = inputs,
                        .sort_lists = sort_lists,
                    };
                }
            }
        }
        return null;
    }

    pub fn validate(self: *const LockSection, a: Allocator) !void {
        if (!isSafeEndpointName(self.backend)) return error.InvalidLockfile;
        if (self.os.len == 0 or self.arch.len == 0) return error.InvalidLockfile;
        if (self.resolution) |digest| {
            if (!validDigest(&digest)) return error.InvalidLockfile;
        }
        for (self.provided_backends.items) |b| {
            if (quickdevice.canonicalBackendName(b) == null) return error.InvalidLockfile;
        }
        for (self.matched_targets.items) |*mt| {
            if (!isSafeName(mt.name)) return error.InvalidLockfile;
            _ = try parseBaseIdentity(mt.slot);
        }
        const expected_key = try formatSectionKeyAlloc(a, self.backend, self.os, self.arch, self.matched_targets.items);
        defer a.free(expected_key);
        if (!std.mem.eql(u8, self.key, expected_key)) return error.InvalidLockfile;
        try validateLockEntries(a, self.entries.items, true);
    }

    pub fn generateNotices(
        self: *const LockSection,
        allocator: Allocator,
        io: std.Io,
        st: *const store.Store,
        project_name: []const u8,
        project_version: []const u8,
    ) ![]u8 {
        return generateNoticesForEntries(allocator, io, st, project_name, project_version, self.entries.items);
    }

    pub fn generateNoticesEmpty(
        self: *const LockSection,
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

pub const Lockfile = struct {
    allocator: Allocator,
    /// Multi-section Lock v4 storage (sorted by `key` on serialize).
    sections: std.ArrayListUnmanaged(LockSection) = .empty,
    /// Legacy v1/v2/v3 entry storage (and single-section working buffer during graph resolution).
    entries: std.ArrayListUnmanaged(LockEntry) = .empty,
    /// Legacy v2/v3 resolution digest (and single-section working buffer).
    resolution: ?[64]u8 = null,
    /// Set to `1`, `2`, or `3` when parsed from a legacy lockfile; `null` for v4.
    legacy_version: ?u8 = null,

    pub fn isLegacy(self: *const Lockfile) bool {
        return self.legacy_version != null;
    }

    pub fn init(allocator: Allocator) Lockfile {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Lockfile) void {
        for (self.sections.items) |*s| s.deinit(self.allocator);
        self.sections.deinit(self.allocator);
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
    }

    pub fn clone(self: *const Lockfile, a: Allocator) Allocator.Error!Lockfile {
        var out = Lockfile.init(a);
        errdefer out.deinit();
        out.resolution = self.resolution;
        out.legacy_version = self.legacy_version;
        for (self.sections.items) |*s| {
            try out.sections.append(a, try s.clone(a));
        }
        for (self.entries.items) |*e| {
            try out.entries.append(a, try e.clone(a));
        }
        return out;
    }

    pub fn findSection(self: *const Lockfile, key: []const u8) ?*const LockSection {
        for (self.sections.items) |*s| {
            if (std.mem.eql(u8, s.key, key)) return s;
        }
        return null;
    }

    pub fn findSectionMut(self: *Lockfile, key: []const u8) ?*LockSection {
        for (self.sections.items) |*s| {
            if (std.mem.eql(u8, s.key, key)) return s;
        }
        return null;
    }

    /// Replaces ONLY the section with matching `key`, preserving all other sections verbatim (R8).
    pub fn upsertSection(self: *Lockfile, section: LockSection) Allocator.Error!void {
        for (self.sections.items) |*existing| {
            if (std.mem.eql(u8, existing.key, section.key)) {
                existing.deinit(self.allocator);
                existing.* = section;
                return;
            }
        }
        try self.sections.append(self.allocator, section);
    }

    /// Returns the deduplicated, sorted union of `provided_backends` across all v4 sections.
    pub fn providedBackendsUnionAlloc(self: *const Lockfile, a: Allocator) Allocator.Error![][]u8 {
        var list: std.ArrayListUnmanaged([]u8) = .empty;
        errdefer {
            for (list.items) |s| a.free(s);
            list.deinit(a);
        }
        for (self.sections.items) |*s| {
            for (s.provided_backends.items) |b| {
                try appendUniqueOwnedStr(a, &list, b);
            }
        }
        sortOwnedStrings(list.items);
        return list.toOwnedSlice(a);
    }

    pub const ResolveSectionError = error{
        OutOfMemory,
        FileTooBig,
        PathEscape,
        IoFailed,
        ManifestMalformed,
    };

    fn sectionMatchesInstalledTransitiveTargets(
        a: Allocator,
        st_opt: ?*const store.Store,
        sec: *const LockSection,
        backend: []const u8,
        profile: *const quickdevice.DeviceProfile,
    ) ResolveSectionError!bool {
        const st = st_opt orelse return true;
        for (sec.entries.items) |*ent| {
            var pkg_dir = st.openPackage(ent.kind, ent.name) catch |err| switch (err) {
                error.NotInstalled => continue,
                error.PathEscape => return error.PathEscape,
                error.IoFailed => return error.IoFailed,
            };
            defer pkg_dir.close();

            var dep_m_opt = dep_manifest.loadDepManifestNoIo(a, &pkg_dir) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                error.FileTooBig => return error.FileTooBig,
                error.PathEscape => return error.PathEscape,
                error.NotInstalled => continue,
                error.IoFailed => return error.IoFailed,
                else => return error.ManifestMalformed,
            };
            defer if (dep_m_opt) |*dm| dm.deinit();
            const dep_m = if (dep_m_opt) |*dm| dm else continue;

            for (dep_m.deps.items) |*td| {
                if (td.target == null) continue;
                const base_id = try baseIdentitySha256(a, td);
                defer a.free(base_id);
                const matches = td.matchesDevice(backend, profile);
                if (matches) {
                    var found_mt = false;
                    for (sec.matched_targets.items) |*mt| {
                        if (mt.kind == td.kind and std.mem.eql(u8, mt.name, td.name) and std.mem.eql(u8, mt.slot, base_id)) {
                            found_mt = true;
                            break;
                        }
                    }
                    if (!found_mt) return false;
                } else {
                    for (sec.entries.items) |*cand| {
                        if (cand.kind != td.kind) continue;
                        if (!std.mem.eql(u8, packageBaseName(cand.name), td.name)) continue;
                        if (cand.hasRequester(ent.name)) return false;
                    }
                }
            }
        }
        return true;
    }

    /// Single owner for selecting the active Lock v4 section matching `(backend, profile)` for
    /// `m_opt` (when provided) and `st_opt` (when an installed store is available).
    /// Enforces that all direct matched `target:` deps are present, no unmatched direct `target:`
    /// dep is present as a root entry, every `attested_features` token in the section is attested
    /// on `profile`, and every installed transitive `target:` dep agrees with `profile`.
    pub fn resolveActiveSection(
        self: *const Lockfile,
        a: Allocator,
        m_opt: ?*const Manifest,
        st_opt: ?*const store.Store,
        backend: []const u8,
        profile: *const quickdevice.DeviceProfile,
    ) ResolveSectionError!?*const LockSection {
        const os_str = profileOsName(profile);
        const arch_str = profileArchName(profile);

        var direct: DirectTargetSummary = .{};
        defer direct.deinit(a);
        if (m_opt) |m| {
            direct = try collectDirectMatchedTargetsAlloc(a, m, backend, profile);
        }
        const direct_key = try formatSectionKeyAlloc(a, backend, os_str, arch_str, direct.matched_targets.items);
        defer a.free(direct_key);

        const view = devmatch.MatchProfile.fromDeviceProfile(profile);
        var best: ?*const LockSection = null;
        var best_matched_count: usize = 0;

        for (self.sections.items) |*sec| {
            if (!std.ascii.eqlIgnoreCase(sec.backend, backend)) continue;
            if (!std.mem.eql(u8, sec.os, os_str)) continue;
            if (!std.mem.eql(u8, sec.arch, arch_str)) continue;

            // Every attested feature required by this section must be attested on `profile`.
            if (sec.attested_features.items.len > 0) {
                const feats_const: []const []const u8 = @ptrCast(sec.attested_features.items);
                const feat_target: devmatch.Target = .{ .features = feats_const };
                if (!devmatch.accepts(&view, &feat_target).matched) continue;
            }

            // Every direct matched target must be present in `sec.matched_targets`.
            var all_direct_present = true;
            for (direct.matched_targets.items) |*dm| {
                var found = false;
                for (sec.matched_targets.items) |*sm| {
                    if (dm.eql(sm)) {
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    all_direct_present = false;
                    break;
                }
            }
            if (!all_direct_present) continue;

            // No direct dep with `target:` that failed `matchesDevice` may be present as a root entry.
            if (m_opt) |m| {
                const root_from = try formatRootFromAlloc(a, m.name);
                defer a.free(root_from);
                var has_forbidden_root = false;
                for (m.deps.items) |*d| {
                    if (d.target == null) continue;
                    if (d.matchesDevice(backend, profile)) continue;
                    if (sec.findEntry(d.name)) |ent| {
                        if (ent.hasRequester(root_from)) {
                            has_forbidden_root = true;
                            break;
                        }
                    }
                }
                if (has_forbidden_root) continue;
            }

            // Every installed transitive `target:` dep must match `profile` consistently with `sec`.
            if (!try sectionMatchesInstalledTransitiveTargets(a, st_opt, sec, backend, profile)) continue;

            // Prefer the candidate with the most matched targets (covering transitive `target:` deps).
            if (best == null or sec.matched_targets.items.len > best_matched_count) {
                best = sec;
                best_matched_count = sec.matched_targets.items.len;
            }
        }
        return best;
    }

    /// Returns the single-section entries slice for callers operating on an active/working lock:
    /// `self.entries` if populated (working graph or legacy v1/v2/v3), else `sections[0].entries`
    /// when a v4 lock holds exactly one section.
    pub fn defaultEntries(self: *const Lockfile) []const LockEntry {
        if (self.entries.items.len > 0 or self.isLegacy()) return self.entries.items;
        if (self.sections.items.len == 1) return self.sections.items[0].entries.items;
        return &.{};
    }

    pub fn pruneUnvisited(self: *Lockfile) void {
        var i = self.entries.items.len;
        while (i > 0) {
            i -= 1;
            if (self.entries.items[i].edges.items.len == 0) {
                var stale = self.entries.swapRemove(i);
                stale.deinit(self.allocator);
            }
        }
    }

    pub fn findEntry(self: *const Lockfile, name: []const u8) ?*const LockEntry {
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        if (self.sections.items.len == 1) {
            return self.sections.items[0].findEntry(name);
        }
        return null;
    }

    pub fn findEntryMut(self: *Lockfile, name: []const u8) ?*LockEntry {
        for (self.entries.items) |*e| {
            if (std.mem.eql(u8, e.name, name)) return e;
        }
        if (self.sections.items.len == 1) {
            return self.sections.items[0].findEntryMut(name);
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

    pub fn decodeForReader(allocator: Allocator, text: []const u8) !Lockfile {
        var doc = qsyaml.parse(allocator, text, .{ .max_bytes = lock_max_bytes }) catch |err| {
            return if (err == error.EmptyDocument) error.InvalidLockfile else err;
        };
        defer doc.deinit();

        var lf = Lockfile.init(allocator);
        errdefer lf.deinit();

        const root_map = doc.asMap(null) catch return error.InvalidLockfile;
        const version = root_map.getInt(i64, "version", null) catch return error.InvalidLockfile;

        if (version == 4) {
            root_map.expectOnly(&LOCK_V4_ROOT_KEYS, null) catch return error.InvalidLockfile;
            const secs_map = root_map.getMap("sections", null) catch return error.InvalidLockfile;

            var sit = secs_map.entries.iterator();
            while (sit.next()) |skv| {
                const sec_key = skv.key_ptr.*;
                if (sec_key.len == 0) return error.InvalidLockfile;
                const stbl = skv.value_ptr.asMap(sec_key, null) catch return error.InvalidLockfile;
                stbl.expectOnly(&LOCK_V4_SECTION_KEYS, null) catch return error.InvalidLockfile;

                const backend_s = stbl.getString("backend", null) catch return error.InvalidLockfile;
                const os_s = stbl.getString("os", null) catch return error.InvalidLockfile;
                const arch_s = stbl.getString("arch", null) catch return error.InvalidLockfile;

                var sec = try LockSection.initCopy(allocator, sec_key, backend_s, os_s, arch_s);
                errdefer sec.deinit(allocator);

                if (stbl.getOptionalString("gpu_family", null) catch return error.InvalidLockfile) |gf| {
                    sec.gpu_family = try allocator.dupe(u8, gf);
                }
                if (stbl.getOptionalString("chip", null) catch return error.InvalidLockfile) |ch| {
                    sec.chip = try allocator.dupe(u8, ch);
                }
                if (stbl.getOptionalList("attested_features", null) catch return error.InvalidLockfile) |arr| {
                    for (arr) |item| {
                        const fs = item.asString("attested_features", null) catch return error.InvalidLockfile;
                        if (fs.len == 0) return error.InvalidLockfile;
                        try appendUniqueOwnedStr(allocator, &sec.attested_features, fs);
                    }
                }
                if (stbl.getOptionalList("provided_backends", null) catch return error.InvalidLockfile) |arr| {
                    for (arr) |item| {
                        const bs = item.asString("provided_backends", null) catch return error.InvalidLockfile;
                        if (quickdevice.canonicalBackendName(bs) == null) return error.InvalidLockfile;
                        try appendUniqueOwnedStr(allocator, &sec.provided_backends, bs);
                    }
                }
                if (stbl.getOptionalList("matched_targets", null) catch return error.InvalidLockfile) |arr| {
                    for (arr) |item| {
                        const mm = item.asMap("matched_targets", null) catch return error.InvalidLockfile;
                        mm.expectOnly(&LOCK_MATCHED_TARGET_KEYS, null) catch return error.InvalidLockfile;
                        const kind_s = mm.getString("kind", null) catch return error.InvalidLockfile;
                        const kind = DepKind.fromString(kind_s) orelse return error.InvalidLockfile;
                        const name_s = mm.getString("name", null) catch return error.InvalidLockfile;
                        if (!isSafeName(name_s)) return error.InvalidLockfile;
                        const slot_s = mm.getString("slot", null) catch return error.InvalidLockfile;
                        _ = try parseBaseIdentity(slot_s);
                        try appendUniqueMatchedTarget(allocator, &sec.matched_targets, kind, name_s, slot_s);
                    }
                }
                if (stbl.getNullableString("resolution", null) catch return error.InvalidLockfile) |digest| {
                    if (!validDigest(digest)) return error.InvalidLockfile;
                    sec.resolution = digest[0..64].*;
                }
                const pkgs = stbl.getMap("packages", null) catch return error.InvalidLockfile;
                try parsePackagesMap(allocator, pkgs, .v4, &sec.entries);
                try sec.validate(allocator);
                if (lf.findSection(sec.key) != null) return error.InvalidLockfile;
                try lf.sections.append(allocator, sec);
            }
            return lf;
        }

        if (version == 3) {
            root_map.expectOnly(&LOCK_V3_ROOT_KEYS, null) catch return error.InvalidLockfile;
            if (root_map.getNullableString("resolution", null) catch return error.InvalidLockfile) |digest| {
                if (!validDigest(digest)) return error.InvalidLockfile;
                lf.resolution = digest[0..64].*;
            }
            lf.legacy_version = 3;
        } else if (version == 2) {
            root_map.expectOnly(&LOCK_V2_ROOT_KEYS, null) catch return error.InvalidLockfile;
            if (root_map.getNullableString("resolution", null) catch return error.InvalidLockfile) |digest| {
                if (!validDigest(digest)) return error.InvalidLockfile;
                lf.resolution = digest[0..64].*;
            }
            lf.legacy_version = 2;
        } else if (version == 1) {
            root_map.expectOnly(&LOCK_V1_ROOT_KEYS, null) catch return error.InvalidLockfile;
            lf.legacy_version = 1;
        } else {
            if (version > LOCK_MAX_VERSION) {
                std.debug.print("qpk: lockfile version {d} requires a newer qpk; upgrade qpk\n", .{version});
            }
            return error.InvalidLockfile;
        }
        const is_v3 = version == 3;
        const pkgs = root_map.getMap("packages", null) catch return error.InvalidLockfile;
        try parsePackagesMap(allocator, pkgs, if (is_v3) .v3 else .v1_v2, &lf.entries);
        try validateLockEntries(allocator, lf.entries.items, is_v3);
        return lf;
    }

    /// Serializes a Lock v4 multi-section YAML document with sections sorted by `key`.
    pub fn serialize(self: *const Lockfile, allocator: Allocator) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("# Auto-generated by quickpack (qpk). Do not edit manually.\nversion: 4\n");
        if (self.sections.items.len == 0) {
            try w.writeAll("sections: {}\n");
            return aw.toOwnedSlice();
        }

        const order = try allocator.alloc(usize, self.sections.items.len);
        defer allocator.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, self.sections.items, struct {
            fn less(items: []const LockSection, x: usize, y: usize) bool {
                return std.mem.lessThan(u8, items[x].key, items[y].key);
            }
        }.less);

        try w.writeAll("sections:\n");
        for (order) |si| {
            const sec = &self.sections.items[si];
            try sec.validate(allocator);
            try w.writeAll("  ");
            try qsyaml.writeScalar(w, sec.key);
            try w.writeAll(":\n    backend: ");
            try qsyaml.writeScalar(w, sec.backend);
            try w.writeAll("\n    os: ");
            try qsyaml.writeScalar(w, sec.os);
            try w.writeAll("\n    arch: ");
            try qsyaml.writeScalar(w, sec.arch);
            try w.writeByte('\n');
            if (sec.gpu_family) |gf| {
                try w.writeAll("    gpu_family: ");
                try qsyaml.writeScalar(w, gf);
                try w.writeByte('\n');
            }
            if (sec.chip) |ch| {
                try w.writeAll("    chip: ");
                try qsyaml.writeScalar(w, ch);
                try w.writeByte('\n');
            }
            if (sec.attested_features.items.len > 0) {
                try w.writeAll("    attested_features:\n");
                try writeStringList(w, allocator, sec.attested_features.items, true);
            }
            if (sec.provided_backends.items.len > 0) {
                try w.writeAll("    provided_backends:\n");
                try writeStringList(w, allocator, sec.provided_backends.items, true);
            }
            if (sec.matched_targets.items.len > 0) {
                const mt_order = try allocator.alloc(usize, sec.matched_targets.items.len);
                defer allocator.free(mt_order);
                for (mt_order, 0..) |*slot, i| slot.* = i;
                std.mem.sort(usize, mt_order, sec.matched_targets.items, struct {
                    fn less(items: []const MatchedTargetRef, x: usize, y: usize) bool {
                        const c1 = std.mem.order(u8, items[x].kind.sectionPrefix(), items[y].kind.sectionPrefix());
                        if (c1 != .eq) return c1 == .lt;
                        const c2 = std.mem.order(u8, items[x].name, items[y].name);
                        if (c2 != .eq) return c2 == .lt;
                        return std.mem.lessThan(u8, items[x].slot, items[y].slot);
                    }
                }.less);
                try w.writeAll("    matched_targets:\n");
                for (mt_order) |mi| {
                    const mt = &sec.matched_targets.items[mi];
                    try w.writeAll("      - kind: ");
                    try qsyaml.writeScalar(w, mt.kind.sectionPrefix());
                    try w.writeAll("\n        name: ");
                    try qsyaml.writeScalar(w, mt.name);
                    try w.writeAll("\n        slot: ");
                    try qsyaml.writeScalar(w, mt.slot);
                    try w.writeByte('\n');
                }
            }
            if (sec.resolution) |res| {
                try w.print("    resolution: \"{s}\"\n", .{&res});
            } else {
                try w.writeAll("    resolution: null\n");
            }
            try writePackagesMap(w, allocator, sec.entries.items, "    ");
        }
        return aw.toOwnedSlice();
    }

    pub fn generateNotices(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        st: *const store.Store,
        project_name: []const u8,
        project_version: []const u8,
    ) ![]u8 {
        return generateNoticesForEntries(allocator, io, st, project_name, project_version, self.defaultEntries());
    }

    pub fn generateNoticesEmpty(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        project_name: []const u8,
        project_version: []const u8,
    ) ![]u8 {
        _ = io;
        if (self.defaultEntries().len != 0) return error.NotInstalled;
        return license.generateNoticesEmpty(allocator, project_name, project_version);
    }
};

test "Q1 rejects unsupported schemas and incomplete locks" {
    const a = std.testing.allocator;
    const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const base_id = BASE_INPUTS_PREFIX ++ sha;
    for ([_][]const u8{
        "",
        "version: 1\n",
        "version: 9\npackages: {}\n",
        "version: 1\npackages:\n  foo: {}\n",
        "version: 1\nresolution: null\npackages: {}\n",
        "version: 2\npackages: {}\n",
        "version: 2\nresolution: 1\npackages: {}\n",
        "version: 2\nresolution: \"short\"\npackages: {}\n",
        "version: 3\npackages: {}\n",
        "version: 3\nresolution: 1\npackages: {}\n",
        "version: 3\nresolution: \"short\"\npackages: {}\n",
        // v3 entry missing base_identity_sha256
        "version: 3\nresolution: null\npackages:\n  demo:\n    kind: libs\n    source: path\n    resolved: path:upstream\n    install_path: .quickpack/libs/demo\n    sha256: \"sha256-tree-v2:" ++ sha ++ "\"\n    edges:\n      - from: \"root:app\"\n        want: head\n",
        // v3 entry missing edges
        "version: 3\nresolution: null\npackages:\n  demo:\n    kind: libs\n    source: path\n    resolved: path:upstream\n    base_identity_sha256: \"" ++ base_id ++ "\"\n    install_path: .quickpack/libs/demo\n    sha256: \"sha256-tree-v2:" ++ sha ++ "\"\n",
        // v3 entry with removed legacy field `version`
        "version: 3\nresolution: null\npackages:\n  demo:\n    kind: libs\n    source: path\n    resolved: path:upstream\n    version: 1.0.0\n    base_identity_sha256: \"" ++ base_id ++ "\"\n    install_path: .quickpack/libs/demo\n    sha256: \"sha256-tree-v2:" ++ sha ++ "\"\n    edges:\n      - from: \"root:app\"\n        want: head\n",
        // v3 entry with mismatched __qpk_ suffix
        "version: 3\nresolution: null\npackages:\n  demo__qpk_000000000000000000000000:\n    kind: libs\n    source: path\n    resolved: path:upstream\n    base_identity_sha256: \"" ++ base_id ++ "\"\n    install_path: .quickpack/libs/demo__qpk_000000000000000000000000\n    sha256: \"sha256-tree-v2:" ++ sha ++ "\"\n    edges:\n      - from: \"root:app\"\n        want: head\n",
    }) |bad| {
        try std.testing.expectError(error.InvalidLockfile, Lockfile.decodeForReader(a, bad));
    }
    // Unknown base_identity encoding tag in v3 fails closed with LegacyLockfile.
    const unknown_tag_v3 =
        "version: 3\nresolution: null\npackages:\n  demo:\n    kind: libs\n    source: path\n    resolved: path:upstream\n    base_identity_sha256: \"qpk-base-inputs-v9:" ++ sha ++ "\"\n    install_path: .quickpack/libs/demo\n    sha256: \"sha256-tree-v2:" ++ sha ++ "\"\n    edges:\n      - from: \"root:app\"\n        want: head\n";
    try std.testing.expectError(error.LegacyLockfile, Lockfile.decodeForReader(a, unknown_tag_v3));
    try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(a, "schema: 9\n"));
}

test "Q1 distinguishes v4 locks from legacy v1, v2, and v3" {
    const a = std.testing.allocator;
    var v1 = try Lockfile.decodeForReader(a, "version: 1\npackages: {}\n");
    defer v1.deinit();
    try std.testing.expectEqual(@as(?u8, 1), v1.legacy_version);
    try std.testing.expect(v1.isLegacy());

    var v2 = try Lockfile.decodeForReader(a, "version: 2\nresolution: null\npackages: {}\n");
    defer v2.deinit();
    try std.testing.expectEqual(@as(?u8, 2), v2.legacy_version);
    try std.testing.expect(v2.isLegacy());

    var v3 = try Lockfile.decodeForReader(a, "version: 3\nresolution: null\npackages: {}\n");
    defer v3.deinit();
    try std.testing.expectEqual(@as(?u8, 3), v3.legacy_version);
    try std.testing.expect(v3.isLegacy());

    const empty_v4_bytes = try v1.serialize(a);
    defer a.free(empty_v4_bytes);
    try std.testing.expectEqualStrings(
        "# Auto-generated by quickpack (qpk). Do not edit manually.\nversion: 4\nsections: {}\n",
        empty_v4_bytes,
    );
    var parsed_v4 = try Lockfile.decodeForReader(a, empty_v4_bytes);
    defer parsed_v4.deinit();
    try std.testing.expect(!parsed_v4.isLegacy());
    try std.testing.expectEqual(@as(usize, 0), parsed_v4.sections.items.len);
}

test "Q1 v4 lock binds section_key, target predicates, and build mode with canonical round trip" {
    const a = std.testing.allocator;
    const raw_v4 =
        \\version: 4
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    resolution: null
        \\    packages: {}
        \\
    ;
    var lf = try Lockfile.decodeForReader(a, raw_v4);
    defer lf.deinit();
    try std.testing.expect(!lf.isLegacy());
    const sec = lf.findSectionMut("metal/macos/arm64").?;
    try std.testing.expect(sec.resolution == null);
    var m = try Manifest.parseFromYaml(a, "package:\n  name: demo\n");
    defer m.deinit();
    const recipes: [32]u8 = @splat(0);
    sec.resolution = try sec.fingerprint(a, &m, true, recipes);
    const bytes = try lf.serialize(a);
    defer a.free(bytes);
    var parsed = try Lockfile.decodeForReader(a, bytes);
    defer parsed.deinit();
    const again = try parsed.serialize(a);
    defer a.free(again);
    try std.testing.expectEqualStrings(bytes, again);
    const psec = parsed.findSection("metal/macos/arm64").?;
    const same = try psec.fingerprint(a, &m, true, recipes);
    const skipped = try psec.fingerprint(a, &m, false, recipes);
    try std.testing.expectEqualStrings(&psec.resolution.?, &same);
    try std.testing.expect(!std.mem.eql(u8, &same, &skipped));
}

test "Q1 optional source and prepared digests round trip and reject malformed values" {
    const a = std.testing.allocator;
    const source = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const prepared = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    const base_id = BASE_INPUTS_PREFIX ++ source;
    const base =
        "version: 4\nsections:\n  metal/macos/arm64:\n    backend: metal\n    os: macos\n    arch: arm64\n    resolution: null\n    packages:\n      demo:\n        kind: libs\n        source: path\n        resolved: path:upstream\n        base_identity_sha256: \"" ++ base_id ++ "\"\n        install_path: .quickpack/libs/demo\n        sha256: \"sha256-tree-v2:" ++ prepared ++ "\"\n        edges:\n          - from: \"root:app\"\n            want: head\n";
    const with_source = base ++ "        source_sha256: \"sha256-tree-v2:" ++ source ++ "\"\n";
    const with_both = with_source ++ "        prepared_sha256: \"sha256-tree-v2:" ++ prepared ++ "\"\n";
    const prepared_only = base ++ "        prepared_sha256: \"sha256-tree-v2:" ++ prepared ++ "\"\n";
    const want_src = TREE_DIGEST_PREFIX ++ source;
    const want_prep = TREE_DIGEST_PREFIX ++ prepared;
    for ([_][]const u8{ base, with_source, prepared_only, with_both }, 0..) |fixture, i| {
        var lf = try Lockfile.decodeForReader(a, fixture);
        defer lf.deinit();
        const bytes = try lf.serialize(a);
        defer a.free(bytes);
        var parsed = try Lockfile.decodeForReader(a, bytes);
        defer parsed.deinit();
        const entry = parsed.findEntry("demo").?;
        try std.testing.expectEqualStrings(if (i == 1 or i == 3) want_src else "", entry.source_sha256 orelse "");
        try std.testing.expectEqualStrings(if (i > 1) want_prep else "", entry.prepared_sha256 orelse "");
        const again = try parsed.serialize(a);
        defer a.free(again);
        try std.testing.expectEqualStrings(bytes, again);
        if (entry.prepared_sha256) |digest| {
            digest[TREE_DIGEST_PREFIX.len] = 'x';
            try std.testing.expectError(error.InvalidLockfile, parsed.serialize(a));
        }
    }
    for ([_][]const u8{
        base ++ "        source_sha256: null\n",
        base ++ "        source_sha256: short\n",
        with_source ++ "        prepared_sha256: " ++ source ++ "a\n",
        with_source ++ "        prepared_sha256: z" ++ source[1..] ++ "\n",
        base ++ "      other:\n        kind: libs\n        source: path\n        resolved: path:other\n        base_identity_sha256: \"" ++ base_id ++ "\"\n        install_path: .quickpack/libs/demo\n        sha256: \"sha256-tree-v2:" ++ source ++ "\"\n        edges:\n          - from: \"root:app\"\n            want: head\n",
        base ++ "      Demo:\n        kind: libs\n        source: path\n        resolved: path:other\n        base_identity_sha256: \"" ++ base_id ++ "\"\n        install_path: .quickpack/libs/Demo\n        sha256: \"sha256-tree-v2:" ++ source ++ "\"\n        edges:\n          - from: \"root:app\"\n            want: head\n",
    }) |bad| {
        try std.testing.expectError(error.InvalidLockfile, Lockfile.decodeForReader(a, bad));
    }

    // Versioned tree digest: v2 accepted, unknown algorithm refused, v1 fails closed in requireTreeDigestV2.
    const v2_hex = "sha256-tree-v2:" ++ prepared;
    const td_v2 = try parseTreeDigest(v2_hex);
    try std.testing.expectEqual(TreeDigest.Algo.sha256_tree_v2, td_v2.algo);
    try std.testing.expectEqualStrings(prepared, try requireTreeDigestV2(v2_hex, "demo"));
    try std.testing.expectError(error.LegacyDigest, requireTreeDigestV2(prepared, "demo"));
    try std.testing.expectError(error.LegacyDigest, requireTreeDigestV2("sha256-tree-v1:" ++ prepared, "demo"));
    try std.testing.expectError(error.UnsupportedDigestAlgorithm, parseTreeDigest("sha256-tree-v9:" ++ prepared));
    const bad_algo_lock =
        "version: 4\nsections:\n  metal/macos/arm64:\n    backend: metal\n    os: macos\n    arch: arm64\n    resolution: null\n    packages:\n      demo:\n        kind: libs\n        source: path\n        resolved: path:upstream\n        base_identity_sha256: \"" ++ base_id ++ "\"\n        install_path: .quickpack/libs/demo\n        sha256: \"sha256-tree-v9:" ++ prepared ++ "\"\n        edges:\n          - from: \"root:app\"\n            want: head\n";
    try std.testing.expectError(error.UnsupportedDigestAlgorithm, Lockfile.decodeForReader(a, bad_algo_lock));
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

test "DepKind.SECTION_KEYS drives manifest sections and fromString" {
    const a = std.testing.allocator;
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
    }

    // `dependencies:` is a manifest-only alias for `.asset`.
    var dep_m = try Manifest.parseFromYaml(a, "dependencies:\n  x: path:../x\n");
    defer dep_m.deinit();
    try std.testing.expectEqual(@as(usize, 1), dep_m.deps.items.len);
    try std.testing.expectEqual(DepKind.asset, dep_m.deps.items[0].kind);
    try std.testing.expect(DepKind.fromString("dependencies") == null);
}
