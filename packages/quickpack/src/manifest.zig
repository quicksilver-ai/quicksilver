//! `quickpack.yaml` manifest and `quickpack.lock` lockfile schema, per-endpoint module
//! entrypoint resolution, shorthand spec parser, and deterministic YAML serializer.

const std = @import("std");
const fsopen = @import("fsopen");
const backend_catalog = @import("backend_catalog");
const qsyaml = @import("qsyaml");
const qpk_build_opts = @import("qpk_build_opts");
const address = @import("address.zig");
const command_text = @import("command_text.zig");
const semver = @import("semver.zig");
const manifest_schema = @import("manifest_schema.zig");
const adapter = @import("adapter.zig");
const license = @import("license.zig");
const SecurityPolicy = @import("security_policy.zig").SecurityPolicy;
const store = @import("store.zig");
const dep_manifest = @import("dep_manifest.zig");
const patchsrc = @import("patchsrc.zig");
const ssh_key = @import("ssh_key.zig");

const Allocator = std.mem.Allocator;

pub const manifest_max_bytes: usize = 4 * 1024 * 1024;
pub const lock_max_bytes: usize = 4 * 1024 * 1024;
/// The newest schema that this qpk reads. A manifest has schema 2 only if it uses a key that an older qpk
/// must not ignore (`Manifest.neededSchema`), because an older qpk then asks for an update.
pub const MANIFEST_SCHEMA_VERSION: i64 = 2;
pub const LOCK_MAX_VERSION: i64 = 5;

pub const MANIFEST_ROOT_KEYS = [_][]const u8{
    "schema",    "package",     "name",     "version",        "description",
    "license",   "publish",     "licenses", "license_policy", "security",
    "endpoints", "entrypoints", "bin",      "scripts",
} ++ DepKind.SECTION_KEYS ++ [_][]const u8{"dependencies"};
pub const PACKAGE_KEYS = [_][]const u8{
    "name",     "version", "description", "license", "publish",    "standalone",
    "kind",     "header",  "language",    "cli",     "tag_prefix", "citation",
    "bibtex",   "tags",
};
pub const ENTRYPOINT_KEYS = [_][]const u8{ "library", "symbol", "shutdown_symbol", "build", "target", "arch" };
pub const DEP_KEYS = [_][]const u8{
    "kind",        "source",             "repo",     "url",         "path",
    "subdir",      "version",            "tag",      "rev",         "sha256",
    "build",       "limits",             "optional", "source_only", "size",
    "endpoints",   "target",             "adapter",  "patches",     "files",
    "entrypoints", "endpoint_overrides", "citation", "bibtex",
    "publisher_key",
};
/// `files_from` is a key that only qpk writes, into the manifest that it generates for a closure.
const GENERATED_DEP_KEYS = DEP_KEYS ++ [_][]const u8{"files_from"};
pub const PATCH_MAP_KEYS = [_][]const u8{ "path", "src", "replace" };
pub const LIMITS_KEYS = [_][]const u8{ "entries", "bytes" };

pub const LOCK_V1_ROOT_KEYS = [_][]const u8{ "version", "packages" };
pub const LOCK_V2_ROOT_KEYS = [_][]const u8{ "version", "resolution", "packages" };
pub const LOCK_V3_ROOT_KEYS = [_][]const u8{ "version", "resolution", "packages" };
pub const LOCK_V4_ROOT_KEYS = [_][]const u8{ "version", "sections" };
pub const LOCK_V4_SECTION_KEYS = [_][]const u8{
    "backend", "os", "arch", "provided_backends", "resolution", "packages",
};
pub const LOCK_V5_SECTION_KEYS = [_][]const u8{
    "backend", "os", "arch", "provided_backends", "build_mode", "resolution", "packages",
};
pub const EARLIER_V4_SECTION_KEYS = [_][]const u8{
    "gpu_family", "chip", "attested_features", "matched_targets",
};
pub const LOCK_V1_V2_ENTRY_KEYS = [_][]const u8{
    "kind",          "source",          "resolved",       "subdir",
    "version",       "identity_sha256", "request_sha256", "git_ref",
    "commit",        "adapter",         "license",        "recipe",
    "patches",       "limits",          "install_path",   "sha256",
    "source_sha256", "prepared_sha256", "transitive",     "required_by",
};
pub const LOCK_V3_ENTRY_KEYS = [_][]const u8{
    "kind",                 "source",        "resolved",        "subdir",
    "base_identity_sha256", "commit",        "adapter",         "license",
    "recipe",               "patches",       "limits",          "install_path",
    "sha256",               "source_sha256", "prepared_sha256", "edges",
};
/// Lock v4 drops `license:` (license-gate rev 3 D2(a)) and `recipe:` (Recipes S3, #823).
pub const LOCK_V4_ENTRY_KEYS = [_][]const u8{
    "kind",                 "source",       "resolved", "subdir",
    "base_identity_sha256", "commit",       "adapter",  "patches",
    "limits",               "install_path", "sha256",   "source_sha256",
    "prepared_sha256",      "edges",
};
/// Lock v5 (#1272, #1355) keeps `quickpack.lock` portable across machines/OSes by removing
/// machine-local post-build `sha256:` (built outputs are verified via `.quickpack/.qpk-receipt`),
/// requiring `prepared_sha256` on every entry, and recording `built: true` when a build ran.
pub const LOCK_V5_ENTRY_KEYS = [_][]const u8{
    "kind",                 "source",         "resolved",      "subdir",
    "base_identity_sha256", "commit",         "tag",           "archive_name",
    "archive_kind",         "archive_sha256", "adapter",       "patches",
    "limits",               "install_path",   "source_sha256", "prepared_sha256",
    "built",                "edges",
};
pub const LOCK_EDGE_KEYS = [_][]const u8{ "from", "want", "tag", "request_sha256" };
pub const LOCK_PATCH_KEYS = [_][]const u8{ "path", "sha256" };

pub const ROOT_FROM_PREFIX = "root:";
pub const SLOT_MARKER = "__qpk_";

pub const MANIFEST_FILE = "quickpack.yaml";
pub const ADAPTED_MANIFEST_FILE = ".quickpack-adapted.yaml";
pub const LOCK_FILE = "quickpack.lock";
pub const STORE_DIR = ".quickpack";
pub const STORE_DIR_GITIGNORE = STORE_DIR ++ "/";
pub const DEFAULT_QS_REPO = manifest_schema.DEFAULT_QS_REPO;
pub const DepKind = manifest_schema.DepKind;
pub const DEP_SECTION_KEYS = manifest_schema.DEP_SECTION_KEYS;
pub const extractGithubSlug = manifest_schema.extractGithubSlug;
pub const isQuicksilverRepo = manifest_schema.isQuicksilverRepo;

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

/// Reserved command names owned by Quickpack's PATH setup (plus legacy `env`/`env.fish`).
pub fn isReservedBinName(s: []const u8) bool {
    return std.mem.eql(u8, s, "qpk-env") or
        std.mem.eql(u8, s, "qpk-env.fish") or
        std.mem.eql(u8, s, "env") or
        std.mem.eql(u8, s, "env.fish");
}

/// Maximum byte length of a safe single-component package, version, or release asset name.
pub const MAX_SAFE_NAME_LEN: usize = 128;

/// Human-readable summary of the `isSafeName` character and structure rules.
pub const PACKAGE_NAME_RULES = "allowed: 1..128 ASCII [A-Za-z0-9._-], no leading '-', not '.' or '..', no '..', and not a .git metadata name";

/// Validates safe single-component names (dep names, runtime versions, filenames):
/// non-empty, ASCII `[A-Za-z0-9._-]`, not `.`/`..`, no `..`, not starting with `-`,
/// and not matching `isGitMetadataSegment`.
pub fn isSafeName(s: []const u8) bool {
    if (s.len == 0 or s.len > MAX_SAFE_NAME_LEN) return false;
    if (s[0] == '-' or std.mem.eql(u8, s, ".") or std.mem.eql(u8, s, "..")) return false;
    if (std.mem.indexOf(u8, s, "..") != null) return false;
    if (isGitMetadataSegment(s)) return false;
    for (s) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '_' or c == '-' or c == '.')) return false;
    }
    return true;
}

fn envIdentByte(c: u8) u8 {
    return if (std.ascii.isAlphanumeric(c)) std.ascii.toUpper(c) else '_';
}

/// The part of the `QPK_*` variable names of `qpk run` that stands for the dependency `name`.
pub fn envIdent(a: Allocator, name: []const u8) Allocator.Error![]u8 {
    const out = try a.dupe(u8, name);
    for (out) |*c| c.* = envIdentByte(c.*);
    return out;
}

fn sameEnvIdent(x: []const u8, y: []const u8) bool {
    if (x.len != y.len) return false;
    for (x, y) |cx, cy| if (envIdentByte(cx) != envIdentByte(cy)) return false;
    return true;
}

/// Most `package.tags` entries that a manifest may have. The registry at qsrv.ai checks the same
/// rule, so the numbers here and there must agree.
pub const MAX_PACKAGE_TAGS: usize = 10;
/// Most characters in one `package.tags` entry.
pub const MAX_PACKAGE_TAG_LEN: usize = 24;
/// The `package.tags` rule as the error message says it.
pub const PACKAGE_TAG_RULES = std.fmt.comptimePrint(
    "allowed: at most {d} tags, each 1..{d} characters of [a-z0-9-] that starts with a letter or digit, no duplicates",
    .{ MAX_PACKAGE_TAGS, MAX_PACKAGE_TAG_LEN },
);

/// True if `tag` is one valid `package.tags` entry: 1..`MAX_PACKAGE_TAG_LEN` characters of
/// `[a-z0-9-]` that starts with a letter or digit. The count and duplicates are checked by the parser.
pub fn isValidPackageTag(tag: []const u8) bool {
    if (tag.len == 0 or tag.len > MAX_PACKAGE_TAG_LEN or tag[0] == '-') return false;
    for (tag) |c| {
        if (!(std.ascii.isLower(c) or std.ascii.isDigit(c) or c == '-')) return false;
    }
    return true;
}

/// Single owner for validating root `package.name` values (#1300).
/// Called by `Manifest.initDefault` (`qpk init`) and `Manifest.parseFromYaml`.
pub fn validatePackageName(name: []const u8) error{InvalidName}!void {
    if (!isSafeName(name)) {
        std.debug.print("qpk: invalid package.name '{s}' ({s})\n", .{ name, PACKAGE_NAME_RULES });
        return error.InvalidName;
    }
}

/// Single owner for validating release asset filenames (`release.json`, `SHA256SUMS`,
/// `qpk publish`, and consumer `release_fetch`) (#1810).
pub fn isSafeReleaseAssetName(name: []const u8) bool {
    return isSafeName(name);
}

/// Single owner for validating published release version strings (`qpk publish` and
/// consumer `release_fetch`): forbids SemVer `+build` metadata and `>128`-char strings
/// so every published version can be named and consumed deterministically (#1810).
pub fn isSafeReleaseVersion(ver: []const u8) bool {
    return isSafeName(ver);
}

/// Single publish-time validator ensuring package version and derived source archive
/// filename satisfy the exact same grammar the release reader enforces (#1810).
pub fn validatePublishReleaseNames(
    a: Allocator,
    pkg_name: []const u8,
    canonical_ver: []const u8,
    supplied_source_archive: ?[]const u8,
) error{ InvalidVersion, InvalidAsset, OutOfMemory }!void {
    if (!isSafeReleaseVersion(canonical_ver)) {
        if (canonical_ver.len > MAX_SAFE_NAME_LEN) {
            std.debug.print(
                "qpk publish: release version '{s}' for '{s}' is too long ({d} bytes; max {d} bytes)\n",
                .{ canonical_ver, pkg_name, canonical_ver.len, MAX_SAFE_NAME_LEN },
            );
        } else if (std.mem.indexOfScalar(u8, canonical_ver, '+') != null) {
            std.debug.print(
                "qpk publish: release version '{s}' for '{s}' is not a safe release version (SemVer +build metadata is not allowed; {s})\n",
                .{ canonical_ver, pkg_name, PACKAGE_NAME_RULES },
            );
        } else {
            std.debug.print(
                "qpk publish: release version '{s}' for '{s}' is not a safe release version ({s})\n",
                .{ canonical_ver, pkg_name, PACKAGE_NAME_RULES },
            );
        }
        return error.InvalidVersion;
    }
    const src_name = try sourceArchiveNameAlloc(a, pkg_name, canonical_ver);
    defer a.free(src_name);
    if (!isSafeReleaseAssetName(src_name)) {
        if (src_name.len > MAX_SAFE_NAME_LEN) {
            std.debug.print(
                "qpk publish: source archive name '{s}' for '{s}' is too long ({d} bytes; max {d} bytes)\n",
                .{ src_name, pkg_name, src_name.len, MAX_SAFE_NAME_LEN },
            );
        } else {
            std.debug.print(
                "qpk publish: source archive name '{s}' for '{s}' is not a safe release asset name ({s})\n",
                .{ src_name, pkg_name, PACKAGE_NAME_RULES },
            );
        }
        return error.InvalidAsset;
    }
    if (supplied_source_archive) |supplied| {
        const got = std.fs.path.basename(supplied);
        if (!std.mem.eql(u8, got, src_name)) {
            std.debug.print("qpk publish: --source-archive '{s}' must be named '{s}', because qpk finds the releases of a package by that name\n", .{ got, src_name });
            return error.InvalidAsset;
        }
    }
}

/// The one name of the source archive in a release of `pkg_name`. A version range finds the tags of a
/// package with a `tag_prefix` by this name, so a release under another name cannot be found (#2023).
pub fn sourceArchiveNameAlloc(a: Allocator, pkg_name: []const u8, version: []const u8) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}-{s}-source.tar.gz", .{ pkg_name, version });
}

/// Validates safe lowercase endpoint identifiers (`default`, `metal`, `rdna4`, `rdna4-gfx1201`, `cuda`, `hip`, `cpu`):
/// non-empty, `<= 64` chars, lowercase ASCII `[a-z0-9_-]`, not starting with `-`.
/// Re-exported from `backend_catalog`, the single validator owner (#620 / #953).
pub const isSafeEndpointName = backend_catalog.isSafeEndpointName;

/// Validates safe C symbol identifiers (`[A-Za-z_][A-Za-z0-9_]*`).
/// Re-exported from `backend_catalog`, the single validator owner (#620 / #953).
pub const isSafeCIdent = backend_catalog.isSafeCIdent;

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
        if (seg.len == 0 or std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..") or isGitMetadataSegment(seg)) return false;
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
/// It is also the one rule for the files that a manifest or a lock names: `patches:`, `adapter:` and `shim:`.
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

/// Normalizes a relative `subdir` by stripping leading `./` prefixes and trailing `/`
/// suffixes, then validating the canonical form through the single owner `isSafeSubdir`.
/// Returns `null` if the result is empty or invalid (#1807).
pub fn normalizeRelativeSubdir(p: []const u8) ?[]const u8 {
    var s = p;
    while (std.mem.startsWith(u8, s, "./")) s = s[2..];
    while (s.len > 0 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
    if (!isSafeSubdir(s)) return null;
    return s;
}

fn decodeFilePath(a: Allocator, path: []const u8) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(a);
    var i: usize = 0;
    while (i < path.len) : (i += 1) {
        var c = path[i];
        if (c == '%') {
            if (i + 2 >= path.len or !std.ascii.isHex(path[i + 1]) or !std.ascii.isHex(path[i + 2])) return error.InvalidSpec;
            c = std.fmt.parseInt(u8, path[i + 1 .. i + 3], 16) catch return error.InvalidSpec;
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

pub fn localSpec(s: []const u8) ?[]const u8 {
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

pub const SharedLibFormat = backend_catalog.SharedLibFormat;
pub const SharedLibTarget = backend_catalog.SharedLibTarget;
pub const sharedLibTargetForOs = backend_catalog.sharedLibTargetForOs;
pub const LIB_EXT_PLACEHOLDER = backend_catalog.LIB_EXT_PLACEHOLDER;

/// Returns the dynamic library suffix for required target `os_name` via the single owner
/// `backend_catalog.sharedLibTargetForOs` (#787, #1315). Never falls back to the host OS;
/// empty or unknown OS names fail closed with `error.UnsupportedTargetOs`.
pub fn dynamicLibSuffixForOs(os_name: []const u8) error{UnsupportedTargetOs}![]const u8 {
    const info = backend_catalog.sharedLibTargetForOs(os_name) orelse return error.UnsupportedTargetOs;
    return info.suffix;
}

/// Expands the single `{ext}` suffix placeholder (`backend_catalog.LIB_EXT_PLACEHOLDER`)
/// in an entrypoint `library:` path using required target `os_name` (#787, #1315).
pub fn resolveLibraryPathAlloc(
    a: Allocator,
    raw: []const u8,
    os_name: []const u8,
) (Allocator.Error || error{UnsupportedTargetOs})![]u8 {
    const suffix = try dynamicLibSuffixForOs(os_name);
    return std.mem.replaceOwned(u8, a, raw, backend_catalog.LIB_EXT_PLACEHOLDER, suffix);
}

// ── Build Commands & Per-OS Build Specs (#1274) ──────────────────────────────

/// Text from a manifest, for the screen: print it with `{f}`. Everything except printable ASCII is
/// written as a visible escape, and a backslash is doubled, so two texts never look the same.
pub const ScreenText = struct {
    text: []const u8,

    pub fn format(self: ScreenText, w: *std.Io.Writer) std.Io.Writer.Error!void {
        for (self.text) |b| {
            switch (b) {
                '\r' => try w.writeAll("\\r"),
                '\n' => try w.writeAll("\\n"),
                '\t' => try w.writeAll("\\t"),
                0x08 => try w.writeAll("\\b"),
                '\\' => try w.writeAll("\\\\"),
                0x20...'\\' - 1, '\\' + 1...0x7e => try w.writeByte(b),
                else => try w.print("\\x{x:0>2}", .{b}),
            }
        }
    }
};

/// Borrowed view of a single resolved build command: either a direct argument vector
/// (`.exec`, preferred; executed without a shell) or a legacy `/bin/sh -c` scalar string.
pub const BuildCommandView = union(enum) {
    shell: []const u8,
    exec: []const []const u8,

    pub fn eql(a: BuildCommandView, b: BuildCommandView) bool {
        return switch (a) {
            .shell => |sa| switch (b) {
                .shell => |sb| std.mem.eql(u8, sa, sb),
                .exec => false,
            },
            .exec => |aa| switch (b) {
                .shell => false,
                .exec => |ab| blk: {
                    if (aa.len != ab.len) break :blk false;
                    for (aa, ab) |x, y| {
                        if (!std.mem.eql(u8, x, y)) break :blk false;
                    }
                    break :blk true;
                },
            },
        };
    }

    /// True when the command runs Zig: `zig`, or a path to a file named `zig`, before one of the Zig
    /// commands, anywhere in the text. A folder or an argument named `zig` does not count.
    pub fn usesZig(self: BuildCommandView) bool {
        return self.runsZig(null);
    }

    pub fn runsZigBuild(self: BuildCommandView) bool {
        return self.runsZig("build");
    }

    /// The one rule that finds Zig in a build command, for the version check and for `qpk publish`.
    fn runsZig(self: BuildCommandView, command: ?[]const u8) bool {
        var after_zig = false;
        switch (self) {
            .shell => |text| return scanForZig(text, command, &after_zig),
            .exec => |args| for (args) |arg| {
                if (scanForZig(arg, command, &after_zig)) return true;
            },
        }
        return false;
    }

    fn scanForZig(text: []const u8, command: ?[]const u8, after_zig: *bool) bool {
        const between = " \t\r'\"\\{}<>=";
        const ends_command = ";&|()`\n";
        var i: usize = 0;
        while (i < text.len) {
            const c = text[i];
            if (c == '\\' and i + 1 < text.len and text[i + 1] == '\n') {
                i += 2;
            } else if (std.mem.indexOfScalar(u8, between, c) != null) {
                i += 1;
            } else if (std.mem.indexOfScalar(u8, ends_command, c) != null) {
                after_zig.* = false;
                i += 1;
            } else {
                const end = std.mem.indexOfAnyPos(u8, text, i, between ++ ends_command) orelse text.len;
                const word = text[i..end];
                if (after_zig.*) {
                    if (command) |want| {
                        if (std.mem.eql(u8, word, want)) return true;
                    } else if (word[0] == '$') {
                        return true; // The command is in a variable.
                    } else for (ZIG_COMMANDS) |name| {
                        if (std.mem.eql(u8, word, name)) return true;
                    }
                }
                after_zig.* = std.mem.eql(u8, std.fs.path.basenamePosix(word), "zig");
                i = end;
            }
        }
        return false;
    }

    const ZIG_COMMANDS = [_][]const u8{
        "build", "build-exe", "build-lib", "build-obj", "test", "test-obj", "run",     "ast-check", "fmt", "reduce", "translate-c",
        "ar",    "cc",        "c++",       "dlltool",   "lib",  "ranlib",   "objcopy", "rc",        "env", "fetch",  "init",
        "libc",  "std",       "targets",   "version",   "zen",  "help",
    };

    /// Feeds the command into the single `command` slot of the build key (#1274).
    /// - `.shell`: hashed identically to legacy `hashField(h, cmd)` (zero permit churn).
    /// - `.exec`: domain-tagged `"argv\x00"` + length-framed args inside one length-prefixed
    ///   slot so `["a b"]`, `["a", "b"]`, and shell `"a b"` can never collide.
    pub fn hashApprovalSlot(self: BuildCommandView, h: *std.crypto.hash.sha2.Sha256) void {
        switch (self) {
            .shell => |cmd| hashField(h, cmd),
            .exec => |args| {
                const tag = "argv\x00";
                var total_len: u64 = tag.len + @sizeOf(u64);
                for (args) |arg| total_len += @sizeOf(u64) + arg.len;
                var total_le: [8]u8 = undefined;
                std.mem.writeInt(u64, &total_le, total_len, .little);
                h.update(&total_le);
                h.update(tag);
                var count_le: [8]u8 = undefined;
                std.mem.writeInt(u64, &count_le, @intCast(args.len), .little);
                h.update(&count_le);
                for (args) |arg| hashField(h, arg);
            },
        }
    }

    /// The one form of a command on the screen (#2041): print the view with `{f}`.
    pub fn format(self: BuildCommandView, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self) {
            .shell => |cmd| try w.print("{f}", .{ScreenText{ .text = cmd }}),
            .exec => |args| {
                try w.writeByte('[');
                for (args, 0..) |arg, i| {
                    if (i > 0) try w.writeAll(", ");
                    if (!qsyaml.needsQuoting(arg)) {
                        try w.print("{f}", .{ScreenText{ .text = arg }});
                        continue;
                    }
                    try w.writeByte('"');
                    for (arg) |*c| {
                        if (c.* == '"') try w.writeByte('\\');
                        try w.print("{f}", .{ScreenText{ .text = c[0..1] }});
                    }
                    try w.writeByte('"');
                }
                try w.writeByte(']');
            },
        }
    }
};

/// What a manifest text is for. The fingerprint text is part of every lock: it never changes, also
/// where the parser would refuse it. `generated` is for a manifest that qpk writes into a package. The
/// digest of the package covers it, so it never gets a key that it did not have, also where `file` does.
pub const TextUse = enum { file, generated, fingerprint };

/// Owned single build command: either a legacy shell string or an explicit argument vector.
pub const BuildCommand = union(enum) {
    shell: []u8,
    exec: [][]u8,

    pub fn view(self: *const BuildCommand) BuildCommandView {
        return switch (self.*) {
            .shell => |s| .{ .shell = s },
            .exec => |a| .{ .exec = a },
        };
    }

    pub fn deinit(self: *BuildCommand, a: Allocator) void {
        switch (self.*) {
            .shell => |s| a.free(s),
            .exec => |args| {
                for (args) |arg| a.free(arg);
                a.free(args);
            },
        }
    }

    pub fn clone(self: *const BuildCommand, a: Allocator) Allocator.Error!BuildCommand {
        return switch (self.*) {
            .shell => |s| .{ .shell = try a.dupe(u8, s) },
            .exec => |args| blk: {
                const out = try a.alloc([]u8, args.len);
                var n: usize = 0;
                errdefer {
                    for (out[0..n]) |item| a.free(item);
                    a.free(out);
                }
                for (args) |arg| {
                    out[n] = try a.dupe(u8, arg);
                    n += 1;
                }
                break :blk .{ .exec = out };
            },
        };
    }

    pub fn parseFromNode(a: Allocator, node: *const qsyaml.Node, key_name: []const u8) !BuildCommand {
        switch (node.*) {
            .scalar => {
                const s = node.asString(key_name, null) catch return error.InvalidManifest;
                if (s.len == 0) return error.InvalidManifest;
                return .{ .shell = try a.dupe(u8, s) };
            },
            .list => {
                const items = node.asList(key_name, null) catch return error.InvalidManifest;
                if (items.len == 0) return error.InvalidManifest;
                const out = try a.alloc([]u8, items.len);
                var n: usize = 0;
                errdefer {
                    for (out[0..n]) |item| a.free(item);
                    a.free(out);
                }
                for (items) |*item| {
                    const arg = item.asString(key_name, null) catch return error.InvalidManifest;
                    if (arg.len == 0) return error.InvalidManifest;
                    out[n] = try a.dupe(u8, arg);
                    n += 1;
                }
                return .{ .exec = out };
            },
            else => return error.InvalidManifest,
        }
    }

    pub fn writeYamlInline(self: *const BuildCommand, w: *std.Io.Writer, use: TextUse) !void {
        switch (self.*) {
            .shell => |s| try qsyaml.writeScalar(w, s),
            .exec => |args| {
                try w.writeByte('[');
                for (args, 0..) |arg, i| {
                    if (i > 0) try w.writeAll(", ");
                    switch (use) {
                        .file, .generated => try qsyaml.writeFlowScalar(w, arg),
                        .fingerprint => try qsyaml.writeScalar(w, arg),
                    }
                }
                try w.writeByte(']');
            },
        }
    }

    pub fn hashTagged(self: *const BuildCommand, h: *std.crypto.hash.sha2.Sha256, tag: []const u8) void {
        switch (self.*) {
            .shell => |s| hashTaggedBytes(h, tag, s),
            .exec => |args| {
                hashField(h, tag);
                hashField(h, "argv");
                var count_le: [8]u8 = undefined;
                std.mem.writeInt(u64, &count_le, @intCast(args.len), .little);
                h.update(&count_le);
                for (args) |arg| hashField(h, arg);
            },
        }
    }
};

/// Build specification accepted by `entrypoints.<ep>.build`, `dep.build`, and `scripts.build`:
/// either a direct `BuildCommand` or a per-OS map with keys `macos`, `linux`, `default`.
pub const BuildSpec = union(enum) {
    direct: BuildCommand,
    by_os: OsMap,

    pub const OsMap = struct {
        macos: ?BuildCommand = null,
        linux: ?BuildCommand = null,
        default: ?BuildCommand = null,
    };

    pub const OS_KEYS = [_][]const u8{ "macos", "linux", "default" };

    /// Whether `matches` holds for the command, or for the one of any system.
    pub fn any(self: *const BuildSpec, matches: *const fn (BuildCommandView) bool) bool {
        return switch (self.*) {
            .direct => |*c| matches(c.view()),
            .by_os => |*m| (if (m.macos) |*c| matches(c.view()) else false) or
                (if (m.linux) |*c| matches(c.view()) else false) or
                (if (m.default) |*c| matches(c.view()) else false),
        };
    }

    pub fn fromShellAlloc(a: Allocator, cmd: []const u8) Allocator.Error!BuildSpec {
        return .{ .direct = .{ .shell = try a.dupe(u8, cmd) } };
    }

    pub fn deinit(self: *BuildSpec, a: Allocator) void {
        switch (self.*) {
            .direct => |*c| c.deinit(a),
            .by_os => |*m| {
                if (m.macos) |*c| c.deinit(a);
                if (m.linux) |*c| c.deinit(a);
                if (m.default) |*c| c.deinit(a);
            },
        }
    }

    pub fn clone(self: *const BuildSpec, a: Allocator) Allocator.Error!BuildSpec {
        return switch (self.*) {
            .direct => |*c| .{ .direct = try c.clone(a) },
            .by_os => |*m| blk: {
                var out: OsMap = .{};
                errdefer {
                    if (out.macos) |*c| c.deinit(a);
                    if (out.linux) |*c| c.deinit(a);
                    if (out.default) |*c| c.deinit(a);
                }
                if (m.macos) |*c| out.macos = try c.clone(a);
                if (m.linux) |*c| out.linux = try c.clone(a);
                if (m.default) |*c| out.default = try c.clone(a);
                break :blk .{ .by_os = out };
            },
        };
    }

    pub fn parseFromNode(a: Allocator, node: *const qsyaml.Node, key_name: []const u8) !BuildSpec {
        switch (node.*) {
            .scalar, .list => return .{ .direct = try BuildCommand.parseFromNode(a, node, key_name) },
            .map => |*m| {
                m.expectOnly(&OS_KEYS, null) catch return error.InvalidManifest;
                if (m.count() == 0) return error.InvalidManifest;
                var out: OsMap = .{};
                errdefer {
                    if (out.macos) |*c| c.deinit(a);
                    if (out.linux) |*c| c.deinit(a);
                    if (out.default) |*c| c.deinit(a);
                }
                if (m.get("macos")) |n| out.macos = try BuildCommand.parseFromNode(a, n, "macos");
                if (m.get("linux")) |n| out.linux = try BuildCommand.parseFromNode(a, n, "linux");
                if (m.get("default")) |n| out.default = try BuildCommand.parseFromNode(a, n, "default");
                return .{ .by_os = out };
            },
            else => return error.InvalidManifest,
        }
    }

    pub fn resolveForOs(self: *const BuildSpec, os_name: []const u8) ?BuildCommandView {
        return switch (self.*) {
            .direct => |*c| c.view(),
            .by_os => |*m| blk: {
                if (std.mem.eql(u8, os_name, "macos")) {
                    if (m.macos) |*c| break :blk c.view();
                } else if (std.mem.eql(u8, os_name, "linux")) {
                    if (m.linux) |*c| break :blk c.view();
                }
                if (m.default) |*c| break :blk c.view();
                break :blk null;
            },
        };
    }

    pub fn legacyShell(self: *const BuildSpec) ?[]const u8 {
        return switch (self.*) {
            .direct => |c| switch (c) {
                .shell => |s| s,
                .exec => null,
            },
            .by_os => null,
        };
    }

    pub fn writeYamlField(self: *const BuildSpec, w: *std.Io.Writer, indent: []const u8, key: []const u8, use: TextUse) !void {
        switch (self.*) {
            .direct => |*c| {
                try w.writeAll(indent);
                try qsyaml.writeScalar(w, key);
                try w.writeAll(": ");
                try c.writeYamlInline(w, use);
                try w.writeByte('\n');
            },
            .by_os => |*m| {
                try w.writeAll(indent);
                try qsyaml.writeScalar(w, key);
                try w.writeAll(":\n");
                if (m.default) |*c| {
                    try w.print("{s}  default: ", .{indent});
                    try c.writeYamlInline(w, use);
                    try w.writeByte('\n');
                }
                if (m.linux) |*c| {
                    try w.print("{s}  linux: ", .{indent});
                    try c.writeYamlInline(w, use);
                    try w.writeByte('\n');
                }
                if (m.macos) |*c| {
                    try w.print("{s}  macos: ", .{indent});
                    try c.writeYamlInline(w, use);
                    try w.writeByte('\n');
                }
            },
        }
    }

    /// For the screen, with `{f}` right after `build:`: the command, or one line for each system.
    pub fn format(self: *const BuildSpec, w: *std.Io.Writer) std.Io.Writer.Error!void {
        switch (self.*) {
            .direct => |*c| try w.print(" {f}", .{c.view()}),
            .by_os => |*m| {
                if (m.default) |*c| try w.print("\n    default: {f}", .{c.view()});
                if (m.linux) |*c| try w.print("\n    linux: {f}", .{c.view()});
                if (m.macos) |*c| try w.print("\n    macos: {f}", .{c.view()});
            },
        }
    }

    pub fn hashTagged(self: *const BuildSpec, h: *std.crypto.hash.sha2.Sha256, tag: []const u8) void {
        switch (self.*) {
            .direct => |*c| c.hashTagged(h, tag),
            .by_os => |*m| {
                hashField(h, tag);
                hashField(h, "by_os");
                if (m.default) |*c| c.hashTagged(h, "default");
                if (m.linux) |*c| c.hashTagged(h, "linux");
                if (m.macos) |*c| c.hashTagged(h, "macos");
                hashField(h, "end");
            },
        }
    }
};

pub const BuildContext = enum {
    install,
    local,
};

pub const BuildResolveInput = struct {
    mode: BuildContext,
    dep: ?*const DepSpec = null,
    pkg: ?*const Manifest = null,
    endpoint: []const u8,
    target_os: []const u8,
    has_build_zig: bool = false,
    /// `.install`: whether qpk links the commands (`bin:`) of the package. It does so only for a package that
    /// the user installed by name for the user (`-g`), and only then runs a build that just makes them (#2448).
    links_commands: bool = false,
};

pub const IMPLICIT_ZIG_BUILD_ARGV = [_][]const u8{ "zig", "build" };

// ── Per-Endpoint Module Entrypoints ──────────────────────────────────────────

pub const EntrypointSpec = struct {
    library: []u8,
    symbol: ?[]u8 = null,
    shutdown_symbol: ?[]u8 = null,
    build: ?BuildSpec = null,
    /// `target` and `arch` are the person's own notes: qpk only keeps them.
    target: ?[]u8 = null,
    arch: ?[]u8 = null,

    pub fn deinit(self: *EntrypointSpec, a: Allocator) void {
        a.free(self.library);
        if (self.symbol) |s| a.free(s);
        if (self.shutdown_symbol) |s| a.free(s);
        if (self.build) |*b| b.deinit(a);
        if (self.target) |s| a.free(s);
        if (self.arch) |s| a.free(s);
    }

    pub fn clone(self: *const EntrypointSpec, a: Allocator) Allocator.Error!EntrypointSpec {
        var out: EntrypointSpec = .{ .library = try a.dupe(u8, self.library) };
        errdefer out.deinit(a);
        if (self.symbol) |s| out.symbol = try a.dupe(u8, s);
        if (self.shutdown_symbol) |s| out.shutdown_symbol = try a.dupe(u8, s);
        if (self.build) |*b| out.build = try b.clone(a);
        if (self.target) |s| out.target = try a.dupe(u8, s);
        if (self.arch) |s| out.arch = try a.dupe(u8, s);
        return out;
    }

    /// Clones the entrypoint and expands `{ext}` in `library` for required target `os_name`.
    pub fn cloneResolved(
        self: *const EntrypointSpec,
        a: Allocator,
        os_name: []const u8,
    ) (Allocator.Error || error{UnsupportedTargetOs})!EntrypointSpec {
        const library = try resolveLibraryPathAlloc(a, self.library, os_name);
        errdefer a.free(library);
        var out = try self.clone(a);
        a.free(out.library);
        out.library = library;
        return out;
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

pub fn resolveSpecificEntrypointPtrFromMap(map: *const EntrypointMap, endpoint: []const u8) ?*const EntrypointSpec {
    var cur = endpoint;
    while (cur.len > 0) {
        if (map.getPtr(cur)) |spec| return spec;
        if (std.mem.lastIndexOfScalar(u8, cur, '-')) |dash| {
            cur = cur[0..dash];
        } else {
            break;
        }
    }
    return null;
}

/// Resolves only an endpoint-specific match by iteratively stripping the last `'-'` segment
/// (e.g. `"a-b-c"` -> `"a-b"` -> `"a"`), excluding `"default"` unless `endpoint` is literally `"default"`.
pub fn resolveSpecificEntrypointFromMap(map: *const EntrypointMap, endpoint: []const u8) ?EntrypointSpec {
    return if (resolveSpecificEntrypointPtrFromMap(map, endpoint)) |p| p.* else null;
}

pub const ResolvedDepEntrypointPtr = struct {
    spec: *const EntrypointSpec,
    source: ResolvedDepEntrypoint.Source,
};

pub fn resolveDepEntrypointPtrWithSource(
    dep_opt: ?*const DepSpec,
    pkg_opt: ?*const Manifest,
    endpoint: []const u8,
) ?ResolvedDepEntrypointPtr {
    if (dep_opt) |dep| {
        if (resolveSpecificEntrypointPtrFromMap(&dep.entrypoints, endpoint)) |spec| {
            return .{ .spec = spec, .source = .consumer_specific };
        }
    }
    if (pkg_opt) |pkg| {
        if (resolveSpecificEntrypointPtrFromMap(&pkg.entrypoints, endpoint)) |spec| {
            return .{ .spec = spec, .source = .package_specific };
        }
    }
    if (dep_opt) |dep| {
        if (dep.entrypoints.getPtr("default")) |spec| {
            return .{ .spec = spec, .source = .consumer_default };
        }
    }
    if (pkg_opt) |pkg| {
        if (pkg.entrypoints.getPtr("default")) |spec| {
            return .{ .spec = spec, .source = .package_default };
        }
    }
    return null;
}

/// Single owner for build-command resolution across `qpk install` and `qpk build` / `qpk run build` (#1274):
/// - `.install`: preserves canonical `#786` consumer/package entrypoint precedence, resolving
///   each `BuildSpec` for `target_os`. Without an entrypoint and a `build:` of the consumer, a package
///   that brings commands (`bin:`) is built with its `scripts.build` (#2380), if qpk links them
///   (`links_commands`). It never runs another script, the `scripts.build` of a package without commands,
///   or an implicit `build.zig`.
///   A dependency with `source_only` wants the files as they are, so only its own `build:` counts.
/// - `.local`: `entrypoints.<ep>.build` -> `entrypoints.default.build` -> `scripts.build` ->
///   implicit `["zig", "build"]` when `has_build_zig` is true.
pub fn resolveBuildCommand(input: BuildResolveInput) ?BuildCommandView {
    switch (input.mode) {
        .install => {
            const dep_cmd: ?BuildCommandView = if (input.dep) |dep|
                if (dep.build_cmd) |*bc| bc.resolveForOs(input.target_os) else null
            else
                null;
            const only_source = if (input.dep) |dep| dep.source_only else false;
            const pkg_opt = if (only_source) null else input.pkg;
            const resolved = resolveDepEntrypointPtrWithSource(input.dep, pkg_opt, input.endpoint) orelse {
                if (dep_cmd != null) return dep_cmd;
                const pkg = pkg_opt orelse return null;
                if (!input.links_commands or pkg.bin.count() == 0 or pkg.entrypoints.count() > 0) return null;
                return if (pkg.build_script) |*bs| bs.resolveForOs(input.target_os) else null;
            };
            const ep_cmd: ?BuildCommandView = if (resolved.spec.build) |*b| b.resolveForOs(input.target_os) else null;
            return switch (resolved.source) {
                .consumer_specific, .package_specific, .consumer_default => ep_cmd orelse dep_cmd,
                .package_default => dep_cmd orelse ep_cmd,
            };
        },
        .local => {
            if (input.pkg) |pkg| {
                if (resolveSpecificEntrypointPtrFromMap(&pkg.entrypoints, input.endpoint)) |spec| {
                    if (spec.build) |*b| {
                        if (b.resolveForOs(input.target_os)) |cmd| return cmd;
                    }
                }
                if (pkg.entrypoints.getPtr("default")) |spec| {
                    if (spec.build) |*b| {
                        if (b.resolveForOs(input.target_os)) |cmd| return cmd;
                    }
                }
                if (pkg.build_script) |*bs| {
                    if (bs.resolveForOs(input.target_os)) |cmd| return cmd;
                }
            }
            if (input.has_build_zig) return .{ .exec = &IMPLICIT_ZIG_BUILD_ARGV };
            return null;
        },
    }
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
        const build_d: ?BuildSpec = if (ep_tbl.get("build")) |bnode|
            BuildSpec.parseFromNode(a, bnode, "build") catch return error.InvalidEntrypoint
        else
            null;
        errdefer if (build_d) |*b| {
            var tmp_b = b.*;
            tmp_b.deinit(a);
        };
        const target_opt = ep_tbl.getOptionalString("target", null) catch return error.InvalidEntrypoint;
        const arch_opt = ep_tbl.getOptionalString("arch", null) catch return error.InvalidEntrypoint;

        const ep_key = try a.dupe(u8, ep_name);
        errdefer a.free(ep_key);
        const lib_d = try a.dupe(u8, lib_raw);
        errdefer a.free(lib_d);
        const sym_d = if (sym_opt) |s| try a.dupe(u8, s) else null;
        errdefer if (sym_d) |s| a.free(s);
        const shut_d = if (shut_opt) |sh| try a.dupe(u8, sh) else null;
        errdefer if (shut_d) |s| a.free(s);
        const target_d = if (target_opt) |s| try a.dupe(u8, s) else null;
        errdefer if (target_d) |s| a.free(s);
        const arch_d = if (arch_opt) |s| try a.dupe(u8, s) else null;
        errdefer if (arch_d) |s| a.free(s);

        try dst.put(a, ep_key, .{
            .library = lib_d,
            .symbol = sym_d,
            .shutdown_symbol = shut_d,
            .build = build_d,
            .target = target_d,
            .arch = arch_d,
        });
    }
}

pub fn writeSortedEntrypoints(
    w: *std.Io.Writer,
    allocator: Allocator,
    map: *const EntrypointMap,
    base_indent: []const u8,
    use: TextUse,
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
        if (spec.build) |*bc| {
            const sub_indent = try std.fmt.allocPrint(allocator, "{s}    ", .{base_indent});
            defer allocator.free(sub_indent);
            try bc.writeYamlField(w, sub_indent, "build", use);
        }
        if (use != .file) continue;
        for ([_]struct { []const u8, ?[]const u8 }{ .{ "target", spec.target }, .{ "arch", spec.arch } }) |note| {
            const value = note[1] orelse continue;
            try w.print("{s}    {s}: ", .{ base_indent, note[0] });
            try qsyaml.writeScalar(w, value);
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

pub fn writeConstStringListSorted(w: *std.Io.Writer, allocator: Allocator, items: []const []const u8, indent: []const u8) !void {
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
        try w.writeAll("  - ");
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
                if (!isSafeSubdir(p_str)) return error.InvalidPatch;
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
                if (!isSafeSubdir(p_str)) return error.InvalidPatch;
                const rep_opt = pmap.getOptionalString("replace", null) catch return error.InvalidPatch;
                if (rep_opt) |rs| {
                    if (!isSafeSubdir(rs)) return error.InvalidPatch;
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

pub const PinnedFile = struct {
    /// Relative destination path inside the installed HF weight directory (e.g. `tokenizer.json`).
    dest: []u8,
    /// Required lowercase 64-hex SHA-256 digest of the file's exact raw bytes.
    sha256: [64]u8,
    /// Optional external Hugging Face repository (`org/model`) when overlaid from another pinned HF pack.
    /// Null means the file comes from this dependency's own HF repo & commit.
    source_repo: ?[]u8 = null,
    /// Required full commit SHA when `source_repo != null`.
    source_rev: ?[]u8 = null,
    /// Optional relative path inside `source_repo` when different from `dest` (defaults to `dest`).
    source_path: ?[]u8 = null,

    pub fn deinit(self: *PinnedFile, a: Allocator) void {
        a.free(self.dest);
        if (self.source_repo) |s| a.free(s);
        if (self.source_rev) |s| a.free(s);
        if (self.source_path) |s| a.free(s);
    }

    pub fn clone(self: *const PinnedFile, a: Allocator) Allocator.Error!PinnedFile {
        var out: PinnedFile = .{
            .dest = try a.dupe(u8, self.dest),
            .sha256 = self.sha256,
        };
        errdefer out.deinit(a);
        if (self.source_repo) |s| out.source_repo = try a.dupe(u8, s);
        if (self.source_rev) |s| out.source_rev = try a.dupe(u8, s);
        if (self.source_path) |s| out.source_path = try a.dupe(u8, s);
        return out;
    }
};

/// A file that a package names for one of its dependencies, with the content that it has in the
/// tree of that package. `dep_manifest.bindToPackage` makes them.
pub const LocalFile = struct {
    path: []u8,
    bytes: []u8,
    sha256: [64]u8,

    pub fn init(a: Allocator, path: []const u8, bytes: []const u8) Allocator.Error!LocalFile {
        const own_path = try a.dupe(u8, path);
        errdefer a.free(own_path);
        return .{ .path = own_path, .bytes = try a.dupe(u8, bytes), .sha256 = fsopen.sha256BytesHex(bytes) };
    }

    pub fn deinit(self: *LocalFile, a: Allocator) void {
        a.free(self.path);
        a.free(self.bytes);
    }
};

pub const UnusableFile = struct {
    path: []u8,
    why: anyerror,

    /// Not a literal with a `try` in it: an optional field that gets one can be non-null after the `try` fails,
    /// and `deinit` then frees a path that was never written.
    pub fn init(a: Allocator, path: []const u8, why: anyerror) Allocator.Error!UnusableFile {
        return .{ .path = try a.dupe(u8, path), .why = why };
    }

    fn deinit(self: *UnusableFile, a: Allocator) void {
        a.free(self.path);
    }
};

const BACKEND_BUILD_HEAD = "zig build ";
const BACKEND_BUILD_TAIL = " -Doptimize=ReleaseFast";

test "DepSpec.hasDefaultBackendBuild" {
    const gpa = std.testing.allocator;
    var dep = try parseShorthandSpec(gpa, "backend:metal", null, null);
    defer dep.deinit(gpa);
    try std.testing.expect(dep.hasDefaultBackendBuild());
    dep.build_cmd.?.deinit(gpa);
    dep.build_cmd = try .fromShellAlloc(gpa, "zig build quickmetal");
    try std.testing.expect(!dep.hasDefaultBackendBuild());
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
    build_cmd: ?BuildSpec = null,
    archive_limits: ?DepLimits = null,
    optional: bool = false,
    /// Build-time dependency needed only when building the declaring package from source (#1784).
    /// Skipped (not fetched, built, or locked) when the parent package is satisfied by a ready-built archive.
    source_only: bool = false,
    /// Set by `dep_manifest.bindToPackage`: `path` and the local folders of the adapter are ones that
    /// the declaring package may name, relative to the project. The installer refuses others.
    path_anchored: bool = false,
    /// The patches and the adapter shim, as the declaring package has them. Empty for a dependency
    /// of the project itself, whose files are read from the project.
    local_files: std.ArrayListUnmanaged(LocalFile) = .empty,
    /// Only in a manifest that qpk generates for a closure: the folder of the closure where the
    /// patches and the adapter shim of this dependency are. It is not part of the identity, because
    /// a machine with the ready-built package reads the package's own manifest, without it.
    files_from: ?[]u8 = null,
    /// Set by `dep_manifest.bindToPackage`: a file that the package names and has, but that qpk
    /// cannot use. It is an error only if this dependency is installed.
    unusable_file: ?UnusableFile = null,
    /// For display.
    size: ?[]u8 = null,
    /// The number, if the entry has one: `size` is rounded then.
    size_bytes: ?u64 = null,
    citation: ?[]u8 = null,
    bibtex: ?[]u8 = null,
    endpoints: std.ArrayListUnmanaged([]u8) = .empty,
    adapter_recipe: ?[]u8 = null,
    adapter_overlay: ?adapter.AdapterOverlay = null,
    patches: std.ArrayListUnmanaged(PatchRef) = .empty,
    files: std.ArrayListUnmanaged([]u8) = .empty,
    pinned_files: std.ArrayListUnmanaged(PinnedFile) = .empty,
    entrypoints: EntrypointMap = .empty,
    /// `<type> <base64>` of each key that may sign the release of this dependency. Empty: nothing is asked.
    publisher_keys: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *DepSpec, a: Allocator) void {
        a.free(self.name);
        if (self.repo) |s| a.free(s);
        if (self.url) |s| a.free(s);
        if (self.path) |s| a.free(s);
        if (self.subdir) |s| a.free(s);
        if (self.version) |s| a.free(s);
        if (self.rev) |s| a.free(s);
        if (self.sha256) |s| a.free(s);
        if (self.build_cmd) |*b| b.deinit(a);
        if (self.size) |s| a.free(s);
        if (self.citation) |s| a.free(s);
        if (self.bibtex) |s| a.free(s);
        for (self.endpoints.items) |ep| a.free(ep);
        self.endpoints.deinit(a);
        if (self.adapter_recipe) |r| a.free(r);
        if (self.adapter_overlay) |*ov| ov.deinit(a);
        for (self.patches.items) |*p| p.deinit(a);
        self.patches.deinit(a);
        for (self.files.items) |f| a.free(f);
        self.files.deinit(a);
        for (self.pinned_files.items) |*pf| pf.deinit(a);
        self.pinned_files.deinit(a);
        for (self.local_files.items) |*file| file.deinit(a);
        self.local_files.deinit(a);
        if (self.files_from) |s| a.free(s);
        if (self.unusable_file) |*file| file.deinit(a);
        deinitEntrypointMap(&self.entrypoints, a);
        for (self.publisher_keys.items) |key| a.free(key);
        self.publisher_keys.deinit(a);
    }

    pub fn clone(self: *const DepSpec, a: Allocator) Allocator.Error!DepSpec {
        var out: DepSpec = .{
            .name = try a.dupe(u8, self.name),
            .kind = self.kind,
            .source = self.source,
            .ref_from_default = self.ref_from_default,
            .archive_limits = self.archive_limits,
            .optional = self.optional,
            .source_only = self.source_only,
            .path_anchored = self.path_anchored,
            .size_bytes = self.size_bytes,
        };
        errdefer out.deinit(a);
        if (self.size) |s| out.size = try a.dupe(u8, s);
        if (self.citation) |s| out.citation = try a.dupe(u8, s);
        if (self.bibtex) |s| out.bibtex = try a.dupe(u8, s);
        if (self.repo) |s| out.repo = try a.dupe(u8, s);
        if (self.url) |s| out.url = try a.dupe(u8, s);
        if (self.path) |s| out.path = try a.dupe(u8, s);
        if (self.subdir) |s| out.subdir = try a.dupe(u8, s);
        if (self.version) |s| out.version = try a.dupe(u8, s);
        if (self.rev) |s| out.rev = try a.dupe(u8, s);
        if (self.sha256) |s| out.sha256 = try a.dupe(u8, s);
        if (self.build_cmd) |*b| out.build_cmd = try b.clone(a);
        for (self.endpoints.items) |ep| {
            const d = try a.dupe(u8, ep);
            errdefer a.free(d);
            try out.endpoints.append(a, d);
        }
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
        for (self.pinned_files.items) |*pf| {
            var pfc = try pf.clone(a);
            errdefer pfc.deinit(a);
            try out.pinned_files.append(a, pfc);
        }
        for (self.local_files.items) |*file| {
            var own = try LocalFile.init(a, file.path, file.bytes);
            errdefer own.deinit(a);
            try out.local_files.append(a, own);
        }
        if (self.files_from) |s| out.files_from = try a.dupe(u8, s);
        if (self.unusable_file) |file| out.unusable_file = try .init(a, file.path, file.why);
        var ep_it = self.entrypoints.iterator();
        while (ep_it.next()) |kv| {
            const k = try a.dupe(u8, kv.key_ptr.*);
            errdefer a.free(k);
            var v = try kv.value_ptr.clone(a);
            errdefer v.deinit(a);
            try out.entrypoints.put(a, k, v);
        }
        for (self.publisher_keys.items) |key| {
            const d = try a.dupe(u8, key);
            errdefer a.free(d);
            try out.publisher_keys.append(a, d);
        }
        return out;
    }

    /// Whether a version chooses this package from the releases of a GitHub repository.
    pub fn takesRelease(self: *const DepSpec) bool {
        if (self.version == null) return false;
        return switch (self.source) {
            .github => true,
            .git => if (self.url) |u| manifest_schema.extractGithubSlug(u) != null else false,
            else => false,
        };
    }

    pub fn resolveEntrypoint(self: *const DepSpec, endpoint: []const u8) ?EntrypointSpec {
        return resolveEntrypointFromMap(&self.entrypoints, endpoint);
    }

    /// Whether the build is the one that the short form `backend:<name>` fills in.
    pub fn hasDefaultBackendBuild(self: *const DepSpec) bool {
        if (self.kind != .backend) return false;
        const command = (self.build_cmd orelse return false).legacyShell() orelse return false;
        for (backend_catalog.ENTRIES) |entry| {
            if (command.len == BACKEND_BUILD_HEAD.len + entry.lib_name.len + BACKEND_BUILD_TAIL.len and
                std.mem.startsWith(u8, command, BACKEND_BUILD_HEAD) and
                std.mem.startsWith(u8, command[BACKEND_BUILD_HEAD.len..], entry.lib_name) and
                std.mem.endsWith(u8, command, BACKEND_BUILD_TAIL)) return true;
        }
        return false;
    }

    /// Whether the declaration names a patch, an adapter file or a shim.
    pub fn namesLocalFiles(self: *const DepSpec) bool {
        if (self.patches.items.len > 0) return true;
        return switch (self.effectiveAdapter()) {
            .none => false,
            .overlay => |ov| ov.shim != null,
            .recipe_path => true,
        };
    }

    pub fn findLocalFile(self: *const DepSpec, path: []const u8) ?*const LocalFile {
        for (self.local_files.items) |*file| if (std.mem.eql(u8, file.path, path)) return file;
        return null;
    }

    /// The first file that the declaring package names for this dependency but does not have, or
    /// null. Only for a dependency that went through `dep_manifest.bindToPackage`.
    pub fn missingLocalFile(self: *const DepSpec) ?[]const u8 {
        for (self.patches.items) |*p| if (self.findLocalFile(p.path) == null) return p.path;
        switch (self.effectiveAdapter()) {
            .none => return null,
            .overlay => |ov| {
                const shim = ov.shim orelse return null;
                return if (self.findLocalFile(shim) == null) shim else null;
            },
            // `bindToPackage` puts the content of an adapter file that exists in `adapter_overlay`.
            .recipe_path => |path| return path,
        }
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

    /// Whether some endpoint installs both dependencies.
    fn sharesEndpoint(self: *const DepSpec, other: *const DepSpec) bool {
        if (self.endpoints.items.len == 0 or other.endpoints.items.len == 0) return true;
        for (self.endpoints.items) |ep| if (std.mem.eql(u8, ep, "default") or other.matchesEndpoint(ep)) return true;
        for (other.endpoints.items) |ep| if (std.mem.eql(u8, ep, "default") or self.matchesEndpoint(ep)) return true;
        return false;
    }

    /// Whether every endpoint that installs `other` installs this dependency too.
    pub fn coversEndpoints(self: *const DepSpec, other: *const DepSpec) bool {
        if (other.endpoints.items.len == 0) return self.matchesEndpoint("default");
        for (other.endpoints.items) |ep| if (!self.matchesEndpoint(ep)) return false;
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

    /// Formats a human-readable source URI for display in pickers and diagnostics
    /// (e.g. `hf://org/model@rev`, `github:owner/repo//sub@v1`, `path:../weights`).
    pub fn formatSourceDisplayAlloc(self: *const DepSpec, a: Allocator) Allocator.Error![]u8 {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        errdefer buf.deinit(a);
        switch (self.source) {
            .hf => {
                try buf.appendSlice(a, "hf://");
                try buf.appendSlice(a, self.repo orelse self.url orelse self.name);
            },
            .github => {
                try buf.appendSlice(a, "github:");
                try buf.appendSlice(a, self.repo orelse self.url orelse self.name);
            },
            .git => {
                try buf.appendSlice(a, "git:");
                try buf.appendSlice(a, self.url orelse self.repo orelse self.name);
            },
            .url => {
                try buf.appendSlice(a, self.url orelse self.name);
            },
            .path => {
                try buf.appendSlice(a, "path:");
                try buf.appendSlice(a, self.path orelse self.name);
            },
        }
        if (self.subdir) |sd| {
            try buf.appendSlice(a, "//");
            try buf.appendSlice(a, sd);
        }
        if (self.version) |ver| {
            try buf.append(a, '@');
            try buf.appendSlice(a, ver);
        } else if (self.rev) |rv| {
            if (!self.ref_from_default) {
                try buf.append(a, '@');
                try buf.appendSlice(a, rv);
            }
        }
        return buf.toOwnedSlice(a);
    }
};

pub const DepField = std.meta.FieldEnum(DepSpec);

/// What a field of an entry is for. It decides what happens to it when a command changes the entry.
pub const DepGroup = enum {
    /// Where the entry stands in the file: its name and its section.
    place,
    /// Which package it is.
    identity,
    /// Which version of it.
    version,
    /// Belongs to one version of the package.
    checksum,
    build,
    /// Which files to download. A checksum in it belongs to one version, if the file is the package's own.
    files,
    /// The project's choice for this package, whatever its version is.
    setting,
    /// Set by qpk, never by the entry of a project's file.
    derived,
};

/// How the lock sees a field. The project text is what `Manifest.serializeForFingerprint` writes, the
/// identity is `baseIdentityDigest`. A test changes each field alone and compares both with this.
/// Another value for a field that exists makes locks that people have invalid.
pub const DepLock = enum {
    /// In the identity and in the project text.
    identity,
    /// In the identity only: the content of files that a package names.
    bound_files,
    /// In the project text and in the edge of the lock, which say which version is asked for.
    selector,
    /// In the project text only: it is not part of the entry's identity, but it can decide whether the
    /// entry is installed.
    project,
    /// In neither; the table says why. The text of the project's file can still have it.
    none,
};

/// Every field of `DepSpec`, with the keys of the entry that hold it; the first is the one qpk writes.
/// A field that is missing here does not compile.
pub const DEP_FIELDS: std.enums.EnumArray(DepField, struct { group: DepGroup, lock: DepLock, keys: []const []const u8 = &.{} }) = .init(.{
    .name = .{ .group = .place, .lock = .identity },
    .kind = .{ .group = .place, .lock = .identity, .keys = &.{"kind"} },
    .source = .{ .group = .identity, .lock = .identity, .keys = &.{"source"} },
    .repo = .{ .group = .identity, .lock = .identity, .keys = &.{"repo"} },
    .url = .{ .group = .identity, .lock = .identity, .keys = &.{"url"} },
    .path = .{ .group = .identity, .lock = .identity, .keys = &.{"path"} },
    .subdir = .{ .group = .identity, .lock = .identity, .keys = &.{"subdir"} },
    .version = .{ .group = .version, .lock = .selector, .keys = &.{ "version", "tag", "rev" } },
    .rev = .{ .group = .version, .lock = .selector, .keys = &.{ "rev", "version", "tag" } },
    // qpk filled the commit in. The lock has that commit.
    .ref_from_default = .{ .group = .derived, .lock = .none },
    .sha256 = .{ .group = .checksum, .lock = .identity, .keys = &.{"sha256"} },
    .build_cmd = .{ .group = .build, .lock = .identity, .keys = &.{"build"} },
    .archive_limits = .{ .group = .setting, .lock = .identity, .keys = &.{"limits"} },
    .optional = .{ .group = .setting, .lock = .project, .keys = &.{"optional"} },
    .source_only = .{ .group = .setting, .lock = .project, .keys = &.{"source_only"} },
    // Says who may name the folder. The folder itself is `path`.
    .path_anchored = .{ .group = .derived, .lock = .none },
    .local_files = .{ .group = .derived, .lock = .bound_files },
    .files_from = .{ .group = .derived, .lock = .project, .keys = &.{"files_from"} },
    // Only for the message of an install that stops.
    .unusable_file = .{ .group = .derived, .lock = .none },
    .size = .{ .group = .setting, .lock = .project, .keys = &.{"size"} },
    // The project text has the rounded `size`.
    .size_bytes = .{ .group = .setting, .lock = .none, .keys = &.{"size"} },
    // Text for people, which came after the first locks.
    .citation = .{ .group = .setting, .lock = .none, .keys = &.{"citation"} },
    .bibtex = .{ .group = .setting, .lock = .none, .keys = &.{"bibtex"} },
    .endpoints = .{ .group = .setting, .lock = .project, .keys = &.{"endpoints"} },
    .adapter_recipe = .{ .group = .setting, .lock = .identity, .keys = &.{"adapter"} },
    .adapter_overlay = .{ .group = .setting, .lock = .identity, .keys = &.{"adapter"} },
    .patches = .{ .group = .setting, .lock = .identity, .keys = &.{"patches"} },
    .files = .{ .group = .files, .lock = .identity, .keys = &.{"files"} },
    .pinned_files = .{ .group = .files, .lock = .identity, .keys = &.{"files"} },
    // Without `target:` and `arch:` of an entrypoint, which are the person's own notes.
    .entrypoints = .{ .group = .setting, .lock = .identity, .keys = &.{ "entrypoints", "endpoint_overrides" } },
    // It says who may sign the files, not which files they are: two parents that name different keys share
    // one package, and its release must satisfy both.
    .publisher_keys = .{ .group = .setting, .lock = .project, .keys = &.{"publisher_key"} },
});

test "DEP_FIELDS and the parser know the same keys" {
    var used: [GENERATED_DEP_KEYS.len]bool = @splat(false);
    for (DEP_FIELDS.values) |field| {
        for (field.keys) |key| {
            errdefer std.debug.print("key '{s}'\n", .{key});
            for (GENERATED_DEP_KEYS, 0..) |known, i| {
                if (!std.mem.eql(u8, known, key)) continue;
                used[i] = true;
                break;
            } else return error.TestUnexpectedResult;
        }
    }
    for (GENERATED_DEP_KEYS, used) |key, is_used| {
        errdefer std.debug.print("key '{s}'\n", .{key});
        // The parser knows `target` only to refuse it with a reason.
        try std.testing.expectEqual(!std.mem.eql(u8, key, "target"), is_used);
    }
}

/// Formats a byte count into a human-readable IEC size string (e.g. `24 GiB`, `1.5 GiB`, `512 MiB`, `64 B`).
pub fn formatHumanSizeAlloc(a: Allocator, bytes: u64) Allocator.Error![]u8 {
    const units = [_]struct { scale: u64, label: []const u8 }{
        .{ .scale = 1024 * 1024 * 1024 * 1024, .label = "TiB" },
        .{ .scale = 1024 * 1024 * 1024, .label = "GiB" },
        .{ .scale = 1024 * 1024, .label = "MiB" },
        .{ .scale = 1024, .label = "KiB" },
    };
    for (units) |u| {
        if (bytes >= u.scale) {
            if (bytes % u.scale == 0) {
                return std.fmt.allocPrint(a, "{d} {s}", .{ bytes / u.scale, u.label });
            }
            const tenths: u128 = (@as(u128, bytes) * 10 + @as(u128, u.scale) / 2) / @as(u128, u.scale);
            const whole: u64 = @intCast(tenths / 10);
            const frac: u64 = @intCast(tenths % 10);
            if (frac == 0) {
                return std.fmt.allocPrint(a, "{d} {s}", .{ whole, u.label });
            }
            return std.fmt.allocPrint(a, "{d}.{d} {s}", .{ whole, frac, u.label });
        }
    }
    return std.fmt.allocPrint(a, "{d} B", .{bytes});
}

fn parseAsciiU64(digits: []const u8) ?u64 {
    if (digits.len == 0) return null;
    var acc: u128 = 0;
    for (digits) |c| {
        if (!std.ascii.isDigit(c)) return null;
        acc = acc * 10 + (c - '0');
        if (acc > std.math.maxInt(u64)) return null;
    }
    return @intCast(acc);
}

/// Parses a human-readable size display (such as `"24 GiB"`, `"36.8 GB"`, `"512 MiB"`, `"100 B"`)
/// into bytes. Returns `null` if the string is not a recognized positive size or overflows `u64`.
pub fn parseHumanSizeBytes(raw: []const u8) ?u64 {
    const s = std.mem.trim(u8, raw, " \t");
    if (s.len == 0) return null;
    var i: usize = 0;
    while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) {}
    if (i == 0) return null;
    const whole = parseAsciiU64(s[0..i]) orelse return null;
    var frac_num: u64 = 0;
    var frac_den: u64 = 1;
    if (i < s.len and s[i] == '.') {
        i += 1;
        const frac_start = i;
        while (i < s.len and std.ascii.isDigit(s[i])) : (i += 1) {}
        const frac_len = i - frac_start;
        if (frac_len == 0 or frac_len > 9) return null;
        frac_num = parseAsciiU64(s[frac_start..i]) orelse return null;
        var k: usize = 0;
        while (k < frac_len) : (k += 1) frac_den *= 10;
    }
    const unit = std.mem.trim(u8, s[i..], " \t");
    const scale: u64 = if (unit.len == 0 or std.ascii.eqlIgnoreCase(unit, "B"))
        1
    else if (std.ascii.eqlIgnoreCase(unit, "KiB"))
        1024
    else if (std.ascii.eqlIgnoreCase(unit, "MiB"))
        1024 * 1024
    else if (std.ascii.eqlIgnoreCase(unit, "GiB"))
        1024 * 1024 * 1024
    else if (std.ascii.eqlIgnoreCase(unit, "TiB"))
        1024 * 1024 * 1024 * 1024
    else if (std.ascii.eqlIgnoreCase(unit, "KB"))
        1000
    else if (std.ascii.eqlIgnoreCase(unit, "MB"))
        1000 * 1000
    else if (std.ascii.eqlIgnoreCase(unit, "GB"))
        1000 * 1000 * 1000
    else if (std.ascii.eqlIgnoreCase(unit, "TB"))
        1000 * 1000 * 1000 * 1000
    else
        return null;
    const whole_bytes: u128 = @as(u128, whole) * @as(u128, scale);
    const frac_bytes: u128 = (@as(u128, frac_num) * @as(u128, scale) + @as(u128, frac_den) / 2) / @as(u128, frac_den);
    const total: u128 = whole_bytes + frac_bytes;
    if (total == 0 or total > std.math.maxInt(u64)) return null;
    return @intCast(total);
}

fn isValidSizeDisplay(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    var has_non_space = false;
    for (s) |c| {
        if (c < 0x20 or c >= 0x7f) return false;
        if (c != ' ') has_non_space = true;
    }
    return has_non_space;
}

fn isPlainAsciiDigits(s: []const u8) bool {
    if (s.len == 0) return false;
    for (s) |c| {
        if (!std.ascii.isDigit(c)) return false;
    }
    return true;
}

pub const ScriptEntry = struct {
    name: []u8,
    script_text: []u8,

    pub fn deinit(self: *ScriptEntry, a: Allocator) void {
        a.free(self.name);
        a.free(self.script_text);
    }

    pub fn command(self: *const ScriptEntry) BuildCommandView {
        return .{ .shell = self.script_text };
    }
};

pub const Manifest = struct {
    allocator: Allocator,
    name: []u8,
    version: ?[]u8 = null,
    has_package_section: bool = false,
    has_explicit_name: bool = false,
    has_explicit_version: bool = false,
    package_kind: ?DepKind = null,
    /// `package.kind` as written; `package_kind` is null for a word that qpk does not know.
    package_kind_text: ?[]u8 = null,
    package_header: ?[]u8 = null,
    /// Not used by qpk; kept so that `serialize` writes them back.
    package_language: ?[]u8 = null,
    package_cli: ?[]u8 = null,
    tag_prefix: ?[]u8 = null,
    publishable: bool = true,
    /// False for a package that only works inside its own repository; qpk refuses to install it (#1784).
    standalone: bool = true,
    description: ?[]u8 = null,
    license: ?[]u8 = null,
    citation: ?[]u8 = null,
    bibtex: ?[]u8 = null,
    /// `package.tags`, in the order written. Only for search on the registry: qpk checks them
    /// and writes them back, and they change nothing else.
    package_tags: std.ArrayListUnmanaged([]u8) = .empty,
    license_policy: ?license.LicensePolicy = null,
    security_policy: ?SecurityPolicy = null,
    endpoints: std.ArrayListUnmanaged([]u8) = .empty,
    entrypoints: EntrypointMap = .empty,
    bin: std.StringArrayHashMapUnmanaged([]u8) = .empty,
    scripts: std.ArrayListUnmanaged(ScriptEntry) = .empty,
    build_script: ?BuildSpec = null,
    deps: std.ArrayListUnmanaged(DepSpec) = .empty,

    pub fn initDefault(allocator: Allocator, pkg_name: []const u8) !Manifest {
        try validatePackageName(pkg_name);
        const name_dup = try allocator.dupe(u8, pkg_name);
        return .{
            .allocator = allocator,
            .name = name_dup,
            .version = null,
        };
    }

    pub fn deinit(self: *Manifest) void {
        const a = self.allocator;
        a.free(self.name);
        if (self.version) |v| a.free(v);
        if (self.package_kind_text) |k| a.free(k);
        if (self.package_header) |h| a.free(h);
        if (self.package_language) |l| a.free(l);
        if (self.package_cli) |c| a.free(c);
        if (self.tag_prefix) |tp| a.free(tp);
        if (self.description) |d| a.free(d);
        if (self.license) |l| a.free(l);
        if (self.citation) |c| a.free(c);
        if (self.bibtex) |b| a.free(b);
        for (self.package_tags.items) |t| a.free(t);
        self.package_tags.deinit(a);
        if (self.license_policy) |*lp| lp.deinit(a);
        if (self.security_policy) |*sp| sp.deinit(a);
        for (self.endpoints.items) |ep| a.free(ep);
        self.endpoints.deinit(a);
        deinitEntrypointMap(&self.entrypoints, a);
        {
            var bin_it = self.bin.iterator();
            while (bin_it.next()) |kv| {
                a.free(kv.key_ptr.*);
                a.free(kv.value_ptr.*);
            }
            self.bin.deinit(a);
        }
        for (self.scripts.items) |*s| s.deinit(a);
        self.scripts.deinit(a);
        if (self.build_script) |*bs| bs.deinit(a);
        for (self.deps.items) |*d| d.deinit(a);
        self.deps.deinit(a);
    }

    pub fn resolveEntrypoint(self: *const Manifest, endpoint: []const u8) ?EntrypointSpec {
        return resolveEntrypointFromMap(&self.entrypoints, endpoint);
    }

    fn appendCanonicalBackendUnique(a: Allocator, list: *std.ArrayListUnmanaged([]u8), raw: []const u8) Allocator.Error!void {
        const canon_opt: ?[]const u8 = backend_catalog.canonicalBackendName(raw) orelse blk_pfx: {
            if (std.mem.indexOfScalar(u8, raw, '-')) |dash| {
                break :blk_pfx backend_catalog.canonicalBackendName(raw[0..dash]);
            }
            if (backend_catalog.byLibStem(raw)) |entry| break :blk_pfx entry.shorthand;
            break :blk_pfx null;
        };
        const canon = canon_opt orelse return;
        for (list.items) |existing| {
            if (std.mem.eql(u8, existing, canon)) return;
        }
        try list.ensureUnusedCapacity(a, 1);
        list.appendAssumeCapacity(try a.dupe(u8, canon));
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

    pub fn findScript(self: *const Manifest, name: []const u8) ?BuildCommandView {
        for (self.scripts.items) |*s| {
            if (std.mem.eql(u8, s.name, name)) return s.command();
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

    /// Takes over `dep`, unless it returns an error. Refuses a second dependency with the same name,
    /// and one whose `qpk run` variables have the same names as those of another dependency.
    pub fn addDep(self: *Manifest, a: Allocator, dep: DepSpec) !void {
        for (self.deps.items) |*other| {
            if (std.mem.eql(u8, other.name, dep.name)) return error.InvalidManifest;
            if (!sameEnvIdent(other.name, dep.name) or !other.sharesEndpoint(&dep)) continue;
            std.debug.print(
                "qpk: '{s}' and '{s}' would get the same QPK_* variable names; rename one of the two dependencies\n",
                .{ other.name, dep.name },
            );
            return error.InvalidManifest;
        }
        try self.deps.append(a, dep);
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
        var where: qsyaml.Diagnostic = .{};
        return parseFromYamlAt(allocator, text, &where);
    }

    /// `parseFromYaml` for a caller that shows the error: `where` then says which entry is wrong. Its
    /// `line` stays 0 if the error is about the whole file.
    pub fn parseFromYamlAt(allocator: Allocator, text: []const u8, where: *qsyaml.Diagnostic) !Manifest {
        return parse(allocator, text, &DEP_KEYS, where);
    }

    /// For the content of `ADAPTED_MANIFEST_FILE`, which qpk writes.
    pub fn parseGenerated(allocator: Allocator, text: []const u8) !Manifest {
        var where: qsyaml.Diagnostic = .{};
        return parse(allocator, text, &GENERATED_DEP_KEYS, &where);
    }

    fn parse(allocator: Allocator, text: []const u8, dep_keys: []const []const u8, where: *qsyaml.Diagnostic) !Manifest {
        var doc = qsyaml.parseWithDiag(allocator, text, .{ .max_bytes = manifest_max_bytes }, where) catch |err| {
            return if (err == error.EmptyDocument) error.InvalidManifest else err;
        };
        defer doc.deinit();

        var m: Manifest = blk: {
            const default_name = try allocator.dupe(u8, "quicksilver-app");
            break :blk .{
                .allocator = allocator,
                .name = default_name,
                .version = null,
            };
        };
        errdefer m.deinit();

        const root_map = doc.asMap(where) catch return error.InvalidManifest;
        if (root_map.get("toolchain") != null) {
            std.debug.print(
                "qpk: quickpack.yaml: `toolchain:` was removed in qpk 0.7.0; delete the section (Quicksilver is a regular `libs:` dependency now)\n",
                .{},
            );
            return error.InvalidManifest;
        }
        root_map.expectOnly(&MANIFEST_ROOT_KEYS, where) catch return error.InvalidManifest;

        // Each `notePlace` is for the errors that come after it and name no place of their own.
        var schema: i64 = 1;
        if (root_map.getOptionalInt(i64, "schema", where) catch return error.InvalidManifest) |sv| {
            notePlace(where, root_map, "schema", VALUE_NOT_ALLOWED);
            schema = sv;
            if (sv > MANIFEST_SCHEMA_VERSION) {
                std.debug.print("qpk: manifest schema {d} requires a newer qpk; upgrade qpk\n", .{sv});
                return error.InvalidManifest;
            }
            if (sv < 1) return error.InvalidManifest;
        }

        // `package:` section (or optional root-level `name`/`version`/`description`/`license`).
        const explicit_pkg_map = root_map.getOptionalMap("package", where) catch return error.InvalidManifest;
        m.has_package_section = explicit_pkg_map != null;
        const pkg_map: *const qsyaml.Map = if (explicit_pkg_map) |pm| blk_pm: {
            pm.expectOnly(&PACKAGE_KEYS, where) catch return error.InvalidManifest;
            if (pm.getOptionalString("kind", where) catch return error.InvalidManifest) |pk| {
                m.package_kind = if (std.mem.eql(u8, pk, "library") or std.mem.eql(u8, pk, "libraries"))
                    .lib
                else
                    DepKind.fromString(pk);
                m.package_kind_text = try allocator.dupe(u8, pk);
            }
            if (pm.getOptionalString("header", where) catch return error.InvalidManifest) |hdr| {
                notePlace(where, pm, "header", VALUE_NOT_ALLOWED);
                if (!isSafeRelPath(hdr)) return error.InvalidManifest;
                m.package_header = try allocator.dupe(u8, hdr);
            }
            if (pm.getOptionalString("tag_prefix", where) catch return error.InvalidManifest) |tp| {
                notePlace(where, pm, "tag_prefix", VALUE_NOT_ALLOWED);
                if (!isSafeName(tp)) return error.InvalidManifest;
                m.tag_prefix = try allocator.dupe(u8, tp);
            }
            if (pm.getOptionalString("language", where) catch return error.InvalidManifest) |lang| {
                m.package_language = try allocator.dupe(u8, lang);
            }
            if (pm.getOptionalString("cli", where) catch return error.InvalidManifest) |cli| {
                m.package_cli = try allocator.dupe(u8, cli);
            }
            if (pm.getOptionalList("tags", where) catch return error.InvalidManifest) |tag_items| {
                notePlace(where, pm, "tags", VALUE_NOT_ALLOWED);
                if (tag_items.len > MAX_PACKAGE_TAGS) {
                    std.debug.print("qpk: package.tags has {d} tags ({s})\n", .{ tag_items.len, PACKAGE_TAG_RULES });
                    return error.InvalidManifest;
                }
                for (tag_items) |item| {
                    const tag = item.asString("tags", where) catch return error.InvalidManifest;
                    if (!isValidPackageTag(tag)) {
                        std.debug.print("qpk: invalid package.tags entry '{f}' ({s})\n", .{ ScreenText{ .text = tag }, PACKAGE_TAG_RULES });
                        return error.InvalidManifest;
                    }
                    for (m.package_tags.items) |seen| {
                        if (std.mem.eql(u8, seen, tag)) {
                            std.debug.print("qpk: duplicate package.tags entry '{f}' ({s})\n", .{ ScreenText{ .text = tag }, PACKAGE_TAG_RULES });
                            return error.InvalidManifest;
                        }
                    }
                    const dup_tag = try allocator.dupe(u8, tag);
                    errdefer allocator.free(dup_tag);
                    try m.package_tags.append(allocator, dup_tag);
                }
            }
            break :blk_pm pm;
        } else root_map;

        if (pkg_map.getOptionalString("name", where) catch return error.InvalidManifest) |n| {
            notePlace(where, pkg_map, "name", VALUE_NOT_ALLOWED);
            try validatePackageName(n);
            const dup_n = try allocator.dupe(u8, n);
            allocator.free(m.name);
            m.name = dup_n;
            m.has_explicit_name = explicit_pkg_map != null;
        }
        if (pkg_map.getOptionalString("version", where) catch return error.InvalidManifest) |v| {
            const dup_v = try allocator.dupe(u8, v);
            if (m.version) |old| allocator.free(old);
            m.version = dup_v;
            m.has_explicit_version = explicit_pkg_map != null;
        }
        if (pkg_map.getOptionalBool("publish", where) catch return error.InvalidManifest) |pb| {
            m.publishable = pb;
        } else if (root_map.getOptionalBool("publish", where) catch return error.InvalidManifest) |pb| {
            m.publishable = pb;
        }
        if (pkg_map.getOptionalBool("standalone", where) catch return error.InvalidManifest) |st| {
            m.standalone = st;
        }
        if (pkg_map.getOptionalString("description", where) catch return error.InvalidManifest) |d| {
            m.description = try allocator.dupe(u8, d);
        }
        if (pkg_map.getOptionalString("license", where) catch return error.InvalidManifest) |l| {
            m.license = try allocator.dupe(u8, l);
        }
        if (pkg_map.getOptionalString("citation", where) catch return error.InvalidManifest) |c| {
            m.citation = try allocator.dupe(u8, c);
        }
        if (pkg_map.getOptionalString("bibtex", where) catch return error.InvalidManifest) |b| {
            m.bibtex = try allocator.dupe(u8, b);
        }

        const lic_a = root_map.get("licenses");
        const lic_b = root_map.get("license_policy");
        notePlace(where, root_map, if (lic_b != null) "license_policy" else "licenses", "");
        if (lic_a != null and lic_b != null) return error.InvalidLicensePolicy;
        if (lic_a orelse lic_b) |lp_val| {
            const lp_map = lp_val.asMap("licenses", null) catch return error.InvalidLicensePolicy;
            m.license_policy = try license.LicensePolicy.parseFromMap(allocator, lp_map);
        }

        if (root_map.get("security")) |sec_val| {
            const sec_map = sec_val.asMap("security", where) catch return error.InvalidManifest;
            notePlace(where, root_map, "security", "");
            m.security_policy = try SecurityPolicy.parseFromMap(allocator, sec_map);
        }

        if (root_map.getOptionalList("endpoints", where) catch return error.InvalidEndpoint) |eps| {
            notePlace(where, root_map, "endpoints", VALUE_NOT_ALLOWED);
            for (eps) |item| {
                const ep_s = item.asString("endpoints", null) catch return error.InvalidEndpoint;
                if (!isSafeEndpointName(ep_s)) return error.InvalidEndpoint;
                const dup_ep = try allocator.dupe(u8, ep_s);
                errdefer allocator.free(dup_ep);
                try m.endpoints.append(allocator, dup_ep);
            }
        }

        if (root_map.getOptionalMap("entrypoints", where) catch return error.InvalidEntrypoint) |ep_map| {
            notePlace(where, root_map, "entrypoints", "");
            try parseEntrypointsMap(allocator, ep_map, &m.entrypoints);
        }

        if (root_map.getOptionalMap("bin", where) catch return error.InvalidManifest) |bin_map| {
            var bit = bin_map.entries.iterator();
            while (bit.next()) |kv| {
                const cmd_name = kv.key_ptr.*;
                notePlace(where, bin_map, cmd_name, "this name or path is not allowed");
                if (!isSafeName(cmd_name) or isReservedBinName(cmd_name)) return error.InvalidManifest;
                if (m.bin.contains(cmd_name)) return error.InvalidManifest;
                const rel_path = kv.value_ptr.asString(cmd_name, where) catch return error.InvalidManifest;
                if (!isSafeRelPath(rel_path)) return error.InvalidManifest;
                const k_dup = try allocator.dupe(u8, cmd_name);
                errdefer allocator.free(k_dup);
                const v_dup = try allocator.dupe(u8, rel_path);
                errdefer allocator.free(v_dup);
                try m.bin.put(allocator, k_dup, v_dup);
            }
        }

        if (root_map.getOptionalMap("scripts", where) catch return error.InvalidManifest) |sc| {
            var it = sc.entries.iterator();
            while (it.next()) |kv| {
                if (std.mem.eql(u8, kv.key_ptr.*, "build")) {
                    notePlace(where, sc, "build", VALUE_NOT_ALLOWED);
                    if (m.build_script) |*old| old.deinit(allocator);
                    m.build_script = try BuildSpec.parseFromNode(allocator, kv.value_ptr, "build");
                    continue;
                }
                const cmd = kv.value_ptr.asString(kv.key_ptr.*, where) catch return error.InvalidManifest;
                const sn = try allocator.dupe(u8, kv.key_ptr.*);
                errdefer allocator.free(sn);
                const sc_cmd = try allocator.dupe(u8, cmd);
                errdefer allocator.free(sc_cmd);
                try m.scripts.append(allocator, .{ .name = sn, .script_text = sc_cmd });
            }
        }

        for (DepKind.ALL) |kind| {
            try m.parseDepSection(allocator, root_map, kind.sectionPrefix(), kind, dep_keys, where);
        }
        try m.parseDepSection(allocator, root_map, "dependencies", .asset, dep_keys, where);

        if (schema < m.neededSchema()) {
            where.* = .{};
            std.debug.print("qpk: `publisher_key:` needs `schema: 2` at the top of the file, so that an older qpk asks for an update\n", .{});
            return error.InvalidManifest;
        }
        return m;
    }

    /// The lowest schema that has every key of this manifest.
    pub fn neededSchema(self: *const Manifest) i64 {
        for (self.deps.items) |*dep| if (dep.publisher_keys.items.len > 0) return 2;
        return 1;
    }

    fn parseDepSection(self: *Manifest, allocator: Allocator, root_map: *const qsyaml.Map, key: []const u8, kind: DepKind, dep_keys: []const []const u8, where: *qsyaml.Diagnostic) !void {
        const tbl = (root_map.getOptionalMap(key, where) catch return error.InvalidManifest) orelse return;
        var ent_it = tbl.entries.iterator();
        while (ent_it.next()) |ekv| {
            notePlace(where, tbl, ekv.key_ptr.*, "");
            switch (ekv.value_ptr.*) {
                .scalar => {
                    const shorthand = ekv.value_ptr.asString(ekv.key_ptr.*, where) catch return error.InvalidManifest;
                    var dep = try parseShorthandSpec(allocator, shorthand, ekv.key_ptr.*, kind);
                    errdefer dep.deinit(allocator);
                    try self.addDep(allocator, dep);
                },
                .map => |*dmap| {
                    var dep = try parseDepFromMap(allocator, ekv.key_ptr.*, kind, dmap, dep_keys, where);
                    errdefer dep.deinit(allocator);
                    try self.addDep(allocator, dep);
                },
                else => return error.InvalidManifest,
            }
        }
    }

    /// Builds the single-root manifest view hashed by `requestDigest`, carrying the root
    /// manifest's `license_policy` so a policy change invalidates retained sibling roots
    /// until a full install re-checks every package (#466 P19, D-L1).
    pub fn requestViewForDep(self: *const Manifest, a: Allocator, dep: *const DepSpec, buf: *[1]DepSpec) Manifest {
        var deps: std.ArrayList(DepSpec) = .initBuffer(buf);
        deps.appendAssumeCapacity(dep.*);
        return .{
            .allocator = a,
            .name = dep.name,
            .version = dep.name,
            .deps = deps,
            .license_policy = self.license_policy,
        };
    }

    /// The text of a manifest that qpk writes into a package. For a project's own file: `fileTextAlloc`.
    pub fn serialize(self: *const Manifest, allocator: Allocator) ![]u8 {
        return self.serializeFor(allocator, .generated, true);
    }

    /// The text that a command writes into a project's `quickpack.yaml`. A command gets it before it
    /// changes anything. It is an error if qpk cannot read this text back as the same manifest.
    pub fn fileTextAlloc(self: *const Manifest, allocator: Allocator) ![]u8 {
        const text = try self.serializeFor(allocator, .file, true);
        errdefer allocator.free(text);
        const problem = try readBackProblemAlloc(allocator, text, .file) orelse return text;
        defer allocator.free(problem);
        std.debug.print("qpk: nothing changed: the new {s} would not {s}\n", .{ MANIFEST_FILE, problem });
        return error.ManifestNotReadBack;
    }

    /// Null if the reader for `use` reads `text` back as the same manifest. Else what it would not do.
    fn readBackProblemAlloc(a: Allocator, text: []const u8, use: TextUse) !?[]u8 {
        const read = if (use == .generated) parseGenerated(a, text) else parseFromYaml(a, text);
        var back = read catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            return try std.fmt.allocPrint(a, "be readable ({s})", .{@errorName(err)});
        };
        defer back.deinit();
        const again = try back.serializeFor(a, use, true);
        defer a.free(again);
        if (std.mem.eql(u8, text, again)) return null;
        return try std.fmt.allocPrint(a, "mean the same (at '{f}')", .{ScreenText{ .text = firstOtherLine(text, again) }});
    }

    /// The project text that a lock's resolution digest covers. A package field that does not
    /// change the resolution is left out, so that adding it keeps existing locks valid.
    /// `sort_lists` false reproduces the declaration-order serialization used
    /// by locks written before unordered lists were canonicalized.
    pub fn serializeForFingerprint(self: *const Manifest, allocator: Allocator, sort_lists: bool) ![]u8 {
        return self.serializeFor(allocator, .fingerprint, sort_lists);
    }

    fn serializeFor(self: *const Manifest, allocator: Allocator, purpose: TextUse, sort_lists: bool) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.print("schema: {d}\npackage:\n  name: ", .{self.neededSchema()});
        try qsyaml.writeScalar(w, self.name);
        if (self.version) |ver| {
            try w.writeAll("\n  version: ");
            try qsyaml.writeScalar(w, ver);
        }
        try w.writeByte('\n');
        if (self.tag_prefix) |tp| {
            try w.writeAll("  tag_prefix: ");
            try qsyaml.writeScalar(w, tp);
            try w.writeByte('\n');
        }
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

        if (purpose != .fingerprint) {
            for ([_]struct { []const u8, ?[]const u8 }{
                .{ "kind", self.package_kind_text },
                .{ "header", self.package_header },
                .{ "language", self.package_language },
                .{ "cli", self.package_cli },
                .{ "citation", self.citation },
                .{ "bibtex", self.bibtex },
            }) |field| {
                const value = field[1] orelse continue;
                try w.print("  {s}: ", .{field[0]});
                try qsyaml.writeScalar(w, value);
                try w.writeByte('\n');
            }
            if (self.package_tags.items.len > 0) {
                try w.writeAll("  tags: [");
                for (self.package_tags.items, 0..) |tag, i| {
                    if (i > 0) try w.writeAll(", ");
                    try qsyaml.writeFlowScalar(w, tag);
                }
                try w.writeAll("]\n");
            }
            if (!self.publishable) try w.writeAll("  publish: false\n");
            if (!self.standalone) try w.writeAll("  standalone: false\n");
            if (self.endpoints.items.len > 0) {
                try w.writeAll("\nendpoints:\n");
                for (self.endpoints.items) |ep| {
                    try w.writeAll("  - ");
                    try qsyaml.writeScalar(w, ep);
                    try w.writeByte('\n');
                }
            }
        }

        if (self.license_policy) |*lp| {
            try w.writeAll("\nlicenses:\n");
            const body_start = aw.written().len;
            try lp.serializeInto(w, allocator);
            try closeBlock(&aw, body_start, purpose);
        }

        if (self.security_policy) |*sp| {
            try w.writeAll("\nsecurity:\n");
            const body_start = aw.written().len;
            try sp.serializeInto(w, allocator);
            try closeBlock(&aw, body_start, purpose);
        }

        if (self.entrypoints.count() > 0) {
            try w.writeAll("\nentrypoints:\n");
            try writeSortedEntrypoints(w, allocator, &self.entrypoints, "", purpose);
        }

        if (self.bin.count() > 0) {
            const bin_keys = try allocator.alloc([]const u8, self.bin.count());
            defer allocator.free(bin_keys);
            var bi: usize = 0;
            var bit = self.bin.iterator();
            while (bit.next()) |kv| : (bi += 1) {
                bin_keys[bi] = kv.key_ptr.*;
            }
            std.mem.sort([]const u8, bin_keys, {}, struct {
                fn lessThan(_: void, a: []const u8, b: []const u8) bool {
                    return std.mem.lessThan(u8, a, b);
                }
            }.lessThan);
            try w.writeAll("\nbin:\n");
            for (bin_keys) |cmd_name| {
                const rel_path = self.bin.get(cmd_name).?;
                try w.writeAll("  ");
                try qsyaml.writeScalar(w, cmd_name);
                try w.writeAll(": ");
                try qsyaml.writeScalar(w, rel_path);
                try w.writeByte('\n');
            }
        }

        if (self.scripts.items.len > 0 or self.build_script != null) {
            const order = try allocator.alloc(usize, self.scripts.items.len);
            defer allocator.free(order);
            for (order, 0..) |*slot, i| slot.* = i;
            std.mem.sort(usize, order, self.scripts.items, struct {
                fn lessThan(items: []const ScriptEntry, a: usize, b: usize) bool {
                    return std.mem.lessThan(u8, items[a].name, items[b].name);
                }
            }.lessThan);

            try w.writeAll("\nscripts:\n");
            var emitted_build = self.build_script == null;
            for (order) |si| {
                const s = self.scripts.items[si];
                if (!emitted_build and std.mem.lessThan(u8, "build", s.name)) {
                    try self.build_script.?.writeYamlField(w, "  ", "build", purpose);
                    emitted_build = true;
                }
                try w.writeAll("  ");
                try qsyaml.writeScalar(w, s.name);
                try w.writeAll(": ");
                try qsyaml.writeScalar(w, s.script_text);
                try w.writeByte('\n');
            }
            if (!emitted_build) {
                try self.build_script.?.writeYamlField(w, "  ", "build", purpose);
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
                if (d.build_cmd) |*bc| {
                    try bc.writeYamlField(w, "    ", "build", purpose);
                }
                if (d.archive_limits) |limits| {
                    try w.writeAll("    limits:\n");
                    if (limits.entries) |n| try w.print("      entries: {d}\n", .{n});
                    if (limits.bytes) |n| try w.print("      bytes: {d}\n", .{n});
                }
                if (d.optional) {
                    try w.writeAll("    optional: true\n");
                }
                if (d.source_only) {
                    try w.writeAll("    source_only: true\n");
                }
                if (d.files_from) |folder| {
                    try w.writeAll("    files_from: ");
                    try qsyaml.writeScalar(w, folder);
                    try w.writeByte('\n');
                }
                if (d.size) |sz| {
                    try w.writeAll("    size: ");
                    const exact = if (purpose == .file) d.size_bytes else null;
                    if (exact) |bytes| try w.print("{d}", .{bytes}) else try qsyaml.writeScalar(w, sz);
                    try w.writeByte('\n');
                }
                if (purpose != .fingerprint) {
                    if (d.citation) |cit| {
                        try w.writeAll("    citation: ");
                        try qsyaml.writeScalar(w, cit);
                        try w.writeByte('\n');
                    }
                    if (d.bibtex) |bib| {
                        try w.writeAll("    bibtex: ");
                        try qsyaml.writeScalar(w, bib);
                        try w.writeByte('\n');
                    }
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
                    const body_start = aw.written().len;
                    try ov.serializeInto(w, allocator, "    ", purpose);
                    try closeBlock(&aw, body_start, purpose);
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
                } else if (d.pinned_files.items.len > 0) {
                    try w.writeAll("    files:\n");
                    const order = try allocator.alloc(usize, d.pinned_files.items.len);
                    defer allocator.free(order);
                    for (order, 0..) |*slot, i| slot.* = i;
                    if (sort_lists) {
                        std.mem.sort(usize, order, d.pinned_files.items, struct {
                            fn lessThan(items: []const PinnedFile, x: usize, y: usize) bool {
                                return std.mem.lessThan(u8, items[x].dest, items[y].dest);
                            }
                        }.lessThan);
                    }
                    for (order) |idx| {
                        const pf = d.pinned_files.items[idx];
                        try w.writeAll("      ");
                        try qsyaml.writeScalar(w, pf.dest);
                        if (pf.source_repo) |sr| {
                            try w.writeAll(":\n        source: ");
                            const src_uri = try std.fmt.allocPrint(allocator, "hf://{s}@{s}", .{ sr, pf.source_rev.? });
                            defer allocator.free(src_uri);
                            try qsyaml.writeScalar(w, src_uri);
                            try w.writeAll("\n        sha256: ");
                            try w.writeAll(&pf.sha256);
                            try w.writeByte('\n');
                            if (pf.source_path) |sp| {
                                try w.writeAll("        path: ");
                                try qsyaml.writeScalar(w, sp);
                                try w.writeByte('\n');
                            }
                        } else {
                            try w.writeAll(": ");
                            try w.writeAll(&pf.sha256);
                            try w.writeByte('\n');
                        }
                    }
                }
                if (d.entrypoints.count() > 0) {
                    try w.writeAll("    entrypoints:\n");
                    try writeSortedEntrypoints(w, allocator, &d.entrypoints, "    ", purpose);
                }
                if (d.publisher_keys.items.len > 0) {
                    try w.writeAll("    publisher_key:\n");
                    try writeStringList(w, allocator, d.publisher_keys.items, sort_lists);
                }
            }
        }

        return aw.toOwnedSlice();
    }
};

/// The first line of `text` that `again` does not have in the same place, for a message.
fn firstOtherLine(text: []const u8, again: []const u8) []const u8 {
    var want = std.mem.splitScalar(u8, text, '\n');
    var got = std.mem.splitScalar(u8, again, '\n');
    while (want.next()) |line| {
        if (!std.mem.eql(u8, line, got.next() orelse "")) return std.mem.trim(u8, line, " ");
    }
    return "";
}

/// The check of `fsopen.replaceVerifiedFile` for text from `Manifest.serialize`, which the reader of
/// `ADAPTED_MANIFEST_FILE` must read back as the same manifest.
pub const GeneratedCheck = struct {
    package: []const u8,

    pub fn verify(self: GeneratedCheck, a: Allocator, text: []const u8) !void {
        const problem = try Manifest.readBackProblemAlloc(a, text, .generated) orelse return;
        defer a.free(problem);
        std.debug.print("qpk: the manifest that qpk makes for '{s}' would not {s}; correct its `adapter:` entry, or what it and the packages in its folder ask for\n", .{ self.package, problem });
        return error.ManifestNotReadBack;
    }
};

/// Ends a block whose body starts at `body_start`. Without a body, `key:` reads back as null, which
/// the parser refuses, so a file gets `key: {}`.
fn closeBlock(aw: *std.Io.Writer.Allocating, body_start: usize, use: TextUse) !void {
    if (use == .fingerprint or aw.written().len != body_start) return;
    aw.writer.undo(1);
    try aw.writer.writeAll(" {}\n");
}

fn setOptDup(a: Allocator, slot: *?[]u8, value: []const u8) !void {
    const dup = try a.dupe(u8, value);
    if (slot.*) |old| a.free(old);
    slot.* = dup;
}

/// Refuses `text`, the address of the dependency `name`, if it holds a login. The message does not show it.
fn refuseLogin(name: ?[]const u8, text: []const u8) error{AddressHoldsLogin}!void {
    if (!address.holdsLogin(text)) return;
    if (name) |n| std.debug.print("qpk: the address of dependency '{f}' holds a login, which qpk does not take from there\n", .{ScreenText{ .text = n }});
    return error.AddressHoldsLogin;
}

/// The same for every key of a dependency that can hold an address. Call this before any value is split or shown.
pub fn refuseLoginIn(name: []const u8, entries: *const qsyaml.Map, where: ?*qsyaml.Diagnostic) error{AddressHoldsLogin}!void {
    for ([_][]const u8{ "source", "repo", "url", "path" }) |key| {
        const node = entries.get(key) orelse continue;
        if (node.* == .scalar) refuseLogin(name, node.scalar.text) catch |err| {
            if (where) |diag| notePlace(diag, entries, key, "");
            return err;
        };
    }
}

fn parseDepFromMap(
    a: Allocator,
    name: []const u8,
    default_kind: DepKind,
    entries: *const qsyaml.Map,
    allowed_keys: []const []const u8,
    where: *qsyaml.Diagnostic,
) !DepSpec {
    if (isGitMetadataSegment(name)) {
        std.debug.print("qpk: refusing dependency '{s}': git metadata name is not allowed\n", .{name});
        return error.GitMetadataPath;
    }
    if (!isSafeName(name)) return error.InvalidName;
    try refuseLoginIn(name, entries, where);
    entries.expectOnly(allowed_keys, where) catch return error.InvalidManifest;
    if (entries.get("target") != null) {
        std.debug.print(
            "qpk: dependency '{s}': `target:` on a dependency is not supported: every dependency is installed for the backend; put device-specific choices in a recipe (`recipes/<backend>/<device>.yaml`)\n",
            .{name},
        );
        return error.DependencyTargetUnsupported;
    }

    var kind = default_kind;
    if (entries.getOptionalString("kind", where) catch return error.InvalidManifest) |ks| {
        kind = DepKind.fromString(ks) orelse {
            notePlace(where, entries, "kind", VALUE_NOT_ALLOWED);
            return error.InvalidManifest;
        };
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
            notePlace(where, entries, "source", VALUE_NOT_ALLOWED);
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

    if (entries.getOptionalString("repo", where) catch return error.InvalidManifest) |s| {
        const split = try splitSubdir(s, 0);
        try setOptDup(a, &dep.repo, split.base);
        if (split.subdir) |sd| {
            try setOptDup(a, &dep.subdir, sd);
        }
    }
    if (entries.getOptionalString("url", where) catch return error.InvalidManifest) |s| {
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
    if (entries.getOptionalString("path", where) catch return error.InvalidManifest) |s| try setOptDup(a, &dep.path, s);
    if (entries.getOptionalString("subdir", null) catch return error.InvalidSubdir) |s| {
        if (!isSafeSubdir(s)) return error.InvalidSubdir;
        try setOptDup(a, &dep.subdir, s);
    }
    const explicit_version = entries.getOptionalString("version", null) catch return error.InvalidVersion;
    const explicit_tag = entries.getOptionalString("tag", null) catch return error.InvalidVersion;
    const explicit_rev = entries.getOptionalString("rev", null) catch return error.InvalidVersion;
    try applyExplicitSelectors(a, &dep.version, &dep.rev, &dep.ref_from_default, explicit_version, explicit_tag, explicit_rev);
    if (entries.getOptionalString("sha256", where) catch return error.InvalidManifest) |s| try setOptDup(a, &dep.sha256, s);
    if (entries.get("build")) |bnode| {
        const parsed_build = try BuildSpec.parseFromNode(a, bnode, "build");
        if (dep.build_cmd) |*old| old.deinit(a);
        dep.build_cmd = parsed_build;
    }
    if (entries.getOptionalMap("limits", null) catch return error.InvalidLimits) |lim_map| {
        dep.archive_limits = try parseDepLimitsFromMap(lim_map);
    }
    if (entries.getOptionalBool("optional", where) catch return error.InvalidManifest) |opt_v| {
        if (opt_v and dep.kind != .weight) {
            std.debug.print("qpk: 'optional: true' is only supported on weights dependencies (got '{s}' on '{s}')\n", .{
                dep.kind.sectionPrefix(),
                name,
            });
            return error.InvalidManifest;
        }
        dep.optional = opt_v;
    }
    if (entries.getOptionalBool("source_only", where) catch return error.InvalidManifest) |so_v| {
        if (so_v and dep.kind != .lib and dep.kind != .kernel) {
            std.debug.print("qpk: 'source_only: true' is only supported on libs and kernels dependencies (got '{s}' on '{s}')\n", .{
                dep.kind.sectionPrefix(),
                name,
            });
            return error.InvalidManifest;
        }
        dep.source_only = so_v;
    }
    if (entries.getOptionalString("files_from", where) catch return error.InvalidManifest) |folder| {
        if (!isSafeSubdir(folder)) return error.InvalidManifest;
        try setOptDup(a, &dep.files_from, folder);
    }
    if (entries.get("size")) |sz_node| {
        if (!sz_node.isNull()) {
            switch (sz_node.*) {
                .scalar => |sc| {
                    if (sc.style == .plain and isPlainAsciiDigits(sc.text)) {
                        const bytes = sz_node.asInt(u64, "size", where) catch return error.InvalidManifest;
                        if (bytes == 0) return error.InvalidManifest;
                        const formatted = try formatHumanSizeAlloc(a, bytes);
                        if (dep.size) |old| a.free(old);
                        dep.size = formatted;
                        dep.size_bytes = bytes;
                    } else {
                        const sz_str = sz_node.asString("size", where) catch return error.InvalidManifest;
                        const trimmed = std.mem.trim(u8, sz_str, " ");
                        if (!isValidSizeDisplay(trimmed)) {
                            notePlace(where, entries, "size", VALUE_NOT_ALLOWED);
                            return error.InvalidManifest;
                        }
                        try setOptDup(a, &dep.size, trimmed);
                        dep.size_bytes = null;
                    }
                },
                else => return error.InvalidManifest,
            }
        }
    }
    if (entries.getOptionalString("citation", where) catch return error.InvalidManifest) |s| {
        try setOptDup(a, &dep.citation, s);
    }
    if (entries.getOptionalString("bibtex", where) catch return error.InvalidManifest) |s| {
        try setOptDup(a, &dep.bibtex, s);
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
                if (!isSafeSubdir(recipe)) return error.InvalidAdapter;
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
    if (entries.get("files")) |files_node| {
        switch (files_node.*) {
            .list => {
                const arr = files_node.asList("files", where) catch return error.InvalidManifest;
                try replaceFiles(a, arr, &dep.files);
            },
            .map => |*fmap| {
                if (dep.source != .hf) return error.InvalidManifest;
                if (fmap.count() == 0) return error.InvalidManifest;
                if (from_shorthand) {
                    for (dep.files.items) |f| a.free(f);
                    dep.files.clearRetainingCapacity();
                    for (dep.pinned_files.items) |*pf| pf.deinit(a);
                    dep.pinned_files.clearRetainingCapacity();
                }
                const entry_place = where.*;
                try parsePinnedFilesMap(a, fmap, &dep.pinned_files, where);
                where.* = entry_place;
            },
            else => return error.InvalidManifest,
        }
    }
    const ep_map_opt = entries.getOptionalMap("entrypoints", null) catch return error.InvalidEntrypoint;
    if (ep_map_opt) |ep_m| {
        try replaceEntrypoints(a, ep_m, &dep.entrypoints);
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
    if (entries.get("publisher_key")) |node| {
        notePlace(where, entries, "publisher_key", VALUE_NOT_ALLOWED);
        try parsePublisherKeys(a, &dep, node);
    }
    return dep;
}

/// More keys than a publisher needs while it changes from one to the next.
const MAX_PUBLISHER_KEYS = 8;

/// One public key as in `release.pub`, or a list of them.
fn parsePublisherKeys(a: Allocator, dep: *DepSpec, node: *const qsyaml.Node) !void {
    // Only a version chooses a release. A full commit says already which files are meant.
    if (!dep.takesRelease()) {
        std.debug.print(
            "qpk: dependency '{f}': `publisher_key:` is only for a package on GitHub with a `version:`, because only a release is signed\n",
            .{ScreenText{ .text = dep.name }},
        );
        return error.InvalidManifest;
    }
    const items: []const qsyaml.Node = switch (node.*) {
        .list => |*l| l.items.items,
        else => @as(*const [1]qsyaml.Node, node),
    };
    if (items.len == 0 or items.len > MAX_PUBLISHER_KEYS) return error.InvalidManifest;
    for (items) |*item| {
        const text = item.asString("publisher_key", null) catch return error.InvalidManifest;
        if (std.mem.indexOfAny(u8, text, "\r\n") != null) return error.InvalidManifest;
        // A comment can follow the key.
        var words = std.mem.tokenizeAny(u8, text, " \t");
        const key_type = words.next() orelse return error.InvalidManifest;
        const blob = words.next() orelse "";
        ssh_key.validateSshPubKeyWireBlob(a, key_type, blob) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            std.debug.print("qpk: dependency '{f}': `publisher_key:` must be a public SSH key, as in the publisher's release.pub: ssh-ed25519 AAAA...\n", .{ScreenText{ .text = dep.name }});
            return error.InvalidManifest;
        };
        const key = try std.fmt.allocPrint(a, "{s} {s}", .{ key_type, blob });
        errdefer a.free(key);
        for (dep.publisher_keys.items) |other| if (std.mem.eql(u8, other, key)) return error.InvalidManifest;
        try dep.publisher_keys.append(a, key);
    }
}

/// The `files:` list of an entry, in place of the one of its short form.
pub fn replaceFiles(a: Allocator, list: []const qsyaml.Node, files: *std.ArrayListUnmanaged([]u8)) !void {
    for (files.items) |f| a.free(f);
    files.clearRetainingCapacity();
    for (list) |*item| {
        const file = try a.dupe(u8, item.asString("files", null) catch return error.InvalidManifest);
        errdefer a.free(file);
        try files.append(a, file);
    }
}

/// The `entrypoints:` of an entry. Those of its short form for other endpoints stay.
pub fn replaceEntrypoints(a: Allocator, map: *const qsyaml.Map, entrypoints: *EntrypointMap) !void {
    for (map.entries.keys()) |key| {
        var old = entrypoints.fetchSwapRemove(key) orelse continue;
        a.free(old.key);
        old.value.deinit(a);
    }
    try parseEntrypointsMap(a, map, entrypoints);
}

fn isSafePinnedFilePath(p: []const u8) bool {
    if (!isSafeRelPath(p) or hasGitMetadataSegment(p)) return false;
    if (std.mem.indexOfAny(u8, p, "*?[") != null) return false;
    return true;
}

fn startsWithIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (haystack.len < needle.len) return false;
    return std.ascii.eqlIgnoreCase(haystack[0..needle.len], needle);
}

fn pinnedPathsOverlap(a_path: []const u8, b_path: []const u8) bool {
    if (std.ascii.eqlIgnoreCase(a_path, b_path)) return true;
    if (a_path.len < b_path.len and startsWithIgnoreCase(b_path, a_path) and b_path[a_path.len] == '/') return true;
    if (b_path.len < a_path.len and startsWithIgnoreCase(a_path, b_path) and a_path[b_path.len] == '/') return true;
    return false;
}

fn parseLowerSha256(raw: []const u8) error{InvalidSha256}![64]u8 {
    if (!validDigest(raw)) return error.InvalidSha256;
    var out: [64]u8 = undefined;
    for (raw, 0..) |c, i| out[i] = std.ascii.toLower(c);
    return out;
}

const PINNED_FILE_EXTRA_KEYS = [_][]const u8{ "source", "sha256", "path" };

fn parsePinnedFilesMap(a: Allocator, fmap: *const qsyaml.Map, dst: *std.ArrayListUnmanaged(PinnedFile), where: *qsyaml.Diagnostic) !void {
    var it = fmap.entries.iterator();
    while (it.next()) |kv| {
        const dest_raw = kv.key_ptr.*;
        notePlace(where, fmap, dest_raw, "");
        if (!isSafePinnedFilePath(dest_raw)) return error.InvalidManifest;
        for (dst.items) |existing| {
            if (pinnedPathsOverlap(existing.dest, dest_raw)) return error.InvalidManifest;
        }

        switch (kv.value_ptr.*) {
            .scalar => {
                const sha_raw = kv.value_ptr.asString("files", where) catch return error.InvalidManifest;
                const sha_lo = parseLowerSha256(sha_raw) catch return error.InvalidSha256;
                const dest_dup = try a.dupe(u8, dest_raw);
                errdefer a.free(dest_dup);
                try dst.append(a, .{
                    .dest = dest_dup,
                    .sha256 = sha_lo,
                });
            },
            .map => |*em| {
                em.expectOnly(&PINNED_FILE_EXTRA_KEYS, where) catch return error.InvalidManifest;
                const src_raw = em.getString("source", where) catch return error.InvalidManifest;
                try refuseLogin(null, src_raw);
                const sha_raw = em.getString("sha256", where) catch return error.InvalidManifest;
                const sha_lo = parseLowerSha256(sha_raw) catch return error.InvalidSha256;
                const src_path_opt = em.getOptionalString("path", where) catch return error.InvalidManifest;
                if (src_path_opt) |sp| {
                    if (!isSafePinnedFilePath(sp)) return error.InvalidManifest;
                }

                // Extra file `source` MUST be a commit-pinned `hf://org/repo@<40-hex>` URI.
                if (!std.mem.startsWith(u8, src_raw, "hf://")) return error.InvalidManifest;
                const rest = src_raw["hf://".len..];
                if (std.mem.indexOf(u8, rest, "//") != null) return error.InvalidManifest;
                const at = std.mem.lastIndexOfScalar(u8, rest, '@') orelse return error.InvalidManifest;
                const repo = rest[0..at];
                const rev = rest[at + 1 ..];
                if (!isSafeRelPath(repo) or !isFullCommitSha(rev)) return error.InvalidManifest;
                // Require `org/model` shape (exactly one `/`).
                const slash = std.mem.indexOfScalar(u8, repo, '/') orelse return error.InvalidManifest;
                if (slash == 0 or slash + 1 >= repo.len) return error.InvalidManifest;
                if (std.mem.indexOfScalarPos(u8, repo, slash + 1, '/') != null) return error.InvalidManifest;

                var pf: PinnedFile = .{
                    .dest = try a.dupe(u8, dest_raw),
                    .sha256 = sha_lo,
                };
                errdefer pf.deinit(a);
                pf.source_repo = try a.dupe(u8, repo);
                pf.source_rev = try a.alloc(u8, rev.len);
                for (rev, 0..) |c, i| pf.source_rev.?[i] = std.ascii.toLower(c);
                if (src_path_opt) |sp| pf.source_path = try a.dupe(u8, sp);
                try dst.append(a, pf);
            },
            else => return error.InvalidManifest,
        }
    }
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

/// Host repository commit baked into this `qpk` binary at build time.
pub fn defaultHostRev() []const u8 {
    return qpk_build_opts.host_metal_backend_rev;
}

/// Default git revision for `backend:metal` shorthand: derived at build time from the
/// host checkout (never a hand-maintained commit pin).
pub fn defaultMetalBackendRev() []const u8 {
    return defaultHostRev();
}

/// The ref of a shorthand without one. For Quicksilver's own repository it is the commit built into
/// this qpk, because its branches are not signed (#1550).
fn defaultRefFor(repo: []const u8, other: []const u8) []const u8 {
    return if (manifest_schema.isQuicksilverRepo(repo)) defaultHostRev() else other;
}

fn isBackendFilesSection(section: []const u8) bool {
    inline for (backend_catalog.ENTRIES) |e| {
        if (std.mem.eql(u8, section, e.paths_section)) return true;
    }
    return false;
}

/// The one list of the sections in `packages/quickpack/qpk-paths.tsv`. The build of qpk refuses a table with
/// any other section; the shell scripts read only the sections that they use.
pub fn isKnownQpkPathsSection(section: []const u8) bool {
    if (isBackendFilesSection(section)) return true;
    return std.mem.eql(u8, section, "qpk_packages") or std.mem.eql(u8, section, "qpk_archive");
}

fn validateQpkPathsSectionCount(raw: []const u8, section: []const u8) ?usize {
    const check_backend_files = isBackendFilesSection(section);
    var count: usize = 0;
    var prev_path: ?[]const u8 = null;
    var line_start: usize = 0;
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |raw_line| {
        const cur_start = line_start;
        line_start += raw_line.len + 1;
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0 or line[0] == '#') continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t') orelse return null;
        const row_sec = line[0..tab];
        const path = line[tab + 1 ..];
        if (row_sec.len == 0 or path.len == 0 or std.mem.indexOfScalar(u8, path, '\t') != null) {
            return null;
        }
        if (!isKnownQpkPathsSection(row_sec)) {
            return null;
        }
        if (!isSafeSubdir(path)) return null;
        if (!std.mem.eql(u8, row_sec, section)) continue;
        if (check_backend_files and std.mem.eql(u8, path, "packages/quickpack")) {
            return null;
        }
        if (prev_path) |prev| {
            // Strictly increasing byte order enforces sortedness and uniqueness.
            if (std.mem.order(u8, prev, path) != .lt) return null;
            // Check every earlier entry in this section for ancestor nesting
            // (handles cases like `a`, `a-b`, `a/c` where '-' sorts before '/').
            var prev_it = std.mem.splitScalar(u8, raw[0..cur_start], '\n');
            while (prev_it.next()) |earlier_raw| {
                const earlier_line = std.mem.trimEnd(u8, earlier_raw, "\r");
                if (earlier_line.len == 0 or earlier_line[0] == '#') continue;
                const et = std.mem.indexOfScalar(u8, earlier_line, '\t') orelse continue;
                if (!std.mem.eql(u8, earlier_line[0..et], section)) continue;
                const earlier = earlier_line[et + 1 ..];
                if (path.len > earlier.len and std.mem.startsWith(u8, path, earlier) and path[earlier.len] == '/') {
                    return null;
                }
            }
        }
        prev_path = path;
        count += 1;
    }
    if (count == 0) return null;
    return count;
}

/// Validates one section of `packages/quickpack/qpk-paths.tsv` (`section<TAB>path` rows):
/// rejects malformed lines, unknown sections, unsafe paths, unsorted/duplicate entries,
/// strictly nested entries, `packages/quickpack` inside backend `*_files` sections, and empty sections.
pub fn validateQpkPathsSection(raw: []const u8, section: []const u8) error{InvalidQpkPaths}!usize {
    return validateQpkPathsSectionCount(raw, section) orelse error.InvalidQpkPaths;
}

fn parseQpkPathsSectionComptime(comptime raw: []const u8, comptime section: []const u8) [
    blk: {
        @setEvalBranchQuota(1_000_000);
        break :blk validateQpkPathsSectionCount(raw, section) orelse @compileError("invalid packages/quickpack/qpk-paths.tsv section: " ++ section);
    }
][]const u8 {
    @setEvalBranchQuota(1_000_000);
    const n = validateQpkPathsSectionCount(raw, section) orelse @compileError("invalid packages/quickpack/qpk-paths.tsv section: " ++ section);
    var out: [n][]const u8 = undefined;
    var idx: usize = 0;
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0 or line[0] == '#') continue;
        const tab = std.mem.indexOfScalar(u8, line, '\t').?;
        if (!std.mem.eql(u8, line[0..tab], section)) continue;
        out[idx] = line[tab + 1 ..];
        idx += 1;
    }
    return out;
}

pub const QPK_PATHS_FILE = "packages/quickpack/qpk-paths.tsv";
/// The places of this table in the commits of the repository, the current one first. Commits up to qpk 0.7.2 have it in `scripts/`.
pub const QPK_PATHS_PLACES = [_][]const u8{ QPK_PATHS_FILE, "scripts/qpk-paths.tsv" };

pub fn freePathList(a: Allocator, paths: [][]u8) void {
    for (paths) |p| a.free(p);
    a.free(paths);
}

/// The paths of `section` in the table of another commit, or null when it has no such section.
/// That commit may have sections, and rows of other forms, that this qpk does not know, so only the
/// rows of this section are read. The caller checks the paths.
pub fn sectionPathsAlloc(a: Allocator, raw: []const u8, section: []const u8) error{ OutOfMemory, InvalidQpkPaths }!?[][]u8 {
    var out: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (out.items) |p| a.free(p);
        out.deinit(a);
    }
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len == 0 or line[0] == '#') continue;
        const name_end = std.mem.indexOfAny(u8, line, "\t ") orelse line.len;
        if (!std.mem.eql(u8, line[0..name_end], section)) continue;
        if (name_end == line.len or line[name_end] != '\t') return error.InvalidQpkPaths;
        try out.ensureUnusedCapacity(a, 1);
        out.appendAssumeCapacity(try a.dupe(u8, line[name_end + 1 ..]));
    }
    if (out.items.len == 0) return null;
    return try out.toOwnedSlice(a);
}

test "error-path: replaceFiles, replaceEntrypoints, hashSortedList" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var doc = try qsyaml.parse(gpa, "files: [b.zig, a.zig]\nentrypoints:\n  metal:\n    library: own.dylib\n", .{});
    defer doc.deinit();
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, map: *const qsyaml.Map) !void {
            var dep = try parseShorthandSpec(a, "backend:metal", "metal", .backend);
            defer dep.deinit(a);
            try replaceFiles(a, try map.getList("files", null), &dep.files);
            try replaceEntrypoints(a, try map.getMap("entrypoints", null), &dep.entrypoints);
            try std.testing.expectEqual(1, dep.entrypoints.count());
            try std.testing.expectEqualStrings("own.dylib", dep.entrypoints.get("metal").?.library);

            var listed = std.crypto.hash.sha2.Sha256.init(.{});
            try hashSortedList(&listed, a, "files", dep.files.items);
            std.mem.reverse([]u8, dep.files.items);
            var reversed = std.crypto.hash.sha2.Sha256.init(.{});
            try hashSortedList(&reversed, a, "files", dep.files.items);
            try std.testing.expectEqual(listed.finalResult(), reversed.finalResult());
        }
    }.body, .{try doc.asMap(null)});
    try std.testing.expect(runs >= 2);
}

test "error-path: sectionPathsAlloc" {
    const qsgate = @import("qsgate");
    const raw = "# table\nnew_files\tpackages/x\n[another form]\nnew_files packages/y\ndemo_files\tLICENSE\ndemo_files\tpackages/demo\r\n";
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, text: []const u8) !void {
            const got = (try sectionPathsAlloc(a, text, "demo_files")).?;
            defer freePathList(a, got);
            if (got.len != 2 or !std.mem.eql(u8, got[1], "packages/demo")) return error.TestUnexpectedResult;
        }
    }.body, .{raw});
    try std.testing.expect(runs >= 2);
    try std.testing.expect((try sectionPathsAlloc(std.testing.allocator, raw, "other_files")) == null);
    for ([_][]const u8{ "demo_files packages/demo\n", "demo_files\n" }) |bad| {
        try std.testing.expectError(error.InvalidQpkPaths, sectionPathsAlloc(std.testing.allocator, bad, "demo_files"));
    }
}

/// Minimal repository file subsets required to build each modular backend plugin from source
/// (`zig build quick<backend> -Doptimize=ReleaseFast`) without importing unrelated packages
/// or the root `quickpack.yaml`.
/// Single owner: `packages/quickpack/qpk-paths.tsv` (generated by
/// `zig build qpk-paths-gen -Dtarget=aarch64-macos -Dprecompile-metal=true -Doptimize=ReleaseFast`).
pub const metal_backend_files = parseQpkPathsSectionComptime(@embedFile("qpk_paths_tsv"), "metal_files");
pub const cuda_backend_files = parseQpkPathsSectionComptime(@embedFile("qpk_paths_tsv"), "cuda_files");
pub const hip_backend_files = parseQpkPathsSectionComptime(@embedFile("qpk_paths_tsv"), "hip_files");
pub const rdna4_backend_files = parseQpkPathsSectionComptime(@embedFile("qpk_paths_tsv"), "rdna4_files");

pub fn backendFilesForKind(kind: backend_catalog.Kind) []const []const u8 {
    return switch (kind) {
        .metal => &metal_backend_files,
        .cuda => &cuda_backend_files,
        .hip => &hip_backend_files,
        .rdna4_hsa => &rdna4_backend_files,
    };
}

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
    try refuseLogin(explicit_name, spec_in);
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
        const nm = if (explicit_name) |en| try a.dupe(u8, en) else try a.dupe(u8, entry.lib_name);
        var dep: DepSpec = .{ .name = nm, .kind = .backend, .source = .github };
        errdefer dep.deinit(a);
        dep.repo = try a.dupe(u8, manifest_schema.QUICKSILVER_GITHUB_SLUG);
        try applyShorthandRef(a, &dep, ref_opt, defaultHostRev());
        for (backendFilesForKind(entry.kind)) |path| {
            const copy = try a.dupe(u8, path);
            errdefer a.free(copy);
            try dep.files.append(a, copy);
        }
        {
            const ep = try a.dupe(u8, entry.shorthand);
            errdefer a.free(ep);
            const lib = try a.dupe(u8, entry.built_library);
            errdefer a.free(lib);
            const symbol = try a.dupe(u8, backend_catalog.PLUGIN_INIT_SYMBOL);
            errdefer a.free(symbol);
            try dep.entrypoints.put(a, ep, .{ .library = lib, .symbol = symbol });
        }
        const build = try std.mem.concat(a, u8, &.{ BACKEND_BUILD_HEAD, entry.lib_name, BACKEND_BUILD_TAIL });
        dep.build_cmd = .{ .direct = .{ .shell = build } };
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
        try applyShorthandRef(a, &dep, ref_opt, defaultRefFor(split.base, "main"));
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
        try applyShorthandRef(a, &dep, ref_opt, defaultRefFor(split.base, "HEAD"));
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

/// The longest dependency name that can get a suffixed slot name within `MAX_SAFE_NAME_LEN`.
pub const MAX_SUFFIXED_BASE_NAME_LEN: usize = MAX_SAFE_NAME_LEN - SLOT_MARKER.len - 24;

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

pub const ArchiveKind = enum {
    source,
    prebuilt,

    pub fn asString(self: ArchiveKind) []const u8 {
        return switch (self) {
            .source => "source",
            .prebuilt => "prebuilt",
        };
    }

    pub fn parse(raw: []const u8) ?ArchiveKind {
        if (std.mem.eql(u8, raw, "source")) return .source;
        if (std.mem.eql(u8, raw, "prebuilt")) return .prebuilt;
        return null;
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
    /// Optional Lock v5 release tag (written only on `qpk lock`/`qpk update`; #1549).
    tag: ?[]u8 = null,
    /// Optional Lock v5 release archive filename (written alongside `archive_sha256`; #1651).
    archive_name: ?[]u8 = null,
    /// Optional Lock v5 release archive kind (`source` or `prebuilt`; #1651).
    archive_kind: ?ArchiveKind = null,
    /// Optional Lock v5 lowercase 64-hex SHA-256 of the downloaded release archive (#1549).
    archive_sha256: ?[]u8 = null,
    adapter: ?[]u8 = null,
    patches: std.ArrayListUnmanaged(LockedPatch) = .empty,
    limits: ?DepLimits = null,
    sha256: []u8,
    /// Independently owned hex digests.
    source_sha256: ?[]u8 = null,
    prepared_sha256: ?[]u8 = null,
    /// True in Lock v5 only when this entry's installed artifact was produced by executing
    /// its `build:` step (so verification uses `.quickpack/.qpk-receipt` rather than `prepared_sha256`).
    built: bool = false,
    /// Incoming dependency edges targeting this slot. Replaces `required_by`, `transitive`,
    /// `request_sha256`, `git_ref`, and `version`.
    edges: std.ArrayListUnmanaged(LockEdge) = .empty,

    pub fn deinit(self: *LockEntry, a: Allocator) void {
        a.free(self.name);
        a.free(self.resolved);
        if (self.subdir) |s| a.free(s);
        if (self.base_identity_sha256) |s| a.free(s);
        if (self.commit) |s| a.free(s);
        if (self.tag) |s| a.free(s);
        if (self.archive_name) |s| a.free(s);
        if (self.archive_sha256) |s| a.free(s);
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
        const tag_d = if (self.tag) |s| try a.dupe(u8, s) else null;
        errdefer if (tag_d) |s| a.free(s);
        const arch_name_d = if (self.archive_name) |s| try a.dupe(u8, s) else null;
        errdefer if (arch_name_d) |s| a.free(s);
        const arch_d = if (self.archive_sha256) |s| try a.dupe(u8, s) else null;
        errdefer if (arch_d) |s| a.free(s);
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
        try edges_d.ensureTotalCapacity(a, self.edges.items.len);
        for (self.edges.items) |*ed| {
            edges_d.appendAssumeCapacity(try ed.clone(a));
        }
        return .{
            .name = name_d,
            .kind = self.kind,
            .source = self.source,
            .resolved = res_d,
            .subdir = sd_d,
            .base_identity_sha256 = base_d,
            .commit = com_d,
            .tag = tag_d,
            .archive_name = arch_name_d,
            .archive_kind = self.archive_kind,
            .archive_sha256 = arch_d,
            .adapter = ad_d,
            .patches = patches_d,
            .limits = self.limits,
            .sha256 = sha_d,
            .source_sha256 = src_sha_d,
            .prepared_sha256 = prep_sha_d,
            .built = self.built,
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

    /// The patches whose files are in the project. A patch that a package declares is in the tree of
    /// that package, which the lock pins, and its content is part of the entry's identity.
    pub fn projectPatches(self: *const LockEntry) []const LockedPatch {
        return if (self.isTransitive()) &.{} else self.patches.items;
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

    /// The address without its login, if it holds one, or held one until `Lockfile.removeLogins`. Otherwise
    /// null. This is the one place that decides it. Such an entry is found by this address, not by its identity.
    pub fn addressAfterLoginAlloc(self: *const LockEntry, a: Allocator) Allocator.Error!?[]u8 {
        if (address.holdsLogin(self.resolved)) return try std.fmt.allocPrint(a, "{f}", .{address.WithoutLogins{ .text = self.resolved }});
        const marked = try self.identityAfterLoginAlloc(a);
        defer a.free(marked);
        return if (std.mem.eql(u8, self.base_identity_sha256 orelse "", marked)) try a.dupe(u8, self.resolved) else null;
    }

    /// The identity that says "this address held a login". Nobody can compute the real one, because the lock
    /// does not have the whole request. No request has this one.
    fn identityAfterLoginAlloc(self: *const LockEntry, a: Allocator) Allocator.Error![]u8 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        hashField(&h, "qpk-address-held-login-v1");
        hashField(&h, self.name);
        hashField(&h, self.resolved);
        return formatBaseIdentity(a, &h.finalResult());
    }

    pub fn slotKey(self: *const LockEntry) ?[32]u8 {
        const base = self.base_identity_sha256 orelse return null;
        return slotKeyDigest(base, self.commit);
    }

    /// The version in `tag`, the tag of an edge of this entry. A release-pinned entry (`tag` equal to the
    /// entry's `tag`, with `archive_sha256`) may use the `package.tag_prefix` of its release, which is not
    /// in `scope_names` (e.g. `qsrv-v0.1.4` for `quickserve`).
    pub fn edgeTagVersion(self: *const LockEntry, tag: []const u8, scope_names: []const []const u8, allow_unscoped: bool) ?semver.ParsedTag {
        if (semver.parseTagVersion(tag, scope_names, allow_unscoped)) |parsed| return parsed;
        const locked_tag = self.tag orelse return null;
        if (self.archive_sha256 == null or !std.mem.eql(u8, locked_tag, tag)) return null;
        const dash_v = std.mem.lastIndexOf(u8, tag, "-v") orelse return null;
        if (dash_v == 0) return null;
        return semver.parseTagVersion(tag, &.{tag[0..dash_v]}, false);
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
            const parsed = self.edgeTagVersion(tag, scope_buf[0..scope_len], self.subdir == null) orelse continue;
            if (best_ver == null or semver.Version.order(parsed.version, best_ver.?) == .gt) {
                best_ver = parsed.version;
            }
        }
        if (best_ver) |bv| {
            return try bv.formatAlloc(a);
        }

        if (st_opt) |st| {
            var opened_pkg = try st.openPackage(self.kind, self.name);
            defer opened_pkg.deinit(st.allocator);
            const pkg = switch (opened_pkg) {
                .ok => |*d| d,
                .missing, .wrong_type, .unreadable => return null,
            };
            var pm = (@import("dep_manifest.zig").installedManifest(a, pkg, self) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return null,
            }) orelse return null;
            defer pm.deinit();
            if (pm.version) |v| {
                if (v.len > 0) return try a.dupe(u8, v);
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
fn validateLockedCommit(entry: *const LockEntry) error{UnpinnedLockEntry}!void {
    switch (entry.source) {
        .github, .git, .hf => {
            const commit = entry.commit orelse return error.UnpinnedLockEntry;
            if (!isFullCommitSha(commit)) return error.UnpinnedLockEntry;
        },
        .url, .path => {},
    }
}

pub const PinError = error{ LegacyDigest, UnsupportedDigestAlgorithm, InvalidLockfile, UnpinnedLockEntry };

/// Single owner for validating an immutable locked dependency pin:
/// requires a `sha256-tree-v2` content digest for every entry AND a full commit SHA for
/// remote sources (`.github`, `.git`, `.hf`). Returns the 64-hex tree digest slice.
/// On Lock v5 `entry.sha256` mirrors `prepared_sha256`; on legacy Lock v4 it holds the v4
/// on-disk `sha256` so read-only `qpk licenses` and `qpk notices` verify v4 built trees cleanly.
/// It prints nothing, because it does not know which file the entry is from. For an entry of
/// `quickpack.lock`, `lock_reader.requirePin` adds the message.
pub fn validateLockedPin(entry: *const LockEntry) PinError![]const u8 {
    const hex = try requireTreeDigestV2(entry.sha256);
    try validateLockedCommit(entry);
    return hex;
}

/// Prints nothing, like `validateLockedPin`.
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
        return error.UnsupportedDigestAlgorithm;
    }
    if (!validDigest(raw)) return error.InvalidLockfile;
    return .{ .algo = .v1_legacy, .hex = raw };
}

pub fn formatTreeDigestV2(a: Allocator, hex: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{s}{s}", .{ TREE_DIGEST_PREFIX, hex });
}

/// Prints nothing, like `validateLockedPin`.
pub fn requireTreeDigestV2(raw: []const u8) error{ LegacyDigest, UnsupportedDigestAlgorithm, InvalidLockfile }![]const u8 {
    const td = try parseTreeDigest(raw);
    if (td.algo != .sha256_tree_v2) return error.LegacyDigest;
    return td.hex;
}

/// Where reading `quickpack.lock` stopped, for the message of `lock_reader.zig`.
pub const LockDiagnostic = struct {
    /// Whose lock it is, and the options of the command, for the commands in a message (#2090).
    invocation: command_text.Invocation,
    /// The line and the key. Line 0: only the entry is known, not the line in it.
    at: qsyaml.Diagnostic = .{},
    /// The first line of the section or the package that was read last.
    entry_line: usize = 0,
    package_buf: [128]u8 = undefined,
    package_len: usize = 0,
    /// The file is from a newer qpk, and a message has said so.
    newer: bool = false,

    /// The package that was read, or null outside of a package.
    pub fn package(self: *const LockDiagnostic) ?[]const u8 {
        return if (self.package_len == 0) null else self.package_buf[0..self.package_len];
    }

    fn enter(self: *LockDiagnostic, line: usize, name: []const u8) void {
        self.entry_line = line;
        self.package_len = @min(name.len, self.package_buf.len);
        @memcpy(self.package_buf[0..self.package_len], name[0..self.package_len]);
    }
};

test "error-path: LockEntry.addressAfterLoginAlloc, LockEntry.identityAfterLoginAlloc" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            const clean = "git+https://host/a.git";
            var entry: LockEntry = .{ .name = @constCast("a"), .kind = .lib, .source = .git, .resolved = @constCast("git+https://key@host/a.git"), .base_identity_sha256 = @constCast("real"), .sha256 = @constCast("") };
            const held = (try entry.addressAfterLoginAlloc(a)).?;
            defer a.free(held);
            try std.testing.expectEqualStrings(clean, held);
            entry.resolved = @constCast(clean);
            try std.testing.expectEqual(@as(?[]u8, null), try entry.addressAfterLoginAlloc(a));
            entry.base_identity_sha256 = try entry.identityAfterLoginAlloc(a);
            defer a.free(entry.base_identity_sha256.?);
            _ = try parseBaseIdentity(entry.base_identity_sha256.?);
            const after = (try entry.addressAfterLoginAlloc(a)).?;
            defer a.free(after);
            try std.testing.expectEqualStrings(clean, after);
            entry.resolved = @constCast("git+https://host/b.git");
            try std.testing.expectEqual(@as(?[]u8, null), try entry.addressAfterLoginAlloc(a));
        }
    }.body, .{});
    try std.testing.expect(runs >= 4);
}

test "error-path: Lockfile.removeLogins" {
    const qsgate = @import("qsgate");
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            var lf = Lockfile.init(a);
            defer lf.deinit();
            for ([_][2][]const u8{ .{ "linux", "git+https://key@host/a.git" }, .{ "macos", "git+ssh://git@host/a.git" } }) |row| {
                var sec = try LockSection.initCopy(a, row[0], "cpu", row[0], "arm64");
                errdefer sec.deinit(a);
                sec.resolution = @splat('0');
                const entry: LockEntry = .{ .name = @constCast("a"), .kind = .lib, .source = .git, .resolved = @constCast(row[1]), .sha256 = @constCast("") };
                try sec.entries.ensureTotalCapacity(a, 1);
                sec.entries.appendAssumeCapacity(try entry.clone(a));
                try lf.sections.append(a, sec);
            }
            try std.testing.expectEqualStrings("a", lf.entryWithLogin().?.name);
            try std.testing.expectEqual(1, try lf.removeLogins());
            try std.testing.expect(lf.entryWithLogin() == null);
            try std.testing.expectEqualStrings("git+https://host/a.git", lf.sections.items[0].entries.items[0].resolved);
            try std.testing.expect(lf.sections.items[0].resolution == null);
            try std.testing.expectEqualStrings("git+ssh://git@host/a.git", lf.sections.items[1].entries.items[0].resolved);
            try std.testing.expect(lf.sections.items[1].resolution != null);
        }
    }.body, .{});
    try std.testing.expect(runs >= 4);
}

const VALUE_NOT_ALLOWED = "this value is not allowed";

/// Makes `diag` point at `key` in `tbl`.
fn notePlace(diag: *qsyaml.Diagnostic, tbl: *const qsyaml.Map, key: []const u8, detail: []const u8) void {
    const span: qsyaml.Span = if (tbl.entries.getIndex(key)) |i| tbl.keySpanAt(i) else .{ .line = tbl.line, .col = tbl.col };
    diag.* = .{ .line = span.line, .col = span.col, .has_key = true, .detail = detail };
    diag.key_len = @min(key.len, diag.key_buf.len);
    @memcpy(diag.key_buf[0..diag.key_len], key[0..diag.key_len]);
}

/// Notes that the value of `key` in `tbl` is wrong, for a value that YAML itself accepts.
fn noteLockValue(diag: *qsyaml.Diagnostic, tbl: *const qsyaml.Map, key: []const u8) void {
    notePlace(diag, tbl, key, VALUE_NOT_ALLOWED);
}

/// The end of a message about a manifest that qpk cannot read: `: line 4, key 'pathh': unknown key`.
/// Nothing if the place is not known.
pub const ManifestPlace = struct {
    at: *const qsyaml.Diagnostic,

    pub fn format(self: ManifestPlace, w: *std.Io.Writer) std.Io.Writer.Error!void {
        if (self.at.line == 0) return;
        try w.print(": line {d}", .{self.at.line});
        if (self.at.keyName()) |key| try w.print(", key '{f}'", .{ScreenText{ .text = key }});
        if (self.at.detail.len > 0) try w.print(": {s}", .{self.at.detail});
    }
};

fn badLockValue(diag: *qsyaml.Diagnostic, tbl: *const qsyaml.Map, key: []const u8) error{InvalidLockfile} {
    noteLockValue(diag, tbl, key);
    return error.InvalidLockfile;
}

fn optionalLockDigest(a: Allocator, tbl: *const qsyaml.Map, key: []const u8, diag: *qsyaml.Diagnostic) !?[]u8 {
    const digest = (tbl.getOptionalString(key, diag) catch return error.InvalidLockfile) orelse return null;
    if (!validDigest(digest)) return badLockValue(diag, tbl, key);
    return try a.dupe(u8, digest);
}

/// Checks the form of the tree digest at `key`, and makes `diag` point there if it is wrong.
fn checkTreeDigest(tbl: *const qsyaml.Map, key: []const u8, digest: []const u8, diag: *qsyaml.Diagnostic) !void {
    _ = parseTreeDigest(digest) catch |err| {
        notePlace(diag, tbl, key, switch (err) {
            error.UnsupportedDigestAlgorithm => "this qpk does not know this kind of digest; if a newer qpk wrote it, update qpk",
            error.InvalidLockfile => VALUE_NOT_ALLOWED,
        });
        return err;
    };
}

fn optionalTreeDigest(a: Allocator, tbl: *const qsyaml.Map, key: []const u8, diag: *qsyaml.Diagnostic) !?[]u8 {
    const digest = (tbl.getOptionalString(key, diag) catch return error.InvalidLockfile) orelse return null;
    try checkTreeDigest(tbl, key, digest, diag);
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

fn hashSortedList(h: *std.crypto.hash.sha2.Sha256, a: Allocator, tag: []const u8, items: []const []u8) Allocator.Error!void {
    if (items.len == 0) return;
    const sorted = try a.dupe([]u8, items);
    defer a.free(sorted);
    std.mem.sort([]u8, sorted, {}, struct {
        fn lessThan(_: void, x: []u8, y: []u8) bool {
            return std.mem.lessThan(u8, x, y);
        }
    }.lessThan);
    hashTaggedU64(h, tag, sorted.len);
    for (sorted) |item| hashField(h, item);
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
        if (spec.build) |*v| v.hashTagged(h, "build");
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
/// - The content of `local_files` is included: two packages can name different files by one path.
/// - `ref_from_default`, `applied_recipe`, and the content digests of the project's own patch files
///   are intentionally excluded: neither `ref_from_default` nor `applied_recipe` changes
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
    if (dep.build_cmd) |*bc| bc.hashTagged(&h, "build");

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
                    if (ed.build_cmd) |*v| v.hashTagged(&h, "build");
                    try hashSortedList(&h, a, "files", ed.files.items);
                    try hashEntrypointMap(&h, a, "entrypoints", &ed.entrypoints);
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

    try hashSortedList(&h, a, "files", dep.files.items);

    if (dep.pinned_files.items.len > 0) {
        const order = try a.alloc(usize, dep.pinned_files.items.len);
        defer a.free(order);
        for (order, 0..) |*slot, i| slot.* = i;
        std.mem.sort(usize, order, dep.pinned_files.items, struct {
            fn lessThan(items: []const PinnedFile, x: usize, y: usize) bool {
                return std.mem.lessThan(u8, items[x].dest, items[y].dest);
            }
        }.lessThan);
        hashTaggedU64(&h, "pinned_files", order.len);
        for (order) |idx| {
            const pf = dep.pinned_files.items[idx];
            hashField(&h, pf.dest);
            hashField(&h, &pf.sha256);
            hashField(&h, pf.source_repo orelse "");
            hashField(&h, pf.source_rev orelse "");
            hashField(&h, pf.source_path orelse "");
        }
    }

    try hashEntrypointMap(&h, a, "entrypoints", &dep.entrypoints);

    if (dep.local_files.items.len > 0) {
        hashTaggedU64(&h, "local_files", dep.local_files.items.len);
        for (dep.local_files.items) |*file| {
            hashField(&h, file.path);
            hashField(&h, &file.sha256);
        }
    }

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

pub const TargetTriple = struct {
    backend: []const u8,
    os: []const u8,
    arch: []const u8,

    pub fn formatKeyAlloc(self: TargetTriple, a: Allocator) Allocator.Error![]u8 {
        return formatSectionKeyAlloc(a, self.backend, self.os, self.arch);
    }
};

pub fn appendUniqueOwnedStr(a: Allocator, list: *std.ArrayListUnmanaged([]u8), value: []const u8) Allocator.Error!void {
    for (list.items) |existing| {
        if (std.mem.eql(u8, existing, value)) return;
    }
    try list.ensureUnusedCapacity(a, 1);
    list.appendAssumeCapacity(try a.dupe(u8, value));
}

pub fn sortOwnedStrings(items: [][]u8) void {
    std.mem.sort([]u8, items, {}, struct {
        fn less(_: void, lhs: []u8, rhs: []u8) bool {
            return std.mem.lessThan(u8, lhs, rhs);
        }
    }.less);
}

/// Formats the canonical Lock v4 section key: `<backend>/<os>/<arch>` (#953).
pub fn formatSectionKeyAlloc(
    a: Allocator,
    backend: []const u8,
    os: []const u8,
    arch: []const u8,
) Allocator.Error![]u8 {
    return std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ backend, os, arch });
}

pub const EarlierV4Info = struct {
    section_count: usize = 0,
    triples: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn deinit(self: *EarlierV4Info, a: Allocator) void {
        for (self.triples.items) |t| a.free(t);
        self.triples.deinit(a);
    }
};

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

const LockFieldFault = struct { field: []const u8, rule: []const u8 };

/// The one table of which fields of a lock entry belong together (#2077). Returns the first field
/// that no version of qpk writes next to the others.
fn lockFieldFault(e: *const LockEntry) ?LockFieldFault {
    const on_github = e.source == .github or (e.source == .git and extractGithubSlug(e.resolved) != null);
    if (e.tag != null and !on_github) return .{ .field = "tag", .rule = "needs a repository on GitHub" };
    if (e.tag == null) {
        const rule = "needs a release `tag`";
        if (e.archive_kind != null) return .{ .field = "archive_kind", .rule = rule };
        if (e.archive_name != null) return .{ .field = "archive_name", .rule = rule };
        if (e.archive_sha256 != null) return .{ .field = "archive_sha256", .rule = rule };
    }
    if (e.archive_kind == .source and e.archive_name == null) {
        return .{ .field = "archive_name", .rule = "is missing, but `archive_kind` is source" };
    }
    const location_fits = switch (e.source) {
        .github => std.mem.startsWith(u8, e.resolved, "git+https://github.com/") and extractGithubSlug(e.resolved) != null,
        .git => std.mem.startsWith(u8, e.resolved, "git+"),
        .hf => std.mem.startsWith(u8, e.resolved, "hf://"),
        .path => std.mem.startsWith(u8, e.resolved, "path:"),
        .url => isSafeGitUrl(e.resolved),
    };
    if (!location_fits) return .{ .field = "resolved", .rule = "is not a location of its `source`" };
    for (e.edges.items) |*edge| {
        if (edge.tag != null and e.source != .github and e.source != .git) {
            return .{ .field = "edges.tag", .rule = "needs the source github or git" };
        }
        const rev = edge.revRef() orelse continue;
        const commit = e.commit orelse continue;
        if (isFullCommitSha(rev) and !std.ascii.eqlIgnoreCase(rev, commit)) {
            return .{ .field = "commit", .rule = "is not the commit that `want` names" };
        }
    }
    return null;
}

const LockEntrySchema = enum { v1_v2, v3, v4, v5 };

fn parsePackagesMap(
    allocator: Allocator,
    pkgs: *const qsyaml.Map,
    schema: LockEntrySchema,
    out_entries: *std.ArrayListUnmanaged(LockEntry),
    lock_diag: *LockDiagnostic,
) !void {
    const diag = &lock_diag.at;
    const section_line = lock_diag.entry_line;
    const is_strict = schema != .v1_v2;
    var it = pkgs.entries.iterator();
    while (it.next()) |kv| {
        const name = kv.key_ptr.*;
        lock_diag.enter(pkgs.keySpanAt(it.index - 1).line, name);
        if (isGitMetadataSegment(name)) return error.GitMetadataPath;
        if (!isSafeName(name)) return error.InvalidName;
        const tbl = kv.value_ptr.asMap(name, diag) catch return error.InvalidLockfile;
        switch (schema) {
            .v5 => tbl.expectOnly(&LOCK_V5_ENTRY_KEYS, diag) catch return error.InvalidLockfile,
            .v4 => tbl.expectOnly(&LOCK_V4_ENTRY_KEYS, diag) catch return error.InvalidLockfile,
            .v3 => tbl.expectOnly(&LOCK_V3_ENTRY_KEYS, diag) catch return error.InvalidLockfile,
            .v1_v2 => tbl.expectOnly(&LOCK_V1_V2_ENTRY_KEYS, diag) catch return error.InvalidLockfile,
        }

        const kind_s = tbl.getString("kind", diag) catch return error.InvalidLockfile;
        const kind = DepKind.fromString(kind_s) orelse return badLockValue(diag, tbl, "kind");
        const src_s = tbl.getString("source", diag) catch return error.InvalidLockfile;
        const source = SourceKind.fromString(src_s) orelse return badLockValue(diag, tbl, "source");
        const n_d = try allocator.dupe(u8, name);
        errdefer allocator.free(n_d);
        const raw_resolved = tbl.getString("resolved", diag) catch return error.InvalidLockfile;
        if (raw_resolved.len == 0) return badLockValue(diag, tbl, "resolved");

        var sd_d: ?[]u8 = null;
        errdefer if (sd_d) |s| allocator.free(s);
        if (tbl.getOptionalString("subdir", diag) catch return error.InvalidSubdir) |sd| {
            if (!isSafeSubdir(sd)) {
                noteLockValue(diag, tbl, "subdir");
                return error.InvalidSubdir;
            }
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
            const bid = tbl.getString("base_identity_sha256", diag) catch return error.InvalidLockfile;
            _ = parseBaseIdentity(bid) catch |err| return if (err == error.InvalidLockfile) badLockValue(diag, tbl, "base_identity_sha256") else err;
            base_id_d = try allocator.dupe(u8, bid);
        }

        var com_d: ?[]u8 = null;
        errdefer if (com_d) |s| allocator.free(s);
        if (tbl.getOptionalString("commit", diag) catch return error.InvalidLockfile) |com_s| {
            com_d = try allocator.dupe(u8, com_s);
        }

        var ad_d: ?[]u8 = null;
        errdefer if (ad_d) |s| allocator.free(s);
        if (tbl.getOptionalString("adapter", diag) catch return error.InvalidLockfile) |ad_s| {
            ad_d = try allocator.dupe(u8, ad_s);
        }

        // Legacy v1/v2/v3 locks may still contain `license:` or `recipe:`; validate scalar type and ignore.
        // Lock v4/v5 refuse both via `LOCK_V4_ENTRY_KEYS` / `LOCK_V5_ENTRY_KEYS` above.
        if (schema != .v4 and schema != .v5) {
            _ = tbl.getOptionalString("license", diag) catch return error.InvalidLockfile;
            _ = tbl.getOptionalString("recipe", diag) catch return error.InvalidLockfile;
        }

        var locked_patches: std.ArrayListUnmanaged(LockedPatch) = .empty;
        errdefer {
            for (locked_patches.items) |*lp| lp.deinit(allocator);
            locked_patches.deinit(allocator);
        }
        if (tbl.getOptionalList("patches", diag) catch return error.InvalidLockfile) |arr| {
            for (arr) |item| {
                const pm = item.asMap("patches", diag) catch return error.InvalidLockfile;
                pm.expectOnly(&LOCK_PATCH_KEYS, diag) catch return error.InvalidLockfile;
                const pp = pm.getString("path", diag) catch return error.InvalidLockfile;
                const safe = if (schema == .v4 or schema == .v5) isSafeSubdir(pp) else isSafePatchSourcePath(pp);
                if (!safe) {
                    std.debug.print("qpk: {s}: the path of a patch of '{s}' is not allowed; rename the patch file, write its new path into quickpack.yaml and into quickpack.lock, and run {f}\n", .{ LOCK_FILE, name, lock_diag.invocation.textOf(&.{.{ .id = .lock }}) });
                    return error.InvalidPatch;
                }
                const ps = pm.getString("sha256", diag) catch return error.InvalidLockfile;
                if (!validDigest(ps)) return badLockValue(diag, pm, "sha256");
                const pp_d = try allocator.dupe(u8, pp);
                errdefer allocator.free(pp_d);
                const ps_d = try allocator.dupe(u8, ps);
                errdefer allocator.free(ps_d);
                try locked_patches.append(allocator, .{ .path = pp_d, .sha256 = ps_d });
            }
        }

        var locked_limits: ?DepLimits = null;
        if (tbl.getOptionalMap("limits", diag) catch return error.InvalidLockfile) |lim_map| {
            locked_limits = parseDepLimitsFromMap(lim_map) catch return badLockValue(diag, tbl, "limits");
        }

        const ip_given = tbl.getString("install_path", diag) catch return error.InvalidLockfile;
        const ip_want = try store.lockInstallPath(allocator, kind, name);
        defer allocator.free(ip_want);
        if (!std.mem.eql(u8, ip_want, ip_given)) return badLockValue(diag, tbl, "install_path");

        const source_digest = try optionalTreeDigest(allocator, tbl, "source_sha256", diag);
        errdefer if (source_digest) |digest| allocator.free(digest);
        var prepared_digest = try optionalTreeDigest(allocator, tbl, "prepared_sha256", diag);
        errdefer if (prepared_digest) |digest| allocator.free(digest);

        const s_d: []u8 = if (schema == .v5) blk_v5: {
            const pd = prepared_digest orelse return error.InvalidLockfile;
            break :blk_v5 try allocator.dupe(u8, pd);
        } else blk_old: {
            const raw_s = tbl.getString("sha256", diag) catch return error.InvalidLockfile;
            try checkTreeDigest(tbl, "sha256", raw_s, diag);
            if (schema == .v4 and prepared_digest == null) {
                prepared_digest = try allocator.dupe(u8, raw_s);
            }
            break :blk_old try allocator.dupe(u8, raw_s);
        };
        errdefer allocator.free(s_d);

        const entry_built: bool = if (schema == .v5)
            (tbl.getOptionalBool("built", diag) catch return error.InvalidLockfile) orelse false
        else
            false;

        const entry_tag: ?[]u8 = if (schema == .v5) blk_tag: {
            const raw_t = tbl.getOptionalString("tag", diag) catch return error.InvalidLockfile;
            if (raw_t) |t| {
                if (t.len == 0 or t.len > 256) return error.InvalidLockfile;
                for (t) |c| {
                    if (c <= 0x20 or c == 0x7f) return error.InvalidLockfile;
                }
                break :blk_tag try allocator.dupe(u8, t);
            }
            break :blk_tag null;
        } else null;
        errdefer if (entry_tag) |t| allocator.free(t);

        const entry_archive_name: ?[]u8 = if (schema == .v5) blk_an: {
            if (tbl.getOptionalString("archive_name", diag) catch return error.InvalidLockfile) |an| {
                if (!isSafeName(an)) return badLockValue(diag, tbl, "archive_name");
                break :blk_an try allocator.dupe(u8, an);
            }
            break :blk_an null;
        } else null;
        errdefer if (entry_archive_name) |an| allocator.free(an);

        const entry_archive_kind: ?ArchiveKind = if (schema == .v5) blk_ak: {
            if (tbl.getOptionalString("archive_kind", diag) catch return error.InvalidLockfile) |ak| {
                break :blk_ak ArchiveKind.parse(ak) orelse return badLockValue(diag, tbl, "archive_kind");
            }
            break :blk_ak null;
        } else null;

        const entry_archive_sha: ?[]u8 = if (schema == .v5)
            try optionalLockDigest(allocator, tbl, "archive_sha256", diag)
        else
            null;
        errdefer if (entry_archive_sha) |d| allocator.free(d);

        var edges: std.ArrayListUnmanaged(LockEdge) = .empty;
        errdefer {
            for (edges.items) |*ed| ed.deinit(allocator);
            edges.deinit(allocator);
        }
        if (is_strict) {
            const edge_arr = tbl.getList("edges", diag) catch return error.InvalidLockfile;
            if (edge_arr.len == 0) return error.InvalidLockfile;
            for (edge_arr) |item| {
                const em = item.asMap("edges", diag) catch return error.InvalidLockfile;
                em.expectOnly(&LOCK_EDGE_KEYS, diag) catch return error.InvalidLockfile;
                const from_s = em.getString("from", diag) catch return error.InvalidLockfile;
                const want_s = em.getString("want", diag) catch return error.InvalidLockfile;
                const tag_opt = em.getOptionalString("tag", diag) catch return error.InvalidLockfile;
                const req_opt = try optionalLockDigest(allocator, em, "request_sha256", diag);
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
            _ = tbl.getOptionalString("version", diag) catch return error.InvalidLockfile;
            const identity = try optionalLockDigest(allocator, tbl, "identity_sha256", diag);
            if (identity) |digest| allocator.free(digest);
            const request = try optionalLockDigest(allocator, tbl, "request_sha256", diag);
            if (request) |digest| allocator.free(digest);
            _ = tbl.getOptionalString("git_ref", diag) catch return error.InvalidLockfile;
            _ = tbl.getOptionalBool("transitive", diag) catch return error.InvalidLockfile;
            if (tbl.getOptionalList("required_by", diag) catch return error.InvalidLockfile) |arr| {
                for (arr) |item| {
                    const rs = item.asString("required_by", diag) catch return error.InvalidLockfile;
                    const from_d = try allocator.dupe(u8, rs);
                    errdefer allocator.free(from_d);
                    const want_d = try allocator.dupe(u8, "head");
                    errdefer allocator.free(want_d);
                    try edges.append(allocator, .{ .from = from_d, .want = want_d });
                }
            }
        }

        const entry: LockEntry = .{
            .name = n_d,
            .kind = kind,
            .source = source,
            .resolved = r_d,
            .subdir = sd_d,
            .base_identity_sha256 = base_id_d,
            .commit = com_d,
            .tag = entry_tag,
            .archive_name = entry_archive_name,
            .archive_kind = entry_archive_kind,
            .archive_sha256 = entry_archive_sha,
            .adapter = ad_d,
            .patches = locked_patches,
            .limits = locked_limits,
            .sha256 = s_d,
            .source_sha256 = source_digest,
            .prepared_sha256 = prepared_digest,
            .built = entry_built,
            .edges = edges,
        };
        if (schema == .v4 or schema == .v5) if (lockFieldFault(&entry)) |fault| {
            noteLockValue(diag, tbl, fault.field);
            diag.detail = fault.rule;
            return error.InvalidLockfile;
        };
        try out_entries.append(allocator, entry);
    }
    // What comes now is about the section again.
    lock_diag.enter(section_line, "");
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
        if (e.tag) |t| {
            try w.print("\n{s}    tag: ", .{base_indent});
            try qsyaml.writeScalar(w, t);
        }
        if (e.archive_name) |an| {
            try w.print("\n{s}    archive_name: ", .{base_indent});
            try qsyaml.writeScalar(w, an);
        }
        if (e.archive_kind) |ak| {
            try w.print("\n{s}    archive_kind: ", .{base_indent});
            try qsyaml.writeScalar(w, ak.asString());
        }
        if (e.archive_sha256) |ash| {
            try w.print("\n{s}    archive_sha256: ", .{base_indent});
            try qsyaml.writeScalar(w, ash);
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
        if (e.source_sha256) |digest| {
            try w.print("\n{s}    source_sha256: ", .{base_indent});
            try qsyaml.writeScalar(w, digest);
        }
        const portable_prepared = e.prepared_sha256 orelse e.sha256;
        try w.print("\n{s}    prepared_sha256: ", .{base_indent});
        try qsyaml.writeScalar(w, portable_prepared);
        if (e.built) {
            try w.print("\n{s}    built: true", .{base_indent});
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
    project_version: ?[]const u8,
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

pub fn generateCitationsForEntries(
    allocator: Allocator,
    io: std.Io,
    st: *const store.Store,
    project_name: []const u8,
    project_version: ?[]const u8,
    manifest_opt: ?*const Manifest,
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
        const dep_opt: ?*const DepSpec = if (manifest_opt) |m| m.findDepConst(e.name) else null;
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
            .citation = if (dep_opt) |d| d.citation else null,
            .bibtex = if (dep_opt) |d| d.bibtex else null,
        };
    }
    return license.generateCitations(allocator, io, st, project_name, project_version, inputs);
}

pub const BuildMode = enum {
    no_build,
    build,

    pub fn asString(self: BuildMode) []const u8 {
        return switch (self) {
            .no_build => "no-build",
            .build => "build",
        };
    }

    pub fn fromString(s: []const u8) ?BuildMode {
        if (std.mem.eql(u8, s, "no-build")) return .no_build;
        if (std.mem.eql(u8, s, "build")) return .build;
        return null;
    }

    pub fn allowsBuilds(self: BuildMode) bool {
        return self == .build;
    }
};

/// Single owner for deciding whether a Lock v5 entry carries `built: true`.
/// A lock entry is `built: true` iff the section allows builds and the package has an
/// effective install-time build command (independent of whether a given machine satisfies
/// the package via a ready-built archive or builds from source, preserving D3 platform-
/// independent lockfiles).
pub fn deriveEntryBuilt(section_mode: BuildMode, has_effective_build: bool, _: bool) bool {
    return section_mode.allowsBuilds() and has_effective_build;
}

pub const LockSection = struct {
    key: []u8,
    backend: []u8,
    os: []u8,
    arch: []u8,
    provided_backends: std.ArrayListUnmanaged([]u8) = .empty,
    build_mode: BuildMode = .no_build,
    resolution: ?[64]u8 = null,
    entries: std.ArrayListUnmanaged(LockEntry) = .empty,

    /// Single owner for reading a lock section's build mode (#1355).
    /// Every writer and verifier calls this instead of guessing from flags or digests.
    pub fn buildMode(self: *const LockSection) BuildMode {
        return self.build_mode;
    }

    pub fn deinit(self: *LockSection, a: Allocator) void {
        a.free(self.key);
        a.free(self.backend);
        a.free(self.os);
        a.free(self.arch);
        for (self.provided_backends.items) |b| a.free(b);
        self.provided_backends.deinit(a);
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
        out.build_mode = self.build_mode;
        out.resolution = self.resolution;
        errdefer out.deinit(a);
        try out.provided_backends.ensureTotalCapacity(a, self.provided_backends.items.len);
        for (self.provided_backends.items) |b| out.provided_backends.appendAssumeCapacity(try a.dupe(u8, b));
        try out.entries.ensureTotalCapacity(a, self.entries.items.len);
        for (self.entries.items) |*e| out.entries.appendAssumeCapacity(try e.clone(a));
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

    /// The installed weight pack that names the weight `name` as its dependency, for example a table
    /// that several packs share. Null if none does.
    pub fn weightPackThatNeeds(self: *const LockSection, name: []const u8) ?[]const u8 {
        const entry = self.findEntry(name) orelse return null;
        if (entry.kind != .weight) return null;
        for (entry.edges.items) |edge| {
            const requester = self.findEntry(edge.from) orelse continue;
            if (requester.kind == .weight) return requester.name;
        }
        return null;
    }

    /// Computes the per-section Lock v4 resolution fingerprint (`"qpk-resolution-v4"`),
    /// binding the serialized manifest (including canonical `target:` predicates), `section_key`,
    /// build mode, recipe/adapter digests, and this section's canonical package graph. For tests: a command
    /// takes `fingerprintOrder`, whose callers zigcheck row QPK-LOCK-4 lists.
    pub fn fingerprint(self: *const LockSection, a: Allocator, m: *const Manifest, builds: bool, recipes: [32]u8) ![64]u8 {
        if (!@import("builtin").is_test) @compileError("only tests may call LockSection.fingerprint");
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
        const project = try m.serializeForFingerprint(a, sort_lists);
        defer a.free(project);
        const packages = try serializeEntriesCanonical(a, self.entries.items);
        defer a.free(packages);
        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        for ([_][]const u8{
            "qpk-resolution-v5",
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
        return prepareInputs(m, struct {
            a: Allocator,
            fd: fsopen.Fd,

            fn recipeSha256(self: @This(), path: []const u8) ![64]u8 {
                var src = patchsrc.readWithMax(self.a, self.fd, path, adapter.adapter_max_bytes) catch |err| switch (err) {
                    patchsrc.Error.OutOfMemory => return error.OutOfMemory,
                    patchsrc.Error.PathEscape => return error.PathEscape,
                    patchsrc.Error.NotRegular => return fsopen.Error.NotRegular,
                    patchsrc.Error.TooLarge => return fsopen.Error.TooLarge,
                    patchsrc.Error.NotFound => return fsopen.Error.NotFound,
                    else => return error.InvalidAdapter,
                };
                defer src.deinit(self.a);
                return src.sha256;
            }
        }{ .a = m.allocator, .fd = project_dir_fd });
    }

    /// `prepareInputsInDir` with the digest of each recipe file from `files.recipeSha256(path)`.
    pub fn prepareInputs(m: *Manifest, files: anytype) ![32]u8 {
        std.mem.sort(DepSpec, m.deps.items, {}, struct {
            fn less(_: void, lhs: DepSpec, rhs: DepSpec) bool {
                return std.mem.lessThan(u8, lhs.name, rhs.name);
            }
        }.less);

        var hash = std.crypto.hash.sha2.Sha256.init(.{});
        for (m.deps.items, 0..) |d, i| {
            if (i > 0 and std.mem.eql(u8, d.name, m.deps.items[i - 1].name)) return error.DuplicateDependency;
            if (d.adapter_recipe) |path| {
                const recipe = try files.recipeSha256(path);
                hash.update(&recipe);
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
        builds: bool,
    };

    /// Pure read-only `"qpk-resolution-v5"` fingerprint check for `self` relative to `project_dir_fd`
    /// (zero `fetcher.zig` / CWD dependencies; shared by `resolution.zig` and `quickpack_lookup`).
    /// Always reads `self.buildMode()` rather than guessing `{false, true}` (#1355).
    pub fn checkFingerprintInDir(
        self: *const LockSection,
        a: Allocator,
        m: *Manifest,
        project_dir_fd: fsopen.Fd,
        fixed_builds: ?bool,
    ) !?SectionFingerprintMatch {
        if (self.resolution == null) return error.IncompleteResolution;
        if (fixed_builds) |fb| {
            if (fb != self.buildMode().allowsBuilds()) return null;
        }
        return self.matchFingerprint(a, m, try prepareInputsInDir(m, project_dir_fd));
    }

    /// Checks `resolution` against `m` and `inputs`, the digest of its recipe files.
    pub fn matchFingerprint(
        self: *const LockSection,
        a: Allocator,
        m: *const Manifest,
        inputs: [32]u8,
    ) !?SectionFingerprintMatch {
        const locked = self.resolution orelse return error.IncompleteResolution;
        const sec_builds = self.buildMode().allowsBuilds();
        for ([_]bool{ true, false }) |sort_lists| {
            const candidate = try self.fingerprintOrder(a, m, sec_builds, inputs, sort_lists);
            if (std.mem.eql(u8, &locked, &candidate)) {
                return .{
                    .expected = candidate,
                    .inputs = inputs,
                    .sort_lists = sort_lists,
                    .builds = sec_builds,
                };
            }
        }
        return null;
    }

    /// Writes the section as it stands in quickpack.lock.
    fn write(self: *const LockSection, a: Allocator, w: *std.Io.Writer) !void {
        try w.writeAll("  ");
        try qsyaml.writeScalar(w, self.key);
        try w.writeAll(":\n    backend: ");
        try qsyaml.writeScalar(w, self.backend);
        try w.writeAll("\n    os: ");
        try qsyaml.writeScalar(w, self.os);
        try w.writeAll("\n    arch: ");
        try qsyaml.writeScalar(w, self.arch);
        try w.writeByte('\n');
        if (self.provided_backends.items.len > 0) {
            try w.writeAll("    provided_backends:\n");
            try writeStringList(w, a, self.provided_backends.items, true);
        }
        try w.print("    build_mode: {s}\n", .{self.buildMode().asString()});
        if (self.resolution) |res| {
            try w.print("    resolution: \"{s}\"\n", .{&res});
        } else {
            try w.writeAll("    resolution: null\n");
        }
        try writePackagesMap(w, a, self.entries.items, "    ");
    }

    /// The digest of the text that qpk writes for this section. Quoting and line ends in the file do
    /// not matter.
    pub fn sha256(self: *const LockSection, a: Allocator) ![64]u8 {
        var aw: std.Io.Writer.Allocating = .init(a);
        defer aw.deinit();
        self.write(a, &aw.writer) catch |err| switch (err) {
            error.WriteFailed => return error.OutOfMemory,
            else => return err,
        };
        return fsopen.sha256BytesHex(aw.written());
    }

    pub fn validate(self: *const LockSection, a: Allocator) !void {
        if (!isSafeEndpointName(self.backend)) return error.InvalidLockfile;
        if (self.os.len == 0 or self.arch.len == 0) return error.InvalidLockfile;
        if (self.resolution) |digest| {
            if (!validDigest(&digest)) return error.InvalidLockfile;
        }
        for (self.provided_backends.items) |b| {
            if (backend_catalog.canonicalBackendName(b) == null) return error.InvalidLockfile;
        }
        const expected_key = try formatSectionKeyAlloc(a, self.backend, self.os, self.arch);
        defer a.free(expected_key);
        if (!std.mem.eql(u8, self.key, expected_key)) return error.InvalidLockfile;
        try validateLockEntries(a, self.entries.items, true);
        if (self.build_mode == .no_build) {
            for (self.entries.items) |*e| {
                if (!e.built) continue;
                std.debug.print(
                    "qpk: invalid lock section '{s}': '{s}' is marked built: true, but the section has build_mode: no-build\n",
                    .{ self.key, e.name },
                );
                return error.InvalidLockfile;
            }
        }
    }

    pub fn generateNotices(
        self: *const LockSection,
        allocator: Allocator,
        io: std.Io,
        st: *const store.Store,
        project_name: []const u8,
        project_version: ?[]const u8,
    ) ![]u8 {
        return generateNoticesForEntries(allocator, io, st, project_name, project_version, self.entries.items);
    }

    pub fn generateNoticesEmpty(
        self: *const LockSection,
        allocator: Allocator,
        io: std.Io,
        project_name: []const u8,
        project_version: ?[]const u8,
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
    /// Set to `1`, `2`, or `3` when parsed from a legacy lockfile; `null` for v4/v5.
    legacy_version: ?u8 = null,
    /// True when parsed from a triple-keyed v4 lockfile (subject to `lock_reader.Policy.v4`).
    v4_lock: bool = false,
    /// Set by `lock_reader` `.rewrite` when dropping sections from an earlier per-device v4 lock.
    earlier_v4_dropped_sections: usize = 0,
    earlier_v4_dropped_triples: std.ArrayListUnmanaged([]u8) = .empty,

    pub fn isLegacy(self: *const Lockfile) bool {
        return self.legacy_version != null;
    }

    /// Whether any section has a package with this name, or a slot with this name.
    pub fn hasPackage(self: *const Lockfile, name: []const u8) bool {
        for (self.sections.items) |*s| if (anyNamed(s.entries.items, name)) return true;
        return anyNamed(self.entries.items, name);
    }

    fn anyNamed(entries: []const LockEntry, name: []const u8) bool {
        for (entries) |*e| {
            if (std.mem.eql(u8, e.name, name) or std.mem.eql(u8, packageBaseName(e.name), name)) return true;
        }
        return false;
    }

    pub fn init(allocator: Allocator) Lockfile {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *Lockfile) void {
        for (self.sections.items) |*s| s.deinit(self.allocator);
        self.sections.deinit(self.allocator);
        for (self.entries.items) |*e| e.deinit(self.allocator);
        self.entries.deinit(self.allocator);
        for (self.earlier_v4_dropped_triples.items) |t| self.allocator.free(t);
        self.earlier_v4_dropped_triples.deinit(self.allocator);
    }

    pub fn clone(self: *const Lockfile, a: Allocator) Allocator.Error!Lockfile {
        var out = Lockfile.init(a);
        errdefer out.deinit();
        out.resolution = self.resolution;
        out.legacy_version = self.legacy_version;
        out.v4_lock = self.v4_lock;
        out.earlier_v4_dropped_sections = self.earlier_v4_dropped_sections;
        try out.earlier_v4_dropped_triples.ensureTotalCapacity(a, self.earlier_v4_dropped_triples.items.len);
        for (self.earlier_v4_dropped_triples.items) |t| {
            out.earlier_v4_dropped_triples.appendAssumeCapacity(try a.dupe(u8, t));
        }
        try out.sections.ensureTotalCapacity(a, self.sections.items.len);
        for (self.sections.items) |*s| {
            out.sections.appendAssumeCapacity(try s.clone(a));
        }
        try out.entries.ensureTotalCapacity(a, self.entries.items.len);
        for (self.entries.items) |*e| {
            out.entries.appendAssumeCapacity(try e.clone(a));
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

    /// The first entry whose address holds a login, or null. An older qpk took such an address. Reading the
    /// lock does not refuse it, because then also `qpk lock` could not keep the other versions.
    pub fn entryWithLogin(self: *const Lockfile) ?*const LockEntry {
        for (self.entries.items) |*e| if (address.holdsLogin(e.resolved)) return e;
        for (self.sections.items) |*sec| for (sec.entries.items) |*e| if (address.holdsLogin(e.resolved)) return e;
        return null;
    }

    /// Takes the logins out of all addresses. A section that changes is no longer complete, because its
    /// `resolution` covered the old address. Its entries get the identity that `addressAfterLoginAlloc`
    /// knows, so that the computer of that section finds its commits later. A slot name with a suffix
    /// covers the identity, so such an entry keeps the old one. Returns the number of changed sections.
    pub fn removeLogins(self: *Lockfile) Allocator.Error!usize {
        var changed: usize = 0;
        for (self.sections.items) |*sec| {
            var found = false;
            for (sec.entries.items) |*e| {
                if (!address.holdsLogin(e.resolved)) continue;
                const clean = (try e.addressAfterLoginAlloc(self.allocator)).?;
                self.allocator.free(e.resolved);
                e.resolved = clean;
                found = true;
                if (std.mem.indexOf(u8, e.name, SLOT_MARKER) != null) continue;
                const id = e.base_identity_sha256 orelse continue;
                e.base_identity_sha256 = try e.identityAfterLoginAlloc(self.allocator);
                self.allocator.free(id);
            }
            if (!found) continue;
            sec.resolution = null;
            changed += 1;
        }
        return changed;
    }

    /// Single selector for Lock v4 sections: exact `(backend, os, arch)` triple match (#953).
    pub fn sectionFor(self: *const Lockfile, triple: TargetTriple) ?*const LockSection {
        for (self.sections.items) |*sec| {
            if (std.ascii.eqlIgnoreCase(sec.backend, triple.backend) and
                std.mem.eql(u8, sec.os, triple.os) and
                std.mem.eql(u8, sec.arch, triple.arch))
            {
                return sec;
            }
        }
        return null;
    }

    /// Returns all Lock v4 sections matching `backend` (case-insensitive), in canonical lock order.
    pub fn sectionsForBackend(self: *const Lockfile, allocator: Allocator, backend: []const u8) Allocator.Error![]const *const LockSection {
        var out: std.ArrayListUnmanaged(*const LockSection) = .empty;
        errdefer out.deinit(allocator);
        for (self.sections.items) |*sec| {
            if (std.ascii.eqlIgnoreCase(sec.backend, backend)) {
                try out.append(allocator, sec);
            }
        }
        return out.toOwnedSlice(allocator);
    }

    /// Returns the working/legacy entries slice only; never falls back to an arbitrary v4 section (#953 §4).
    pub fn defaultEntries(self: *const Lockfile) []const LockEntry {
        return self.entries.items;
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

    pub fn decodeForReader(allocator: Allocator, text: []const u8) !Lockfile {
        var lock_diag: LockDiagnostic = .{ .invocation = .{ .scope = null } };
        return decodeForReaderPolicy(allocator, text, false, &lock_diag);
    }

    /// After an error, `lock_diag` says where reading stopped.
    pub fn decodeForReaderPolicy(allocator: Allocator, text: []const u8, rewrite_earlier_v4: bool, lock_diag: *LockDiagnostic) !Lockfile {
        const diag = &lock_diag.at;
        var doc = qsyaml.parseWithDiag(allocator, text, .{ .max_bytes = lock_max_bytes }, diag) catch |err| {
            return if (err == error.EmptyDocument) error.InvalidLockfile else err;
        };
        defer doc.deinit();

        var lf = Lockfile.init(allocator);
        errdefer lf.deinit();

        const root_map = doc.asMap(diag) catch return error.InvalidLockfile;
        const version = root_map.getInt(i64, "version", diag) catch return error.InvalidLockfile;

        if (version == 5 or version == 4) {
            root_map.expectOnly(&LOCK_V4_ROOT_KEYS, diag) catch return error.InvalidLockfile;
            const secs_map = root_map.getMap("sections", diag) catch return error.InvalidLockfile;

            // Detect earlier per-device v4 locks before `expectOnly` so callers receive
            // `LockFromEarlierQpk` instead of `LockfileMalformed` (#953 §2 / R1).
            if (version == 4) {
                var is_earlier_v4 = false;
                var pre_it = secs_map.entries.iterator();
                while (pre_it.next()) |skv| {
                    const sec_key = skv.key_ptr.*;
                    if (std.mem.indexOfScalar(u8, sec_key, '+') != null) {
                        is_earlier_v4 = true;
                        break;
                    }
                    const stbl = skv.value_ptr.asMap(sec_key, diag) catch return error.InvalidLockfile;
                    for (EARLIER_V4_SECTION_KEYS) |old_key| {
                        if (stbl.get(old_key) != null) {
                            is_earlier_v4 = true;
                            break;
                        }
                    }
                    if (is_earlier_v4) break;
                }
                if (is_earlier_v4) {
                    if (!rewrite_earlier_v4) return error.LockFromEarlierQpk;
                    var count_it = secs_map.entries.iterator();
                    while (count_it.next()) |skv| {
                        lf.earlier_v4_dropped_sections += 1;
                        const sec_key = skv.key_ptr.*;
                        const triple_slice = if (std.mem.indexOfScalar(u8, sec_key, '+')) |plus|
                            sec_key[0..plus]
                        else
                            sec_key;
                        if (triple_slice.len > 0) {
                            try appendUniqueOwnedStr(allocator, &lf.earlier_v4_dropped_triples, triple_slice);
                        }
                    }
                    sortOwnedStrings(lf.earlier_v4_dropped_triples.items);
                    return lf;
                }
                lf.v4_lock = true;
            }

            const entry_schema: LockEntrySchema = if (version == 5) .v5 else .v4;
            const section_keys: []const []const u8 = if (version == 5) &LOCK_V5_SECTION_KEYS else &LOCK_V4_SECTION_KEYS;
            var sit = secs_map.entries.iterator();
            while (sit.next()) |skv| {
                const sec_key = skv.key_ptr.*;
                lock_diag.enter(secs_map.keySpanAt(sit.index - 1).line, "");
                if (sec_key.len == 0) return error.InvalidLockfile;
                const stbl = skv.value_ptr.asMap(sec_key, diag) catch return error.InvalidLockfile;
                stbl.expectOnly(section_keys, diag) catch return error.InvalidLockfile;

                const backend_s = stbl.getString("backend", diag) catch return error.InvalidLockfile;
                const os_s = stbl.getString("os", diag) catch return error.InvalidLockfile;
                const arch_s = stbl.getString("arch", diag) catch return error.InvalidLockfile;

                var sec = try LockSection.initCopy(allocator, sec_key, backend_s, os_s, arch_s);
                errdefer sec.deinit(allocator);

                if (version == 5) {
                    const bm_s = stbl.getString("build_mode", diag) catch return error.InvalidLockfile;
                    sec.build_mode = BuildMode.fromString(bm_s) orelse return badLockValue(diag, stbl, "build_mode");
                }

                if (stbl.getOptionalList("provided_backends", diag) catch return error.InvalidLockfile) |arr| {
                    for (arr) |item| {
                        const bs = item.asString("provided_backends", diag) catch return error.InvalidLockfile;
                        if (backend_catalog.canonicalBackendName(bs) == null) return badLockValue(diag, stbl, "provided_backends");
                        try appendUniqueOwnedStr(allocator, &sec.provided_backends, bs);
                    }
                }
                if (stbl.getNullableString("resolution", diag) catch return error.InvalidLockfile) |digest| {
                    if (!validDigest(digest)) return badLockValue(diag, stbl, "resolution");
                    sec.resolution = digest[0..64].*;
                }
                const pkgs = stbl.getMap("packages", diag) catch return error.InvalidLockfile;
                try parsePackagesMap(allocator, pkgs, entry_schema, &sec.entries, lock_diag);
                try sec.validate(allocator);
                if (lf.findSection(sec.key) != null) return error.InvalidLockfile;
                try lf.sections.append(allocator, sec);
            }
            return lf;
        }

        if (version == 3) {
            root_map.expectOnly(&LOCK_V3_ROOT_KEYS, diag) catch return error.InvalidLockfile;
            if (root_map.getNullableString("resolution", diag) catch return error.InvalidLockfile) |digest| {
                if (!validDigest(digest)) return error.InvalidLockfile;
                lf.resolution = digest[0..64].*;
            }
            lf.legacy_version = 3;
        } else if (version == 2) {
            root_map.expectOnly(&LOCK_V2_ROOT_KEYS, diag) catch return error.InvalidLockfile;
            if (root_map.getNullableString("resolution", diag) catch return error.InvalidLockfile) |digest| {
                if (!validDigest(digest)) return error.InvalidLockfile;
                lf.resolution = digest[0..64].*;
            }
            lf.legacy_version = 2;
        } else if (version == 1) {
            root_map.expectOnly(&LOCK_V1_ROOT_KEYS, diag) catch return error.InvalidLockfile;
            lf.legacy_version = 1;
        } else {
            if (version > LOCK_MAX_VERSION) {
                std.debug.print("qpk: lockfile version {d} requires a newer qpk; upgrade qpk\n", .{version});
                lock_diag.newer = true;
            }
            return badLockValue(diag, root_map, "version");
        }
        const is_v3 = version == 3;
        const pkgs = root_map.getMap("packages", diag) catch return error.InvalidLockfile;
        try parsePackagesMap(allocator, pkgs, if (is_v3) .v3 else .v1_v2, &lf.entries, lock_diag);
        try validateLockEntries(allocator, lf.entries.items, is_v3);
        return lf;
    }

    /// Serializes a Lock v5 multi-section portable YAML document with sections sorted by `key`.
    pub fn serialize(self: *const Lockfile, allocator: Allocator) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;

        try w.writeAll("# Auto-generated by quickpack (qpk). Do not edit manually.\nversion: 5\n");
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
            for (sec.entries.items) |*e| if (lockFieldFault(e)) |fault| {
                std.debug.print("qpk: cannot write {s}: '{s}' of '{s}' {s}\n", .{ LOCK_FILE, fault.field, e.name, fault.rule });
                return error.InvalidLockfile;
            };
            try sec.write(allocator, w);
        }
        return aw.toOwnedSlice();
    }

    /// The text that a command writes into `quickpack.lock`. A command gets it before it changes the
    /// installed files. `LockNotReadBack`: qpk cannot write the lock, or not read it back as the same one.
    /// That is never `InvalidLockfile`, whose advice is about the file on the disk, and that file is good.
    pub fn fileTextAlloc(self: *const Lockfile, allocator: Allocator) ![]u8 {
        const text = self.serialize(allocator) catch |err| return if (err == error.InvalidLockfile) error.LockNotReadBack else err;
        errdefer allocator.free(text);
        var where: LockDiagnostic = .{ .invocation = .{ .scope = null } };
        var back = decodeForReaderPolicy(allocator, text, false, &where) catch |err| {
            if (err == error.OutOfMemory) return error.OutOfMemory;
            std.debug.print("qpk: {s} is not changed: the new one would not be readable (package '{f}': {s})\n", .{ LOCK_FILE, ScreenText{ .text = where.package() orelse "unknown" }, @errorName(err) });
            return error.LockNotReadBack;
        };
        defer back.deinit();
        const again = try back.serialize(allocator);
        defer allocator.free(again);
        if (std.mem.eql(u8, text, again)) return text;
        std.debug.print("qpk: {s} is not changed: the new one would not mean the same (at '{f}')\n", .{ LOCK_FILE, ScreenText{ .text = firstOtherLine(text, again) } });
        return error.LockNotReadBack;
    }

    pub fn generateNotices(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        st: *const store.Store,
        project_name: []const u8,
        project_version: ?[]const u8,
    ) ![]u8 {
        return generateNoticesForEntries(allocator, io, st, project_name, project_version, self.defaultEntries());
    }

    pub fn generateNoticesEmpty(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        project_name: []const u8,
        project_version: ?[]const u8,
    ) ![]u8 {
        _ = io;
        var has_entries = self.entries.items.len != 0;
        if (!has_entries) {
            for (self.sections.items) |*sec| {
                if (sec.entries.items.len != 0) {
                    has_entries = true;
                    break;
                }
            }
        }
        if (has_entries) return error.NotInstalled;
        return license.generateNoticesEmpty(allocator, project_name, project_version);
    }

    pub fn generateCitations(
        self: *const Lockfile,
        allocator: Allocator,
        io: std.Io,
        st: *const store.Store,
        project_name: []const u8,
        project_version: ?[]const u8,
        manifest_opt: ?*const Manifest,
    ) ![]u8 {
        return generateCitationsForEntries(allocator, io, st, project_name, project_version, manifest_opt, self.defaultEntries());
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

test "an error in a manifest names the line and the key (#2090)" {
    const a = std.testing.allocator;
    const head = "package:\n  name: demo\n";
    const sha: [64]u8 = @splat('a');
    for ([_][2][]const u8{
        .{ head ++ "future_field: true\n", ": line 3, key 'future_field': unknown key" },
        .{ head ++ "  licence: MIT\n", ": line 3, key 'licence': unknown key" },
        .{ head ++ "libs:\n  a:\n    pathh: ./a\n", ": line 5, key 'pathh': unknown key" },
        .{ head ++ "libs:\n  a:\n    kind: libz\n", ": line 5, key 'kind': this value is not allowed" },
        .{ head ++ "libs:\n  a:\n    source: gitlab\n", ": line 5, key 'source': this value is not allowed" },
        .{ head ++ "libs:\n  a: path:./a\n  b:\n    path: ./b\n    subdir: ../c\n", ": line 5, key 'b'" },
        // `models:` is read before `libs:`, so the entry in `libs:` is the second one with this name.
        .{ head ++ "libs:\n  a: path:./a\nmodels:\n  a: path:./b\n", ": line 4, key 'a'" },
        .{ head ++ "scripts:\n  build: 123\n", ": line 4, key 'build': this value is not allowed" },
        .{ head ++ "bin:\n  tool: ../tool\n", ": line 4, key 'tool': this name or path is not allowed" },
        .{ head ++ "weights:\n  w:\n    source: hf://acme/w\n    files:\n      ../x: " ++ sha ++ "\n", ": line 7, key '../x'" },
        // After a good file, an error of the entry is not put on that file.
        .{ head ++ "weights:\n  w:\n    source: hf://acme/w\n    files:\n      x: " ++ sha ++ "\n    entrypoints: 1\n", ": line 4, key 'w'" },
        .{ "package:\n  name: 123\n", ": line 2, key 'name': typed plain scalar must be quoted in string field" },
        .{ "package:\n  name: \"a b\"\n", ": line 2, key 'name': this value is not allowed" },
        .{ "package:\n\tname: demo\n", ": line 2: tab in leading indentation" },
        // Its own message says what to do.
        .{ head ++ "toolchain:\n  quicksilver: main\n", "" },
    }) |case| {
        errdefer std.debug.print("manifest:\n{s}", .{case[0]});
        var where: qsyaml.Diagnostic = .{};
        if (Manifest.parseFromYamlAt(a, case[0], &where)) |m| {
            var got = m;
            got.deinit();
            return error.TestUnexpectedResult;
        } else |_| {}
        try std.testing.expectFmt(case[1], "{f}", .{ManifestPlace{ .at = &where }});
    }
}

test "package.tags: a valid list is kept; a list that breaks the rule is refused at the key" {
    const a = std.testing.allocator;
    const head = "package:\n  name: demo\n";
    const ten = "  tags: [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10]\n";
    const len25 = "abcdefghij-klmnopqrst-123";
    comptime std.debug.assert(len25.len == MAX_PACKAGE_TAG_LEN + 1);
    const max_len = len25[0..MAX_PACKAGE_TAG_LEN];

    for ([_]struct { []const u8, []const []const u8 }{
        .{ head ++ "  tags: [llm, text-gen, 3d, \"123\", x]\n", &.{ "llm", "text-gen", "3d", "123", "x" } },
        .{ head ++ "  tags:\n    - cuda\n    - metal\n", &.{ "cuda", "metal" } },
        .{ head ++ ten, &.{ "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9", "t10" } },
        .{ head ++ "  tags: [" ++ max_len ++ "]\n", &.{max_len} },
        .{ head, &.{} },
    }) |case| {
        errdefer std.debug.print("manifest:\n{s}", .{case[0]});
        var m = try Manifest.parseFromYaml(a, case[0]);
        defer m.deinit();
        try std.testing.expectEqual(case[1].len, m.package_tags.items.len);
        for (case[1], m.package_tags.items) |want, got| try std.testing.expectEqualStrings(want, got);
        // The tags change nothing that a lock covers.
        var untagged = try Manifest.parseFromYaml(a, head);
        defer untagged.deinit();
        const covered = try m.serializeForFingerprint(a, true);
        defer a.free(covered);
        const covered_untagged = try untagged.serializeForFingerprint(a, true);
        defer a.free(covered_untagged);
        try std.testing.expectEqualStrings(covered_untagged, covered);
        // A command that rewrites the file keeps them.
        const file = try m.fileTextAlloc(a);
        defer a.free(file);
        var back = try Manifest.parseFromYaml(a, file);
        defer back.deinit();
        try std.testing.expectEqual(case[1].len, back.package_tags.items.len);
        for (case[1], back.package_tags.items) |want, got| try std.testing.expectEqualStrings(want, got);
    }

    const at_tags = ": line 3, key 'tags': this value is not allowed";
    for ([_][2][]const u8{
        .{ head ++ "  tags: [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11]\n", at_tags },
        .{ head ++ "  tags: [llm, LLM]\n", at_tags },
        .{ head ++ "  tags: [Llm]\n", at_tags },
        .{ head ++ "  tags: [" ++ len25 ++ "]\n", at_tags },
        .{ head ++ "  tags: [\"-llm\"]\n", at_tags },
        .{ head ++ "  tags:\n    - -llm\n", at_tags },
        .{ head ++ "  tags: [\"\"]\n", at_tags },
        .{ head ++ "  tags: [text_gen]\n", at_tags },
        .{ head ++ "  tags: [\"text gen\"]\n", at_tags },
        .{ head ++ "  tags: [llm, cuda, llm]\n", at_tags },
        .{ head ++ "  tags: [llm, 7]\n", ": line 3, key 'tags': typed plain scalar must be quoted in string field" },
        .{ head ++ "  tags: [[llm]]\n", ": line 3, key 'tags': expected string scalar" },
        .{ head ++ "  tags: [{llm: x}]\n", ": line 3, key 'tags': expected string scalar" },
        .{ head ++ "  tags: llm\n", ": line 3, key 'tags': expected sequence" },
        // Only under `package:`.
        .{ "tags: [llm]\n", ": line 1, key 'tags': unknown key" },
    }) |case| {
        errdefer std.debug.print("manifest:\n{s}", .{case[0]});
        var where: qsyaml.Diagnostic = .{};
        if (Manifest.parseFromYamlAt(a, case[0], &where)) |m| {
            var got = m;
            got.deinit();
            return error.TestUnexpectedResult;
        } else |err| try std.testing.expectEqual(error.InvalidManifest, err);
        try std.testing.expectFmt(case[1], "{f}", .{ManifestPlace{ .at = &where }});
    }
}

test "a lock entry whose fields do not belong together is refused (#2077)" {
    const a = std.testing.allocator;
    const sha = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const git = "git+https://github.com/acme/demo.git";
    const other_host = "git+ssh://git@example.org/demo.git";
    const commit = "commit: \"abababababababababababababababababababab\"";
    const other_rev = "want: \"rev:cdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcdcd\"";
    const nl = "\n        ";
    const digest = nl ++ "archive_sha256: \"cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc\"";
    const name = nl ++ "archive_name: demo-1.0.0-source.tar.gz";
    const tag = nl ++ "tag: v1.0.0";
    const range = "want: \"^1.0\"";
    const range_tag = range ++ "\n            tag: v1.0.0";
    const Row = struct {
        source: []const u8,
        resolved: []const u8,
        fields: []const u8 = "built: false",
        edge: []const u8 = "want: head",
        /// The field that is refused, or null for a combination that qpk writes, now or before.
        bad: ?[]const u8 = null,
    };
    for ([_]Row{
        .{ .source = "github", .resolved = git, .fields = commit },
        .{ .source = "github", .resolved = git, .fields = commit ++ tag ++ digest, .edge = range_tag },
        .{ .source = "github", .resolved = git, .fields = commit ++ tag ++ digest ++ nl ++ "archive_kind: prebuilt", .edge = range_tag },
        .{ .source = "github", .resolved = git, .fields = commit ++ tag ++ digest ++ nl ++ "archive_kind: prebuilt" ++ nl ++ "archive_name: demo-1.0.0-macos-arm64.tar.gz", .edge = range_tag },
        .{ .source = "github", .resolved = git, .fields = commit ++ tag ++ digest ++ nl ++ "archive_kind: source" ++ name, .edge = range_tag },
        .{ .source = "github", .resolved = git, .fields = commit, .edge = "want: \"rev:abababababababababababababababababababab\"" },
        .{ .source = "github", .resolved = git, .fields = commit, .edge = "want: \"rev:ABABABABABABABABABABABABABABABABABABABAB\"" },
        .{ .source = "github", .resolved = git, .fields = commit, .edge = "want: \"rev:main\"" },
        .{ .source = "git", .resolved = git, .fields = commit ++ tag ++ digest ++ nl ++ "archive_kind: prebuilt", .edge = range_tag },
        .{ .source = "git", .resolved = "git+git@github.com:acme/demo.git", .fields = commit ++ tag ++ digest, .edge = range_tag },
        .{ .source = "git", .resolved = other_host, .fields = commit, .edge = range_tag },
        .{ .source = "hf", .resolved = "hf://acme/demo", .fields = commit },
        .{ .source = "url", .resolved = "https://example.org/demo.tar.gz" },
        .{ .source = "path", .resolved = "path:../demo", .edge = range },
        // Only a tag on GitHub names a release, and only a release has an archive.
        .{ .source = "github", .resolved = git, .fields = commit ++ digest, .bad = "archive_sha256" },
        .{ .source = "github", .resolved = git, .fields = commit ++ name, .bad = "archive_name" },
        .{ .source = "github", .resolved = git, .fields = commit ++ nl ++ "archive_kind: prebuilt", .bad = "archive_kind" },
        .{ .source = "github", .resolved = git, .fields = commit ++ tag ++ digest ++ nl ++ "archive_kind: source", .bad = "archive_name" },
        .{ .source = "git", .resolved = other_host, .fields = commit ++ tag ++ digest, .bad = "tag" },
        .{ .source = "git", .resolved = other_host, .fields = commit ++ digest, .bad = "archive_sha256" },
        .{ .source = "path", .resolved = "path:../demo", .fields = "archive_kind: prebuilt", .bad = "archive_kind" },
        // An edge tag is a Git tag.
        .{ .source = "path", .resolved = "path:../demo", .edge = range_tag, .bad = "edges.tag" },
        .{ .source = "url", .resolved = "https://example.org/demo.tar.gz", .edge = range_tag, .bad = "edges.tag" },
        .{ .source = "hf", .resolved = "hf://acme/demo", .fields = commit, .edge = range_tag, .bad = "edges.tag" },
        // The location has the form of its source.
        .{ .source = "github", .resolved = "hf://acme/demo", .fields = commit, .bad = "resolved" },
        .{ .source = "github", .resolved = "git+https://gitlab.com/acme/demo.git", .fields = commit, .bad = "resolved" },
        .{ .source = "github", .resolved = "git+https://gitlab.com/acme/demo.git", .fields = commit ++ tag ++ digest, .edge = range_tag, .bad = "resolved" },
        .{ .source = "github", .resolved = "git+https://github.com.example.org/acme/demo.git", .fields = commit, .bad = "resolved" },
        .{ .source = "github", .resolved = "git+https://github.com/acme", .fields = commit, .bad = "resolved" },
        .{ .source = "github", .resolved = "git+acme/demo", .fields = commit, .bad = "resolved" },
        .{ .source = "git", .resolved = "path:../demo", .fields = commit, .bad = "resolved" },
        .{ .source = "hf", .resolved = git, .fields = commit, .bad = "resolved" },
        .{ .source = "url", .resolved = "path:../demo", .bad = "resolved" },
        .{ .source = "url", .resolved = git, .bad = "resolved" },
        .{ .source = "path", .resolved = "https://example.org/demo.tar.gz", .bad = "resolved" },
        // A request for one commit is locked to that commit.
        .{ .source = "github", .resolved = git, .fields = commit, .edge = other_rev, .bad = "commit" },
        .{ .source = "hf", .resolved = "hf://acme/demo", .fields = commit, .edge = other_rev, .bad = "commit" },
    }) |row| {
        const text = try std.fmt.allocPrint(a,
            \\version: 5
            \\sections:
            \\  cpu/linux/x86_64:
            \\    backend: cpu
            \\    os: linux
            \\    arch: x86_64
            \\    build_mode: no-build
            \\    resolution: null
            \\    packages:
            \\      demo:
            \\        kind: libs
            \\        install_path: .quickpack/libs/demo
            \\        base_identity_sha256: "qpk-base-inputs-v1:{s}"
            \\        prepared_sha256: "sha256-tree-v2:{s}"
            \\        source: {s}
            \\        resolved: "{s}"
            \\        {s}
            \\        edges:
            \\          - from: "root:app"
            \\            {s}
            \\
        , .{ sha, sha, row.source, row.resolved, row.fields, row.edge });
        defer a.free(text);
        errdefer std.debug.print("lock:\n{s}", .{text});
        const bad = row.bad orelse {
            var lf = try Lockfile.decodeForReader(a, text);
            lf.deinit();
            continue;
        };
        var where: LockDiagnostic = .{ .invocation = .{ .scope = null } };
        try std.testing.expectError(error.InvalidLockfile, Lockfile.decodeForReaderPolicy(a, text, false, &where));
        try std.testing.expectEqualStrings(bad, where.at.keyName().?);
        try std.testing.expectEqualStrings("demo", where.package().?);
        try std.testing.expect(where.at.line > 0);
    }
}

test "error-path: Lockfile.fileTextAlloc" {
    const text = "version: 5\nsections:\n  cpu/linux/x86_64:\n    backend: cpu\n    os: linux\n    arch: x86_64\n    build_mode: no-build\n    resolution: null\n    packages:\n" ++
        "      demo:\n        kind: libs\n        install_path: .quickpack/libs/demo\n        base_identity_sha256: \"" ++ test_oom_base_id ++ "\"\n        prepared_sha256: \"sha256-tree-v2:" ++ test_oom_sha ++ "\"\n" ++
        "        source: github\n        resolved: \"git+https://github.com/acme/demo.git\"\n        commit: 0123456789abcdef0123456789abcdef01234567\n        tag: v1.0.0\n        edges:\n          - from: \"root:app\"\n            want: head\n";
    const gpa = std.testing.allocator;
    var lf = try Lockfile.decodeForReader(gpa, text);
    defer lf.deinit();
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator, one: *const Lockfile) !void {
            a.free(try Lockfile.fileTextAlloc(one, a));
        }
    }.body, .{&lf});
    try std.testing.expect(runs >= 2);

    // Tags that the writer takes and the reader refuses (#2362).
    const long: [257]u8 = @splat('v');
    for ([_][]const u8{ &long, "v1 0" }) |tag| {
        try setOptDup(gpa, &lf.sections.items[0].entries.items[0].tag, tag);
        gpa.free(try lf.serialize(gpa));
        try std.testing.expectError(error.LockNotReadBack, lf.fileTextAlloc(gpa));
    }
    // A section that the writer itself refuses.
    lf.sections.items[0].resolution = @splat('x');
    try std.testing.expectError(error.InvalidLockfile, lf.serialize(gpa));
    try std.testing.expectError(error.LockNotReadBack, lf.fileTextAlloc(gpa));
    try std.testing.expectEqualStrings("b", firstOtherLine("a\n  b\nc", "a\n  x\nc"));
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

    const empty_v5_bytes = try v1.serialize(a);
    defer a.free(empty_v5_bytes);
    try std.testing.expectEqualStrings(
        "# Auto-generated by quickpack (qpk). Do not edit manually.\nversion: 5\nsections: {}\n",
        empty_v5_bytes,
    );
    var parsed_v5 = try Lockfile.decodeForReader(a, empty_v5_bytes);
    defer parsed_v5.deinit();
    try std.testing.expect(!parsed_v5.isLegacy());
    try std.testing.expect(!parsed_v5.v4_lock);
    try std.testing.expectEqual(@as(usize, 0), parsed_v5.sections.items.len);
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
    sec.build_mode = .build;
    sec.resolution = try sec.fingerprint(a, &m, true, recipes);
    const bytes = try lf.serialize(a);
    defer a.free(bytes);
    try std.testing.expect(std.mem.indexOf(u8, bytes, "\n    build_mode: build\n") != null);
    var parsed = try Lockfile.decodeForReader(a, bytes);
    defer parsed.deinit();
    const again = try parsed.serialize(a);
    defer a.free(again);
    try std.testing.expectEqualStrings(bytes, again);
    const psec = parsed.findSection("metal/macos/arm64").?;
    try std.testing.expectEqual(BuildMode.build, psec.buildMode());
    const same = try psec.fingerprint(a, &m, true, recipes);
    const skipped = try psec.fingerprint(a, &m, false, recipes);
    try std.testing.expectEqualStrings(&psec.resolution.?, &same);
    try std.testing.expect(!std.mem.eql(u8, &same, &skipped));
    // Lock v5 requires valid `build_mode: build | no-build` on every section (#1355).
    const v5_missing_bm =
        \\version: 5
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    resolution: null
        \\    packages: {}
        \\
    ;
    try std.testing.expectError(error.InvalidLockfile, Lockfile.decodeForReader(a, v5_missing_bm));
    const v5_bad_bm =
        \\version: 5
        \\sections:
        \\  metal/macos/arm64:
        \\    backend: metal
        \\    os: macos
        \\    arch: arm64
        \\    build_mode: maybe
        \\    resolution: null
        \\    packages: {}
        \\
    ;
    try std.testing.expectError(error.InvalidLockfile, Lockfile.decodeForReader(a, v5_bad_bm));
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
    // All four v4 fixtures normalize to v5 (`prepared_sha256` always populated, `sha256:` omitted).
    for ([_][]const u8{ base, with_source, prepared_only, with_both }, 0..) |fixture, i| {
        var lf = try Lockfile.decodeForReader(a, fixture);
        defer lf.deinit();
        try std.testing.expect(lf.v4_lock);
        const bytes = try lf.serialize(a);
        defer a.free(bytes);
        try std.testing.expect(std.mem.indexOf(u8, bytes, "\n        sha256:") == null);
        var parsed = try Lockfile.decodeForReader(a, bytes);
        defer parsed.deinit();
        try std.testing.expect(!parsed.v4_lock);
        const entry = parsed.sections.items[0].findEntry("demo").?;
        try std.testing.expectEqualStrings(if (i == 1 or i == 3) want_src else "", entry.source_sha256 orelse "");
        try std.testing.expectEqualStrings(want_prep, entry.prepared_sha256 orelse "");
        const again = try parsed.serialize(a);
        defer a.free(again);
        try std.testing.expectEqualStrings(bytes, again);
        if (entry.prepared_sha256) |digest| {
            digest[TREE_DIGEST_PREFIX.len] = 'x';
            try std.testing.expectError(error.InvalidLockfile, parsed.serialize(a));
        }
    }
    // Lock v5 explicitly rejects legacy post-build `sha256:` key and missing `prepared_sha256:`.
    const v5_with_sha =
        "version: 5\nsections:\n  metal/macos/arm64:\n    backend: metal\n    os: macos\n    arch: arm64\n    build_mode: no-build\n    resolution: null\n    packages:\n      demo:\n        kind: libs\n        source: path\n        resolved: path:upstream\n        base_identity_sha256: \"" ++ base_id ++ "\"\n        install_path: .quickpack/libs/demo\n        sha256: \"sha256-tree-v2:" ++ prepared ++ "\"\n        prepared_sha256: \"sha256-tree-v2:" ++ prepared ++ "\"\n        edges:\n          - from: \"root:app\"\n            want: head\n";
    try std.testing.expectError(error.InvalidLockfile, Lockfile.decodeForReader(a, v5_with_sha));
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
    try std.testing.expectEqualStrings(prepared, try requireTreeDigestV2(v2_hex));
    try std.testing.expectError(error.LegacyDigest, requireTreeDigestV2(prepared));
    try std.testing.expectError(error.LegacyDigest, requireTreeDigestV2("sha256-tree-v1:" ++ prepared));
    try std.testing.expectError(error.UnsupportedDigestAlgorithm, parseTreeDigest("sha256-tree-v9:" ++ prepared));
    const bad_algo_lock =
        "version: 4\nsections:\n  metal/macos/arm64:\n    backend: metal\n    os: macos\n    arch: arm64\n    resolution: null\n    packages:\n      demo:\n        kind: libs\n        source: path\n        resolved: path:upstream\n        base_identity_sha256: \"" ++ base_id ++ "\"\n        install_path: .quickpack/libs/demo\n        sha256: \"sha256-tree-v9:" ++ prepared ++ "\"\n        edges:\n          - from: \"root:app\"\n            want: head\n";
    // The reader knows the file, so only the place comes from here.
    var where: LockDiagnostic = .{ .invocation = .{ .scope = null } };
    try std.testing.expectError(error.UnsupportedDigestAlgorithm, Lockfile.decodeForReaderPolicy(a, bad_algo_lock, false, &where));
    try std.testing.expectEqualStrings("sha256", where.at.keyName().?);
    try std.testing.expectEqualStrings("this qpk does not know this kind of digest; if a newer qpk wrote it, update qpk", where.at.detail);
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

test "error-path: envIdent, Manifest.addDep" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    for ([_][]const u8{
        "libs:\n  foo-bar: path:../a\n  foo_bar: path:../b\n",
        "libs:\n  Foo: path:../a\n  foo: path:../b\n",
        // QPK_ENTRY_FOO_BAR_LIB has no kind in it.
        "libs:\n  foo-bar: path:../a\nkernels:\n  foo.bar: path:../b\n",
        // `cuda` also covers `cuda-sm86`.
        "libs:\n  foo-bar:\n    source: path\n    path: ../a\n    endpoints: [cuda]\n" ++
            "  foo_bar:\n    source: path\n    path: ../b\n    endpoints: [metal, cuda-sm86]\n",
    }) |bad| {
        try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(gpa, bad));
    }
    // No endpoint installs both of these.
    const apart = "libs:\n  foo-bar:\n    source: path\n    path: ../a\n    endpoints: [cuda]\n" ++
        "  foo_bar:\n    source: path\n    path: ../b\n    endpoints: [metal]\n";
    const runs = try qsgate.run(struct {
        fn check(a: Allocator, text: []const u8) !void {
            var m = try Manifest.parseFromYaml(a, text);
            defer m.deinit();
            {
                var dep = try parseShorthandSpec(a, "path:../c", "other", .lib);
                errdefer dep.deinit(a);
                try m.addDep(a, dep);
            }
            try std.testing.expectEqual(@as(usize, 3), m.deps.items.len);
            const ident = try envIdent(a, "foo-Bar.2");
            defer a.free(ident);
            try std.testing.expectEqualStrings("FOO_BAR_2", ident);
        }
    }.check, .{apart});
    try std.testing.expect(runs >= 2);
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

const test_oom_sha = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
const test_oom_base_id = BASE_INPUTS_PREFIX ++ test_oom_sha;
const test_oom_lock_yaml =
    \\version: 4
    \\sections:
    \\  metal/macos/arm64:
    \\    backend: metal
    \\    os: macos
    \\    arch: arm64
    \\    provided_backends:
    \\      - cpu
    \\      - metal
    \\    resolution: null
    \\    packages:
    \\      parent_a:
    \\        kind: libs
    \\        source: path
    \\        resolved: path:upstream/parent_a
    \\        base_identity_sha256: "
++ test_oom_base_id ++
    \\"
    \\        install_path: .quickpack/libs/parent_a
    \\        sha256: "sha256-tree-v2:
++ test_oom_sha ++
    \\"
    \\        edges:
    \\          - from: "root:app"
    \\            want: head
    \\      demo:
    \\        kind: libs
    \\        source: path
    \\        resolved: path:upstream
    \\        base_identity_sha256: "
++ test_oom_base_id ++
    \\"
    \\        install_path: .quickpack/libs/demo
    \\        sha256: "sha256-tree-v2:
++ test_oom_sha ++
    \\"
    \\        edges:
    \\          - from: "root:app"
    \\            want: head
    \\          - from: "parent_a"
    \\            want: "^1.0.0"
    \\
;

fn populateTestOomLockFixture(gpa: Allocator, lf: *Lockfile) !void {
    try lf.earlier_v4_dropped_triples.append(gpa, try gpa.dupe(u8, "cuda/linux/x86_64"));
    try lf.entries.append(gpa, try lf.sections.items[0].entries.items[0].clone(gpa));
    try lf.entries.append(gpa, try lf.sections.items[0].entries.items[1].clone(gpa));
}

test "error-path: LockEntry.clone" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var lf = try Lockfile.decodeForReader(gpa, test_oom_lock_yaml);
    defer lf.deinit();
    try populateTestOomLockFixture(gpa, &lf);
    {
        var baseline = try LockEntry.clone(&lf.sections.items[0].entries.items[1], gpa);
        baseline.deinit(gpa);
    }
    const runs = try qsgate.run(struct {
        fn cloneEntry(a: Allocator, entry: *const LockEntry) !void {
            var c = try LockEntry.clone(entry, a);
            c.deinit(a);
        }
    }.cloneEntry, .{&lf.sections.items[0].entries.items[1]});
    try std.testing.expect(runs >= 2);
}

test "the digest of a lock section covers each field, and not how the file is written (#2077)" {
    const a = std.testing.allocator;
    var lf = try Lockfile.decodeForReader(a, test_oom_lock_yaml);
    defer lf.deinit();
    const sec = &lf.sections.items[0];
    const digest = try sec.sha256(a);

    const text = try lf.serialize(a);
    defer a.free(text);
    const section_text = text[std.mem.indexOf(u8, text, "  metal/macos/arm64:").?..];
    try std.testing.expectEqualStrings(&fsopen.sha256BytesHex(section_text), &digest);

    const crlf = try std.mem.replaceOwned(u8, a, text, "\n", "\r\n");
    defer a.free(crlf);
    const quoted = try std.mem.replaceOwned(u8, a, text, "backend: metal", "backend: 'metal'");
    defer a.free(quoted);
    try std.testing.expect(!std.mem.eql(u8, text, quoted));
    for ([_][]const u8{ text, crlf, quoted }) |same| {
        var again = try Lockfile.decodeForReader(a, same);
        defer again.deinit();
        try std.testing.expectEqualStrings(&digest, &try again.sections.items[0].sha256(a));
    }

    const other = "resolution: \"" ++ test_oom_sha ++ "\"";
    for ([_][2][]const u8{
        .{ "      - cpu\n", "" },
        .{ "build_mode: no-build", "build_mode: build" },
        .{ "resolution: null", other },
        .{ "path:upstream/parent_a", "path:upstream/parent_b" },
    }) |edit| {
        const changed = try std.mem.replaceOwned(u8, a, text, edit[0], edit[1]);
        defer a.free(changed);
        try std.testing.expect(!std.mem.eql(u8, text, changed));
        var edited = try Lockfile.decodeForReader(a, changed);
        defer edited.deinit();
        try std.testing.expect(!std.mem.eql(u8, &digest, &try edited.sections.items[0].sha256(a)));
    }
}

test "resolution covers each key of a lock section, except provided_backends (#2077)" {
    const a = std.testing.allocator;
    const text = "version: 5\nsections:\n  metal/macos/arm64:\n    backend: metal\n    os: macos\n    arch: arm64\n" ++
        "    provided_backends: [metal]\n    build_mode: build\n    resolution: \"" ++ test_oom_sha ++ "\"\n    packages:\n" ++
        "      demo:\n        kind: libs\n        source: github\n        resolved: \"git+https://github.com/acme/demo.git\"\n" ++
        "        subdir: one\n        base_identity_sha256: \"" ++ test_oom_base_id ++ "\"\n" ++
        "        commit: \"abababababababababababababababababababab\"\n        tag: v1.0.0\n" ++
        "        archive_name: demo.tar.gz\n        archive_kind: source\n        archive_sha256: \"" ++ test_oom_sha ++ "\"\n" ++
        "        adapter: overlay\n        patches:\n          - path: fix.patch\n            sha256: \"" ++ test_oom_sha ++ "\"\n" ++
        "        limits:\n          entries: 10\n          bytes: 1000\n        install_path: .quickpack/libs/demo\n" ++
        "        source_sha256: \"sha256-tree-v2:" ++ test_oom_sha ++ "\"\n" ++
        "        prepared_sha256: \"sha256-tree-v2:" ++ test_oom_sha ++ "\"\n        built: true\n" ++
        "        edges:\n          - from: \"root:app\"\n            want: \"^1.0\"\n            tag: v1.0.0\n" ++
        "            request_sha256: \"" ++ test_oom_sha ++ "\"\n";
    var m = try Manifest.parseFromYaml(a, "package:\n  name: app\n");
    defer m.deinit();
    const Lock = struct {
        fn proven(yaml: []const u8, project: *const Manifest) !bool {
            var lf = Lockfile.decodeForReader(std.testing.allocator, yaml) catch |err| switch (err) {
                error.OutOfMemory => return error.OutOfMemory,
                else => return false,
            };
            defer lf.deinit();
            const sec = &lf.sections.items[0];
            if (sec.resolution == null) return false;
            return try sec.matchFingerprint(std.testing.allocator, project, @splat(0)) != null;
        }
    };
    var unsealed = try Lockfile.decodeForReader(a, text);
    defer unsealed.deinit();
    const resolution = try unsealed.sections.items[0].fingerprint(a, &m, true, @splat(0));
    const old_resolution = "resolution: \"" ++ test_oom_sha;
    const new_resolution = try std.mem.concat(a, u8, &.{ "resolution: \"", &resolution });
    defer a.free(new_resolution);
    const sealed = try std.mem.replaceOwned(u8, a, text, old_resolution, new_resolution);
    defer a.free(sealed);
    try std.testing.expect(try Lock.proven(sealed, &m));

    const Edit = struct { key: []const u8, old: []const u8, new: []const u8 };
    const edits = [_]Edit{
        .{ .key = "backend", .old = "    backend: metal", .new = "    backend: cpu" },
        .{ .key = "os", .old = "os: macos", .new = "os: linux" },
        .{ .key = "arch", .old = "arch: arm64", .new = "arch: x86_64" },
        .{ .key = "provided_backends", .old = "[metal]", .new = "[cpu]" },
        .{ .key = "build_mode", .old = "build_mode: build", .new = "build_mode: no-build" },
        .{ .key = "resolution", .old = "resolution: \"", .new = "resolution: null # \"" },
        .{ .key = "packages", .old = "demo", .new = "other" },
        .{ .key = "kind", .old = " kind: libs", .new = " kind: kernels" },
        .{ .key = "source", .old = " source: github", .new = " source: git" },
        .{ .key = "resolved", .old = "acme/demo.git", .new = "acme/fork.git" },
        .{ .key = "subdir", .old = "subdir: one", .new = "subdir: two" },
        .{ .key = "base_identity_sha256", .old = test_oom_base_id, .new = BASE_INPUTS_PREFIX ++ "1" ++ test_oom_sha[1..] },
        .{ .key = "commit", .old = "commit: \"a", .new = "commit: \"b" },
        .{ .key = "tag", .old = "        tag: v1.0.0\n        archive", .new = "        tag: v1.0.1\n        archive" },
        .{ .key = "archive_name", .old = "archive_name: demo", .new = "archive_name: other" },
        .{ .key = "archive_kind", .old = "archive_kind: source", .new = "archive_kind: prebuilt" },
        .{ .key = "archive_sha256", .old = "archive_sha256: \"0", .new = "archive_sha256: \"1" },
        .{ .key = "adapter", .old = "adapter: overlay", .new = "adapter: recipe" },
        .{ .key = "patches", .old = "        patches:\n          - path: fix.patch\n            sha256: \"" ++ test_oom_sha ++ "\"\n", .new = "" },
        .{ .key = "path", .old = " path: fix.patch", .new = " path: other.patch" },
        .{ .key = "sha256", .old = " sha256: \"0", .new = " sha256: \"1" },
        .{ .key = "limits", .old = "entries: 10", .new = "entries: 11" },
        .{ .key = "limits", .old = "bytes: 1000", .new = "bytes: 1001" },
        .{ .key = "install_path", .old = ".quickpack/libs/demo", .new = ".quickpack/libs/other" },
        .{ .key = "source_sha256", .old = "source_sha256: \"sha256-tree-v2:0", .new = "source_sha256: \"sha256-tree-v2:1" },
        .{ .key = "prepared_sha256", .old = "prepared_sha256: \"sha256-tree-v2:0", .new = "prepared_sha256: \"sha256-tree-v2:1" },
        .{ .key = "built", .old = "built: true", .new = "built: false" },
        .{ .key = "edges", .old = "            tag: v1.0.0\n", .new = "" },
        .{ .key = "from", .old = "root:app", .new = "root:other" },
        .{ .key = "want", .old = "want: \"^1.0\"", .new = "want: \"^1.1\"" },
        .{ .key = "request_sha256", .old = "request_sha256: \"0", .new = "request_sha256: \"1" },
    };
    for (edits) |edit| {
        errdefer std.debug.print("lock key: {s}\n", .{edit.key});
        const changed = try std.mem.replaceOwned(u8, a, sealed, edit.old, edit.new);
        defer a.free(changed);
        try std.testing.expect(!std.mem.eql(u8, sealed, changed));
        const covered = !std.mem.eql(u8, edit.key, "provided_backends");
        try std.testing.expectEqual(!covered, try Lock.proven(changed, &m));
    }
    inline for (.{ LOCK_V5_SECTION_KEYS, LOCK_V5_ENTRY_KEYS, LOCK_EDGE_KEYS, LOCK_PATCH_KEYS }) |keys| {
        for (keys) |key| {
            errdefer std.debug.print("lock key without a row: {s}\n", .{key});
            try std.testing.expect(for (edits) |edit| {
                if (std.mem.eql(u8, edit.key, key)) break true;
            } else false);
        }
    }
}

test "error-path: LockSection.write, LockSection.sha256, LockSection.prepareInputsInDir, LockSection.matchFingerprint" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "dep.yaml", .data = "one\n" });
    const path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer gpa.free(path);
    var dir = try fsopen.openDir(gpa, fsopen.CWD, path, .{ .source = .typed, .max_bytes = 0 });
    defer dir.close();
    var lf = try Lockfile.decodeForReader(gpa, test_oom_lock_yaml);
    defer lf.deinit();
    lf.sections.items[0].resolution = @splat('0');
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, sec: *const LockSection, fd: fsopen.Fd) !void {
            var aw: std.Io.Writer.Allocating = .init(a);
            defer aw.deinit();
            try LockSection.write(sec, a, &aw.writer);
            try std.testing.expectEqualStrings(&fsopen.sha256BytesHex(aw.written()), &try LockSection.sha256(sec, a));
            var m = try Manifest.parseFromYaml(a, "libs:\n  dep:\n    source: path\n    path: ../dep\n    adapter: dep.yaml\n");
            defer m.deinit();
            const inputs = try LockSection.prepareInputsInDir(&m, fd);
            try std.testing.expect(try LockSection.matchFingerprint(sec, a, &m, inputs) == null);
        }
    }.body, .{ &lf.sections.items[0], dir.fd });
    try std.testing.expect(runs >= 2);
}

test "error-path: LockSection.clone" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var lf = try Lockfile.decodeForReader(gpa, test_oom_lock_yaml);
    defer lf.deinit();
    try populateTestOomLockFixture(gpa, &lf);
    {
        var baseline = try LockSection.clone(&lf.sections.items[0], gpa);
        baseline.deinit(gpa);
    }
    const runs = try qsgate.run(struct {
        fn cloneSection(a: Allocator, sec: *const LockSection) !void {
            var c = try LockSection.clone(sec, a);
            c.deinit(a);
        }
    }.cloneSection, .{&lf.sections.items[0]});
    try std.testing.expect(runs >= 2);
}

test "error-path: Lockfile.clone" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var lf = try Lockfile.decodeForReader(gpa, test_oom_lock_yaml);
    defer lf.deinit();
    try populateTestOomLockFixture(gpa, &lf);
    {
        var baseline = try Lockfile.clone(&lf, gpa);
        baseline.deinit();
    }
    const runs = try qsgate.run(struct {
        fn cloneLockfile(a: Allocator, src: *const Lockfile) !void {
            var c = try Lockfile.clone(src, a);
            c.deinit();
        }
    }.cloneLockfile, .{&lf});
    try std.testing.expect(runs >= 2);
}

test "error-path: appendUniqueOwnedStr" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    {
        var base: std.ArrayListUnmanaged([]u8) = .empty;
        defer {
            for (base.items) |s| gpa.free(s);
            base.deinit(gpa);
        }
        try appendUniqueOwnedStr(gpa, &base, "alpha");
        try appendUniqueOwnedStr(gpa, &base, "beta");
        try appendUniqueOwnedStr(gpa, &base, "gamma");
        try std.testing.expectEqual(@as(usize, 3), base.items.len);
    }
    const runs = try qsgate.run(struct {
        fn appendStr(a: Allocator) !void {
            var list: std.ArrayListUnmanaged([]u8) = .empty;
            defer {
                for (list.items) |s| a.free(s);
                list.deinit(a);
            }
            try appendUniqueOwnedStr(a, &list, "alpha");
            try appendUniqueOwnedStr(a, &list, "beta");
            try appendUniqueOwnedStr(a, &list, "gamma");
        }
    }.appendStr, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: Manifest.providedBackendsAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var m = try Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: oom-app
        \\  version: 0.1.0
        \\entrypoints:
        \\  metal:
        \\    library: lib/m.dylib
        \\  cuda:
        \\    library: lib/c.so
        \\  cpu:
        \\    library: lib/cpu.so
        \\
    );
    defer m.deinit();
    {
        const base = try Manifest.providedBackendsAlloc(&m, gpa);
        defer {
            for (base) |item| gpa.free(item);
            if (base.len > 0) gpa.free(base);
        }
        try std.testing.expectEqual(@as(usize, 3), base.len);
    }
    const runs = try qsgate.run(struct {
        fn providedBackends(a: Allocator, man: *const Manifest) !void {
            const list = try Manifest.providedBackendsAlloc(man, a);
            defer {
                for (list) |item| a.free(item);
                if (list.len > 0) a.free(list);
            }
        }
    }.providedBackends, .{&m});
    try std.testing.expect(runs >= 2);
}

test "error-path: Manifest.parseFromYaml, Manifest.parseFromYamlAt, Manifest.parseGenerated, Manifest.parse" {
    const qsgate = @import("qsgate");
    const text = "package:\n  name: app\nlibs:\n  dep:\n    source: github\n    repo: acme/dep\n    files_from: packages/demo\n    patches: [fix.patch]\n";
    var refused: qsyaml.Diagnostic = .{};
    try std.testing.expectError(error.InvalidManifest, Manifest.parse(std.testing.allocator, text, &DEP_KEYS, &refused));
    const runs = try qsgate.run(struct {
        fn body(a: Allocator, yaml: []const u8) !void {
            var m = try Manifest.parseGenerated(a, yaml);
            defer m.deinit();
            try std.testing.expectEqualStrings("packages/demo", m.deps.items[0].files_from.?);
            var where: qsyaml.Diagnostic = .{};
            var again = try Manifest.parse(a, yaml, &GENERATED_DEP_KEYS, &where);
            defer again.deinit();
            var plain = try Manifest.parseFromYamlAt(a, "package:\n  name: app\nlibs:\n  dep: github:acme/dep\n", &where);
            defer plain.deinit();
            var tagged = try Manifest.parseFromYaml(a, "package:\n  name: app\n  tags: [llm, cuda, text-gen]\n");
            defer tagged.deinit();
            try std.testing.expectEqual(@as(usize, 3), tagged.package_tags.items.len);

            // One dependency for each way to name a source.
            var all = try Manifest.parseFromYaml(a,
                \\package:
                \\  name: app
                \\libs:
                \\  range:
                \\    repo: acme/range//sub
                \\    version: "^1.2.0"
                \\    patches: [one.patch, {path: two.txt, replace: src/two.txt}]
                \\    entrypoints:
                \\      cpu: {library: "lib/r{ext}", symbol: r_init, build: make}
                \\  tagged: {source: github, repo: acme/tagged, tag: v1.0.0}
                \\  short: github:acme/short@^2.0.0
                \\  literal: github:acme/literal//sub@v3
                \\  folder: file:///work/a%20b
                \\  archive: {url: "https://example.org/a.tar.gz//sub"}
                \\
            );
            defer all.deinit();
            try std.testing.expectEqualStrings("refs/tags/v1.0.0", all.findDepConst("tagged").?.rev.?);
            try std.testing.expectEqualStrings("^2.0.0", all.findDepConst("short").?.version.?);
            try std.testing.expectEqualStrings("/work/a b", all.findDepConst("folder").?.path.?);
            try std.testing.expectEqual(@as(usize, 2), all.findDepConst("range").?.patches.items.len);
            var unnamed = try parseShorthandSpec(a, "github:acme/Some.Name", null, null);
            defer unnamed.deinit(a);
            try std.testing.expectEqualStrings("some_name", unnamed.name);
        }
    }.body, .{text});
    try std.testing.expect(runs >= 2);
}

const TEST_PUBLISHER_KEYS = [_][]const u8{
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f",
    "ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAECAwQFBgcICQoLDA0ODxAREhMUFRYXGBkaGxwdHh8g",
};

test "publisher_key: one key or a list, for a release only, and under schema 2" {
    const gpa = std.testing.allocator;
    const head = "package:\n  name: app\nlibs:\n  dep:\n    source: ";
    const release = "github\n    repo: acme/dep\n    version: ^1.0.0\n    publisher_key: ";
    const one = TEST_PUBLISHER_KEYS[0];
    const two = TEST_PUBLISHER_KEYS[1];
    for ([_]struct { text: []const u8, keys: ?usize }{
        .{ .text = "schema: 2\n" ++ head ++ release ++ one ++ " a comment\n", .keys = 1 },
        .{ .text = "schema: 2\n" ++ head ++ release ++ "[" ++ one ++ ", " ++ two ++ "]\n", .keys = 2 },
        .{ .text = "schema: 2\n" ++ head ++ "git\n    url: https://github.com/acme/dep.git\n    version: ^1.0.0\n    publisher_key: " ++ one ++ "\n", .keys = 1 },
        // An older qpk would only say that it does not know the key.
        .{ .text = head ++ release ++ one ++ "\n", .keys = null },
        .{ .text = "schema: 1\n" ++ head ++ release ++ one ++ "\n", .keys = null },
        .{ .text = "schema: 3\n" ++ head ++ release ++ one ++ "\n", .keys = null },
        .{ .text = "schema: 0\n" ++ head ++ "github\n    repo: acme/dep\n", .keys = null },
        .{ .text = "schema: 2\n" ++ head ++ "github\n    repo: acme/dep\n", .keys = 0 },
        // Nothing here chooses a release.
        .{ .text = "schema: 2\n" ++ head ++ "github\n    repo: acme/dep\n    rev: main\n    publisher_key: " ++ one ++ "\n", .keys = null },
        .{ .text = "schema: 2\n" ++ head ++ "git\n    url: https://example.org/dep.git\n    version: ^1.0.0\n    publisher_key: " ++ one ++ "\n", .keys = null },
        .{ .text = "schema: 2\n" ++ head ++ "path\n    path: ../dep\n    publisher_key: " ++ one ++ "\n", .keys = null },
        // Not a key, a cut key, no key, and one key twice.
        .{ .text = "schema: 2\n" ++ head ++ release ++ "SHA256:abc\n", .keys = null },
        .{ .text = "schema: 2\n" ++ head ++ release ++ one[0 .. one.len - 4] ++ "\n", .keys = null },
        .{ .text = "schema: 2\n" ++ head ++ release ++ "[]\n", .keys = null },
        .{ .text = "schema: 2\n" ++ head ++ release ++ "[" ++ one ++ ", " ++ one ++ "]\n", .keys = null },
    }) |row| {
        errdefer std.debug.print("{s}", .{row.text});
        const keys = row.keys orelse {
            try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(gpa, row.text));
            continue;
        };
        var m = try Manifest.parseFromYaml(gpa, row.text);
        defer m.deinit();
        try std.testing.expectEqual(keys, m.deps.items[0].publisher_keys.items.len);
        const file = try m.fileTextAlloc(gpa);
        defer gpa.free(file);
        try std.testing.expect(std.mem.startsWith(u8, file, if (keys > 0) "schema: 2\n" else "schema: 1\n"));
        var back = try Manifest.parseFromYaml(gpa, file);
        defer back.deinit();
        try std.testing.expectEqual(keys, back.deps.items[0].publisher_keys.items.len);
        if (keys > 0) try std.testing.expectEqualStrings(one, back.deps.items[0].publisher_keys.items[0]);
    }
}

test "error-path: parsePublisherKeys" {
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator) !void {
            var doc = try qsyaml.parse(a, "[" ++ TEST_PUBLISHER_KEYS[0] ++ ", " ++ TEST_PUBLISHER_KEYS[1] ++ "]\n", .{ .max_bytes = 1024 });
            defer doc.deinit();
            var dep: DepSpec = .{ .name = @constCast("dep"), .version = @constCast("^1.0.0") };
            defer {
                for (dep.publisher_keys.items) |key| a.free(key);
                dep.publisher_keys.deinit(a);
            }
            try parsePublisherKeys(a, &dep, &doc.root);
            try std.testing.expectEqual(@as(usize, 2), dep.publisher_keys.items.len);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: Manifest.fileTextAlloc, Manifest.readBackProblemAlloc, GeneratedCheck.verify, closeBlock" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    // A manifest that no file can hold, for each of the two checks.
    for ([_][]const u8{ "../a", "a/b//c" }) |repo| {
        var m = try Manifest.parseFromYaml(gpa, "package:\n  name: app\nlibs:\n  dep:\n    source: github\n    repo: a/b\n");
        defer m.deinit();
        const dep = &m.deps.items[0];
        if (repo[0] == '.') {
            dep.subdir = try gpa.dupe(u8, repo);
        } else try setOptDup(gpa, &dep.repo, repo);
        try std.testing.expectError(error.ManifestNotReadBack, m.fileTextAlloc(gpa));
    }
    const text = "package:\n  name: app\nlicenses: {}\nsecurity:\n  waive: []\nscripts:\n  build: [cc, \"-DURL=a:b\", \"x, y\"]\n" ++
        "entrypoints:\n  cpu:\n    library: l.so\n    build:\n      linux: [cc, \"a:b\"]\n" ++
        "libs:\n  dep:\n    source: github\n    repo: a/b\n    build: [\"https://example.org/x\"]\n    adapter: {}\n";
    var m = try Manifest.parseFromYaml(gpa, text);
    defer m.deinit();
    const file = try m.fileTextAlloc(gpa);
    defer gpa.free(file);
    var back = try Manifest.parseFromYaml(gpa, file);
    defer back.deinit();
    try std.testing.expect(back.license_policy != null and back.security_policy != null);
    try std.testing.expectEqualStrings("-DURL=a:b", back.build_script.?.direct.exec[1]);
    try std.testing.expectEqualStrings("a:b", back.entrypoints.get("cpu").?.build.?.by_os.linux.?.exec[1]);
    try std.testing.expectEqualStrings("https://example.org/x", back.deps.items[0].build_cmd.?.direct.exec[0]);

    // Existing locks cover these texts.
    const covered = try m.serializeForFingerprint(gpa, true);
    defer gpa.free(covered);
    for ([_][]const u8{ "\nlicenses:\n\nsecurity:\n\n", "    build: [https://example.org/x]\n    adapter:\n", "      linux: [cc, a:b]\n", "  build: [cc, -DURL=a:b, \"x, y\"]\n" }) |part| {
        std.testing.expect(std.mem.indexOf(u8, covered, part) != null) catch |err| {
            std.debug.print("not in the text for the lock: {s}\n{s}\n", .{ part, covered });
            return err;
        };
    }

    const runs = try qsgate.run(struct {
        fn body(a: Allocator, one: *const Manifest) !void {
            a.free(try Manifest.fileTextAlloc(one, a));
            const generated = try one.serialize(a);
            defer a.free(generated);
            try GeneratedCheck.verify(.{ .package = "app" }, a, generated);
            a.free((try Manifest.readBackProblemAlloc(a, "package: {name: app}\n", .generated)).?);
            a.free((try Manifest.readBackProblemAlloc(a, "package: {}\nlibs: []\n", .generated)).?);
            var aw: std.Io.Writer.Allocating = .init(a);
            defer aw.deinit();
            try aw.writer.writeAll("key:\n");
            try closeBlock(&aw, aw.written().len, .file);
            try std.testing.expectEqualStrings("key: {}\n", aw.written());
        }
    }.body, .{&m});
    try std.testing.expect(runs >= 2);
}

test "error-path: Manifest.serialize, Manifest.serializeForFingerprint, Manifest.serializeFor" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var m = try Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: oom-app
        \\  version: 0.1.0
        \\  description: "An app"
        \\  license: MIT
        \\  tag_prefix: oom
        \\  kind: library
        \\  header: include/oom.h
        \\  language: zig
        \\  cli: oom
        \\  citation: "OOM Authors (2026). OOM App."
        \\  bibtex: "@software{oom_app, title={OOM App}}"
        \\  tags: [llm, "123", text-gen]
        \\  publish: false
        \\  standalone: false
        \\endpoints: [metal, cuda]
        \\libs:
        \\  dep:
        \\    source: path
        \\    path: ../dep
        \\    citation: "Dep Authors (2026). Dep Lib."
        \\    bibtex: "@misc{dep2026, title={Dep Lib}}"
        \\
    );
    defer m.deinit();
    // `qpk add` and `qpk remove` rewrite the file, so it keeps every field of `package:`.
    const file = try m.serialize(gpa);
    defer gpa.free(file);
    for (PACKAGE_KEYS) |key| {
        const line = try std.fmt.allocPrint(gpa, "\n  {s}: ", .{key});
        defer gpa.free(line);
        if (std.mem.indexOf(u8, file, line) == null) {
            std.debug.print("package.{s} is not in the written file:\n{s}", .{ key, file });
            return error.TestExpectedEqual;
        }
    }
    try std.testing.expect(std.mem.indexOf(u8, file, "\n  kind: library\n") != null);
    var back = try Manifest.parseFromYaml(gpa, file);
    defer back.deinit();
    try std.testing.expect(!back.publishable and !back.standalone and back.package_kind.? == .lib);
    try std.testing.expectEqual(@as(usize, 3), back.package_tags.items.len);
    for ([_][]const u8{ "llm", "123", "text-gen" }, back.package_tags.items) |want, got| try std.testing.expectEqualStrings(want, got);
    try std.testing.expectEqual(@as(usize, 2), back.endpoints.items.len);
    try std.testing.expectEqualStrings("Dep Authors (2026). Dep Lib.", back.deps.items[0].citation.?);
    try std.testing.expectEqualStrings("@misc{dep2026, title={Dep Lib}}", back.deps.items[0].bibtex.?);
    const again = try back.serialize(gpa);
    defer gpa.free(again);
    try std.testing.expectEqualStrings(file, again);

    // Only the file has the fields that do not change the resolution: a lock written before the
    // project added one stays valid (#1784).
    const covered = try m.serializeForFingerprint(gpa, true);
    defer gpa.free(covered);
    var plain = try Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: oom-app
        \\  version: 0.1.0
        \\  description: "An app"
        \\  license: MIT
        \\  tag_prefix: oom
        \\libs:
        \\  dep:
        \\    source: path
        \\    path: ../dep
        \\
    );
    defer plain.deinit();
    const without_fields = try plain.serialize(gpa);
    defer gpa.free(without_fields);
    try std.testing.expectEqualStrings(without_fields, covered);

    const runs = try qsgate.run(struct {
        fn serializeAll(a: Allocator, man: *const Manifest) !void {
            a.free(try Manifest.serialize(man, a));
            a.free(try Manifest.serializeForFingerprint(man, a, false));
            a.free(try Manifest.serializeFor(man, a, .file, false));
        }
    }.serializeAll, .{&m});
    try std.testing.expect(runs >= 2);
}

test "the texts that a lock covers have no target, no arch and no exact size" {
    const a = std.testing.allocator;
    var texts: [2][2][]u8 = undefined;
    var n: usize = 0;
    defer for (texts[0..n]) |pair| for (pair) |text| a.free(text);
    for ([_][]const u8{
        "libs:\n  one: {repo: acme/one, size: 1234567, entrypoints: {cpu: {library: l.so, target: apple-silicon, arch: arm64}}}\n",
        "libs:\n  one: {repo: acme/one, size: 1.2 MiB, entrypoints: {cpu: {library: l.so}}}\n",
    }) |yaml| {
        var m = try Manifest.parseFromYaml(a, yaml);
        defer m.deinit();
        const generated = try m.serialize(a);
        errdefer a.free(generated);
        texts[n] = .{ generated, try m.serializeForFingerprint(a, true) };
        n += 1;
    }
    for (texts[0], texts[1]) |with, without| try std.testing.expectEqualStrings(without, with);
}

test "error-path: validatePackageName" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    try validatePackageName("control-app");
    try validatePackageName("pkg_1.2");

    for ([_][]const u8{ "", "a b", "a/b", "a..b", "root:x", ".git", ".GIT", "-x", ".", ".." }) |bad| {
        try std.testing.expectError(error.InvalidName, validatePackageName(bad));
        try std.testing.expectError(error.InvalidName, Manifest.initDefault(gpa, bad));
    }

    // Both `package.name` and root-level `name:` go through `validatePackageName` (#1300).
    try std.testing.expectError(error.InvalidName, Manifest.parseFromYaml(gpa, "package:\n  name: \"\"\n"));
    try std.testing.expectError(error.InvalidName, Manifest.parseFromYaml(gpa, "package:\n  name: \"a b\"\n"));
    try std.testing.expectError(error.InvalidName, Manifest.parseFromYaml(gpa, "name: \"\"\n"));
    try std.testing.expectError(error.InvalidName, Manifest.parseFromYaml(gpa, "name: \"a b\"\n"));

    var ok_init = try Manifest.initDefault(gpa, "control-app");
    defer ok_init.deinit();
    try std.testing.expectEqualStrings("control-app", ok_init.name);

    var ok_parse = try Manifest.parseFromYaml(gpa, "package:\n  name: control-app\n");
    defer ok_parse.deinit();
    try std.testing.expectEqualStrings("control-app", ok_parse.name);

    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator) !void {
            try validatePackageName("control-app");
            var m = try Manifest.initDefault(a, "control-app");
            defer m.deinit();
        }
    }.runCheck, .{});
    try std.testing.expect(runs >= 2);
}

test "a command has one form on the screen" {
    var text: [256]u8 = undefined;
    for (&text, 0..) |*b, i| b.* = @intCast(i);
    for ([_]BuildCommandView{ .{ .shell = &text }, .{ .exec = &.{ "make", &text } } }) |command| {
        const shown = try std.fmt.allocPrint(std.testing.allocator, "{f}", .{command});
        defer std.testing.allocator.free(shown);
        for (shown) |b| try std.testing.expect(b >= 0x20 and b < 0x7f);
    }
    try std.testing.expectFmt("a\\nb", "{f}", .{BuildCommandView{ .shell = "a\nb" }});
    try std.testing.expectFmt("a\\\\nb", "{f}", .{BuildCommandView{ .shell = "a\\nb" }});
    try std.testing.expectFmt("[\"a\\nb\", \"a\\\\nb\"]", "{f}", .{BuildCommandView{ .exec = &.{ "a\nb", "a\\nb" } }});
    var spec: BuildSpec = .{ .by_os = .{} };
    defer spec.deinit(std.testing.allocator);
    spec.by_os.macos = .{ .shell = try std.testing.allocator.dupe(u8, "make a\nmake b") };
    spec.by_os.default = .{ .shell = try std.testing.allocator.dupe(u8, "make") };
    try std.testing.expectFmt("build:\n    default: make\n    macos: make a\\nmake b", "build:{f}", .{&spec});
    const args: BuildCommandView = .{ .exec = &.{ "sh", "-c", "echo \"a\\b\"\tc", "" } };
    try std.testing.expectFmt("[sh, -c, \"echo \\\"a\\\\b\\\"\\tc\", \"\"]", "{f}", .{args});
}

test "a build command that runs zig in any form gets the Zig version check" {
    const View = BuildCommandView;
    var wrong: usize = 0;
    const no_zig: View = .{ .shell = "make -C zig && cp -r zig out; cd zig; build" };
    try std.testing.expect(!no_zig.usesZig() and !no_zig.runsZigBuild());
    const compiler: View = .{ .exec = &.{ "env", "zig", "cc", "build" } };
    try std.testing.expect(compiler.usesZig() and !compiler.runsZigBuild());
    const nested: View = .{ .exec = &.{ "sh", "-c", "cd src && /opt/tools/zig \\\n build" } };
    try std.testing.expect(nested.usesZig() and nested.runsZigBuild());
    for ([_]struct { View, bool }{
        .{ .{ .shell = "zig build -Doptimize=ReleaseFast" }, true },
        .{ .{ .shell = "mkdir -p out && zig build" }, true },
        .{ .{ .shell = "sh -c 'zig build'" }, true },
        .{ .{ .shell = "(zig build)" }, true },
        .{ .{ .shell = "make;zig build" }, true },
        .{ .{ .shell = "make\nzig build" }, true },
        .{ .{ .shell = "/opt/tools/zig build" }, true },
        .{ .{ .shell = "CC=\"zig cc\" make" }, true },
        .{ .{ .exec = &.{ "zig", "build" } }, true },
        .{ .{ .exec = &.{ "/opt/tools/zig", "build" } }, true },
        .{ .{ .exec = &.{ "env", "zig", "build" } }, true },
        .{ .{ .exec = &.{ "sh", "-c", "zig build" } }, true },
        .{ .{ .shell = "make -j4" }, false },
        .{ .{ .shell = "cp zig-out/lib/a.zig zigzag" }, false },
        .{ .{ .exec = &.{ "make", "zig-out" } }, false },
        .{ .{ .exec = &.{} }, false },
    }, 0..) |row, i| {
        if (row[0].usesZig() == row[1]) continue;
        wrong += 1;
        std.debug.print("row {d}: usesZig is not {}\n", .{ i, row[1] });
    }
    try std.testing.expectEqual(@as(usize, 0), wrong);
}

test "error-path: BuildCommand.parseFromNode, BuildCommand.clone, BuildSpec.parseFromNode, BuildSpec.clone, BuildSpec.fromShellAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;

    var ok_doc = try qsyaml.parse(gpa, "build:\n  macos: [\"zig\", \"build\", \"-Dmetal\"]\n  linux: \"zig build -Dcuda\"\n  default: [\"zig\", \"build\"]\n", .{});
    defer ok_doc.deinit();
    const ok_node = ok_doc.root.map.get("build").?;

    var bad_empty_list = try qsyaml.parse(gpa, "build: []\n", .{});
    defer bad_empty_list.deinit();
    try std.testing.expectError(error.InvalidManifest, BuildCommand.parseFromNode(gpa, bad_empty_list.root.map.get("build").?, "build"));

    var bad_os_doc = try qsyaml.parse(gpa, "build:\n  windows: [\"zig\", \"build\"]\n", .{});
    defer bad_os_doc.deinit();
    try std.testing.expectError(error.InvalidManifest, BuildSpec.parseFromNode(gpa, bad_os_doc.root.map.get("build").?, "build"));

    var argv_doc = try qsyaml.parse(gpa, "cmd: [\"zig\", \"build\"]\n", .{});
    defer argv_doc.deinit();
    const argv_node = argv_doc.root.map.get("cmd").?;

    const runs = try qsgate.run(struct {
        fn runAll(a: Allocator, bnode: *const qsyaml.Node, anode: *const qsyaml.Node) !void {
            var cmd = try BuildCommand.parseFromNode(a, anode, "cmd");
            defer cmd.deinit(a);
            var cmd2 = try BuildCommand.clone(&cmd, a);
            defer cmd2.deinit(a);
            var spec = try BuildSpec.parseFromNode(a, bnode, "build");
            defer spec.deinit(a);
            var spec2 = try BuildSpec.clone(&spec, a);
            defer spec2.deinit(a);
            var sh = try BuildSpec.fromShellAlloc(a, "zig build");
            defer sh.deinit(a);
        }
    }.runAll, .{ ok_node, argv_node });
    try std.testing.expect(runs >= 2);
}

test "error-path: formatHumanSizeAlloc, DepSpec.formatSourceDisplayAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;

    const s0 = try formatHumanSizeAlloc(gpa, 512);
    defer gpa.free(s0);
    try std.testing.expectEqualStrings("512 B", s0);
    const s1 = try formatHumanSizeAlloc(gpa, 24 * 1024 * 1024 * 1024);
    defer gpa.free(s1);
    try std.testing.expectEqualStrings("24 GiB", s1);
    const s2 = try formatHumanSizeAlloc(gpa, 1536 * 1024 * 1024);
    defer gpa.free(s2);
    try std.testing.expectEqualStrings("1.5 GiB", s2);

    var m = try Manifest.parseFromYaml(gpa,
        \\package:
        \\  name: weight-demo
        \\  version: 0.1.0
        \\weights:
        \\  qwen-hint8:
        \\    source: hf://org/qwen-hint8@abc123
        \\    optional: true
        \\    size: 24 GiB
        \\  qwen-oq4e:
        \\    source: hf://org/qwen-oq4e
        \\    optional: true
        \\    size: 16106127360
        \\
    );
    defer m.deinit();
    const w1 = m.findDepConst("qwen-hint8").?;
    try std.testing.expect(w1.optional);
    try std.testing.expectEqualStrings("24 GiB", w1.size.?);
    const uri1 = try w1.formatSourceDisplayAlloc(gpa);
    defer gpa.free(uri1);
    try std.testing.expectEqualStrings("hf://org/qwen-hint8@abc123", uri1);

    const w2 = m.findDepConst("qwen-oq4e").?;
    try std.testing.expect(w2.optional);
    try std.testing.expectEqualStrings("15 GiB", w2.size.?);

    // Non-weight optional: true is rejected.
    try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(gpa,
        \\libs:
        \\  foo:
        \\    source: path:./foo
        \\    optional: true
        \\
    ));
    // #1784 PR B: source_only: true round-trips on libs and kernels, and fails closed on runtime sections.
    {
        var sm = try Manifest.parseFromYaml(gpa,
            \\package:
            \\  name: so-demo
            \\  version: 0.1.0
            \\libs:
            \\  build_lib:
            \\    source: path:./lib
            \\    source_only: true
            \\  rt_lib:
            \\    source: path:./rt
            \\kernels:
            \\  k_src:
            \\    source: path:./k
            \\    source_only: true
            \\
        );
        defer sm.deinit();
        try std.testing.expect(sm.findDepConst("build_lib").?.source_only);
        try std.testing.expect(!sm.findDepConst("rt_lib").?.source_only);
        try std.testing.expect(sm.findDepConst("k_src").?.source_only);
        const ser = try sm.serialize(gpa);
        defer gpa.free(ser);
        var sm2 = try Manifest.parseFromYaml(gpa, ser);
        defer sm2.deinit();
        try std.testing.expect(sm2.findDepConst("build_lib").?.source_only);
        try std.testing.expect(!sm2.findDepConst("rt_lib").?.source_only);
        try std.testing.expect(sm2.findDepConst("k_src").?.source_only);
    }
    for ([_][]const u8{ "weights", "backends", "models" }) |sec| {
        const bad_so = try std.fmt.allocPrint(gpa, "{s}:\n  bad:\n    source: path:./x\n    source_only: true\n", .{sec});
        defer gpa.free(bad_so);
        try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(gpa, bad_so));
    }
    // Zero / empty / control-char sizes are rejected.
    try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(gpa,
        \\weights:
        \\  w:
        \\    source: path:./w
        \\    size: 0
        \\
    ));
    try std.testing.expectError(error.InvalidManifest, Manifest.parseFromYaml(gpa,
        \\weights:
        \\  w:
        \\    source: path:./w
        \\    size: ""
        \\
    ));

    const runs = try qsgate.run(struct {
        fn runAll(a: Allocator, dep: *const DepSpec) !void {
            const h = try formatHumanSizeAlloc(a, 1024 * 1024 * 256);
            a.free(h);
            const u = try dep.formatSourceDisplayAlloc(a);
            a.free(u);
        }
    }.runAll, .{w1});
    try std.testing.expect(runs >= 2);
}

test "error-path: parsePinnedFilesMap, PinnedFile.clone" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    var doc = try qsyaml.parse(gpa,
        \\config.json: aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa
        \\tokenizer.json:
        \\  source: hf://org/other@1111111111111111111111111111111111111111
        \\  sha256: bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb
        \\  path: sub/tokenizer.json
        \\
    , .{});
    defer doc.deinit();
    const fmap = try doc.root.asMap("files", null);

    const runs = try qsgate.run(struct {
        fn runCheck(a: Allocator, m: *const qsyaml.Map) !void {
            var list: std.ArrayListUnmanaged(PinnedFile) = .empty;
            defer {
                for (list.items) |*pf| pf.deinit(a);
                list.deinit(a);
            }
            var where: qsyaml.Diagnostic = .{};
            try parsePinnedFilesMap(a, m, &list, &where);
            var cloned = try PinnedFile.clone(&list.items[1], a);
            cloned.deinit(a);
        }
    }.runCheck, .{fmap});
    try std.testing.expect(runs >= 2);
}

test "error-path: validatePublishReleaseNames, sourceArchiveNameAlloc" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    try validatePublishReleaseNames(gpa, "demo", "0.1.0", null);
    try validatePublishReleaseNames(gpa, "demo", "0.1.0-rc.1", null);
    try std.testing.expectError(
        error.InvalidVersion,
        validatePublishReleaseNames(gpa, "demo", "0.1.0+build.1", null),
    );
    const long_name_buf: [115]u8 = @splat('p');
    const long_name: []const u8 = &long_name_buf;
    try std.testing.expect(isSafeName(long_name));
    try std.testing.expectError(
        error.InvalidAsset,
        validatePublishReleaseNames(gpa, long_name, "0.1.0", null),
    );
    // Only the one name that the reader looks for (#2023).
    for ([_][]const u8{ "/tmp/tag-0.1.0-source.tar.gz", "demo-0.2.0-source.tar.gz", "demo-source.tar.gz", "demo-0.1.0-source.tgz" }) |other| {
        try std.testing.expectError(error.InvalidAsset, validatePublishReleaseNames(gpa, "demo", "0.1.0", other));
    }
    const runs = try qsgate.run(struct {
        fn body(a: Allocator) !void {
            try validatePublishReleaseNames(a, "demo", "0.1.0", null);
            const name = try sourceArchiveNameAlloc(a, "demo", "0.1.0");
            defer a.free(name);
            try validatePublishReleaseNames(a, "demo", "0.1.0", name);
        }
    }.body, .{});
    try std.testing.expect(runs >= 2);
}

test "error-path: generateCitationsForEntries, Lockfile.generateCitations" {
    const qsgate = @import("qsgate");
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "store/libs/dep");
    try tmp.dir.writeFile(io, .{
        .sub_path = "store/libs/dep/CITATION.cff",
        .data = "cff-version: 1.2.0\ntitle: Dep\n",
    });
    const store_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/store", .{&tmp.sub_path});
    defer gpa.free(store_path);

    const d0 = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    var lf = Lockfile.init(gpa);
    defer lf.deinit();
    try lf.entries.append(gpa, .{
        .name = try gpa.dupe(u8, "dep"),
        .kind = .lib,
        .source = .path,
        .resolved = try gpa.dupe(u8, "path:../dep"),
        .base_identity_sha256 = try gpa.dupe(u8, BASE_INPUTS_PREFIX ++ d0),
        .sha256 = try gpa.dupe(u8, d0),
    });

    const runs = try qsgate.run(struct {
        fn body(
            a: Allocator,
            io_h: std.Io,
            sp: []const u8,
            full_lf: *const Lockfile,
        ) !void {
            var ost = try store.Store.openRoot(a, sp);
            defer ost.deinit(a);
            const st = switch (ost) {
                .ok => |*s| s,
                else => return error.IoFailed,
            };
            const c1 = try generateCitationsForEntries(a, io_h, st, "app", "0.1.0", null, full_lf.entries.items);
            a.free(c1);
            const c2 = try Lockfile.generateCitations(full_lf, a, io_h, st, "app", "0.1.0", null);
            a.free(c2);
        }
    }.body, .{ io, store_path, &lf });
    try std.testing.expect(runs >= 2);
}
