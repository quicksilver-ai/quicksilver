// SPDX-License-Identifier: Apache-2.0
//! Single-owner catalog of Quicksilver's modular dynamic GPU backend extensions (#787).
//!
//! Imports nothing (not even `std`) so root `build.zig`, `packages/quicksilver-core/backend/registry.zig`,
//! `tests/abi_facts_tests.zig`, `packages/backends/*/src/plugin.zig`, and `packages/quickpack`
//! all share one source of truth without pulling in `quickdevice`'s probe or C runtime.

/// Pure-Zig catalog discriminator for Quicksilver's modular backends.
/// This is NOT the C ABI enum (`packages/quicksilver-core/backend/registry.zig` and `packages/quicksilver-core/include/quicksilver_backend.h`
/// own the C ABI values, cross-checked by `tests/abi_facts_tests.zig`).
pub const Kind = enum(u8) {
    metal = 0,
    cuda = 1,
    hip = 2,
    rdna4_hsa = 3,
};

/// Legacy generic RDNA shorthand explicitly refused with `UnsupportedBackendRdna`.
pub const UNSUPPORTED_RDNA_ALIAS = "rdna";

/// Single-owner C ABI copy-out plugin entry symbol name exported by every backend plugin (#787).
pub const PLUGIN_INIT_SYMBOL: [:0]const u8 = "qs_backend_plugin_init_v3";

/// Single-owner manifest placeholder expanded to the target OS dynamic library suffix
/// (`.dylib`, `.so`, `.dll`) matching `std.Target.dynamicLibSuffix` (#787).
pub const LIB_EXT_PLACEHOLDER: []const u8 = "{ext}";

/// Expected binary format for a target OS's shared library, paired with its filename suffix
/// in `SharedLibTarget` so suffix and format always come from the same target OS (#1315).
pub const SharedLibFormat = enum {
    macho,
    elf,
};

/// Single-owner shared-library naming and binary format for a concrete target OS.
pub const SharedLibTarget = struct {
    suffix: []const u8,
    format: ?SharedLibFormat,
};

/// Single owner mapping a Zig `std.Target.Os.Tag` (or any enum with `.macos`, `.linux`,
/// `.windows` tags) to its canonical Quicksilver target OS name without importing `std`
/// or `builtin` (#1315).
pub fn osNameFromTag(os_tag: anytype) []const u8 {
    return switch (os_tag) {
        .macos => "macos",
        .linux => "linux",
        .windows => "windows",
        else => "unknown",
    };
}

/// Single owner mapping a concrete target OS name (`"macos"`, `"darwin"`, `"linux"`, `"windows"`)
/// to both its dynamic library suffix and expected shared-library binary format (#787, #1315).
/// Never falls back to the host OS: empty or unknown OS names return `null`.
pub fn sharedLibTargetForOs(os_name: []const u8) ?SharedLibTarget {
    if (eqlIgnoreCase(os_name, "macos") or eqlIgnoreCase(os_name, "darwin")) {
        return .{ .suffix = ".dylib", .format = .macho };
    }
    if (eqlIgnoreCase(os_name, "linux")) {
        return .{ .suffix = ".so", .format = .elf };
    }
    if (eqlIgnoreCase(os_name, "windows")) {
        return .{ .suffix = ".dll", .format = null };
    }
    return null;
}

/// Maps a canonical target OS name (`"macos"`, `"darwin"`, `"linux"`, `"windows"`) to its
/// dynamic library suffix, matching `std.Target.dynamicLibSuffix` (#787).
pub fn dynamicLibSuffixForOsName(os_name: []const u8) ?[]const u8 {
    return if (sharedLibTargetForOs(os_name)) |t| t.suffix else null;
}

/// Canonical `(os, arch)` platform pair supported by a backend (fallback floor when
/// neither the project lock nor recipes declare target platforms for a device).
pub const Platform = struct {
    os: []const u8,
    arch: []const u8,
};

pub const Entry = struct {
    kind: Kind,
    /// Short backend token used in `backend:<shorthand>` and legacy `libquicksilver_backend_<shorthand>`.
    shorthand: []const u8,
    /// Canonical library / Zig build step / quickpack package name (`quickmetal`, `quickcuda`, ...).
    lib_name: [:0]const u8,
    /// Canonical shared library filename stem (`"lib" ++ lib_name`).
    lib_stem: []const u8,
    /// Legacy shared library filename stem (`"libquicksilver_backend_" ++ shorthand`).
    legacy_stem: []const u8,
    /// The library that a build of the repository makes, as `backend:<shorthand>` writes it.
    built_library: []const u8,
    /// Section of `packages/quickpack/qpk-paths.tsv` with the paths that a build of this backend reads.
    paths_section: []const u8,
    /// Repo-relative plugin entry source file (`"packages/backends/" ++ lib_name ++ "/src/plugin.zig"`).
    plugin_src: []const u8,
    /// Repo-relative `quickpack.yaml` manifest path (`"packages/backends/" ++ lib_name ++ "/quickpack.yaml"`).
    manifest_rel: []const u8,
    /// Build step description in root `build.zig`.
    desc: []const u8,
    /// Whether `backend:<shorthand>` is enabled in this release (checked by both `qpk add`
    /// and `quickpack.yaml` manifest parsing in `packages/quickpack/src/manifest.zig`).
    qpk_shorthand_supported: bool,
    /// Known `(os, arch)` target platforms for this backend.
    platforms: []const Platform,
};

fn makeEntry(
    comptime kind: Kind,
    comptime shorthand: []const u8,
    comptime lib_name: [:0]const u8,
    comptime desc: []const u8,
    comptime qpk_shorthand_supported: bool,
    comptime platforms: []const Platform,
) Entry {
    return .{
        .kind = kind,
        .shorthand = shorthand,
        .lib_name = lib_name,
        .lib_stem = "lib" ++ lib_name,
        .legacy_stem = "libquicksilver_backend_" ++ shorthand,
        .built_library = "zig-out/lib/lib" ++ lib_name ++ LIB_EXT_PLACEHOLDER,
        .paths_section = shorthand ++ "_files",
        .plugin_src = "packages/backends/" ++ lib_name ++ "/src/plugin.zig",
        .manifest_rel = "packages/backends/" ++ lib_name ++ "/quickpack.yaml",
        .desc = desc,
        .qpk_shorthand_supported = qpk_shorthand_supported,
        .platforms = platforms,
    };
}

pub const METAL_PLATFORMS = [_]Platform{
    .{ .os = "macos", .arch = "arm64" },
};

pub const CUDA_PLATFORMS = [_]Platform{
    .{ .os = "linux", .arch = "x86_64" },
    .{ .os = "linux", .arch = "arm64" },
};

pub const LINUX_X86_PLATFORMS = [_]Platform{
    .{ .os = "linux", .arch = "x86_64" },
};

pub const CPU_PLATFORMS = [_]Platform{
    .{ .os = "macos", .arch = "arm64" },
    .{ .os = "linux", .arch = "x86_64" },
    .{ .os = "linux", .arch = "arm64" },
};

pub const ENTRIES = [_]Entry{
    makeEntry(
        .metal,
        "metal",
        "quickmetal",
        "Build the standalone Apple Metal + NAX backend extension (libquickmetal)",
        true,
        &METAL_PLATFORMS,
    ),
    makeEntry(
        .cuda,
        "cuda",
        "quickcuda",
        "Build the standalone NVIDIA CUDA backend extension (libquickcuda)",
        true,
        &CUDA_PLATFORMS,
    ),
    makeEntry(
        .rdna4_hsa,
        "rdna4",
        "quickrdna4",
        "Build the standalone Direct AMD RDNA 4 (GFX12) HSA-AQL backend extension (libquickrdna4)",
        false,
        &LINUX_X86_PLATFORMS,
    ),
    makeEntry(
        .hip,
        "hip",
        "quickhip",
        "Build the standalone AMD ROCm/HIP backend extension (libquickhip)",
        false,
        &LINUX_X86_PLATFORMS,
    ),
};

/// Returns the known `(os, arch)` platforms for a canonical backend shorthand (`"cpu"` or any catalog backend).
pub fn platformsForBackend(backend: []const u8) []const Platform {
    if (eqlIgnoreCase(backend, CPU_SHORTHAND)) return &CPU_PLATFORMS;
    for (ENTRIES) |e| {
        if (eqlIgnoreCase(e.shorthand, backend)) return e.platforms;
    }
    return &.{};
}

/// Canonical non-GPU fallback backend token (single owner shared by `quickdevice`, `build.zig`, and `quickserve`).
pub const CPU_SHORTHAND: []const u8 = "cpu";

/// All canonical recipe/backend folder shorthands: every modular GPU backend in `ENTRIES`
/// followed by `CPU_SHORTHAND`.
pub const ALL_BACKEND_SHORTHANDS: [ENTRIES.len + 1][]const u8 = blk: {
    var out: [ENTRIES.len + 1][]const u8 = undefined;
    for (ENTRIES, 0..) |e, i| out[i] = e.shorthand;
    out[ENTRIES.len] = CPU_SHORTHAND;
    break :blk out;
};

fn eql(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        if (ca != cb) return false;
    }
    return true;
}

pub fn byKind(kind: Kind) Entry {
    inline for (ENTRIES) |e| {
        if (e.kind == kind) return e;
    }
    unreachable;
}

pub fn byShorthand(shorthand: []const u8) ?Entry {
    for (ENTRIES) |e| {
        if (eql(e.shorthand, shorthand)) return e;
    }
    return null;
}

fn isAsciiSpace(c: u8) bool {
    return c == ' ' or c == '\t' or c == '\r' or c == '\n';
}

fn eqlIgnoreCase(a: []const u8, b: []const u8) bool {
    if (a.len != b.len) return false;
    for (a, b) |ca, cb| {
        const la: u8 = if (ca >= 'A' and ca <= 'Z') ca + 32 else ca;
        const lb: u8 = if (cb >= 'A' and cb <= 'Z') cb + 32 else cb;
        if (la != lb) return false;
    }
    return true;
}

/// Canonicalizes a backend identifier (`"cpu"` or any catalog shorthand) with zero
/// `std` or `quickdevice` imports (#953 R6).
pub fn canonicalBackendName(raw: []const u8) ?[]const u8 {
    var start: usize = 0;
    var end: usize = raw.len;
    while (start < end and isAsciiSpace(raw[start])) : (start += 1) {}
    while (end > start and isAsciiSpace(raw[end - 1])) : (end -= 1) {}
    const trimmed = raw[start..end];
    if (eqlIgnoreCase(trimmed, "cpu")) return "cpu";
    for (ENTRIES) |e| {
        if (eqlIgnoreCase(e.shorthand, trimmed)) return e.shorthand;
    }
    return null;
}

/// Validates safe endpoint identifiers (`[a-z0-9_-]{1,64}`, cannot start with `-`).
/// Single owner shared by `quickdevice` and `quickpack`.
pub fn isSafeEndpointName(s: []const u8) bool {
    if (s.len == 0 or s.len > 64) return false;
    if (s[0] == '-') return false;
    for (s) |c| {
        const is_lower_alpha = c >= 'a' and c <= 'z';
        const is_digit = c >= '0' and c <= '9';
        if (!(is_lower_alpha or is_digit or c == '_' or c == '-')) return false;
    }
    return true;
}

/// Validates safe C symbol / environment variable identifiers (`[A-Za-z_][A-Za-z0-9_]*`, `<= 128` chars).
/// Single owner shared by `quickdevice` and `quickpack`.
pub fn isSafeCIdent(s: []const u8) bool {
    if (s.len == 0 or s.len > 128) return false;
    const is_alpha0 = (s[0] >= 'a' and s[0] <= 'z') or (s[0] >= 'A' and s[0] <= 'Z');
    if (!(is_alpha0 or s[0] == '_')) return false;
    for (s[1..]) |c| {
        const is_alnum = (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9');
        if (!(is_alnum or c == '_')) return false;
    }
    return true;
}

/// Maps a recognized shared-library filename stem (`libquick<name>`, `quick<name>`, or
/// `libquicksilver_backend_<shorthand>`) to its catalog entry.
pub fn byLibStem(stem: []const u8) ?Entry {
    for (ENTRIES) |e| {
        if (eql(stem, e.lib_stem) or eql(stem, e.lib_name) or eql(stem, e.legacy_stem)) {
            return e;
        }
    }
    return null;
}

fn endsWith(haystack: []const u8, suffix: []const u8) bool {
    if (haystack.len < suffix.len) return false;
    return eql(haystack[haystack.len - suffix.len ..], suffix);
}

fn isNumericVersionSuffix(tail: []const u8) bool {
    if (tail.len == 0) return false;
    var part_len: usize = 0;
    for (tail) |ch| {
        if (ch == '.') {
            if (part_len == 0) return false;
            part_len = 0;
        } else if (ch >= '0' and ch <= '9') {
            part_len += 1;
        } else {
            return false;
        }
    }
    return part_len > 0;
}

/// Single parser for backend plugin library names/paths (#943 / #466 P21).
/// Extracts the basename and accepts `.dylib`, `.so`, and `.so.N[.M...]` on every OS,
/// resolving the stem through `byLibStem`.
pub fn kindOfLibName(name_or_path: []const u8) ?Kind {
    var basename = name_or_path;
    var i: usize = name_or_path.len;
    while (i > 0) {
        i -= 1;
        if (name_or_path[i] == '/') {
            basename = name_or_path[i + 1 ..];
            break;
        }
    }
    const stem: []const u8 = if (endsWith(basename, ".dylib"))
        basename[0 .. basename.len - ".dylib".len]
    else if (endsWith(basename, ".so"))
        basename[0 .. basename.len - ".so".len]
    else blk: {
        var so_idx: ?usize = null;
        if (basename.len >= 4) {
            var j: usize = 0;
            while (j + 4 <= basename.len) : (j += 1) {
                if (eql(basename[j .. j + 4], ".so.")) {
                    so_idx = j;
                    break;
                }
            }
        }
        const idx = so_idx orelse return null;
        const ver_tail = basename[idx + 4 ..];
        if (!isNumericVersionSuffix(ver_tail)) return null;
        break :blk basename[0..idx];
    };
    const entry = byLibStem(stem) orelse return null;
    return entry.kind;
}

/// Returns `true` if bare filename `name` matches a recognized modular backend library
/// with the exact shared-library `suffix` (`.dylib` or `.so`) for directory scanning
/// and quickpack backend installation validation (#943 / #466 P21).
pub fn isBackendLibFilename(name: []const u8, suffix: []const u8) bool {
    for (name) |c| {
        if (c == '/') return false;
    }
    if (!endsWith(name, suffix)) return false;
    return kindOfLibName(name) != null;
}
