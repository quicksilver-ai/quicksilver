// SPDX-License-Identifier: Apache-2.0
//! Single owner of consumer-side GitHub Release discovery, `release.json` parsing,
//! release-first SemVer tag filtering, and pinned archive digest verification (#1549).

const builtin = @import("builtin");
const std = @import("std");
const qsyaml = @import("qsyaml");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");
const quickdevice = @import("quickdevice");
const process_scope = @import("process_scope.zig");
const binary_inspect = @import("binary_inspect.zig");
const home_env_mod = @import("home_env.zig");
const manifest = @import("manifest.zig");
const publish_release = @import("publish_release.zig");
const scanner = @import("scanner.zig");
const semver = @import("semver.zig");
const store = @import("store.zig");
const tools = @import("tools.zig");
const tree_walk = @import("tree_walk.zig");
const address = @import("address.zig");
const trust = @import("trust.zig");

const Allocator = std.mem.Allocator;

pub const DEFAULT_GITHUB_API_BASE: []const u8 = "https://api.github.com";
pub const MAX_RELEASE_PAGES: usize = 50;

/// Host compile-time ABI constants matched against `release.json` prebuilt `abi` fields (#1641).
/// Must stay identical to `QS_BACKEND_ABI_VERSION` (`packages/quicksilver-core/include/quicksilver_backend.h`),
/// `QS_ENGINE_ABI_VERSION` (`packages/quickengine/include/quickengine.h`), and
/// `QS_MODEL_ABI_VERSION` (`packages/quickengine/include/quickengine.h`).
pub const HOST_BACKEND_ABI: u32 = 8;
pub const HOST_ENGINE_ABI: u32 = 2;
pub const HOST_MODEL_ABI: u32 = 3;

pub const Error = error{
    OutOfMemory,
    InsecureUrl,
    InvalidReleaseMetadata,
    ReleasePageLimitExceeded,
    TagMoved,
    ArchiveDigestMismatch,
    AmbiguousPrebuiltAsset,
    InvalidReleaseSignature,
    LockFlagConflict,
    CommandFailed,
    IoFailed,
};

pub const ReleaseAssetInfo = struct {
    name: []u8,
    download_url: []u8,

    pub fn deinit(self: *ReleaseAssetInfo, a: Allocator) void {
        a.free(self.name);
        a.free(self.download_url);
    }
};

pub const PublicRelease = struct {
    tag: []u8,
    target_commitish: ?[]u8 = null,
    assets: std.ArrayListUnmanaged(ReleaseAssetInfo) = .empty,

    pub fn deinit(self: *PublicRelease, a: Allocator) void {
        a.free(self.tag);
        if (self.target_commitish) |tc| a.free(tc);
        for (self.assets.items) |*as| as.deinit(a);
        self.assets.deinit(a);
    }

    pub fn findAsset(self: *const PublicRelease, name: []const u8) ?*const ReleaseAssetInfo {
        for (self.assets.items) |*as| {
            if (std.mem.eql(u8, as.name, name)) return as;
        }
        return null;
    }
};

pub const AbiSpec = struct {
    backend_abi: ?u32 = null,
    engine_abi: ?u32 = null,
    model_abi: ?u32 = null,
};

pub const BinaryEntry = struct {
    path: []u8,
    sha256: [64]u8,

    pub fn deinit(self: *BinaryEntry, a: Allocator) void {
        a.free(self.path);
    }

    pub fn clone(self: *const BinaryEntry, a: Allocator) Allocator.Error!BinaryEntry {
        return .{
            .path = try a.dupe(u8, self.path),
            .sha256 = self.sha256,
        };
    }
};

pub fn cloneBinaryEntries(a: Allocator, src: []const BinaryEntry) Allocator.Error![]BinaryEntry {
    if (src.len == 0) return &.{};
    const out = try a.alloc(BinaryEntry, src.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |*b| b.deinit(a);
        a.free(out);
    }
    for (src, 0..) |*b, i| {
        out[i] = try b.clone(a);
        filled = i + 1;
    }
    return out;
}

pub fn freeBinaryEntries(a: Allocator, items: []BinaryEntry) void {
    for (items) |*b| b.deinit(a);
    if (items.len > 0) a.free(items);
}

pub fn freeOwnedStrings(a: Allocator, items: [][]u8) void {
    for (items) |s| a.free(s);
    if (items.len > 0) a.free(items);
}

pub const PrebuiltHost = struct {
    os: []const u8 = "",
    arch: []const u8 = "",
    os_version: []const u8 = "",
    /// Null if it is not known. Then no archive with `min_cpu` matches.
    x86_level: ?X86Level = null,
    backend: []const u8 = "",
    gpu_family: []const u8 = "",
    pkg_kind: ?manifest.DepKind = null,
    device_profile: ?*const quickdevice.DeviceProfile = null,
    /// Honored only when `comptime builtin.is_test`.
    unit_test_official_keys: ?[]const trust.AllowedSignerEntry = null,
    trust_publishers: []const trust.TrustPublisherOverride = &.{},
    allow_tty_trust_prompt: bool = false,
    /// What the parents of the package at hand say about its keys (`publisher_key:`).
    key_lines: []const trust.KeyLine = &.{},
    home_env: home_env_mod.HomeEnv = .{},
    host_backend_abi: u32 = HOST_BACKEND_ABI,
    host_engine_abi: u32 = HOST_ENGINE_ABI,
    host_model_abi: u32 = HOST_MODEL_ABI,

    pub fn fromProfile(
        triple: manifest.TargetTriple,
        profile: *const quickdevice.DeviceProfile,
        trust_publishers: []const trust.TrustPublisherOverride,
        allow_tty_trust_prompt: bool,
        home_env: home_env_mod.HomeEnv,
    ) PrebuiltHost {
        return .{
            .os = triple.os,
            .arch = triple.arch,
            .os_version = profile.os_version,
            .x86_level = hostX86Level(),
            .backend = triple.backend,
            .gpu_family = profile.gpu_family,
            .device_profile = profile,
            .trust_publishers = trust_publishers,
            .allow_tty_trust_prompt = allow_tty_trust_prompt,
            .home_env = home_env,
        };
    }

    pub fn withPkgKind(self: PrebuiltHost, kind: manifest.DepKind) PrebuiltHost {
        var next = self;
        next.pkg_kind = kind;
        return next;
    }
};

pub const X86Level = quickdevice.cpu_level.X86Level;

/// The level of this computer. Only the test executable `fault_cli.zig` can set another one.
fn hostX86Level() ?X86Level {
    const root = @import("root");
    if (@hasDecl(root, "x86Level")) return root.x86Level();
    return quickdevice.cpu_level.host();
}

/// The value of `min_cpu`, or null for one that `qpk` does not know. `x86_64` is none: every processor has it.
pub fn parseMinCpu(value: std.json.Value) ?X86Level {
    if (value != .string) return null;
    const level = std.meta.stringToEnum(X86Level, value.string) orelse return null;
    return if (level == .x86_64) null else level;
}

pub const MetadataAsset = struct {
    name: []u8,
    sha256: [64]u8,
    is_prebuilt: bool,
    os: ?[]u8 = null,
    arch: ?[]u8 = null,
    min_os: ?[]u8 = null,
    min_cpu: ?X86Level = null,
    backend: ?[]u8 = null,
    /// `"library": "default"`: the archive holds `entrypoints.default.library`, which no backend needs. A qpk
    /// that does not know the key takes the source archive.
    library_default: bool = false,
    gpu_families: [][]u8 = &.{},
    min_metal: ?[]u8 = null,
    required_features: [][]u8 = &.{},
    abi: ?AbiSpec = null,
    binaries: []BinaryEntry = &.{},
    has_unknown_constraint: bool = false,

    pub fn deinit(self: *MetadataAsset, a: Allocator) void {
        a.free(self.name);
        if (self.os) |s| a.free(s);
        if (self.arch) |s| a.free(s);
        if (self.min_os) |s| a.free(s);
        if (self.backend) |s| a.free(s);
        freeOwnedStrings(a, self.gpu_families);
        if (self.min_metal) |s| a.free(s);
        freeOwnedStrings(a, self.required_features);
        freeBinaryEntries(a, self.binaries);
    }

    /// Evaluates every `#1641` constraint on a prebuilt asset against `host`.
    /// Unknown keys, missing required fields (`min_os` on macOS, `abi` for backend/model,
    /// `binaries`), unparseable versions, or unattested hardware features render the asset
    /// non-matching (fail-closed -> falls back to source build).
    pub fn matchesHost(self: *const MetadataAsset, host: PrebuiltHost) bool {
        return self.fit(host) == .fits;
    }

    const Fit = enum { fits, macos_too_old, processor_too_old, other_machine };

    /// `macos_too_old` and `processor_too_old` are only for an asset that fits in everything else but the minimums.
    fn fit(self: *const MetadataAsset, host: PrebuiltHost) Fit {
        if (!self.matchesExceptMinimums(host)) return .other_machine;
        if (self.min_os) |min_os| {
            // `matchesExceptMinimums` checked that both parse.
            const host_v = binary_inspect.parseVersion(host.os_version).?;
            if (binary_inspect.compareVersion(host_v, binary_inspect.parseVersion(min_os).?) == .lt) return .macos_too_old;
        }
        if (self.min_cpu) |min_cpu| {
            const level = host.x86_level orelse return .other_machine;
            if (@backingInt(level) < @backingInt(min_cpu)) return .processor_too_old;
        }
        return .fits;
    }

    fn matchesExceptMinimums(self: *const MetadataAsset, host: PrebuiltHost) bool {
        if (!self.is_prebuilt) return false;
        if (self.has_unknown_constraint) return false;
        const os_s = self.os orelse return false;
        const arch_s = self.arch orelse return false;
        if (!std.mem.eql(u8, os_s, host.os) or !std.mem.eql(u8, arch_s, host.arch)) return false;
        if (self.binaries.len == 0) return false;
        if (self.library_default and self.backend != null) return false;

        // min_os: required on macOS, disallowed on Linux.
        if (std.mem.eql(u8, os_s, "macos")) {
            const min_os_s = self.min_os orelse return false;
            if (binary_inspect.parseVersion(min_os_s) == null) return false;
            if (binary_inspect.parseVersion(host.os_version) == null) return false;
        } else if (self.min_os != null) {
            return false;
        }
        if (self.min_cpu != null and !std.mem.eql(u8, arch_s, "x86_64")) return false;

        // backend: when specified, must match active backend (exact or `<backend>-*` prefix).
        if (self.backend) |want_b| {
            if (host.backend.len == 0) return false;
            const eq = std.ascii.eqlIgnoreCase(host.backend, want_b);
            const pfx = host.backend.len > want_b.len and
                std.ascii.eqlIgnoreCase(host.backend[0..want_b.len], want_b) and
                host.backend[want_b.len] == '-';
            if (!eq and !pfx) return false;
        }

        // gpu_families: when specified, host gpu_family must appear in the list.
        if (self.gpu_families.len > 0) {
            if (host.gpu_family.len == 0) return false;
            var fam_ok = false;
            for (self.gpu_families) |fam| {
                if (std.ascii.eqlIgnoreCase(fam, host.gpu_family)) {
                    fam_ok = true;
                    break;
                }
            }
            if (!fam_ok) return false;
        }

        // min_metal: "4.0" requires hardware-attested metal4; "3.2" requires macOS Metal.
        if (self.min_metal) |mm| {
            if (std.mem.eql(u8, mm, "4.0")) {
                const prof = host.device_profile orelse return false;
                if (!prof.hasFeature("metal4")) return false;
                const orig = prof.featureOrigin("metal4") orelse return false;
                if (!orig.isProbed()) return false;
            } else if (std.mem.eql(u8, mm, "3.2")) {
                if (!std.mem.eql(u8, host.os, "macos")) return false;
                const is_metal_ep = std.ascii.eqlIgnoreCase(host.backend, "metal") or
                    std.ascii.startsWithIgnoreCase(host.backend, "metal-");
                const has_metal_ep = if (host.device_profile) |p| p.hasEndpoint("metal") else false;
                if (!is_metal_ep and !has_metal_ep) return false;
            } else {
                return false;
            }
        }

        // required_features: every feature must be present; attested features require live probe provenance.
        if (self.required_features.len > 0) {
            const prof = host.device_profile orelse return false;
            for (self.required_features) |feat| {
                if (!prof.hasFeature(feat)) return false;
                if (quickdevice.profile.isAttestedFeature(feat)) {
                    const orig = prof.featureOrigin(feat) orelse return false;
                    if (!orig.isProbed()) return false;
                }
            }
        }

        // abi: required by package kind via the single-owner kind-to-abi rule, plus host version equality.
        if (host.pkg_kind) |pk| {
            if (!abiShapeMatchesKind(pk, self.abi)) return false;
        }
        if (self.abi) |ab| {
            if (ab.backend_abi) |v| if (v != host.host_backend_abi) return false;
            if (ab.engine_abi) |v| if (v != host.host_engine_abi) return false;
            if (ab.model_abi) |v| if (v != host.host_model_abi) return false;
        }

        return true;
    }
};

pub const ArchiveChoice = struct {
    asset: *const MetadataAsset,
    selection_note: []u8,

    pub fn deinit(self: *ArchiveChoice, a: Allocator) void {
        a.free(self.selection_note);
    }
};

fn displayOsLabel(os: []const u8) []const u8 {
    if (std.mem.eql(u8, os, "macos")) return "darwin";
    return os;
}

pub fn formatPrebuiltSelectionNoteAlloc(a: Allocator, asset: *const MetadataAsset, host: PrebuiltHost) Allocator.Error![]u8 {
    const os_lbl = displayOsLabel(asset.os orelse host.os);
    const arch_lbl = asset.arch orelse host.arch;
    if (asset.backend) |b| {
        if (asset.gpu_families.len > 0 and host.gpu_family.len > 0) {
            return std.fmt.allocPrint(a, "ready-built for {s}-{s} {s} {s}", .{ os_lbl, arch_lbl, b, host.gpu_family });
        }
        return std.fmt.allocPrint(a, "ready-built for {s}-{s} {s}", .{ os_lbl, arch_lbl, b });
    }
    return std.fmt.allocPrint(a, "ready-built for {s}-{s}", .{ os_lbl, arch_lbl });
}

pub const SOURCE_FALLBACK_NO_MATCH_NOTE: []const u8 =
    "no ready-built package for this machine: using the source archive";
pub const SOURCE_FALLBACK_FROM_SOURCE_NOTE: []const u8 =
    "--from-source: using the source archive";
pub const SOURCE_FALLBACK_LOCKED_SOURCE_NOTE: []const u8 =
    "using the locked source archive";
pub const SOURCE_FALLBACK_UNSIGNED_THIRD_PARTY_NOTE: []const u8 =
    "third-party ready-built package has no trusted publisher key: using the source archive";

pub const HostAbiExpectation = struct {
    backend_abi: u32 = HOST_BACKEND_ABI,
    engine_abi: u32 = HOST_ENGINE_ABI,
    model_abi: u32 = HOST_MODEL_ABI,
};

/// Single-owner predicate: checks whether `abi_opt` has the exact fields required/permitted
/// for `pkg_kind` (`backend` -> `backend_abi` only, `model` -> `engine_abi` + `model_abi`
/// only, other/omitted kinds -> `abi` omitted).
pub fn abiShapeMatchesKind(pkg_kind: ?manifest.DepKind, abi_opt: ?AbiSpec) bool {
    if (pkg_kind) |pk| {
        return switch (pk) {
            .backend => blk_b: {
                const ab = abi_opt orelse break :blk_b false;
                break :blk_b ab.backend_abi != null and ab.engine_abi == null and ab.model_abi == null;
            },
            .model => blk_m: {
                const ab = abi_opt orelse break :blk_m false;
                break :blk_m ab.engine_abi != null and ab.model_abi != null and ab.backend_abi == null;
            },
            else => abi_opt == null,
        };
    }
    return abi_opt == null;
}

/// Single owner for validating `abi` against a package's own `package.kind` (#1641).
/// Used by both `qpk publish --asset`/`--check` and `qpk install` Gate 3.
pub fn validateAbiForPackageKind(
    pkg_kind: ?manifest.DepKind,
    abi_opt: ?AbiSpec,
    label: []const u8,
) Error!void {
    if (abiShapeMatchesKind(pkg_kind, abi_opt)) return;
    if (pkg_kind) |pk| {
        switch (pk) {
            .backend => std.debug.print("qpk: prebuilt backend asset '{s}' must set only abi.backend_abi\n", .{label}),
            .model => std.debug.print("qpk: prebuilt model asset '{s}' must set only abi.engine_abi and abi.model_abi\n", .{label}),
            else => std.debug.print("qpk: prebuilt asset '{s}' (kind={s}) must omit 'abi'\n", .{ label, pk.sectionPrefix() }),
        }
    } else {
        std.debug.print("qpk: prebuilt asset '{s}' without backend/model package.kind must omit 'abi'\n", .{label});
    }
    return error.InvalidReleaseMetadata;
}

/// Returns the lower of two dotted numeric version strings (or whichever is non-null/valid).
pub fn minVersionStr(a_opt: ?[]const u8, b_opt: ?[]const u8) ?[]const u8 {
    const av = if (a_opt) |s| binary_inspect.parseVersion(s) else null;
    const bv = if (b_opt) |s| binary_inspect.parseVersion(s) else null;
    if (av != null and bv != null) {
        return if (binary_inspect.compareVersion(av.?, bv.?) == .gt) b_opt else a_opt;
    }
    if (av != null) return a_opt;
    if (bv != null) return b_opt;
    return a_opt orelse b_opt;
}

/// Explicit layout of a release's `source_archive` recorded in `release.json` (#1807):
/// - `package_root`: archive root IS the package directory (`source_subdir` omitted).
/// - `closure`: archive root is a repo-relative closure containing the package at `source_subdir`.
pub const SourceLayout = enum {
    package_root,
    closure,

    pub fn label(self: SourceLayout) []const u8 {
        return switch (self) {
            .package_root => "package_root",
            .closure => "closure",
        };
    }

    pub fn fromString(s: []const u8) ?SourceLayout {
        if (std.mem.eql(u8, s, "package_root")) return .package_root;
        if (std.mem.eql(u8, s, "closure")) return .closure;
        return null;
    }
};

/// Validates that a consumer dependency's `subdir` matches a `source_layout: "closure"`
/// release's `source_subdir` using the single `manifest.normalizeRelativeSubdir` validator (#1807).
pub fn validateDeclaredClosureSubdir(
    tag: []const u8,
    dep_name: []const u8,
    dep_subdir_opt: ?[]const u8,
    source_subdir: []const u8,
) Error![]const u8 {
    const norm_src = manifest.normalizeRelativeSubdir(source_subdir) orelse {
        std.debug.print(
            "qpk: release '{s}' has invalid source_subdir '{s}'\n",
            .{ tag, source_subdir },
        );
        return error.InvalidReleaseMetadata;
    };
    const raw_dep = dep_subdir_opt orelse {
        std.debug.print(
            "qpk: release '{s}' has source_layout=closure (package at '{s}'), but dependency '{s}' has no subdir; set subdir: {s} in quickpack.yaml\n",
            .{ tag, norm_src, dep_name, norm_src },
        );
        return error.InvalidReleaseMetadata;
    };
    const norm_dep = manifest.normalizeRelativeSubdir(raw_dep) orelse {
        std.debug.print(
            "qpk: release '{s}' has source_layout=closure (package at '{s}'), which does not match dependency '{s}' subdir '{s}'; update subdir: {s} in quickpack.yaml\n",
            .{ tag, norm_src, dep_name, raw_dep, norm_src },
        );
        return error.InvalidReleaseMetadata;
    };
    if (!std.mem.eql(u8, norm_dep, norm_src)) {
        std.debug.print(
            "qpk: release '{s}' has source_layout=closure (package at '{s}'), which does not match dependency '{s}' subdir '{s}'; update subdir: {s} in quickpack.yaml\n",
            .{ tag, norm_src, dep_name, raw_dep, norm_src },
        );
        return error.InvalidReleaseMetadata;
    }
    return norm_src;
}

pub const ReleaseMetadata = struct {
    package: []u8,
    version: []u8,
    tag: []u8,
    commit: []u8,
    source_archive: []u8,
    source_layout: ?SourceLayout = null,
    source_subdir: ?[]u8 = null,
    assets: std.ArrayListUnmanaged(MetadataAsset) = .empty,

    pub fn deinit(self: *ReleaseMetadata, a: Allocator) void {
        a.free(self.package);
        a.free(self.version);
        a.free(self.tag);
        a.free(self.commit);
        a.free(self.source_archive);
        if (self.source_subdir) |s| a.free(s);
        for (self.assets.items) |*as| as.deinit(a);
        self.assets.deinit(a);
    }

    pub fn findSourceArchive(self: *const ReleaseMetadata) ?*const MetadataAsset {
        for (self.assets.items) |*as| {
            if (!as.is_prebuilt and std.mem.eql(u8, as.name, self.source_archive)) return as;
        }
        return null;
    }

    /// Whether the release has a ready-built archive, for any kind of machine. Every machine gets the same answer.
    pub fn hasReadyBuilt(self: *const ReleaseMetadata) bool {
        for (self.assets.items) |*as| if (as.is_prebuilt) return true;
        return false;
    }

    /// Selects a unique ready-built archive matching `host` when `!from_source`,
    /// fails closed with `error.AmbiguousPrebuiltAsset` if >=2 prebuilt assets match,
    /// or selects `source_archive` with an explanatory one-line note when 0 match or
    /// `--from-source` is set (#1641).
    pub fn selectArchiveForHost(
        self: *const ReleaseMetadata,
        a: Allocator,
        host: PrebuiltHost,
        from_source: bool,
    ) Error!?ArchiveChoice {
        if (from_source) {
            const src = self.findSourceArchive() orelse return null;
            return .{
                .asset = src,
                .selection_note = try a.dupe(u8, SOURCE_FALLBACK_FROM_SOURCE_NOTE),
            };
        }
        var matched: ?*const MetadataAsset = null;
        for (self.assets.items) |*as| {
            if (!as.matchesHost(host)) continue;
            if (matched) |first| {
                std.debug.print(
                    "qpk: ambiguous ready-built release '{s}': both '{s}' and '{s}' match this machine\n",
                    .{ self.tag, first.name, as.name },
                );
                return error.AmbiguousPrebuiltAsset;
            }
            matched = as;
        }
        if (matched) |pb| {
            return .{
                .asset = pb,
                .selection_note = try formatPrebuiltSelectionNoteAlloc(a, pb, host),
            };
        }
        const src = self.findSourceArchive() orelse return null;
        var needed_os: ?[]const u8 = null;
        var needed_cpu: ?X86Level = null;
        for (self.assets.items) |*as| switch (as.fit(host)) {
            .macos_too_old => needed_os = minVersionStr(needed_os, as.min_os),
            .processor_too_old => if (needed_cpu == null or @backingInt(as.min_cpu.?) < @backingInt(needed_cpu.?)) {
                needed_cpu = as.min_cpu;
            },
            .fits, .other_machine => {},
        };
        return .{
            .asset = src,
            .selection_note = if (needed_os) |v|
                try std.fmt.allocPrint(a, "ready-built package needs macOS {s} or newer (this machine runs macOS {s}): using the source archive", .{ v, host.os_version })
            else if (needed_cpu) |level|
                try std.fmt.allocPrint(a, "ready-built package needs an {t} processor (this machine has {t}): using the source archive", .{ level, host.x86_level.? })
            else
                try a.dupe(u8, SOURCE_FALLBACK_NO_MATCH_NOTE),
        };
    }

    /// Selects the archive for a locked replay (#1651 + #1641):
    /// - When `locked_archive_name` is present in `quickpack.lock`, selects that exact archive
    ///   without requiring `--from-source` to be repeated. If the caller explicitly passed
    ///   `--from-source` while the lock records a prebuilt archive, fails closed with
    ///   `error.LockFlagConflict` naming the entry and relock command.
    /// - When `locked_archive_name` is absent (older lockfiles), delegates to `selectArchiveForHost`.
    pub fn selectLockedArchiveForHost(
        self: *const ReleaseMetadata,
        a: Allocator,
        locked_archive_name: ?[]const u8,
        pkg_name: []const u8,
        host: PrebuiltHost,
        from_source: bool,
    ) Error!?ArchiveChoice {
        if (locked_archive_name) |lname| {
            for (self.assets.items) |*as| {
                if (!std.mem.eql(u8, as.name, lname)) continue;
                if (!as.is_prebuilt and !std.mem.eql(u8, as.name, self.source_archive)) {
                    std.debug.print(
                        "qpk: locked source archive '{s}' for '{s}' does not match release.json source_archive '{s}'\n",
                        .{ lname, pkg_name, self.source_archive },
                    );
                    return error.InvalidReleaseMetadata;
                }
                if (from_source and as.is_prebuilt) {
                    std.debug.print(
                        "qpk: --from-source contradicts locked archive '{s}' (prebuilt) for '{s}'; run {f} or {f} to relock from source\n",
                        .{ lname, pkg_name, process_scope.here(&.{.{ .id = .lock, .args = &.{"--from-source"} }}), process_scope.here(&.{.{ .id = .update, .args = &.{ "--from-source", pkg_name } }}) },
                    );
                    return error.LockFlagConflict;
                }
                if (as.is_prebuilt and !as.matchesHost(host)) {
                    // Legacy pre-D3 lock pinned a machine-specific prebuilt that does not match
                    // this machine: re-select for this machine (or fall back to source) per D3.
                    return self.selectArchiveForHost(a, host, false);
                }
                const note = if (as.is_prebuilt)
                    try formatPrebuiltSelectionNoteAlloc(a, as, host)
                else if (from_source)
                    try a.dupe(u8, SOURCE_FALLBACK_FROM_SOURCE_NOTE)
                else
                    try a.dupe(u8, SOURCE_FALLBACK_LOCKED_SOURCE_NOTE);
                return .{ .asset = as, .selection_note = note };
            }
            std.debug.print(
                "qpk: locked release archive '{s}' for '{s}' not found in release '{s}'\n",
                .{ lname, pkg_name, self.tag },
            );
            return error.ArchiveDigestMismatch;
        }
        return self.selectArchiveForHost(a, host, from_source);
    }
};

/// Checks a locked section for explicit CLI flag contradictions before warm or cold replay (#1651).
pub fn checkSectionArchiveFlags(section: *const manifest.LockSection, from_source: bool) Error!void {
    if (!from_source) return;
    for (section.entries.items) |*e| {
        if (e.archive_kind == .prebuilt) {
            const aname = e.archive_name orelse "prebuilt archive";
            std.debug.print(
                "qpk: --from-source contradicts locked archive '{s}' (prebuilt) for '{s}'; run {f} or {f} to relock from source\n",
                .{ aname, e.name, process_scope.here(&.{.{ .id = .lock, .args = &.{"--from-source"} }}), process_scope.here(&.{.{ .id = .update, .args = &.{ "--from-source", e.name } }}) },
            );
            return error.LockFlagConflict;
        }
    }
}

pub const SelectedReleaseArchive = struct {
    package_name: []u8,
    tag: []u8,
    commit: []u8,
    asset_name: []u8,
    download_url: []u8,
    sha256: [64]u8,
    /// Platform-independent source archive identity from the same verified `release.json`
    /// and `SHA256SUMS` (recorded in `quickpack.lock` under D3).
    source_asset_name: []u8,
    source_download_url: []u8,
    source_sha256: [64]u8,
    source_layout: ?SourceLayout = null,
    source_subdir: ?[]u8 = null,
    is_prebuilt: bool,
    /// `ReleaseMetadata.hasReadyBuilt`: the lock entry of a release without one has the kind `source`.
    release_has_ready_built: bool,
    /// These three as in `AuthorizedArchive`.
    signature_verified: bool = false,
    trusted: bool = false,
    signer: ?trust.Fingerprint = null,
    os: ?[]u8 = null,
    arch: ?[]u8 = null,
    min_os: ?[]u8 = null,
    backend: ?[]u8 = null,
    library_default: bool = false,
    abi: ?AbiSpec = null,
    binaries: []BinaryEntry = &.{},
    selection_note: []u8 = &.{},

    /// Single owner of the locked `archive_sha256` rule for install replay and `--frozen`.
    /// The lock pins the source archive, or (pre-D3) the ready-built asset that it names.
    pub fn matchesLockedArchive(self: *const SelectedReleaseArchive, locked_name: ?[]const u8, locked_sha256: []const u8) bool {
        if (std.ascii.eqlIgnoreCase(&self.source_sha256, locked_sha256)) return true;
        const name = locked_name orelse return false;
        return std.mem.eql(u8, name, self.asset_name) and std.ascii.eqlIgnoreCase(&self.sha256, locked_sha256);
    }

    pub fn deinit(self: *SelectedReleaseArchive, a: Allocator) void {
        a.free(self.package_name);
        a.free(self.tag);
        a.free(self.commit);
        a.free(self.asset_name);
        a.free(self.download_url);
        a.free(self.source_asset_name);
        a.free(self.source_download_url);
        if (self.source_subdir) |s| a.free(s);
        if (self.os) |s| a.free(s);
        if (self.arch) |s| a.free(s);
        if (self.min_os) |s| a.free(s);
        if (self.backend) |s| a.free(s);
        freeBinaryEntries(a, self.binaries);
        if (self.selection_note.len > 0) a.free(self.selection_note);
    }
};

fn isLowerHex64(s: []const u8) bool {
    if (s.len != 64) return false;
    for (s) |c| {
        if (!((c >= '0' and c <= '9') or (c >= 'a' and c <= 'f'))) return false;
    }
    return true;
}

pub fn validateGithubApiBase(base: []const u8) Error!void {
    if (base.len == 0 or address.holdsLogin(base)) return error.InsecureUrl;
    if (std.mem.startsWith(u8, base, "https://")) return;
    if (std.mem.startsWith(u8, base, "http://127.0.0.1:") or
        std.mem.startsWith(u8, base, "http://127.0.0.1/") or
        std.mem.eql(u8, base, "http://127.0.0.1") or
        std.mem.startsWith(u8, base, "http://localhost:") or
        std.mem.startsWith(u8, base, "http://localhost/") or
        std.mem.startsWith(u8, base, "http://[::1]:"))
    {
        return;
    }
    return error.InsecureUrl;
}

/// Single owner for resolving the GitHub Releases API base URL (#1549).
/// - `null` (production default): returns `DEFAULT_GITHUB_API_BASE` (`https://api.github.com`).
/// - `"off"`: explicit test opt-out returning `null` (never inferred from `PATH` or `insteadOf`).
/// - Otherwise trims trailing `/` and validates `https://` or loopback `http://`.
pub fn resolveGithubApiBase(api_base_opt: ?[]const u8) Error!?[]const u8 {
    const raw = api_base_opt orelse return DEFAULT_GITHUB_API_BASE;
    if (std.mem.eql(u8, raw, "off")) return null;
    const base = std.mem.trimEnd(u8, raw, "/");
    try validateGithubApiBase(base);
    return base;
}

fn urlOriginSlice(url: []const u8) ?[]const u8 {
    const scheme_end = std.mem.indexOf(u8, url, "://") orelse return null;
    const rest = url[scheme_end + 3 ..];
    const slash = std.mem.indexOfScalar(u8, rest, '/') orelse rest.len;
    if (slash == 0) return null;
    return url[0 .. scheme_end + 3 + slash];
}

pub fn validateNextPageUrl(base: []const u8, next_url: []const u8) Error!void {
    try validateGithubApiBase(next_url);
    const base_origin = urlOriginSlice(base) orelse return error.InsecureUrl;
    const next_origin = urlOriginSlice(next_url) orelse return error.InsecureUrl;
    if (!std.mem.eql(u8, base_origin, next_origin)) return error.InsecureUrl;
}

pub const HttpResponse = struct {
    status_code: u16,
    next_link: ?[]const u8 = null,
    ratelimit_remaining: ?[]const u8 = null,
    ratelimit_reset: ?[]const u8 = null,
    body: []const u8,
};

fn parseLinkHeaderNext(header_val: []const u8) ?[]const u8 {
    var parts = std.mem.splitScalar(u8, header_val, ',');
    while (parts.next()) |raw_part| {
        const part = std.mem.trim(u8, raw_part, " \t\r\n");
        const lt = std.mem.indexOfScalar(u8, part, '<') orelse continue;
        const gt = std.mem.indexOfScalarPos(u8, part, lt + 1, '>') orelse continue;
        const url = part[lt + 1 .. gt];
        const params = part[gt + 1 ..];
        if (std.mem.indexOf(u8, params, "rel=\"next\"") != null or
            std.mem.indexOf(u8, params, "rel=next") != null)
        {
            if (url.len > 0) return url;
        }
    }
    return null;
}

fn findHeaderEnd(buf: []const u8) ?struct { hdr_end: usize, body_start: usize } {
    if (std.mem.indexOf(u8, buf, "\r\n\r\n")) |idx| {
        return .{ .hdr_end = idx, .body_start = idx + 4 };
    }
    if (std.mem.indexOf(u8, buf, "\n\n")) |idx| {
        return .{ .hdr_end = idx, .body_start = idx + 2 };
    }
    return null;
}

/// Parses `curl -i -L` output (possibly containing multiple redirect header blocks)
/// into the final HTTP status code, optional `Link: <...>; rel="next"` URL, and body.
pub fn parseHttpResponse(raw: []const u8) Error!HttpResponse {
    var cur = raw;
    var status_code: u16 = 0;
    var next_link: ?[]const u8 = null;
    var ratelimit_remaining: ?[]const u8 = null;
    var ratelimit_reset: ?[]const u8 = null;

    var blocks: usize = 0;
    while (std.mem.startsWith(u8, cur, "HTTP/")) : (blocks += 1) {
        if (blocks >= 16) return error.InvalidReleaseMetadata;
        const sep = findHeaderEnd(cur) orelse return error.InvalidReleaseMetadata;
        const hdr_block = cur[0..sep.hdr_end];
        var lines = std.mem.splitScalar(u8, hdr_block, '\n');
        const status_line = std.mem.trimEnd(u8, lines.next() orelse return error.InvalidReleaseMetadata, "\r");
        const sp1 = std.mem.indexOfScalar(u8, status_line, ' ') orelse return error.InvalidReleaseMetadata;
        const after_sp1 = std.mem.trimStart(u8, status_line[sp1 + 1 ..], " ");
        if (after_sp1.len < 3) return error.InvalidReleaseMetadata;
        status_code = std.fmt.parseInt(u16, after_sp1[0..3], 10) catch return error.InvalidReleaseMetadata;
        next_link = null;
        ratelimit_remaining = null;
        ratelimit_reset = null;
        while (lines.next()) |raw_hdr| {
            const hdr = std.mem.trimEnd(u8, raw_hdr, "\r");
            const colon = std.mem.indexOfScalar(u8, hdr, ':') orelse continue;
            const hname = std.mem.trim(u8, hdr[0..colon], " \t");
            const hval = std.mem.trim(u8, hdr[colon + 1 ..], " \t");
            if (std.ascii.eqlIgnoreCase(hname, "Link")) {
                if (parseLinkHeaderNext(hval)) |link| {
                    next_link = link;
                }
            } else if (std.ascii.eqlIgnoreCase(hname, "X-RateLimit-Remaining")) {
                ratelimit_remaining = hval;
            } else if (std.ascii.eqlIgnoreCase(hname, "X-RateLimit-Reset")) {
                ratelimit_reset = hval;
            }
        }
        cur = cur[sep.body_start..];
        // Continue to next header block only if this was a redirect/100-continue response followed by another HTTP/ block.
        if (status_code < 300 or status_code >= 400) {
            if (status_code != 100 and status_code != 102) break;
        }
    }
    if (status_code == 0) return error.InvalidReleaseMetadata;
    return .{
        .status_code = status_code,
        .next_link = next_link,
        .ratelimit_remaining = ratelimit_remaining,
        .ratelimit_reset = ratelimit_reset,
        .body = cur,
    };
}

/// Parses one JSON page of GitHub releases, appending ONLY non-draft, non-prerelease entries
/// to `out`. Returns the total number of raw array elements on the page (for pagination).
pub fn parsePublicReleasesPageJsonAlloc(
    a: Allocator,
    raw_json: []const u8,
    out: *std.ArrayListUnmanaged(PublicRelease),
) Error!usize {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer parsed.deinit();

    const arr = switch (parsed.value) {
        .array => |a_val| a_val,
        else => return error.InvalidReleaseMetadata,
    };

    for (arr.items) |item| {
        const obj = switch (item) {
            .object => |o| o,
            else => continue,
        };
        if (obj.get("draft")) |dv| {
            if (dv == .bool and dv.bool) continue;
        }
        if (obj.get("prerelease")) |pv| {
            if (pv == .bool and pv.bool) continue;
        }
        const tag_val = obj.get("tag_name") orelse continue;
        const tag_s = switch (tag_val) {
            .string => |s| s,
            else => continue,
        };
        if (tag_s.len == 0) continue;

        var rel: PublicRelease = .{
            .tag = try a.dupe(u8, tag_s),
        };
        errdefer rel.deinit(a);

        if (obj.get("target_commitish")) |tc| {
            if (tc == .string and tc.string.len > 0) {
                rel.target_commitish = try a.dupe(u8, tc.string);
            }
        }
        if (obj.get("assets")) |av| {
            if (av == .array) {
                for (av.array.items) |ait| {
                    const ao = switch (ait) {
                        .object => |o| o,
                        else => continue,
                    };
                    const an = switch (ao.get("name") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    const au = switch (ao.get("browser_download_url") orelse continue) {
                        .string => |s| s,
                        else => continue,
                    };
                    if (an.len == 0 or au.len == 0) continue;
                    const an_dup = try a.dupe(u8, an);
                    errdefer a.free(an_dup);
                    const au_dup = try a.dupe(u8, au);
                    errdefer a.free(au_dup);
                    try rel.assets.append(a, .{ .name = an_dup, .download_url = au_dup });
                }
            }
        }
        try out.append(a, rel);
    }

    return arr.items.len;
}

pub fn parsePublicReleasesJsonAlloc(a: Allocator, raw_json: []const u8) Error![]PublicRelease {
    var out: std.ArrayListUnmanaged(PublicRelease) = .empty;
    errdefer {
        for (out.items) |*r| r.deinit(a);
        out.deinit(a);
    }
    _ = try parsePublicReleasesPageJsonAlloc(a, raw_json, &out);
    return out.toOwnedSlice(a);
}

pub fn freePublicReleases(a: Allocator, releases: []PublicRelease) void {
    for (releases) |*r| r.deinit(a);
    a.free(releases);
}

/// Per-process cache of public GitHub release listings keyed by `<api_base>\x00<repo_slug>`
/// (same lifetime as `fetcher.GitListingCache`, ensuring at most one API walk per repo per run).
pub const ReleaseListingCache = struct {
    pub const Entry = struct {
        releases: ?[]PublicRelease = null,

        fn deinit(self: *Entry, a: Allocator) void {
            if (self.releases) |rels| freePublicReleases(a, rels);
            self.releases = null;
        }
    };

    entries: std.StringHashMapUnmanaged(Entry) = .empty,

    pub fn deinit(self: *ReleaseListingCache, a: Allocator) void {
        var it = self.entries.iterator();
        while (it.next()) |kv| {
            a.free(kv.key_ptr.*);
            kv.value_ptr.deinit(a);
        }
        self.entries.deinit(a);
    }

    pub fn getOrFetch(
        self: *ReleaseListingCache,
        a: Allocator,
        io: std.Io,
        repo_slug: []const u8,
        api_base_opt: ?[]const u8,
        tool_env: tools.EnvLookup,
    ) Error!?[]const PublicRelease {
        const base = (try resolveGithubApiBase(api_base_opt)) orelse return null;
        const key = try std.fmt.allocPrint(a, "{s}\x00{s}", .{ base, repo_slug });
        errdefer a.free(key);

        if (self.entries.getPtr(key)) |existing| {
            a.free(key);
            return existing.releases;
        }

        const fetched = try fetchPublicReleasesAlloc(a, io, repo_slug, api_base_opt, tool_env);
        errdefer if (fetched) |rels| freePublicReleases(a, rels);

        try self.entries.put(a, key, .{ .releases = fetched });
        return fetched;
    }
};

fn reportApiHttpFailure(repo_slug: []const u8, resp: HttpResponse) void {
    if (resp.status_code == 403 or resp.status_code == 429) {
        const rem = resp.ratelimit_remaining orelse "";
        const is_rate_limit = resp.status_code == 429 or
            std.mem.eql(u8, rem, "0") or
            std.mem.indexOf(u8, resp.body, "rate limit") != null;
        if (is_rate_limit) {
            if (resp.ratelimit_reset) |rst| {
                std.debug.print(
                    "qpk: GitHub API rate limit reached (HTTP {d}) for '{s}'; resets at unix timestamp {s} (set GH_TOKEN to authenticate)\n",
                    .{ resp.status_code, repo_slug, rst },
                );
            } else {
                std.debug.print(
                    "qpk: GitHub API rate limit reached (HTTP {d}) for '{s}' (set GH_TOKEN to authenticate)\n",
                    .{ resp.status_code, repo_slug },
                );
            }
            return;
        }
    }
    std.debug.print(
        "qpk: GitHub Releases API returned HTTP {d} for '{s}'\n",
        .{ resp.status_code, repo_slug },
    );
}

fn printGithubApiProcessFailure(context: []const u8, url: []const u8, status: tools.Status, stderr_bytes: []const u8) void {
    switch (status) {
        .exited => |code| std.debug.print("qpk: {s}: curl '{s}' exited with code {d}\n", .{ context, url, code }),
        .signaled => |sig| std.debug.print("qpk: {s}: curl '{s}' terminated by signal {d}\n", .{ context, url, sig }),
        .timed_out => std.debug.print("qpk: {s}: curl '{s}' timed out\n", .{ context, url }),
        .stopped => |sig| std.debug.print("qpk: {s}: curl '{s}' stopped by signal {d}\n", .{ context, url, sig }),
        .unknown => |raw| std.debug.print("qpk: {s}: curl '{s}' terminated unexpectedly (status {d})\n", .{ context, url, raw }),
    }
    const trimmed = std.mem.trim(u8, stderr_bytes, " \t\r\n");
    if (trimmed.len > 0) {
        std.debug.print("{s}\n", .{trimmed});
    }
    if (tools.failureAdvice("curl", status, stderr_bytes)) |advice| std.debug.print("{s}\n", .{advice});
}

/// Runs a `.github_api` `curl` request and always reports the context, URL, failure
/// reason/exit status, and stderr tail before returning `error.CommandFailed`.
fn runGithubApiAlloc(
    a: Allocator,
    io: std.Io,
    context: []const u8,
    url: []const u8,
    tool_env: tools.EnvLookup,
) Error!tools.RunResult {
    var res = tools.run(a, io, .github_api, .{
        .url = url,
        .env_lookup = tool_env,
    }) catch |err| switch (err) {
        tools.Error.OutOfMemory => return error.OutOfMemory,
        else => {
            std.debug.print("qpk: {s}: curl '{s}' failed ({s})\n", .{ context, url, @errorName(err) });
            return error.CommandFailed;
        },
    };
    if (res.status != .exited or res.status.exited != 0) {
        printGithubApiProcessFailure(context, url, res.status, res.stderr);
        res.deinit(a);
        return error.CommandFailed;
    }
    return res;
}

fn slugOwner(slug: []const u8) ?[]const u8 {
    const slash = std.mem.indexOfScalar(u8, slug, '/') orelse return null;
    if (slash == 0) return null;
    const owner = slug[0..slash];
    if (!manifest.isSafeName(owner)) return null;
    return owner;
}

/// The publishers whose key qpk has: `quicksilver-ai/*`, `--trust-publisher` and `allowed_signers`
/// (#1550). One value serves a whole command: a key accepted at the prompt counts for that release
/// now, and for everything else from the next command.
pub const KnownPublishers = struct {
    host: PrebuiltHost,
    entries: []trust.AllowedSignerEntry = &.{},
    /// Why the keys could not be read. A question about a publisher then has no answer.
    load_error: ?trust.Error,

    /// For a replay, which never asks.
    pub const unread: KnownPublishers = .{ .host = .{}, .load_error = trust.Error.IoFailed };

    /// Reads the keys. A command does this once at its start, so a key that a prompt of the same
    /// command adds changes no answer.
    pub fn init(a: Allocator, host: PrebuiltHost) error{OutOfMemory}!KnownPublishers {
        const entries = trust.loadAllowedSigners(a, host.home_env) catch |err| switch (err) {
            trust.Error.OutOfMemory => return error.OutOfMemory,
            else => return .{ .host = host, .load_error = err },
        };
        return .{ .host = host, .entries = entries, .load_error = null };
    }

    pub fn deinit(self: *KnownPublishers, a: Allocator) void {
        trust.freeEntries(a, self.entries);
        self.entries = &.{};
    }

    pub fn contains(self: *const KnownPublishers, repo_slug: []const u8) error{InvalidReleaseSignature}!bool {
        if (trust.isOfficialRepoSlug(repo_slug)) return true;
        const owner = slugOwner(repo_slug) orelse return false;
        for (self.host.trust_publishers) |t| {
            if (std.ascii.eqlIgnoreCase(t.owner, owner)) return true;
        }
        if (self.load_error) |err| {
            std.debug.print("qpk: cannot read the trusted publishers in allowed_signers ({s})\n", .{@errorName(err)});
            return error.InvalidReleaseSignature;
        }
        for (self.entries) |e| {
            if (std.ascii.eqlIgnoreCase(e.owner, owner)) return true;
        }
        return false;
    }
};

const SignatureVerdict = enum {
    verified,
    untrusted_third_party_fallback,
};

/// Verifies `SHA256SUMS.sig` BEFORE any archive (ready-built or source) of the release is used (#1550):
/// - `quicksilver-ai/*`: with the built-in keys only. A missing or wrong signature fails closed.
/// - Every other publisher: `trust.verifyThirdPartySshRelease`, which fails closed when a key is known.
pub fn verifyReleaseSignature(
    a: Allocator,
    io: std.Io,
    repo_slug: []const u8,
    host: PrebuiltHost,
    wants_prebuilt: bool,
    sums_body: []const u8,
    sums_map: *const std.StringArrayHashMapUnmanaged([64]u8),
    sig_bytes_opt: ?[]const u8,
    rel_pub_bytes_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!SignatureVerdict {
    const checked = if (trust.isOfficialRepoSlug(repo_slug)) blk: {
        const keys = if (comptime builtin.is_test) (host.unit_test_official_keys orelse trust.OFFICIAL_KEYS) else trust.OFFICIAL_KEYS;
        break :blk trust.verifyOfficialRelease(a, io, keys, repo_slug, sums_body, sums_map, sig_bytes_opt, tool_env);
    } else blk: {
        const owner = slugOwner(repo_slug) orelse return error.InvalidReleaseSignature;
        break :blk trust.verifyThirdPartySshRelease(
            a,
            io,
            owner,
            repo_slug,
            host.home_env,
            host.trust_publishers,
            wants_prebuilt,
            wants_prebuilt and host.allow_tty_trust_prompt,
            sums_body,
            sums_map,
            sig_bytes_opt,
            rel_pub_bytes_opt,
            tool_env,
        );
    };
    const outcome = checked catch |err| switch (err) {
        trust.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseSignature,
    };
    return switch (outcome) {
        .verified => .verified,
        .untrusted_fallback => .untrusted_third_party_fallback,
        .failed_closed => error.InvalidReleaseSignature,
    };
}

pub const AuthorizedArchive = struct {
    asset: *const MetadataAsset,
    selection_note: []const u8,
    /// With a key that qpk knows, or one that a parent names.
    signature_verified: bool,
    /// With a key that the user accepted, or that a trusted parent names. What this release says about the
    /// keys of its own dependencies then counts like the user's word.
    trusted: bool = false,
    /// Who signed it, if somebody asked for a certain key.
    signer: ?trust.Fingerprint = null,
};

/// Single owner answering "may this release archive be used?" (#1550).
/// Enforces all three release-authorization invariants before any archive is downloaded:
/// 1. Asset `kind` and its intended use MUST agree (`source_archive` must be `kind: "source"`).
/// 2. Whenever a publisher key is known (the built-in keys of `quicksilver-ai/*`,
///    `~/.config/qpk/allowed_signers`, or `--trust-publisher`), `SHA256SUMS.sig` MUST verify BEFORE any archive (ready-built OR source) is authorized.
/// 3. Without a known key, a ready-built archive is never authorized (unless interactive TTY
///    TOFU verifies and records the key); only the `kind: "source"` archive (`meta.source_archive`)
///    is authorized, and post-extract verification refuses any ready-built binaries inside it.
/// 4. The signer satisfies `publisher_key:` of every parent, and is not a key that the user revoked. Such a
///    line of a trusted parent takes the place of the question, if no key of the publisher is known.
pub fn authorizeReleaseArchive(
    a: Allocator,
    io: std.Io,
    meta: *const ReleaseMetadata,
    initial_choice: *const ArchiveChoice,
    locked_archive_name: ?[]const u8,
    pkg_name: []const u8,
    repo_slug: []const u8,
    host: PrebuiltHost,
    sums_body: []const u8,
    sums_map: *const std.StringArrayHashMapUnmanaged([64]u8),
    sig_bytes_opt: ?[]const u8,
    rel_pub_bytes_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!AuthorizedArchive {
    const src_asset = meta.findSourceArchive() orelse return error.InvalidReleaseMetadata;
    const candidate = initial_choice.asset;
    if (!candidate.is_prebuilt and !std.mem.eql(u8, candidate.name, meta.source_archive)) {
        return error.InvalidReleaseMetadata;
    }

    const signer = trust.checkReleaseSigner(
        a,
        io,
        slugOwner(repo_slug) orelse return error.InvalidReleaseSignature,
        repo_slug,
        host.home_env,
        host.key_lines,
        sums_body,
        sig_bytes_opt,
        tool_env,
    ) catch |err| return if (err == error.OutOfMemory) error.OutOfMemory else error.InvalidReleaseSignature;
    // A named key fills a gap: it counts only for a publisher whose key qpk does not know.
    const named = for (host.key_lines) |*line| {
        if (line.trusted) break !try isKnownPublisher(a, host, repo_slug);
    } else false;

    const sig_verdict: SignatureVerdict = if (named) .verified else try verifyReleaseSignature(
        a,
        io,
        repo_slug,
        host,
        candidate.is_prebuilt,
        sums_body,
        sums_map,
        sig_bytes_opt,
        rel_pub_bytes_opt,
        tool_env,
    );

    if (sig_verdict == .verified) {
        return .{
            .asset = candidate,
            .selection_note = initial_choice.selection_note,
            .signature_verified = true,
            .trusted = true,
            .signer = signer,
        };
    }
    // Every line holds, but none of them can take the place of the question about the publisher.
    const named_signer = host.key_lines.len > 0;

    // `.untrusted_third_party_fallback`: no known key for this third-party publisher.
    // Ready-built archives are never allowed without a verified signature.
    if (candidate.is_prebuilt) {
        if (locked_archive_name != null) {
            const owner = slugOwner(repo_slug) orelse repo_slug;
            std.debug.print(
                "qpk: refusing locked ready-built archive '{s}' for '{s}': no trusted publisher key (run {f}, pass `--trust-publisher`, or relock with {f})\n",
                .{ candidate.name, pkg_name, process_scope.here(&.{.{ .id = .trust_add, .args = &.{ owner, "<key>" } }}), process_scope.here(&.{.{ .id = .lock, .args = &.{"--from-source"} }}) },
            );
            return error.InvalidReleaseSignature;
        }
        return .{
            .asset = src_asset,
            .selection_note = SOURCE_FALLBACK_UNSIGNED_THIRD_PARTY_NOTE,
            .signature_verified = named_signer,
            .signer = signer,
        };
    }

    return .{
        .asset = src_asset,
        .selection_note = initial_choice.selection_note,
        .signature_verified = named_signer,
        .signer = signer,
    };
}

fn isKnownPublisher(a: Allocator, host: PrebuiltHost, repo_slug: []const u8) Error!bool {
    var known: KnownPublishers = try .init(a, host);
    defer known.deinit(a);
    return known.contains(repo_slug);
}

test "error-path: isKnownPublisher" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(std.testing.io, ".config/qpk");
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = ".config/qpk/allowed_signers",
        .data = "dave ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAIAABAgMEBQYHCAkKCwwNDg8QERITFBUWFxgZGhscHR4f\n",
    });
    const home = try tmp.dir.realPathFileAlloc(std.testing.io, ".", std.testing.allocator);
    defer std.testing.allocator.free(home);
    const runs = try @import("qsgate").run(struct {
        fn body(a: Allocator, home_path: []const u8) !void {
            const host: PrebuiltHost = .{
                .trust_publishers = &.{.{ .owner = @constCast("bob"), .fingerprint = @constCast("") }},
                .home_env = .{ .home = home_path },
            };
            for ([_][]const u8{ "Bob/child", "Dave/child", "quicksilver-ai/quicksilver" }) |slug| {
                try std.testing.expect(try isKnownPublisher(a, host, slug));
            }
            try std.testing.expect(!try isKnownPublisher(a, host, "carol/child"));
        }
    }.body, .{@as([]const u8, home)});
    try std.testing.expect(runs >= 2);
}

/// Single Zig owner for listing a `github:<owner>/<repo>` repository's public releases (#1549).
/// Walks `Link: <...>; rel="next"` pagination pages to completion (filtering drafts and prereleases).
/// - Returns `null` ONLY on explicit `QPK_GITHUB_API_URL=off` opt-out, HTTP 404 on page 1,
///   or a definitive empty public release list across all pages.
/// - Fails closed with `error.ReleasePageLimitExceeded` if pagination exceeds `MAX_RELEASE_PAGES`,
///   and `error.CommandFailed` on transport errors, rate limits (403/429), or 5xx.
pub fn fetchPublicReleasesAlloc(
    a: Allocator,
    io: std.Io,
    repo_slug: []const u8,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!?[]PublicRelease {
    const base = (try resolveGithubApiBase(api_base_opt)) orelse return null;

    var all: std.ArrayListUnmanaged(PublicRelease) = .empty;
    errdefer {
        for (all.items) |*r| r.deinit(a);
        all.deinit(a);
    }

    var next_url: ?[]u8 = try std.fmt.allocPrint(a, "{s}/repos/{s}/releases?per_page=100&page=1", .{ base, repo_slug });
    defer if (next_url) |u| a.free(u);

    var page: usize = 1;
    while (next_url) |cur_url| : (page += 1) {
        var res = try runGithubApiAlloc(a, io, "GitHub Releases API", cur_url, tool_env);
        defer res.deinit(a);

        const resp = try parseHttpResponse(res.stdout);
        if (resp.status_code == 404 and page == 1) {
            return null;
        }
        if (resp.status_code != 200) {
            reportApiHttpFailure(repo_slug, resp);
            return error.CommandFailed;
        }

        const trimmed = std.mem.trim(u8, resp.body, " \t\r\n");
        if (trimmed.len == 0 or trimmed[0] != '[') return error.InvalidReleaseMetadata;

        const raw_count = try parsePublicReleasesPageJsonAlloc(a, trimmed, &all);

        var following: ?[]u8 = null;
        if (resp.next_link) |link_url| {
            try validateNextPageUrl(base, link_url);
            if (page >= MAX_RELEASE_PAGES) {
                std.debug.print(
                    "qpk: GitHub Releases pagination for '{s}' exceeded page cap ({d} pages)\n",
                    .{ repo_slug, MAX_RELEASE_PAGES },
                );
                return error.ReleasePageLimitExceeded;
            }
            following = try a.dupe(u8, link_url);
        } else if (raw_count >= 100) {
            if (page >= MAX_RELEASE_PAGES) {
                std.debug.print(
                    "qpk: GitHub Releases pagination for '{s}' exceeded page cap ({d} pages)\n",
                    .{ repo_slug, MAX_RELEASE_PAGES },
                );
                return error.ReleasePageLimitExceeded;
            }
            following = try std.fmt.allocPrint(a, "{s}/repos/{s}/releases?per_page=100&page={d}", .{ base, repo_slug, page + 1 });
        }
        a.free(cur_url);
        next_url = following;
        if (raw_count == 0 and resp.next_link == null) break;
    }

    if (all.items.len == 0) {
        all.deinit(a);
        return null;
    }
    return try all.toOwnedSlice(a);
}

pub const TagVerificationResult = struct {
    object_type: []u8,
    object_sha: []u8,
    verified: bool,
    reason: []u8,

    pub fn deinit(self: *TagVerificationResult, a: Allocator) void {
        a.free(self.object_type);
        a.free(self.object_sha);
        a.free(self.reason);
    }
};

/// Parses `GET /repos/{slug}/git/tags/{tag_obj_sha}` JSON into `(object.type, object.sha,
/// verification.verified, verification.reason)`.
pub fn parseGithubTagVerificationJsonAlloc(a: Allocator, raw_json: []const u8) Error!TagVerificationResult {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer parsed.deinit();

    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidReleaseMetadata,
    };
    const obj_tbl = switch (root.get("object") orelse return error.InvalidReleaseMetadata) {
        .object => |o| o,
        else => return error.InvalidReleaseMetadata,
    };
    const obj_type_s = switch (obj_tbl.get("type") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const obj_sha_s = switch (obj_tbl.get("sha") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const ver_tbl = switch (root.get("verification") orelse return error.InvalidReleaseMetadata) {
        .object => |o| o,
        else => return error.InvalidReleaseMetadata,
    };
    const verified = switch (ver_tbl.get("verified") orelse return error.InvalidReleaseMetadata) {
        .bool => |b| b,
        else => return error.InvalidReleaseMetadata,
    };
    const reason_s: []const u8 = if (ver_tbl.get("reason")) |rv| switch (rv) {
        .string => |s| s,
        else => "unknown",
    } else "unknown";

    const ot_d = try a.dupe(u8, obj_type_s);
    errdefer a.free(ot_d);
    const os_d = try a.dupe(u8, obj_sha_s);
    errdefer a.free(os_d);
    const r_d = try a.dupe(u8, reason_s);
    return .{
        .object_type = ot_d,
        .object_sha = os_d,
        .verified = verified,
        .reason = r_d,
    };
}

/// Queries GitHub's Git Tags API (`GET /repos/{slug}/git/tags/{tag_obj_sha}`) to verify
/// that GitHub recognizes the signed annotated tag object and binds it to `object.sha` (#1549).
pub fn fetchGithubTagVerificationAlloc(
    a: Allocator,
    io: std.Io,
    repo_slug: []const u8,
    tag_obj_sha: []const u8,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!TagVerificationResult {
    const base = (try resolveGithubApiBase(api_base_opt)) orelse {
        std.debug.print(
            "qpk: cannot verify GitHub tag '{s}' for '{s}': QPK_GITHUB_API_URL is disabled ('off')\n",
            .{ tag_obj_sha, repo_slug },
        );
        return error.CommandFailed;
    };
    const url = try std.fmt.allocPrint(a, "{s}/repos/{s}/git/tags/{s}", .{ base, repo_slug, tag_obj_sha });
    defer a.free(url);

    var res = try runGithubApiAlloc(a, io, "GitHub Git Tags API", url, tool_env);
    defer res.deinit(a);

    const resp = try parseHttpResponse(res.stdout);
    if (resp.status_code != 200) {
        reportApiHttpFailure(repo_slug, resp);
        return error.CommandFailed;
    }
    return try parseGithubTagVerificationJsonAlloc(a, std.mem.trim(u8, resp.body, " \t\r\n"));
}

/// Discovers custom `package.tag_prefix` scopes (e.g. `qpk` for `quickpack`) from public
/// release assets (`<pkg>-<ver>-source.tar.gz`) so `^` resolution matches `<prefix>-v<ver>`
/// tags using the same single tag-prefix convention as `qpk publish` (#1549).
pub fn collectReleaseTagPrefixesForPackageAlloc(
    a: Allocator,
    releases: []const PublicRelease,
    pkg_scopes: []const []const u8,
) Allocator.Error![][]u8 {
    var out: std.ArrayListUnmanaged([]u8) = .empty;
    errdefer {
        for (out.items) |s| a.free(s);
        out.deinit(a);
    }

    for (releases) |*rel| {
        const dash_v = std.mem.lastIndexOf(u8, rel.tag, "-v") orelse continue;
        const prefix = rel.tag[0..dash_v];
        const ver_str = rel.tag[dash_v + 2 ..];
        if (prefix.len == 0 or semver.parseTagVersion(rel.tag, &.{prefix}, false) == null) continue;

        var matches_pkg = false;
        for (pkg_scopes) |scope| {
            if (std.mem.eql(u8, scope, prefix)) {
                matches_pkg = false;
                break;
            }
            const expected_src = try manifest.sourceArchiveNameAlloc(a, scope, ver_str);
            defer a.free(expected_src);
            if (rel.findAsset(expected_src) != null) {
                matches_pkg = true;
                break;
            }
        }
        if (!matches_pkg) continue;

        var dup = false;
        for (out.items) |prev| {
            if (std.mem.eql(u8, prev, prefix)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            const duped = try a.dupe(u8, prefix);
            errdefer a.free(duped);
            try out.append(a, duped);
        }
    }
    return out.toOwnedSlice(a);
}

/// Filters `git ls-remote` output to retain ONLY `refs/tags/<tag>` (and `^{}`) lines
/// matching a public release in `releases` AND belonging to the target package (`scopes`,
/// `allow_unscoped`). Returns `null` if zero tags for this package have a public release
/// so a package with only version tags still resolves even when another package in the
/// same repository has public releases.
pub fn filterListingByPublicReleasesAlloc(
    a: Allocator,
    ls_remote_stdout: []const u8,
    releases: []const PublicRelease,
    scopes: []const []const u8,
    allow_unscoped: bool,
) Allocator.Error!?[]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(a);

    var lines = std.mem.splitScalar(u8, ls_remote_stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfAny(u8, line, "\t ") orelse continue;
        const ref = std.mem.trim(u8, line[tab + 1 ..], " \t");
        if (!std.mem.startsWith(u8, ref, "refs/tags/")) continue;
        var tag = ref["refs/tags/".len..];
        if (std.mem.endsWith(u8, tag, "^{}")) {
            tag = tag[0 .. tag.len - 3];
        }
        if (semver.parseTagVersion(tag, scopes, allow_unscoped) == null) continue;
        var is_pub = false;
        for (releases) |r| {
            if (std.mem.eql(u8, r.tag, tag)) {
                is_pub = true;
                break;
            }
        }
        if (is_pub) {
            try out.appendSlice(a, line);
            try out.append(a, '\n');
        }
    }

    if (out.items.len == 0) {
        out.deinit(a);
        return null;
    }
    return try out.toOwnedSlice(a);
}

/// The limit for `release.json` and `SHA256SUMS`. An install takes an answer of 16 MiB, with its headers.
pub const RELEASE_TEXT_MAX_BYTES: usize = 15 * 1024 * 1024;

pub fn parseReleaseMetadataJsonAlloc(a: Allocator, raw_json: []const u8) Error!ReleaseMetadata {
    var parsed = qsyaml.json.parseFromSlice(std.json.Value, a, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer parsed.deinit();

    const obj = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidReleaseMetadata,
    };
    const schema_val = obj.get("schema") orelse return error.InvalidReleaseMetadata;
    switch (schema_val) {
        .integer => |n| if (n != 1) return error.InvalidReleaseMetadata,
        else => return error.InvalidReleaseMetadata,
    }

    const pkg_s = switch (obj.get("package") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const ver_s = switch (obj.get("version") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const tag_s = switch (obj.get("tag") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const commit_s = switch (obj.get("commit") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    const src_s = switch (obj.get("source_archive") orelse return error.InvalidReleaseMetadata) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    };
    if (pkg_s.len == 0 or tag_s.len == 0 or !manifest.isFullCommitSha(commit_s)) {
        return error.InvalidReleaseMetadata;
    }
    if (!manifest.isSafeReleaseVersion(ver_s)) {
        std.debug.print(
            "qpk: release '{s}' has invalid version '{s}' ({s}); republish without +build metadata and within 128 characters\n",
            .{ tag_s, ver_s, manifest.PACKAGE_NAME_RULES },
        );
        return error.InvalidReleaseMetadata;
    }
    if (!manifest.isSafeReleaseAssetName(src_s)) {
        std.debug.print(
            "qpk: release '{s}' has invalid source_archive '{s}' ({s}); republish with a shorter safe filename\n",
            .{ tag_s, src_s, manifest.PACKAGE_NAME_RULES },
        );
        return error.InvalidReleaseMetadata;
    }

    const source_layout: ?SourceLayout = if (obj.get("source_layout")) |slv| switch (slv) {
        .string => |s| SourceLayout.fromString(s) orelse {
            std.debug.print(
                "qpk: release.json for '{s}' has unsupported source_layout '{s}' (expected 'package_root' or 'closure')\n",
                .{ tag_s, s },
            );
            return error.InvalidReleaseMetadata;
        },
        else => return error.InvalidReleaseMetadata,
    } else null;

    const raw_source_subdir: ?[]const u8 = if (obj.get("source_subdir")) |ssv| switch (ssv) {
        .string => |s| s,
        else => return error.InvalidReleaseMetadata,
    } else null;

    const norm_source_subdir: ?[]const u8 = if (source_layout) |sl| switch (sl) {
        .package_root => blk_pr: {
            if (raw_source_subdir != null) {
                std.debug.print(
                    "qpk: release.json for '{s}' has source_layout=package_root with unexpected source_subdir\n",
                    .{tag_s},
                );
                return error.InvalidReleaseMetadata;
            }
            break :blk_pr null;
        },
        .closure => blk_cl: {
            const raw_sd = raw_source_subdir orelse {
                std.debug.print(
                    "qpk: release.json for '{s}' has source_layout=closure without required source_subdir\n",
                    .{tag_s},
                );
                return error.InvalidReleaseMetadata;
            };
            const norm = manifest.normalizeRelativeSubdir(raw_sd) orelse {
                std.debug.print(
                    "qpk: release.json for '{s}' has invalid source_subdir '{s}'\n",
                    .{ tag_s, raw_sd },
                );
                return error.InvalidReleaseMetadata;
            };
            break :blk_cl norm;
        },
    } else blk_leg: {
        if (raw_source_subdir != null) {
            std.debug.print(
                "qpk: release.json for '{s}' sets source_subdir without source_layout\n",
                .{tag_s},
            );
            return error.InvalidReleaseMetadata;
        }
        break :blk_leg null;
    };

    const pkg_d = try a.dupe(u8, pkg_s);
    errdefer a.free(pkg_d);
    const ver_d = try a.dupe(u8, ver_s);
    errdefer a.free(ver_d);
    const tag_d = try a.dupe(u8, tag_s);
    errdefer a.free(tag_d);
    const com_d = try a.dupe(u8, commit_s);
    errdefer a.free(com_d);
    const src_d = try a.dupe(u8, src_s);
    errdefer a.free(src_d);
    const sub_d = if (norm_source_subdir) |ns| try a.dupe(u8, ns) else null;
    errdefer if (sub_d) |s| a.free(s);

    var meta: ReleaseMetadata = .{
        .package = pkg_d,
        .version = ver_d,
        .tag = tag_d,
        .commit = com_d,
        .source_archive = src_d,
        .source_layout = source_layout,
        .source_subdir = sub_d,
    };
    errdefer {
        for (meta.assets.items) |*ma| ma.deinit(a);
        meta.assets.deinit(a);
    }

    const assets_val = obj.get("assets") orelse return error.InvalidReleaseMetadata;
    const assets_arr = switch (assets_val) {
        .array => |arr| arr,
        else => return error.InvalidReleaseMetadata,
    };

    for (assets_arr.items) |item| {
        const ao = switch (item) {
            .object => |o| o,
            else => return error.InvalidReleaseMetadata,
        };
        const name_s = switch (ao.get("name") orelse return error.InvalidReleaseMetadata) {
            .string => |s| s,
            else => return error.InvalidReleaseMetadata,
        };
        const sha_s = switch (ao.get("sha256") orelse return error.InvalidReleaseMetadata) {
            .string => |s| s,
            else => return error.InvalidReleaseMetadata,
        };
        const kind_s = switch (ao.get("kind") orelse return error.InvalidReleaseMetadata) {
            .string => |s| s,
            else => return error.InvalidReleaseMetadata,
        };
        if (!manifest.isSafeReleaseAssetName(name_s)) {
            std.debug.print(
                "qpk: release '{s}' has invalid asset name '{s}' ({s}); republish with a shorter safe filename\n",
                .{ tag_s, name_s, manifest.PACKAGE_NAME_RULES },
            );
            return error.InvalidReleaseMetadata;
        }
        if (!isLowerHex64(sha_s)) return error.InvalidReleaseMetadata;
        const is_prebuilt = std.mem.eql(u8, kind_s, "prebuilt");
        if (!is_prebuilt and !std.mem.eql(u8, kind_s, "source")) return error.InvalidReleaseMetadata;
        for (meta.assets.items) |prev| {
            if (std.mem.eql(u8, prev.name, name_s)) return error.InvalidReleaseMetadata;
        }
        if (!is_prebuilt) {
            // `kind: "source"` assets may only carry `name`, `sha256`, `kind` (never prebuilt
            // metadata like `os`, `arch`, `backend`, `abi`, or `binaries`).
            var skit = ao.iterator();
            while (skit.next()) |skv| {
                const sk = skv.key_ptr.*;
                if (!std.mem.eql(u8, sk, "name") and !std.mem.eql(u8, sk, "sha256") and !std.mem.eql(u8, sk, "kind")) {
                    return error.InvalidReleaseMetadata;
                }
            }
        }

        var ma: MetadataAsset = .{
            .name = try a.dupe(u8, name_s),
            .sha256 = sha_s[0..64].*,
            .is_prebuilt = is_prebuilt,
        };
        errdefer ma.deinit(a);

        if (is_prebuilt) {
            // Wrong JSON types on known prebuilt constraint keys mark the prebuilt asset
            // non-matching (`has_unknown_constraint = true`) rather than aborting the whole
            // `release.json`, so `--from-source` and source fallback keep working cleanly.
            var kit = ao.iterator();
            while (kit.next()) |kv| {
                const k = kv.key_ptr.*;
                const v = kv.value_ptr.*;
                if (std.mem.eql(u8, k, "name") or std.mem.eql(u8, k, "sha256") or std.mem.eql(u8, k, "kind")) {
                    continue;
                } else if (std.mem.eql(u8, k, "os")) {
                    if (v != .string or v.string.len == 0) {
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.os = try a.dupe(u8, v.string);
                } else if (std.mem.eql(u8, k, "arch")) {
                    if (v != .string or v.string.len == 0) {
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.arch = try a.dupe(u8, v.string);
                } else if (std.mem.eql(u8, k, "min_os")) {
                    if (v != .string or v.string.len == 0) {
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.min_os = try a.dupe(u8, v.string);
                } else if (std.mem.eql(u8, k, "min_cpu")) {
                    ma.min_cpu = parseMinCpu(v) orelse {
                        ma.has_unknown_constraint = true;
                        continue;
                    };
                } else if (std.mem.eql(u8, k, "backend")) {
                    if (v != .string or v.string.len == 0) {
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.backend = try a.dupe(u8, v.string);
                } else if (std.mem.eql(u8, k, "library")) {
                    if (v != .string or !std.mem.eql(u8, v.string, "default")) {
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.library_default = true;
                } else if (std.mem.eql(u8, k, "min_metal")) {
                    if (v != .string or v.string.len == 0) {
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.min_metal = try a.dupe(u8, v.string);
                } else if (std.mem.eql(u8, k, "gpu_families")) {
                    const arr = switch (v) {
                        .array => |ar| ar,
                        else => {
                            ma.has_unknown_constraint = true;
                            continue;
                        },
                    };
                    if (arr.items.len == 0) {
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    var fams: std.ArrayListUnmanaged([]u8) = .empty;
                    errdefer {
                        for (fams.items) |f| a.free(f);
                        fams.deinit(a);
                    }
                    var bad_elem = false;
                    for (arr.items) |fi| {
                        const fs = switch (fi) {
                            .string => |s| s,
                            else => {
                                bad_elem = true;
                                break;
                            },
                        };
                        if (fs.len == 0) {
                            bad_elem = true;
                            break;
                        }
                        try fams.ensureUnusedCapacity(a, 1);
                        fams.appendAssumeCapacity(try a.dupe(u8, fs));
                    }
                    if (bad_elem) {
                        for (fams.items) |f| a.free(f);
                        fams.deinit(a);
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.gpu_families = try fams.toOwnedSlice(a);
                } else if (std.mem.eql(u8, k, "required_features")) {
                    const arr = switch (v) {
                        .array => |ar| ar,
                        else => {
                            ma.has_unknown_constraint = true;
                            continue;
                        },
                    };
                    var feats: std.ArrayListUnmanaged([]u8) = .empty;
                    errdefer {
                        for (feats.items) |f| a.free(f);
                        feats.deinit(a);
                    }
                    var bad_elem = false;
                    for (arr.items) |fi| {
                        const fs = switch (fi) {
                            .string => |s| s,
                            else => {
                                bad_elem = true;
                                break;
                            },
                        };
                        if (fs.len == 0) {
                            bad_elem = true;
                            break;
                        }
                        try feats.ensureUnusedCapacity(a, 1);
                        feats.appendAssumeCapacity(try a.dupe(u8, fs));
                    }
                    if (bad_elem) {
                        for (feats.items) |f| a.free(f);
                        feats.deinit(a);
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.required_features = try feats.toOwnedSlice(a);
                } else if (std.mem.eql(u8, k, "abi")) {
                    const abo = switch (v) {
                        .object => |o| o,
                        else => {
                            ma.has_unknown_constraint = true;
                            continue;
                        },
                    };
                    var ab: AbiSpec = .{};
                    var ait = abo.iterator();
                    while (ait.next()) |akv| {
                        const ak = akv.key_ptr.*;
                        const av = akv.value_ptr.*;
                        if (std.mem.eql(u8, ak, "backend_abi")) {
                            if (av != .integer or av.integer < 0 or av.integer > std.math.maxInt(u32)) {
                                ma.has_unknown_constraint = true;
                                continue;
                            }
                            ab.backend_abi = @intCast(av.integer);
                        } else if (std.mem.eql(u8, ak, "engine_abi")) {
                            if (av != .integer or av.integer < 0 or av.integer > std.math.maxInt(u32)) {
                                ma.has_unknown_constraint = true;
                                continue;
                            }
                            ab.engine_abi = @intCast(av.integer);
                        } else if (std.mem.eql(u8, ak, "model_abi")) {
                            if (av != .integer or av.integer < 0 or av.integer > std.math.maxInt(u32)) {
                                ma.has_unknown_constraint = true;
                                continue;
                            }
                            ab.model_abi = @intCast(av.integer);
                        } else {
                            // Unknown ABI constraint key -> non-matching (forward-compat fail-closed).
                            ma.has_unknown_constraint = true;
                        }
                    }
                    ma.abi = ab;
                } else if (std.mem.eql(u8, k, "binaries")) {
                    const arr = switch (v) {
                        .array => |ar| ar,
                        else => {
                            ma.has_unknown_constraint = true;
                            continue;
                        },
                    };
                    var bins: std.ArrayListUnmanaged(BinaryEntry) = .empty;
                    errdefer {
                        for (bins.items) |*b| b.deinit(a);
                        bins.deinit(a);
                    }
                    var bad_elem = false;
                    for (arr.items) |bi| {
                        const bo = switch (bi) {
                            .object => |o| o,
                            else => {
                                bad_elem = true;
                                break;
                            },
                        };
                        if (bo.count() != 2) {
                            bad_elem = true;
                            break;
                        }
                        const bp = switch (bo.get("path") orelse {
                            bad_elem = true;
                            break;
                        }) {
                            .string => |s| s,
                            else => {
                                bad_elem = true;
                                break;
                            },
                        };
                        const bs = switch (bo.get("sha256") orelse {
                            bad_elem = true;
                            break;
                        }) {
                            .string => |s| s,
                            else => {
                                bad_elem = true;
                                break;
                            },
                        };
                        if (!manifest.isSafeRelPath(bp) or !isLowerHex64(bs)) {
                            bad_elem = true;
                            break;
                        }
                        try bins.ensureUnusedCapacity(a, 1);
                        bins.appendAssumeCapacity(.{
                            .path = try a.dupe(u8, bp),
                            .sha256 = bs[0..64].*,
                        });
                    }
                    if (bad_elem) {
                        for (bins.items) |*b| b.deinit(a);
                        bins.deinit(a);
                        ma.has_unknown_constraint = true;
                        continue;
                    }
                    ma.binaries = try bins.toOwnedSlice(a);
                } else {
                    // Unknown constraint key on prebuilt asset -> non-matching (forward-compat fail-closed).
                    ma.has_unknown_constraint = true;
                }
            }
        }
        try meta.assets.append(a, ma);
    }

    // Asset kind and use MUST agree: `source_archive` must name an asset in `assets` with
    // `kind == "source"` (never a `kind == "prebuilt"` archive or an undeclared name).
    if (meta.findSourceArchive() == null) {
        std.debug.print(
            "qpk: invalid release.json for '{s}': source_archive '{s}' does not name a kind=\"source\" asset\n",
            .{ meta.tag, meta.source_archive },
        );
        return error.InvalidReleaseMetadata;
    }

    return meta;
}

fn buildSelectedArchiveAlloc(
    a: Allocator,
    meta: *const ReleaseMetadata,
    auth: *const AuthorizedArchive,
    download_url: []const u8,
    src_asset: *const MetadataAsset,
    src_download_url: []const u8,
) Allocator.Error!SelectedReleaseArchive {
    const chosen = auth.asset;
    const pkg_name_d = try a.dupe(u8, meta.package);
    errdefer a.free(pkg_name_d);
    const tag_d = try a.dupe(u8, meta.tag);
    errdefer a.free(tag_d);
    const com_d = try a.dupe(u8, meta.commit);
    errdefer a.free(com_d);
    const name_d = try a.dupe(u8, chosen.name);
    errdefer a.free(name_d);
    const url_d = try a.dupe(u8, download_url);
    errdefer a.free(url_d);
    const src_name_d = try a.dupe(u8, src_asset.name);
    errdefer a.free(src_name_d);
    const src_url_d = try a.dupe(u8, src_download_url);
    errdefer a.free(src_url_d);
    const src_sub_d = if (meta.source_subdir) |s| try a.dupe(u8, s) else null;
    errdefer if (src_sub_d) |s| a.free(s);
    const os_d = if (chosen.os) |s| try a.dupe(u8, s) else null;
    errdefer if (os_d) |s| a.free(s);
    const arch_d = if (chosen.arch) |s| try a.dupe(u8, s) else null;
    errdefer if (arch_d) |s| a.free(s);
    const min_os_d = if (chosen.min_os) |s| try a.dupe(u8, s) else null;
    errdefer if (min_os_d) |s| a.free(s);
    const backend_d = if (chosen.backend) |s| try a.dupe(u8, s) else null;
    errdefer if (backend_d) |s| a.free(s);
    const bins_d = try cloneBinaryEntries(a, chosen.binaries);
    errdefer freeBinaryEntries(a, bins_d);
    const note_d = try a.dupe(u8, auth.selection_note);
    return .{
        .package_name = pkg_name_d,
        .tag = tag_d,
        .commit = com_d,
        .asset_name = name_d,
        .download_url = url_d,
        .sha256 = chosen.sha256,
        .source_asset_name = src_name_d,
        .source_download_url = src_url_d,
        .source_sha256 = src_asset.sha256,
        .source_layout = meta.source_layout,
        .source_subdir = src_sub_d,
        .is_prebuilt = chosen.is_prebuilt,
        .release_has_ready_built = meta.hasReadyBuilt(),
        .signature_verified = auth.signature_verified,
        .trusted = auth.trusted,
        .signer = auth.signer,
        .os = os_d,
        .arch = arch_d,
        .min_os = min_os_d,
        .backend = backend_d,
        .library_default = chosen.library_default,
        .abi = chosen.abi,
        .binaries = bins_d,
        .selection_note = note_d,
    };
}

fn fetchOptionalReleaseFileAlloc(
    a: Allocator,
    io: std.Io,
    repo_slug: []const u8,
    context: []const u8,
    url: []const u8,
    tool_env: tools.EnvLookup,
) Error!?[]u8 {
    try validateGithubApiBase(url);
    var res = try runGithubApiAlloc(a, io, context, url, tool_env);
    defer res.deinit(a);
    const http = try parseHttpResponse(res.stdout);
    if (http.status_code == 404) return null;
    if (http.status_code != 200) {
        reportApiHttpFailure(repo_slug, http);
        return error.CommandFailed;
    }
    return try a.dupe(u8, http.body);
}

/// Refuses a release if `SHA256SUMS` does not list `name` with the digest `want`.
fn checkListedDigest(
    sums: *const std.StringArrayHashMapUnmanaged([64]u8),
    slug: []const u8,
    tag: []const u8,
    name: []const u8,
    want: *const [64]u8,
) Error!void {
    const listed = sums.get(name) orelse {
        std.debug.print("qpk: release '{s}' of '{s}' is incomplete: SHA256SUMS does not list '{s}'\n", .{ tag, slug, name });
        return error.InvalidReleaseMetadata;
    };
    if (!std.mem.eql(u8, &listed, want)) {
        std.debug.print("qpk: release '{s}' of '{s}' is inconsistent: SHA256SUMS has a different digest for '{s}'\n", .{ tag, slug, name });
        return error.ArchiveDigestMismatch;
    }
}

fn reportNotUploaded(slug: []const u8, tag: []const u8, name: []const u8) void {
    std.debug.print("qpk: release '{s}' of '{s}' is incomplete: '{s}' is not uploaded\n", .{ tag, slug, name });
}

fn uploadedAsset(release: *const PublicRelease, slug: []const u8, name: []const u8) Error!*const ReleaseAssetInfo {
    return release.findAsset(name) orelse {
        reportNotUploaded(slug, release.tag, name);
        return error.InvalidReleaseMetadata;
    };
}

/// Resolves and validates `release.json` + `SHA256SUMS` (+ `SHA256SUMS.sig` for prebuilt)
/// for a public release `tag` against `expected_commit`, returning the verified archive
/// download URL, SHA-256, binaries allowlist, and one-line selection note (#1549 + #1641).
pub fn resolveVerifiedArchiveForRelease(
    a: Allocator,
    io: std.Io,
    repo_slug: []const u8,
    release: *const PublicRelease,
    expected_commit: []const u8,
    host: PrebuiltHost,
    from_source: bool,
    tool_env: tools.EnvLookup,
) Error!?SelectedReleaseArchive {
    const meta_asset = release.findAsset("release.json") orelse return null;
    const sums_asset = release.findAsset("SHA256SUMS") orelse {
        std.debug.print("qpk: release '{s}' of '{s}' is incomplete: 'SHA256SUMS' is not uploaded, so qpk does not use this release\n", .{ release.tag, repo_slug });
        return null;
    };
    try validateGithubApiBase(meta_asset.download_url);
    try validateGithubApiBase(sums_asset.download_url);

    var meta_res = try runGithubApiAlloc(a, io, "GitHub release.json fetch", meta_asset.download_url, tool_env);
    defer meta_res.deinit(a);
    const meta_http = try parseHttpResponse(meta_res.stdout);
    if (meta_http.status_code != 200) {
        reportApiHttpFailure(repo_slug, meta_http);
        return error.CommandFailed;
    }

    var sums_res = try runGithubApiAlloc(a, io, "GitHub SHA256SUMS fetch", sums_asset.download_url, tool_env);
    defer sums_res.deinit(a);
    const sums_http = try parseHttpResponse(sums_res.stdout);
    if (sums_http.status_code != 200) {
        reportApiHttpFailure(repo_slug, sums_http);
        return error.CommandFailed;
    }

    var meta = try parseReleaseMetadataJsonAlloc(a, meta_http.body);
    defer meta.deinit(a);

    if (!std.mem.eql(u8, meta.tag, release.tag) or !std.ascii.eqlIgnoreCase(meta.commit, expected_commit)) {
        std.debug.print(
            "qpk: release.json for '{s}' disagrees with tagged commit (got tag='{s}' commit='{s}', expected commit='{s}')\n",
            .{ release.tag, meta.tag, meta.commit, expected_commit },
        );
        return error.TagMoved;
    }

    var sums = publish_release.parseSha256SumsAlloc(a, sums_http.body) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer {
        var it = sums.iterator();
        while (it.next()) |kv| a.free(kv.key_ptr.*);
        sums.deinit(a);
    }

    try checkListedDigest(&sums, repo_slug, release.tag, "release.json", &fsopen.sha256BytesHex(meta_http.body));

    var choice = (try meta.selectArchiveForHost(a, host, from_source)) orelse return error.InvalidReleaseMetadata;
    defer choice.deinit(a);

    var sig_bytes: ?[]u8 = null;
    defer if (sig_bytes) |b| a.free(b);
    if (release.findAsset("SHA256SUMS.sig")) |sig_as| {
        sig_bytes = try fetchOptionalReleaseFileAlloc(a, io, repo_slug, "GitHub SHA256SUMS.sig fetch", sig_as.download_url, tool_env);
    }
    var pub_bytes: ?[]u8 = null;
    defer if (pub_bytes) |b| a.free(b);
    if (release.findAsset("release.pub")) |pub_as| {
        pub_bytes = try fetchOptionalReleaseFileAlloc(a, io, repo_slug, "GitHub release.pub fetch", pub_as.download_url, tool_env);
    }
    const auth = try authorizeReleaseArchive(
        a,
        io,
        &meta,
        &choice,
        null,
        meta.package,
        repo_slug,
        host,
        sums_http.body,
        &sums,
        sig_bytes,
        pub_bytes,
        tool_env,
    );
    const chosen = auth.asset;

    const src_asset = meta.findSourceArchive() orelse return error.InvalidReleaseMetadata;
    try checkListedDigest(&sums, repo_slug, release.tag, src_asset.name, &src_asset.sha256);
    const src_dl_asset = try uploadedAsset(release, repo_slug, src_asset.name);
    try validateGithubApiBase(src_dl_asset.download_url);

    try checkListedDigest(&sums, repo_slug, release.tag, chosen.name, &chosen.sha256);
    const dl_asset = try uploadedAsset(release, repo_slug, chosen.name);
    try validateGithubApiBase(dl_asset.download_url);
    return try buildSelectedArchiveAlloc(a, &meta, &auth, dl_asset.download_url, src_asset, src_dl_asset.download_url);
}

fn directReleaseDownloadBaseAlloc(a: Allocator, slug: []const u8, api_base: []const u8) Allocator.Error![]u8 {
    if (std.mem.eql(u8, api_base, DEFAULT_GITHUB_API_BASE)) {
        return std.fmt.allocPrint(a, "https://github.com/{s}/releases/download", .{slug});
    }
    return std.fmt.allocPrint(a, "{s}/download", .{api_base});
}

/// Resolves and verifies a pinned release archive directly from GitHub's release asset
/// download URL (`https://github.com/<slug>/releases/download/<tag>/...`) with ZERO
/// `api.github.com` listing calls, used for locked and `--frozen` installs (#1549 + #1641).
pub fn resolveVerifiedArchiveDirect(
    a: Allocator,
    io: std.Io,
    slug: []const u8,
    tag: []const u8,
    expected_commit: []const u8,
    host: PrebuiltHost,
    from_source: bool,
    locked_archive_name: ?[]const u8,
    pkg_name: []const u8,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!?SelectedReleaseArchive {
    const base = (try resolveGithubApiBase(api_base_opt)) orelse return null;
    const dl_base = try directReleaseDownloadBaseAlloc(a, slug, base);
    defer a.free(dl_base);

    const meta_url = try std.fmt.allocPrint(a, "{s}/{s}/release.json", .{ dl_base, tag });
    defer a.free(meta_url);
    const sums_url = try std.fmt.allocPrint(a, "{s}/{s}/SHA256SUMS", .{ dl_base, tag });
    defer a.free(sums_url);
    try validateGithubApiBase(meta_url);
    try validateGithubApiBase(sums_url);

    var meta_res = try runGithubApiAlloc(a, io, "GitHub release.json fetch", meta_url, tool_env);
    defer meta_res.deinit(a);
    const meta_http = try parseHttpResponse(meta_res.stdout);
    if (meta_http.status_code == 404) return null;
    if (meta_http.status_code != 200) {
        reportApiHttpFailure(slug, meta_http);
        return error.CommandFailed;
    }

    var sums_res = try runGithubApiAlloc(a, io, "GitHub SHA256SUMS fetch", sums_url, tool_env);
    defer sums_res.deinit(a);
    const sums_http = try parseHttpResponse(sums_res.stdout);
    if (sums_http.status_code == 404) {
        reportNotUploaded(slug, tag, "SHA256SUMS");
        return error.CommandFailed;
    }
    if (sums_http.status_code != 200) {
        reportApiHttpFailure(slug, sums_http);
        return error.CommandFailed;
    }

    var meta = try parseReleaseMetadataJsonAlloc(a, meta_http.body);
    defer meta.deinit(a);

    if (!std.mem.eql(u8, meta.tag, tag) or !std.ascii.eqlIgnoreCase(meta.commit, expected_commit)) {
        std.debug.print(
            "qpk: release.json for '{s}' disagrees with tagged commit (got tag='{s}' commit='{s}', expected commit='{s}')\n",
            .{ tag, meta.tag, meta.commit, expected_commit },
        );
        return error.TagMoved;
    }

    var sums = publish_release.parseSha256SumsAlloc(a, sums_http.body) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer {
        var it = sums.iterator();
        while (it.next()) |kv| a.free(kv.key_ptr.*);
        sums.deinit(a);
    }

    try checkListedDigest(&sums, slug, tag, "release.json", &fsopen.sha256BytesHex(meta_http.body));

    var choice = (try meta.selectLockedArchiveForHost(
        a,
        locked_archive_name,
        pkg_name,
        host,
        from_source,
    )) orelse return error.InvalidReleaseMetadata;
    defer choice.deinit(a);

    const sig_url = try std.fmt.allocPrint(a, "{s}/{s}/SHA256SUMS.sig", .{ dl_base, tag });
    defer a.free(sig_url);
    const sig_bytes = try fetchOptionalReleaseFileAlloc(a, io, slug, "GitHub SHA256SUMS.sig fetch", sig_url, tool_env);
    defer if (sig_bytes) |b| a.free(b);

    var pub_bytes: ?[]u8 = null;
    defer if (pub_bytes) |b| a.free(b);
    if (!trust.isOfficialRepoSlug(slug)) {
        const pub_url = try std.fmt.allocPrint(a, "{s}/{s}/release.pub", .{ dl_base, tag });
        defer a.free(pub_url);
        pub_bytes = try fetchOptionalReleaseFileAlloc(a, io, slug, "GitHub release.pub fetch", pub_url, tool_env);
    }

    const auth = try authorizeReleaseArchive(
        a,
        io,
        &meta,
        &choice,
        locked_archive_name,
        pkg_name,
        slug,
        host,
        sums_http.body,
        &sums,
        sig_bytes,
        pub_bytes,
        tool_env,
    );
    const chosen = auth.asset;

    const src_asset = meta.findSourceArchive() orelse return error.InvalidReleaseMetadata;
    try checkListedDigest(&sums, slug, tag, src_asset.name, &src_asset.sha256);
    const src_url = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ dl_base, tag, src_asset.name });
    defer a.free(src_url);
    try validateGithubApiBase(src_url);

    try checkListedDigest(&sums, slug, tag, chosen.name, &chosen.sha256);
    const arch_url = try std.fmt.allocPrint(a, "{s}/{s}/{s}", .{ dl_base, tag, chosen.name });
    defer a.free(arch_url);
    try validateGithubApiBase(arch_url);
    return try buildSelectedArchiveAlloc(a, &meta, &auth, arch_url, src_asset, src_url);
}

/// Verifies a downloaded release archive against its expected 64-hex SHA-256 digest.
pub fn verifyDownloadedArchive(
    a: Allocator,
    dir_fd: fsopen.Fd,
    filename: []const u8,
    expected_hex: []const u8,
) Error!void {
    if (!isLowerHex64(expected_hex)) return error.ArchiveDigestMismatch;
    var f = fsopen.openFile(a, dir_fd, filename, .{ .source = .project, .max_bytes = std.math.maxInt(usize) }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    defer f.close();
    const got = fsopen.sha256StreamHex(&f) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    if (!std.mem.eql(u8, &got, expected_hex)) {
        std.debug.print(
            "qpk: release archive '{s}' digest mismatch (got={s}, expected={s})\n",
            .{ filename, got, expected_hex },
        );
        return error.ArchiveDigestMismatch;
    }
}

fn parseTagCommitFromLsRemote(stdout: []const u8, tag: []const u8) ?[]const u8 {
    var lightweight: ?[]const u8 = null;
    var peeled: ?[]const u8 = null;
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (line.len == 0) continue;
        const tab = std.mem.indexOfAny(u8, line, "\t ") orelse continue;
        const sha = std.mem.trim(u8, line[0..tab], " \t");
        const ref = std.mem.trim(u8, line[tab + 1 ..], " \t");
        if (!manifest.isFullCommitSha(sha)) continue;
        if (std.mem.startsWith(u8, ref, "refs/tags/")) {
            const tail = ref["refs/tags/".len..];
            if (std.mem.eql(u8, tail, tag)) {
                lightweight = sha;
            } else if (std.mem.endsWith(u8, tail, "^{}") and std.mem.eql(u8, tail[0 .. tail.len - 3], tag)) {
                peeled = sha;
            }
        }
    }
    return peeled orelse lightweight;
}

/// Verifies one release-pinned lock entry (`tag` / `archive_sha256`) against a pre-fetched
/// `git ls-remote` listing (`ls_remote_stdout`, fetched via `fetcher.GitListingCache`) and
/// the public release metadata + hosted archive bytes (#1549).
pub fn verifyFrozenEntryReleasePin(
    a: Allocator,
    io: std.Io,
    entry: *const manifest.LockEntry,
    slug: []const u8,
    git_url: []const u8,
    ls_remote_stdout: []const u8,
    host: PrebuiltHost,
    from_source: bool,
    api_base_opt: ?[]const u8,
    tool_env: tools.EnvLookup,
) Error!void {
    const tag = entry.tag orelse return;
    const expected_commit = entry.commit orelse return error.TagMoved;
    const got_sha = parseTagCommitFromLsRemote(ls_remote_stdout, tag) orelse {
        std.debug.print(
            "qpk: frozen pin failed for '{s}': tag '{s}' is missing from '{s}'\n",
            .{ entry.name, tag, git_url },
        );
        return error.TagMoved;
    };
    if (!std.ascii.eqlIgnoreCase(got_sha, expected_commit)) {
        std.debug.print(
            "qpk: frozen pin failed for '{s}': tag '{s}' moved (expected commit {s}, got {s})\n",
            .{ entry.name, tag, expected_commit, got_sha },
        );
        return error.TagMoved;
    }

    if (entry.archive_sha256) |expected_arch_sha| {
        var sel = (try resolveVerifiedArchiveDirect(
            a,
            io,
            slug,
            tag,
            expected_commit,
            host.withPkgKind(entry.kind),
            from_source,
            entry.archive_name,
            entry.name,
            api_base_opt,
            tool_env,
        )) orelse {
            std.debug.print("qpk: frozen pin failed for '{s}': public release '{s}' not found\n", .{ entry.name, tag });
            return error.ArchiveDigestMismatch;
        };
        defer sel.deinit(a);
        if (!sel.matchesLockedArchive(entry.archive_name, expected_arch_sha)) {
            std.debug.print(
                "qpk: frozen pin failed for '{s}': release '{s}' archive digest changed (locked={s}, remote_source={s})\n",
                .{ entry.name, tag, expected_arch_sha, sel.source_sha256 },
            );
            return error.ArchiveDigestMismatch;
        }

        // Re-download the hosted asset and stream-hash it so tampered asset bytes are caught even if metadata stayed stale.
        var tmp = @import("global_store.zig").TempFolder.open(a, host.home_env, "/tmp") catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.IoFailed,
        };
        defer tmp.close();

        const dl_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp.path, sel.asset_name });
        defer a.free(dl_path);
        tools.runVoid(a, io, .url_download, .{
            .url = sel.download_url,
            .out_path = dl_path,
            .env_lookup = tool_env,
        }) catch |err| switch (err) {
            tools.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: frozen pin download failed for '{s}' ({s}): {s}\n",
                    .{ entry.name, sel.download_url, @errorName(err) },
                );
                return error.CommandFailed;
            },
        };
        var vdir = fsopen.openDir(a, fsopen.CWD, tmp.path, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.IoFailed,
        };
        defer vdir.close();
        try verifyDownloadedArchive(a, vdir.fd, sel.asset_name, &sel.sha256);
    }
}

/// The entrypoint of a library that no backend needs, and the value of `"library"` for its archives.
pub const LIBRARY_DEFAULT = "default";

/// The entrypoint whose library an archive holds, from its `backend` and `library`. Null: only programs.
pub fn archiveEntrypoint(backend: ?[]const u8, library_default: bool) ?[]const u8 {
    return backend orelse if (library_default) LIBRARY_DEFAULT else null;
}

pub const DeclaredBinary = struct {
    rel_path: []u8,
    role: binary_inspect.BinaryRole,

    pub fn deinit(self: *DeclaredBinary, a: Allocator) void {
        a.free(self.rel_path);
    }
};

/// Single-owner manifest allowlist rule (#1641 locked contract item 4):
/// - `asset_backend` present: `entrypoints.<backend>.library` (falling back to `entrypoints.default.library`
///   via `manifest.resolveEntrypoint`, with `{ext}` expanded for `expected_os`) plus any `bin:` targets.
/// - `asset_backend` absent: `bin:` targets only (e.g. `qsrv`).
/// - `LIBRARY_DEFAULT` as `asset_backend`: `entrypoints.default.library` of a package with `kind: lib`.
pub fn collectDeclaredPrebuiltBinariesAlloc(
    a: Allocator,
    pkg_m: *const manifest.Manifest,
    expected_os: []const u8,
    asset_backend: ?[]const u8,
) Error![]DeclaredBinary {
    var out: std.ArrayListUnmanaged(DeclaredBinary) = .empty;
    errdefer {
        for (out.items) |*item| item.deinit(a);
        out.deinit(a);
    }

    var bit = pkg_m.bin.iterator();
    while (bit.next()) |kv| {
        const rel = kv.value_ptr.*;
        if (!manifest.isSafeRelPath(rel)) return error.InvalidReleaseMetadata;
        var dup = false;
        for (out.items) |prev| {
            if (std.mem.eql(u8, prev.rel_path, rel)) {
                dup = true;
                break;
            }
        }
        if (!dup) {
            try out.ensureUnusedCapacity(a, 1);
            out.appendAssumeCapacity(.{
                .rel_path = try a.dupe(u8, rel),
                .role = .executable,
            });
        }
    }

    if (asset_backend) |bname| {
        // Backends, models and kernels name what they run on.
        if (std.mem.eql(u8, bname, LIBRARY_DEFAULT) and (pkg_m.package_kind orelse .lib) != .lib) return error.InvalidReleaseMetadata;
        const ep = pkg_m.resolveEntrypoint(bname) orelse return error.InvalidReleaseMetadata;
        const lib_rel = manifest.resolveLibraryPathAlloc(a, ep.library, expected_os) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidReleaseMetadata,
        };
        errdefer a.free(lib_rel);
        if (!manifest.isSafeRelPath(lib_rel)) return error.InvalidReleaseMetadata;
        for (out.items) |prev| {
            if (std.mem.eql(u8, prev.rel_path, lib_rel)) return error.InvalidReleaseMetadata;
        }
        try out.append(a, .{
            .rel_path = lib_rel,
            .role = .shared_library,
        });
    }

    return try out.toOwnedSlice(a);
}

/// Single-owner Gate 3 prebuilt tree verifier shared by `qpk publish --asset`/`--check`
/// and `qpk install` (#1641):
/// 1. Computes exact manifest binary allowlist (`collectDeclaredPrebuiltBinariesAlloc`) and
///    confirms exact set equality with `expected_binaries`.
/// 2. Recomputes SHA-256 of each declared binary via `fsopen` (`O_NOFOLLOW`) and checks match.
/// 3. Runs `binary_inspect.inspectBinaryFile` on every declared binary (OS/arch, role,
///    `LC_BUILD_VERSION minos <= max_minos`, `LC_CODE_SIGNATURE` on macOS arm64, system dylibs).
/// 4. Runs `scanArchiveTree` with only that verified set as native files (any undeclared native
///    binary fails closed).
pub fn verifyPrebuiltTreeAgainstManifest(
    a: Allocator,
    tree_path: []const u8,
    pkg_m: *const manifest.Manifest,
    expected_os: []const u8,
    expected_arch: []const u8,
    asset_backend: ?[]const u8,
    asset_abi: ?AbiSpec,
    host_abi_opt: ?HostAbiExpectation,
    max_minos_str: ?[]const u8,
    expected_binaries: []const BinaryEntry,
    label: []const u8,
) Error!void {
    // Enforce package-kind-required `abi` against the archive's OWN `package.kind`
    // (never just the consumer's dependency section), shared by both publish and install (#1641).
    try validateAbiForPackageKind(pkg_m.package_kind, asset_abi, label);
    if (host_abi_opt) |habi| {
        if (asset_abi) |ab| {
            if (ab.backend_abi) |v| if (v != habi.backend_abi) {
                std.debug.print("qpk: {s}: prebuilt backend_abi {d} disagrees with host ABI {d}\n", .{ label, v, habi.backend_abi });
                return error.InvalidReleaseMetadata;
            };
            if (ab.engine_abi) |v| if (v != habi.engine_abi) {
                std.debug.print("qpk: {s}: prebuilt engine_abi {d} disagrees with host ABI {d}\n", .{ label, v, habi.engine_abi });
                return error.InvalidReleaseMetadata;
            };
            if (ab.model_abi) |v| if (v != habi.model_abi) {
                std.debug.print("qpk: {s}: prebuilt model_abi {d} disagrees with host ABI {d}\n", .{ label, v, habi.model_abi });
                return error.InvalidReleaseMetadata;
            };
        }
    }

    if (expected_binaries.len == 0) {
        std.debug.print("qpk: {s}: prebuilt archive declares no binaries\n", .{label});
        return error.InvalidReleaseMetadata;
    }

    const declared = collectDeclaredPrebuiltBinariesAlloc(a, pkg_m, expected_os, asset_backend) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {
            std.debug.print("qpk: {s}: failed to resolve manifest binary allowlist\n", .{label});
            return error.InvalidReleaseMetadata;
        },
    };
    defer {
        for (declared) |*d| d.deinit(a);
        if (declared.len > 0) a.free(declared);
    }

    if (declared.len != expected_binaries.len) {
        std.debug.print(
            "qpk: {s}: prebuilt binaries count ({d}) does not match manifest allowlist ({d})\n",
            .{ label, expected_binaries.len, declared.len },
        );
        return error.InvalidReleaseMetadata;
    }

    const max_minos_v: ?binary_inspect.VersionTriple = if (std.mem.eql(u8, expected_os, "macos")) blk_mo: {
        const ms = max_minos_str orelse {
            std.debug.print("qpk: {s}: missing macOS min_os bound for binary inspection\n", .{label});
            return error.InvalidReleaseMetadata;
        };
        break :blk_mo binary_inspect.parseVersion(ms) orelse {
            std.debug.print("qpk: {s}: invalid macOS version '{s}' for binary inspection\n", .{ label, ms });
            return error.InvalidReleaseMetadata;
        };
    } else null;

    var dir = store.Dir.openPath(a, tree_path) catch return error.IoFailed;
    defer dir.close();

    const native_files = try a.alloc([]const u8, declared.len);
    defer a.free(native_files);

    for (declared, native_files) |d, *native_file| {
        native_file.* = d.rel_path;
        var matched_entry: ?*const BinaryEntry = null;
        for (expected_binaries) |*eb| {
            if (std.mem.eql(u8, eb.path, d.rel_path)) {
                matched_entry = eb;
                break;
            }
        }
        const eb = matched_entry orelse {
            std.debug.print(
                "qpk: {s}: manifest-declared binary '{s}' missing from release metadata binaries list\n",
                .{ label, d.rel_path },
            );
            return error.InvalidReleaseMetadata;
        };

        var bf = fsopen.openFile(a, dir.fd, d.rel_path, .{ .source = .project, .max_bytes = std.math.maxInt(usize) }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print("qpk: {s}: declared prebuilt binary '{s}' cannot be opened ({s})\n", .{ label, d.rel_path, @errorName(err) });
                return error.InvalidReleaseMetadata;
            },
        };
        const got_sha = fsopen.sha256StreamHex(&bf) catch |err| {
            bf.close();
            if (err == fsopen.Error.OutOfMemory) return error.OutOfMemory;
            return error.IoFailed;
        };
        bf.close();
        if (!std.ascii.eqlIgnoreCase(&got_sha, &eb.sha256)) {
            std.debug.print(
                "qpk: {s}: prebuilt binary '{s}' digest mismatch (got={s}, expected={s})\n",
                .{ label, d.rel_path, got_sha, eb.sha256 },
            );
            return error.ArchiveDigestMismatch;
        }

        _ = binary_inspect.inspectBinaryFile(a, dir.fd, d.rel_path, .{
            .expected_os = expected_os,
            .expected_arch = expected_arch,
            .role = d.role,
            .max_minos = max_minos_v,
            .require_code_signature_on_macos_arm64 = true,
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => {
                std.debug.print(
                    "qpk: {s}: prebuilt binary '{s}' failed Mach-O/ELF inspection ({s})\n",
                    .{ label, d.rel_path, @errorName(err) },
                );
                return error.InvalidReleaseMetadata;
            },
        };
    }
    try scanArchiveTree(a, tree_path, native_files, label);
}

/// Scans the whole tree of an unpacked release archive and refuses a HIGH finding. A native program
/// is allowed only at one of `native_files` (paths in the tree; one that is not there is ignored).
pub fn scanArchiveTree(a: Allocator, tree_path: []const u8, native_files: []const []const u8, label: []const u8) Error!void {
    var trusted_files: std.StringHashMapUnmanaged(void) = .empty;
    defer {
        var kit = trusted_files.keyIterator();
        while (kit.next()) |k| a.free(k.*);
        trusted_files.deinit(a);
    }
    for (native_files) |rel_path| {
        const joined = try std.fmt.allocPrint(a, "{s}/{s}", .{ tree_path, rel_path });
        defer a.free(joined);
        const real_p = (fsopen.canonicalPathOptional(a, joined) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.IoFailed,
        }) orelse continue;
        errdefer a.free(real_p);
        const slot = try trusted_files.getOrPut(a, real_p);
        if (slot.found_existing) a.free(real_p);
    }

    var rep = scanner.scanPathWithTrust(a, tree_path, .package, .{ .trusted_files = &trusted_files }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidReleaseMetadata,
    };
    defer rep.deinit();
    rep.printWarningCount(label);
    if (rep.high_count > 0) {
        for (rep.findings.items) |f| {
            if (f.severity == .high) {
                std.debug.print("qpk: {s}: security scan blocked '{s}' [{s}]: {s}\n", .{ label, f.path, f.rule, f.detail });
            }
        }
        return error.InvalidReleaseMetadata;
    }
}

test "error-path: scanArchiveTree" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root);
    const exe = try binary_inspect.TestBuilders.buildSyntheticMachoAlloc(
        a,
        binary_inspect.CPU_TYPE_ARM64,
        binary_inspect.MH_EXECUTE,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        null,
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(exe);
    try tmp.dir.writeFile(io, .{ .sub_path = "qpk", .data = exe });
    // Words are only counted (#2377).
    try tmp.dir.writeFile(io, .{ .sub_path = "notes.sh", .data = "sudo make install\n" });
    const native = [_][]const u8{ "qpk", "qpk", "bin/qpk" };
    try scanArchiveTree(a, root, &native, "demo");
    try std.testing.expectError(error.InvalidReleaseMetadata, scanArchiveTree(a, root, &.{}, "demo"));

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, path: []const u8, files: []const []const u8) !void {
            try scanArchiveTree(alloc, path, files, "demo");
        }
    }.body, .{ root, @as([]const []const u8, &native) });
    try std.testing.expect(runs >= 2);

    try tmp.dir.writeFile(io, .{ .sub_path = "extra", .data = exe });
    try std.testing.expectError(error.InvalidReleaseMetadata, scanArchiveTree(a, root, &native, "demo"));
}

fn isMetalLibMagic(hdr: []const u8) bool {
    return hdr.len >= 4 and std.mem.eql(u8, hdr[0..4], "MTLB");
}

/// Post-extract enforcement for `kind: "source"` release archives (#1550) covering what
/// `scanner.zig` (`unexpected-native-binary`, sole owner for Mach-O/ELF/PE/ar/Wasm) does not:
/// refuses compiled Metal `.metallib` (`MTLB`) files, symlinks/special files, and
/// pre-populated `entrypoints:` native libraries / `zig-out/{bin,lib}/*` build outputs.
pub fn verifySourceReleaseTreeHasNoBinaries(
    a: Allocator,
    tree_path: []const u8,
    label: []const u8,
) Error!void {
    var dir = store.Dir.openPath(a, tree_path) catch return error.IoFailed;
    defer dir.close();

    const FileEntry = struct {
        rel_path: []u8,
        size: u64,
    };

    const SourceBinaryVisitor = struct {
        alloc: Allocator,
        label: []const u8,
        found_disallowed: bool = false,
        files: std.ArrayListUnmanaged(FileEntry) = .empty,

        pub fn visit(self: *@This(), entry: tree_walk.Entry) Allocator.Error!tree_walk.Action {
            switch (entry.kind) {
                .directory => return .descend,
                .sym_link, .special, .unreadable => {
                    std.debug.print(
                        "qpk: {s}: source release archive contains disallowed non-regular entry '{s}' (no waiver exists; remove it from the source archive)\n",
                        .{ self.label, entry.rel_path },
                    );
                    self.found_disallowed = true;
                    return .skip_children;
                },
                .file => {
                    const rel_copy = try self.alloc.dupe(u8, entry.rel_path);
                    errdefer self.alloc.free(rel_copy);
                    try self.files.append(self.alloc, .{
                        .rel_path = rel_copy,
                        .size = if (entry.stat) |st| st.size else 0,
                    });
                    return .descend;
                },
            }
        }
    };

    var visitor: SourceBinaryVisitor = .{ .alloc = a, .label = label };
    defer {
        for (visitor.files.items) |fe| a.free(fe.rel_path);
        visitor.files.deinit(a);
    }
    _ = try tree_walk.walk(a, dir.fd, &visitor);
    if (visitor.found_disallowed) return error.InvalidReleaseMetadata;

    for (visitor.files.items) |fe| {
        const read_len: usize = @intCast(@min(fe.size, 16));
        if (read_len < 4) continue;
        var f = fsopen.openFile(a, dir.fd, fe.rel_path, .{
            .source = .project,
            .max_bytes = std.math.maxInt(usize),
        }) catch |err| switch (err) {
            fsopen.Error.OutOfMemory => return error.OutOfMemory,
            else => return error.IoFailed,
        };
        defer f.close();
        var hdr: [16]u8 = undefined;
        fsopen.preadExact(f.fd, 0, hdr[0..read_len]) catch return error.IoFailed;
        if (isMetalLibMagic(hdr[0..read_len])) {
            std.debug.print(
                "qpk: {s}: refusing source release archive containing compiled Metal library '{s}' (no waiver exists; remove '{s}' from the source archive and ship ready-built binaries only in a kind:\"prebuilt\" release asset)\n",
                .{ label, fe.rel_path, fe.rel_path },
            );
            return error.InvalidReleaseMetadata;
        }
    }

    const yaml_opt = fsopen.readOptional(a, dir.fd, "quickpack.yaml", .{
        .source = .project,
        .max_bytes = 256 * 1024,
    }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => return error.OutOfMemory,
        else => return error.IoFailed,
    };
    if (yaml_opt) |yaml_bytes| {
        defer a.free(yaml_bytes);
        var pkg_m = manifest.Manifest.parseFromYaml(a, yaml_bytes) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidReleaseMetadata,
        };
        defer pkg_m.deinit();

        var bit = pkg_m.bin.iterator();
        while (bit.next()) |kv| {
            const rel = kv.value_ptr.*;
            if (std.mem.startsWith(u8, rel, "zig-out/bin/") or std.mem.startsWith(u8, rel, "zig-out/lib/")) {
                const st_opt = fsopen.statOptional(a, dir.fd, rel, .{
                    .source = .project,
                    .max_bytes = 0,
                }, .file) catch |err| switch (err) {
                    fsopen.Error.OutOfMemory => return error.OutOfMemory,
                    else => return error.IoFailed,
                };
                if (st_opt != null) {
                    std.debug.print(
                        "qpk: {s}: refusing source release archive with pre-populated build output '{s}' (no waiver exists; remove '{s}' from the source archive and ship ready-built binaries only in a kind:\"prebuilt\" release asset)\n",
                        .{ label, rel, rel },
                    );
                    return error.InvalidReleaseMetadata;
                }
            }
        }

        var eit = pkg_m.entrypoints.iterator();
        while (eit.next()) |kv| {
            const ep = kv.value_ptr.*;
            for ([_][]const u8{ "macos", "linux", "windows" }) |target_os| {
                const lib_rel = manifest.resolveLibraryPathAlloc(a, ep.library, target_os) catch |err| switch (err) {
                    error.OutOfMemory => return error.OutOfMemory,
                    else => return error.InvalidReleaseMetadata,
                };
                defer a.free(lib_rel);
                if (!manifest.isSafeRelPath(lib_rel)) return error.InvalidReleaseMetadata;
                const st_opt = fsopen.statOptional(a, dir.fd, lib_rel, .{
                    .source = .project,
                    .max_bytes = 0,
                }, .file) catch |err| switch (err) {
                    fsopen.Error.OutOfMemory => return error.OutOfMemory,
                    else => return error.IoFailed,
                };
                if (st_opt != null) {
                    std.debug.print(
                        "qpk: {s}: refusing source release archive with pre-populated entrypoint library '{s}' (no waiver exists; remove '{s}' from the source archive and ship ready-built binaries only in a kind:\"prebuilt\" release asset)\n",
                        .{ label, lib_rel, lib_rel },
                    );
                    return error.InvalidReleaseMetadata;
                }
            }
        }
    }
}

test "error-path: validateGithubApiBase, resolveGithubApiBase, validateNextPageUrl, parseHttpResponse, parsePublicReleasesPageJsonAlloc, parsePublicReleasesJsonAlloc, collectReleaseTagPrefixesForPackageAlloc, filterListingByPublicReleasesAlloc, parseReleaseMetadataJsonAlloc, BinaryEntry.clone, cloneBinaryEntries, formatPrebuiltSelectionNoteAlloc, ReleaseMetadata.selectArchiveForHost, ReleaseMetadata.selectLockedArchiveForHost, checkSectionArchiveFlags, verifyReleaseSignature, authorizeReleaseArchive, fetchPublicReleasesAlloc, ReleaseListingCache.getOrFetch, parseGithubTagVerificationJsonAlloc, fetchGithubTagVerificationAlloc, resolveVerifiedArchiveForRelease, resolveVerifiedArchiveDirect, verifyDownloadedArchive, verifyFrozenEntryReleasePin, collectDeclaredPrebuiltBinariesAlloc, validateAbiForPackageKind, minVersionStr, verifyPrebuiltTreeAgainstManifest, verifySourceReleaseTreeHasNoBinaries" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const mac_host: PrebuiltHost = .{
        .os = "macos",
        .arch = "arm64",
        .os_version = "26.2",
        .backend = "metal",
        .gpu_family = "apple10",
    };
    const lin_host: PrebuiltHost = .{
        .os = "linux",
        .arch = "x86_64",
        .backend = "cpu",
    };

    try validateGithubApiBase("https://api.github.com");
    try validateGithubApiBase("http://127.0.0.1:8080");
    var tv = try parseGithubTagVerificationJsonAlloc(
        a,
        "{\"object\":{\"type\":\"commit\",\"sha\":\"1111111111111111111111111111111111111111\"},\"verification\":{\"verified\":true,\"reason\":\"valid\"}}",
    );
    defer tv.deinit(a);
    try std.testing.expect(tv.verified);
    try std.testing.expectError(error.CommandFailed, fetchGithubTagVerificationAlloc(a, io, "o/r", "1111111111111111111111111111111111111111", "off", .{}));
    try std.testing.expectEqual(@as(?SelectedReleaseArchive, null), try resolveVerifiedArchiveDirect(a, io, "o/r", "pkg-v0.1.0", "1111111111111111111111111111111111111111", mac_host, false, null, "pkg", "off", .{}));
    var rcache: ReleaseListingCache = .{};
    defer rcache.deinit(a);
    try std.testing.expectEqual(@as(?[]const PublicRelease, null), try rcache.getOrFetch(a, io, "o/r", "off", .{}));
    try std.testing.expectError(error.InsecureUrl, validateGithubApiBase("http://example.com"));
    try std.testing.expectError(error.InsecureUrl, validateGithubApiBase(""));

    // Production default (unset QPK_GITHUB_API_URL) ALWAYS targets api.github.com; only "off" opts out.
    try std.testing.expectEqualStrings(DEFAULT_GITHUB_API_BASE, (try resolveGithubApiBase(null)).?);
    try std.testing.expectEqual(@as(?[]const u8, null), try resolveGithubApiBase("off"));
    try std.testing.expectEqualStrings("http://127.0.0.1:9999", (try resolveGithubApiBase("http://127.0.0.1:9999/")).?);
    try std.testing.expectError(error.InsecureUrl, resolveGithubApiBase("http://evil.invalid"));

    try validateNextPageUrl("https://api.github.com", "https://api.github.com/repos/a/b/releases?page=2");
    try std.testing.expectError(
        error.InsecureUrl,
        validateNextPageUrl("https://api.github.com", "https://evil.example/repos/a/b/releases?page=2"),
    );

    // HTTP header & redirect & Link pagination parsing
    {
        const raw_http =
            "HTTP/1.1 301 Moved Permanently\r\nLocation: https://api.github.com/x\r\n\r\n" ++
            "HTTP/2 200 \r\nLink: <https://api.github.com/repos/a/b/releases?per_page=100&page=2>; rel=\"next\", <https://api.github.com/repos/a/b/releases?per_page=100&page=3>; rel=\"last\"\r\n\r\n" ++
            "[{\"tag_name\":\"demo-v0.1.0\",\"draft\":false,\"prerelease\":false}]";
        const resp = try parseHttpResponse(raw_http);
        try std.testing.expectEqual(@as(u16, 200), resp.status_code);
        try std.testing.expectEqualStrings("https://api.github.com/repos/a/b/releases?per_page=100&page=2", resp.next_link.?);
        try std.testing.expect(std.mem.startsWith(u8, resp.body, "["));
    }
    try std.testing.expectError(error.InvalidReleaseMetadata, parseHttpResponse("not-http"));

    try std.testing.expectError(error.InvalidReleaseMetadata, parsePublicReleasesJsonAlloc(a, "{}"));
    try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(a, "{\"schema\":2}"));

    const sample_releases =
        \\[
        \\  {"tag_name": "demo-v0.3.0-rc.1", "draft": false, "prerelease": true, "assets": []},
        \\  {"tag_name": "demo-v0.2.0", "draft": true, "prerelease": false, "assets": []},
        \\  {"tag_name": "demo-v0.1.0", "draft": false, "prerelease": false, "target_commitish": "0123456789abcdef0123456789abcdef01234567", "assets": [
        \\    {"name": "release.json", "browser_download_url": "http://127.0.0.1:1/release.json"},
        \\    {"name": "SHA256SUMS", "browser_download_url": "http://127.0.0.1:1/SHA256SUMS"}
        \\  ]},
        \\  {"tag_name": "qpk-v0.7.0", "draft": false, "prerelease": false, "assets": [
        \\    {"name": "quickpack-0.7.0-source.tar.gz", "browser_download_url": "http://127.0.0.1:1/quickpack-0.7.0-source.tar.gz"}
        \\  ]}
        \\]
    ;
    const sample_ls =
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/demo-v0.2.0\n" ++
        "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/tags/demo-v0.3.0-rc.1\n" ++
        "0123456789abcdef0123456789abcdef01234567\trefs/tags/demo-v0.1.0\n";
    const sample_meta =
        \\{
        \\  "schema": 1,
        \\  "package": "demo",
        \\  "version": "0.1.0",
        \\  "tag": "demo-v0.1.0",
        \\  "commit": "0123456789abcdef0123456789abcdef01234567",
        \\  "source_archive": "demo-0.1.0-source.tar.gz",
        \\  "assets": [
        \\    {"name": "demo-0.1.0-source.tar.gz", "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "kind": "source"},
        \\    {"name": "demo-0.1.0-darwin-arm64.tar.gz", "sha256": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210", "kind": "prebuilt", "os": "macos", "arch": "arm64", "min_os": "15.0", "binaries": [{"path": "zig-out/bin/demo", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
        \\  ]
        \\}
    ;

    const rels = try parsePublicReleasesJsonAlloc(a, sample_releases);
    defer freePublicReleases(a, rels);
    try std.testing.expectEqual(@as(usize, 2), rels.len);
    try std.testing.expectEqualStrings("demo-v0.1.0", rels[0].tag);
    try std.testing.expectEqualStrings("qpk-v0.7.0", rels[1].tag);

    const extra_prefixes = try collectReleaseTagPrefixesForPackageAlloc(a, rels, &.{"quickpack"});
    defer {
        for (extra_prefixes) |p| a.free(p);
        a.free(extra_prefixes);
    }
    try std.testing.expectEqual(@as(usize, 1), extra_prefixes.len);
    try std.testing.expectEqualStrings("qpk", extra_prefixes[0]);

    // #2023: the published qpk-v0.6.0 names its source archive after the tag prefix and has no release.json,
    // so nothing in it says that it is a release of quickpack.
    {
        const published =
            \\[{"tag_name": "qpk-v0.6.0", "draft": false, "prerelease": false, "assets": [
            \\  {"name": "install-qpk.sh", "browser_download_url": "http://127.0.0.1:1/a"},
            \\  {"name": "provenance.json", "browser_download_url": "http://127.0.0.1:1/b"},
            \\  {"name": "qpk-0.6.0-darwin-arm64.tar.gz", "browser_download_url": "http://127.0.0.1:1/c"},
            \\  {"name": "qpk-0.6.0-linux-arm64.tar.gz", "browser_download_url": "http://127.0.0.1:1/d"},
            \\  {"name": "qpk-0.6.0-linux-x86_64.tar.gz", "browser_download_url": "http://127.0.0.1:1/e"},
            \\  {"name": "qpk-0.6.0-source.tar.gz", "browser_download_url": "http://127.0.0.1:1/f"},
            \\  {"name": "release.pem", "browser_download_url": "http://127.0.0.1:1/g"},
            \\  {"name": "SHA256SUMS", "browser_download_url": "http://127.0.0.1:1/h"},
            \\  {"name": "SHA256SUMS.sig", "browser_download_url": "http://127.0.0.1:1/i"}
            \\]}]
        ;
        const old = try parsePublicReleasesJsonAlloc(a, published);
        defer freePublicReleases(a, old);
        const none = try collectReleaseTagPrefixesForPackageAlloc(a, old, &.{"quickpack"});
        defer a.free(none);
        try std.testing.expectEqual(@as(usize, 0), none.len);
    }
    // The files of a 0.7.0 release, as scripts/rehearse-qpk-release.py checks them. "quickserve" is another package.
    {
        const published =
            \\[{"tag_name": "qpk-v0.7.0", "draft": false, "prerelease": false, "assets": [
            \\  {"name": "install-qpk.sh", "browser_download_url": "http://127.0.0.1:1/a"},
            \\  {"name": "provenance.json", "browser_download_url": "http://127.0.0.1:1/b"},
            \\  {"name": "qpk-0.7.0-darwin-arm64.tar.gz", "browser_download_url": "http://127.0.0.1:1/c"},
            \\  {"name": "qpk-0.7.0-linux-arm64.tar.gz", "browser_download_url": "http://127.0.0.1:1/d"},
            \\  {"name": "qpk-0.7.0-linux-x86_64.tar.gz", "browser_download_url": "http://127.0.0.1:1/e"},
            \\  {"name": "quickpack-0.7.0-source.tar.gz", "browser_download_url": "http://127.0.0.1:1/f"},
            \\  {"name": "release.json", "browser_download_url": "http://127.0.0.1:1/g"},
            \\  {"name": "release.pub", "browser_download_url": "http://127.0.0.1:1/h"},
            \\  {"name": "SHA256SUMS", "browser_download_url": "http://127.0.0.1:1/i"},
            \\  {"name": "SHA256SUMS.sig", "browser_download_url": "http://127.0.0.1:1/j"}
            \\]}]
        ;
        const new = try parsePublicReleasesJsonAlloc(a, published);
        defer freePublicReleases(a, new);
        for ([_]struct { []const u8, usize }{ .{ "quickpack", 1 }, .{ "quickserve", 0 } }) |row| {
            const found = try collectReleaseTagPrefixesForPackageAlloc(a, new, &.{row[0]});
            defer {
                for (found) |p| a.free(p);
                a.free(found);
            }
            try std.testing.expectEqual(row[1], found.len);
            for (found) |p| try std.testing.expectEqualStrings("qpk", p);
        }
    }

    const filtered = (try filterListingByPublicReleasesAlloc(a, sample_ls, rels, &.{"demo"}, false)).?;
    defer a.free(filtered);
    try std.testing.expect(std.mem.indexOf(u8, filtered, "demo-v0.2.0") == null);
    try std.testing.expect(std.mem.indexOf(u8, filtered, "demo-v0.3.0-rc.1") == null);
    try std.testing.expect(std.mem.indexOf(u8, filtered, "demo-v0.1.0") != null);

    // Per-package release filter: in one repo where pkgA has a public release and pkgB has
    // only version tags, pkgA resolves only its released tag (ignoring unreleased pkgA-v2.0.0)
    // while pkgB gets null from the release filter and resolves its git tag cleanly.
    {
        const multi_ls =
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\trefs/tags/pkgA-v1.0.0\n" ++
            "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\trefs/tags/pkgA-v2.0.0\n" ++
            "cccccccccccccccccccccccccccccccccccccccc\trefs/tags/pkgB-v1.0.0\n" ++
            "dddddddddddddddddddddddddddddddddddddddd\trefs/tags/qpk-v0.7.0\n";
        const multi_rels = try parsePublicReleasesJsonAlloc(a,
            \\[
            \\  {"tag_name":"pkgA-v1.0.0","draft":false,"prerelease":false,"assets":[]},
            \\  {"tag_name":"qpk-v0.7.0","draft":false,"prerelease":false,"assets":[{"name":"quickpack-0.7.0-source.tar.gz","browser_download_url":"https://github.com/o/r/releases/download/qpk-v0.7.0/quickpack-0.7.0-source.tar.gz"}]}
            \\]
        );
        defer freePublicReleases(a, multi_rels);

        // pkgA has a public release -> filtered listing keeps only pkgA-v1.0.0, excludes unreleased pkgA-v2.0.0.
        const fl_a = (try filterListingByPublicReleasesAlloc(a, multi_ls, multi_rels, &.{"pkgA"}, false)).?;
        defer a.free(fl_a);
        var match_a = (try semver.selectTagForCommitsScoped(a, fl_a, &.{"^1.0.0 || ^2.0.0"}, &.{"pkgA"}, null, &.{}, false)).?;
        defer match_a.deinit(a);
        try std.testing.expectEqualStrings("pkgA-v1.0.0", match_a.tag);

        // pkgB has NO public release in the same repo -> returns null, caller falls back to raw_ls and resolves pkgB-v1.0.0.
        const fl_b = try filterListingByPublicReleasesAlloc(a, multi_ls, multi_rels, &.{"pkgB"}, false);
        try std.testing.expect(fl_b == null);
        const ls_b = fl_b orelse multi_ls;
        var match_b = (try semver.selectTagForCommitsScoped(a, ls_b, &.{"^1.0.0"}, &.{"pkgB"}, null, &.{}, false)).?;
        defer match_b.deinit(a);
        try std.testing.expectEqualStrings("pkgB-v1.0.0", match_b.tag);

        // Custom tag_prefix (qpk for quickpack) still resolves when extra prefix is in eff_scopes.
        const fl_qpk = (try filterListingByPublicReleasesAlloc(a, multi_ls, multi_rels, &.{ "quickpack", "qpk" }, false)).?;
        defer a.free(fl_qpk);
        var match_qpk = (try semver.selectTagForCommitsScoped(a, fl_qpk, &.{"^0.7.0"}, &.{ "quickpack", "qpk" }, null, &.{}, false)).?;
        defer match_qpk.deinit(a);
        try std.testing.expectEqualStrings("qpk-v0.7.0", match_qpk.tag);
    }

    var meta = try parseReleaseMetadataJsonAlloc(a, sample_meta);
    defer meta.deinit(a);
    {
        // The ready-built archive is for a Mac, and the answer is the same everywhere.
        try std.testing.expect(meta.hasReadyBuilt());
        var source_only = meta;
        source_only.assets = .empty;
        try source_only.assets.append(a, meta.findSourceArchive().?.*);
        defer source_only.assets.deinit(a);
        try std.testing.expect(!source_only.hasReadyBuilt());
    }
    {
        var c1 = (try meta.selectArchiveForHost(a, mac_host, false)).?;
        defer c1.deinit(a);
        try std.testing.expectEqualStrings("demo-0.1.0-darwin-arm64.tar.gz", c1.asset.name);
        try std.testing.expectEqualStrings("ready-built for darwin-arm64", c1.selection_note);
    }
    {
        var c2 = (try meta.selectArchiveForHost(a, mac_host, true)).?;
        defer c2.deinit(a);
        try std.testing.expectEqualStrings("demo-0.1.0-source.tar.gz", c2.asset.name);
    }
    {
        var c3 = (try meta.selectArchiveForHost(a, lin_host, false)).?;
        defer c3.deinit(a);
        try std.testing.expectEqualStrings("demo-0.1.0-source.tar.gz", c3.asset.name);
        try std.testing.expectEqualStrings(SOURCE_FALLBACK_NO_MATCH_NOTE, c3.selection_note);
    }
    // Locked archive_name remembers --from-source on plain install and rejects contradicting --from-source on prebuilt lock (#1651).
    {
        var lc1 = (try meta.selectLockedArchiveForHost(a, "demo-0.1.0-source.tar.gz", "demo", mac_host, false)).?;
        defer lc1.deinit(a);
        try std.testing.expectEqualStrings("demo-0.1.0-source.tar.gz", lc1.asset.name);
    }
    try std.testing.expectError(
        error.LockFlagConflict,
        meta.selectLockedArchiveForHost(a, "demo-0.1.0-darwin-arm64.tar.gz", "demo", mac_host, true),
    );
    {
        var lc2 = (try meta.selectLockedArchiveForHost(a, null, "demo", mac_host, false)).?;
        defer lc2.deinit(a);
        try std.testing.expectEqualStrings("demo-0.1.0-darwin-arm64.tar.gz", lc2.asset.name);
    }

    // Unset QPK_GITHUB_API_URL must NOT short-circuit when path_override is set (fails closed when curl is absent).
    try std.testing.expectError(
        error.CommandFailed,
        fetchPublicReleasesAlloc(a, io, "demo/repo", null, .{ .path_override = "/nonexistent" }),
    );
    // Explicit "off" opt-out returns null cleanly.
    try std.testing.expectEqual(
        @as(?[]PublicRelease, null),
        try fetchPublicReleasesAlloc(a, io, "demo/repo", "off", .{ .path_override = "/nonexistent" }),
    );
    // Invalid API base fails closed.
    try std.testing.expectError(
        error.InsecureUrl,
        fetchPublicReleasesAlloc(a, io, "demo/repo", "http://evil.invalid", .{}),
    );
    try std.testing.expectError(
        error.CommandFailed,
        resolveVerifiedArchiveForRelease(a, io, "demo/repo", &rels[0], "0123456789abcdef0123456789abcdef01234567", mac_host, false, .{ .path_override = "/nonexistent" }),
    );

    {
        const listed_hex = fsopen.sha256BytesHex("listed");
        const other_hex = fsopen.sha256BytesHex("other");
        var sums: std.StringArrayHashMapUnmanaged([64]u8) = .empty;
        defer sums.deinit(a);
        try sums.put(a, "a.tar.gz", listed_hex);
        try checkListedDigest(&sums, "demo/repo", "demo-v0.1.0", "a.tar.gz", &listed_hex);
        try std.testing.expectError(error.ArchiveDigestMismatch, checkListedDigest(&sums, "demo/repo", "demo-v0.1.0", "a.tar.gz", &other_hex));
        try std.testing.expectError(error.InvalidReleaseMetadata, checkListedDigest(&sums, "demo/repo", "demo-v0.1.0", "b.tar.gz", &listed_hex));
        try std.testing.expectEqualStrings("SHA256SUMS", (try uploadedAsset(&rels[0], "demo/repo", "SHA256SUMS")).name);
        try std.testing.expectError(error.InvalidReleaseMetadata, uploadedAsset(&rels[0], "demo/repo", "b.tar.gz"));
    }

    // verifyDownloadedArchive error-path + happy-path
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    try tmp.dir.writeFile(io, .{ .sub_path = "a.tar.gz", .data = "payload" });
    var td = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
    defer td.close();
    const good_hex = fsopen.sha256BytesHex("payload");
    try verifyDownloadedArchive(a, td.fd, "a.tar.gz", &good_hex);
    try std.testing.expectError(
        error.ArchiveDigestMismatch,
        verifyDownloadedArchive(a, td.fd, "a.tar.gz", "0000000000000000000000000000000000000000000000000000000000000000"),
    );

    var pinned_entry: manifest.LockEntry = .{
        .name = @constCast("demo"),
        .kind = .lib,
        .source = .github,
        .resolved = @constCast("github:demo/repo"),
        .commit = @constCast("0123456789abcdef0123456789abcdef01234567"),
        .tag = @constCast("demo-v0.1.0"),
        .sha256 = @constCast("sha256-tree-v2:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"),
    };
    try verifyFrozenEntryReleasePin(a, io, &pinned_entry, "demo/repo", "https://github.com/demo/repo.git", sample_ls, mac_host, false, "off", .{ .path_override = "/nonexistent" });

    var sample_pkg_m = try manifest.Manifest.parseFromYaml(
        a,
        "package:\n  name: demo\n  version: 0.1.0\nbin:\n  demo: zig-out/bin/demo\n",
    );
    defer sample_pkg_m.deinit();

    var empty_sums: std.StringArrayHashMapUnmanaged([64]u8) = .empty;
    defer empty_sums.deinit(a);
    try std.testing.expectEqual(
        SignatureVerdict.untrusted_third_party_fallback,
        try verifyReleaseSignature(a, io, "thirdparty/repo", mac_host, true, "", &empty_sums, null, null, .{}),
    );
    try std.testing.expectError(
        error.InvalidReleaseSignature,
        verifyReleaseSignature(a, io, "quicksilver-ai/quicksilver", mac_host, true, "", &empty_sums, null, null, .{}),
    );
    try std.testing.expectError(
        error.InvalidReleaseSignature,
        verifyReleaseSignature(a, io, "quicksilver-ai/quicksilver", mac_host, false, "", &empty_sums, null, null, .{}),
    );

    // #1550: release.json MUST reject source_archive pointing to kind:prebuilt, duplicate asset
    // names, and kind:source carrying prebuilt metadata keys.
    try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(a,
        \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-pb.tar.gz","assets":[{"name":"demo-pb.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"prebuilt","os":"macos","arch":"arm64"}]}
    ));
    try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(a,
        \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-src.tar.gz","assets":[{"name":"demo-src.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source","os":"macos"}]}
    ));
    try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(a,
        \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-src.tar.gz","assets":[{"name":"demo-src.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"},{"name":"demo-src.tar.gz","sha256":"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb","kind":"prebuilt"}]}
    ));

    // #1550: verifySourceReleaseTreeHasNoBinaries accepts clean source and refuses MTLB/pre-populated zig-out bin.
    try verifySourceReleaseTreeHasNoBinaries(a, root_abs, "demo");
    {
        var bad_mtlb = std.testing.tmpDir(.{});
        defer bad_mtlb.cleanup();
        const bad_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{bad_mtlb.sub_path});
        defer a.free(bad_root);
        try bad_mtlb.dir.writeFile(io, .{ .sub_path = "kernels.metallib", .data = "MTLB\x00\x00\x00\x00" });
        try std.testing.expectError(error.InvalidReleaseMetadata, verifySourceReleaseTreeHasNoBinaries(a, bad_root, "demo"));
    }
    {
        var bad_zout = std.testing.tmpDir(.{});
        defer bad_zout.cleanup();
        const bad_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{bad_zout.sub_path});
        defer a.free(bad_root);
        try bad_zout.dir.createDirPath(io, "zig-out/bin");
        try bad_zout.dir.writeFile(io, .{
            .sub_path = "quickpack.yaml",
            .data = "package:\n  name: demo\n  version: 0.1.0\nbin:\n  demo-cli: zig-out/bin/demo-cli\n",
        });
        try bad_zout.dir.writeFile(io, .{ .sub_path = "zig-out/bin/demo-cli", .data = "#!/bin/sh\necho prebuilt\n" });
        try std.testing.expectError(error.InvalidReleaseMetadata, verifySourceReleaseTreeHasNoBinaries(a, bad_root, "demo"));
    }

    const runs = try qsgate.run(struct {
        fn body(
            alloc: Allocator,
            io_arg: std.Io,
            dir_fd: fsopen.Fd,
            root_path: []const u8,
            hex: *const [64]u8,
            r0: *const PublicRelease,
            pe: *const manifest.LockEntry,
            mh: PrebuiltHost,
            pm: *const manifest.Manifest,
            es: *const std.StringArrayHashMapUnmanaged([64]u8),
        ) !void {
            try validateGithubApiBase("https://api.github.com");
            _ = try resolveGithubApiBase(null);
            try validateNextPageUrl("https://api.github.com", "https://api.github.com/repos/a/b/releases?page=2");
            _ = try parseHttpResponse("HTTP/1.1 200 OK\r\nLink: <https://api.github.com/p2>; rel=\"next\"\r\n\r\n[]");
            var page_list: std.ArrayListUnmanaged(PublicRelease) = .empty;
            defer {
                for (page_list.items) |*item| item.deinit(alloc);
                page_list.deinit(alloc);
            }
            _ = try parsePublicReleasesPageJsonAlloc(alloc, sample_releases, &page_list);
            const rs = try parsePublicReleasesJsonAlloc(alloc, sample_releases);
            defer freePublicReleases(alloc, rs);
            const prefs = try collectReleaseTagPrefixesForPackageAlloc(alloc, rs, &.{"quickpack"});
            for (prefs) |pr| alloc.free(pr);
            alloc.free(prefs);
            if (try filterListingByPublicReleasesAlloc(alloc, sample_ls, rs, &.{"demo"}, false)) |fl| alloc.free(fl);
            var m = try parseReleaseMetadataJsonAlloc(alloc, sample_meta);
            defer m.deinit(alloc);
            if (try m.selectArchiveForHost(alloc, mh, false)) |ch_val| {
                var ch = ch_val;
                ch.deinit(alloc);
            }
            if (try m.selectLockedArchiveForHost(alloc, "demo-0.1.0-source.tar.gz", "demo", mh, false)) |ch_val| {
                var ch = ch_val;
                ch.deinit(alloc);
            }
            const note = try formatPrebuiltSelectionNoteAlloc(alloc, &m.assets.items[1], mh);
            alloc.free(note);
            const b_clones = try cloneBinaryEntries(alloc, m.assets.items[1].binaries);
            freeBinaryEntries(alloc, b_clones);
            var b_one = try m.assets.items[1].binaries[0].clone(alloc);
            b_one.deinit(alloc);
            const decls = try collectDeclaredPrebuiltBinariesAlloc(alloc, pm, "macos", null);
            for (decls) |*d| d.deinit(alloc);
            if (decls.len > 0) alloc.free(decls);
            try validateAbiForPackageKind(.lib, null, "demo");
            _ = minVersionStr("26.2", "15.0");
            verifyPrebuiltTreeAgainstManifest(alloc, root_path, pm, "macos", "arm64", null, null, null, "15.0", m.assets.items[1].binaries, "demo") catch |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            };
            try verifySourceReleaseTreeHasNoBinaries(alloc, root_path, "demo");
            _ = try verifyReleaseSignature(alloc, io_arg, "thirdparty/repo", mh, true, "", es, null, null, .{});
            var auth_choice = (try m.selectArchiveForHost(alloc, mh, false)).?;
            defer auth_choice.deinit(alloc);
            const auth_res = try authorizeReleaseArchive(alloc, io_arg, &m, &auth_choice, null, "demo", "thirdparty/repo", mh, "", es, null, null, .{});
            std.debug.assert(!auth_res.asset.is_prebuilt and !auth_res.signature_verified);
            var empty_sec: manifest.LockSection = .{
                .key = @constCast("cpu/macos/arm64"),
                .backend = @constCast("cpu"),
                .os = @constCast("macos"),
                .arch = @constCast("arm64"),
            };
            try checkSectionArchiveFlags(&empty_sec, true);
            try verifyDownloadedArchive(alloc, dir_fd, "a.tar.gz", hex);
            _ = try fetchPublicReleasesAlloc(alloc, io_arg, "demo/repo", "off", .{ .path_override = "/nonexistent" });
            var rc: ReleaseListingCache = .{};
            defer rc.deinit(alloc);
            _ = try rc.getOrFetch(alloc, io_arg, "demo/repo", "off", .{ .path_override = "/nonexistent" });
            var tv_res = try parseGithubTagVerificationJsonAlloc(
                alloc,
                "{\"object\":{\"type\":\"commit\",\"sha\":\"0123456789abcdef0123456789abcdef01234567\"},\"verification\":{\"verified\":true,\"reason\":\"valid\"}}",
            );
            tv_res.deinit(alloc);
            if (fetchGithubTagVerificationAlloc(alloc, io_arg, "demo/repo", "0123456789abcdef0123456789abcdef01234567", "off", .{ .path_override = "/nonexistent" })) |v| {
                var vc = v;
                vc.deinit(alloc);
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (resolveVerifiedArchiveDirect(alloc, io_arg, "demo/repo", "demo-v0.1.0", "0123456789abcdef0123456789abcdef01234567", mh, false, null, "demo", "off", .{ .path_override = "/nonexistent" })) |opt| {
                if (opt) |s| {
                    var sc = s;
                    sc.deinit(alloc);
                }
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            if (resolveVerifiedArchiveForRelease(alloc, io_arg, "demo/repo", r0, "0123456789abcdef0123456789abcdef01234567", mh, false, .{ .path_override = "/nonexistent" })) |opt| {
                if (opt) |s| {
                    var sc = s;
                    sc.deinit(alloc);
                }
            } else |err| {
                if (err == error.OutOfMemory) return error.OutOfMemory;
            }
            try verifyFrozenEntryReleasePin(alloc, io_arg, pe, "demo/repo", "https://github.com/demo/repo.git", sample_ls, mh, false, "off", .{ .path_override = "/nonexistent" });
        }
    }.body, .{ io, td.fd, root_abs, &good_hex, &rels[0], &pinned_entry, mac_host, &sample_pkg_m, &empty_sums });
    try std.testing.expect(runs >= 4);
}

test "error-path: KnownPublishers.init, KnownPublishers.contains" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const home = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(home);
    const host: PrebuiltHost = .{ .home_env = .{ .home = home } };
    const key_blob = "AAAAC3NzaC1lZDI1NTE5AAAAI" ++ @as([43]u8, @splat('A'));
    const first = "first ssh-ed25519 " ++ key_blob ++ "\n";
    try tmp.dir.createDirPath(io, ".config/qpk");
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/qpk/allowed_signers", .data = first });

    var run: KnownPublishers = try .init(a, host);
    defer run.deinit(a);

    // A key added during the run counts from the next run on, also if nothing was asked before.
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/qpk/allowed_signers", .data = first ++ "second ssh-ed25519 " ++ key_blob ++ "\n" });
    try std.testing.expect(!try run.contains("second/pkg"));
    try std.testing.expect(try run.contains("Quicksilver-AI/quicksilver"));
    try std.testing.expect(try run.contains("First/pkg"));
    var next_run: KnownPublishers = try .init(a, host);
    defer next_run.deinit(a);
    try std.testing.expect(try next_run.contains("second/pkg"));

    var flag_host = host;
    flag_host.trust_publishers = &.{.{ .owner = @constCast("flagged"), .fingerprint = @constCast("SHA256:x") }};
    var flag_run: KnownPublishers = try .init(a, flag_host);
    defer flag_run.deinit(a);
    try std.testing.expect(try flag_run.contains("flagged/pkg"));

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, h: PrebuiltHost) !void {
            var known = try KnownPublishers.init(alloc, h);
            defer known.deinit(alloc);
            if (!try KnownPublishers.contains(&known, "first/pkg")) return error.TestUnexpectedResult;
        }
    }.body, .{host});
    try std.testing.expect(runs >= 2);

    // A file that cannot be read never makes a publisher unknown.
    try tmp.dir.writeFile(io, .{ .sub_path = ".config/qpk/allowed_signers", .data = "first not-a-key\n" });
    var broken: KnownPublishers = try .init(a, host);
    defer broken.deinit(a);
    try std.testing.expectError(error.InvalidReleaseSignature, broken.contains("stranger/pkg"));
    try std.testing.expectError(error.InvalidReleaseSignature, KnownPublishers.unread.contains("stranger/pkg"));
}

test "runGithubApiAlloc: non-zero curl exit and missing tool return CommandFailed cleanly" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);
    try tmp.dir.writeFile(io, .{
        .sub_path = "curl",
        .data = "#!/bin/sh\necho 'simulated curl transport error' >&2\nexit 28\n",
        .flags = .{ .permissions = std.Io.File.Permissions.fromMode(0o755) },
    });

    try std.testing.expectError(
        error.CommandFailed,
        fetchPublicReleasesAlloc(a, io, "demo/repo", "http://127.0.0.1:1", .{ .path_override = tmp_abs }),
    );
    try std.testing.expectError(
        error.CommandFailed,
        fetchPublicReleasesAlloc(a, io, "demo/repo", "http://127.0.0.1:1", .{ .path_override = "/nonexistent" }),
    );
}

test "release_fetch (#1641): prebuilt constraint matrix (min_os, gpu_families, attested metal4/features, required abi, unknown key, ambiguity)" {
    const a = std.testing.allocator;

    const qwen4_json =
        \\{
        \\  "schema": 1,
        \\  "package": "qwen4",
        \\  "version": "0.1.0",
        \\  "tag": "qwen4-v0.1.0",
        \\  "commit": "0123456789abcdef0123456789abcdef01234567",
        \\  "source_archive": "qwen4-0.1.0-source.tar.gz",
        \\  "assets": [
        \\    {"name": "qwen4-0.1.0-source.tar.gz", "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "kind": "source"},
        \\    {
        \\      "name": "qwen4-0.1.0-darwin-arm64-metal-apple10.tar.gz",
        \\      "sha256": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210",
        \\      "kind": "prebuilt",
        \\      "os": "macos",
        \\      "arch": "arm64",
        \\      "min_os": "26.2",
        \\      "backend": "metal",
        \\      "gpu_families": ["apple10"],
        \\      "min_metal": "4.0",
        \\      "required_features": ["metal4", "nax_bf16", "nax_int8"],
        \\      "abi": {"engine_abi": 2, "model_abi": 3},
        \\      "binaries": [{"path": "zig-out/lib/libqwen4.dylib", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]
        \\    }
        \\  ]
        \\}
    ;
    var qmeta = try parseReleaseMetadataJsonAlloc(a, qwen4_json);
    defer qmeta.deinit(a);

    var prof_ok: quickdevice.DeviceProfile = .{};
    defer prof_ok.deinit(a);
    try prof_ok.addFeatureWithOrigin(a, "metal4", .derived);
    try prof_ok.addFeatureWithOrigin(a, "nax_bf16", .derived);
    try prof_ok.addFeatureWithOrigin(a, "nax_int8", .derived);

    const m5_host: PrebuiltHost = .{
        .os = "macos",
        .arch = "arm64",
        .os_version = "26.2",
        .backend = "metal",
        .gpu_family = "apple10",
        .pkg_kind = .model,
        .device_profile = &prof_ok,
    };

    // 1. Live probed Apple10 macOS 26.2 -> matches ready-built with exact one-line note.
    {
        var ch = (try qmeta.selectArchiveForHost(a, m5_host, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(ch.asset.is_prebuilt);
        try std.testing.expectEqualStrings("ready-built for darwin-arm64 metal apple10", ch.selection_note);
    }

    // 2. macOS 26.1 (< min_os 26.2) -> source fallback.
    {
        var old_os = m5_host;
        old_os.os_version = "26.1";
        const want_note = "ready-built package needs macOS 26.2 or newer (this machine runs macOS 26.1): using the source archive";
        var ch = (try qmeta.selectArchiveForHost(a, old_os, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
        try std.testing.expectEqualStrings(want_note, ch.selection_note);

        // A replay of the default lock, which names no archive, does the same.
        var replay = (try qmeta.selectLockedArchiveForHost(a, null, "qwen4", old_os, false)).?;
        defer replay.deinit(a);
        try std.testing.expect(!replay.asset.is_prebuilt);
        try std.testing.expectEqualStrings(want_note, replay.selection_note);

        // On the wrong GPU, a newer macOS would not help, so the note does not name it.
        old_os.gpu_family = "apple9";
        var other_gpu = (try qmeta.selectArchiveForHost(a, old_os, false)).?;
        defer other_gpu.deinit(a);
        try std.testing.expectEqualStrings(SOURCE_FALLBACK_NO_MATCH_NOTE, other_gpu.selection_note);

        for ([_][]const u8{ "26.2", "26.2.1", "26.10", "27.0" }) |v| {
            var new_os = m5_host;
            new_os.os_version = v;
            var ok = (try qmeta.selectArchiveForHost(a, new_os, false)).?;
            defer ok.deinit(a);
            try std.testing.expect(ok.asset.is_prebuilt);
        }
    }

    // 3. Apple9 -> source fallback.
    {
        var m4_host = m5_host;
        m4_host.gpu_family = "apple9";
        var ch = (try qmeta.selectArchiveForHost(a, m4_host, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }

    // 4. Overlay-forged / declared (unprobed) metal4 + NAX -> MUST NOT match (attested provenance required).
    {
        var prof_forged: quickdevice.DeviceProfile = .{};
        defer prof_forged.deinit(a);
        try prof_forged.addFeatureWithOrigin(a, "metal4", .declared);
        try prof_forged.addFeatureWithOrigin(a, "nax_bf16", .declared);
        try prof_forged.addFeatureWithOrigin(a, "nax_int8", .declared);
        var forged = m5_host;
        forged.device_profile = &prof_forged;
        var ch = (try qmeta.selectArchiveForHost(a, forged, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }

    // 5. ABI mismatch -> source fallback.
    {
        var bad_abi = m5_host;
        bad_abi.host_model_abi = 99;
        var ch = (try qmeta.selectArchiveForHost(a, bad_abi, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }

    // 6. Unknown constraint key on prebuilt asset -> non-matching (forward-compat source fallback).
    const unk_json =
        \\{
        \\  "schema": 1, "package": "demo", "version": "0.1.0", "tag": "demo-v0.1.0",
        \\  "commit": "0123456789abcdef0123456789abcdef01234567", "source_archive": "demo-0.1.0-source.tar.gz",
        \\  "assets": [
        \\    {"name": "demo-0.1.0-source.tar.gz", "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "kind": "source"},
        \\    {"name": "demo-0.1.0-darwin-arm64.tar.gz", "sha256": "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210", "kind": "prebuilt", "os": "macos", "arch": "arm64", "min_os": "15.0", "future_flag": true, "binaries": [{"path": "zig-out/bin/demo", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
        \\  ]
        \\}
    ;
    var umeta = try parseReleaseMetadataJsonAlloc(a, unk_json);
    defer umeta.deinit(a);
    {
        var ch = (try umeta.selectArchiveForHost(a, .{ .os = "macos", .arch = "arm64", .os_version = "26.2" }, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }

    // 7. Ambiguous >=2 matching prebuilt assets -> fail closed with AmbiguousPrebuiltAsset.
    const amb_json =
        \\{
        \\  "schema": 1, "package": "demo", "version": "0.1.0", "tag": "demo-v0.1.0",
        \\  "commit": "0123456789abcdef0123456789abcdef01234567", "source_archive": "demo-0.1.0-source.tar.gz",
        \\  "assets": [
        \\    {"name": "demo-0.1.0-source.tar.gz", "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "kind": "source"},
        \\    {"name": "demo-0.1.0-darwin-arm64-a.tar.gz", "sha256": "1111111111111111111111111111111111111111111111111111111111111111", "kind": "prebuilt", "os": "macos", "arch": "arm64", "min_os": "15.0", "binaries": [{"path": "zig-out/bin/demo", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]},
        \\    {"name": "demo-0.1.0-darwin-arm64-b.tar.gz", "sha256": "2222222222222222222222222222222222222222222222222222222222222222", "kind": "prebuilt", "os": "macos", "arch": "arm64", "min_os": "15.0", "binaries": [{"path": "zig-out/bin/demo", "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
        \\  ]
        \\}
    ;
    var ameta = try parseReleaseMetadataJsonAlloc(a, amb_json);
    defer ameta.deinit(a);
    try std.testing.expectError(
        error.AmbiguousPrebuiltAsset,
        ameta.selectArchiveForHost(a, .{ .os = "macos", .arch = "arm64", .os_version = "26.2" }, false),
    );
}

test "release_fetch (#1641): matchesHost edge cases (min_os, metal4 provenance, abi, bad JSON types, minVersionStr)" {
    const a = std.testing.allocator;

    // minVersionStr chooses the stricter lower bound.
    try std.testing.expectEqualStrings("15.0", minVersionStr("26.2", "15.0").?);
    try std.testing.expectEqualStrings("15.0", minVersionStr("15.0", "15.2").?);
    try std.testing.expectEqualStrings("15.0", minVersionStr(null, "15.0").?);
    try std.testing.expectEqualStrings("26.2", minVersionStr("26.2", null).?);
    try std.testing.expectEqual(@as(?[]const u8, null), minVersionStr(null, null));

    const mac_host: PrebuiltHost = .{ .os = "macos", .arch = "arm64", .os_version = "26.2", .backend = "metal" };
    const lin_host: PrebuiltHost = .{ .os = "linux", .arch = "x86_64", .backend = "cpu" };

    // 1. min_os missing on macOS -> non-matching (source fallback).
    {
        var m = try parseReleaseMetadataJsonAlloc(a,
            \\{"schema":1,"package":"d","version":"0.1.0","tag":"d-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[
            \\  {"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"},
            \\  {"name":"d-0.1.0-darwin-arm64.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"macos","arch":"arm64","binaries":[{"path":"zig-out/bin/d","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
            \\]}
        );
        defer m.deinit(a);
        var ch = (try m.selectArchiveForHost(a, mac_host, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }

    // 2. min_os present on Linux -> non-matching (source fallback).
    {
        var m = try parseReleaseMetadataJsonAlloc(a,
            \\{"schema":1,"package":"d","version":"0.1.0","tag":"d-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[
            \\  {"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"},
            \\  {"name":"d-0.1.0-linux-x86_64.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"linux","arch":"x86_64","min_os":"6.0","binaries":[{"path":"zig-out/bin/d","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
            \\]}
        );
        defer m.deinit(a);
        var ch = (try m.selectArchiveForHost(a, lin_host, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }

    // 3. Unparsable min_os ("abc", "15..0") -> non-matching.
    for ([_][]const u8{ "abc", "15..0" }) |bad_v| {
        const j = try std.fmt.allocPrint(a,
            \\{{"schema":1,"package":"d","version":"0.1.0","tag":"d-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[
            \\  {{"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"}},
            \\  {{"name":"d-0.1.0-darwin-arm64.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"macos","arch":"arm64","min_os":"{s}","binaries":[{{"path":"zig-out/bin/d","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}}]}}
            \\]}}
        , .{bad_v});
        defer a.free(j);
        var m = try parseReleaseMetadataJsonAlloc(a, j);
        defer m.deinit(a);
        var ch = (try m.selectArchiveForHost(a, mac_host, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }

    // 4. Both metal4 provenance checks individually: absent vs declared-unprobed vs derived-probed.
    {
        var m = try parseReleaseMetadataJsonAlloc(a,
            \\{"schema":1,"package":"d","version":"0.1.0","tag":"d-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[
            \\  {"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"},
            \\  {"name":"d-0.1.0-darwin-arm64-metal.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"macos","arch":"arm64","min_os":"26.2","backend":"metal","min_metal":"4.0","binaries":[{"path":"zig-out/bin/d","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
            \\]}
        );
        defer m.deinit(a);
        var prof_empty: quickdevice.DeviceProfile = .{};
        defer prof_empty.deinit(a);
        var h_absent = mac_host;
        h_absent.device_profile = &prof_empty;
        {
            var ch = (try m.selectArchiveForHost(a, h_absent, false)).?;
            defer ch.deinit(a);
            try std.testing.expect(!ch.asset.is_prebuilt);
        }
        var prof_decl: quickdevice.DeviceProfile = .{};
        defer prof_decl.deinit(a);
        try prof_decl.addFeatureWithOrigin(a, "metal4", .declared);
        var h_decl = mac_host;
        h_decl.device_profile = &prof_decl;
        {
            var ch = (try m.selectArchiveForHost(a, h_decl, false)).?;
            defer ch.deinit(a);
            try std.testing.expect(!ch.asset.is_prebuilt);
        }
        var prof_probed: quickdevice.DeviceProfile = .{};
        defer prof_probed.deinit(a);
        try prof_probed.addFeatureWithOrigin(a, "metal4", .derived);
        var h_probed = mac_host;
        h_probed.device_profile = &prof_probed;
        {
            var ch = (try m.selectArchiveForHost(a, h_probed, false)).?;
            defer ch.deinit(a);
            try std.testing.expect(ch.asset.is_prebuilt);
        }
    }

    // 5. ABI rules: missing on backend/model, extra unknown abi key, abi present on lib.
    {
        var m_no_abi = try parseReleaseMetadataJsonAlloc(a,
            \\{"schema":1,"package":"d","version":"0.1.0","tag":"d-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[
            \\  {"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"},
            \\  {"name":"d-0.1.0-darwin-arm64-metal.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"macos","arch":"arm64","min_os":"15.0","backend":"metal","binaries":[{"path":"zig-out/lib/libd.dylib","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
            \\]}
        );
        defer m_no_abi.deinit(a);
        var h_be = mac_host;
        h_be.pkg_kind = .backend;
        var ch_be = (try m_no_abi.selectArchiveForHost(a, h_be, false)).?;
        defer ch_be.deinit(a);
        try std.testing.expect(!ch_be.asset.is_prebuilt);

        var h_mod = mac_host;
        h_mod.pkg_kind = .model;
        var ch_mod = (try m_no_abi.selectArchiveForHost(a, h_mod, false)).?;
        defer ch_mod.deinit(a);
        try std.testing.expect(!ch_mod.asset.is_prebuilt);
    }
    {
        var m_extra_abi = try parseReleaseMetadataJsonAlloc(a,
            \\{"schema":1,"package":"d","version":"0.1.0","tag":"d-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[
            \\  {"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"},
            \\  {"name":"d-0.1.0-darwin-arm64-metal.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"macos","arch":"arm64","min_os":"15.0","backend":"metal","abi":{"backend_abi":8,"future_abi":1},"binaries":[{"path":"zig-out/lib/libd.dylib","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
            \\]}
        );
        defer m_extra_abi.deinit(a);
        var h_be = mac_host;
        h_be.pkg_kind = .backend;
        var ch = (try m_extra_abi.selectArchiveForHost(a, h_be, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }
    {
        var m_lib_abi = try parseReleaseMetadataJsonAlloc(a,
            \\{"schema":1,"package":"d","version":"0.1.0","tag":"d-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[
            \\  {"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"},
            \\  {"name":"d-0.1.0-darwin-arm64.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"macos","arch":"arm64","min_os":"15.0","abi":{"backend_abi":8},"binaries":[{"path":"zig-out/bin/d","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
            \\]}
        );
        defer m_lib_abi.deinit(a);
        var h_lib = mac_host;
        h_lib.pkg_kind = .lib;
        var ch = (try m_lib_abi.selectArchiveForHost(a, h_lib, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
    }

    // 6. Wrong JSON type on known prebuilt key degrades to source fallback (never breaks `--from-source`).
    {
        var m_bad_type = try parseReleaseMetadataJsonAlloc(a,
            \\{"schema":1,"package":"d","version":"0.1.0","tag":"d-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[
            \\  {"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"},
            \\  {"name":"d-0.1.0-darwin-arm64.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"macos","arch":"arm64","min_os":15,"gpu_families":"apple10","binaries":[{"path":"zig-out/bin/d","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"}]}
            \\]}
        );
        defer m_bad_type.deinit(a);
        var ch = (try m_bad_type.selectArchiveForHost(a, mac_host, false)).?;
        defer ch.deinit(a);
        try std.testing.expect(!ch.asset.is_prebuilt);
        var ch_src = (try m_bad_type.selectArchiveForHost(a, mac_host, true)).?;
        defer ch_src.deinit(a);
        try std.testing.expect(!ch_src.asset.is_prebuilt);
    }
}

test "release_fetch: only the built-in keys verify quicksilver-ai/*" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const tool_env: tools.EnvLookup = .{ .path_override = "/usr/bin:/bin:/opt/homebrew/bin:/usr/local/bin" };

    try std.testing.expect(!trust.HAS_TEST_RELEASE_KEY);
    try std.testing.expectEqual(@as(usize, 1), trust.OFFICIAL_KEYS.len);
    try std.testing.expectEqualStrings("AAAAC3NzaC1lZDI1NTE5AAAAICzOYXa9xiLVIIrMg7TVTrf6qOQjgP+sOxoWqZ8Ovc/u", trust.OFFICIAL_KEYS[0].key_blob);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_abs);

    const sums_body = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa  demo.tar.gz\n";
    try tmp.dir.writeFile(io, .{ .sub_path = "SHA256SUMS", .data = sums_body });
    const sums_path = try std.fmt.allocPrint(a, "{s}/SHA256SUMS", .{tmp_abs});
    defer a.free(sums_path);

    // [0] and [1] stand for the built-in keys, [2] is a third key.
    var pubs: [3]trust.SshPublicKeyInfo = undefined;
    var sigs: [3][]u8 = undefined;
    var made: usize = 0;
    defer for (0..made) |i| {
        pubs[i].deinit(a);
        a.free(sigs[i]);
    };
    for (0..3) |i| {
        const key_path = try std.fmt.allocPrint(a, "{s}/key{d}", .{ tmp_abs, i });
        defer a.free(key_path);
        var gen = try tools.run(a, io, .ssh_keygen_sign, .{
            .tool_args = &.{ "-t", "ed25519", "-N", "", "-f", key_path },
            .env_lookup = tool_env,
        });
        defer gen.deinit(a);
        try std.testing.expect(gen.status == .exited and gen.status.exited == 0);
        pubs[i] = try trust.deriveSshPublicKeyFromSigningKeyAlloc(a, io, key_path, tool_env);
        errdefer pubs[i].deinit(a);
        const sig_name = try std.fmt.allocPrint(a, "sig{d}", .{i});
        defer a.free(sig_name);
        const sig_path = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp_abs, sig_name });
        defer a.free(sig_path);
        try trust.signAndSelfVerifySumsSsh(a, io, key_path, &pubs[i], sums_path, sums_body, sig_path, tool_env);
        sigs[i] = try tmp.dir.readFileAlloc(io, sig_name, a, .limited(64 * 1024));
        made = i + 1;
    }

    // The right key, but for another purpose.
    const key0_path = try std.fmt.allocPrint(a, "{s}/key0", .{tmp_abs});
    defer a.free(key0_path);
    var git_sig = try tools.run(a, io, .ssh_keygen_sign, .{
        .tool_args = &.{ "-Y", "sign", "-f", key0_path, "-n", "git" },
        .stdin_data = sums_body,
        .env_lookup = tool_env,
    });
    defer git_sig.deinit(a);
    try std.testing.expect(trust.isSshSignatureArmored(git_sig.stdout));

    var keys: [2]trust.AllowedSignerEntry = undefined;
    for (&keys, pubs[0..2]) |*k, p| k.* = .{ .owner = @constCast("quicksilver-ai"), .key_type = p.key_type, .key_blob = p.key_blob };

    // The user trusts the third key wherever that is possible.
    try tmp.dir.createDirPath(io, "home");
    const home = try std.fmt.allocPrint(a, "{s}/home", .{tmp_abs});
    defer a.free(home);
    const home_env: home_env_mod.HomeEnv = .{ .home = home };
    var added = try trust.addTrustedPublisher(a, io, home_env, "thirdparty", pubs[2].canonical_line, tool_env);
    defer added.deinit(a);
    try std.testing.expectError(error.OfficialPublisherReserved, trust.addTrustedPublisher(a, io, home_env, "Quicksilver-AI", pubs[2].canonical_line, tool_env));
    const overrides = [_]trust.TrustPublisherOverride{.{ .owner = @constCast("quicksilver-ai"), .fingerprint = pubs[2].fingerprint }};
    const host: PrebuiltHost = .{
        .os = "macos",
        .arch = "arm64",
        .home_env = home_env,
        .trust_publishers = &overrides,
        .unit_test_official_keys = &keys,
    };
    var tracked = host;
    tracked.unit_test_official_keys = null;

    var sums: std.StringArrayHashMapUnmanaged([64]u8) = .empty;
    defer sums.deinit(a);
    for ([_][]const u8{ "quicksilver-ai/quicksilver", "Quicksilver-AI/qwen4" }) |slug| {
        for ([_]bool{ true, false }) |prebuilt| {
            for (sigs[0..2]) |sig| {
                try std.testing.expectEqual(SignatureVerdict.verified, try verifyReleaseSignature(a, io, slug, host, prebuilt, sums_body, &sums, sig, null, tool_env));
                try std.testing.expectError(error.InvalidReleaseSignature, verifyReleaseSignature(a, io, slug, tracked, prebuilt, sums_body, &sums, sig, null, tool_env));
            }
            // The third key with its own release.pub, the other purpose, an OpenSSL signature, no signature.
            for ([_]?[]const u8{ sigs[2], git_sig.stdout, "\x30\x45 raw OpenSSL bytes", null }) |sig| {
                try std.testing.expectError(error.InvalidReleaseSignature, verifyReleaseSignature(a, io, slug, host, prebuilt, sums_body, &sums, sig, pubs[2].canonical_line, tool_env));
            }
            // A changed list, and no ssh-keygen.
            try std.testing.expectError(error.InvalidReleaseSignature, verifyReleaseSignature(a, io, slug, host, prebuilt, sums_body ++ "x", &sums, sigs[0], null, tool_env));
            try std.testing.expectError(error.InvalidReleaseSignature, verifyReleaseSignature(a, io, slug, host, prebuilt, sums_body, &sums, sigs[0], null, .{ .path_override = "/nonexistent" }));
        }
    }

    // Another publisher has only its own keys.
    try std.testing.expectEqual(SignatureVerdict.verified, try verifyReleaseSignature(a, io, "thirdparty/repo", host, true, sums_body, &sums, sigs[2], pubs[2].canonical_line, tool_env));
    try std.testing.expectError(error.InvalidReleaseSignature, verifyReleaseSignature(a, io, "thirdparty/repo", host, true, sums_body, &sums, sigs[0], pubs[0].canonical_line, tool_env));
    try std.testing.expectEqual(
        SignatureVerdict.untrusted_third_party_fallback,
        try verifyReleaseSignature(a, io, "unknown/repo", host, true, sums_body, &sums, sigs[2], pubs[2].canonical_line, tool_env),
    );
}

test "release_fetch (#1641): install Gate 3 verifyPrebuiltTreeAgainstManifest direct refusal & acceptance" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "zig-out/bin");
    try tmp.dir.writeFile(io, .{ .sub_path = "LICENSE", .data = "Apache-2.0\n" });
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const good_exe = try binary_inspect.TestBuilders.buildSyntheticMachoAlloc(
        a,
        binary_inspect.CPU_TYPE_ARM64,
        binary_inspect.MH_EXECUTE,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        null,
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(good_exe);
    const good_sha = fsopen.sha256BytesHex(good_exe);
    try tmp.dir.writeFile(io, .{ .sub_path = "zig-out/bin/demo", .data = good_exe });

    var pkg_bin = try manifest.Manifest.parseFromYaml(
        a,
        "package:\n  name: demo\n  version: 0.1.0\nbin:\n  demo: zig-out/bin/demo\n",
    );
    defer pkg_bin.deinit();

    const bins = [_]BinaryEntry{.{ .path = @constCast("zig-out/bin/demo"), .sha256 = good_sha }};

    // 1. Valid Mach-O arm64 executable passes Gate 3.
    try verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_bin, "macos", "arm64", null, null, .{}, "15.0", &bins, "demo");

    // 2. Binary digest mismatch fails closed with ArchiveDigestMismatch.
    const wrong_bins = [_]BinaryEntry{.{ .path = @constCast("zig-out/bin/demo"), .sha256 = "0000000000000000000000000000000000000000000000000000000000000000".* }};
    try std.testing.expectError(
        error.ArchiveDigestMismatch,
        verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_bin, "macos", "arm64", null, null, .{}, "15.0", &wrong_bins, "demo"),
    );

    // 3. Wrong expected arch fails closed.
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_bin, "macos", "x86_64", null, null, .{}, "15.0", &bins, "demo"),
    );

    // 4. minos > max_minos fails closed.
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_bin, "macos", "arm64", null, null, .{}, "14.5", &bins, "demo"),
    );

    // 5. Undeclared extra native binary in tree fails closed (qpk scan NativeTrust).
    try tmp.dir.writeFile(io, .{ .sub_path = "zig-out/bin/sneaky", .data = good_exe });
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_bin, "macos", "arm64", null, null, .{}, "15.0", &bins, "demo"),
    );
    try tmp.dir.deleteFile(io, "zig-out/bin/sneaky");

    // 6. Missing LC_CODE_SIGNATURE on macOS arm64 fails closed.
    const unsigned_exe = try binary_inspect.TestBuilders.buildSyntheticMachoAlloc(
        a,
        binary_inspect.CPU_TYPE_ARM64,
        binary_inspect.MH_EXECUTE,
        .{ .major = 15, .minor = 0, .patch = 0 },
        false,
        null,
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(unsigned_exe);
    const unsigned_sha = fsopen.sha256BytesHex(unsigned_exe);
    try tmp.dir.writeFile(io, .{ .sub_path = "zig-out/bin/demo", .data = unsigned_exe });
    const unsigned_bins = [_]BinaryEntry{.{ .path = @constCast("zig-out/bin/demo"), .sha256 = unsigned_sha }};
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_bin, "macos", "arm64", null, null, .{}, "15.0", &unsigned_bins, "demo"),
    );

    // 7. Non-system dylib dependency fails closed.
    const brew_exe = try binary_inspect.TestBuilders.buildSyntheticMachoAlloc(
        a,
        binary_inspect.CPU_TYPE_ARM64,
        binary_inspect.MH_EXECUTE,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        null,
        &.{"/opt/homebrew/lib/libevil.dylib"},
        &.{},
    );
    defer a.free(brew_exe);
    const brew_sha = fsopen.sha256BytesHex(brew_exe);
    try tmp.dir.writeFile(io, .{ .sub_path = "zig-out/bin/demo", .data = brew_exe });
    const brew_bins = [_]BinaryEntry{.{ .path = @constCast("zig-out/bin/demo"), .sha256 = brew_sha }};
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_bin, "macos", "arm64", null, null, .{}, "15.0", &brew_bins, "demo"),
    );

    // 8. Archive package.kind: model enforces abi even if consumer placed it under libs:.
    try tmp.dir.deleteFile(io, "zig-out/bin/demo");
    try tmp.dir.createDirPath(io, "zig-out/lib");
    const good_dylib = try binary_inspect.TestBuilders.buildSyntheticMachoAlloc(
        a,
        binary_inspect.CPU_TYPE_ARM64,
        binary_inspect.MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        "@rpath/libqwen4.dylib",
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(good_dylib);
    const dylib_sha = fsopen.sha256BytesHex(good_dylib);
    try tmp.dir.writeFile(io, .{ .sub_path = "zig-out/lib/libqwen4.dylib", .data = good_dylib });
    var pkg_model = try manifest.Manifest.parseFromYaml(
        a,
        "package:\n  name: qwen4\n  version: 0.1.0\n  kind: model\nentrypoints:\n  metal:\n    library: zig-out/lib/libqwen4.dylib\n",
    );
    defer pkg_model.deinit();
    const mod_bins = [_]BinaryEntry{.{ .path = @constCast("zig-out/lib/libqwen4.dylib"), .sha256 = dylib_sha }};
    // Missing abi -> refused.
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_model, "macos", "arm64", "metal", null, .{}, "15.0", &mod_bins, "qwen4"),
    );
    // Mismatched host ABI -> refused.
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_model, "macos", "arm64", "metal", .{ .engine_abi = 2, .model_abi = 99 }, .{ .engine_abi = 2, .model_abi = 3 }, "15.0", &mod_bins, "qwen4"),
    );
    // Exact matching model ABI -> passes.
    try verifyPrebuiltTreeAgainstManifest(a, root_abs, &pkg_model, "macos", "arm64", "metal", .{ .engine_abi = 2, .model_abi = 3 }, .{ .engine_abi = 2, .model_abi = 3 }, "15.0", &mod_bins, "qwen4");
}

test "a library that no backend needs: collectDeclaredPrebuiltBinariesAlloc, archiveEntrypoint" {
    const a = std.testing.allocator;
    const yaml = "package:\n  name: demo\n  version: 0.1.0\n  kind: {s}\nentrypoints:\n  default:\n    library: zig-out/lib/libdemo{{ext}}\n";
    for ([_][]const u8{ "lib", "model", "backend" }, [_]bool{ true, false, false }) |kind, ok| {
        const text = try std.fmt.allocPrint(a, yaml, .{kind});
        defer a.free(text);
        var m = try manifest.Manifest.parseFromYaml(a, text);
        defer m.deinit();
        const entrypoint = archiveEntrypoint(null, true);
        if (!ok) {
            try std.testing.expectError(error.InvalidReleaseMetadata, collectDeclaredPrebuiltBinariesAlloc(a, &m, "linux", entrypoint));
            continue;
        }
        for ([_][]const u8{ "linux", "macos" }, [_][]const u8{ "zig-out/lib/libdemo.so", "zig-out/lib/libdemo.dylib" }) |os, path| {
            const found = try collectDeclaredPrebuiltBinariesAlloc(a, &m, os, entrypoint);
            defer {
                for (found) |*d| d.deinit(a);
                a.free(found);
            }
            try std.testing.expectEqual(@as(usize, 1), found.len);
            try std.testing.expectEqualStrings(path, found[0].rel_path);
            try std.testing.expectEqual(binary_inspect.BinaryRole.shared_library, found[0].role);
        }
        // Without the key an archive holds only programs, as before.
        try std.testing.expectEqual(@as(usize, 0), (try collectDeclaredPrebuiltBinariesAlloc(a, &m, "linux", archiveEntrypoint(null, false))).len);
    }
    try std.testing.expectEqualStrings("metal", archiveEntrypoint("metal", false).?);
}

test "a library that no backend needs: release.json" {
    const a = std.testing.allocator;
    const host: PrebuiltHost = .{ .os = "linux", .arch = "x86_64", .backend = "cpu", .pkg_kind = .lib };
    const text =
        \\{{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","assets":[
        \\  {{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}},
        \\  {{"name":"demo-0.1.0-linux-x86_64.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"linux","arch":"x86_64",{s}"binaries":[{{"path":"zig-out/lib/libdemo.so","sha256":"2222222222222222222222222222222222222222222222222222222222222222"}}]}}
        \\]}}
    ;
    for (
        [_][]const u8{ "\"library\":\"default\",", "\"library\":\"other\",", "\"library\":1,", "\"library\":\"default\",\"backend\":\"cpu\"," },
        [_]bool{ true, false, false, false },
    ) |key, ready_built| {
        const json = try std.fmt.allocPrint(a, text, .{key});
        defer a.free(json);
        var meta = try parseReleaseMetadataJsonAlloc(a, json);
        defer meta.deinit(a);
        var choice = (try meta.selectArchiveForHost(a, host, false)).?;
        defer choice.deinit(a);
        try std.testing.expectEqual(ready_built, choice.asset.is_prebuilt);
        if (ready_built) try std.testing.expect(choice.asset.library_default);
    }
}

test "min_cpu: a computer below the level takes the source, and qpk says why" {
    const a = std.testing.allocator;
    const text =
        \\{{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","assets":[
        \\  {{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}},
        \\  {{"name":"demo-0.1.0-linux-{s}.tar.gz","sha256":"1111111111111111111111111111111111111111111111111111111111111111","kind":"prebuilt","os":"linux","arch":"{s}",{s}"binaries":[{{"path":"zig-out/bin/demo","sha256":"2222222222222222222222222222222222222222222222222222222222222222"}}]}}
        \\]}}
    ;
    const v3 = "\"min_cpu\":\"x86_64_v3\",";
    const ready_built = "ready-built for linux-x86_64";
    const Case = struct { arch: []const u8 = "x86_64", key: []const u8, level: ?X86Level, note: []const u8 };
    for ([_]Case{
        .{ .key = v3, .level = .x86_64, .note = "ready-built package needs an x86_64_v3 processor (this machine has x86_64): using the source archive" },
        .{ .key = v3, .level = .x86_64_v2, .note = "ready-built package needs an x86_64_v3 processor (this machine has x86_64_v2): using the source archive" },
        .{ .key = v3, .level = .x86_64_v3, .note = ready_built },
        .{ .key = v3, .level = .x86_64_v4, .note = ready_built },
        .{ .key = v3, .level = null, .note = SOURCE_FALLBACK_NO_MATCH_NOTE },
        .{ .key = "", .level = .x86_64, .note = ready_built },
        .{ .key = "", .level = null, .note = ready_built },
        .{ .key = "\"min_cpu\":\"x86_64\",", .level = .x86_64_v4, .note = SOURCE_FALLBACK_NO_MATCH_NOTE },
        .{ .key = "\"min_cpu\":\"x86_64_v5\",", .level = .x86_64_v4, .note = SOURCE_FALLBACK_NO_MATCH_NOTE },
        .{ .key = "\"min_cpu\":3,", .level = .x86_64_v4, .note = SOURCE_FALLBACK_NO_MATCH_NOTE },
        .{ .arch = "arm64", .key = v3, .level = .x86_64_v4, .note = SOURCE_FALLBACK_NO_MATCH_NOTE },
    }) |case| {
        const json = try std.fmt.allocPrint(a, text, .{ case.arch, case.arch, case.key });
        defer a.free(json);
        var meta = try parseReleaseMetadataJsonAlloc(a, json);
        defer meta.deinit(a);
        const host: PrebuiltHost = .{ .os = "linux", .arch = case.arch, .x86_level = case.level, .backend = "cpu", .pkg_kind = .lib };
        var choice = (try meta.selectArchiveForHost(a, host, false)).?;
        defer choice.deinit(a);
        // A replay of the default lock, which names no archive, does the same.
        var replay = (try meta.selectLockedArchiveForHost(a, null, "demo", host, false)).?;
        defer replay.deinit(a);
        for ([_]*const ArchiveChoice{ &choice, &replay }) |taken| {
            try std.testing.expectEqualStrings(case.note, taken.selection_note);
            try std.testing.expectEqual(std.mem.eql(u8, case.note, ready_built), taken.asset.is_prebuilt);
        }
    }
}

test "source_layout parsing and validateDeclaredClosureSubdir (#1807)" {
    const gpa = std.testing.allocator;

    // 1. normalizeRelativeSubdir single owner.
    try std.testing.expectEqualStrings("packages/qsrv", manifest.normalizeRelativeSubdir("./packages/qsrv/").?);
    try std.testing.expectEqualStrings("packages/qsrv", manifest.normalizeRelativeSubdir("packages/qsrv").?);
    try std.testing.expectEqual(@as(?[]const u8, null), manifest.normalizeRelativeSubdir(""));
    try std.testing.expectEqual(@as(?[]const u8, null), manifest.normalizeRelativeSubdir("./"));
    try std.testing.expectEqual(@as(?[]const u8, null), manifest.normalizeRelativeSubdir("/etc/passwd"));
    try std.testing.expectEqual(@as(?[]const u8, null), manifest.normalizeRelativeSubdir("packages/../other"));
    try std.testing.expectEqual(@as(?[]const u8, null), manifest.normalizeRelativeSubdir("packages/.git/hooks"));

    // 2. parseReleaseMetadataJsonAlloc accepts package_root, closure+source_subdir, and legacy omitted.
    {
        var m_pr = try parseReleaseMetadataJsonAlloc(gpa,
            \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","source_layout":"package_root","assets":[{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}]}
        );
        defer m_pr.deinit(gpa);
        try std.testing.expectEqual(@as(?SourceLayout, .package_root), m_pr.source_layout);
        try std.testing.expectEqual(@as(?[]u8, null), m_pr.source_subdir);
    }
    {
        var m_cl = try parseReleaseMetadataJsonAlloc(gpa,
            \\{"schema":1,"package":"qsrv","version":"0.1.0","tag":"qsrv-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"qsrv-0.1.0-source.tar.gz","source_layout":"closure","source_subdir":"./packages/quickserve/","assets":[{"name":"qsrv-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}]}
        );
        defer m_cl.deinit(gpa);
        try std.testing.expectEqual(@as(?SourceLayout, .closure), m_cl.source_layout);
        try std.testing.expectEqualStrings("packages/quickserve", m_cl.source_subdir.?);
    }
    {
        var m_leg = try parseReleaseMetadataJsonAlloc(gpa,
            \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","assets":[{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}]}
        );
        defer m_leg.deinit(gpa);
        try std.testing.expectEqual(@as(?SourceLayout, null), m_leg.source_layout);
        try std.testing.expectEqual(@as(?[]u8, null), m_leg.source_subdir);
    }

    // 3. Invalid source_layout / source_subdir combinations fail closed.
    for ([_][]const u8{
        // Unsupported source_layout value
        \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","source_layout":"repo_root","source_subdir":"packages/demo","assets":[{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}]}
        ,
        // package_root with source_subdir
        \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","source_layout":"package_root","source_subdir":"packages/demo","assets":[{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}]}
        ,
        // closure missing source_subdir
        \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","source_layout":"closure","assets":[{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}]}
        ,
        // closure with traversal source_subdir
        \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","source_layout":"closure","source_subdir":"../escape","assets":[{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}]}
        ,
        // source_subdir without source_layout
        \\{"schema":1,"package":"demo","version":"0.1.0","tag":"demo-v0.1.0","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"demo-0.1.0-source.tar.gz","source_subdir":"packages/demo","assets":[{"name":"demo-0.1.0-source.tar.gz","sha256":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","kind":"source"}]}
        ,
    }) |bad_json| {
        try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(gpa, bad_json));
    }

    // 4. validateDeclaredClosureSubdir enforces matching normalized subdirs.
    try std.testing.expectEqualStrings(
        "packages/quickserve",
        try validateDeclaredClosureSubdir("qsrv-v0.1.0", "my-alias", "./packages/quickserve/", "packages/quickserve"),
    );
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        validateDeclaredClosureSubdir("qsrv-v0.1.0", "qsrv", null, "packages/quickserve"),
    );
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        validateDeclaredClosureSubdir("qsrv-v0.1.0", "qsrv", "packages/wrong", "packages/quickserve"),
    );
    try std.testing.expectError(
        error.InvalidReleaseMetadata,
        validateDeclaredClosureSubdir("qsrv-v0.1.0", "qsrv", "packages/quickserve", "../bad"),
    );
}

test "parseReleaseMetadataJsonAlloc (#1810): refuses +build and >128-char version or asset names" {
    const a = std.testing.allocator;
    const build_meta_json =
        \\{"schema":1,"package":"d","version":"0.1.0+build.1","tag":"d-v0.1.0+build.1","commit":"0123456789abcdef0123456789abcdef01234567","source_archive":"d-0.1.0-source.tar.gz","assets":[{"name":"d-0.1.0-source.tar.gz","sha256":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef","kind":"source"}]}
    ;
    try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(a, build_meta_json));

    const long_ver_buf: [129]u8 = @splat('1');
    const long_ver_json = try std.fmt.allocPrint(
        a,
        "{{\"schema\":1,\"package\":\"d\",\"version\":\"{s}\",\"tag\":\"d-v1\",\"commit\":\"0123456789abcdef0123456789abcdef01234567\",\"source_archive\":\"d-0.1.0-source.tar.gz\",\"assets\":[{{\"name\":\"d-0.1.0-source.tar.gz\",\"sha256\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\",\"kind\":\"source\"}}]}}",
        .{&long_ver_buf},
    );
    defer a.free(long_ver_json);
    try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(a, long_ver_json));

    const long_src_buf: [129]u8 = @splat('a');
    const long_src_json = try std.fmt.allocPrint(
        a,
        "{{\"schema\":1,\"package\":\"d\",\"version\":\"0.1.0\",\"tag\":\"d-v0.1.0\",\"commit\":\"0123456789abcdef0123456789abcdef01234567\",\"source_archive\":\"{s}.tar.gz\",\"assets\":[{{\"name\":\"{s}.tar.gz\",\"sha256\":\"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef\",\"kind\":\"source\"}}]}}",
        .{ &long_src_buf, &long_src_buf },
    );
    defer a.free(long_src_json);
    try std.testing.expectError(error.InvalidReleaseMetadata, parseReleaseMetadataJsonAlloc(a, long_src_json));
}
