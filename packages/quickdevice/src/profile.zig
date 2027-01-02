//! Core `DeviceProfile` data model for `quickdevice`.
//!
//! Represents a probed and/or user-declared hardware profile (Apple Silicon Metal/NAX,
//! AMD RDNA 4 / HIP, NVIDIA CUDA, Intel, or CPU-only) that `quickpack` (`qpk`) recipe
//! matchers, C/Swift/Rust/Python hosts, and the `quickdevice` CLI consume deterministically.

const std = @import("std");
const builtin = @import("builtin");

const Allocator = std.mem.Allocator;

/// Version of the device file format. A new key needs a higher version: an older quickdevice then
/// refuses the file because of its version, and not because of a key that it does not know (#2021).
pub const CURRENT_SCHEMA_VERSION: u32 = 1;

/// Validates safe lowercase endpoint identifiers (`default`, `metal`, `rdna4`, `rdna4-gfx1201`,
/// `cuda`, `hip`, `cpu`): non-empty, `<= 64` chars, lowercase ASCII `[a-z0-9_-]`, not starting with `-`.
/// Single owner shared by `quickdevice` and `quickpack` (`devmatch` re-exports it).
/// Note: `default` is accepted here because manifests use `default` as an entrypoint key;
/// complete device profiles refuse `default` and `unknown` separately in `validateCompleteProfile`.
pub const isSafeEndpointName = @import("backend_catalog").isSafeEndpointName;

pub const isSafeCIdent = @import("backend_catalog").isSafeCIdent;
pub const INVALID_OVERRIDE_KEY = "invalid override key (must be a C identifier [A-Za-z_][A-Za-z0-9_]*)";

/// Validates safe environment variable / override values: refuses NUL, CR, and LF.
/// Single owner shared by `quickdevice` and `quickpack`.
pub fn isSafeEnvVal(s: []const u8) bool {
    for (s) |c| {
        if (c == 0 or c == '\n' or c == '\r') return false;
    }
    return true;
}

pub const Vendor = enum(u8) {
    unknown = 0,
    apple = 1,
    amd = 2,
    nvidia = 3,
    intel = 4,

    pub fn asString(self: Vendor) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .apple => "apple",
            .amd => "amd",
            .nvidia => "nvidia",
            .intel => "intel",
        };
    }

    pub fn parse(raw: []const u8) ?Vendor {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "apple")) return .apple;
        if (std.ascii.eqlIgnoreCase(s, "amd") or std.ascii.eqlIgnoreCase(s, "ati")) return .amd;
        if (std.ascii.eqlIgnoreCase(s, "nvidia")) return .nvidia;
        if (std.ascii.eqlIgnoreCase(s, "intel")) return .intel;
        if (std.ascii.eqlIgnoreCase(s, "unknown")) return .unknown;
        return null;
    }
};

pub const Arch = enum(u8) {
    unknown = 0,
    arm64 = 1,
    x86_64 = 2,

    pub fn asString(self: Arch) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .arm64 => "arm64",
            .x86_64 => "x86_64",
        };
    }

    pub fn parse(raw: []const u8) ?Arch {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "arm64") or std.ascii.eqlIgnoreCase(s, "aarch64")) return .arm64;
        if (std.ascii.eqlIgnoreCase(s, "x86_64") or std.ascii.eqlIgnoreCase(s, "amd64") or std.ascii.eqlIgnoreCase(s, "x64")) return .x86_64;
        if (std.ascii.eqlIgnoreCase(s, "unknown")) return .unknown;
        return null;
    }

    pub fn fromBuiltin() Arch {
        return switch (builtin.cpu.arch) {
            .aarch64, .aarch64_be => .arm64,
            .x86_64 => .x86_64,
            else => .unknown,
        };
    }
};

pub const Os = enum(u8) {
    unknown = 0,
    macos = 1,
    linux = 2,
    windows = 3,

    pub fn asString(self: Os) []const u8 {
        return switch (self) {
            .unknown => "unknown",
            .macos => "macos",
            .linux => "linux",
            .windows => "windows",
        };
    }

    pub fn parse(raw: []const u8) ?Os {
        const s = std.mem.trim(u8, raw, " \t\r\n");
        if (std.ascii.eqlIgnoreCase(s, "macos") or std.ascii.eqlIgnoreCase(s, "darwin") or std.ascii.eqlIgnoreCase(s, "osx")) return .macos;
        if (std.ascii.eqlIgnoreCase(s, "linux")) return .linux;
        if (std.ascii.eqlIgnoreCase(s, "windows") or std.ascii.eqlIgnoreCase(s, "win32")) return .windows;
        if (std.ascii.eqlIgnoreCase(s, "unknown")) return .unknown;
        return null;
    }

    pub fn fromBuiltin() Os {
        return switch (builtin.os.tag) {
            .macos => .macos,
            .linux => .linux,
            .windows => .windows,
            else => .unknown,
        };
    }
};

pub const Origin = enum {
    missing,
    host,
    metal,
    plugin,
    catalog,
    derived,
    declared,
    user,
    project,
    environment,
    explicit,

    /// True iff this origin represents a live hardware/OS probe observation (`.host`, `.metal`)
    /// or a capability derived directly from live hardware observation via `capability.zig`
    /// (`.derived`). Never true for `.plugin`, `.catalog`, `.declared`, `.user`, `.project`,
    /// `.environment`, or `.explicit`.
    pub fn isProbed(self: Origin) bool {
        return self == .host or self == .metal or self == .derived;
    }
};

/// Single-owner catalog entry for a hardware capability feature (#826).
/// When `attested == true`, a target requiring this feature matches ONLY when a live
/// `.host` or `.metal` probe reported it — catalog enrichment, declared devices, and
/// overlays may remove an attested feature but may never add or forge one.
pub const FeatureSpec = struct {
    name: []const u8,
    attested: bool = false,
};

pub const FEATURE_CATALOG = [_]FeatureSpec{
    // Hardware-attested features (live .host/.metal probe only).
    .{ .name = "metal4", .attested = true },
    .{ .name = "nax_int8", .attested = true },
    .{ .name = "nax_bf16", .attested = true },
    // Non-attested capability features.
    .{ .name = "bf16", .attested = false },
    .{ .name = "fp16", .attested = false },
    .{ .name = "int8", .attested = false },
    .{ .name = "fp8", .attested = false },
    .{ .name = "fp4", .attested = false },
    .{ .name = "simdgroup_matrix", .attested = false },
    .{ .name = "flash_attn", .attested = false },
    .{ .name = "rdna35", .attested = false },
    .{ .name = "rdna4", .attested = false },
    .{ .name = "wmma_bf16", .attested = false },
    .{ .name = "wmma_int8", .attested = false },
    .{ .name = "wmma_fp8", .attested = false },
    .{ .name = "wave32", .attested = false },
    .{ .name = "mfma", .attested = false },
    .{ .name = "wave64", .attested = false },
    .{ .name = "tma", .attested = false },
    .{ .name = "tensor_cores", .attested = false },
};

pub fn lookupFeatureSpec(name: []const u8) ?FeatureSpec {
    @setEvalBranchQuota(10000);
    for (FEATURE_CATALOG) |spec| {
        if (std.ascii.eqlIgnoreCase(spec.name, name)) return spec;
    }
    return null;
}

/// True iff `name` is marked `attested = true` in `FEATURE_CATALOG`.
pub fn isAttestedFeature(name: []const u8) bool {
    if (lookupFeatureSpec(name)) |spec| return spec.attested;
    return false;
}

/// Supported runtime host page-size bounds (single owner in `quickdevice`, #306).
pub const MIN_PAGE_SIZE: u64 = 4096;
pub const MAX_PAGE_SIZE: u64 = 65536;

/// Returns true iff `ps` is a power of two within `[MIN_PAGE_SIZE, MAX_PAGE_SIZE]`.
pub fn isValidPageSize(ps: u64) bool {
    return ps >= MIN_PAGE_SIZE and ps <= MAX_PAGE_SIZE and std.math.isPowerOfTwo(ps);
}

/// Single-owner working-set derivation when the device does not report a native working set
/// (CUDA, Linux KFD/DRM, fallback): `total - total / 8` (returns 0 when `total_bytes == 0`).
pub fn derivedWorkingSet(total_bytes: u64) u64 {
    return total_bytes - (total_bytes / 8);
}

/// Minimum macOS unified-memory OS headroom reserve (`4 GiB`, `#1028`) kept unwired/unreserved
/// for macOS kernel + WindowServer + `watchdogd` on real Macs (`total >= 8 GiB`).
pub const MIN_OS_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Maximum OS headroom reserve (`32 GiB`, capped at `total / 8` on smaller hosts) kept
/// unwired/unreserved for the OS and watchdog (`#1028`, `#1056` D4, `#1121` D5).
pub const MAX_OS_HEADROOM_BYTES: u64 = 32 * 1024 * 1024 * 1024;
/// Minimum budget floor (`512 MiB`) so tiny synthetic test profiles keep `min(ws, 512 MiB)`.
pub const MIN_BUDGET_FLOOR_BYTES: u64 = 512 * 1024 * 1024;

/// Single-owner hardware GPU allocation ceiling (`alloc_ceiling`, `#1028` addendum):
/// - Unknown or zero `recommended_working_set_bytes` -> `0` (fail-closed, `#306` D5).
/// - On unified-memory macOS when `total_memory_bytes >= 8 GiB` (all real Macs):
///   `total - clamp(total / 8, 4 GiB, 32 GiB)` (12 / 28 / 56 / 112 / 480 GiB on 16 / 32 / 64 / 128 / 512 GiB Macs).
/// - On tiny synthetic unified-memory macOS test profiles (`0 < total < 8 GiB`):
///   `max(total - min(32 GiB, total / 8), min(ws, 512 MiB))`.
/// - Otherwise (non-macOS, discrete GPU, or unset `total_memory_bytes`): `ws`.
pub fn effectiveAllocCeiling(p: *const DeviceProfile) u64 {
    if (!p.present(.recommended_working_set_bytes) or p.recommended_working_set_bytes == 0) {
        return 0;
    }
    const ws = p.recommended_working_set_bytes;
    if (p.present(.total_memory_bytes) and
        p.total_memory_bytes > 0 and
        p.os == .macos and
        p.unified_memory)
    {
        const total = p.total_memory_bytes;
        if (total >= 2 * MIN_OS_HEADROOM_BYTES) {
            const reserve = std.math.clamp(total / 8, MIN_OS_HEADROOM_BYTES, MAX_OS_HEADROOM_BYTES);
            return total -| reserve;
        }
        const headroom = @min(MAX_OS_HEADROOM_BYTES, total / 8);
        const floor = @min(ws, MIN_BUDGET_FLOOR_BYTES);
        return @max(total -| headroom, floor);
    }
    return ws;
}

/// Single-owner Metal wired-residency ceiling (`wired_ceiling`, `#1028`, `#1056` D1/D4):
/// `min(recommended_working_set_bytes, effectiveAllocCeiling(profile))` (`0` when `ws` unknown).
pub fn effectiveWiredCeiling(p: *const DeviceProfile) u64 {
    if (!p.present(.recommended_working_set_bytes) or p.recommended_working_set_bytes == 0) {
        return 0;
    }
    return @min(p.recommended_working_set_bytes, effectiveAllocCeiling(p));
}

/// Single-source rounding rule for `vram_gb` / `memory_gb`: detected bytes converted to nearest GiB
/// (round half-up: `(bytes + 512 MiB) / 1 GiB`), clamped to `u32`. Returns `0` for `0` bytes.
pub fn bytesToMemoryGb(bytes: u64) u32 {
    if (bytes == 0) return 0;
    const half_gib: u64 = 512 * 1024 * 1024;
    const one_gib: u64 = 1024 * 1024 * 1024;
    const gib = (bytes +| half_gib) / one_gib;
    return @intCast(@min(gib, std.math.maxInt(u32)));
}

/// Capacity facts reported by a backend (e.g., CUDA `cuDeviceTotalMem` or a dynamic plugin)
/// to fill ONLY missing fields on a host-probed `DeviceProfile` (#306 Slice B, P1-1/R2).
pub const ProbeReport = struct {
    total_memory_bytes: u64 = 0,
    max_buffer_bytes: u64 = 0,
    recommended_working_set_bytes: u64 = 0,
};

/// Fills ONLY `.missing` capacity fields on `profile` from `report` with provenance `origin`
/// (e.g. `.plugin` or `.host`). Never clobbers an already-present probed or narrowed field.
/// When `total_memory_bytes` is newly filled, also derives missing `vram_gb`, `max_buffer_bytes`,
/// and `recommended_working_set_bytes` (via `derivedWorkingSet`). Derived capacity fields keep
/// `.derived` only when `origin.isProbed()`, otherwise they retain `origin` (e.g. `.plugin`)
/// so plugin-reported capacity is never misclassified as a live hardware probe.
pub fn applyProbeReport(
    allocator: Allocator,
    profile: *DeviceProfile,
    report: ProbeReport,
    origin: Origin,
) Allocator.Error!void {
    const derived_origin: Origin = if (origin.isProbed()) .derived else origin;
    if (report.total_memory_bytes > 0 and !profile.present(.total_memory_bytes)) {
        try profile.setField(allocator, .total_memory_bytes, report.total_memory_bytes, origin);
        if (!profile.present(.vram_gb)) {
            const vram = bytesToMemoryGb(report.total_memory_bytes);
            if (vram > 0) try profile.setField(allocator, .vram_gb, vram, derived_origin);
        }
    }
    if (report.max_buffer_bytes > 0 and !profile.present(.max_buffer_bytes)) {
        try profile.setField(allocator, .max_buffer_bytes, report.max_buffer_bytes, origin);
    } else if (!profile.present(.max_buffer_bytes) and profile.present(.total_memory_bytes)) {
        try profile.setField(allocator, .max_buffer_bytes, profile.total_memory_bytes, derived_origin);
    }
    if (report.recommended_working_set_bytes > 0 and !profile.present(.recommended_working_set_bytes)) {
        try profile.setField(allocator, .recommended_working_set_bytes, report.recommended_working_set_bytes, origin);
    } else if (!profile.present(.recommended_working_set_bytes) and profile.present(.total_memory_bytes)) {
        try profile.setField(allocator, .recommended_working_set_bytes, derivedWorkingSet(profile.total_memory_bytes), derived_origin);
    }
}

/// Records which overlay origin narrowed a probed capacity field while `Provenance` retains
/// the original probe origin (#306).
pub const NarrowedBy = struct {
    max_buffer_bytes: Origin = .missing,
    recommended_working_set_bytes: Origin = .missing,
};

pub const Provenance = struct {
    name: Origin = .missing,
    device_id: Origin = .missing,
    chip: Origin = .missing,
    vendor: Origin = .missing,
    arch: Origin = .missing,
    os: Origin = .missing,
    gpu_family: Origin = .missing,
    gpu_cores: Origin = .missing,
    cpu_cores: Origin = .missing,
    vram_gb: Origin = .missing,
    page_size: Origin = .missing,
    total_memory_bytes: Origin = .missing,
    max_buffer_bytes: Origin = .missing,
    recommended_working_set_bytes: Origin = .missing,
    unified_memory: Origin = .missing,
    memory_bandwidth_gbs: Origin = .missing,
    shared_mem_kb: Origin = .missing,
    slc_exclusive_bytes: Origin = .missing,
    max_threads_per_group: Origin = .missing,
    driver_version: Origin = .missing,
    runtime_abi: Origin = .missing,
    os_version: Origin = .missing,
};

/// Enum of the 22 scalar fields owned by `Provenance` (in `Provenance` declaration order).
pub const ScalarField = std.meta.FieldEnum(Provenance);

/// Field value type for a scalar field `f` in `DeviceProfile`.
pub fn ScalarFieldType(comptime f: ScalarField) type {
    return @FieldType(DeviceProfile, @tagName(f));
}

/// Single-owner identity-group classification over every `ScalarField` (#826 S1c).
/// Exhaustive switch (no `else`) so adding a new scalar field to `Provenance` forces an
/// explicit compile-time decision on whether it travels with the device-identity group.
pub fn isIdentityField(comptime f: ScalarField) bool {
    return switch (f) {
        .name, .device_id, .vendor, .chip, .gpu_family => true,
        .runtime_abi,
        .arch,
        .os,
        .gpu_cores,
        .cpu_cores,
        .vram_gb,
        .page_size,
        .total_memory_bytes,
        .max_buffer_bytes,
        .recommended_working_set_bytes,
        .unified_memory,
        .memory_bandwidth_gbs,
        .shared_mem_kb,
        .slc_exclusive_bytes,
        .max_threads_per_group,
        .driver_version,
        .os_version,
        => false,
    };
}

/// Capacity facts that an overlay may never override (a differing declared value fails, #306).
pub fn isNeverOverriddenCapacityField(comptime f: ScalarField) bool {
    return f == .page_size or f == .total_memory_bytes;
}

/// Capacity facts that an overlay may only narrow (keeping probe origin and recording
/// narrowing in `narrowed_by`, never widening or filling a missing fact, #306).
pub fn isNarrowOnlyCapacityField(comptime f: ScalarField) bool {
    return f == .max_buffer_bytes or f == .recommended_working_set_bytes;
}

/// Single string-unset rule shared by `quickdevice`, `devmatch`, and `quickpack`:
/// empty string `""` or `"unknown"` in any ASCII case means absent.
pub fn isUnsetString(s: []const u8) bool {
    return s.len == 0 or std.ascii.eqlIgnoreCase(s, "unknown");
}

/// Single scalar-unset rule for every field in `Provenance` (Invariant 2):
/// - `[]const u8`: `""` or `"unknown"` (any case)
/// - `u32` / `u64`: `0`
/// - `Vendor` / `Arch` / `Os`: `.unknown`
/// - `bool` (`unified_memory`): no unset value (presence is provenance-only; missing holds `false`)
pub fn isUnset(comptime f: ScalarField, value: ScalarFieldType(f)) bool {
    const T = ScalarFieldType(f);
    return switch (T) {
        []const u8 => isUnsetString(value),
        u32, u64 => value == 0,
        Vendor, Arch, Os => value == .unknown,
        bool => false,
        else => @compileError("unsupported DeviceProfile scalar field type for " ++ @tagName(f)),
    };
}

/// Canonical stored value for a missing scalar field.
pub fn canonicalUnset(comptime f: ScalarField) ScalarFieldType(f) {
    const T = ScalarFieldType(f);
    return switch (T) {
        []const u8 => "",
        u32, u64 => 0,
        Vendor, Arch, Os => .unknown,
        bool => false,
        else => @compileError("unsupported DeviceProfile scalar field type for " ++ @tagName(f)),
    };
}

pub const DeclareScalarFlag = struct {
    field: ScalarField,
    flag: []const u8,
};

/// Single owner for `quickdevice declare` scalar flag names (#866): drives both the CLI parser
/// in `main.zig` and validation / diagnostics in `applyDeclareFlags`.
pub const DECLARE_SCALAR_FLAGS = [_]DeclareScalarFlag{
    .{ .field = .name, .flag = "--name" },
    .{ .field = .device_id, .flag = "--device-id" },
    .{ .field = .chip, .flag = "--chip" },
    .{ .field = .gpu_family, .flag = "--gpu-family" },
    .{ .field = .os, .flag = "--os" },
    .{ .field = .arch, .flag = "--arch" },
    .{ .field = .vram_gb, .flag = "--vram-gb" },
    .{ .field = .gpu_cores, .flag = "--gpu-cores" },
};

pub const DeclareFlags = struct {
    name: ?[]const u8 = null,
    device_id: ?[]const u8 = null,
    chip: ?[]const u8 = null,
    gpu_family: ?[]const u8 = null,
    os: ?Os = null,
    arch: ?Arch = null,
    vram_gb: ?u32 = null,
    gpu_cores: ?u32 = null,
    tags: []const []const u8 = &.{},
    features: []const []const u8 = &.{},
    endpoints: []const []const u8 = &.{},
    overrides: []const []const u8 = &.{},

    pub fn getScalar(self: DeclareFlags, comptime f: ScalarField) ?ScalarFieldType(f) {
        return switch (f) {
            .name => self.name,
            .device_id => self.device_id,
            .chip => self.chip,
            .gpu_family => self.gpu_family,
            .os => self.os,
            .arch => self.arch,
            .vram_gb => self.vram_gb,
            .gpu_cores => self.gpu_cores,
            else => @compileError("field is not in DECLARE_SCALAR_FLAGS: " ++ @tagName(f)),
        };
    }

    pub fn setScalar(self: *DeclareFlags, comptime f: ScalarField, val: ScalarFieldType(f)) void {
        switch (f) {
            .name => self.name = val,
            .device_id => self.device_id = val,
            .chip => self.chip = val,
            .gpu_family => self.gpu_family = val,
            .os => self.os = val,
            .arch => self.arch = val,
            .vram_gb => self.vram_gb = val,
            .gpu_cores => self.gpu_cores = val,
            else => @compileError("field is not in DECLARE_SCALAR_FLAGS: " ++ @tagName(f)),
        }
    }
};

pub const DeclareError = error{
    UnsetFlagValue,
    InvalidOverride,
    InvalidOverrideKey,
    InconsistentProfile,
    OutOfMemory,
};

/// Refuses flag values that are unset, an override without `=` and an override key that is not a C
/// identifier, and names the flag or key in `bad_flag_out`.
pub fn checkDeclareFlags(flags: DeclareFlags, bad_flag_out: ?*[]const u8) error{ UnsetFlagValue, InvalidOverride, InvalidOverrideKey }!void {
    inline for (DECLARE_SCALAR_FLAGS) |entry| {
        if (flags.getScalar(entry.field)) |val| {
            if (isUnset(entry.field, val)) {
                if (bad_flag_out) |out| out.* = entry.flag;
                return error.UnsetFlagValue;
            }
        }
    }
    for (flags.overrides) |kv_raw| {
        const eq = std.mem.indexOfScalar(u8, kv_raw, '=') orelse {
            if (bad_flag_out) |out| out.* = kv_raw;
            return error.InvalidOverride;
        };
        if (!isSafeCIdent(kv_raw[0..eq])) {
            if (bad_flag_out) |out| out.* = kv_raw[0..eq];
            return error.InvalidOverrideKey;
        }
    }
}

/// Applies `quickdevice declare` flags to `p`, stamping `.declared` provenance on all scalar
/// fields, normalizing identity, and verifying `checkPresence`.
pub fn applyDeclareFlags(
    p: *DeviceProfile,
    allocator: Allocator,
    flags: DeclareFlags,
    bad_flag_out: ?*[]const u8,
) DeclareError!void {
    try checkDeclareFlags(flags, bad_flag_out);

    const prior_source = p.source;
    p.source = .declared;
    defer p.source = prior_source;

    inline for (DECLARE_SCALAR_FLAGS) |entry| {
        if (flags.getScalar(entry.field)) |val| {
            try p.setField(allocator, entry.field, val, .declared);
        }
    }
    for (flags.tags) |t| try p.addTag(allocator, t);
    for (flags.features) |f| try p.addFeature(allocator, f);
    for (flags.endpoints) |e| try p.addEndpoint(allocator, e);
    for (flags.overrides) |kv_raw| {
        const eq = std.mem.indexOfScalar(u8, kv_raw, '=').?;
        try p.setOverride(allocator, kv_raw[0..eq], kv_raw[eq + 1 ..]);
    }
    try p.normalizeIdentity(allocator);
    try p.checkPresence();
}

/// Test helper: builds a consistent `DeviceProfile` by writing each supplied scalar field
/// through `setField(..., origin)` and copying supplied lists and overrides.
pub fn testProfile(allocator: Allocator, init_vals: anytype, origin: Origin) Allocator.Error!DeviceProfile {
    var p: DeviceProfile = .{ .source = origin };
    errdefer p.deinit(allocator);
    inline for (@typeInfo(@TypeOf(init_vals)).@"struct".field_names) |fname| {
        const val = @field(init_vals, fname);
        if (comptime std.mem.eql(u8, fname, "schema_version")) {
            p.schema_version = val;
        } else if (comptime std.mem.eql(u8, fname, "endpoints")) {
            for (val) |item| try p.addEndpoint(allocator, item);
        } else if (comptime std.mem.eql(u8, fname, "features")) {
            for (val) |item| try p.addFeature(allocator, item);
        } else if (comptime std.mem.eql(u8, fname, "tags")) {
            for (val) |item| try p.addTag(allocator, item);
        } else if (comptime std.mem.eql(u8, fname, "overrides")) {
            for (val) |kv| try p.setOverride(allocator, kv.key, kv.value);
        } else if (comptime @hasField(Provenance, fname)) {
            try p.setField(allocator, @field(ScalarField, fname), val, origin);
        } else {
            @compileError("testProfile: unknown field '" ++ fname ++ "'");
        }
    }
    p.source = .declared;
    return p;
}

pub const KeyValue = struct {
    origin: Origin = .declared,
    key: []const u8,
    value: []const u8,

    pub fn deinit(self: KeyValue, allocator: Allocator) void {
        if (self.key.len > 0) allocator.free(self.key);
        if (self.value.len > 0) allocator.free(self.value);
    }

    pub fn clone(self: KeyValue, allocator: Allocator) !KeyValue {
        const k = try dupStr(allocator, self.key);
        errdefer freeStr(allocator, k);
        const v = try dupStr(allocator, self.value);
        return .{ .key = k, .value = v, .origin = self.origin };
    }
};

pub fn dupStr(allocator: Allocator, s: []const u8) ![]const u8 {
    if (s.len == 0) return "";
    return try allocator.dupe(u8, s);
}

pub fn freeStr(allocator: Allocator, s: []const u8) void {
    if (s.len > 0) allocator.free(s);
}

pub fn freeStrList(allocator: Allocator, list: []const []const u8) void {
    for (list) |item| freeStr(allocator, item);
    if (list.len > 0) allocator.free(list);
}

pub fn cloneStrList(allocator: Allocator, list: []const []const u8) ![]const []const u8 {
    if (list.len == 0) return &.{};
    const out = try allocator.alloc([]const u8, list.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |item| freeStr(allocator, item);
        allocator.free(out);
    }
    for (list, 0..) |item, idx| {
        out[idx] = try dupStr(allocator, item);
        filled = idx + 1;
    }
    return out;
}

pub fn freeKvList(allocator: Allocator, list: []const KeyValue) void {
    for (list) |kv| kv.deinit(allocator);
    if (list.len > 0) allocator.free(list);
}

pub fn cloneKvList(allocator: Allocator, list: []const KeyValue) ![]const KeyValue {
    if (list.len == 0) return &.{};
    const out = try allocator.alloc(KeyValue, list.len);
    var filled: usize = 0;
    errdefer {
        for (out[0..filled]) |kv| kv.deinit(allocator);
        allocator.free(out);
    }
    for (list, 0..) |kv, idx| {
        out[idx] = try kv.clone(allocator);
        filled = idx + 1;
    }
    return out;
}

/// Complete, owned hardware capability profile.
///
/// Every non-empty string and non-empty slice field is heap-allocated using the allocator
/// passed to the constructor/mutators and released cleanly by `deinit(allocator)`.
pub const DeviceProfile = struct {
    schema_version: u32 = CURRENT_SCHEMA_VERSION,
    provenance: Provenance = .{},
    narrowed_by: NarrowedBy = .{},
    /// True when constructed from a standalone declared YAML/catalog profile rather than a live probe.
    standalone: bool = false,
    source: Origin = .declared,
    runtime_abi: []const u8 = "",
    name: []const u8 = "",
    device_id: []const u8 = "",
    chip: []const u8 = "",
    vendor: Vendor = .unknown,
    arch: Arch = .unknown,
    os: Os = .unknown,
    gpu_family: []const u8 = "",
    endpoints_origins: std.ArrayListUnmanaged(Origin) = .empty,
    endpoints: []const []const u8 = &.{},
    gpu_cores: u32 = 0,
    cpu_cores: u32 = 0,
    vram_gb: u32 = 0,
    /// Host OS runtime page size in bytes (power of 2 in `[4096, 65536]`; 0 = unknown / `.missing`).
    page_size: u64 = 0,
    /// Total addressable device memory in bytes (0 = unknown / `.missing`).
    total_memory_bytes: u64 = 0,
    /// Maximum single allocation / buffer size in bytes (0 = unknown / `.missing`).
    max_buffer_bytes: u64 = 0,
    /// Recommended working set in bytes (0 = unknown / `.missing`).
    recommended_working_set_bytes: u64 = 0,
    unified_memory: bool = false,
    memory_bandwidth_gbs: u32 = 0,
    shared_mem_kb: u32 = 0,
    /// Optional static chip SLC exclusive budget (bytes; 0 = unset / `.missing`).
    /// Schema v1 optional field (#483: uncited SKUs remain 0; `QsDeviceSummary` untouched).
    slc_exclusive_bytes: u64 = 0,
    max_threads_per_group: u32 = 0,
    driver_version: []const u8 = "",
    os_version: []const u8 = "",
    features_origins: std.ArrayListUnmanaged(Origin) = .empty,
    features: []const []const u8 = &.{},
    tags_origins: std.ArrayListUnmanaged(Origin) = .empty,
    tags: []const []const u8 = &.{},
    overrides: []const KeyValue = &.{},

    pub fn deinit(self: *DeviceProfile, allocator: Allocator) void {
        freeStr(allocator, self.runtime_abi);
        freeStr(allocator, self.name);
        freeStr(allocator, self.device_id);
        freeStr(allocator, self.chip);
        freeStr(allocator, self.gpu_family);
        self.endpoints_origins.deinit(allocator);
        freeStrList(allocator, self.endpoints);
        freeStr(allocator, self.driver_version);
        freeStr(allocator, self.os_version);
        self.features_origins.deinit(allocator);
        freeStrList(allocator, self.features);
        self.tags_origins.deinit(allocator);
        freeStrList(allocator, self.tags);
        freeKvList(allocator, self.overrides);
        self.* = .{};
    }

    pub fn clone(self: *const DeviceProfile, allocator: Allocator) !DeviceProfile {
        var copy: DeviceProfile = .{
            .schema_version = self.schema_version,
            .provenance = self.provenance,
            .narrowed_by = self.narrowed_by,
            .standalone = self.standalone,
            .source = self.source,
            .vendor = self.vendor,
            .arch = self.arch,
            .os = self.os,
            .gpu_cores = self.gpu_cores,
            .cpu_cores = self.cpu_cores,
            .vram_gb = self.vram_gb,
            .page_size = self.page_size,
            .total_memory_bytes = self.total_memory_bytes,
            .max_buffer_bytes = self.max_buffer_bytes,
            .recommended_working_set_bytes = self.recommended_working_set_bytes,
            .unified_memory = self.unified_memory,
            .memory_bandwidth_gbs = self.memory_bandwidth_gbs,
            .shared_mem_kb = self.shared_mem_kb,
            .slc_exclusive_bytes = self.slc_exclusive_bytes,
            .max_threads_per_group = self.max_threads_per_group,
        };
        errdefer copy.deinit(allocator);

        copy.runtime_abi = try dupStr(allocator, self.runtime_abi);
        copy.name = try dupStr(allocator, self.name);
        copy.device_id = try dupStr(allocator, self.device_id);
        copy.chip = try dupStr(allocator, self.chip);
        copy.gpu_family = try dupStr(allocator, self.gpu_family);
        try copy.endpoints_origins.appendSlice(allocator, self.endpoints_origins.items);
        copy.endpoints = try cloneStrList(allocator, self.endpoints);
        copy.driver_version = try dupStr(allocator, self.driver_version);
        copy.os_version = try dupStr(allocator, self.os_version);
        try copy.features_origins.appendSlice(allocator, self.features_origins.items);
        copy.features = try cloneStrList(allocator, self.features);
        try copy.tags_origins.appendSlice(allocator, self.tags_origins.items);
        copy.tags = try cloneStrList(allocator, self.tags);
        copy.overrides = try cloneKvList(allocator, self.overrides);
        return copy;
    }

    pub fn hasEndpoint(self: *const DeviceProfile, endpoint: []const u8) bool {
        if (endpoint.len == 0) return false;
        for (self.endpoints) |ep| {
            if (std.ascii.eqlIgnoreCase(ep, endpoint)) return true;
        }
        return false;
    }

    pub fn hasFeature(self: *const DeviceProfile, feature: []const u8) bool {
        if (feature.len == 0) return false;
        for (self.features) |feat| {
            if (std.ascii.eqlIgnoreCase(feat, feature)) return true;
        }
        return false;
    }

    /// Returns the recorded `Origin` for `feature`, or `null` if the feature is absent.
    pub fn featureOrigin(self: *const DeviceProfile, feature: []const u8) ?Origin {
        if (feature.len == 0) return null;
        for (self.features, 0..) |feat, idx| {
            if (!std.ascii.eqlIgnoreCase(feat, feature)) continue;
            if (idx >= self.features_origins.items.len) return null;
            return self.features_origins.items[idx];
        }
        return null;
    }

    pub fn hasTag(self: *const DeviceProfile, tag: []const u8) bool {
        if (tag.len == 0) return false;
        for (self.tags) |t| {
            if (std.ascii.eqlIgnoreCase(t, tag)) return true;
        }
        return false;
    }

    pub fn getOverride(self: *const DeviceProfile, key: []const u8) ?[]const u8 {
        for (self.overrides) |kv| {
            if (std.mem.eql(u8, kv.key, key)) return kv.value;
        }
        return null;
    }

    /// Returns the stored value for scalar field `f`.
    pub fn getField(self: *const DeviceProfile, comptime f: ScalarField) ScalarFieldType(f) {
        return @field(self, @tagName(f));
    }

    /// Returns the provenance origin for scalar field `f`.
    pub fn getOrigin(self: *const DeviceProfile, comptime f: ScalarField) Origin {
        return @field(self.provenance, @tagName(f));
    }

    /// Returns true iff scalar field `f` is present (`provenance.<f> != .missing`).
    pub fn present(self: *const DeviceProfile, comptime f: ScalarField) bool {
        return self.getOrigin(f) != .missing;
    }

    /// Single product writer for every scalar field in `Provenance`.
    /// Duplicates strings and frees the previous value. An unset value (or `.missing` origin)
    /// stores the canonical unset value and sets provenance to `.missing`; any other value
    /// stores `value` and sets provenance to `origin`.
    pub fn setField(
        self: *DeviceProfile,
        allocator: Allocator,
        comptime f: ScalarField,
        value: ScalarFieldType(f),
        origin: Origin,
    ) Allocator.Error!void {
        const fname = @tagName(f);
        const T = ScalarFieldType(f);
        const slot = &@field(self, fname);
        const prov_slot = &@field(self.provenance, fname);
        if (origin == .missing or isUnset(f, value)) {
            if (T == []const u8) {
                freeStr(allocator, slot.*);
            }
            slot.* = canonicalUnset(f);
            prov_slot.* = .missing;
            return;
        }
        if (T == []const u8) {
            const dup = try dupStr(allocator, value);
            freeStr(allocator, slot.*);
            slot.* = dup;
        } else {
            slot.* = value;
        }
        prov_slot.* = origin;
    }

    /// Enforces Invariant 1 in both directions for every field in `Provenance`, in all build modes:
    /// - A present field (`provenance.<f> != .missing`) never holds an unset value.
    /// - A missing field (`provenance.<f> == .missing`) always holds its canonical unset value
    ///   (`""`, `0`, `.unknown`, or `false` for `unified_memory`).
    pub fn checkPresence(self: *const DeviceProfile) error{InconsistentProfile}!void {
        inline for (std.enums.values(ScalarField)) |f| {
            const fname = @tagName(f);
            const prov = self.getOrigin(f);
            const val = self.getField(f);
            const T = ScalarFieldType(f);
            if (T == bool) {
                if (prov == .missing and val != false) {
                    std.debug.print("quickdevice: inconsistent profile field '{s}': missing provenance with non-default value\n", .{fname});
                    return error.InconsistentProfile;
                }
            } else {
                const unset = isUnset(f, val);
                if (prov != .missing and unset) {
                    std.debug.print("quickdevice: inconsistent profile field '{s}': provenance '{s}' with unset value\n", .{ fname, @tagName(prov) });
                    return error.InconsistentProfile;
                }
                if (prov == .missing and !unset) {
                    std.debug.print("quickdevice: inconsistent profile field '{s}': missing provenance with non-unset value\n", .{fname});
                    return error.InconsistentProfile;
                }
                if (T == []const u8 and prov == .missing and val.len != 0) {
                    std.debug.print("quickdevice: inconsistent profile field '{s}': missing provenance with non-canonical string value\n", .{fname});
                    return error.InconsistentProfile;
                }
            }
        }
        if (self.present(.page_size) and !isValidPageSize(self.page_size)) {
            std.debug.print("quickdevice: inconsistent profile field 'page_size': invalid page size {d}\n", .{self.page_size});
            return error.InconsistentProfile;
        }
        if (self.narrowed_by.max_buffer_bytes != .missing and !self.present(.max_buffer_bytes)) {
            std.debug.print("quickdevice: inconsistent profile field 'narrowed_by.max_buffer_bytes': narrowed without present value\n", .{});
            return error.InconsistentProfile;
        }
        if (self.narrowed_by.recommended_working_set_bytes != .missing and !self.present(.recommended_working_set_bytes)) {
            std.debug.print("quickdevice: inconsistent profile field 'narrowed_by.recommended_working_set_bytes': narrowed without present value\n", .{});
            return error.InconsistentProfile;
        }
    }

    pub fn addEndpoint(self: *DeviceProfile, allocator: Allocator, endpoint: []const u8) !void {
        try self.addEndpointWithOrigin(allocator, endpoint, self.source);
    }

    pub fn addEndpointWithOrigin(self: *DeviceProfile, allocator: Allocator, endpoint: []const u8, origin: Origin) !void {
        const trimmed = std.mem.trim(u8, endpoint, " \t\r\n");
        if (trimmed.len == 0 or self.hasEndpoint(trimmed)) return;
        try self.endpoints_origins.ensureTotalCapacity(allocator, self.endpoints.len + 1);
        while (self.endpoints_origins.items.len < self.endpoints.len) self.endpoints_origins.appendAssumeCapacity(.missing);
        self.endpoints = try appendStrItem(allocator, self.endpoints, trimmed);
        self.endpoints_origins.appendAssumeCapacity(origin);
    }

    pub fn addFeature(self: *DeviceProfile, allocator: Allocator, feature: []const u8) !void {
        try self.addFeatureWithOrigin(allocator, feature, self.source);
    }

    pub fn addFeatureWithOrigin(self: *DeviceProfile, allocator: Allocator, feature: []const u8, origin: Origin) !void {
        const trimmed = std.mem.trim(u8, feature, " \t\r\n");
        if (trimmed.len == 0 or self.hasFeature(trimmed)) return;
        try self.features_origins.ensureTotalCapacity(allocator, self.features.len + 1);
        while (self.features_origins.items.len < self.features.len) self.features_origins.appendAssumeCapacity(.missing);
        self.features = try appendStrItem(allocator, self.features, trimmed);
        self.features_origins.appendAssumeCapacity(origin);
    }

    /// True iff `feature` is present with a live probe / capability-derived origin (`.host`, `.metal`, `.derived`).
    pub fn hasProbedFeature(self: *const DeviceProfile, feature: []const u8) bool {
        const orig = self.featureOrigin(feature) orelse return false;
        return orig.isProbed();
    }

    pub fn addTag(self: *DeviceProfile, allocator: Allocator, tag: []const u8) !void {
        const trimmed = std.mem.trim(u8, tag, " \t\r\n");
        if (trimmed.len == 0 or self.hasTag(trimmed)) return;
        try self.tags_origins.ensureTotalCapacity(allocator, self.tags.len + 1);
        while (self.tags_origins.items.len < self.tags.len) self.tags_origins.appendAssumeCapacity(.missing);
        self.tags = try appendStrItem(allocator, self.tags, trimmed);
        self.tags_origins.appendAssumeCapacity(self.source);
    }

    /// Removes `endpoint` (case-insensitive) from the endpoint list and its origin entry.
    pub fn removeEndpoint(self: *DeviceProfile, allocator: Allocator, endpoint: []const u8) !void {
        if (!self.hasEndpoint(endpoint)) return;
        try removeListItem(allocator, &self.endpoints, &self.endpoints_origins, endpoint);
    }

    /// Removes `feature` (case-insensitive) from the feature list and its origin entry.
    pub fn removeFeature(self: *DeviceProfile, allocator: Allocator, feature: []const u8) !void {
        if (!self.hasFeature(feature)) return;
        try removeListItem(allocator, &self.features, &self.features_origins, feature);
    }

    /// Removes `tag` (case-insensitive) from the tag list and its origin entry.
    pub fn removeTag(self: *DeviceProfile, allocator: Allocator, tag: []const u8) !void {
        if (!self.hasTag(tag)) return;
        try removeListItem(allocator, &self.tags, &self.tags_origins, tag);
    }

    pub fn replaceEndpoints(self: *DeviceProfile, allocator: Allocator, items: []const []const u8) !void {
        const cloned = try cloneStrList(allocator, items);
        freeStrList(allocator, self.endpoints);
        self.endpoints = cloned;
        self.endpoints_origins.clearRetainingCapacity();
        try self.endpoints_origins.ensureTotalCapacity(allocator, items.len);
        for (items) |_| self.endpoints_origins.appendAssumeCapacity(self.source);
    }

    pub fn replaceFeatures(self: *DeviceProfile, allocator: Allocator, items: []const []const u8) !void {
        const cloned = try cloneStrList(allocator, items);
        freeStrList(allocator, self.features);
        self.features = cloned;
        self.features_origins.clearRetainingCapacity();
        try self.features_origins.ensureTotalCapacity(allocator, items.len);
        for (items) |_| self.features_origins.appendAssumeCapacity(self.source);
    }

    pub fn replaceTags(self: *DeviceProfile, allocator: Allocator, items: []const []const u8) !void {
        const cloned = try cloneStrList(allocator, items);
        freeStrList(allocator, self.tags);
        self.tags = cloned;
        self.tags_origins.clearRetainingCapacity();
        try self.tags_origins.ensureTotalCapacity(allocator, items.len);
        for (items) |_| self.tags_origins.appendAssumeCapacity(self.source);
    }

    pub fn setOverride(self: *DeviceProfile, allocator: Allocator, key: []const u8, value: []const u8) !void {
        const trimmed_key = std.mem.trim(u8, key, " \t\r\n");
        if (trimmed_key.len == 0) return;

        // Update existing key in-place by rebuilding slice with updated value.
        for (self.overrides, 0..) |kv, idx| {
            if (std.mem.eql(u8, kv.key, trimmed_key)) {
                const new_val = try dupStr(allocator, value);
                errdefer freeStr(allocator, new_val);
                const new_slice = try allocator.alloc(KeyValue, self.overrides.len);
                @memcpy(new_slice, self.overrides);
                freeStr(allocator, kv.value);
                new_slice[idx].value = new_val;
                new_slice[idx].origin = self.source;
                allocator.free(self.overrides);
                self.overrides = new_slice;
                return;
            }
        }

        const k_dup = try dupStr(allocator, trimmed_key);
        errdefer freeStr(allocator, k_dup);
        const v_dup = try dupStr(allocator, value);
        errdefer freeStr(allocator, v_dup);

        const new_slice = try allocator.alloc(KeyValue, self.overrides.len + 1);
        if (self.overrides.len > 0) {
            @memcpy(new_slice[0..self.overrides.len], self.overrides);
            allocator.free(self.overrides);
        }
        new_slice[self.overrides.len] = .{ .key = k_dup, .value = v_dup, .origin = self.source };
        self.overrides = new_slice;
    }

    /// Ensures `name` and `device_id` stay consistent when only one is populated.
    pub fn normalizeIdentity(self: *DeviceProfile, allocator: Allocator) !void {
        if (!self.present(.name) and self.present(.device_id)) {
            try self.setField(allocator, .name, self.device_id, .derived);
        } else if (!self.present(.device_id) and self.present(.name)) {
            const slug = try slugifyAlloc(allocator, self.name);
            defer allocator.free(slug);
            try self.setField(allocator, .device_id, slug, .derived);
        } else if (!self.present(.device_id) and self.present(.chip)) {
            const slug = try slugifyAlloc(allocator, self.chip);
            defer allocator.free(slug);
            try self.setField(allocator, .device_id, slug, .derived);
            if (!self.present(.name) and self.present(.device_id)) {
                try self.setField(allocator, .name, self.device_id, .derived);
            }
        }
    }
};

comptime {
    const non_scalar_fields = [_][]const u8{
        "schema_version",
        "provenance",
        "narrowed_by",
        "standalone",
        "source",
        "endpoints_origins",
        "endpoints",
        "features_origins",
        "features",
        "tags_origins",
        "tags",
        "overrides",
    };
    for (@typeInfo(DeviceProfile).@"struct".field_names) |fname| {
        var is_non_scalar = false;
        for (non_scalar_fields) |ns| {
            if (std.mem.eql(u8, fname, ns)) {
                is_non_scalar = true;
                break;
            }
        }
        if (!is_non_scalar and !@hasField(Provenance, fname)) {
            @compileError("DeviceProfile scalar field '" ++ fname ++ "' must have a matching field in Provenance");
        }
    }
    for (@typeInfo(Provenance).@"struct".field_names) |fname| {
        if (!@hasField(DeviceProfile, fname)) {
            @compileError("Provenance field '" ++ fname ++ "' has no matching field in DeviceProfile");
        }
    }
}

fn removeListItem(
    allocator: Allocator,
    list: *[]const []const u8,
    origins: *std.ArrayListUnmanaged(Origin),
    needle: []const u8,
) !void {
    var found: ?usize = null;
    for (list.*, 0..) |item, idx| {
        if (std.ascii.eqlIgnoreCase(item, needle)) {
            found = idx;
            break;
        }
    }
    const idx = found orelse return;
    const next = try allocator.alloc([]const u8, list.*.len - 1);
    @memcpy(next[0..idx], list.*[0..idx]);
    @memcpy(next[idx..], list.*[idx + 1 ..]);
    freeStr(allocator, list.*[idx]);
    allocator.free(list.*);
    list.* = next;
    if (idx < origins.items.len) _ = origins.orderedRemove(idx);
}

fn appendStrItem(
    allocator: Allocator,
    existing: []const []const u8,
    item: []const u8,
) ![]const []const u8 {
    const dup = try dupStr(allocator, item);
    errdefer freeStr(allocator, dup);
    const new_slice = try allocator.alloc([]const u8, existing.len + 1);
    if (existing.len > 0) {
        @memcpy(new_slice[0..existing.len], existing);
        allocator.free(existing);
    }
    new_slice[existing.len] = dup;
    return new_slice;
}

/// Converts a human chip/device string (e.g. "Apple M5 Ultra") to a canonical lowercase slug ("apple-m5-ultra").
pub fn slugifyAlloc(allocator: Allocator, input: []const u8) ![]u8 {
    var out: std.ArrayListUnmanaged(u8) = .empty;
    errdefer out.deinit(allocator);
    var last_dash = true;
    for (input) |ch| {
        if (std.ascii.isAlphanumeric(ch)) {
            try out.append(allocator, std.ascii.toLower(ch));
            last_dash = false;
        } else if (!last_dash) {
            try out.append(allocator, '-');
            last_dash = true;
        }
    }
    while (out.items.len > 0 and out.items[out.items.len - 1] == '-') {
        _ = out.pop();
    }
    if (out.items.len == 0) {
        try out.appendSlice(allocator, "unknown-device");
    }
    return out.toOwnedSlice(allocator);
}
