// SPDX-License-Identifier: Apache-2.0
//! Single-owner AMDGPU HSACO (`llvm-readobj --elf-output-style=JSON`) validator and
//! `asm_contracts.tsv` parser for RDNA assembly kernel groups (#207, #443).
//!
//! Design invariants (#443):
//!   - One ELF reader: pinned `llvm-readobj` (19.1.1 in CI) is the sole ELF reader; this
//!     module performs zero ELF header/section/symbol table walking on raw binaries and zero
//!     filesystem or subprocess calls.
//!   - Callers feed `llvm-readobj --elf-output-style=JSON ... -` via stdin (no temp files).
//!   - Tests run against recorded output of the exact pinned `llvm-readobj` 19.1.1 on real
//!     compiled fixtures (no hand-written JSON), plus field-by-field mutations.

const std = @import("std");

pub const MAX_EXTRA_ENTRIES: usize = 64;
pub const KERNEL_DESCRIPTOR_BYTES: usize = 64;
pub const MAX_VGPR_COUNT: u32 = 512;

pub const HsacoError = error{
    EmptyInput,
    MalformedJson,
    InvalidFormat,
    InvalidArchitecture,
    InvalidAbi,
    UnsupportedCodeObjectVersion,
    NotRelocatableObject,
    NotSharedObject,
    ChipMismatch,
    MissingEntrySymbol,
    DuplicateEntrySymbol,
    InvalidEntrySymbol,
    MissingDescriptorSymbol,
    DuplicateDescriptorSymbol,
    InvalidDescriptorSymbol,
    MissingExtraEntrySymbol,
    MissingRodataSection,
    DescriptorOutOfBounds,
    EntryOffsetMismatch,
    LdsSizeMismatch,
    ScratchSizeMismatch,
    KernargSizeMismatch,
    VgprCountMismatch,
    WaveSizeMismatch,
    KernargAbiMismatch,
    FpModeMismatch,
    NonPreciseFpMode,
    MetadataMismatch,
    MalformedFpModeSpec,
    MalformedContract,
    ContractNotFound,
    UnknownChip,
    UnsupportedWaveSize,
    DuplicateContractPath,
    TooManyExtraEntries,
    OutOfMemory,
};

/// Declared AMDGPU hardware FP mode bits encoded in `amdhsa_kernel_descriptor_t.compute_pgm_rsrc1`.
/// All 6 bits are checked bit-for-bit against the compiled `.kd` on every `.s` kernel.
/// When `backends.tsv` declares `precise`, `isPreciseCompatible()` additionally enforces IEEE RNE
/// rounding (`r32=0, r16=0`) and full denormal preservation (`d32=3, d16=3`, no FTZ/DAZ) on both
/// the contract and the binary `.kd`; `ieee_mode` and `dx10_clamp` remain exact per-kernel contract
/// checks (Clang C++ emits `ieee=1,dx10=1`, whereas hand-written GFX11 kernels with explicit NaN
/// handling may set `ieee=0,dx10=0`).
pub const FpModeContract = struct {
    round_mode_32: u2,
    round_mode_16_64: u2,
    denorm_mode_32: u2,
    denorm_mode_16_64: u2,
    ieee_mode: bool,
    dx10_clamp: bool,

    pub fn eql(a: FpModeContract, b: FpModeContract) bool {
        return a.round_mode_32 == b.round_mode_32 and
            a.round_mode_16_64 == b.round_mode_16_64 and
            a.denorm_mode_32 == b.denorm_mode_32 and
            a.denorm_mode_16_64 == b.denorm_mode_16_64 and
            a.ieee_mode == b.ieee_mode and
            a.dx10_clamp == b.dx10_clamp;
    }

    /// Strict `precise` math-mode policy for AMDGPU assembly kernels:
    /// requires IEEE round-to-nearest-even (`0`) and full denormal preservation (`3`, no FTZ/DAZ)
    /// for both 32-bit and 16/64-bit floats.
    pub fn isPreciseCompatible(self: FpModeContract) bool {
        return self.round_mode_32 == 0 and
            self.round_mode_16_64 == 0 and
            self.denorm_mode_32 == 3 and
            self.denorm_mode_16_64 == 3;
    }

    pub fn formatSpec(self: FpModeContract, buf: *[64]u8) []const u8 {
        return std.fmt.bufPrint(
            buf,
            "r32={d},r16={d},d32={d},d16={d},ieee={d},dx10={d}",
            .{
                self.round_mode_32,
                self.round_mode_16_64,
                self.denorm_mode_32,
                self.denorm_mode_16_64,
                @intFromBool(self.ieee_mode),
                @intFromBool(self.dx10_clamp),
            },
        ) catch unreachable;
    }
};

/// Declared binary contract for one native AMDGPU `.s` kernel.
/// Every field here is verified directly against the compiled HSACO `.kd` descriptor;
/// hardware-reserved fields not encoded in GFX11 `.kd` (such as SGPR count or launch block_x)
/// are intentionally omitted.
pub const AsmKernelContract = struct {
    rel_path: []const u8,
    chip: []const u8,
    entry: []const u8,
    lds_bytes: u32,
    kernarg_bytes: u32,
    vgpr_count: u32,
    wave_size: u32,
    fp_mode: FpModeContract,
};

/// Parsed 64-byte `amdhsa_kernel_descriptor_t` fields decoded from `llvm-readobj` JSON `.rodata`.
pub const DecodedKernelDescriptor = struct {
    group_segment_fixed_size: u32,
    private_segment_fixed_size: u32,
    kernarg_size: u32,
    kernel_code_entry_byte_offset: i64,
    vgpr_granule: u6,
    sgpr_granule: u4,
    vgpr_count_hw: u32,
    fp_mode: FpModeContract,
    user_sgpr_count: u5,
    enable_sgpr_workgroup_id_x: bool,
    enable_sgpr_kernarg_segment_ptr: bool,
    enable_wavefront_size32: bool,
};

pub const RelocatableReport = struct {
    chip_flag: []const u8,
    abi_version: u64,
};

pub const HsacoReport = struct {
    chip_flag: []const u8,
    abi_version: u64,
    entry: []const u8,
    fn_size_bytes: u64,
    kd: DecodedKernelDescriptor,
    extra_entries_verified: usize,
    metadata_note_count: usize,
    metadata_matched_entry: bool,
};

/// Map a supported AMDGPU chip name to its exact ELF `e_flags` mach name from `llvm-readobj`.
/// Only `gfx1151` is admitted in this PR (verified with recorded fixtures and GFX11 `.kd` bit layout);
/// additional chips (e.g. `gfx1201`) are added alongside their first kernel, fixture, and ISA decode.
pub fn expectedMachFlagForChip(chip: []const u8) HsacoError![]const u8 {
    if (std.mem.eql(u8, chip, "gfx1151")) return "EF_AMDGPU_MACH_AMDGCN_GFX1151";
    return HsacoError.UnknownChip;
}

/// Hardware VGPR allocation granularity (in VGPRs per `granulated_workitem_vgpr_count` step).
/// On GFX11 (`gfx1151`): Wave32 allocates in blocks of 8 VGPRs; Wave64 allocates in blocks of 4 VGPRs.
pub fn vgprGranuleStep(chip: []const u8, wave_size: u32) HsacoError!u32 {
    if (!std.mem.eql(u8, chip, "gfx1151")) return HsacoError.UnknownChip;
    if (wave_size != 32 and wave_size != 64) return HsacoError.UnsupportedWaveSize;
    return if (wave_size == 32) 8 else 4;
}

/// Parse `r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0` strictly (all 6 keys required once, no extras).
pub fn parseFpModeSpec(spec: []const u8) HsacoError!FpModeContract {
    if (spec.len == 0) return HsacoError.MalformedFpModeSpec;
    var r32: ?u2 = null;
    var r16: ?u2 = null;
    var d32: ?u2 = null;
    var d16: ?u2 = null;
    var ieee: ?bool = null;
    var dx10: ?bool = null;

    var it = std.mem.splitScalar(u8, spec, ',');
    while (it.next()) |pair| {
        const eq = std.mem.indexOfScalar(u8, pair, '=') orelse return HsacoError.MalformedFpModeSpec;
        const k = pair[0..eq];
        const v = pair[eq + 1 ..];
        if (std.mem.eql(u8, k, "r32")) {
            if (r32 != null) return HsacoError.MalformedFpModeSpec;
            r32 = std.fmt.parseInt(u2, v, 10) catch return HsacoError.MalformedFpModeSpec;
        } else if (std.mem.eql(u8, k, "r16")) {
            if (r16 != null) return HsacoError.MalformedFpModeSpec;
            r16 = std.fmt.parseInt(u2, v, 10) catch return HsacoError.MalformedFpModeSpec;
        } else if (std.mem.eql(u8, k, "d32")) {
            if (d32 != null) return HsacoError.MalformedFpModeSpec;
            d32 = std.fmt.parseInt(u2, v, 10) catch return HsacoError.MalformedFpModeSpec;
        } else if (std.mem.eql(u8, k, "d16")) {
            if (d16 != null) return HsacoError.MalformedFpModeSpec;
            d16 = std.fmt.parseInt(u2, v, 10) catch return HsacoError.MalformedFpModeSpec;
        } else if (std.mem.eql(u8, k, "ieee")) {
            if (ieee != null) return HsacoError.MalformedFpModeSpec;
            const b = std.fmt.parseInt(u1, v, 10) catch return HsacoError.MalformedFpModeSpec;
            ieee = b != 0;
        } else if (std.mem.eql(u8, k, "dx10")) {
            if (dx10 != null) return HsacoError.MalformedFpModeSpec;
            const b = std.fmt.parseInt(u1, v, 10) catch return HsacoError.MalformedFpModeSpec;
            dx10 = b != 0;
        } else {
            return HsacoError.MalformedFpModeSpec;
        }
    }

    return .{
        .round_mode_32 = r32 orelse return HsacoError.MalformedFpModeSpec,
        .round_mode_16_64 = r16 orelse return HsacoError.MalformedFpModeSpec,
        .denorm_mode_32 = d32 orelse return HsacoError.MalformedFpModeSpec,
        .denorm_mode_16_64 = d16 orelse return HsacoError.MalformedFpModeSpec,
        .ieee_mode = ieee orelse return HsacoError.MalformedFpModeSpec,
        .dx10_clamp = dx10 orelse return HsacoError.MalformedFpModeSpec,
    };
}

/// Validate that `rel_path` matches `kernels/<chip>/<name>.s` with safe filename characters
/// (no traversal `..`, no leading `.` or `-`) and that the directory `<chip>` matches `chip`.
fn isValidContractRelPathForChip(rel_path: []const u8, chip: []const u8) bool {
    const prefix = "kernels/";
    if (!std.mem.startsWith(u8, rel_path, prefix)) return false;
    if (!std.mem.endsWith(u8, rel_path, ".s")) return false;
    const after_kernels = rel_path[prefix.len..];
    const slash = std.mem.indexOfScalar(u8, after_kernels, '/') orelse return false;
    const dir_chip = after_kernels[0..slash];
    const file = after_kernels[slash + 1 ..];
    if (!std.mem.eql(u8, dir_chip, chip)) return false;
    if (file.len <= ".s".len or file[0] == '.' or file[0] == '-' or std.mem.indexOfScalar(u8, file, '/') != null) return false;
    if (std.mem.indexOf(u8, file, "..") != null) return false;
    for (file) |ch| {
        const ok = std.ascii.isAlphanumeric(ch) or ch == '_' or ch == '-' or ch == '.';
        if (!ok) return false;
    }
    return true;
}

fn isValidKernelEntryName(name: []const u8) bool {
    if (name.len == 0) return false;
    if (!(std.ascii.isAlphabetic(name[0]) or name[0] == '_')) return false;
    for (name[1..]) |ch| {
        if (!(std.ascii.isAlphanumeric(ch) or ch == '_')) return false;
    }
    return true;
}

/// Parse one non-comment data row from `asm_contracts.tsv`.
pub fn parseAsmContractRow(trimmed_line: []const u8) HsacoError!AsmKernelContract {
    var cols = std.mem.splitScalar(u8, trimmed_line, '\t');
    const rel_path = cols.next() orelse return HsacoError.MalformedContract;
    const chip = cols.next() orelse return HsacoError.MalformedContract;
    const entry = cols.next() orelse return HsacoError.MalformedContract;
    const lds_s = cols.next() orelse return HsacoError.MalformedContract;
    const ka_s = cols.next() orelse return HsacoError.MalformedContract;
    const vgpr_s = cols.next() orelse return HsacoError.MalformedContract;
    const wave_s = cols.next() orelse return HsacoError.MalformedContract;
    const fp_s = cols.next() orelse return HsacoError.MalformedContract;
    if (cols.next() != null) return HsacoError.MalformedContract;
    if (rel_path.len == 0 or !isValidKernelEntryName(entry)) return HsacoError.MalformedContract;

    _ = try expectedMachFlagForChip(chip);
    if (!isValidContractRelPathForChip(rel_path, chip)) return HsacoError.MalformedContract;
    const lds_bytes = std.fmt.parseInt(u32, lds_s, 10) catch return HsacoError.MalformedContract;
    const kernarg_bytes = std.fmt.parseInt(u32, ka_s, 10) catch return HsacoError.MalformedContract;
    const vgpr_count = std.fmt.parseInt(u32, vgpr_s, 10) catch return HsacoError.MalformedContract;
    const wave_size = std.fmt.parseInt(u32, wave_s, 10) catch return HsacoError.MalformedContract;
    if (wave_size != 32 and wave_size != 64) return HsacoError.UnsupportedWaveSize;
    if (vgpr_count == 0 or vgpr_count > MAX_VGPR_COUNT) return HsacoError.MalformedContract;
    const fp_mode = try parseFpModeSpec(fp_s);

    return .{
        .rel_path = rel_path,
        .chip = chip,
        .entry = entry,
        .lds_bytes = lds_bytes,
        .kernarg_bytes = kernarg_bytes,
        .vgpr_count = vgpr_count,
        .wave_size = wave_size,
        .fp_mode = fp_mode,
    };
}

pub const ASM_CONTRACTS_HEADER = "rel_path\tchip\tentry\tlds_bytes\tkernarg_bytes\tvgpr_count\twave_size\tfp_mode";

/// Parse all contracts in an `asm_contracts.tsv` file, failing closed on bad header or duplicate paths.
pub fn parseAsmContractsAlloc(allocator: std.mem.Allocator, tsv_bytes: []const u8) HsacoError![]AsmKernelContract {
    var out: std.ArrayList(AsmKernelContract) = .empty;
    errdefer out.deinit(allocator);

    var lines = std.mem.splitScalar(u8, tsv_bytes, '\n');
    var saw_header = false;
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (!saw_header) {
            if (!std.mem.eql(u8, line, ASM_CONTRACTS_HEADER)) return HsacoError.MalformedContract;
            saw_header = true;
            continue;
        }
        const row = try parseAsmContractRow(line);
        for (out.items) |prev| {
            if (std.mem.eql(u8, prev.rel_path, row.rel_path)) return HsacoError.DuplicateContractPath;
        }
        try out.append(allocator, row);
    }
    if (!saw_header or out.items.len == 0) return HsacoError.MalformedContract;
    return out.toOwnedSlice(allocator);
}

/// Validate an entire `asm_contracts.tsv` and look up the single contract for `target_rel_path`.
pub fn lookupAsmContract(
    allocator: std.mem.Allocator,
    tsv_bytes: []const u8,
    target_rel_path: []const u8,
) HsacoError!AsmKernelContract {
    const rows = try parseAsmContractsAlloc(allocator, tsv_bytes);
    defer allocator.free(rows);
    for (rows) |row| {
        if (std.mem.eql(u8, row.rel_path, target_rel_path)) return row;
    }
    return HsacoError.ContractNotFound;
}

/// Comptime single-owner lookup into an embedded `asm_contracts.tsv`, sharing `ASM_CONTRACTS_HEADER`
/// and `parseAsmContractRow` with runtime callers so Zig modules derive their contract directly from
/// `asm_contracts.tsv` without repeating any field literals.
pub fn lookupAsmContractComptime(
    comptime tsv_bytes: []const u8,
    comptime target_rel_path: []const u8,
) AsmKernelContract {
    @setEvalBranchQuota(100_000);
    comptime {
        var seen: [256][]const u8 = undefined;
        var seen_count: usize = 0;
        var found: ?AsmKernelContract = null;
        var saw_header = false;
        var lines = std.mem.splitScalar(u8, tsv_bytes, '\n');
        while (lines.next()) |raw_line| {
            const line = std.mem.trim(u8, raw_line, " \t\r");
            if (line.len == 0 or line[0] == '#') continue;
            if (!saw_header) {
                if (!std.mem.eql(u8, line, ASM_CONTRACTS_HEADER)) {
                    @compileError("asm_contracts.tsv header mismatch");
                }
                saw_header = true;
                continue;
            }
            const row = parseAsmContractRow(line) catch |err| {
                @compileError("malformed asm_contracts.tsv row: " ++ @errorName(err));
            };
            for (seen[0..seen_count]) |prev| {
                if (std.mem.eql(u8, prev, row.rel_path)) {
                    @compileError("duplicate rel_path in asm_contracts.tsv");
                }
            }
            seen[seen_count] = row.rel_path;
            seen_count += 1;
            if (std.mem.eql(u8, row.rel_path, target_rel_path)) {
                found = row;
            }
        }
        if (!saw_header or seen_count == 0) @compileError("empty or headerless asm_contracts.tsv");
        return found orelse @compileError("target rel_path not found in asm_contracts.tsv: " ++ target_rel_path);
    }
}

pub const PROVENANCE_HEADER = "local_path\tsource_repo\tcommit_sha\tsource_path\tlicense\tsha256";

pub const ProvenanceBlob = struct {
    local_path: []const u8,
    bytes: []const u8,
};

pub const ProvenancePin = struct {
    source_repo: []const u8,
    commit_sha: []const u8,
};

pub const ProvenanceError = error{
    MalformedProvenance,
    DuplicateProvenanceRow,
    UnknownProvenancePin,
    ProvenanceSha256Mismatch,
    UnprovenancedAssemblyFile,
    OrphanProvenanceRow,
};

/// Single-owner `PROVENANCE.tsv` verifier for RDNA assembly kernel groups: verifies that
/// `tsv_bytes` pins every embedded assembly blob 1-to-1 with an exact lowercase SHA-256
/// digest and an approved `(source_repo, commit_sha)` pin.
pub fn verifyProvenanceTsv(
    blobs: []const ProvenanceBlob,
    allowed_pins: []const ProvenancePin,
    tsv_bytes: []const u8,
) ProvenanceError!void {
    if (blobs.len > 256) return ProvenanceError.MalformedProvenance;
    var matched: [256]bool = @splat(false);
    var saw_header = false;
    var row_count: usize = 0;

    var lines = std.mem.splitScalar(u8, tsv_bytes, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        if (!saw_header) {
            if (!std.mem.eql(u8, line, PROVENANCE_HEADER)) return ProvenanceError.MalformedProvenance;
            saw_header = true;
            continue;
        }
        var cols = std.mem.splitScalar(u8, line, '\t');
        const local_path = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const source_repo = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const commit_sha = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const source_path = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const license = cols.next() orelse return ProvenanceError.MalformedProvenance;
        const sha_hex = cols.next() orelse return ProvenanceError.MalformedProvenance;
        if (cols.next() != null) return ProvenanceError.MalformedProvenance;
        if (local_path.len == 0 or source_repo.len == 0 or commit_sha.len != 40 or
            source_path.len == 0 or license.len == 0 or sha_hex.len != 64)
        {
            return ProvenanceError.MalformedProvenance;
        }
        for (sha_hex) |ch| {
            const is_lower_hex = (ch >= '0' and ch <= '9') or (ch >= 'a' and ch <= 'f');
            if (!is_lower_hex) return ProvenanceError.MalformedProvenance;
        }

        var pin_ok = false;
        for (allowed_pins) |pin| {
            if (std.mem.eql(u8, pin.source_repo, source_repo) and
                std.mem.eql(u8, pin.commit_sha, commit_sha))
            {
                pin_ok = true;
                break;
            }
        }
        if (!pin_ok) return ProvenanceError.UnknownProvenancePin;

        var blob_idx: ?usize = null;
        for (blobs, 0..) |b, i| {
            if (std.mem.eql(u8, b.local_path, local_path)) {
                blob_idx = i;
                break;
            }
        }
        const bi = blob_idx orelse return ProvenanceError.OrphanProvenanceRow;
        if (matched[bi]) return ProvenanceError.DuplicateProvenanceRow;

        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(blobs[bi].bytes, &digest, .{});
        const actual_hex = std.fmt.bytesToHex(digest, .lower);
        if (!std.mem.eql(u8, &actual_hex, sha_hex)) return ProvenanceError.ProvenanceSha256Mismatch;

        matched[bi] = true;
        row_count += 1;
    }

    if (!saw_header or row_count == 0) return ProvenanceError.MalformedProvenance;
    for (0..blobs.len) |i| {
        if (!matched[i]) return ProvenanceError.UnprovenancedAssemblyFile;
    }
}

/// Decode a 64-byte `amdhsa_kernel_descriptor_t` (AMDGPU HSA Code Object v3/v4/v5/v6 layout).
pub fn decodeKernelDescriptor(chip: []const u8, bytes: *const [KERNEL_DESCRIPTOR_BYTES]u8) HsacoError!DecodedKernelDescriptor {
    const group_seg = std.mem.readInt(u32, bytes[0x00..0x04], .little);
    const private_seg = std.mem.readInt(u32, bytes[0x04..0x08], .little);
    const kernarg_sz = std.mem.readInt(u32, bytes[0x08..0x0C], .little);
    const entry_off = std.mem.readInt(i64, bytes[0x10..0x18], .little);
    const rsrc1 = std.mem.readInt(u32, bytes[0x30..0x34], .little);
    const rsrc2 = std.mem.readInt(u32, bytes[0x34..0x38], .little);
    const props = std.mem.readInt(u16, bytes[0x38..0x3A], .little);

    const wave32 = ((props >> 10) & 1) != 0;
    const wave_size: u32 = if (wave32) 32 else 64;
    const vgpr_granule: u6 = @truncate(rsrc1 & 0x3f);
    const sgpr_granule: u4 = @truncate((rsrc1 >> 6) & 0x0f);
    const step = try vgprGranuleStep(chip, wave_size);
    const vgpr_hw = (@as(u32, vgpr_granule) + 1) * step;

    const fp_mode: FpModeContract = .{
        .round_mode_32 = @truncate((rsrc1 >> 12) & 0x3),
        .round_mode_16_64 = @truncate((rsrc1 >> 14) & 0x3),
        .denorm_mode_32 = @truncate((rsrc1 >> 16) & 0x3),
        .denorm_mode_16_64 = @truncate((rsrc1 >> 18) & 0x3),
        .dx10_clamp = ((rsrc1 >> 21) & 1) != 0,
        .ieee_mode = ((rsrc1 >> 23) & 1) != 0,
    };

    return .{
        .group_segment_fixed_size = group_seg,
        .private_segment_fixed_size = private_seg,
        .kernarg_size = kernarg_sz,
        .kernel_code_entry_byte_offset = entry_off,
        .vgpr_granule = vgpr_granule,
        .sgpr_granule = sgpr_granule,
        .vgpr_count_hw = vgpr_hw,
        .fp_mode = fp_mode,
        .user_sgpr_count = @truncate((rsrc2 >> 1) & 0x1f),
        .enable_sgpr_workgroup_id_x = ((rsrc2 >> 7) & 1) != 0,
        .enable_sgpr_kernarg_segment_ptr = ((props >> 3) & 1) != 0,
        .enable_wavefront_size32 = wave32,
    };
}

// ── JSON navigation helpers (strictly fail-closed) ────────────────────────────

fn getObj(v: std.json.Value) HsacoError!std.json.ObjectMap {
    return switch (v) {
        .object => |m| m,
        else => HsacoError.MalformedJson,
    };
}

fn getArr(v: std.json.Value) HsacoError![]const std.json.Value {
    return switch (v) {
        .array => |a| a.items,
        else => HsacoError.MalformedJson,
    };
}

fn getStr(v: std.json.Value) HsacoError![]const u8 {
    return switch (v) {
        .string => |s| s,
        else => HsacoError.MalformedJson,
    };
}

fn getU64(v: std.json.Value) HsacoError!u64 {
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else HsacoError.MalformedJson,
        else => HsacoError.MalformedJson,
    };
}

fn getField(map: std.json.ObjectMap, key: []const u8) HsacoError!std.json.Value {
    return map.get(key) orelse HsacoError.MalformedJson;
}

fn getNamedStr(map: std.json.ObjectMap, key: []const u8) HsacoError![]const u8 {
    const inner = try getObj(try getField(map, key));
    return getStr(try getField(inner, "Name"));
}

fn getNamedVal(map: std.json.ObjectMap, key: []const u8) HsacoError!u64 {
    const inner = try getObj(try getField(map, key));
    return getU64(try getField(inner, "Value"));
}

const ParsedHeader = struct {
    elf_type: []const u8,
    abi_version: u64,
    chip_flag: []const u8,
};

fn validateCommonElfHeader(root_obj: std.json.ObjectMap, expected_chip: []const u8) HsacoError!ParsedHeader {
    const summary = try getObj(try getField(root_obj, "FileSummary"));
    if (!std.mem.eql(u8, try getStr(try getField(summary, "Format")), "elf64-amdgpu")) {
        return HsacoError.InvalidFormat;
    }
    if (!std.mem.eql(u8, try getStr(try getField(summary, "Arch")), "amdgcn")) {
        return HsacoError.InvalidArchitecture;
    }
    if (!std.mem.eql(u8, try getStr(try getField(summary, "AddressSize")), "64bit")) {
        return HsacoError.InvalidFormat;
    }

    const hdr = try getObj(try getField(root_obj, "ElfHeader"));
    const ident = try getObj(try getField(hdr, "Ident"));
    if (!std.mem.eql(u8, try getNamedStr(ident, "Class"), "64-bit") or
        try getNamedVal(ident, "Class") != 2)
    {
        return HsacoError.InvalidFormat;
    }
    if (!std.mem.eql(u8, try getNamedStr(ident, "DataEncoding"), "LittleEndian") or
        try getNamedVal(ident, "DataEncoding") != 1)
    {
        return HsacoError.InvalidFormat;
    }
    if (!std.mem.eql(u8, try getNamedStr(ident, "OS/ABI"), "AMDGPU_HSA") or
        try getNamedVal(ident, "OS/ABI") != 64)
    {
        return HsacoError.InvalidAbi;
    }
    const abi_ver = try getU64(try getField(ident, "ABIVersion"));
    // Code Object v5 = ABIVersion 3; Code Object v6 = ABIVersion 4.
    if (abi_ver != 3 and abi_ver != 4) return HsacoError.UnsupportedCodeObjectVersion;

    if (!std.mem.eql(u8, try getNamedStr(hdr, "Machine"), "EM_AMDGPU") or
        try getNamedVal(hdr, "Machine") != 224)
    {
        return HsacoError.InvalidArchitecture;
    }

    const expected_flag = try expectedMachFlagForChip(expected_chip);
    const flags_obj = try getObj(try getField(hdr, "Flags"));
    const flags_arr = try getArr(try getField(flags_obj, "Flags"));
    var matched_flag: ?[]const u8 = null;
    var mach_flag_count: usize = 0;
    for (flags_arr) |item| {
        const fobj = try getObj(item);
        const fname = try getStr(try getField(fobj, "Name"));
        if (std.mem.startsWith(u8, fname, "EF_AMDGPU_MACH_")) {
            mach_flag_count += 1;
            if (std.mem.eql(u8, fname, expected_flag)) {
                matched_flag = fname;
            }
        }
    }
    if (mach_flag_count != 1) return HsacoError.ChipMismatch;
    const chip_flag = matched_flag orelse return HsacoError.ChipMismatch;

    const elf_type = try getStr(try getField(hdr, "Type"));
    return .{
        .elf_type = elf_type,
        .abi_version = abi_ver,
        .chip_flag = chip_flag,
    };
}

/// Validate `llvm-readobj --elf-output-style=JSON --file-headers -` of a link input object.
/// Fails closed if the ELF is NOT `Relocatable (0x1)` (guards against the `clang++ -x hip -c`
/// `ET_DYN` SharedObject trap where `ld.lld -shared` silently drops all C++ kernel symbols).
pub fn validateRelocatableObjectJson(
    allocator: std.mem.Allocator,
    json_bytes: []const u8,
    expected_chip: []const u8,
) HsacoError!RelocatableReport {
    if (json_bytes.len == 0) return HsacoError.EmptyInput;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return HsacoError.OutOfMemory,
        else => return HsacoError.MalformedJson,
    };
    defer parsed.deinit();

    const files = try getArr(parsed.value);
    if (files.len != 1) return HsacoError.MalformedJson;
    const root_obj = try getObj(files[0]);

    const hdr = try validateCommonElfHeader(root_obj, expected_chip);
    if (!std.mem.eql(u8, hdr.elf_type, "Relocatable (0x1)")) {
        return HsacoError.NotRelocatableObject;
    }
    return .{
        .chip_flag = try expectedMachFlagForChip(expected_chip),
        .abi_version = hdr.abi_version,
    };
}

const SymMatch = struct {
    value: u64,
    size: u64,
    section: []const u8,
    binding: []const u8,
    sym_type: []const u8,
};

fn findUniqueSymbol(
    symbols_arr: []const std.json.Value,
    target_name: []const u8,
    comptime missing_err: HsacoError,
    comptime dup_err: HsacoError,
) HsacoError!SymMatch {
    var found: ?SymMatch = null;
    for (symbols_arr) |item| {
        const wrapper = try getObj(item);
        const sym = try getObj(try getField(wrapper, "Symbol"));
        const name = try getNamedStr(sym, "Name");
        if (!std.mem.eql(u8, name, target_name)) continue;
        if (found != null) return dup_err;
        found = .{
            .value = try getU64(try getField(sym, "Value")),
            .size = try getU64(try getField(sym, "Size")),
            .section = try getNamedStr(sym, "Section"),
            .binding = try getNamedStr(sym, "Binding"),
            .sym_type = try getNamedStr(sym, "Type"),
        };
    }
    return found orelse missing_err;
}

/// Cross-check YAML `NT_AMDGPU_METADATA` notes when a note explicitly describes `contract.entry`.
/// Returns true iff `contract.entry` appeared in a metadata note (and matched every checked field).
fn crossCheckMetadataNotes(
    root_obj: std.json.ObjectMap,
    contract: AsmKernelContract,
    kd: DecodedKernelDescriptor,
    kd_name: []const u8,
) HsacoError!struct { note_count: usize, matched: bool } {
    const note_secs_val = root_obj.get("NoteSections") orelse return .{ .note_count = 0, .matched = false };
    const note_secs = try getArr(note_secs_val);
    var note_count: usize = 0;
    var match_count: usize = 0;

    for (note_secs) |sec_item| {
        const sec_wrap = try getObj(sec_item);
        const note_sec = try getObj(try getField(sec_wrap, "NoteSection"));
        const notes = try getArr(try getField(note_sec, "Notes"));
        for (notes) |n_item| {
            const nobj = try getObj(n_item);
            const owner = try getStr(try getField(nobj, "Owner"));
            if (!std.mem.eql(u8, owner, "AMDGPU")) continue;
            const ntype = try getStr(try getField(nobj, "Type"));
            if (!std.mem.startsWith(u8, ntype, "NT_AMDGPU_METADATA")) continue;
            note_count += 1;

            const meta_val = nobj.get("AMDGPU Metadata") orelse continue;
            const yaml_text = try getStr(meta_val);
            match_count += try checkYamlNoteForEntry(yaml_text, contract, kd, kd_name);
            if (match_count > 1) return HsacoError.MetadataMismatch;
        }
    }
    return .{ .note_count = note_count, .matched = match_count == 1 };
}

fn checkYamlNoteForEntry(
    yaml_text: []const u8,
    contract: AsmKernelContract,
    kd: DecodedKernelDescriptor,
    kd_name: []const u8,
) HsacoError!usize {
    // Scan each `- ` kernel record under `amdhsa.kernels:` and cross-check if `.name:` matches.
    var in_kernels = false;
    var cur_name: ?[]const u8 = null;
    var cur_sym: ?[]const u8 = null;
    var cur_lds: ?u32 = null;
    var cur_priv: ?u32 = null;
    var cur_ka: ?u32 = null;
    var cur_wave: ?u32 = null;
    var cur_vgpr: ?u32 = null;
    var matched_count: usize = 0;

    const flush = struct {
        fn check(
            name_opt: ?[]const u8,
            sym_opt: ?[]const u8,
            lds: ?u32,
            priv: ?u32,
            ka: ?u32,
            wave: ?u32,
            vgpr: ?u32,
            c: AsmKernelContract,
            k: DecodedKernelDescriptor,
            expected_kd_sym: []const u8,
        ) HsacoError!usize {
            const nm = name_opt orelse return 0;
            if (!std.mem.eql(u8, nm, c.entry)) return 0;
            if (sym_opt) |s| if (!std.mem.eql(u8, s, expected_kd_sym)) return HsacoError.MetadataMismatch;
            if (lds) |v| if (v != k.group_segment_fixed_size) return HsacoError.MetadataMismatch;
            if (priv) |v| if (v != k.private_segment_fixed_size) return HsacoError.MetadataMismatch;
            if (ka) |v| if (v != k.kernarg_size) return HsacoError.MetadataMismatch;
            if (wave) |v| if (v != c.wave_size) return HsacoError.MetadataMismatch;
            if (vgpr) |v| if (v != c.vgpr_count) return HsacoError.MetadataMismatch;
            return 1;
        }
    }.check;

    var lines = std.mem.splitScalar(u8, yaml_text, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (std.mem.startsWith(u8, line, "amdhsa.kernels:")) {
            in_kernels = true;
            continue;
        }
        if (!in_kernels) continue;
        if (line.len > 0 and line[0] != ' ' and line[0] != '-') {
            matched_count += try flush(cur_name, cur_sym, cur_lds, cur_priv, cur_ka, cur_wave, cur_vgpr, contract, kd, kd_name);
            in_kernels = false;
            cur_name = null;
            cur_sym = null;
            cur_lds = null;
            cur_priv = null;
            cur_ka = null;
            cur_wave = null;
            cur_vgpr = null;
            continue;
        }
        if (std.mem.startsWith(u8, line, "  - ")) {
            matched_count += try flush(cur_name, cur_sym, cur_lds, cur_priv, cur_ka, cur_wave, cur_vgpr, contract, kd, kd_name);
            cur_name = null;
            cur_sym = null;
            cur_lds = null;
            cur_priv = null;
            cur_ka = null;
            cur_wave = null;
            cur_vgpr = null;
        }
        const trimmed = std.mem.trimStart(u8, line, " -");
        if (std.mem.startsWith(u8, trimmed, ".name:")) {
            cur_name = std.mem.trim(u8, trimmed[".name:".len..], " \t'\"");
        } else if (std.mem.startsWith(u8, trimmed, ".symbol:")) {
            cur_sym = std.mem.trim(u8, trimmed[".symbol:".len..], " \t'\"");
        } else if (std.mem.startsWith(u8, trimmed, ".group_segment_fixed_size:")) {
            const s = std.mem.trim(u8, trimmed[".group_segment_fixed_size:".len..], " \t");
            cur_lds = std.fmt.parseInt(u32, s, 10) catch return HsacoError.MetadataMismatch;
        } else if (std.mem.startsWith(u8, trimmed, ".private_segment_fixed_size:")) {
            const s = std.mem.trim(u8, trimmed[".private_segment_fixed_size:".len..], " \t");
            cur_priv = std.fmt.parseInt(u32, s, 10) catch return HsacoError.MetadataMismatch;
        } else if (std.mem.startsWith(u8, trimmed, ".kernarg_segment_size:")) {
            const s = std.mem.trim(u8, trimmed[".kernarg_segment_size:".len..], " \t");
            cur_ka = std.fmt.parseInt(u32, s, 10) catch return HsacoError.MetadataMismatch;
        } else if (std.mem.startsWith(u8, trimmed, ".wavefront_size:")) {
            const s = std.mem.trim(u8, trimmed[".wavefront_size:".len..], " \t");
            cur_wave = std.fmt.parseInt(u32, s, 10) catch return HsacoError.MetadataMismatch;
        } else if (std.mem.startsWith(u8, trimmed, ".vgpr_count:")) {
            const s = std.mem.trim(u8, trimmed[".vgpr_count:".len..], " \t");
            cur_vgpr = std.fmt.parseInt(u32, s, 10) catch return HsacoError.MetadataMismatch;
        }
    }
    if (in_kernels) {
        matched_count += try flush(cur_name, cur_sym, cur_lds, cur_priv, cur_ka, cur_wave, cur_vgpr, contract, kd, kd_name);
    }
    return matched_count;
}

/// Validate `llvm-readobj --elf-output-style=JSON --file-headers --symbols --sections --section-data --notes -`
/// of a linked AMDGPU HSACO code object against `contract` and any `extra_entries` (e.g. linked C++ kernels).
/// When `require_precise` is true (e.g. `backends.tsv` declares `precise`), both `contract.fp_mode`
/// and the binary `.kd` descriptor must satisfy `FpModeContract.isPreciseCompatible()` (RNE + no denorm flush).
pub fn validateHsacoJson(
    allocator: std.mem.Allocator,
    json_bytes: []const u8,
    contract: AsmKernelContract,
    require_precise: bool,
    extra_entries: []const []const u8,
) HsacoError!HsacoReport {
    if (json_bytes.len == 0) return HsacoError.EmptyInput;
    if (extra_entries.len > MAX_EXTRA_ENTRIES) return HsacoError.TooManyExtraEntries;
    if (require_precise and !contract.fp_mode.isPreciseCompatible()) return HsacoError.NonPreciseFpMode;

    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch |err| switch (err) {
        error.OutOfMemory => return HsacoError.OutOfMemory,
        else => return HsacoError.MalformedJson,
    };
    defer parsed.deinit();

    const files = try getArr(parsed.value);
    if (files.len != 1) return HsacoError.MalformedJson;
    const root_obj = try getObj(files[0]);

    const hdr = try validateCommonElfHeader(root_obj, contract.chip);
    if (!std.mem.eql(u8, hdr.elf_type, "SharedObject (0x3)")) {
        return HsacoError.NotSharedObject;
    }

    const symbols_arr = try getArr(try getField(root_obj, "Symbols"));
    const fn_sym = try findUniqueSymbol(
        symbols_arr,
        contract.entry,
        HsacoError.MissingEntrySymbol,
        HsacoError.DuplicateEntrySymbol,
    );
    if (!std.mem.eql(u8, fn_sym.binding, "Global") or
        !std.mem.eql(u8, fn_sym.sym_type, "Function") or
        !std.mem.eql(u8, fn_sym.section, ".text") or
        fn_sym.size == 0)
    {
        return HsacoError.InvalidEntrySymbol;
    }

    const kd_name = try std.fmt.allocPrint(allocator, "{s}.kd", .{contract.entry});
    defer allocator.free(kd_name);
    const kd_sym = try findUniqueSymbol(
        symbols_arr,
        kd_name,
        HsacoError.MissingDescriptorSymbol,
        HsacoError.DuplicateDescriptorSymbol,
    );
    if (!std.mem.eql(u8, kd_sym.binding, "Global") or
        !std.mem.eql(u8, kd_sym.sym_type, "Object") or
        !std.mem.eql(u8, kd_sym.section, ".rodata") or
        kd_sym.size != KERNEL_DESCRIPTOR_BYTES)
    {
        return HsacoError.InvalidDescriptorSymbol;
    }

    // Locate `.rodata` in `Sections` once so both primary and co-linked `.kd` descriptors can be read safely.
    const sections_arr = try getArr(try getField(root_obj, "Sections"));
    var rodata_addr: ?u64 = null;
    var rodata_bytes_arr: ?[]const std.json.Value = null;
    for (sections_arr) |sec_item| {
        const sec_wrap = try getObj(sec_item);
        const sec = try getObj(try getField(sec_wrap, "Section"));
        const sname = try getNamedStr(sec, "Name");
        if (!std.mem.eql(u8, sname, ".rodata")) continue;
        rodata_addr = try getU64(try getField(sec, "Address"));
        const sdata = try getObj(try getField(sec, "SectionData"));
        rodata_bytes_arr = try getArr(try getField(sdata, "Bytes"));
        break;
    }
    const r_addr = rodata_addr orelse return HsacoError.MissingRodataSection;
    const r_bytes = rodata_bytes_arr orelse return HsacoError.MissingRodataSection;

    const readKdBytes = struct {
        fn call(base_addr: u64, bytes_arr: []const std.json.Value, sym_addr: u64) HsacoError![KERNEL_DESCRIPTOR_BYTES]u8 {
            if (sym_addr < base_addr) return HsacoError.DescriptorOutOfBounds;
            const rel_u64 = sym_addr - base_addr;
            if (rel_u64 > bytes_arr.len) return HsacoError.DescriptorOutOfBounds;
            const off: usize = @intCast(rel_u64);
            if (bytes_arr.len - off < KERNEL_DESCRIPTOR_BYTES) return HsacoError.DescriptorOutOfBounds;
            var raw: [KERNEL_DESCRIPTOR_BYTES]u8 = undefined;
            for (0..KERNEL_DESCRIPTOR_BYTES) |i| {
                const b = try getU64(bytes_arr[off + i]);
                if (b > 0xff) return HsacoError.MalformedJson;
                raw[i] = @intCast(b);
            }
            return raw;
        }
    }.call;

    // Verify every co-linked extra kernel (e.g. C++ `.qk.hpp` entries in a combined HSACO)
    // is unique, has Global Function in `.text` + 64-byte Global Object `.kd` in `.rodata`,
    // and has a valid `.kd -> fn` entry-offset relocation.
    for (extra_entries, 0..) |extra, ei| {
        if (extra.len == 0) return HsacoError.MissingExtraEntrySymbol;
        if (std.mem.eql(u8, extra, contract.entry)) return HsacoError.DuplicateEntrySymbol;
        for (extra_entries[0..ei]) |prev| {
            if (std.mem.eql(u8, prev, extra)) return HsacoError.DuplicateEntrySymbol;
        }
        const e_fn = try findUniqueSymbol(
            symbols_arr,
            extra,
            HsacoError.MissingExtraEntrySymbol,
            HsacoError.DuplicateEntrySymbol,
        );
        if (!std.mem.eql(u8, e_fn.binding, "Global") or
            !std.mem.eql(u8, e_fn.sym_type, "Function") or
            !std.mem.eql(u8, e_fn.section, ".text") or
            e_fn.size == 0)
        {
            return HsacoError.MissingExtraEntrySymbol;
        }
        const e_kd_name = try std.fmt.allocPrint(allocator, "{s}.kd", .{extra});
        defer allocator.free(e_kd_name);
        const e_kd = try findUniqueSymbol(
            symbols_arr,
            e_kd_name,
            HsacoError.MissingExtraEntrySymbol,
            HsacoError.DuplicateDescriptorSymbol,
        );
        if (!std.mem.eql(u8, e_kd.binding, "Global") or
            !std.mem.eql(u8, e_kd.sym_type, "Object") or
            !std.mem.eql(u8, e_kd.section, ".rodata") or
            e_kd.size != KERNEL_DESCRIPTOR_BYTES)
        {
            return HsacoError.MissingExtraEntrySymbol;
        }
        const e_kd_raw = try readKdBytes(r_addr, r_bytes, e_kd.value);
        const e_entry_off = std.mem.readInt(i64, e_kd_raw[0x10..0x18], .little);
        if (@as(i128, @intCast(e_kd.value)) + e_entry_off != @as(i128, @intCast(e_fn.value))) {
            return HsacoError.EntryOffsetMismatch;
        }
    }

    const kd_raw = try readKdBytes(r_addr, r_bytes, kd_sym.value);
    const kd = try decodeKernelDescriptor(contract.chip, &kd_raw);

    // Relocation check: kd.address + kernel_code_entry_byte_offset == fn.address.
    const kd_addr_i: i128 = @intCast(kd_sym.value);
    const fn_addr_i: i128 = @intCast(fn_sym.value);
    if (kd_addr_i + kd.kernel_code_entry_byte_offset != fn_addr_i) {
        return HsacoError.EntryOffsetMismatch;
    }

    // Contract checks on `.kd` hardware descriptor.
    if (kd.group_segment_fixed_size != contract.lds_bytes) return HsacoError.LdsSizeMismatch;
    if (kd.private_segment_fixed_size != 0) return HsacoError.ScratchSizeMismatch;
    if (kd.kernarg_size != contract.kernarg_bytes) return HsacoError.KernargSizeMismatch;
    if (kd.enable_wavefront_size32 != (contract.wave_size == 32)) return HsacoError.WaveSizeMismatch;

    const step = try vgprGranuleStep(contract.chip, contract.wave_size);
    if (contract.vgpr_count == 0 or contract.vgpr_count > MAX_VGPR_COUNT) return HsacoError.VgprCountMismatch;
    const expected_vgpr_hw = std.mem.alignForward(u32, contract.vgpr_count, step);
    if (kd.vgpr_count_hw != expected_vgpr_hw) return HsacoError.VgprCountMismatch;

    if (contract.kernarg_bytes > 0) {
        if (!kd.enable_sgpr_kernarg_segment_ptr or kd.user_sgpr_count < 2) {
            return HsacoError.KernargAbiMismatch;
        }
    }

    if (!kd.fp_mode.eql(contract.fp_mode)) return HsacoError.FpModeMismatch;
    if (require_precise and !kd.fp_mode.isPreciseCompatible()) return HsacoError.NonPreciseFpMode;

    const notes_res = try crossCheckMetadataNotes(root_obj, contract, kd, kd_name);

    return .{
        .chip_flag = try expectedMachFlagForChip(contract.chip),
        .abi_version = hdr.abi_version,
        .entry = contract.entry,
        .fn_size_bytes = fn_sym.size,
        .kd = kd,
        .extra_entries_verified = extra_entries.len,
        .metadata_note_count = notes_res.note_count,
        .metadata_matched_entry = notes_res.matched,
    };
}

// ============================================================================
// Unit tests on real recorded pinned llvm-readobj 19.1.1 outputs + mutations
// ============================================================================

const FIXTURE_ASM_HSACO_JSON: []const u8 = @embedFile("fixtures/asm_fixture_gfx1151.readobj.json");
const FIXTURE_COMBINED_HSACO_JSON: []const u8 = @embedFile("fixtures/combined_fixture_smoke_gfx1151.readobj.json");
const FIXTURE_SMOKE_ET_REL_JSON: []const u8 = @embedFile("fixtures/smoke_et_rel_gfx1151.readobj.json");
const FIXTURE_SMOKE_ET_DYN_JSON: []const u8 = @embedFile("fixtures/smoke_et_dyn_gfx1151.readobj.json");

const FIXTURE_CONTRACT: AsmKernelContract = .{
    .rel_path = "kernels/gfx1151/qs_asm_fixture.s",
    .chip = "gfx1151",
    .entry = "qs_asm_fixture_noop",
    .lds_bytes = 4096,
    .kernarg_bytes = 32,
    .vgpr_count = 16,
    .wave_size = 32,
    .fp_mode = .{
        .round_mode_32 = 0,
        .round_mode_16_64 = 0,
        .denorm_mode_32 = 3,
        .denorm_mode_16_64 = 3,
        .ieee_mode = false,
        .dx10_clamp = false,
    },
};

test "hsaco_validator: ET_REL guard accepts real relocatable object and rejects real ET_DYN trap and unverified chips" {
    const a = std.testing.allocator;
    const rel = try validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx1151");
    try std.testing.expectEqualStrings("EF_AMDGPU_MACH_AMDGCN_GFX1151", rel.chip_flag);
    try std.testing.expectEqual(@as(u64, 4), rel.abi_version);

    // Chips without fixtures/decodes fail closed with UnknownChip.
    try std.testing.expectError(
        HsacoError.UnknownChip,
        validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx1201"),
    );
    try std.testing.expectError(
        HsacoError.UnknownChip,
        validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_REL_JSON, "gfx942"),
    );

    // Real `clang++ -x hip -c` ET_DYN SharedObject rejected fail-closed.
    try std.testing.expectError(
        HsacoError.NotRelocatableObject,
        validateRelocatableObjectJson(a, FIXTURE_SMOKE_ET_DYN_JSON, "gfx1151"),
    );
}

test "hsaco_validator: validates real standalone and combined asm+C++ HSACO fixtures from pinned llvm-readobj 19.1.1" {
    const a = std.testing.allocator;

    // 1. Standalone self-written asm fixture HSACO (`precise`).
    const r1 = try validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, FIXTURE_CONTRACT, true, &.{});
    try std.testing.expectEqualStrings("EF_AMDGPU_MACH_AMDGCN_GFX1151", r1.chip_flag);
    try std.testing.expectEqual(@as(u64, 4), r1.abi_version);
    try std.testing.expect(r1.fn_size_bytes > 0);
    try std.testing.expectEqual(@as(u32, 4096), r1.kd.group_segment_fixed_size);
    try std.testing.expectEqual(@as(u32, 32), r1.kd.kernarg_size);
    try std.testing.expectEqual(@as(u32, 16), r1.kd.vgpr_count_hw);
    try std.testing.expect(r1.kd.enable_wavefront_size32);
    try std.testing.expect(r1.kd.enable_sgpr_kernarg_segment_ptr);
    try std.testing.expect(r1.kd.enable_sgpr_workgroup_id_x);
    try std.testing.expectEqual(@as(usize, 0), r1.metadata_note_count);

    // 2. Combined asm (qs_asm_fixture_noop) + C++ (qs_smoke_kernel) HSACO.
    const smoke_entries = [_][]const u8{
        "qs_common_smoke_bf16",
        "qs_common_smoke_identity_bf16",
        "qs_common_smoke_sync_u32",
    };
    const r2 = try validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, FIXTURE_CONTRACT, true, &smoke_entries);
    try std.testing.expectEqual(@as(usize, 3), r2.extra_entries_verified);
    try std.testing.expectEqual(@as(usize, 1), r2.metadata_note_count);
    try std.testing.expect(!r2.metadata_matched_entry);

    // Requiring an extra entry not present in the linked HSACO fails closed.
    try std.testing.expectError(
        HsacoError.MissingExtraEntrySymbol,
        validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, FIXTURE_CONTRACT, true, &.{"qs_dropped_cpp_kernel"}),
    );
    // Standalone HSACO fails if C++ smoke symbols are expected (catches silently dropped C++ object).
    try std.testing.expectError(
        HsacoError.MissingExtraEntrySymbol,
        validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, FIXTURE_CONTRACT, true, &.{"qs_common_smoke_bf16"}),
    );
}

test "hsaco_validator: rejects mutants of every checked descriptor, header, and precise FP-mode field" {
    const a = std.testing.allocator;

    // Unsupported chip rejected fail-closed.
    var c = FIXTURE_CONTRACT;
    c.chip = "gfx1201";
    try std.testing.expectError(HsacoError.UnknownChip, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));

    // Missing entry.
    c = FIXTURE_CONTRACT;
    c.entry = "k_nonexistent";
    try std.testing.expectError(HsacoError.MissingEntrySymbol, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));

    // LDS mismatch.
    c = FIXTURE_CONTRACT;
    c.lds_bytes = 4100;
    try std.testing.expectError(HsacoError.LdsSizeMismatch, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));

    // Kernarg mismatch.
    c = FIXTURE_CONTRACT;
    c.kernarg_bytes = 40;
    try std.testing.expectError(HsacoError.KernargSizeMismatch, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));

    // VGPR mismatch and upper-bound overflow guard (no alignForward u32 panic).
    for ([_]u32{ 0, 24, MAX_VGPR_COUNT + 1, 4294967289, 4294967292, std.math.maxInt(u32) }) |bad_vgpr| {
        c = FIXTURE_CONTRACT;
        c.vgpr_count = bad_vgpr;
        try std.testing.expectError(HsacoError.VgprCountMismatch, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));
    }

    // Wave size mismatch.
    c = FIXTURE_CONTRACT;
    c.wave_size = 64;
    try std.testing.expectError(HsacoError.WaveSizeMismatch, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));

    // Non-precise FP modes refused when `require_precise = true` (every rounding and denormal field).
    inline for (.{
        .{ .r32 = @as(u2, 1), .r16 = @as(u2, 0), .d32 = @as(u2, 3), .d16 = @as(u2, 3) },
        .{ .r32 = @as(u2, 3), .r16 = @as(u2, 0), .d32 = @as(u2, 3), .d16 = @as(u2, 3) },
        .{ .r32 = @as(u2, 0), .r16 = @as(u2, 2), .d32 = @as(u2, 3), .d16 = @as(u2, 3) },
        .{ .r32 = @as(u2, 0), .r16 = @as(u2, 0), .d32 = @as(u2, 0), .d16 = @as(u2, 3) },
        .{ .r32 = @as(u2, 0), .r16 = @as(u2, 0), .d32 = @as(u2, 1), .d16 = @as(u2, 3) },
        .{ .r32 = @as(u2, 0), .r16 = @as(u2, 0), .d32 = @as(u2, 3), .d16 = @as(u2, 0) },
        .{ .r32 = @as(u2, 0), .r16 = @as(u2, 0), .d32 = @as(u2, 3), .d16 = @as(u2, 2) },
    }) |bad_fp| {
        c = FIXTURE_CONTRACT;
        c.fp_mode.round_mode_32 = bad_fp.r32;
        c.fp_mode.round_mode_16_64 = bad_fp.r16;
        c.fp_mode.denorm_mode_32 = bad_fp.d32;
        c.fp_mode.denorm_mode_16_64 = bad_fp.d16;
        try std.testing.expectError(HsacoError.NonPreciseFpMode, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));
        // Even with `require_precise = false`, differing from the binary `.kd` still fails FpModeMismatch.
        try std.testing.expectError(HsacoError.FpModeMismatch, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, false, &.{}));
    }

    // `ieee_mode` and `dx10_clamp` bit mismatches fail `FpModeMismatch` even under `require_precise = true`.
    c = FIXTURE_CONTRACT;
    c.fp_mode.ieee_mode = true;
    try std.testing.expectError(HsacoError.FpModeMismatch, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));

    c = FIXTURE_CONTRACT;
    c.fp_mode.dx10_clamp = true;
    try std.testing.expectError(HsacoError.FpModeMismatch, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON, c, true, &.{}));

    // Relocatable object passed where HSACO SharedObject is expected fails closed.
    try std.testing.expectError(HsacoError.NotSharedObject, validateHsacoJson(a, FIXTURE_SMOKE_ET_REL_JSON, FIXTURE_CONTRACT, true, &.{}));

    // Duplicate extra entry and empty/truncated JSON fail closed.
    try std.testing.expectError(
        HsacoError.DuplicateEntrySymbol,
        validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, FIXTURE_CONTRACT, true, &.{ "qs_common_smoke_bf16", "qs_common_smoke_bf16" }),
    );
    try std.testing.expectError(HsacoError.EmptyInput, validateHsacoJson(a, "", FIXTURE_CONTRACT, true, &.{}));
    try std.testing.expectError(HsacoError.MalformedJson, validateHsacoJson(a, FIXTURE_ASM_HSACO_JSON[0 .. FIXTURE_ASM_HSACO_JSON.len / 2], FIXTURE_CONTRACT, true, &.{}));
    try std.testing.expectError(HsacoError.EmptyInput, validateRelocatableObjectJson(a, "", "gfx1151"));
    try std.testing.expectError(HsacoError.MalformedJson, validateRelocatableObjectJson(a, "[]", "gfx1151"));
}

test "hsaco_validator: parseFpModeSpec, parseAsmContractsAlloc, and lookupAsmContract fail closed on malformed inputs" {
    const a = std.testing.allocator;
    const fp = try parseFpModeSpec("r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0");
    try std.testing.expect(fp.eql(FIXTURE_CONTRACT.fp_mode));
    try std.testing.expect(fp.isPreciseCompatible());
    try std.testing.expectError(HsacoError.MalformedFpModeSpec, parseFpModeSpec(""));
    try std.testing.expectError(HsacoError.MalformedFpModeSpec, parseFpModeSpec("r32=0,r16=0,d32=3,d16=3,ieee=0"));
    try std.testing.expectError(HsacoError.MalformedFpModeSpec, parseFpModeSpec("r32=0,r32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0"));
    try std.testing.expectError(HsacoError.MalformedFpModeSpec, parseFpModeSpec("r32=4,r16=0,d32=3,d16=3,ieee=0,dx10=0"));

    const tsv =
        "# comment\n" ++
        ASM_CONTRACTS_HEADER ++ "\n" ++
        "kernels/gfx1151/qs_asm_fixture.s\tgfx1151\tqs_asm_fixture_noop\t4096\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n";
    const rows = try parseAsmContractsAlloc(a, tsv);
    defer a.free(rows);
    try std.testing.expectEqual(@as(usize, 1), rows.len);
    try std.testing.expectEqualStrings("qs_asm_fixture_noop", rows[0].entry);
    try std.testing.expectEqual(@as(u32, 4096), rows[0].lds_bytes);
    try std.testing.expect(rows[0].fp_mode.eql(FIXTURE_CONTRACT.fp_mode));

    const found = try lookupAsmContract(a, tsv, "kernels/gfx1151/qs_asm_fixture.s");
    try std.testing.expectEqualStrings("qs_asm_fixture_noop", found.entry);
    try std.testing.expectError(HsacoError.ContractNotFound, lookupAsmContract(a, tsv, "kernels/gfx1151/missing.s"));

    // Duplicate rel_path and unknown chip fail closed.
    const dup_tsv = tsv ++ "kernels/gfx1151/qs_asm_fixture.s\tgfx1151\tqs_asm_fixture_noop\t4096\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n";
    try std.testing.expectError(HsacoError.DuplicateContractPath, parseAsmContractsAlloc(a, dup_tsv));

    const bad_chip_tsv =
        ASM_CONTRACTS_HEADER ++ "\n" ++
        "kernels/gfx1201/a.s\tgfx1201\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n";
    try std.testing.expectError(HsacoError.UnknownChip, parseAsmContractsAlloc(a, bad_chip_tsv));

    // Path traversal, dir-vs-chip mismatch, leading-dash/dot, `..`, invalid charset, invalid entry name, and vgpr overflow all fail closed.
    for ([_][]const u8{
        ASM_CONTRACTS_HEADER ++ "\n../../etc/x.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
        ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1201/a.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
        ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/-bad.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
        ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/.hidden.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
        ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a..b.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
        ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a$b.s\tgfx1151\tk_a\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
        ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\ta b\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
        ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\t1abc\t0\t32\t16\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
        ASM_CONTRACTS_HEADER ++ "\nkernels/gfx1151/a.s\tgfx1151\tk_a\t0\t32\t4294967295\t32\tr32=0,r16=0,d32=3,d16=3,ieee=0,dx10=0\n",
    }) |bad_path_tsv| {
        try std.testing.expectError(HsacoError.MalformedContract, parseAsmContractsAlloc(a, bad_path_tsv));
    }
}

fn replaceFirstAlloc(allocator: std.mem.Allocator, haystack: []const u8, needle: []const u8, replacement: []const u8) ![]u8 {
    const idx = std.mem.indexOf(u8, haystack, needle) orelse return error.TestNeedleNotFound;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, haystack[0..idx]);
    try out.appendSlice(allocator, replacement);
    try out.appendSlice(allocator, haystack[idx + needle.len ..]);
    return out.toOwnedSlice(allocator);
}

fn replaceAfterAnchorAlloc(
    allocator: std.mem.Allocator,
    haystack: []const u8,
    anchor: []const u8,
    needle: []const u8,
    replacement: []const u8,
) ![]u8 {
    const a_idx = std.mem.indexOf(u8, haystack, anchor) orelse return error.TestAnchorNotFound;
    const rel_idx = std.mem.indexOf(u8, haystack[a_idx..], needle) orelse return error.TestNeedleNotFound;
    const idx = a_idx + rel_idx;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(allocator);
    try out.appendSlice(allocator, haystack[0..idx]);
    try out.appendSlice(allocator, replacement);
    try out.appendSlice(allocator, haystack[idx + needle.len ..]);
    return out.toOwnedSlice(allocator);
}

test "hsaco_validator: kills e_flags chip-mismatch and duplicate-mach-flag mutants" {
    const a = std.testing.allocator;

    // Wrong EF_AMDGPU_MACH_* flag in binary fails ChipMismatch (both HSACO and ET_REL).
    const wrong_flag_hsaco = try replaceFirstAlloc(
        a,
        FIXTURE_ASM_HSACO_JSON,
        "\"EF_AMDGPU_MACH_AMDGCN_GFX1151\"",
        "\"EF_AMDGPU_MACH_AMDGCN_GFX1201\"",
    );
    defer a.free(wrong_flag_hsaco);
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        validateHsacoJson(a, wrong_flag_hsaco, FIXTURE_CONTRACT, true, &.{}),
    );

    const wrong_flag_rel = try replaceFirstAlloc(
        a,
        FIXTURE_SMOKE_ET_REL_JSON,
        "\"EF_AMDGPU_MACH_AMDGCN_GFX1151\"",
        "\"EF_AMDGPU_MACH_AMDGCN_GFX1201\"",
    );
    defer a.free(wrong_flag_rel);
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        validateRelocatableObjectJson(a, wrong_flag_rel, "gfx1151"),
    );

    // Duplicate EF_AMDGPU_MACH_* flags in Flags array fails ChipMismatch.
    const dup_flag_hsaco = try replaceFirstAlloc(
        a,
        FIXTURE_ASM_HSACO_JSON,
        "{\"Name\":\"EF_AMDGPU_MACH_AMDGCN_GFX1151\",\"Value\":74}",
        "{\"Name\":\"EF_AMDGPU_MACH_AMDGCN_GFX1151\",\"Value\":74},{\"Name\":\"EF_AMDGPU_MACH_AMDGCN_GFX1151\",\"Value\":74}",
    );
    defer a.free(dup_flag_hsaco);
    try std.testing.expectError(
        HsacoError.ChipMismatch,
        validateHsacoJson(a, dup_flag_hsaco, FIXTURE_CONTRACT, true, &.{}),
    );
}

test "hsaco_validator: kills primary and extra symbol shape, kd size, duplicate-primary, and entry-offset reloc mutants" {
    const a = std.testing.allocator;

    // 1. Primary function symbol shape/size mutants -> InvalidEntrySymbol.
    const primary_fn_anchor = "\"Name\":\"qs_asm_fixture_noop\"";
    for ([_]struct { old: []const u8, new: []const u8 }{
        .{ .old = "\"Binding\":{\"Name\":\"Global\"", .new = "\"Binding\":{\"Name\":\"Local\"" },
        .{ .old = "\"Type\":{\"Name\":\"Function\"", .new = "\"Type\":{\"Name\":\"Object\"" },
        .{ .old = "\"Section\":{\"Name\":\".text\"", .new = "\"Section\":{\"Name\":\".rodata\"" },
        .{ .old = "\"Size\":4,", .new = "\"Size\":0," },
    }) |m| {
        const mut = try replaceAfterAnchorAlloc(a, FIXTURE_ASM_HSACO_JSON, primary_fn_anchor, m.old, m.new);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.InvalidEntrySymbol,
            validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, &.{}),
        );
    }

    // 2. Primary `.kd` descriptor symbol shape/size mutants -> InvalidDescriptorSymbol.
    const primary_kd_anchor = "\"Name\":\"qs_asm_fixture_noop.kd\"";
    for ([_]struct { old: []const u8, new: []const u8 }{
        .{ .old = "\"Binding\":{\"Name\":\"Global\"", .new = "\"Binding\":{\"Name\":\"Local\"" },
        .{ .old = "\"Type\":{\"Name\":\"Object\"", .new = "\"Type\":{\"Name\":\"Function\"" },
        .{ .old = "\"Section\":{\"Name\":\".rodata\"", .new = "\"Section\":{\"Name\":\".text\"" },
        .{ .old = "\"Size\":64,", .new = "\"Size\":32," },
    }) |m| {
        const mut = try replaceAfterAnchorAlloc(a, FIXTURE_ASM_HSACO_JSON, primary_kd_anchor, m.old, m.new);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.InvalidDescriptorSymbol,
            validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, &.{}),
        );
    }

    // 3. Primary `.kd -> fn` entry-offset relocation mutant -> EntryOffsetMismatch.
    {
        const mut = try replaceAfterAnchorAlloc(a, FIXTURE_ASM_HSACO_JSON, primary_fn_anchor, "\"Value\":4864,", "\"Value\":4868,");
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.EntryOffsetMismatch,
            validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, &.{}),
        );
    }

    // 4. Extra entry duplicating `contract.entry` -> DuplicateEntrySymbol.
    try std.testing.expectError(
        HsacoError.DuplicateEntrySymbol,
        validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, FIXTURE_CONTRACT, true, &.{"qs_asm_fixture_noop"}),
    );

    // 5. Extra function symbol shape/size mutants -> MissingExtraEntrySymbol.
    const extra_entries = [_][]const u8{"qs_common_smoke_bf16"};
    const extra_fn_anchor = "\"Name\":\"qs_common_smoke_bf16\"";
    for ([_]struct { old: []const u8, new: []const u8 }{
        .{ .old = "\"Binding\":{\"Name\":\"Global\"", .new = "\"Binding\":{\"Name\":\"Local\"" },
        .{ .old = "\"Type\":{\"Name\":\"Function\"", .new = "\"Type\":{\"Name\":\"Object\"" },
        .{ .old = "\"Section\":{\"Name\":\".text\"", .new = "\"Section\":{\"Name\":\".rodata\"" },
        .{ .old = "\"Size\":1520,", .new = "\"Size\":0," },
    }) |m| {
        const mut = try replaceAfterAnchorAlloc(a, FIXTURE_COMBINED_HSACO_JSON, extra_fn_anchor, m.old, m.new);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.MissingExtraEntrySymbol,
            validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, &extra_entries),
        );
    }

    // 6. Extra `.kd` descriptor symbol shape/size mutants -> MissingExtraEntrySymbol.
    const extra_kd_anchor = "\"Name\":\"qs_common_smoke_bf16.kd\"";
    for ([_]struct { old: []const u8, new: []const u8 }{
        .{ .old = "\"Binding\":{\"Name\":\"Global\"", .new = "\"Binding\":{\"Name\":\"Local\"" },
        .{ .old = "\"Type\":{\"Name\":\"Object\"", .new = "\"Type\":{\"Name\":\"Function\"" },
        .{ .old = "\"Section\":{\"Name\":\".rodata\"", .new = "\"Section\":{\"Name\":\".text\"" },
        .{ .old = "\"Size\":64,", .new = "\"Size\":32," },
    }) |m| {
        const mut = try replaceAfterAnchorAlloc(a, FIXTURE_COMBINED_HSACO_JSON, extra_kd_anchor, m.old, m.new);
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.MissingExtraEntrySymbol,
            validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, &extra_entries),
        );
    }

    // 7. Extra `.kd -> fn` entry-offset relocation mutant -> EntryOffsetMismatch.
    {
        const mut = try replaceAfterAnchorAlloc(a, FIXTURE_COMBINED_HSACO_JSON, extra_fn_anchor, "\"Value\":9984,", "\"Value\":9988,");
        defer a.free(mut);
        try std.testing.expectError(
            HsacoError.EntryOffsetMismatch,
            validateHsacoJson(a, mut, FIXTURE_CONTRACT, true, &extra_entries),
        );
    }
}

test "hsaco_validator: NT_AMDGPU_METADATA cross-check passes on real C++ entry and kills per-field mutants" {
    const a = std.testing.allocator;

    // Validate the real Clang 19 C++ smoke kernel `qs_common_smoke_bf16` inside the combined HSACO
    // (which carries an `NT_AMDGPU_METADATA` note describing it) against its exact `.kd` & metadata.
    const smoke_contract: AsmKernelContract = .{
        .rel_path = "kernels/gfx1151/qs_smoke_kernel.s",
        .chip = "gfx1151",
        .entry = "qs_common_smoke_bf16",
        .lds_bytes = 256,
        .kernarg_bytes = 304,
        .vgpr_count = 12,
        .wave_size = 32,
        .fp_mode = .{
            .round_mode_32 = 0,
            .round_mode_16_64 = 0,
            .denorm_mode_32 = 3,
            .denorm_mode_16_64 = 3,
            .ieee_mode = true,
            .dx10_clamp = true,
        },
    };
    const r = try validateHsacoJson(a, FIXTURE_COMBINED_HSACO_JSON, smoke_contract, true, &.{"qs_asm_fixture_noop"});
    try std.testing.expectEqual(@as(usize, 1), r.metadata_note_count);
    try std.testing.expect(r.metadata_matched_entry);
    try std.testing.expectEqual(@as(u32, 16), r.kd.vgpr_count_hw);

    // Mutate each of the 6 cross-checked YAML metadata fields one at a time + duplicate `.name`;
    // every mutant must fail closed with `MetadataMismatch`.
    const mutants = [_]struct { old: []const u8, new: []const u8 }{
        .{ .old = ".symbol:         qs_common_smoke_bf16.kd", .new = ".symbol:         qs_common_smoke_bf16_wrong.kd" },
        .{ .old = ".group_segment_fixed_size: 256", .new = ".group_segment_fixed_size: 512" },
        .{ .old = ".private_segment_fixed_size: 0", .new = ".private_segment_fixed_size: 16" },
        .{ .old = ".kernarg_segment_size: 304", .new = ".kernarg_segment_size: 312" },
        .{ .old = ".wavefront_size: 32", .new = ".wavefront_size: 64" },
        .{ .old = ".vgpr_count:     12", .new = ".vgpr_count:     13" },
        .{ .old = ".name:           qs_common_smoke_identity_bf16", .new = ".name:           qs_common_smoke_bf16" },
    };
    for (mutants) |m| {
        const mutated = try replaceFirstAlloc(a, FIXTURE_COMBINED_HSACO_JSON, m.old, m.new);
        defer a.free(mutated);
        try std.testing.expectError(
            HsacoError.MetadataMismatch,
            validateHsacoJson(a, mutated, smoke_contract, true, &.{"qs_asm_fixture_noop"}),
        );
    }
}
