// SPDX-License-Identifier: Apache-2.0
//! Declarative single-owner HSACO claim tables, bit-range interpreter, and shared
//! AMDGPU dispatch input enums (#207, #443, #310).
//!
//! Invariant: a code object passes only if every bit the loader or dispatch path can
//! read is claimed by exactly one row of a claim table. Anything not claimed fails
//! closed as `UnclaimedField`.

const std = @import("std");

pub const KERNEL_DESCRIPTOR_BYTES: usize = 64;
pub const KERNEL_DESCRIPTOR_BITS: usize = KERNEL_DESCRIPTOR_BYTES * 8; // 512
pub const MAX_VGPR_COUNT: u32 = 512;
pub const MAX_EXTRA_ENTRIES: usize = 64;

/// Single-owner pinned `llvm-readobj` 19.1.1 flag list. Exported by `qs-kg-validate readobj-flags`
/// and consumed by `scripts/check-kernel-groups-aot.sh` so the validator owns its own input surface.
pub const READOBJ_FLAGS: []const []const u8 = &.{
    "--elf-output-style=JSON",
    "--file-headers",
    "--sections",
    "--section-data",
    "--symbols",
    "--dyn-symbols",
    "--program-headers",
    "--dynamic-table",
    "--relocations",
    "--hash-table",
    "--gnu-hash-table",
    "--notes",
};

/// Closed set of top-level keys required in every `llvm-readobj` JSON document produced with
/// `READOBJ_FLAGS`. Any missing key fails with `MissingReadobjSection`; any extra key fails
/// with `UnclaimedField`.
pub const REQUIRED_TOP_LEVEL_KEYS: []const []const u8 = &.{
    "FileSummary",
    "ElfHeader",
    "Sections",
    "ProgramHeaders",
    "DynamicSection",
    "Relocations",
    "Symbols",
    "DynamicSymbols",
    "HashTable",
    "GnuHashTable",
    "NoteSections",
};

pub const HsacoError = error{
    EmptyInput,
    MalformedJson,
    MissingReadobjSection,
    UnclaimedField,
    InvalidFormat,
    InvalidArchitecture,
    InvalidAbi,
    UnsupportedCodeObjectVersion,
    NotRelocatableObject,
    NotSharedObject,
    ChipMismatch,
    InvalidSectionHeader,
    InvalidProgramHeader,
    InvalidDynamicSection,
    InvalidHashTable,
    UnexpectedRelocation,
    UnexpectedUndefinedSymbol,
    MissingEntrySymbol,
    DuplicateEntrySymbol,
    InvalidEntrySymbol,
    EntryAlignmentMismatch,
    MissingDescriptorSymbol,
    DuplicateDescriptorSymbol,
    InvalidDescriptorSymbol,
    DescriptorAlignmentMismatch,
    MissingExtraEntrySymbol,
    MissingCppReference,
    CppReferenceMismatch,
    MissingRodataSection,
    UnclaimedRodataBytes,
    DescriptorOutOfBounds,
    EntryOffsetMismatch,
    LdsSizeMismatch,
    ScratchSizeMismatch,
    KernargSizeMismatch,
    VgprCountMismatch,
    WaveSizeMismatch,
    KernargAbiMismatch,
    SgprInputsMismatch,
    VgprInputsMismatch,
    FpModeMismatch,
    NonPreciseFpMode,
    ReservedKdBitsNonZero,
    KdRsrc1Mismatch,
    KdRsrc2Mismatch,
    KdRsrc3Mismatch,
    MetadataMismatch,
    MalformedFpModeSpec,
    MalformedSgprInputsSpec,
    MalformedVgprInputsSpec,
    MalformedContract,
    ContractNotFound,
    UnknownChip,
    UnsupportedWaveSize,
    DuplicateContractPath,
    DuplicateContractEntry,
    TooManyExtraEntries,
    OutOfMemory,
};

/// Declared AMDGPU hardware FP mode bits encoded in `amdhsa_kernel_descriptor_t.compute_pgm_rsrc1`.
/// Under `precise`, `isPreciseCompatible()` requires IEEE RNE rounding (`r32=0, r16=0`) and
/// full denormal preservation (`d32=3, d16=3`, no FTZ/DAZ). `FP16_OVFL` and all exception enables
/// are pinned to 0 in `KD_CLAIMS`.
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

/// Single-owner AMDGPU SGPR input vocabulary shared by `asm_contracts.tsv`, `KD_CLAIMS`, and
/// the RDNA dispatch path (#310).
/// User SGPR bits (`kernel_code_properties[6:0]`) determine `USER_SGPR_COUNT` by exact width sum
/// (`userSgprCount()` is `DERIVED`, never an independent contract column).
/// System SGPR bits map 1-to-1 to `compute_pgm_rsrc2[10:7]`.
pub const SgprInputs = struct {
    // User SGPRs (props[6:0]; private_seg_buf[0] and flat_scratch_init[5] must be 0 on GFX11).
    dispatch_ptr: bool = false, // props[1], 2 SGPRs
    queue_ptr: bool = false, // props[2], 2 SGPRs
    kernarg_ptr: bool = false, // props[3], 2 SGPRs
    dispatch_id: bool = false, // props[4], 2 SGPRs
    private_seg_size: bool = false, // props[6], 1 SGPR

    // System SGPRs (rsrc2[10:7]).
    wg_id_x: bool = false, // rsrc2[7]
    wg_id_y: bool = false, // rsrc2[8]
    wg_id_z: bool = false, // rsrc2[9]
    wg_info: bool = false, // rsrc2[10]

    pub fn eql(a: SgprInputs, b: SgprInputs) bool {
        return std.meta.eql(a, b);
    }

    /// Derived exact `compute_pgm_rsrc2.USER_SGPR_COUNT` (sum of widths of enabled user SGPRs).
    pub fn userSgprCount(self: SgprInputs) u5 {
        var n: u5 = 0;
        if (self.dispatch_ptr) n += 2;
        if (self.queue_ptr) n += 2;
        if (self.kernarg_ptr) n += 2;
        if (self.dispatch_id) n += 2;
        if (self.private_seg_size) n += 1;
        return n;
    }

    /// Parse comma-separated canonical SGPR input tokens (or `"none"`). Rejects duplicates and
    /// unknown tokens.
    pub fn parse(spec: []const u8) HsacoError!SgprInputs {
        if (spec.len == 0) return HsacoError.MalformedSgprInputsSpec;
        if (std.mem.eql(u8, spec, "none")) return .{};
        var out: SgprInputs = .{};
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |tok| {
            if (tok.len == 0) return HsacoError.MalformedSgprInputsSpec;
            if (std.mem.eql(u8, tok, "dispatch_ptr")) {
                if (out.dispatch_ptr) return HsacoError.MalformedSgprInputsSpec;
                out.dispatch_ptr = true;
            } else if (std.mem.eql(u8, tok, "queue_ptr")) {
                if (out.queue_ptr) return HsacoError.MalformedSgprInputsSpec;
                out.queue_ptr = true;
            } else if (std.mem.eql(u8, tok, "kernarg_ptr")) {
                if (out.kernarg_ptr) return HsacoError.MalformedSgprInputsSpec;
                out.kernarg_ptr = true;
            } else if (std.mem.eql(u8, tok, "dispatch_id")) {
                if (out.dispatch_id) return HsacoError.MalformedSgprInputsSpec;
                out.dispatch_id = true;
            } else if (std.mem.eql(u8, tok, "private_seg_size")) {
                if (out.private_seg_size) return HsacoError.MalformedSgprInputsSpec;
                out.private_seg_size = true;
            } else if (std.mem.eql(u8, tok, "wg_id_x")) {
                if (out.wg_id_x) return HsacoError.MalformedSgprInputsSpec;
                out.wg_id_x = true;
            } else if (std.mem.eql(u8, tok, "wg_id_y")) {
                if (out.wg_id_y) return HsacoError.MalformedSgprInputsSpec;
                out.wg_id_y = true;
            } else if (std.mem.eql(u8, tok, "wg_id_z")) {
                if (out.wg_id_z) return HsacoError.MalformedSgprInputsSpec;
                out.wg_id_z = true;
            } else if (std.mem.eql(u8, tok, "wg_info")) {
                if (out.wg_info) return HsacoError.MalformedSgprInputsSpec;
                out.wg_info = true;
            } else {
                return HsacoError.MalformedSgprInputsSpec;
            }
        }
        return out;
    }

    pub fn formatSpec(self: SgprInputs, buf: *[128]u8) []const u8 {
        var pos: usize = 0;
        const fields = .{
            .{ self.dispatch_ptr, "dispatch_ptr" },
            .{ self.queue_ptr, "queue_ptr" },
            .{ self.kernarg_ptr, "kernarg_ptr" },
            .{ self.dispatch_id, "dispatch_id" },
            .{ self.private_seg_size, "private_seg_size" },
            .{ self.wg_id_x, "wg_id_x" },
            .{ self.wg_id_y, "wg_id_y" },
            .{ self.wg_id_z, "wg_id_z" },
            .{ self.wg_info, "wg_info" },
        };
        inline for (fields) |f| {
            if (f[0]) {
                if (pos > 0) {
                    buf[pos] = ',';
                    pos += 1;
                }
                @memcpy(buf[pos .. pos + f[1].len], f[1]);
                pos += f[1].len;
            }
        }
        if (pos == 0) {
            @memcpy(buf[0..4], "none");
            return buf[0..4];
        }
        return buf[0..pos];
    }
};

/// Single-owner AMDGPU VGPR workitem-ID dimensions (`compute_pgm_rsrc2.ENABLE_VGPR_WORKITEM_ID [12:11]`),
/// shared by `asm_contracts.tsv`, `KD_CLAIMS`, and the RDNA dispatch path (#310).
pub const VgprWorkitemDims = enum(u2) {
    x = 0,
    xy = 1,
    xyz = 2,

    pub fn parse(spec: []const u8) HsacoError!VgprWorkitemDims {
        if (std.mem.eql(u8, spec, "x")) return .x;
        if (std.mem.eql(u8, spec, "xy")) return .xy;
        if (std.mem.eql(u8, spec, "xyz")) return .xyz;
        return HsacoError.MalformedVgprInputsSpec;
    }

    pub fn name(self: VgprWorkitemDims) []const u8 {
        return switch (self) {
            .x => "x",
            .xy => "xy",
            .xyz => "xyz",
        };
    }
};

/// Chip constants pinned to LLVM 19.1.1 for admitted AMDGPU targets.
/// A toolchain bump requires re-recording fixtures and updating these constants deliberately.
pub const ChipSpec = struct {
    name: []const u8,
    mach_name: []const u8,
    mach_value: u8,
    xnack_v4: u2,
    sramecc_v4: u2,
    generic_version: u8,
    /// Pinned LLVM 19.1.1 `compute_pgm_rsrc3.INST_PREF_SIZE` [9:4] for gfx1151.
    inst_pref_size: u6,
    /// Pinned `compute_pgm_rsrc1.WGP_MODE` [29] (also derived equal to metadata `.workgroup_processor_mode`).
    wgp_mode: u1,
    /// Pinned `compute_pgm_rsrc1.MEM_ORDERED` [30].
    mem_ordered: u1,
    /// Pinned `compute_pgm_rsrc1.FWD_PROGRESS` [31].
    fwd_progress: u1,
    /// Whether `compute_pgm_rsrc1` carries GFX11-style `IEEE_MODE` [23] and `DX10_CLAMP` [21]
    /// bits (true on GFX11 / `gfx1151` and CDNA3 / `gfx942`; false on GFX12 / `gfx1201`, where
    /// LLVM 19.1.1 reserves both bits to 0 and rejects `.amdhsa_ieee_mode` / `.amdhsa_dx10_clamp`).
    has_rsrc1_ieee_dx10: bool,
    /// Whether the target supports Wave32 (`true` on RDNA `gfx1151`/`gfx1201`; `false` on CDNA3
    /// `gfx942`, which is Wave64-only).
    supports_wave32: bool,
    /// Whether `compute_pgm_rsrc1.GRANULATED_WAVEFRONT_SGPR_COUNT` [9:6] encodes live 8-SGPR
    /// granules (`true` on CDNA3 `gfx942`; `false` on RDNA `gfx1151`/`gfx1201`, pinned to 0).
    has_sgpr_granule: bool,
    /// Whether `compute_pgm_rsrc3` [5:0] encodes CDNA `ACCUM_OFFSET` granules `(align4(vgprs)/4 - 1)`
    /// (`true` on CDNA3 `gfx942`; `false` on RDNA `gfx1151`/`gfx1201`, which use `INST_PREF_SIZE`).
    has_cdna_accum_offset: bool,
    /// Hardware upper bound on architectural SGPR count per wavefront (`106` on RDNA 3.5/4
    /// `gfx1151`/`gfx1201`; `104` on CDNA 3 `gfx942`). Single owner for both metadata and
    /// contract SGPR bounds (#1344).
    max_sgpr_count: u32,
    vgpr_granule_w32: u32,
    vgpr_granule_w64: u32,
};

pub const GFX1151_SPEC: ChipSpec = .{
    .name = "gfx1151",
    .mach_name = "EF_AMDGPU_MACH_AMDGCN_GFX1151",
    .mach_value = 0x4a,
    .xnack_v4 = 0,
    .sramecc_v4 = 0,
    .generic_version = 0,
    .inst_pref_size = 0,
    .wgp_mode = 1,
    .mem_ordered = 1,
    .fwd_progress = 0,
    .has_rsrc1_ieee_dx10 = true,
    .supports_wave32 = true,
    .has_sgpr_granule = false,
    .has_cdna_accum_offset = false,
    .max_sgpr_count = 106,
    .vgpr_granule_w32 = 8,
    .vgpr_granule_w64 = 4,
};

pub const GFX1201_SPEC: ChipSpec = .{
    .name = "gfx1201",
    .mach_name = "EF_AMDGPU_MACH_AMDGCN_GFX1201",
    .mach_value = 0x4e,
    .xnack_v4 = 0,
    .sramecc_v4 = 0,
    .generic_version = 0,
    .inst_pref_size = 0,
    .wgp_mode = 1,
    .mem_ordered = 1,
    .fwd_progress = 0,
    .has_rsrc1_ieee_dx10 = false,
    .supports_wave32 = true,
    .has_sgpr_granule = false,
    .has_cdna_accum_offset = false,
    .max_sgpr_count = 106,
    .vgpr_granule_w32 = 8,
    .vgpr_granule_w64 = 4,
};

pub const GFX942_SPEC: ChipSpec = .{
    .name = "gfx942",
    .mach_name = "EF_AMDGPU_MACH_AMDGCN_GFX942",
    .mach_value = 0x4c,
    .xnack_v4 = 1,
    .sramecc_v4 = 1,
    .generic_version = 0,
    .inst_pref_size = 0,
    .wgp_mode = 0,
    .mem_ordered = 0,
    .fwd_progress = 0,
    .has_rsrc1_ieee_dx10 = true,
    .supports_wave32 = false,
    .has_sgpr_granule = true,
    .has_cdna_accum_offset = true,
    .max_sgpr_count = 104,
    .vgpr_granule_w32 = 0,
    .vgpr_granule_w64 = 8,
};

pub fn lookupChipSpec(chip: []const u8) HsacoError!ChipSpec {
    if (std.mem.eql(u8, chip, "gfx1151")) return GFX1151_SPEC;
    if (std.mem.eql(u8, chip, "gfx1201")) return GFX1201_SPEC;
    if (std.mem.eql(u8, chip, "gfx942")) return GFX942_SPEC;
    return HsacoError.UnknownChip;
}

/// Bit-range claim row for `ElfHeader.Flags.Value` (32 bits total).
pub const EflagsRule = enum {
    chip_mach,
    chip_xnack,
    chip_sramecc,
    zero,
    chip_generic_version,
};

pub const EflagsBitClaim = struct {
    name: []const u8,
    bit_offset: u6,
    bit_width: u6,
    rule: EflagsRule,
    err: HsacoError,
};

/// Single-owner claim table covering all 32 bits of ELF `e_flags`.
pub const EFLAGS_CLAIMS: []const EflagsBitClaim = &.{
    .{ .name = "EF_AMDGPU_MACH", .bit_offset = 0, .bit_width = 8, .rule = .chip_mach, .err = HsacoError.ChipMismatch },
    .{ .name = "EF_AMDGPU_FEATURE_XNACK_V4", .bit_offset = 8, .bit_width = 2, .rule = .chip_xnack, .err = HsacoError.ChipMismatch },
    .{ .name = "EF_AMDGPU_FEATURE_SRAMECC_V4", .bit_offset = 10, .bit_width = 2, .rule = .chip_sramecc, .err = HsacoError.ChipMismatch },
    .{ .name = "EF_AMDGPU_RESERVED_23_12", .bit_offset = 12, .bit_width = 12, .rule = .zero, .err = HsacoError.ChipMismatch },
    .{ .name = "EF_AMDGPU_GENERIC_VERSION_V", .bit_offset = 24, .bit_width = 8, .rule = .chip_generic_version, .err = HsacoError.ChipMismatch },
};

/// Bit-range claim row for the 64-byte (512-bit) `amdhsa_kernel_descriptor_t`.
pub const KdRule = enum {
    zero,
    eq_lds_bytes,
    eq_kernarg_bytes,
    derived_entry_offset,
    rsrc3_lo4,
    rsrc3_mid2,
    rsrc3_hi4,
    eq_vgpr_granule,
    eq_sgpr_granule,
    eq_fp_round32,
    eq_fp_round16_64,
    eq_fp_denorm32,
    eq_fp_denorm16_64,
    eq_fp_dx10_clamp,
    eq_fp_ieee_mode,
    chip_wgp_mode,
    chip_mem_ordered,
    chip_fwd_progress,
    derived_user_sgpr_count,
    eq_sgpr_wg_id_x,
    eq_sgpr_wg_id_y,
    eq_sgpr_wg_id_z,
    eq_sgpr_wg_info,
    eq_vgpr_workitem_id,
    eq_prop_dispatch_ptr,
    eq_prop_queue_ptr,
    eq_prop_kernarg_ptr,
    eq_prop_dispatch_id,
    eq_prop_private_seg_size,
    eq_wavefront_size32,
};

pub const KdBitClaim = struct {
    name: []const u8,
    bit_offset: u16,
    bit_width: u16,
    rule: KdRule,
    err: HsacoError,
};

/// Single-owner claim table covering all 512 bits of `amdhsa_kernel_descriptor_t` (bytes 0..64).
/// Comptime asserted below: exact `[0..512)` partition with zero gaps and zero overlaps.
pub const KD_CLAIMS: []const KdBitClaim = &.{
    // 0x00..0x0F
    .{ .name = "group_segment_fixed_size", .bit_offset = 0, .bit_width = 32, .rule = .eq_lds_bytes, .err = HsacoError.LdsSizeMismatch },
    .{ .name = "private_segment_fixed_size", .bit_offset = 32, .bit_width = 32, .rule = .zero, .err = HsacoError.ScratchSizeMismatch },
    .{ .name = "kernarg_size", .bit_offset = 64, .bit_width = 32, .rule = .eq_kernarg_bytes, .err = HsacoError.KernargSizeMismatch },
    .{ .name = "reserved0", .bit_offset = 96, .bit_width = 32, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    // 0x10..0x17
    .{ .name = "kernel_code_entry_byte_offset", .bit_offset = 128, .bit_width = 64, .rule = .derived_entry_offset, .err = HsacoError.EntryOffsetMismatch },
    // 0x18..0x2B (20 bytes = 160 bits, split into 64+64+32 for u64 extraction)
    .{ .name = "reserved1_lo", .bit_offset = 192, .bit_width = 64, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    .{ .name = "reserved1_mid", .bit_offset = 256, .bit_width = 64, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    .{ .name = "reserved1_hi", .bit_offset = 320, .bit_width = 32, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    // 0x2C..0x2F: compute_pgm_rsrc3 (bits 352..384)
    .{ .name = "rsrc3.SHARED_VGPR_OR_ACCUM_LO4", .bit_offset = 352, .bit_width = 4, .rule = .rsrc3_lo4, .err = HsacoError.KdRsrc3Mismatch },
    .{ .name = "rsrc3.INST_PREF_LO2_OR_ACCUM_HI2", .bit_offset = 356, .bit_width = 2, .rule = .rsrc3_mid2, .err = HsacoError.KdRsrc3Mismatch },
    .{ .name = "rsrc3.INST_PREF_HI4", .bit_offset = 358, .bit_width = 4, .rule = .rsrc3_hi4, .err = HsacoError.KdRsrc3Mismatch },
    .{ .name = "rsrc3.TRAP_ON_START", .bit_offset = 362, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc3Mismatch },
    .{ .name = "rsrc3.TRAP_ON_END", .bit_offset = 363, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc3Mismatch },
    .{ .name = "rsrc3.RESERVED_30_12", .bit_offset = 364, .bit_width = 19, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    .{ .name = "rsrc3.IMAGE_OP", .bit_offset = 383, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc3Mismatch },
    // 0x30..0x33: compute_pgm_rsrc1 (bits 384..416)
    .{ .name = "rsrc1.GRANULATED_WORKITEM_VGPR_COUNT", .bit_offset = 384, .bit_width = 6, .rule = .eq_vgpr_granule, .err = HsacoError.VgprCountMismatch },
    .{ .name = "rsrc1.GRANULATED_WAVEFRONT_SGPR_COUNT", .bit_offset = 390, .bit_width = 4, .rule = .eq_sgpr_granule, .err = HsacoError.KdRsrc1Mismatch },
    .{ .name = "rsrc1.PRIORITY", .bit_offset = 394, .bit_width = 2, .rule = .zero, .err = HsacoError.KdRsrc1Mismatch },
    .{ .name = "rsrc1.FLOAT_ROUND_MODE_32", .bit_offset = 396, .bit_width = 2, .rule = .eq_fp_round32, .err = HsacoError.FpModeMismatch },
    .{ .name = "rsrc1.FLOAT_ROUND_MODE_16_64", .bit_offset = 398, .bit_width = 2, .rule = .eq_fp_round16_64, .err = HsacoError.FpModeMismatch },
    .{ .name = "rsrc1.FLOAT_DENORM_MODE_32", .bit_offset = 400, .bit_width = 2, .rule = .eq_fp_denorm32, .err = HsacoError.FpModeMismatch },
    .{ .name = "rsrc1.FLOAT_DENORM_MODE_16_64", .bit_offset = 402, .bit_width = 2, .rule = .eq_fp_denorm16_64, .err = HsacoError.FpModeMismatch },
    .{ .name = "rsrc1.PRIV", .bit_offset = 404, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc1Mismatch },
    .{ .name = "rsrc1.ENABLE_DX10_CLAMP", .bit_offset = 405, .bit_width = 1, .rule = .eq_fp_dx10_clamp, .err = HsacoError.FpModeMismatch },
    .{ .name = "rsrc1.DEBUG_MODE", .bit_offset = 406, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc1Mismatch },
    .{ .name = "rsrc1.ENABLE_IEEE_MODE", .bit_offset = 407, .bit_width = 1, .rule = .eq_fp_ieee_mode, .err = HsacoError.FpModeMismatch },
    .{ .name = "rsrc1.BULKY", .bit_offset = 408, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc1Mismatch },
    .{ .name = "rsrc1.CDBG_USER", .bit_offset = 409, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc1Mismatch },
    .{ .name = "rsrc1.FP16_OVFL", .bit_offset = 410, .bit_width = 1, .rule = .zero, .err = HsacoError.FpModeMismatch },
    .{ .name = "rsrc1.RESERVED_28_27", .bit_offset = 411, .bit_width = 2, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    .{ .name = "rsrc1.WGP_MODE", .bit_offset = 413, .bit_width = 1, .rule = .chip_wgp_mode, .err = HsacoError.KdRsrc1Mismatch },
    .{ .name = "rsrc1.MEM_ORDERED", .bit_offset = 414, .bit_width = 1, .rule = .chip_mem_ordered, .err = HsacoError.KdRsrc1Mismatch },
    .{ .name = "rsrc1.FWD_PROGRESS", .bit_offset = 415, .bit_width = 1, .rule = .chip_fwd_progress, .err = HsacoError.KdRsrc1Mismatch },
    // 0x34..0x37: compute_pgm_rsrc2 (bits 416..448)
    .{ .name = "rsrc2.ENABLE_PRIVATE_SEGMENT", .bit_offset = 416, .bit_width = 1, .rule = .zero, .err = HsacoError.ScratchSizeMismatch },
    .{ .name = "rsrc2.USER_SGPR_COUNT", .bit_offset = 417, .bit_width = 5, .rule = .derived_user_sgpr_count, .err = HsacoError.KernargAbiMismatch },
    .{ .name = "rsrc2.ENABLE_TRAP_HANDLER", .bit_offset = 422, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc2Mismatch },
    .{ .name = "rsrc2.ENABLE_SGPR_WORKGROUP_ID_X", .bit_offset = 423, .bit_width = 1, .rule = .eq_sgpr_wg_id_x, .err = HsacoError.SgprInputsMismatch },
    .{ .name = "rsrc2.ENABLE_SGPR_WORKGROUP_ID_Y", .bit_offset = 424, .bit_width = 1, .rule = .eq_sgpr_wg_id_y, .err = HsacoError.SgprInputsMismatch },
    .{ .name = "rsrc2.ENABLE_SGPR_WORKGROUP_ID_Z", .bit_offset = 425, .bit_width = 1, .rule = .eq_sgpr_wg_id_z, .err = HsacoError.SgprInputsMismatch },
    .{ .name = "rsrc2.ENABLE_SGPR_WORKGROUP_INFO", .bit_offset = 426, .bit_width = 1, .rule = .eq_sgpr_wg_info, .err = HsacoError.SgprInputsMismatch },
    .{ .name = "rsrc2.ENABLE_VGPR_WORKITEM_ID", .bit_offset = 427, .bit_width = 2, .rule = .eq_vgpr_workitem_id, .err = HsacoError.VgprInputsMismatch },
    .{ .name = "rsrc2.ENABLE_EXCEPTION_ADDRESS_WATCH", .bit_offset = 429, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc2Mismatch },
    .{ .name = "rsrc2.ENABLE_EXCEPTION_MEMORY", .bit_offset = 430, .bit_width = 1, .rule = .zero, .err = HsacoError.KdRsrc2Mismatch },
    .{ .name = "rsrc2.GRANULATED_LDS_SIZE", .bit_offset = 431, .bit_width = 9, .rule = .zero, .err = HsacoError.KdRsrc2Mismatch },
    .{ .name = "rsrc2.EXCEPTION_ENABLES", .bit_offset = 440, .bit_width = 7, .rule = .zero, .err = HsacoError.FpModeMismatch },
    .{ .name = "rsrc2.RESERVED0", .bit_offset = 447, .bit_width = 1, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    // 0x38..0x39: kernel_code_properties (bits 448..464)
    .{ .name = "props.ENABLE_SGPR_PRIVATE_SEGMENT_BUFFER", .bit_offset = 448, .bit_width = 1, .rule = .zero, .err = HsacoError.KernargAbiMismatch },
    .{ .name = "props.ENABLE_SGPR_DISPATCH_PTR", .bit_offset = 449, .bit_width = 1, .rule = .eq_prop_dispatch_ptr, .err = HsacoError.KernargAbiMismatch },
    .{ .name = "props.ENABLE_SGPR_QUEUE_PTR", .bit_offset = 450, .bit_width = 1, .rule = .eq_prop_queue_ptr, .err = HsacoError.KernargAbiMismatch },
    .{ .name = "props.ENABLE_SGPR_KERNARG_SEGMENT_PTR", .bit_offset = 451, .bit_width = 1, .rule = .eq_prop_kernarg_ptr, .err = HsacoError.KernargAbiMismatch },
    .{ .name = "props.ENABLE_SGPR_DISPATCH_ID", .bit_offset = 452, .bit_width = 1, .rule = .eq_prop_dispatch_id, .err = HsacoError.KernargAbiMismatch },
    .{ .name = "props.ENABLE_SGPR_FLAT_SCRATCH_INIT", .bit_offset = 453, .bit_width = 1, .rule = .zero, .err = HsacoError.KernargAbiMismatch },
    .{ .name = "props.ENABLE_SGPR_PRIVATE_SEGMENT_SIZE", .bit_offset = 454, .bit_width = 1, .rule = .eq_prop_private_seg_size, .err = HsacoError.KernargAbiMismatch },
    .{ .name = "props.RESERVED0", .bit_offset = 455, .bit_width = 3, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    .{ .name = "props.ENABLE_WAVEFRONT_SIZE32", .bit_offset = 458, .bit_width = 1, .rule = .eq_wavefront_size32, .err = HsacoError.WaveSizeMismatch },
    .{ .name = "props.USES_DYNAMIC_STACK", .bit_offset = 459, .bit_width = 1, .rule = .zero, .err = HsacoError.ScratchSizeMismatch },
    .{ .name = "props.RESERVED1", .bit_offset = 460, .bit_width = 4, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    // 0x3A..0x3F: kernarg_preload + reserved3 (bits 464..512)
    .{ .name = "kernarg_preload", .bit_offset = 464, .bit_width = 16, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
    .{ .name = "reserved3", .bit_offset = 480, .bit_width = 32, .rule = .zero, .err = HsacoError.ReservedKdBitsNonZero },
};

/// Scope of a documented `FREE(reason)` JSON leaf claim.
pub const FreeLeafScope = enum {
    any,
    et_rel_only,
    et_dyn_only,
};

/// Single-owner matcher for a `FREE(reason)` JSON leaf in `llvm-readobj` output.
pub const FreeLeafMatcher = union(enum) {
    /// Exact JSON leaf path match (e.g. `"FileSummary.File"`).
    exact: []const u8,
    /// `Sections[<section>].Offset`.
    section_offset: []const u8,
    /// `Sections[<section>].SectionData.Bytes[<idx>]` for every `<idx> >= min_index`.
    section_bytes_from: struct {
        section: []const u8,
        min_index: usize = 0,
    },
    /// `Sections[.rodata].Section.SectionData.Bytes[<idx>]` where `<idx> % 64 == byte_in_kd`.
    rodata_kd_byte: usize,
};

/// Documented `FREE(reason)` JSON leaf categories that cannot alter kernel or loader behavior.
/// Single owner: the exhaustive JSON leaf-mutation test queries `matchFreeLeafClaim` directly
/// with zero duplicate predicate logic.
pub const FreeLeafClaim = struct {
    pattern: []const u8,
    scope: FreeLeafScope = .any,
    matcher: FreeLeafMatcher,
    reason: []const u8,

    pub fn matches(self: FreeLeafClaim, path: []const u8, is_relobj: bool) bool {
        switch (self.scope) {
            .any => {},
            .et_rel_only => if (!is_relobj) return false,
            .et_dyn_only => if (is_relobj) return false,
        }
        switch (self.matcher) {
            .exact => |p| return std.mem.eql(u8, path, p),
            .section_offset => |sec| {
                if (!std.mem.startsWith(u8, path, "Sections[")) return false;
                if (!std.mem.endsWith(u8, path, "].Section.Offset")) return false;
                const mid = path["Sections[".len .. path.len - "].Section.Offset".len];
                return std.mem.eql(u8, mid, sec);
            },
            .section_bytes_from => |sb| {
                if (!std.mem.startsWith(u8, path, "Sections[")) return false;
                const rest = path["Sections[".len..];
                if (!std.mem.startsWith(u8, rest, sb.section)) return false;
                const after_sec = rest[sb.section.len..];
                const prefix = "].Section.SectionData.Bytes[";
                if (!std.mem.startsWith(u8, after_sec, prefix)) return false;
                if (!std.mem.endsWith(u8, after_sec, "]")) return false;
                const idx_str = after_sec[prefix.len .. after_sec.len - 1];
                const idx = std.fmt.parseInt(usize, idx_str, 10) catch return false;
                return idx >= sb.min_index;
            },
            .rodata_kd_byte => |byte_in_kd| {
                const prefix = "Sections[.rodata].Section.SectionData.Bytes[";
                if (!std.mem.startsWith(u8, path, prefix)) return false;
                if (!std.mem.endsWith(u8, path, "]")) return false;
                const idx_str = path[prefix.len .. path.len - 1];
                const idx = std.fmt.parseInt(usize, idx_str, 10) catch return false;
                return (idx % KERNEL_DESCRIPTOR_BYTES) == byte_in_kd;
            },
        }
    }
};

pub const FREE_LEAF_CLAIMS: []const FreeLeafClaim = &.{
    .{
        .pattern = "FileSummary.File",
        .matcher = .{ .exact = "FileSummary.File" },
        .reason = "input filename / <stdin>; no contract or loader meaning",
    },
    .{
        .pattern = "ElfHeader.SectionHeaderOffset",
        .matcher = .{ .exact = "ElfHeader.SectionHeaderOffset" },
        .reason = "section header table file offset; loader maps via program headers only",
    },
    // Raw SectionData.Bytes for code / non-ALLOC metadata / tables decoded into structured top-level JSON.
    // Note: `.rodata`, `.shstrtab`, `.strtab`, `.dynstr`, and `.note[0..20]` are NEVER free.
    .{
        .pattern = "Sections[.text].Section.SectionData.Bytes[*]",
        .matcher = .{ .section_bytes_from = .{ .section = ".text" } },
        .reason = "kernel ISA code bytes; no contract digest, verified by hardware parity",
    },
    .{
        .pattern = "Sections[.comment].Section.SectionData.Bytes[*]",
        .matcher = .{ .section_bytes_from = .{ .section = ".comment" } },
        .reason = "non-ALLOC toolchain identification bytes",
    },
    .{
        .pattern = "Sections[.AMDGPU.csdata].Section.SectionData.Bytes[*]",
        .matcher = .{ .section_bytes_from = .{ .section = ".AMDGPU.csdata" } },
        .reason = "non-ALLOC empty csdata section",
    },
    .{
        .pattern = "Sections[.note.GNU-stack].Section.SectionData.Bytes[*]",
        .scope = .et_rel_only,
        .matcher = .{ .section_bytes_from = .{ .section = ".note.GNU-stack" } },
        .reason = "ET_REL non-ALLOC empty stack-note section",
    },
    .{
        .pattern = "Sections[.llvm_addrsig].Section.SectionData.Bytes[*]",
        .scope = .et_rel_only,
        .matcher = .{ .section_bytes_from = .{ .section = ".llvm_addrsig" } },
        .reason = "ET_REL SHF_EXCLUDE address-significance metadata",
    },
    .{
        .pattern = "Sections[.symtab].Section.SectionData.Bytes[*]",
        .matcher = .{ .section_bytes_from = .{ .section = ".symtab" } },
        .reason = "raw table bytes already decoded into claimed Symbols[]",
    },
    .{
        .pattern = "Sections[.dynsym].Section.SectionData.Bytes[*]",
        .scope = .et_dyn_only,
        .matcher = .{ .section_bytes_from = .{ .section = ".dynsym" } },
        .reason = "raw table bytes already decoded into claimed DynamicSymbols[]",
    },
    .{
        .pattern = "Sections[.hash].Section.SectionData.Bytes[*]",
        .scope = .et_dyn_only,
        .matcher = .{ .section_bytes_from = .{ .section = ".hash" } },
        .reason = "raw table bytes already decoded into claimed HashTable",
    },
    .{
        .pattern = "Sections[.gnu.hash].Section.SectionData.Bytes[*]",
        .scope = .et_dyn_only,
        .matcher = .{ .section_bytes_from = .{ .section = ".gnu.hash" } },
        .reason = "raw table bytes already decoded into claimed GnuHashTable",
    },
    .{
        .pattern = "Sections[.dynamic].Section.SectionData.Bytes[*]",
        .scope = .et_dyn_only,
        .matcher = .{ .section_bytes_from = .{ .section = ".dynamic" } },
        .reason = "raw table bytes already decoded into claimed DynamicSection[]",
    },
    .{
        .pattern = "Sections[.rela.rodata].Section.SectionData.Bytes[*]",
        .scope = .et_rel_only,
        .matcher = .{ .section_bytes_from = .{ .section = ".rela.rodata" } },
        .reason = "ET_REL raw reloc bytes already decoded into claimed Relocations[]",
    },
    .{
        .pattern = "Sections[.note].Section.SectionData.Bytes[20..]",
        .matcher = .{ .section_bytes_from = .{ .section = ".note", .min_index = 20 } },
        .reason = "raw msgpack payload bytes already decoded into claimed NoteSections (header 0..12 and owner 12..20 are checked)",
    },
    // Non-ALLOC section file offsets (not mapped by PT_LOAD).
    .{
        .pattern = "Sections[.comment].Section.Offset",
        .matcher = .{ .section_offset = ".comment" },
        .reason = "file offset of non-ALLOC section not mapped by PT_LOAD",
    },
    .{
        .pattern = "Sections[.symtab].Section.Offset",
        .matcher = .{ .section_offset = ".symtab" },
        .reason = "file offset of non-ALLOC section not mapped by PT_LOAD",
    },
    .{
        .pattern = "Sections[.strtab].Section.Offset",
        .matcher = .{ .section_offset = ".strtab" },
        .reason = "file offset of non-ALLOC section not mapped by PT_LOAD",
    },
    .{
        .pattern = "Sections[.shstrtab].Section.Offset",
        .matcher = .{ .section_offset = ".shstrtab" },
        .reason = "file offset of non-ALLOC section not mapped by PT_LOAD",
    },
    .{
        .pattern = "Sections[.AMDGPU.csdata].Section.Offset",
        .matcher = .{ .section_offset = ".AMDGPU.csdata" },
        .reason = "file offset of non-ALLOC section not mapped by PT_LOAD",
    },
    .{
        .pattern = "Sections[.note.GNU-stack].Section.Offset",
        .scope = .et_rel_only,
        .matcher = .{ .section_offset = ".note.GNU-stack" },
        .reason = "file offset of ET_REL non-ALLOC section",
    },
    .{
        .pattern = "Sections[.llvm_addrsig].Section.Offset",
        .scope = .et_rel_only,
        .matcher = .{ .section_offset = ".llvm_addrsig" },
        .reason = "file offset of ET_REL SHF_EXCLUDE section",
    },
    .{
        .pattern = "Sections[.rela.rodata].Section.Offset",
        .scope = .et_rel_only,
        .matcher = .{ .section_offset = ".rela.rodata" },
        .reason = "file offset of ET_REL relocation section",
    },
    // ET_REL-only ALLOC section file offsets (no PT_LOAD in ET_REL; checked against PT_LOAD in ET_DYN).
    .{
        .pattern = "Sections[.text].Section.Offset",
        .scope = .et_rel_only,
        .matcher = .{ .section_offset = ".text" },
        .reason = "ET_REL-only file offset (no PT_LOAD; ET_DYN checks exact PT_LOAD mapping)",
    },
    .{
        .pattern = "Sections[.rodata].Section.Offset",
        .scope = .et_rel_only,
        .matcher = .{ .section_offset = ".rodata" },
        .reason = "ET_REL-only file offset (no PT_LOAD; ET_DYN checks exact PT_LOAD mapping)",
    },
    .{
        .pattern = "Sections[.bss].Section.Offset",
        .scope = .et_rel_only,
        .matcher = .{ .section_offset = ".bss" },
        .reason = "ET_REL-only file offset (no PT_LOAD; ET_DYN checks exact PT_LOAD mapping)",
    },
    // Piece 1b: ET_REL-only C++ codegen compiler-chosen rsrc2[8..15] byte (`wg_id_y/z`, `wg_info`, `workitem-id as emitted`).
    // Bits 13..15==0 and workitem_id!=3 are still checked in ET_REL; all 64 `.kd` bytes are locked bit-for-bit in combined ET_DYN.
    .{
        .pattern = "Sections[.rodata].Section.SectionData.Bytes[64*k+53]",
        .scope = .et_rel_only,
        .matcher = .{ .rodata_kd_byte = 53 },
        .reason = "Piece 1b ET_REL-only C++ codegen rsrc2[8..15] (compiler-chosen wg_id_y/z, wg_info, workitem-id as emitted; locked bit-for-bit in combined ET_DYN)",
    },
};

/// Single-owner lookup into `FREE_LEAF_CLAIMS`. Returns the matching claim row if `path`
/// is documented FREE for `is_relobj`, or `null` if the leaf MUST fail validation when mutated.
pub fn matchFreeLeafClaim(path: []const u8, is_relobj: bool) ?*const FreeLeafClaim {
    for (FREE_LEAF_CLAIMS) |*claim| {
        if (claim.matches(path, is_relobj)) return claim;
    }
    return null;
}

comptime {
    // Completeness proof for EFLAGS_CLAIMS: exact [0..32) partition, zero gaps, zero overlaps.
    var epos: u16 = 0;
    for (EFLAGS_CLAIMS) |c| {
        if (c.bit_width == 0 or c.bit_width > 32) @compileError("invalid EFLAGS_CLAIMS bit_width");
        if (c.bit_offset != epos) @compileError("gap or overlap in EFLAGS_CLAIMS at " ++ c.name);
        epos += c.bit_width;
    }
    if (epos != 32) @compileError("EFLAGS_CLAIMS does not cover exactly 32 bits");

    // Completeness proof for KD_CLAIMS: exact [0..512) partition, zero gaps, zero overlaps.
    var kpos: u16 = 0;
    for (KD_CLAIMS) |c| {
        if (c.bit_width == 0 or c.bit_width > 64) @compileError("invalid KD_CLAIMS bit_width");
        if (c.bit_offset != kpos) @compileError("gap or overlap in KD_CLAIMS at " ++ c.name);
        kpos += c.bit_width;
    }
    if (kpos != KERNEL_DESCRIPTOR_BITS) @compileError("KD_CLAIMS does not cover exactly 512 bits");
}

/// Extract `bit_width` bits (1..64) starting at `bit_offset` (0..511) from a 64-byte little-endian buffer.
pub fn extractBitsLe(bytes: *const [KERNEL_DESCRIPTOR_BYTES]u8, bit_offset: u16, bit_width: u16) u64 {
    std.debug.assert(bit_width >= 1 and bit_width <= 64);
    std.debug.assert(@as(usize, bit_offset) + @as(usize, bit_width) <= KERNEL_DESCRIPTOR_BITS);
    var acc: u64 = 0;
    var i: u16 = 0;
    while (i < bit_width) : (i += 1) {
        const pos = bit_offset + i;
        const byte_val = bytes[pos >> 3];
        const bit: u64 = (byte_val >> @intCast(pos & 7)) & 1;
        acc |= bit << @intCast(i);
    }
    return acc;
}

/// Interpreter for `EFLAGS_CLAIMS`: verifies every single bit of `e_flags` against `chip`.
pub fn evalEflagsClaims(e_flags: u32, chip: ChipSpec) HsacoError!void {
    for (EFLAGS_CLAIMS) |claim| {
        const shift: u5 = @intCast(claim.bit_offset);
        const mask: u32 = if (claim.bit_width == 32) 0xFFFF_FFFF else (@as(u32, 1) << @intCast(claim.bit_width)) - 1;
        const got: u32 = (e_flags >> shift) & mask;
        const want: u32 = switch (claim.rule) {
            .chip_mach => chip.mach_value,
            .chip_xnack => chip.xnack_v4,
            .chip_sramecc => chip.sramecc_v4,
            .zero => 0,
            .chip_generic_version => chip.generic_version,
        };
        if (got != want) return claim.err;
    }
}

/// Expected values for evaluating `KD_CLAIMS` on a 64-byte kernel descriptor.
pub const KdExpectation = struct {
    chip: ChipSpec,
    require_precise: bool,
    /// When `expected_entry_offset` is null, this is an ET_REL object (offset must be 0;
    /// `.rela.rodata` carries the `R_AMDGPU_REL64` relocation).
    expected_entry_offset: ?i64,
    lds_bytes: u32,
    kernarg_bytes: u32,
    vgpr_granule: u6,
    sgpr_granule: u4 = 0,
    accum_offset_granule: u6 = 0,
    wave_size: u32,
    fp_mode: FpModeContract,
    sgpr_inputs: SgprInputs,
    vgpr_inputs: VgprWorkitemDims,
};

/// Decoded kernel descriptor fields produced only after `evalKdClaims` verifies all 512 bits.
pub const DecodedKernelDescriptor = struct {
    group_segment_fixed_size: u32,
    private_segment_fixed_size: u32,
    kernarg_size: u32,
    kernel_code_entry_byte_offset: i64,
    vgpr_granule: u6,
    sgpr_granule: u4,
    accum_offset_granule: u6,
    vgpr_count_hw: u32,
    fp_mode: FpModeContract,
    sgpr_inputs: SgprInputs,
    vgpr_inputs: VgprWorkitemDims,
    user_sgpr_count: u5,
    enable_wavefront_size32: bool,
    wgp_mode: u1,
    uses_dynamic_stack: bool,
};

/// Interpreter for `KD_CLAIMS`: walks all 512 bits in table order and returns the verified
/// `DecodedKernelDescriptor`, failing closed on the first mismatched bit range.
pub fn evalKdClaims(
    kd_bytes: *const [KERNEL_DESCRIPTOR_BYTES]u8,
    exp: KdExpectation,
) HsacoError!DecodedKernelDescriptor {
    if (exp.wave_size != 32 and exp.wave_size != 64) return HsacoError.UnsupportedWaveSize;
    if (exp.wave_size == 32 and !exp.chip.supports_wave32) return HsacoError.UnsupportedWaveSize;
    if (exp.require_precise and !exp.fp_mode.isPreciseCompatible()) {
        return HsacoError.NonPreciseFpMode;
    }
    if (!exp.chip.has_rsrc1_ieee_dx10 and (exp.fp_mode.ieee_mode or exp.fp_mode.dx10_clamp)) {
        return HsacoError.FpModeMismatch;
    }
    if (!exp.chip.has_sgpr_granule and exp.sgpr_granule != 0) {
        return HsacoError.KdRsrc1Mismatch;
    }
    if (exp.chip.has_sgpr_granule) {
        const max_sgpr_gran: u32 = (std.mem.alignForward(u32, exp.chip.max_sgpr_count, 8) / 8) - 1;
        if (exp.sgpr_granule > max_sgpr_gran) return HsacoError.KdRsrc1Mismatch;
    }
    if (!exp.chip.has_cdna_accum_offset and exp.accum_offset_granule != 0) {
        return HsacoError.KdRsrc3Mismatch;
    }
    if (exp.kernarg_bytes > 0 and !exp.sgpr_inputs.kernarg_ptr) {
        return HsacoError.KernargAbiMismatch;
    }

    for (KD_CLAIMS) |claim| {
        const got = extractBitsLe(kd_bytes, claim.bit_offset, claim.bit_width);
        const want: u64 = switch (claim.rule) {
            .zero => 0,
            .eq_lds_bytes => exp.lds_bytes,
            .eq_kernarg_bytes => exp.kernarg_bytes,
            .derived_entry_offset => if (exp.expected_entry_offset) |eo| @bitCast(eo) else 0,
            .rsrc3_lo4 => if (exp.chip.has_cdna_accum_offset) (exp.accum_offset_granule & 0xf) else 0,
            .rsrc3_mid2 => if (exp.chip.has_cdna_accum_offset) (exp.accum_offset_granule >> 4) else (exp.chip.inst_pref_size & 0x3),
            .rsrc3_hi4 => if (exp.chip.has_cdna_accum_offset) 0 else (exp.chip.inst_pref_size >> 2),
            .eq_vgpr_granule => exp.vgpr_granule,
            .eq_sgpr_granule => if (exp.chip.has_sgpr_granule) exp.sgpr_granule else 0,
            .eq_fp_round32 => exp.fp_mode.round_mode_32,
            .eq_fp_round16_64 => exp.fp_mode.round_mode_16_64,
            .eq_fp_denorm32 => exp.fp_mode.denorm_mode_32,
            .eq_fp_denorm16_64 => exp.fp_mode.denorm_mode_16_64,
            .eq_fp_dx10_clamp => @intFromBool(exp.fp_mode.dx10_clamp),
            .eq_fp_ieee_mode => @intFromBool(exp.fp_mode.ieee_mode),
            .chip_wgp_mode => exp.chip.wgp_mode,
            .chip_mem_ordered => exp.chip.mem_ordered,
            .chip_fwd_progress => exp.chip.fwd_progress,
            .derived_user_sgpr_count => exp.sgpr_inputs.userSgprCount(),
            .eq_sgpr_wg_id_x => @intFromBool(exp.sgpr_inputs.wg_id_x),
            .eq_sgpr_wg_id_y => @intFromBool(exp.sgpr_inputs.wg_id_y),
            .eq_sgpr_wg_id_z => @intFromBool(exp.sgpr_inputs.wg_id_z),
            .eq_sgpr_wg_info => @intFromBool(exp.sgpr_inputs.wg_info),
            .eq_vgpr_workitem_id => @backingInt(exp.vgpr_inputs),
            .eq_prop_dispatch_ptr => @intFromBool(exp.sgpr_inputs.dispatch_ptr),
            .eq_prop_queue_ptr => @intFromBool(exp.sgpr_inputs.queue_ptr),
            .eq_prop_kernarg_ptr => @intFromBool(exp.sgpr_inputs.kernarg_ptr),
            .eq_prop_dispatch_id => @intFromBool(exp.sgpr_inputs.dispatch_id),
            .eq_prop_private_seg_size => @intFromBool(exp.sgpr_inputs.private_seg_size),
            .eq_wavefront_size32 => @intFromBool(exp.wave_size == 32),
        };
        if (got != want) return claim.err;
    }

    const granule_step: u32 = if (exp.wave_size == 32) exp.chip.vgpr_granule_w32 else exp.chip.vgpr_granule_w64;
    const eoff_raw = extractBitsLe(kd_bytes, 128, 64);
    return .{
        .group_segment_fixed_size = exp.lds_bytes,
        .private_segment_fixed_size = 0,
        .kernarg_size = exp.kernarg_bytes,
        .kernel_code_entry_byte_offset = @bitCast(eoff_raw),
        .vgpr_granule = exp.vgpr_granule,
        .sgpr_granule = exp.sgpr_granule,
        .accum_offset_granule = exp.accum_offset_granule,
        .vgpr_count_hw = (@as(u32, exp.vgpr_granule) + 1) * granule_step,
        .fp_mode = exp.fp_mode,
        .sgpr_inputs = exp.sgpr_inputs,
        .vgpr_inputs = exp.vgpr_inputs,
        .user_sgpr_count = exp.sgpr_inputs.userSgprCount(),
        .enable_wavefront_size32 = exp.wave_size == 32,
        .wgp_mode = exp.chip.wgp_mode,
        .uses_dynamic_stack = false,
    };
}

/// Derive a C++ codegen `KdExpectation` from a standalone C++ ET_REL `.kd` + its chip constants
/// (`r32=0, r16=0, d32=3, d16=3`, `ieee/dx10`, `wgp`, `mem_ordered`, `fwd`, `scratch=0`,
/// wave32 on RDNA / wave64 on CDNA, `vgpr_workitem_id in {x, xy, xyz}`, `user_sgpr_count = derived(props)`),
/// and run all 512 bits through `evalKdClaims`.
pub fn validateCppCodegenKd(
    kd_bytes: *const [KERNEL_DESCRIPTOR_BYTES]u8,
    chip: ChipSpec,
    expected_entry_offset: ?i64,
) HsacoError!DecodedKernelDescriptor {
    const lds_bytes: u32 = @intCast(extractBitsLe(kd_bytes, 0, 32));
    const kernarg_bytes: u32 = @intCast(extractBitsLe(kd_bytes, 64, 32));
    const vgpr_granule: u6 = @intCast(extractBitsLe(kd_bytes, 384, 6));
    const sgpr_granule: u4 = if (chip.has_sgpr_granule) @intCast(extractBitsLe(kd_bytes, 390, 4)) else 0;
    const accum_offset_granule: u6 = if (chip.has_cdna_accum_offset) @intCast(extractBitsLe(kd_bytes, 352, 6)) else 0;
    const vgpr_wi_raw: u2 = @intCast(extractBitsLe(kd_bytes, 427, 2));
    const vgpr_inputs: VgprWorkitemDims = switch (vgpr_wi_raw) {
        0 => .x,
        1 => .xy,
        2 => .xyz,
        3 => return HsacoError.VgprInputsMismatch,
    };
    const sgpr_inputs: SgprInputs = .{
        .dispatch_ptr = extractBitsLe(kd_bytes, 449, 1) != 0,
        .queue_ptr = extractBitsLe(kd_bytes, 450, 1) != 0,
        .kernarg_ptr = extractBitsLe(kd_bytes, 451, 1) != 0,
        .dispatch_id = extractBitsLe(kd_bytes, 452, 1) != 0,
        .private_seg_size = extractBitsLe(kd_bytes, 454, 1) != 0,
        .wg_id_x = extractBitsLe(kd_bytes, 423, 1) != 0,
        .wg_id_y = extractBitsLe(kd_bytes, 424, 1) != 0,
        .wg_id_z = extractBitsLe(kd_bytes, 425, 1) != 0,
        .wg_info = extractBitsLe(kd_bytes, 426, 1) != 0,
    };
    const exp: KdExpectation = .{
        .chip = chip,
        .require_precise = true,
        .expected_entry_offset = expected_entry_offset,
        .lds_bytes = lds_bytes,
        .kernarg_bytes = kernarg_bytes,
        .vgpr_granule = vgpr_granule,
        .sgpr_granule = sgpr_granule,
        .accum_offset_granule = accum_offset_granule,
        .wave_size = if (chip.supports_wave32) 32 else 64,
        .fp_mode = .{
            .round_mode_32 = 0,
            .round_mode_16_64 = 0,
            .denorm_mode_32 = 3,
            .denorm_mode_16_64 = 3,
            .ieee_mode = chip.has_rsrc1_ieee_dx10,
            .dx10_clamp = chip.has_rsrc1_ieee_dx10,
        },
        .sgpr_inputs = sgpr_inputs,
        .vgpr_inputs = vgpr_inputs,
    };
    return evalKdClaims(kd_bytes, exp);
}
