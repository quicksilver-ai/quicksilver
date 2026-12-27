// SPDX-License-Identifier: Apache-2.0
//! Single-owner AMDGPU HSACO (`llvm-readobj --elf-output-style=JSON`) claim-table validator
//! and `asm_contracts.tsv` / `PROVENANCE.tsv` verifier (#207, #443).
//!
//! Design invariants:
//!   - One ELF reader: pinned `llvm-readobj` (19.1.1 in CI) is the sole ELF reader; this
//!     module performs zero filesystem or subprocess calls and reads `llvm-readobj` JSON
//!     produced with `READOBJ_FLAGS` (exported by `qs-kg-validate readobj-flags`).
//!   - Closed claim table: every bit of the 64-byte `.kd` (512 bits) and 32-bit `e_flags`,
//!     plus every top-level JSON section, ELF header field, section header, program header,
//!     dynamic entry, SysV/GNU hash table, relocation, symbol, note, and 3-level metadata
//!     key/value is claimed explicitly. Anything unclaimed fails closed as `UnclaimedField`.
//!   - Piece 1b: co-linked C++ kernels are validated first from their own standalone ET_REL
//!     object through the same claim table; in the combined HSACO, each extra kernel's `.kd`
//!     and metadata record must be `DERIVED` equal to that validated standalone object.

const std = @import("std");
const qsyaml = @import("qsyaml");
pub const claims = @import("hsaco_claims.zig");
pub const metadata = @import("hsaco_metadata.zig");

pub const MAX_EXTRA_ENTRIES = claims.MAX_EXTRA_ENTRIES;
pub const KERNEL_DESCRIPTOR_BYTES = claims.KERNEL_DESCRIPTOR_BYTES;
pub const KERNEL_DESCRIPTOR_BITS = claims.KERNEL_DESCRIPTOR_BITS;
pub const MAX_VGPR_COUNT = claims.MAX_VGPR_COUNT;
pub const READOBJ_FLAGS = claims.READOBJ_FLAGS;
pub const REQUIRED_TOP_LEVEL_KEYS = claims.REQUIRED_TOP_LEVEL_KEYS;
pub const HsacoError = claims.HsacoError;
pub const FpModeContract = claims.FpModeContract;
pub const SgprInputs = claims.SgprInputs;
pub const VgprWorkitemDims = claims.VgprWorkitemDims;
pub const ChipSpec = claims.ChipSpec;
pub const GFX1151_SPEC = claims.GFX1151_SPEC;
pub const GFX1201_SPEC = claims.GFX1201_SPEC;
pub const GFX942_SPEC = claims.GFX942_SPEC;
pub const EFLAGS_CLAIMS = claims.EFLAGS_CLAIMS;
pub const KD_CLAIMS = claims.KD_CLAIMS;
pub const FREE_LEAF_CLAIMS = claims.FREE_LEAF_CLAIMS;
pub const DecodedKernelDescriptor = claims.DecodedKernelDescriptor;

/// Declared binary contract for one native AMDGPU `.s` kernel.
/// Every field is verified against the compiled HSACO `.kd` through `KD_CLAIMS`.
pub const AsmKernelContract = struct {
    rel_path: []const u8,
    chip: []const u8,
    entry: []const u8,
    lds_bytes: u32,
    kernarg_bytes: u32,
    vgpr_count: u32,
    /// Required for chips with live `rsrc1.GRANULATED_WAVEFRONT_SGPR_COUNT` (e.g. `gfx942`);
    /// must be `null` on GFX11/GFX12 where `rsrc1[9:6]` is reserved 0.
    sgpr_count: ?u32 = null,
    wave_size: u32,
    fp_mode: FpModeContract,
    sgpr_inputs: SgprInputs = .{ .kernarg_ptr = true, .wg_id_x = true },
    vgpr_inputs: VgprWorkitemDims = .x,
};

pub const RelocatableReport = struct {
    chip_flag: []const u8,
    abi_version: u64,
};

pub const CppKernelRef = struct {
    name: []const u8,
    fn_size_bytes: u64,
    fn_other: u64,
    kd_other: u64,
    kd_bytes: [KERNEL_DESCRIPTOR_BYTES]u8,
    kd: DecodedKernelDescriptor,
    meta: metadata.KernelRecord,
};

pub const CppReferenceReport = struct {
    chip_flag: []const u8,
    abi_version: u64,
    kernels: []CppKernelRef,
    hip_cuid_name: ?[]const u8,
    meta_doc: metadata.ParsedMetadata,
    parsed_json: std.json.Parsed(std.json.Value),

    pub fn deinit(self: *CppReferenceReport, allocator: std.mem.Allocator) void {
        self.meta_doc.deinit(allocator);
        allocator.free(self.kernels);
        self.parsed_json.deinit();
        self.* = undefined;
    }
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

pub fn expectedMachFlagForChip(chip: []const u8) HsacoError![]const u8 {
    return (try claims.lookupChipSpec(chip)).mach_name;
}

pub fn vgprGranuleStep(chip: []const u8, wave_size: u32) HsacoError!u32 {
    const spec = try claims.lookupChipSpec(chip);
    if (wave_size != 32 and wave_size != 64) return HsacoError.UnsupportedWaveSize;
    if (wave_size == 32 and !spec.supports_wave32) return HsacoError.UnsupportedWaveSize;
    return if (wave_size == 32) spec.vgpr_granule_w32 else spec.vgpr_granule_w64;
}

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

pub const ASM_CONTRACTS_HEADER = "rel_path\tchip\tentry\tlds_bytes\tkernarg_bytes\tvgpr_count\tsgpr_count\twave_size\tfp_mode\tsgpr_inputs\tvgpr_inputs";

/// Parse one non-comment data row from `asm_contracts.tsv`.
pub fn parseAsmContractRow(trimmed_line: []const u8) HsacoError!AsmKernelContract {
    var cols = std.mem.splitScalar(u8, trimmed_line, '\t');
    const rel_path = cols.next() orelse return HsacoError.MalformedContract;
    const chip = cols.next() orelse return HsacoError.MalformedContract;
    const entry = cols.next() orelse return HsacoError.MalformedContract;
    const lds_s = cols.next() orelse return HsacoError.MalformedContract;
    const ka_s = cols.next() orelse return HsacoError.MalformedContract;
    const vgpr_s = cols.next() orelse return HsacoError.MalformedContract;
    const sgpr_count_s = cols.next() orelse return HsacoError.MalformedContract;
    const wave_s = cols.next() orelse return HsacoError.MalformedContract;
    const fp_s = cols.next() orelse return HsacoError.MalformedContract;
    const sgpr_s = cols.next() orelse return HsacoError.MalformedContract;
    const vgpr_in_s = cols.next() orelse return HsacoError.MalformedContract;
    if (cols.next() != null) return HsacoError.MalformedContract;
    if (rel_path.len == 0 or !isValidKernelEntryName(entry)) return HsacoError.MalformedContract;

    const chip_spec = try claims.lookupChipSpec(chip);
    if (!isValidContractRelPathForChip(rel_path, chip)) return HsacoError.MalformedContract;
    const lds_bytes = std.fmt.parseInt(u32, lds_s, 10) catch return HsacoError.MalformedContract;
    const kernarg_bytes = std.fmt.parseInt(u32, ka_s, 10) catch return HsacoError.MalformedContract;
    const vgpr_count = std.fmt.parseInt(u32, vgpr_s, 10) catch return HsacoError.MalformedContract;
    const sgpr_count: ?u32 = if (chip_spec.has_sgpr_granule) blk: {
        if (std.mem.eql(u8, sgpr_count_s, "-")) return HsacoError.MalformedContract;
        const sc = std.fmt.parseInt(u32, sgpr_count_s, 10) catch return HsacoError.MalformedContract;
        if (sc == 0 or sc > chip_spec.max_sgpr_count) return HsacoError.MalformedContract;
        break :blk sc;
    } else blk: {
        if (!std.mem.eql(u8, sgpr_count_s, "-")) return HsacoError.MalformedContract;
        break :blk null;
    };
    const wave_size = std.fmt.parseInt(u32, wave_s, 10) catch return HsacoError.MalformedContract;
    if (wave_size != 32 and wave_size != 64) return HsacoError.UnsupportedWaveSize;
    if (wave_size == 32 and !chip_spec.supports_wave32) return HsacoError.UnsupportedWaveSize;
    if (vgpr_count == 0 or vgpr_count > MAX_VGPR_COUNT) return HsacoError.MalformedContract;
    const fp_mode = try parseFpModeSpec(fp_s);
    const sgpr_inputs = try SgprInputs.parse(sgpr_s);
    const vgpr_inputs = try VgprWorkitemDims.parse(vgpr_in_s);

    return .{
        .rel_path = rel_path,
        .chip = chip,
        .entry = entry,
        .lds_bytes = lds_bytes,
        .kernarg_bytes = kernarg_bytes,
        .vgpr_count = vgpr_count,
        .sgpr_count = sgpr_count,
        .wave_size = wave_size,
        .fp_mode = fp_mode,
        .sgpr_inputs = sgpr_inputs,
        .vgpr_inputs = vgpr_inputs,
    };
}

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
            if (std.mem.eql(u8, prev.chip, row.chip) and std.mem.eql(u8, prev.entry, row.entry)) {
                return HsacoError.DuplicateContractEntry;
            }
        }
        try out.append(allocator, row);
    }
    if (!saw_header or out.items.len == 0) return HsacoError.MalformedContract;
    return out.toOwnedSlice(allocator);
}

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

pub fn parseAsmContractsComptime(comptime tsv_bytes: []const u8) []const AsmKernelContract {
    comptime {
        @setEvalBranchQuota(5_000_000);
        var rows: [512]AsmKernelContract = undefined;
        var seen_count: usize = 0;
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
            for (0..seen_count) |si| {
                if (std.mem.eql(u8, rows[si].rel_path, row.rel_path)) {
                    @compileError("duplicate rel_path in asm_contracts.tsv");
                }
                if (std.mem.eql(u8, rows[si].chip, row.chip) and std.mem.eql(u8, rows[si].entry, row.entry)) {
                    @compileError("duplicate (chip, entry) in asm_contracts.tsv");
                }
            }
            rows[seen_count] = row;
            seen_count += 1;
        }
        if (!saw_header or seen_count == 0) @compileError("empty or headerless asm_contracts.tsv");
        const final = rows[0..seen_count].*;
        return &final;
    }
}

pub fn findAsmContractComptime(
    comptime rows: []const AsmKernelContract,
    comptime target_rel_path: []const u8,
) AsmKernelContract {
    comptime {
        for (rows) |row| {
            if (std.mem.eql(u8, row.rel_path, target_rel_path)) return row;
        }
        @compileError("target rel_path not found in asm_contracts.tsv: " ++ target_rel_path);
    }
}

pub fn lookupAsmContractComptime(
    comptime tsv_bytes: []const u8,
    comptime target_rel_path: []const u8,
) AsmKernelContract {
    comptime {
        const rows = parseAsmContractsComptime(tsv_bytes);
        return findAsmContractComptime(rows, target_rel_path);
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

// ============================================================================
// Strict JSON Closed-Key Helpers
// ============================================================================

fn expectExactKeys(obj: std.json.ObjectMap, required: []const []const u8, missing_err: HsacoError) HsacoError!void {
    for (required) |k| {
        if (obj.get(k) == null) return missing_err;
    }
    if (obj.count() != required.len) return HsacoError.UnclaimedField;
}

fn expectKnownKeys(
    obj: std.json.ObjectMap,
    required: []const []const u8,
    optional: []const []const u8,
    missing_err: HsacoError,
) HsacoError!void {
    for (required) |k| {
        if (obj.get(k) == null) return missing_err;
    }
    var it = obj.iterator();
    while (it.next()) |entry| {
        const k = entry.key_ptr.*;
        var known = false;
        for (required) |rk| {
            if (std.mem.eql(u8, k, rk)) {
                known = true;
                break;
            }
        }
        if (!known) {
            for (optional) |ok| {
                if (std.mem.eql(u8, k, ok)) {
                    known = true;
                    break;
                }
            }
        }
        if (!known) return HsacoError.UnclaimedField;
    }
}

fn getObj(v: std.json.Value) HsacoError!std.json.ObjectMap {
    return switch (v) {
        .object => |o| o,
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
        .number_string => |s| std.fmt.parseInt(u64, s, 10) catch HsacoError.MalformedJson,
        else => HsacoError.MalformedJson,
    };
}

fn getI64(v: std.json.Value) HsacoError!i64 {
    return switch (v) {
        .integer => |n| n,
        else => HsacoError.MalformedJson,
    };
}

fn getU64OrDecString(v: std.json.Value) HsacoError!u64 {
    return switch (v) {
        .integer => |n| if (n >= 0) @intCast(n) else HsacoError.MalformedJson,
        .number_string, .string => |s| std.fmt.parseInt(u64, s, 10) catch HsacoError.MalformedJson,
        else => HsacoError.MalformedJson,
    };
}

const NamedVal = struct {
    name: []const u8,
    value: u64,
};

fn readNamedVal(v: std.json.Value) HsacoError!NamedVal {
    const obj = try getObj(v);
    try expectExactKeys(obj, &.{ "Name", "Value" }, HsacoError.MalformedJson);
    return .{
        .name = try getStr(obj.get("Name").?),
        .value = try getU64(obj.get("Value").?),
    };
}

const FlagDef = struct {
    name: []const u8,
    value: u64,
};

fn readAndVerifyFlags(v: std.json.Value, allowed: []const FlagDef, err_code: HsacoError) HsacoError!u64 {
    const obj = try getObj(v);
    try expectExactKeys(obj, &.{ "Value", "Flags" }, HsacoError.MalformedJson);
    const agg = try getU64(obj.get("Value").?);
    const items = try getArr(obj.get("Flags").?);
    var combined: u64 = 0;
    for (items) |item| {
        const nv = try readNamedVal(item);
        var matched = false;
        for (allowed) |fd| {
            if (std.mem.eql(u8, nv.name, fd.name) and nv.value == fd.value) {
                matched = true;
                break;
            }
        }
        if (!matched) return err_code;
        if ((combined & nv.value) != 0) return err_code;
        combined |= nv.value;
    }
    if (combined != agg) return err_code;
    return agg;
}

fn checkStrTabName(strtab: []const u8, offset: u64, expected_name: []const u8, err_code: HsacoError) HsacoError!void {
    if (offset >= strtab.len) return err_code;
    const off: usize = @intCast(offset);
    const tail = strtab[off..];
    const nul = std.mem.indexOfScalar(u8, tail, 0) orelse return err_code;
    if (!std.mem.eql(u8, tail[0..nul], expected_name)) return err_code;
}

fn parseRootObject(allocator: std.mem.Allocator, raw_json: []const u8) HsacoError!struct {
    parsed: std.json.Parsed(std.json.Value),
    root: std.json.ObjectMap,
} {
    if (raw_json.len == 0) return HsacoError.EmptyInput;
    const parsed = qsyaml.json.parseFromSlice(std.json.Value, allocator, raw_json, .{}) catch |err| switch (err) {
        error.OutOfMemory => return HsacoError.OutOfMemory,
        else => return HsacoError.MalformedJson,
    };
    errdefer parsed.deinit();

    const arr = try getArr(parsed.value);
    if (arr.len != 1) return HsacoError.MalformedJson;
    const root = try getObj(arr[0]);
    try expectExactKeys(root, REQUIRED_TOP_LEVEL_KEYS, HsacoError.MissingReadobjSection);
    return .{ .parsed = parsed, .root = root };
}

// ============================================================================
// Parsed View Types (Closed Tables)
// ============================================================================

const ParsedSection = struct {
    index: usize,
    name: []const u8,
    name_offset: u64,
    type_name: []const u8,
    type_value: u64,
    flags: u64,
    address: u64,
    offset: u64,
    size: u64,
    link: u64,
    info: u64,
    align_val: u64,
    entry_size: u64,
    data_bytes: ?[]u8,
};

const ParsedSymbol = struct {
    index: usize,
    name: []const u8,
    name_offset: u64,
    value: u64,
    size: u64,
    binding_name: []const u8,
    binding_value: u64,
    type_name: []const u8,
    type_value: u64,
    other_value: u64,
    section_name: []const u8,
    section_value: u64,
};

const HeaderFacts = struct {
    abi_version: u64,
    phdr_count: u64,
    shdr_count: u64,
    shstrtab_idx: u64,
};

const SHF_FLAGS = [_]FlagDef{
    .{ .name = "SHF_WRITE", .value = 1 },
    .{ .name = "SHF_ALLOC", .value = 2 },
    .{ .name = "SHF_EXECINSTR", .value = 4 },
    .{ .name = "SHF_MERGE", .value = 16 },
    .{ .name = "SHF_STRINGS", .value = 32 },
    .{ .name = "SHF_INFO_LINK", .value = 64 },
    .{ .name = "SHF_EXCLUDE", .value = 0x8000_0000 },
};

const PF_FLAGS = [_]FlagDef{
    .{ .name = "PF_X", .value = 1 },
    .{ .name = "PF_W", .value = 2 },
    .{ .name = "PF_R", .value = 4 },
};

const STV_FLAGS = [_]FlagDef{
    .{ .name = "STV_INTERNAL", .value = 1 },
    .{ .name = "STV_HIDDEN", .value = 2 },
    .{ .name = "STV_PROTECTED", .value = 3 },
};

fn validateHeaderAndSummary(
    root: std.json.ObjectMap,
    chip: ChipSpec,
    is_relobj: bool,
) HsacoError!HeaderFacts {
    // 1. FileSummary
    const fs = try getObj(root.get("FileSummary").?);
    try expectExactKeys(fs, &.{ "File", "Format", "Arch", "AddressSize", "LoadName" }, HsacoError.MalformedJson);
    _ = try getStr(fs.get("File").?); // FREE("input filename / <stdin>")
    if (!std.mem.eql(u8, try getStr(fs.get("Format").?), "elf64-amdgpu")) return HsacoError.InvalidFormat;
    if (!std.mem.eql(u8, try getStr(fs.get("Arch").?), "amdgcn")) return HsacoError.InvalidArchitecture;
    if (!std.mem.eql(u8, try getStr(fs.get("AddressSize").?), "64bit")) return HsacoError.InvalidFormat;
    if (!std.mem.eql(u8, try getStr(fs.get("LoadName").?), "<Not found>")) return HsacoError.UnclaimedField;

    // 2. ElfHeader
    const eh = try getObj(root.get("ElfHeader").?);
    try expectExactKeys(eh, &.{
        "Ident",
        "Type",
        "Machine",
        "Version",
        "Entry",
        "ProgramHeaderOffset",
        "SectionHeaderOffset",
        "Flags",
        "HeaderSize",
        "ProgramHeaderEntrySize",
        "ProgramHeaderCount",
        "SectionHeaderEntrySize",
        "SectionHeaderCount",
        "StringTableSectionIndex",
    }, HsacoError.MalformedJson);

    // 2a. Ident
    const ident = try getObj(eh.get("Ident").?);
    try expectExactKeys(ident, &.{
        "Magic",
        "Class",
        "DataEncoding",
        "FileVersion",
        "OS/ABI",
        "ABIVersion",
        "Unused",
    }, HsacoError.MalformedJson);

    const magic = try getObj(ident.get("Magic").?);
    try expectExactKeys(magic, &.{ "Offset", "Bytes" }, HsacoError.MalformedJson);
    if (try getU64(magic.get("Offset").?) != 0) return HsacoError.InvalidFormat;
    const mbytes = try getArr(magic.get("Bytes").?);
    const want_magic = [_]u64{ 0x7f, 'E', 'L', 'F' };
    if (mbytes.len != 4) return HsacoError.InvalidFormat;
    for (want_magic, 0..) |wb, i| {
        if (try getU64(mbytes[i]) != wb) return HsacoError.InvalidFormat;
    }

    const cls = try readNamedVal(ident.get("Class").?);
    if (!std.mem.eql(u8, cls.name, "64-bit") or cls.value != 2) return HsacoError.InvalidFormat;
    const enc = try readNamedVal(ident.get("DataEncoding").?);
    if (!std.mem.eql(u8, enc.name, "LittleEndian") or enc.value != 1) return HsacoError.InvalidFormat;
    if (try getU64(ident.get("FileVersion").?) != 1) return HsacoError.InvalidFormat;
    const osabi = try readNamedVal(ident.get("OS/ABI").?);
    if (!std.mem.eql(u8, osabi.name, "AMDGPU_HSA") or osabi.value != 64) return HsacoError.InvalidAbi;
    const abi_ver = try getU64(ident.get("ABIVersion").?);
    // Pinned strictly to COv6 (ABIVersion == 4; GAP row 11).
    if (abi_ver != 4) return HsacoError.UnsupportedCodeObjectVersion;

    const unused = try getObj(ident.get("Unused").?);
    try expectExactKeys(unused, &.{ "Offset", "Bytes" }, HsacoError.MalformedJson);
    if (try getU64(unused.get("Offset").?) != 0) return HsacoError.InvalidFormat;
    const ubytes = try getArr(unused.get("Bytes").?);
    if (ubytes.len != 7) return HsacoError.InvalidFormat;
    for (ubytes) |ub| {
        if (try getU64(ub) != 0) return HsacoError.InvalidFormat;
    }

    // 2b. Type, Machine, Version, Entry, header geometry
    const etype = try getStr(eh.get("Type").?);
    if (is_relobj) {
        if (!std.mem.eql(u8, etype, "Relocatable (0x1)")) return HsacoError.NotRelocatableObject;
    } else {
        if (!std.mem.eql(u8, etype, "SharedObject (0x3)")) return HsacoError.NotSharedObject;
    }

    const mach = try readNamedVal(eh.get("Machine").?);
    if (!std.mem.eql(u8, mach.name, "EM_AMDGPU") or mach.value != 224) return HsacoError.InvalidArchitecture;
    if (try getU64(eh.get("Version").?) != 1) return HsacoError.InvalidFormat;
    if (try getU64(eh.get("Entry").?) != 0) return HsacoError.InvalidFormat;
    if (try getU64(eh.get("HeaderSize").?) != 64) return HsacoError.InvalidFormat;

    const phoff = try getU64(eh.get("ProgramHeaderOffset").?);
    const phentsize = try getU64(eh.get("ProgramHeaderEntrySize").?);
    const phnum = try getU64(eh.get("ProgramHeaderCount").?);
    const shoff = try getU64(eh.get("SectionHeaderOffset").?);
    const shentsize = try getU64(eh.get("SectionHeaderEntrySize").?);
    const shnum = try getU64OrDecString(eh.get("SectionHeaderCount").?);
    const shstrndx = try getU64OrDecString(eh.get("StringTableSectionIndex").?);

    if (is_relobj) {
        if (phoff != 0 or phentsize != 0 or phnum != 0) return HsacoError.InvalidProgramHeader;
    } else {
        if (phoff != 64 or phentsize != 56 or phnum == 0) return HsacoError.InvalidProgramHeader;
    }
    if (shoff < 64 or shentsize != 64 or shnum == 0) return HsacoError.InvalidSectionHeader;

    // 2c. e_flags — all 32 bits through EFLAGS_CLAIMS + Flags[] list exact set match.
    const flags_obj = try getObj(eh.get("Flags").?);
    try expectExactKeys(flags_obj, &.{ "Value", "Flags" }, HsacoError.MalformedJson);
    const eflags_val_u64 = try getU64(flags_obj.get("Value").?);
    if (eflags_val_u64 > std.math.maxInt(u32)) return HsacoError.ChipMismatch;
    try claims.evalEflagsClaims(@intCast(eflags_val_u64), chip);
    const flag_arr = try getArr(flags_obj.get("Flags").?);
    const want_xnack_name: ?[]const u8 = switch (chip.xnack_v4) {
        0 => null,
        1 => "EF_AMDGPU_FEATURE_XNACK_ANY_V4",
        2 => "EF_AMDGPU_FEATURE_XNACK_OFF_V4",
        3 => "EF_AMDGPU_FEATURE_XNACK_ON_V4",
    };
    const want_sramecc_name: ?[]const u8 = switch (chip.sramecc_v4) {
        0 => null,
        1 => "EF_AMDGPU_FEATURE_SRAMECC_ANY_V4",
        2 => "EF_AMDGPU_FEATURE_SRAMECC_OFF_V4",
        3 => "EF_AMDGPU_FEATURE_SRAMECC_ON_V4",
    };
    const want_flag_count: usize = 1 +
        @as(usize, @intFromBool(want_xnack_name != null)) +
        @as(usize, @intFromBool(want_sramecc_name != null));
    if (flag_arr.len != want_flag_count) return HsacoError.ChipMismatch;
    var seen_mach = false;
    var seen_xnack = false;
    var seen_sramecc = false;
    for (flag_arr) |item| {
        const fl = try readNamedVal(item);
        if (std.mem.eql(u8, fl.name, chip.mach_name) and fl.value == chip.mach_value) {
            if (seen_mach) return HsacoError.ChipMismatch;
            seen_mach = true;
        } else if (want_xnack_name) |xn| {
            if (std.mem.eql(u8, fl.name, xn) and fl.value == (@as(u64, chip.xnack_v4) << 8)) {
                if (seen_xnack) return HsacoError.ChipMismatch;
                seen_xnack = true;
            } else if (want_sramecc_name) |sn| {
                if (std.mem.eql(u8, fl.name, sn) and fl.value == (@as(u64, chip.sramecc_v4) << 10)) {
                    if (seen_sramecc) return HsacoError.ChipMismatch;
                    seen_sramecc = true;
                } else return HsacoError.ChipMismatch;
            } else return HsacoError.ChipMismatch;
        } else if (want_sramecc_name) |sn| {
            if (std.mem.eql(u8, fl.name, sn) and fl.value == (@as(u64, chip.sramecc_v4) << 10)) {
                if (seen_sramecc) return HsacoError.ChipMismatch;
                seen_sramecc = true;
            } else return HsacoError.ChipMismatch;
        } else return HsacoError.ChipMismatch;
    }
    if (!seen_mach) return HsacoError.ChipMismatch;
    if (want_xnack_name != null and !seen_xnack) return HsacoError.ChipMismatch;
    if (want_sramecc_name != null and !seen_sramecc) return HsacoError.ChipMismatch;

    return .{
        .abi_version = abi_ver,
        .phdr_count = phnum,
        .shdr_count = shnum,
        .shstrtab_idx = shstrndx,
    };
}

fn freeSections(allocator: std.mem.Allocator, secs: []ParsedSection) void {
    for (secs) |s| {
        if (s.data_bytes) |b| allocator.free(b);
    }
    allocator.free(secs);
}

fn findSectionByName(secs: []const ParsedSection, name: []const u8) ?*const ParsedSection {
    for (secs) |*s| {
        if (std.mem.eql(u8, s.name, name)) return s;
    }
    return null;
}

fn parseAndValidateSections(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    hdr: HeaderFacts,
    is_relobj: bool,
    allow_cpp_sections: bool,
) HsacoError![]ParsedSection {
    const raw_secs = try getArr(root.get("Sections").?);
    if (raw_secs.len != hdr.shdr_count) return HsacoError.InvalidSectionHeader;
    if (raw_secs.len == 0 or raw_secs.len > 64) return HsacoError.InvalidSectionHeader;

    var secs = try allocator.alloc(ParsedSection, raw_secs.len);
    var init_count: usize = 0;
    errdefer {
        for (secs[0..init_count]) |s| {
            if (s.data_bytes) |b| allocator.free(b);
        }
        allocator.free(secs);
    }

    for (raw_secs, 0..) |item, i| {
        const wrap = try getObj(item);
        try expectExactKeys(wrap, &.{"Section"}, HsacoError.MalformedJson);
        const sec = try getObj(wrap.get("Section").?);
        try expectKnownKeys(
            sec,
            &.{ "Index", "Name", "Type", "Flags", "Address", "Offset", "Size", "Link", "Info", "AddressAlignment", "EntrySize" },
            &.{"SectionData"},
            HsacoError.MalformedJson,
        );

        const idx = try getU64(sec.get("Index").?);
        if (idx != i) return HsacoError.InvalidSectionHeader;
        const name_nv = try readNamedVal(sec.get("Name").?);
        const type_nv = try readNamedVal(sec.get("Type").?);
        const flags_val = try readAndVerifyFlags(sec.get("Flags").?, &SHF_FLAGS, HsacoError.InvalidSectionHeader);
        const addr = try getU64(sec.get("Address").?);
        const off = try getU64(sec.get("Offset").?);
        const sz = try getU64(sec.get("Size").?);
        const link = try getU64(sec.get("Link").?);
        const info = try getU64(sec.get("Info").?);
        const align_v = try getU64(sec.get("AddressAlignment").?);
        const esz = try getU64(sec.get("EntrySize").?);

        // No duplicate section names.
        for (secs[0..init_count]) |prev| {
            if (std.mem.eql(u8, prev.name, name_nv.name)) return HsacoError.InvalidSectionHeader;
        }

        const is_nobits = type_nv.value == 8;
        var owned_bytes: ?[]u8 = null;
        if (sec.get("SectionData")) |sd_val| {
            if (is_nobits) return HsacoError.InvalidSectionHeader;
            const sd = try getObj(sd_val);
            try expectExactKeys(sd, &.{ "Offset", "Bytes" }, HsacoError.MalformedJson);
            if (try getU64(sd.get("Offset").?) != 0) return HsacoError.InvalidSectionHeader;
            const b_arr = try getArr(sd.get("Bytes").?);
            if (b_arr.len != sz) return HsacoError.InvalidSectionHeader;
            const buf = try allocator.alloc(u8, b_arr.len);
            errdefer allocator.free(buf);
            for (b_arr, 0..) |bv, bi| {
                const byte_u64 = try getU64(bv);
                if (byte_u64 > 255) return HsacoError.MalformedJson;
                buf[bi] = @intCast(byte_u64);
            }
            owned_bytes = buf;
        } else {
            if (!is_nobits) return HsacoError.InvalidSectionHeader;
        }

        secs[i] = .{
            .index = i,
            .name = name_nv.name,
            .name_offset = name_nv.value,
            .type_name = type_nv.name,
            .type_value = type_nv.value,
            .flags = flags_val,
            .address = addr,
            .offset = off,
            .size = sz,
            .link = link,
            .info = info,
            .align_val = align_v,
            .entry_size = esz,
            .data_bytes = owned_bytes,
        };
        init_count += 1;
    }

    // Verify StringTableSectionIndex points to `.shstrtab` (ET_DYN) or `.strtab` (ET_REL)
    // and every section's `Name.Value` resolves to `Name.Name` in that string table.
    if (hdr.shstrtab_idx >= secs.len) return HsacoError.InvalidSectionHeader;
    const shstr_sec = &secs[@intCast(hdr.shstrtab_idx)];
    const want_shstr_name = if (is_relobj) ".strtab" else ".shstrtab";
    if (!std.mem.eql(u8, shstr_sec.name, want_shstr_name)) return HsacoError.InvalidSectionHeader;
    const shstr_bytes = shstr_sec.data_bytes orelse return HsacoError.InvalidSectionHeader;
    for (secs) |s| {
        try checkStrTabName(shstr_bytes, s.name_offset, s.name, HsacoError.InvalidSectionHeader);
    }

    // Closed section table: validate every section's type, flags, link, info, alignment, entry size.
    const symtab_sec = findSectionByName(secs, ".symtab");
    const strtab_sec = findSectionByName(secs, ".strtab");
    const dynsym_sec = findSectionByName(secs, ".dynsym");
    const dynstr_sec = findSectionByName(secs, ".dynstr");
    const rodata_sec = findSectionByName(secs, ".rodata");

    for (secs) |s| {
        if (s.index == 0) {
            if (s.name.len != 0 or !std.mem.eql(u8, s.type_name, "SHT_NULL") or s.type_value != 0 or
                s.flags != 0 or s.address != 0 or s.offset != 0 or s.size != 0 or
                s.link != 0 or s.info != 0 or s.align_val != 0 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
            continue;
        }
        if ((s.flags & 2) == 0 and s.address != 0) return HsacoError.InvalidSectionHeader;

        if (std.mem.eql(u8, s.name, ".text")) {
            if (!std.mem.eql(u8, s.type_name, "SHT_PROGBITS") or s.type_value != 1 or
                s.flags != 6 or s.size == 0 or s.link != 0 or s.info != 0 or s.entry_size != 0 or
                s.align_val != 256)
            {
                return HsacoError.InvalidSectionHeader;
            }
            if (is_relobj and s.address != 0) return HsacoError.InvalidSectionHeader;
            if (!is_relobj and (s.address == 0 or (s.address % 256) != 0)) return HsacoError.InvalidSectionHeader;
        } else if (std.mem.eql(u8, s.name, ".rodata")) {
            if (!std.mem.eql(u8, s.type_name, "SHT_PROGBITS") or s.type_value != 1 or
                s.flags != 2 or s.size == 0 or s.link != 0 or s.info != 0 or s.entry_size != 0 or
                s.align_val != 64)
            {
                return HsacoError.InvalidSectionHeader;
            }
            if (is_relobj and s.address != 0) return HsacoError.InvalidSectionHeader;
            if (!is_relobj and (s.address == 0 or (s.address % 64) != 0)) return HsacoError.InvalidSectionHeader;
        } else if (std.mem.eql(u8, s.name, ".symtab")) {
            const st = strtab_sec orelse return HsacoError.InvalidSectionHeader;
            if (!std.mem.eql(u8, s.type_name, "SHT_SYMTAB") or s.type_value != 2 or
                s.flags != 0 or s.address != 0 or s.link != st.index or s.align_val != 8 or s.entry_size != 24)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (std.mem.eql(u8, s.name, ".strtab")) {
            if (!std.mem.eql(u8, s.type_name, "SHT_STRTAB") or s.type_value != 3 or
                s.flags != 0 or s.address != 0 or s.link != 0 or s.info != 0 or s.align_val != 1 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (std.mem.eql(u8, s.name, ".comment")) {
            if (!std.mem.eql(u8, s.type_name, "SHT_PROGBITS") or s.type_value != 1 or
                s.flags != 48 or s.address != 0 or s.link != 0 or s.info != 0 or s.align_val != 1 or s.entry_size != 1)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (std.mem.eql(u8, s.name, ".note")) {
            if (!allow_cpp_sections) return HsacoError.UnclaimedField;
            if (!std.mem.eql(u8, s.type_name, "SHT_NOTE") or s.type_value != 7 or
                s.flags != 2 or s.size == 0 or s.link != 0 or s.info != 0 or s.align_val != 4 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
            if (is_relobj and s.address != 0) return HsacoError.InvalidSectionHeader;
        } else if (std.mem.eql(u8, s.name, ".bss")) {
            if (!allow_cpp_sections) return HsacoError.UnclaimedField;
            if (!std.mem.eql(u8, s.type_name, "SHT_NOBITS") or s.type_value != 8 or
                s.flags != 3 or s.link != 0 or s.info != 0 or s.align_val != 1 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
            if (is_relobj and s.address != 0) return HsacoError.InvalidSectionHeader;
        } else if (std.mem.eql(u8, s.name, ".AMDGPU.csdata")) {
            if (!allow_cpp_sections) return HsacoError.UnclaimedField;
            if (!std.mem.eql(u8, s.type_name, "SHT_PROGBITS") or s.type_value != 1 or
                s.flags != 0 or s.address != 0 or s.size != 0 or s.link != 0 or s.info != 0 or
                s.align_val != 1 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (is_relobj and std.mem.eql(u8, s.name, ".rela.rodata")) {
            const sym = symtab_sec orelse return HsacoError.InvalidSectionHeader;
            const ro = rodata_sec orelse return HsacoError.InvalidSectionHeader;
            if (!std.mem.eql(u8, s.type_name, "SHT_RELA") or s.type_value != 4 or
                s.flags != 64 or s.address != 0 or s.link != sym.index or s.info != ro.index or
                s.align_val != 8 or s.entry_size != 24)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (is_relobj and allow_cpp_sections and std.mem.eql(u8, s.name, ".note.GNU-stack")) {
            if (!std.mem.eql(u8, s.type_name, "SHT_PROGBITS") or s.type_value != 1 or
                s.flags != 0 or s.address != 0 or s.size != 0 or s.link != 0 or s.info != 0 or
                s.align_val != 1 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (is_relobj and allow_cpp_sections and std.mem.eql(u8, s.name, ".llvm_addrsig")) {
            const sym = symtab_sec orelse return HsacoError.InvalidSectionHeader;
            if (!std.mem.eql(u8, s.type_name, "SHT_LLVM_ADDRSIG") or s.type_value != 1879002115 or
                s.flags != 0x8000_0000 or s.address != 0 or s.link != sym.index or s.info != 0 or
                s.align_val != 1 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (!is_relobj and std.mem.eql(u8, s.name, ".shstrtab")) {
            if (!std.mem.eql(u8, s.type_name, "SHT_STRTAB") or s.type_value != 3 or
                s.flags != 0 or s.address != 0 or s.link != 0 or s.info != 0 or s.align_val != 1 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (!is_relobj and std.mem.eql(u8, s.name, ".dynsym")) {
            const ds = dynstr_sec orelse return HsacoError.InvalidSectionHeader;
            if (!std.mem.eql(u8, s.type_name, "SHT_DYNSYM") or s.type_value != 11 or
                s.flags != 2 or s.link != ds.index or s.info != 1 or s.align_val != 8 or s.entry_size != 24)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (!is_relobj and std.mem.eql(u8, s.name, ".dynstr")) {
            if (!std.mem.eql(u8, s.type_name, "SHT_STRTAB") or s.type_value != 3 or
                s.flags != 2 or s.link != 0 or s.info != 0 or s.align_val != 1 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (!is_relobj and std.mem.eql(u8, s.name, ".hash")) {
            const ds = dynsym_sec orelse return HsacoError.InvalidSectionHeader;
            if (!std.mem.eql(u8, s.type_name, "SHT_HASH") or s.type_value != 5 or
                s.flags != 2 or s.link != ds.index or s.info != 0 or s.align_val != 4 or s.entry_size != 4)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (!is_relobj and std.mem.eql(u8, s.name, ".gnu.hash")) {
            const ds = dynsym_sec orelse return HsacoError.InvalidSectionHeader;
            if (!std.mem.eql(u8, s.type_name, "SHT_GNU_HASH") or s.type_value != 1879048182 or
                s.flags != 2 or s.link != ds.index or s.info != 0 or s.align_val != 8 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (!is_relobj and std.mem.eql(u8, s.name, ".dynamic")) {
            const ds = dynstr_sec orelse return HsacoError.InvalidSectionHeader;
            if (!std.mem.eql(u8, s.type_name, "SHT_DYNAMIC") or s.type_value != 6 or
                s.flags != 3 or s.link != ds.index or s.info != 0 or s.align_val != 8 or s.entry_size != 16)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else if (!is_relobj and std.mem.eql(u8, s.name, ".relro_padding")) {
            if (!std.mem.eql(u8, s.type_name, "SHT_NOBITS") or s.type_value != 8 or
                s.flags != 3 or s.link != 0 or s.info != 0 or s.align_val != 1 or s.entry_size != 0)
            {
                return HsacoError.InvalidSectionHeader;
            }
        } else {
            return HsacoError.UnclaimedField;
        }
    }

    // Required core sections must be present.
    if (findSectionByName(secs, ".text") == null) return HsacoError.InvalidSectionHeader;
    if (rodata_sec == null) return HsacoError.MissingRodataSection;
    if (symtab_sec == null or strtab_sec == null) return HsacoError.InvalidSectionHeader;
    if (!is_relobj) {
        if (dynsym_sec == null or dynstr_sec == null or
            findSectionByName(secs, ".hash") == null or
            findSectionByName(secs, ".gnu.hash") == null or
            findSectionByName(secs, ".dynamic") == null or
            findSectionByName(secs, ".shstrtab") == null)
        {
            return HsacoError.InvalidSectionHeader;
        }
    }
    return secs;
}

fn validateProgramHeaders(
    root: std.json.ObjectMap,
    hdr: HeaderFacts,
    secs: []const ParsedSection,
    is_relobj: bool,
    allow_note_phdr: bool,
) HsacoError!void {
    const ph_arr = try getArr(root.get("ProgramHeaders").?);
    if (ph_arr.len != hdr.phdr_count) return HsacoError.InvalidProgramHeader;
    if (is_relobj) {
        if (ph_arr.len != 0) return HsacoError.InvalidProgramHeader;
        return;
    }

    const LoadSeg = struct {
        offset: u64,
        vaddr: u64,
        filesz: u64,
        memsz: u64,
        flags: u64,
        min_vaddr: u64 = std.math.maxInt(u64),
        min_off: u64 = std.math.maxInt(u64),
        max_file_end: u64 = 0,
        max_mem_end: u64 = 0,
        sec_count: usize = 0,
    };
    var loads: [16]LoadSeg = undefined;
    var load_count: usize = 0;

    var saw_phdr = false;
    var saw_dynamic = false;
    var saw_relro = false;
    var saw_stack = false;
    var saw_note = false;

    const dyn_sec = findSectionByName(secs, ".dynamic") orelse return HsacoError.InvalidSectionHeader;
    const relro_sec = findSectionByName(secs, ".relro_padding");
    const note_sec = findSectionByName(secs, ".note");

    for (ph_arr) |item| {
        const wrap = try getObj(item);
        try expectExactKeys(wrap, &.{"ProgramHeader"}, HsacoError.MalformedJson);
        const ph = try getObj(wrap.get("ProgramHeader").?);
        try expectExactKeys(ph, &.{
            "Type",
            "Offset",
            "VirtualAddress",
            "PhysicalAddress",
            "FileSize",
            "MemSize",
            "Flags",
            "Alignment",
        }, HsacoError.MalformedJson);

        const ptype = try readNamedVal(ph.get("Type").?);
        const off = try getU64(ph.get("Offset").?);
        const vaddr = try getU64(ph.get("VirtualAddress").?);
        const paddr = try getU64(ph.get("PhysicalAddress").?);
        const filesz = try getU64(ph.get("FileSize").?);
        const memsz = try getU64(ph.get("MemSize").?);
        const flags = try readAndVerifyFlags(ph.get("Flags").?, &PF_FLAGS, HsacoError.InvalidProgramHeader);
        const align_v = try getU64(ph.get("Alignment").?);

        if (vaddr != paddr) return HsacoError.InvalidProgramHeader;

        if (std.mem.eql(u8, ptype.name, "PT_PHDR") and ptype.value == 6) {
            if (saw_phdr) return HsacoError.InvalidProgramHeader;
            saw_phdr = true;
            const want_sz = hdr.phdr_count * 56;
            if (off != 64 or vaddr != 64 or filesz != want_sz or memsz != want_sz or flags != 4 or align_v != 8) {
                return HsacoError.InvalidProgramHeader;
            }
        } else if (std.mem.eql(u8, ptype.name, "PT_LOAD") and ptype.value == 1) {
            // Never allow writable + executable (PF_W | PF_X == 3).
            if (flags != 4 and flags != 5 and flags != 6) return HsacoError.InvalidProgramHeader;
            if (filesz > memsz or align_v != 4096) return HsacoError.InvalidProgramHeader;
            if (load_count >= loads.len) return HsacoError.InvalidProgramHeader;
            loads[load_count] = .{
                .offset = off,
                .vaddr = vaddr,
                .filesz = filesz,
                .memsz = memsz,
                .flags = flags,
            };
            load_count += 1;
        } else if (std.mem.eql(u8, ptype.name, "PT_DYNAMIC") and ptype.value == 2) {
            if (saw_dynamic) return HsacoError.InvalidProgramHeader;
            saw_dynamic = true;
            if (off != dyn_sec.offset or vaddr != dyn_sec.address or
                filesz != dyn_sec.size or memsz != dyn_sec.size or flags != 6 or align_v != 8)
            {
                return HsacoError.InvalidProgramHeader;
            }
        } else if (std.mem.eql(u8, ptype.name, "PT_GNU_RELRO") and ptype.value == 1685382482) {
            if (saw_relro) return HsacoError.InvalidProgramHeader;
            saw_relro = true;
            const want_memsz = dyn_sec.size + (if (relro_sec) |r| r.size else 0);
            if (off != dyn_sec.offset or vaddr != dyn_sec.address or
                filesz != dyn_sec.size or memsz != want_memsz or flags != 4 or align_v != 1)
            {
                return HsacoError.InvalidProgramHeader;
            }
        } else if (std.mem.eql(u8, ptype.name, "PT_GNU_STACK") and ptype.value == 1685382481) {
            if (saw_stack) return HsacoError.InvalidProgramHeader;
            saw_stack = true;
            if (off != 0 or vaddr != 0 or filesz != 0 or memsz != 0 or flags != 6 or align_v != 0) {
                return HsacoError.InvalidProgramHeader;
            }
        } else if (std.mem.eql(u8, ptype.name, "PT_NOTE") and ptype.value == 4) {
            if (!allow_note_phdr or saw_note) return HsacoError.UnclaimedField;
            const ns = note_sec orelse return HsacoError.InvalidProgramHeader;
            saw_note = true;
            if (off != ns.offset or vaddr != ns.address or
                filesz != ns.size or memsz != ns.size or flags != 4 or align_v != 4)
            {
                return HsacoError.InvalidProgramHeader;
            }
        } else {
            return HsacoError.UnclaimedField;
        }
    }

    if (!saw_phdr or !saw_dynamic or !saw_stack or load_count == 0) return HsacoError.InvalidProgramHeader;
    if (allow_note_phdr != saw_note) return HsacoError.InvalidProgramHeader;

    // Map every SHF_ALLOC section to exact one PT_LOAD matching permissions and file/vaddr stride.
    for (secs) |s| {
        if ((s.flags & 2) == 0) continue; // non-ALLOC
        const want_pf: u64 = if ((s.flags & 4) != 0) 5 else if ((s.flags & 1) != 0) 6 else 4;
        const is_nobits = s.type_value == 8;
        const s_vend = std.math.add(u64, s.address, s.size) catch return HsacoError.InvalidProgramHeader;
        const s_fend = std.math.add(u64, s.offset, s.size) catch return HsacoError.InvalidProgramHeader;

        var matched_idx: ?usize = null;
        for (loads[0..load_count], 0..) |*seg, li| {
            const seg_vend = std.math.add(u64, seg.vaddr, seg.memsz) catch return HsacoError.InvalidProgramHeader;
            if (s.address < seg.vaddr or s_vend > seg_vend) continue;
            if (seg.flags != want_pf) return HsacoError.InvalidProgramHeader;
            if (!is_nobits) {
                const seg_fend = std.math.add(u64, seg.offset, seg.filesz) catch return HsacoError.InvalidProgramHeader;
                if (s.offset < seg.offset or s_fend > seg_fend) return HsacoError.InvalidProgramHeader;
                if (s.address - seg.vaddr != s.offset - seg.offset) return HsacoError.InvalidProgramHeader;
                if (s_fend > seg.max_file_end) seg.max_file_end = s_fend;
            } else {
                const seg_fend = std.math.add(u64, seg.offset, seg.filesz) catch return HsacoError.InvalidProgramHeader;
                if (s.offset != seg_fend) return HsacoError.InvalidProgramHeader;
            }
            if (s.address < seg.min_vaddr) seg.min_vaddr = s.address;
            if (s.offset < seg.min_off) seg.min_off = s.offset;
            if (s_vend > seg.max_mem_end) seg.max_mem_end = s_vend;
            seg.sec_count += 1;
            if (matched_idx != null) return HsacoError.InvalidProgramHeader;
            matched_idx = li;
        }
        if (matched_idx == null) return HsacoError.InvalidProgramHeader;
    }

    // No orphan PT_LOAD mapping unclaimed bytes; exact PT_LOAD bounds derived from its sections.
    for (loads[0..load_count], 0..) |seg, li| {
        if (seg.sec_count == 0) return HsacoError.UnclaimedField;
        if (li == 0 and seg.flags == 4 and seg.offset == 0 and seg.vaddr == 0) {
            // First RO PT_LOAD maps ELF header + PHDRs + RO sections from offset 0 through max_file_end.
            if (seg.filesz != seg.max_file_end or seg.memsz != seg.max_mem_end) {
                return HsacoError.InvalidProgramHeader;
            }
        } else {
            if (seg.vaddr != seg.min_vaddr or seg.offset != seg.min_off) {
                return HsacoError.InvalidProgramHeader;
            }
            const want_filesz = if (seg.max_file_end > 0) seg.max_file_end - seg.offset else 0;
            const want_memsz = seg.max_mem_end - seg.vaddr;
            if (seg.filesz != want_filesz or seg.memsz != want_memsz) {
                return HsacoError.InvalidProgramHeader;
            }
        }
    }
}

fn validateDynamicSection(
    root: std.json.ObjectMap,
    secs: []const ParsedSection,
    is_relobj: bool,
) HsacoError!void {
    const dyn_arr = try getArr(root.get("DynamicSection").?);
    if (is_relobj) {
        if (dyn_arr.len != 0) return HsacoError.InvalidDynamicSection;
        return;
    }
    const dyn_sec = findSectionByName(secs, ".dynamic") orelse return HsacoError.InvalidSectionHeader;
    if (dyn_arr.len * 16 != dyn_sec.size) return HsacoError.InvalidDynamicSection;

    const dynsym = findSectionByName(secs, ".dynsym") orelse return HsacoError.InvalidSectionHeader;
    const dynstr = findSectionByName(secs, ".dynstr") orelse return HsacoError.InvalidSectionHeader;
    const hash_s = findSectionByName(secs, ".hash") orelse return HsacoError.InvalidSectionHeader;
    const ghash_s = findSectionByName(secs, ".gnu.hash") orelse return HsacoError.InvalidSectionHeader;

    var saw_symtab = false;
    var saw_syment = false;
    var saw_strtab = false;
    var saw_strsz = false;
    var saw_ghash = false;
    var saw_hash = false;
    var saw_null = false;

    for (dyn_arr, 0..) |item, idx| {
        const obj = try getObj(item);
        try expectExactKeys(obj, &.{ "Tag", "Type", "Value" }, HsacoError.MalformedJson);
        const tag = try getU64(obj.get("Tag").?);
        const typ = try getStr(obj.get("Type").?);
        const val = try getU64(obj.get("Value").?);

        if (std.mem.eql(u8, typ, "SYMTAB") and tag == 6) {
            if (saw_symtab or val != dynsym.address) return HsacoError.InvalidDynamicSection;
            saw_symtab = true;
        } else if (std.mem.eql(u8, typ, "SYMENT") and tag == 11) {
            if (saw_syment or val != 24) return HsacoError.InvalidDynamicSection;
            saw_syment = true;
        } else if (std.mem.eql(u8, typ, "STRTAB") and tag == 5) {
            if (saw_strtab or val != dynstr.address) return HsacoError.InvalidDynamicSection;
            saw_strtab = true;
        } else if (std.mem.eql(u8, typ, "STRSZ") and tag == 10) {
            if (saw_strsz or val != dynstr.size) return HsacoError.InvalidDynamicSection;
            saw_strsz = true;
        } else if (std.mem.eql(u8, typ, "GNU_HASH") and tag == 1879047925) {
            if (saw_ghash or val != ghash_s.address) return HsacoError.InvalidDynamicSection;
            saw_ghash = true;
        } else if (std.mem.eql(u8, typ, "HASH") and tag == 4) {
            if (saw_hash or val != hash_s.address) return HsacoError.InvalidDynamicSection;
            saw_hash = true;
        } else if (std.mem.eql(u8, typ, "NULL") and tag == 0) {
            if (saw_null or val != 0 or idx != dyn_arr.len - 1) return HsacoError.InvalidDynamicSection;
            saw_null = true;
        } else {
            return HsacoError.UnclaimedField;
        }
    }

    if (!saw_symtab or !saw_syment or !saw_strtab or !saw_strsz or !saw_ghash or !saw_hash or !saw_null) {
        return HsacoError.InvalidDynamicSection;
    }
}

fn parseSymbolTable(
    allocator: std.mem.Allocator,
    arr_val: std.json.Value,
    secs: []const ParsedSection,
    strtab_bytes: []const u8,
) HsacoError![]ParsedSymbol {
    const items = try getArr(arr_val);
    var syms = try allocator.alloc(ParsedSymbol, items.len);
    errdefer allocator.free(syms);

    for (items, 0..) |item, i| {
        const wrap = try getObj(item);
        try expectExactKeys(wrap, &.{"Symbol"}, HsacoError.MalformedJson);
        const sym = try getObj(wrap.get("Symbol").?);
        try expectExactKeys(sym, &.{ "Name", "Value", "Size", "Binding", "Type", "Other", "Section" }, HsacoError.MalformedJson);

        const name_nv = try readNamedVal(sym.get("Name").?);
        try checkStrTabName(strtab_bytes, name_nv.value, name_nv.name, HsacoError.InvalidEntrySymbol);
        const bind_nv = try readNamedVal(sym.get("Binding").?);
        const type_nv = try readNamedVal(sym.get("Type").?);
        const other_val = try readAndVerifyFlags(sym.get("Other").?, &STV_FLAGS, HsacoError.InvalidEntrySymbol);
        const sec_nv = try readNamedVal(sym.get("Section").?);

        // Verify Binding and Type Name/Value consistency (F4-symbol-numeric-values-contradict-names).
        const bind_ok = (std.mem.eql(u8, bind_nv.name, "Local") and bind_nv.value == 0) or
            (std.mem.eql(u8, bind_nv.name, "Global") and bind_nv.value == 1) or
            (std.mem.eql(u8, bind_nv.name, "Weak") and bind_nv.value == 2);
        if (!bind_ok) return HsacoError.InvalidEntrySymbol;

        const type_ok = (std.mem.eql(u8, type_nv.name, "None") and type_nv.value == 0) or
            (std.mem.eql(u8, type_nv.name, "Object") and type_nv.value == 1) or
            (std.mem.eql(u8, type_nv.name, "Function") and type_nv.value == 2) or
            (std.mem.eql(u8, type_nv.name, "Section") and type_nv.value == 3) or
            (std.mem.eql(u8, type_nv.name, "File") and type_nv.value == 4);
        if (!type_ok) return HsacoError.InvalidEntrySymbol;

        // Verify Section Name/Value consistency against parsed Sections (or special SHN_*).
        if (sec_nv.value == 0) {
            if (!std.mem.eql(u8, sec_nv.name, "Undefined")) return HsacoError.InvalidEntrySymbol;
        } else if (sec_nv.value == 65521) {
            if (!std.mem.eql(u8, sec_nv.name, "Absolute")) return HsacoError.InvalidEntrySymbol;
        } else if (sec_nv.value == 65280) {
            // SHN_AMDGPU_LDS is unclaimed/forbidden.
            return HsacoError.UnclaimedField;
        } else {
            if (sec_nv.value >= secs.len) return HsacoError.InvalidEntrySymbol;
            if (!std.mem.eql(u8, secs[@intCast(sec_nv.value)].name, sec_nv.name)) return HsacoError.InvalidEntrySymbol;
        }

        syms[i] = .{
            .index = i,
            .name = name_nv.name,
            .name_offset = name_nv.value,
            .value = try getU64(sym.get("Value").?),
            .size = try getU64(sym.get("Size").?),
            .binding_name = bind_nv.name,
            .binding_value = bind_nv.value,
            .type_name = type_nv.name,
            .type_value = type_nv.value,
            .other_value = other_val,
            .section_name = sec_nv.name,
            .section_value = sec_nv.value,
        };
    }

    // Index 0 must be the ELF null symbol.
    if (syms.len == 0) return HsacoError.InvalidEntrySymbol;
    const s0 = syms[0];
    if (s0.name.len != 0 or s0.value != 0 or s0.size != 0 or
        s0.binding_value != 0 or s0.type_value != 0 or s0.other_value != 0 or s0.section_value != 0)
    {
        return HsacoError.InvalidEntrySymbol;
    }
    return syms;
}

fn elfSysvHash(name: []const u8) u32 {
    var h: u32 = 0;
    for (name) |b| {
        h = (h << 4) +% @as(u32, b);
        const g = h & 0xf000_0000;
        if (g != 0) h ^= g >> 24;
        h &= ~g;
    }
    return h;
}

fn elfGnuHash(name: []const u8) u32 {
    var h: u32 = 5381;
    for (name) |b| {
        h = (h *% 33) +% @as(u32, b);
    }
    return h;
}

fn validateHashTables(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    secs: []const ParsedSection,
    dsyms: []const ParsedSymbol,
    is_relobj: bool,
) HsacoError!void {
    const ht_obj = try getObj(root.get("HashTable").?);
    const ght_obj = try getObj(root.get("GnuHashTable").?);
    if (is_relobj) {
        if (ht_obj.count() != 0 or ght_obj.count() != 0) return HsacoError.InvalidHashTable;
        return;
    }

    // 1. SysV HashTable
    try expectExactKeys(ht_obj, &.{ "Num Buckets", "Num Chains", "Buckets", "Chains" }, HsacoError.InvalidHashTable);
    const nb = try getU64(ht_obj.get("Num Buckets").?);
    const nc = try getU64(ht_obj.get("Num Chains").?);
    const b_arr = try getArr(ht_obj.get("Buckets").?);
    const c_arr = try getArr(ht_obj.get("Chains").?);
    if (nb == 0 or nc != dsyms.len or b_arr.len != nb or c_arr.len != nc) return HsacoError.InvalidHashTable;
    const hash_sec = findSectionByName(secs, ".hash") orelse return HsacoError.InvalidSectionHeader;
    if (hash_sec.size != (2 + nb + nc) * 4) return HsacoError.InvalidHashTable;

    var buckets = try allocator.alloc(u64, b_arr.len);
    defer allocator.free(buckets);
    for (b_arr, 0..) |bv, i| buckets[i] = try getU64OrDecString(bv);

    var chains = try allocator.alloc(u64, c_arr.len);
    defer allocator.free(chains);
    for (c_arr, 0..) |cv, i| chains[i] = try getU64OrDecString(cv);
    if (chains[0] != 0) return HsacoError.InvalidHashTable;

    // Walk every bucket chain: every non-null dsym must be visited exactly once in its exact hash bucket.
    var visited = try allocator.alloc(bool, dsyms.len);
    defer allocator.free(visited);
    @memset(visited, false);
    var total_visited: usize = 0;

    for (buckets, 0..) |head, b_idx| {
        var cur = head;
        while (cur != 0) {
            if (cur >= dsyms.len) return HsacoError.InvalidHashTable;
            const ci: usize = @intCast(cur);
            if (visited[ci]) return HsacoError.InvalidHashTable; // cycle or duplicate
            if ((elfSysvHash(dsyms[ci].name) % nb) != b_idx) return HsacoError.InvalidHashTable;
            visited[ci] = true;
            total_visited += 1;
            cur = chains[ci];
        }
    }
    if (total_visited != dsyms.len - 1) return HsacoError.InvalidHashTable;

    // 2. GNU HashTable — exact bloom filter, buckets, and chain hash values recomputed from dsyms.
    try expectExactKeys(ght_obj, &.{
        "Num Buckets",
        "First Hashed Symbol Index",
        "Num Mask Words",
        "Shift Count",
        "Bloom Filter",
        "Buckets",
        "Values",
    }, HsacoError.InvalidHashTable);

    const g_nb = try getU64(ght_obj.get("Num Buckets").?);
    const symoff = try getU64(ght_obj.get("First Hashed Symbol Index").?);
    const nmw = try getU64(ght_obj.get("Num Mask Words").?);
    const shift = try getU64(ght_obj.get("Shift Count").?);
    const bloom_arr = try getArr(ght_obj.get("Bloom Filter").?);
    const gbuck_arr = try getArr(ght_obj.get("Buckets").?);
    const gval_arr = try getArr(ght_obj.get("Values").?);

    if (g_nb == 0 or nmw == 0 or symoff == 0 or symoff > dsyms.len or shift >= 32) return HsacoError.InvalidHashTable;
    if (bloom_arr.len != nmw or gbuck_arr.len != g_nb or gval_arr.len != dsyms.len - symoff) {
        return HsacoError.InvalidHashTable;
    }
    const ghash_sec = findSectionByName(secs, ".gnu.hash") orelse return HsacoError.InvalidSectionHeader;
    const want_ghash_sz = 16 + nmw * 8 + g_nb * 4 + gval_arr.len * 4;
    if (ghash_sec.size != want_ghash_sz) return HsacoError.InvalidHashTable;

    var calc_bloom = try allocator.alloc(u64, @intCast(nmw));
    defer allocator.free(calc_bloom);
    @memset(calc_bloom, 0);

    var calc_buckets = try allocator.alloc(u64, @intCast(g_nb));
    defer allocator.free(calc_buckets);
    @memset(calc_buckets, 0);

    const hashed = dsyms[@intCast(symoff)..];
    for (hashed, 0..) |sym, i| {
        const h = elfGnuHash(sym.name);
        const w: usize = @intCast((h / 64) % nmw);
        const bit1: u6 = @intCast(h % 64);
        const bit2: u6 = @intCast((h >> @intCast(shift)) % 64);
        calc_bloom[w] |= (@as(u64, 1) << bit1) | (@as(u64, 1) << bit2);

        const b: usize = @intCast(h % g_nb);
        if (calc_buckets[b] == 0) {
            calc_buckets[b] = symoff + i;
        }
        const is_last = (i + 1 == hashed.len) or ((elfGnuHash(hashed[i + 1].name) % g_nb) != b);
        const want_val: u64 = (h & ~@as(u32, 1)) | @as(u32, @intFromBool(is_last));
        if (try getU64(gval_arr[i]) != want_val) return HsacoError.InvalidHashTable;
    }

    for (bloom_arr, 0..) |bv, i| {
        if (try getU64(bv) != calc_bloom[i]) return HsacoError.InvalidHashTable;
    }
    for (gbuck_arr, 0..) |bv, i| {
        if (try getU64OrDecString(bv) != calc_buckets[i]) return HsacoError.InvalidHashTable;
    }
}

fn readKdBytes(rodata: *const ParsedSection, kd_sym: ParsedSymbol) HsacoError![KERNEL_DESCRIPTOR_BYTES]u8 {
    const rb = rodata.data_bytes orelse return HsacoError.MissingRodataSection;
    if (kd_sym.value < rodata.address) return HsacoError.DescriptorOutOfBounds;
    const rel = kd_sym.value - rodata.address;
    const end = std.math.add(u64, rel, KERNEL_DESCRIPTOR_BYTES) catch return HsacoError.DescriptorOutOfBounds;
    if (end > rb.len) return HsacoError.DescriptorOutOfBounds;
    var out: [KERNEL_DESCRIPTOR_BYTES]u8 = undefined;
    @memcpy(&out, rb[@intCast(rel)..@intCast(end)]);
    return out;
}

fn expectedEntryOffset(fn_sym: ParsedSymbol, kd_sym: ParsedSymbol) HsacoError!i64 {
    const fn_i: i128 = @intCast(fn_sym.value);
    const kd_i: i128 = @intCast(kd_sym.value);
    const diff: i128 = fn_i - kd_i;
    if (diff < std.math.minInt(i64) or diff > std.math.maxInt(i64)) return HsacoError.EntryOffsetMismatch;
    return @intCast(diff);
}

fn validateRelocationsEtRel(
    root: std.json.ObjectMap,
    secs: []const ParsedSection,
    syms: []const ParsedSymbol,
    kernel_names: []const []const u8,
) HsacoError!void {
    const rel_arr = try getArr(root.get("Relocations").?);
    const rela_sec = findSectionByName(secs, ".rela.rodata") orelse return HsacoError.UnexpectedRelocation;
    if (rel_arr.len != 1) return HsacoError.UnexpectedRelocation;
    const sec_wrap = try getObj(rel_arr[0]);
    try expectExactKeys(sec_wrap, &.{ "SectionIndex", "Relocs" }, HsacoError.MalformedJson);
    if (try getU64(sec_wrap.get("SectionIndex").?) != rela_sec.index) return HsacoError.UnexpectedRelocation;
    const relocs = try getArr(sec_wrap.get("Relocs").?);
    if (relocs.len != kernel_names.len or rela_sec.size != relocs.len * 24) return HsacoError.UnexpectedRelocation;

    const rodata = findSectionByName(secs, ".rodata") orelse return HsacoError.MissingRodataSection;
    var matched: [MAX_EXTRA_ENTRIES + 1]bool = @splat(false);

    for (relocs) |r_item| {
        const r_wrap = try getObj(r_item);
        try expectExactKeys(r_wrap, &.{"Relocation"}, HsacoError.MalformedJson);
        const reloc = try getObj(r_wrap.get("Relocation").?);
        try expectExactKeys(reloc, &.{ "Offset", "Type", "Symbol", "Addend" }, HsacoError.MalformedJson);

        const off = try getU64(reloc.get("Offset").?);
        const typ = try readNamedVal(reloc.get("Type").?);
        const sym_nv = try readNamedVal(reloc.get("Symbol").?);
        const addend = try getI64(reloc.get("Addend").?);

        if (!std.mem.eql(u8, typ.name, "R_AMDGPU_REL64") or typ.value != 5 or addend != 16) {
            return HsacoError.UnexpectedRelocation;
        }
        if (sym_nv.value >= syms.len) return HsacoError.UnexpectedRelocation;
        const target_sym = syms[@intCast(sym_nv.value)];
        if (!std.mem.eql(u8, target_sym.name, sym_nv.name)) return HsacoError.UnexpectedRelocation;

        var k_idx: ?usize = null;
        for (kernel_names, 0..) |kn, ki| {
            if (std.mem.eql(u8, kn, sym_nv.name)) {
                k_idx = ki;
                break;
            }
        }
        const ki = k_idx orelse return HsacoError.UnexpectedRelocation;
        if (matched[ki]) return HsacoError.UnexpectedRelocation;

        // Find `<name>.kd` and verify relocation targets exact offset `kd_rel + 16`.
        var kd_buf: [256]u8 = undefined;
        const kd_name = std.fmt.bufPrint(&kd_buf, "{s}.kd", .{sym_nv.name}) catch return HsacoError.UnexpectedRelocation;
        var kd_found: ?ParsedSymbol = null;
        for (syms) |s| {
            if (std.mem.eql(u8, s.name, kd_name)) {
                kd_found = s;
                break;
            }
        }
        const kd_sym = kd_found orelse return HsacoError.MissingDescriptorSymbol;
        if (off != (kd_sym.value - rodata.address) + 16) return HsacoError.UnexpectedRelocation;
        matched[ki] = true;
    }
    for (0..kernel_names.len) |i| {
        if (!matched[i]) return HsacoError.UnexpectedRelocation;
    }
}

fn validateNoteSectionAndParseMetadata(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    secs: []const ParsedSection,
    chip: ChipSpec,
    expect_note: bool,
) HsacoError!?metadata.ParsedMetadata {
    const ns_arr = try getArr(root.get("NoteSections").?);
    if (!expect_note) {
        if (ns_arr.len != 0) return HsacoError.UnclaimedField;
        return null;
    }
    if (ns_arr.len != 1) return HsacoError.MetadataMismatch;
    const note_sec = findSectionByName(secs, ".note") orelse return HsacoError.MetadataMismatch;
    const note_bytes = note_sec.data_bytes orelse return HsacoError.MetadataMismatch;
    if (note_bytes.len < 20) return HsacoError.MetadataMismatch;

    const wrap = try getObj(ns_arr[0]);
    try expectExactKeys(wrap, &.{"NoteSection"}, HsacoError.MalformedJson);
    const nsec = try getObj(wrap.get("NoteSection").?);
    try expectExactKeys(nsec, &.{ "Name", "Offset", "Size", "Notes" }, HsacoError.MalformedJson);
    if (!std.mem.eql(u8, try getStr(nsec.get("Name").?), ".note")) return HsacoError.UnclaimedField;
    if (try getU64(nsec.get("Offset").?) != note_sec.offset) return HsacoError.MetadataMismatch;
    if (try getU64(nsec.get("Size").?) != note_sec.size) return HsacoError.MetadataMismatch;

    const notes = try getArr(nsec.get("Notes").?);
    if (notes.len != 1) return HsacoError.MetadataMismatch;
    const note = try getObj(notes[0]);
    try expectExactKeys(note, &.{ "Owner", "Data size", "Type", "AMDGPU Metadata" }, HsacoError.MetadataMismatch);

    if (!std.mem.eql(u8, try getStr(note.get("Owner").?), "AMDGPU")) return HsacoError.UnclaimedField;
    if (!std.mem.eql(u8, try getStr(note.get("Type").?), "NT_AMDGPU_METADATA (AMDGPU Metadata)")) {
        return HsacoError.UnclaimedField;
    }
    const data_size = try getU64(note.get("Data size").?);
    // Cross-check ELF note header (n_namesz=7, n_descsz==Data size, n_type=32) and owner bytes "AMDGPU\0\0" inside `.note` bytes!
    const hdr_namesz = std.mem.readInt(u32, note_bytes[0..4], .little);
    const hdr_descsz = std.mem.readInt(u32, note_bytes[4..8], .little);
    const hdr_type = std.mem.readInt(u32, note_bytes[8..12], .little);
    if (hdr_namesz != 7 or hdr_descsz != data_size or hdr_type != 32) return HsacoError.MetadataMismatch;
    if (!std.mem.eql(u8, note_bytes[12..20], "AMDGPU\x00\x00")) return HsacoError.MetadataMismatch;
    const aligned_desc = std.mem.alignForward(u64, data_size, 4);
    if (20 + aligned_desc != note_sec.size) return HsacoError.MetadataMismatch;

    const yaml = try getStr(note.get("AMDGPU Metadata").?);
    return try metadata.parseStrictYaml(allocator, yaml, chip);
}

fn checkMetadataMatchesKd(rec: metadata.KernelRecord, kd: DecodedKernelDescriptor, chip: ChipSpec) HsacoError!void {
    if (rec.group_segment_fixed_size != kd.group_segment_fixed_size) return HsacoError.MetadataMismatch;
    if (rec.private_segment_fixed_size != kd.private_segment_fixed_size) return HsacoError.MetadataMismatch;
    if (rec.kernarg_segment_size != kd.kernarg_size) return HsacoError.MetadataMismatch;
    const kd_wave: u32 = if (kd.enable_wavefront_size32) 32 else 64;
    if (rec.wavefront_size != kd_wave) return HsacoError.MetadataMismatch;
    const step: u32 = if (kd_wave == 32) chip.vgpr_granule_w32 else chip.vgpr_granule_w64;
    const aligned = std.mem.alignForward(u32, rec.vgpr_count, step);
    const want_gran: u32 = (aligned / step) - 1;
    if (want_gran != kd.vgpr_granule) return HsacoError.MetadataMismatch;
    if (chip.has_sgpr_granule) {
        if (rec.sgpr_count == 0 or rec.sgpr_count > chip.max_sgpr_count) return HsacoError.MetadataMismatch;
        const aligned_sgpr = std.mem.alignForward(u32, rec.sgpr_count, 8);
        const want_sgpr_gran: u32 = (aligned_sgpr / 8) - 1;
        if (want_sgpr_gran != kd.sgpr_granule) return HsacoError.MetadataMismatch;
    }
    if (chip.has_cdna_accum_offset) {
        const agpr = rec.agpr_count orelse return HsacoError.MetadataMismatch;
        if (agpr != 0) return HsacoError.MetadataMismatch;
        const aligned_acc = std.mem.alignForward(u32, rec.vgpr_count, 4);
        const want_acc_gran: u32 = (aligned_acc / 4) - 1;
        if (want_acc_gran != kd.accum_offset_granule) return HsacoError.MetadataMismatch;
    } else if (rec.agpr_count != null) {
        return HsacoError.UnclaimedField;
    }
    if (rec.uses_dynamic_stack) |uds| {
        if (uds != kd.uses_dynamic_stack) return HsacoError.MetadataMismatch;
    }
    if (rec.workgroup_processor_mode) |wgp| {
        if (wgp != kd.wgp_mode) return HsacoError.MetadataMismatch;
    }
}

fn validateSymtabAndExtractKernels(
    syms: []const ParsedSymbol,
    secs: []const ParsedSection,
    expected_kernels: []const []const u8,
    is_relobj: bool,
    allow_hip_cuid: bool,
    out_fns: []?ParsedSymbol,
    out_kds: []?ParsedSymbol,
    out_hip_cuid: *?ParsedSymbol,
) HsacoError!void {
    const text_sec = findSectionByName(secs, ".text") orelse return HsacoError.InvalidSectionHeader;
    const rodata_sec = findSectionByName(secs, ".rodata") orelse return HsacoError.MissingRodataSection;
    const symtab_sec = findSectionByName(secs, ".symtab") orelse return HsacoError.InvalidSectionHeader;
    const dyn_sec = findSectionByName(secs, ".dynamic");
    const bss_sec = findSectionByName(secs, ".bss");

    if (symtab_sec.size != syms.len * 24) return HsacoError.InvalidSectionHeader;

    // Count leading Local symbols and verify symtab.Info == first non-local index.
    var saw_non_local = false;
    var local_count: u64 = 0;
    for (syms) |s| {
        if (s.binding_value == 0) {
            if (saw_non_local) return HsacoError.InvalidEntrySymbol;
            local_count += 1;
        } else {
            saw_non_local = true;
        }
    }
    if (symtab_sec.info != local_count) return HsacoError.InvalidSectionHeader;

    @memset(out_fns, null);
    @memset(out_kds, null);
    out_hip_cuid.* = null;

    var saw_dynamic_sym = false;

    for (syms[1..]) |s| {
        // Any undefined Global/Weak symbol fails closed.
        if (s.section_value == 0 and s.binding_value != 0) return HsacoError.UnexpectedUndefinedSymbol;

        // Allowed Local symbols:
        if (s.binding_value == 0) {
            if (!is_relobj and std.mem.eql(u8, s.name, "_DYNAMIC")) {
                const ds = dyn_sec orelse return HsacoError.UnclaimedField;
                if (saw_dynamic_sym or s.type_value != 0 or s.size != 0 or s.other_value != 2 or
                    s.section_value != ds.index or s.value != ds.address)
                {
                    return HsacoError.InvalidEntrySymbol;
                }
                saw_dynamic_sym = true;
                continue;
            }
            // Local assembler `.set` constants (Absolute, Type=None, Size=0, Other=0).
            if (s.section_value == 65521 and s.type_value == 0 and s.size == 0 and s.other_value == 0) {
                continue;
            }
            return HsacoError.UnclaimedField;
        }

        // Only Global symbols allowed (no Weak).
        if (s.binding_value != 1) return HsacoError.UnclaimedField;

        // Optional `__hip_cuid_*` in `.bss` for C++/combined objects.
        if (allow_hip_cuid and std.mem.startsWith(u8, s.name, "__hip_cuid_")) {
            const bs = bss_sec orelse return HsacoError.UnclaimedField;
            if (out_hip_cuid.* != null or s.type_value != 1 or s.size != 1 or s.other_value != 0 or
                s.section_value != bs.index or s.value != bs.address)
            {
                return HsacoError.InvalidEntrySymbol;
            }
            out_hip_cuid.* = s;
            continue;
        }

        // Otherwise MUST belong to the closed expected kernel set (either `<name>` Function or `<name>.kd` Object).
        if (std.mem.endsWith(u8, s.name, ".kd")) {
            const base = s.name[0 .. s.name.len - 3];
            var found_idx: ?usize = null;
            for (expected_kernels, 0..) |kn, ki| {
                if (std.mem.eql(u8, kn, base)) {
                    found_idx = ki;
                    break;
                }
            }
            const ki = found_idx orelse return HsacoError.UnclaimedField;
            if (out_kds[ki] != null) return HsacoError.DuplicateDescriptorSymbol;
            if (s.type_value != 1 or s.section_value != rodata_sec.index or s.size != KERNEL_DESCRIPTOR_BYTES) {
                return HsacoError.InvalidDescriptorSymbol;
            }
            if (s.other_value != 0 and s.other_value != 3) return HsacoError.InvalidDescriptorSymbol;
            if (s.value < rodata_sec.address) return HsacoError.DescriptorOutOfBounds;
            if ((s.value % 64) != 0) return HsacoError.DescriptorAlignmentMismatch;
            const kd_end = std.math.add(u64, s.value - rodata_sec.address, KERNEL_DESCRIPTOR_BYTES) catch return HsacoError.DescriptorOutOfBounds;
            if (kd_end > rodata_sec.size) return HsacoError.DescriptorOutOfBounds;
            out_kds[ki] = s;
        } else {
            var found_idx: ?usize = null;
            for (expected_kernels, 0..) |kn, ki| {
                if (std.mem.eql(u8, kn, s.name)) {
                    found_idx = ki;
                    break;
                }
            }
            const ki = found_idx orelse return HsacoError.UnclaimedField;
            if (out_fns[ki] != null) return HsacoError.DuplicateEntrySymbol;
            if (s.type_value != 2 or s.section_value != text_sec.index or s.size == 0 or (s.size % 4) != 0) {
                return HsacoError.InvalidEntrySymbol;
            }
            if (s.other_value != 0 and s.other_value != 3) return HsacoError.InvalidEntrySymbol;
            if (s.value < text_sec.address) return HsacoError.InvalidEntrySymbol;
            if ((s.value % 256) != 0) return HsacoError.EntryAlignmentMismatch;
            const fn_end = std.math.add(u64, s.value - text_sec.address, s.size) catch return HsacoError.InvalidEntrySymbol;
            if (fn_end > text_sec.size) return HsacoError.InvalidEntrySymbol;
            out_fns[ki] = s;
        }
    }

    // Check every expected kernel has both Function and `.kd`, and `.rodata` has 0 uncovered bytes (GAP row 40).
    for (0..expected_kernels.len) |ki| {
        if (out_fns[ki] == null) {
            return if (ki == 0) HsacoError.MissingEntrySymbol else HsacoError.MissingExtraEntrySymbol;
        }
        if (out_kds[ki] == null) return HsacoError.MissingDescriptorSymbol;
    }

    // Verify all kds are disjoint and cover `.rodata` completely (zero stray bytes outside kds).
    const expected_rodata_sz: u64 = @as(u64, expected_kernels.len) * KERNEL_DESCRIPTOR_BYTES;
    if (rodata_sec.size != expected_rodata_sz) return HsacoError.UnclaimedRodataBytes;
    // Verify `.bss` carries zero unclaimed bytes beyond `__hip_cuid_*`.
    if (bss_sec) |bs| {
        const expected_bss_sz: u64 = if (out_hip_cuid.*) |hc| hc.size else 0;
        if (bs.size != expected_bss_sz) return HsacoError.UnclaimedField;
    }
    for (0..expected_kernels.len) |i| {
        for (i + 1..expected_kernels.len) |j| {
            if (out_kds[i].?.value == out_kds[j].?.value) return HsacoError.InvalidDescriptorSymbol;
        }
    }
}

fn validateDynsymAgreement(
    dsyms: []const ParsedSymbol,
    syms: []const ParsedSymbol,
    secs: []const ParsedSection,
) HsacoError!void {
    const dynsym_sec = findSectionByName(secs, ".dynsym") orelse return HsacoError.InvalidSectionHeader;
    if (dynsym_sec.size != dsyms.len * 24) return HsacoError.InvalidSectionHeader;

    // Every non-null symbol in .dynsym must match an exact Global symbol in .symtab field-for-field,
    // and every Global symbol in .symtab must appear exactly once in .dynsym.
    var global_count: usize = 0;
    for (syms[1..]) |s| {
        if (s.binding_value == 1) global_count += 1;
    }
    if (dsyms.len != global_count + 1) return HsacoError.UnclaimedField;

    for (dsyms[1..], 0..) |ds, di| {
        if (ds.binding_value != 1) return HsacoError.UnclaimedField;
        // No duplicates in .dynsym
        for (dsyms[1 .. 1 + di]) |prev| {
            if (std.mem.eql(u8, prev.name, ds.name)) return HsacoError.DuplicateEntrySymbol;
        }
        var found = false;
        for (syms[1..]) |s| {
            if (s.binding_value == 1 and std.mem.eql(u8, s.name, ds.name)) {
                if (s.value != ds.value or s.size != ds.size or s.binding_value != ds.binding_value or
                    s.type_value != ds.type_value or s.other_value != ds.other_value or
                    s.section_value != ds.section_value)
                {
                    return HsacoError.InvalidEntrySymbol;
                }
                found = true;
                break;
            }
        }
        if (!found) return HsacoError.UnclaimedField;
    }
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Validate an assembly ET_REL link input (`llvm-readobj` JSON with `READOBJ_FLAGS`),
/// ensuring ET_REL ELF header, all 32 `e_flags` bits, closed sections/relocations, and
/// rejecting ET_DYN link traps.
pub fn validateRelocatableObjectJson(
    allocator: std.mem.Allocator,
    raw_json: []const u8,
    chip_name: []const u8,
) HsacoError!RelocatableReport {
    const chip = try claims.lookupChipSpec(chip_name);
    var doc = try parseRootObject(allocator, raw_json);
    defer doc.parsed.deinit();

    const hdr = try validateHeaderAndSummary(doc.root, chip, true);
    const secs = try parseAndValidateSections(allocator, doc.root, hdr, true, true);
    defer freeSections(allocator, secs);
    try validateProgramHeaders(doc.root, hdr, secs, true, false);
    try validateDynamicSection(doc.root, secs, true);
    const ht_obj = try getObj(doc.root.get("HashTable").?);
    const ght_obj = try getObj(doc.root.get("GnuHashTable").?);
    if (ht_obj.count() != 0 or ght_obj.count() != 0) return HsacoError.InvalidHashTable;
    const dsyms = try getArr(doc.root.get("DynamicSymbols").?);
    if (dsyms.len != 0) return HsacoError.InvalidEntrySymbol;

    return .{
        .chip_flag = chip.mach_name,
        .abi_version = hdr.abi_version,
    };
}

pub const CppValidatedBody = struct {
    chip_flag: []const u8,
    abi_version: u64,
    kernels: []CppKernelRef,
    hip_cuid_name: ?[]const u8,
    meta_doc: metadata.ParsedMetadata,

    pub fn deinit(self: *CppValidatedBody, allocator: std.mem.Allocator) void {
        self.meta_doc.deinit(allocator);
        allocator.free(self.kernels);
        self.* = undefined;
    }
};

/// Single-owner body for `validateCppRelocatableObjectJson`, operating on an already-parsed
/// top-level `llvm-readobj` object map (used both by the JSON entry point and by the exhaustive
/// zero-sampling leaf-mutation test).
pub fn validateCppRelocatableObjectRoot(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    chip_name: []const u8,
    expected_entries: []const []const u8,
) HsacoError!CppValidatedBody {
    if (expected_entries.len == 0 or expected_entries.len > MAX_EXTRA_ENTRIES) {
        return HsacoError.MalformedContract;
    }
    for (expected_entries, 0..) |e, i| {
        if (!isValidKernelEntryName(e)) return HsacoError.MalformedContract;
        for (expected_entries[i + 1 ..]) |o| {
            if (std.mem.eql(u8, e, o)) return HsacoError.MalformedContract;
        }
    }

    const chip = try claims.lookupChipSpec(chip_name);
    try expectExactKeys(root, REQUIRED_TOP_LEVEL_KEYS, HsacoError.MissingReadobjSection);

    const hdr = try validateHeaderAndSummary(root, chip, true);
    const secs = try parseAndValidateSections(allocator, root, hdr, true, true);
    defer freeSections(allocator, secs);
    try validateProgramHeaders(root, hdr, secs, true, false);
    try validateDynamicSection(root, secs, true);

    const dsyms_arr = try getArr(root.get("DynamicSymbols").?);
    if (dsyms_arr.len != 0) return HsacoError.InvalidEntrySymbol;
    try validateHashTables(allocator, root, secs, &.{}, true);

    const strtab = (findSectionByName(secs, ".strtab") orelse return HsacoError.InvalidSectionHeader).data_bytes orelse return HsacoError.InvalidSectionHeader;
    const syms = try parseSymbolTable(allocator, root.get("Symbols").?, secs, strtab);
    defer allocator.free(syms);

    var fn_syms: [MAX_EXTRA_ENTRIES]?ParsedSymbol = undefined;
    var kd_syms: [MAX_EXTRA_ENTRIES]?ParsedSymbol = undefined;
    var hip_cuid: ?ParsedSymbol = null;
    try validateSymtabAndExtractKernels(
        syms,
        secs,
        expected_entries,
        true,
        true,
        fn_syms[0..expected_entries.len],
        kd_syms[0..expected_entries.len],
        &hip_cuid,
    );

    try validateRelocationsEtRel(root, secs, syms, expected_entries);

    var meta_doc = (try validateNoteSectionAndParseMetadata(allocator, root, secs, chip, true)) orelse return HsacoError.MetadataMismatch;
    errdefer meta_doc.deinit(allocator);
    if (meta_doc.kernels.len != expected_entries.len) return HsacoError.MetadataMismatch;

    const rodata = findSectionByName(secs, ".rodata") orelse return HsacoError.MissingRodataSection;
    var krefs = try allocator.alloc(CppKernelRef, expected_entries.len);
    errdefer allocator.free(krefs);

    for (expected_entries, 0..) |ename, i| {
        const kd_bytes = try readKdBytes(rodata, kd_syms[i].?);
        const kd = try claims.validateCppCodegenKd(&kd_bytes, chip, null);

        var rec_found: ?metadata.KernelRecord = null;
        for (meta_doc.kernels) |kr| {
            if (std.mem.eql(u8, kr.name, ename)) {
                rec_found = kr;
                break;
            }
        }
        const rec = rec_found orelse return HsacoError.MetadataMismatch;
        try checkMetadataMatchesKd(rec, kd, chip);

        krefs[i] = .{
            .name = rec.name,
            .fn_size_bytes = fn_syms[i].?.size,
            .fn_other = fn_syms[i].?.other_value,
            .kd_other = kd_syms[i].?.other_value,
            .kd_bytes = kd_bytes,
            .kd = kd,
            .meta = rec,
        };
    }

    return .{
        .chip_flag = chip.mach_name,
        .abi_version = hdr.abi_version,
        .kernels = krefs,
        .hip_cuid_name = if (hip_cuid) |hc| hc.name else null,
        .meta_doc = meta_doc,
    };
}

/// Piece 1b: Validate a standalone C++ ET_REL object (`smoke_rel.o`) through the full claim table
/// (ELF header, 32-bit `e_flags`, closed sections, closed symbols, `.rela.rodata` relocations,
/// all 512 `.kd` bits via `validateCppCodegenKd`, and strict 3-level `NT_AMDGPU_METADATA` YAML).
/// Returns the verified reference set used to check combined asm+C++ HSACO objects.
pub fn validateCppRelocatableObjectJson(
    allocator: std.mem.Allocator,
    raw_json: []const u8,
    chip_name: []const u8,
    expected_entries: []const []const u8,
) HsacoError!CppReferenceReport {
    var doc = try parseRootObject(allocator, raw_json);
    errdefer doc.parsed.deinit();

    const body = try validateCppRelocatableObjectRoot(allocator, doc.root, chip_name, expected_entries);
    return .{
        .chip_flag = body.chip_flag,
        .abi_version = body.abi_version,
        .kernels = body.kernels,
        .hip_cuid_name = body.hip_cuid_name,
        .meta_doc = body.meta_doc,
        .parsed_json = doc.parsed,
    };
}

/// Single-owner body for `validateHsacoJson`, operating on an already-parsed top-level
/// `llvm-readobj` object map and an optional pre-validated `CppReferenceReport`.
pub fn validateHsacoRoot(
    allocator: std.mem.Allocator,
    root: std.json.ObjectMap,
    contract: AsmKernelContract,
    require_precise: bool,
    cpp_ref_opt: ?*const CppReferenceReport,
    extra_entries: []const []const u8,
) HsacoError!HsacoReport {
    if (extra_entries.len > MAX_EXTRA_ENTRIES) return HsacoError.TooManyExtraEntries;
    if (!isValidKernelEntryName(contract.entry)) return HsacoError.MalformedContract;
    if (contract.vgpr_count == 0 or contract.vgpr_count > MAX_VGPR_COUNT) return HsacoError.VgprCountMismatch;

    const chip = try claims.lookupChipSpec(contract.chip);
    const granule_step = try vgprGranuleStep(contract.chip, contract.wave_size);
    if (require_precise and !contract.fp_mode.isPreciseCompatible()) {
        return HsacoError.NonPreciseFpMode;
    }

    const is_combined = extra_entries.len > 0;
    if (!is_combined and cpp_ref_opt != null) return HsacoError.MalformedContract;
    if (is_combined and cpp_ref_opt == null) return HsacoError.MissingCppReference;

    // Duplicate/overlap check on extra_entries vs primary.
    for (extra_entries, 0..) |ex, i| {
        if (std.mem.eql(u8, ex, contract.entry)) return HsacoError.DuplicateEntrySymbol;
        for (extra_entries[i + 1 ..]) |o| {
            if (std.mem.eql(u8, ex, o)) return HsacoError.DuplicateEntrySymbol;
        }
    }

    try expectExactKeys(root, REQUIRED_TOP_LEVEL_KEYS, HsacoError.MissingReadobjSection);

    const hdr = try validateHeaderAndSummary(root, chip, false);
    const secs = try parseAndValidateSections(allocator, root, hdr, false, is_combined);
    defer freeSections(allocator, secs);
    try validateProgramHeaders(root, hdr, secs, false, is_combined);
    try validateDynamicSection(root, secs, false);

    // ET_DYN must carry zero dynamic relocations.
    const relocs_arr = try getArr(root.get("Relocations").?);
    if (relocs_arr.len != 0) return HsacoError.UnexpectedRelocation;

    const strtab = (findSectionByName(secs, ".strtab") orelse return HsacoError.InvalidSectionHeader).data_bytes orelse return HsacoError.InvalidSectionHeader;
    const dynstr = (findSectionByName(secs, ".dynstr") orelse return HsacoError.InvalidSectionHeader).data_bytes orelse return HsacoError.InvalidSectionHeader;

    const syms = try parseSymbolTable(allocator, root.get("Symbols").?, secs, strtab);
    defer allocator.free(syms);
    const dsyms = try parseSymbolTable(allocator, root.get("DynamicSymbols").?, secs, dynstr);
    defer allocator.free(dsyms);

    // Build closed kernel set: primary + extras.
    var all_names_buf: [MAX_EXTRA_ENTRIES + 1][]const u8 = undefined;
    all_names_buf[0] = contract.entry;
    for (extra_entries, 0..) |ex, i| all_names_buf[1 + i] = ex;
    const all_names = all_names_buf[0 .. 1 + extra_entries.len];

    var fn_syms: [MAX_EXTRA_ENTRIES + 1]?ParsedSymbol = undefined;
    var kd_syms: [MAX_EXTRA_ENTRIES + 1]?ParsedSymbol = undefined;
    var hip_cuid: ?ParsedSymbol = null;
    try validateSymtabAndExtractKernels(
        syms,
        secs,
        all_names,
        false,
        is_combined,
        fn_syms[0..all_names.len],
        kd_syms[0..all_names.len],
        &hip_cuid,
    );

    // `.dynsym` must match `.symtab` Globals field-for-field, and SysV + GNU hash tables must match `.dynsym`.
    try validateDynsymAgreement(dsyms, syms, secs);
    try validateHashTables(allocator, root, secs, dsyms, false);

    // Validate primary kernel's 512-bit `.kd` through `KD_CLAIMS`.
    const rodata = findSectionByName(secs, ".rodata") orelse return HsacoError.MissingRodataSection;
    const primary_kd_bytes = try readKdBytes(rodata, kd_syms[0].?);
    const primary_eoff = try expectedEntryOffset(fn_syms[0].?, kd_syms[0].?);
    const aligned_vgprs = std.mem.alignForward(u32, contract.vgpr_count, granule_step);
    const expected_vgpr_gran: u32 = (aligned_vgprs / granule_step) - 1;
    if (expected_vgpr_gran > std.math.maxInt(u6)) return HsacoError.VgprCountMismatch;

    const expected_sgpr_gran: u4 = if (chip.has_sgpr_granule) blk: {
        const sc = contract.sgpr_count orelse return HsacoError.MalformedContract;
        if (sc == 0 or sc > chip.max_sgpr_count) return HsacoError.MalformedContract;
        const aligned_sgprs = std.mem.alignForward(u32, sc, 8);
        const g: u32 = (aligned_sgprs / 8) - 1;
        break :blk @intCast(g);
    } else blk: {
        if (contract.sgpr_count != null) return HsacoError.MalformedContract;
        break :blk 0;
    };
    const expected_acc_gran: u6 = if (chip.has_cdna_accum_offset) blk: {
        const aligned_acc = std.mem.alignForward(u32, contract.vgpr_count, 4);
        const g: u32 = (aligned_acc / 4) - 1;
        if (g > std.math.maxInt(u6)) return HsacoError.KdRsrc3Mismatch;
        break :blk @intCast(g);
    } else 0;

    const primary_kd = try claims.evalKdClaims(&primary_kd_bytes, .{
        .chip = chip,
        .require_precise = require_precise,
        .expected_entry_offset = primary_eoff,
        .lds_bytes = contract.lds_bytes,
        .kernarg_bytes = contract.kernarg_bytes,
        .vgpr_granule = @intCast(expected_vgpr_gran),
        .sgpr_granule = expected_sgpr_gran,
        .accum_offset_granule = expected_acc_gran,
        .wave_size = contract.wave_size,
        .fp_mode = contract.fp_mode,
        .sgpr_inputs = contract.sgpr_inputs,
        .vgpr_inputs = contract.vgpr_inputs,
    });

    // Validate notes and strict 3-level metadata (0 notes for standalone asm; 1 note for combined).
    var meta_opt = try validateNoteSectionAndParseMetadata(allocator, root, secs, chip, is_combined);
    defer if (meta_opt) |*m| m.deinit(allocator);

    // Piece 1b: verify every extra C++ kernel against its validated standalone ET_REL reference.
    if (is_combined) {
        const cpp_ref = cpp_ref_opt.?;
        const comb_meta = meta_opt orelse return HsacoError.MetadataMismatch;

        // `__hip_cuid_*` presence and name must match standalone C++ object.
        if (cpp_ref.hip_cuid_name) |want_cuid| {
            const got_cuid = hip_cuid orelse return HsacoError.CppReferenceMismatch;
            if (!std.mem.eql(u8, got_cuid.name, want_cuid)) return HsacoError.CppReferenceMismatch;
        } else if (hip_cuid != null) {
            return HsacoError.CppReferenceMismatch;
        }

        // Combined metadata must cover the C++ extras ONLY; a record for the asm primary is refused.
        if (comb_meta.kernels.len != extra_entries.len) return HsacoError.MetadataMismatch;
        for (comb_meta.kernels) |kr| {
            if (std.mem.eql(u8, kr.name, contract.entry)) return HsacoError.MetadataMismatch;
        }

        for (extra_entries, 0..) |ename, i| {
            const ref = cpp_ref.kernels[i];
            const fn_s = fn_syms[1 + i].?;
            const kd_s = kd_syms[1 + i].?;

            if (fn_s.size != ref.fn_size_bytes or fn_s.other_value != ref.fn_other or kd_s.other_value != ref.kd_other) {
                return HsacoError.CppReferenceMismatch;
            }

            const comb_kd_bytes = try readKdBytes(rodata, kd_s);
            const comb_eoff = try expectedEntryOffset(fn_s, kd_s);
            // Run all 512 bits through KD_CLAIMS with C++ codegen rules first (catches individual bit flips with named errors).
            const comb_kd = try claims.validateCppCodegenKd(&comb_kd_bytes, chip, comb_eoff);
            // Then enforce exact 56-byte non-offset identity vs standalone C++ ET_REL (bytes 0..16 and 24..64).
            if (!std.mem.eql(u8, comb_kd_bytes[0..16], ref.kd_bytes[0..16]) or
                !std.mem.eql(u8, comb_kd_bytes[24..64], ref.kd_bytes[24..64]))
            {
                return HsacoError.CppReferenceMismatch;
            }

            // Combined metadata record must equal standalone C++ ET_REL record and match comb_kd.
            var rec_found: ?metadata.KernelRecord = null;
            for (comb_meta.kernels) |kr| {
                if (std.mem.eql(u8, kr.name, ename)) {
                    rec_found = kr;
                    break;
                }
            }
            const comb_rec = rec_found orelse return HsacoError.MetadataMismatch;
            try checkMetadataMatchesKd(comb_rec, comb_kd, chip);
            if (!comb_rec.eql(ref.meta)) return HsacoError.CppReferenceMismatch;
        }
    }

    return .{
        .chip_flag = chip.mach_name,
        .abi_version = hdr.abi_version,
        .entry = contract.entry,
        .fn_size_bytes = fn_syms[0].?.size,
        .kd = primary_kd,
        .extra_entries_verified = extra_entries.len,
        .metadata_note_count = if (is_combined) 1 else 0,
        .metadata_matched_entry = false,
    };
}

/// Validate a linked ET_DYN HSACO code object (`llvm-readobj` JSON with `READOBJ_FLAGS`)
/// against `contract` and (when `extra_entries.len > 0`) its validated standalone C++ ET_REL
/// reference `cpp_ref_json_opt` (Piece 1b).
pub fn validateHsacoJson(
    allocator: std.mem.Allocator,
    raw_json: []const u8,
    contract: AsmKernelContract,
    require_precise: bool,
    cpp_ref_json_opt: ?[]const u8,
    extra_entries: []const []const u8,
) HsacoError!HsacoReport {
    const is_combined = extra_entries.len > 0;
    if (!is_combined and cpp_ref_json_opt != null) return HsacoError.MalformedContract;
    if (is_combined and cpp_ref_json_opt == null) return HsacoError.MissingCppReference;

    // Piece 1b: validate the standalone C++ ET_REL object first through the same claim table.
    var cpp_ref_opt: ?CppReferenceReport = if (is_combined)
        try validateCppRelocatableObjectJson(allocator, cpp_ref_json_opt.?, contract.chip, extra_entries)
    else
        null;
    defer if (cpp_ref_opt) |*cr| cr.deinit(allocator);

    var doc = try parseRootObject(allocator, raw_json);
    defer doc.parsed.deinit();

    const cpp_ref_ptr: ?*const CppReferenceReport = if (cpp_ref_opt) |*cr| cr else null;
    return try validateHsacoRoot(allocator, doc.root, contract, require_precise, cpp_ref_ptr, extra_entries);
}

test {
    _ = @import("hsaco_validator_tests.zig");
}
