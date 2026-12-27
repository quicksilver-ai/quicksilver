// SPDX-License-Identifier: Apache-2.0
//! Single owner for Mach-O 64-bit / Fat and ELF32/ELF64 header, load-command,
//! program-header, and ready-built dynamic-link inspection (#1641).
//!
//! Shared across:
//! - `inspect.zig` (`qpk inspect`): Mach-O 64 header, load-command iteration, Fat slice decoding,
//!   and ELF constants.
//! - `scanner.zig` (`qpk scan`): thin/fat Mach-O `MH_DYLIB` and ELF `ET_DYN` (no `PT_INTERP`)
//!   shared-library verification.
//! - `publish_release.zig` & `release_fetch.zig` (Gate 3): bounded ready-built native binary
//!   inspection (OS/arch, role, macOS `minos`, `LC_CODE_SIGNATURE` on `arm64`, system-only
//!   dylib dependencies, clean `LC_ID_DYLIB`/`LC_RPATH`, and ELF `PT_DYNAMIC` hygiene).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");

const Allocator = std.mem.Allocator;

// =============================================================================
// Shared Mach-O / Fat / ELF constants (single owner)
// =============================================================================

pub const MH_MAGIC_32: u32 = 0xfeedface;
pub const MH_CIGAM_32: u32 = 0xcefaedfe;
pub const MH_MAGIC_64: u32 = 0xfeedfacf;
pub const MH_CIGAM_64: u32 = 0xcffaedfe;
pub const FAT_MAGIC: u32 = 0xcafebabe;
pub const FAT_MAGIC_64: u32 = 0xcafebabf;

pub const CPU_TYPE_X86_64: u32 = 0x01000007;
pub const CPU_TYPE_ARM64: u32 = 0x0100000c;

pub const MH_EXECUTE: u32 = 2;
pub const MH_DYLIB: u32 = 6;

pub const LC_SYMTAB: u32 = 0x00000002;
pub const LC_LOAD_DYLIB: u32 = 0x0000000c;
pub const LC_ID_DYLIB: u32 = 0x0000000d;
pub const LC_SEGMENT_64: u32 = 0x00000019;
pub const LC_LOAD_WEAK_DYLIB: u32 = 0x80000018;
pub const LC_RPATH: u32 = 0x8000001c;
pub const LC_CODE_SIGNATURE: u32 = 0x0000001d;
pub const LC_REEXPORT_DYLIB: u32 = 0x8000001f;
pub const LC_LAZY_LOAD_DYLIB: u32 = 0x00000020;
pub const LC_LOAD_UPWARD_DYLIB: u32 = 0x80000023;
pub const LC_VERSION_MIN_MACOSX: u32 = 0x00000024;
pub const LC_BUILD_VER_CMD: u32 = 0x00000032;

pub const ELF_MAGIC = "\x7fELF";
pub const ELFCLASS32: u8 = 1;
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const ELFDATA2MSB: u8 = 2;
pub const ET_EXEC: u16 = 2;
pub const ET_DYN: u16 = 3;
pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;
pub const PT_LOAD: u32 = 1;
pub const PT_DYNAMIC: u32 = 2;
pub const PT_INTERP: u32 = 3;
pub const DT_NULL: i64 = 0;
pub const DT_NEEDED: i64 = 1;
pub const DT_STRTAB: i64 = 5;
pub const DT_STRSZ: i64 = 10;
pub const DT_RPATH: i64 = 15;
pub const DT_RUNPATH: i64 = 29;

pub const MAX_HEADER_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_ELF_PHDRS: u16 = 256;
pub const MAX_ELF_DYN_ENTRIES: usize = 4096;
pub const MAX_ELF_STRTAB_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_FAT_ARCHES: u32 = 16;
const MAX_BINARY_FILE_BYTES: usize = 1024 * 1024 * 1024;

// =============================================================================
// Public types
// =============================================================================

pub const BinaryRole = enum {
    executable,
    shared_library,
};

pub const VersionTriple = struct {
    major: u32,
    minor: u32,
    patch: u32,

    /// Formats `major.minor` when `patch == 0`, else `major.minor.patch`.
    pub fn formatBuf(self: VersionTriple, buf: []u8) std.fmt.BufPrintError![]const u8 {
        if (self.patch == 0) {
            return std.fmt.bufPrint(buf, "{d}.{d}", .{ self.major, self.minor });
        }
        return std.fmt.bufPrint(buf, "{d}.{d}.{d}", .{ self.major, self.minor, self.patch });
    }
};

pub const InspectPolicy = struct {
    expected_os: []const u8,
    expected_arch: []const u8,
    role: BinaryRole,
    /// Required upper bound on macOS `LC_BUILD_VERSION minos` (and `LC_VERSION_MIN_MACOSX`).
    max_minos: ?VersionTriple = null,
    /// Under D1, macOS `arm64` Mach-O binaries require an embedded `LC_CODE_SIGNATURE`.
    require_code_signature_on_macos_arm64: bool = true,
};

pub const InspectResult = struct {
    minos: ?VersionTriple = null,
    has_code_signature: bool = false,
};

pub const Error = error{
    OutOfMemory,
    IoFailed,
    PathEscape,
    NotRegular,
    InvalidBinaryHeader,
    WrongOsOrArch,
    WrongBinaryRole,
    MinOsExceeded,
    MissingCodeSignature,
    DisallowedDynamicLibPath,
    DisallowedRpath,
};

/// Single bounded binary reader abstraction over either an open `fsopen.Fd` or an in-memory slice.
pub const Source = union(enum) {
    fd: struct { fd: fsopen.Fd, size: u64 },
    bytes: []const u8,

    pub fn len(self: Source) u64 {
        return switch (self) {
            .fd => |f| f.size,
            .bytes => |b| b.len,
        };
    }

    pub fn readExact(self: Source, offset: u64, dst: []u8) Error!void {
        const end = std.math.add(u64, offset, dst.len) catch return error.InvalidBinaryHeader;
        if (end > self.len()) return error.InvalidBinaryHeader;
        switch (self) {
            .fd => |f| fsopen.preadExact(f.fd, offset, dst) catch |err| return mapFsErr(err),
            .bytes => |b| {
                const start: usize = std.math.cast(usize, offset) orelse return error.InvalidBinaryHeader;
                const stop: usize = std.math.cast(usize, end) orelse return error.InvalidBinaryHeader;
                @memcpy(dst, b[start..stop]);
            },
        }
    }
};

// =============================================================================
// Shared Mach-O / Fat / ELF walkers (used by inspect.zig, scanner.zig, Gate 3)
// =============================================================================

pub const FatSlice = struct {
    cputype: u32,
    offset: u64,
    size: u64,
};

pub const FatHeaderInfo = struct {
    is_fat64: bool,
    nfat: u32,
};

pub fn parseFatHeader(lead: []const u8) ?FatHeaderInfo {
    if (lead.len < 8) return null;
    const magic_be = std.mem.readInt(u32, lead[0..4], .big);
    const is_fat64 = switch (magic_be) {
        FAT_MAGIC => false,
        FAT_MAGIC_64 => true,
        else => return null,
    };
    const nfat = std.mem.readInt(u32, lead[4..8], .big);
    return .{ .is_fat64 = is_fat64, .nfat = nfat };
}

fn decodeFatSliceAt(table: []const u8, is_fat64: bool, i: usize, total_len: u64) ?FatSlice {
    const entry_sz: usize = if (is_fat64) 32 else 20;
    const eoff = i * entry_sz;
    if (eoff + entry_sz > table.len) return null;
    const cpu = std.mem.readInt(u32, table[eoff..][0..4], .big);
    const s_off: u64 = if (is_fat64)
        std.mem.readInt(u64, table[eoff + 8 ..][0..8], .big)
    else
        std.mem.readInt(u32, table[eoff + 8 ..][0..4], .big);
    const s_sz: u64 = if (is_fat64)
        std.mem.readInt(u64, table[eoff + 16 ..][0..8], .big)
    else
        std.mem.readInt(u32, table[eoff + 12 ..][0..4], .big);
    const s_end, const ov = @addWithOverflow(s_off, s_sz);
    if (ov != 0 or s_end > total_len) return null;
    return .{ .cputype = cpu, .offset = s_off, .size = s_sz };
}

/// Decodes a Universal/Fat Mach-O slice table from `src`, validating every slice's
/// bounds against `src.len()`. Caller owns the returned slice.
pub fn decodeFatTableAlloc(a: Allocator, src: Source, max_arches: u32) Error![]FatSlice {
    if (src.len() < 8) return error.InvalidBinaryHeader;
    var lead: [8]u8 = undefined;
    try src.readExact(0, &lead);
    const fh = parseFatHeader(&lead) orelse return error.WrongOsOrArch;
    if (fh.nfat == 0 or fh.nfat > max_arches) return error.InvalidBinaryHeader;
    const entry_sz: usize = if (fh.is_fat64) 32 else 20;
    const table_len = std.math.mul(usize, fh.nfat, entry_sz) catch return error.InvalidBinaryHeader;
    const table_end = std.math.add(u64, 8, table_len) catch return error.InvalidBinaryHeader;
    if (table_end > src.len()) return error.InvalidBinaryHeader;

    const table = try a.alloc(u8, table_len);
    defer a.free(table);
    try src.readExact(8, table);

    const out = try a.alloc(FatSlice, fh.nfat);
    errdefer a.free(out);
    for (0..fh.nfat) |i| {
        out[i] = decodeFatSliceAt(table, fh.is_fat64, i, src.len()) orelse return error.InvalidBinaryHeader;
    }
    return out;
}

/// Checks thin Mach-O 32/64 header magic and `filetype == MH_DYLIB`.
pub fn isThinMachoDylib(hdr: []const u8) bool {
    if (hdr.len < 16) return false;
    const magic_be = std.mem.readInt(u32, hdr[0..4], .big);
    return switch (magic_be) {
        MH_MAGIC_32, MH_MAGIC_64 => std.mem.readInt(u32, hdr[12..16], .big) == MH_DYLIB,
        MH_CIGAM_32, MH_CIGAM_64 => std.mem.readInt(u32, hdr[12..16], .little) == MH_DYLIB,
        else => false,
    };
}

/// Checks whether `bytes` is a thin Mach-O `MH_DYLIB` or a Universal/Fat32/Fat64 Mach-O
/// whose every arch slice is an in-bounds `MH_DYLIB`.
pub fn isValidMachoSharedLib(bytes: []const u8, max_arches: u32) bool {
    if (isThinMachoDylib(bytes)) return true;
    const fh = parseFatHeader(bytes) orelse return false;
    if (fh.nfat == 0 or fh.nfat > max_arches) return false;
    const entry_sz: usize = if (fh.is_fat64) 32 else 20;
    const table_len, const ov1 = @mulWithOverflow(@as(usize, fh.nfat), entry_sz);
    if (ov1 != 0) return false;
    const table_end, const ov2 = @addWithOverflow(@as(usize, 8), table_len);
    if (ov2 != 0 or table_end > bytes.len) return false;
    const table = bytes[8..table_end];
    for (0..fh.nfat) |i| {
        const sl = decodeFatSliceAt(table, fh.is_fat64, i, bytes.len) orelse return false;
        if (sl.size < 16) return false;
        const start: usize = std.math.cast(usize, sl.offset) orelse return false;
        if (start + 16 > bytes.len) return false;
        if (!isThinMachoDylib(bytes[start .. start + 16])) return false;
    }
    return true;
}

pub const Macho64Header = struct {
    endian: std.builtin.Endian,
    cputype: u32,
    filetype: u32,
    ncmds: u32,
    sizeofcmds: u32,
    cmds_end: usize,
};

pub fn parseMacho64Header(hdr32: []const u8, slice_size: u64) Error!Macho64Header {
    if (hdr32.len < 32 or slice_size < 32) return error.InvalidBinaryHeader;
    const magic_le = std.mem.readInt(u32, hdr32[0..4], .little);
    const endian: std.builtin.Endian = if (magic_le == MH_MAGIC_64)
        .little
    else if (magic_le == MH_CIGAM_64)
        .big
    else
        return error.WrongOsOrArch;
    const cputype = std.mem.readInt(u32, hdr32[4..8], endian);
    const filetype = std.mem.readInt(u32, hdr32[12..16], endian);
    const ncmds = std.mem.readInt(u32, hdr32[16..20], endian);
    const sizeofcmds = std.mem.readInt(u32, hdr32[20..24], endian);
    const cmds_end_u64 = std.math.add(u64, 32, sizeofcmds) catch return error.InvalidBinaryHeader;
    if (cmds_end_u64 > slice_size or cmds_end_u64 > MAX_HEADER_BYTES) return error.InvalidBinaryHeader;
    const cmds_end: usize = std.math.cast(usize, cmds_end_u64) orelse return error.InvalidBinaryHeader;
    return .{
        .endian = endian,
        .cputype = cputype,
        .filetype = filetype,
        .ncmds = ncmds,
        .sizeofcmds = sizeofcmds,
        .cmds_end = cmds_end,
    };
}

pub const MachoLoadCmd = struct {
    cmd: u32,
    offset: usize,
    size: usize,
};

pub const MachoLoadCmdIter = struct {
    bytes: []const u8,
    endian: std.builtin.Endian,
    cmds_end: usize,
    remaining: u32,
    offset: usize = 32,

    pub fn init(bytes: []const u8, hdr: Macho64Header) Error!MachoLoadCmdIter {
        if (hdr.cmds_end > bytes.len) return error.InvalidBinaryHeader;
        return .{
            .bytes = bytes,
            .endian = hdr.endian,
            .cmds_end = hdr.cmds_end,
            .remaining = hdr.ncmds,
            .offset = 32,
        };
    }

    pub fn next(self: *MachoLoadCmdIter) Error!?MachoLoadCmd {
        if (self.remaining == 0) return null;
        if (self.offset + 8 > self.cmds_end) return error.InvalidBinaryHeader;
        const cmd = std.mem.readInt(u32, self.bytes[self.offset..][0..4], self.endian);
        const cmdsize = std.mem.readInt(u32, self.bytes[self.offset + 4 ..][0..4], self.endian);
        if (cmdsize < 8) return error.InvalidBinaryHeader;
        const next_off = std.math.add(usize, self.offset, cmdsize) catch return error.InvalidBinaryHeader;
        if (next_off > self.cmds_end) return error.InvalidBinaryHeader;
        const out: MachoLoadCmd = .{ .cmd = cmd, .offset = self.offset, .size = cmdsize };
        self.offset = next_off;
        self.remaining -= 1;
        return out;
    }
};

pub const ElfHeaderInfo = struct {
    ei_class: u8,
    endian: std.builtin.Endian,
    e_type: u16,
    e_machine: u16,
    phoff: u64,
    phentsize: u16,
    phnum: u16,
};

fn parseElfHeaderOpt(hdr: []const u8, file_size: u64, max_phnum: u16) ?ElfHeaderInfo {
    if (hdr.len < 52 or file_size < 52) return null;
    if (!std.mem.eql(u8, hdr[0..4], ELF_MAGIC)) return null;
    const ei_class = hdr[4];
    const endian: std.builtin.Endian = switch (hdr[5]) {
        ELFDATA2LSB => .little,
        ELFDATA2MSB => .big,
        else => return null,
    };
    const e_type = std.mem.readInt(u16, hdr[16..18], endian);
    const e_machine = std.mem.readInt(u16, hdr[18..20], endian);

    var phoff: u64 = 0;
    var phentsize: u16 = 0;
    var phnum: u16 = 0;
    var min_phent: u16 = 0;
    switch (ei_class) {
        ELFCLASS32 => {
            phoff = std.mem.readInt(u32, hdr[28..32], endian);
            phentsize = std.mem.readInt(u16, hdr[42..44], endian);
            phnum = std.mem.readInt(u16, hdr[44..46], endian);
            min_phent = 32;
        },
        ELFCLASS64 => {
            if (hdr.len < 64 or file_size < 64) return null;
            phoff = std.mem.readInt(u64, hdr[32..40], endian);
            phentsize = std.mem.readInt(u16, hdr[54..56], endian);
            phnum = std.mem.readInt(u16, hdr[56..58], endian);
            min_phent = 56;
        },
        else => return null,
    }
    if (phnum > 0) {
        if (phnum > max_phnum or phentsize < min_phent) return null;
        const ph_total, const ov1 = @mulWithOverflow(@as(u64, phnum), @as(u64, phentsize));
        if (ov1 != 0) return null;
        const ph_end, const ov2 = @addWithOverflow(phoff, ph_total);
        if (ov2 != 0 or ph_end > file_size) return null;
    }
    return .{
        .ei_class = ei_class,
        .endian = endian,
        .e_type = e_type,
        .e_machine = e_machine,
        .phoff = phoff,
        .phentsize = phentsize,
        .phnum = phnum,
    };
}

/// Parses ELF32 or ELF64 header and validates program-header table bounds against `file_size`.
pub fn parseElfHeader(hdr: []const u8, file_size: u64, max_phnum: u16) Error!ElfHeaderInfo {
    if (hdr.len < 52 or file_size < 52) return error.InvalidBinaryHeader;
    if (!std.mem.eql(u8, hdr[0..4], ELF_MAGIC)) return error.WrongOsOrArch;
    return parseElfHeaderOpt(hdr, file_size, max_phnum) orelse error.InvalidBinaryHeader;
}

/// Checks whether `bytes` is an ELF32/ELF64 `ET_DYN` shared object with no `PT_INTERP` header.
pub fn isValidElfSharedLib(bytes: []const u8, max_phnum: u16) bool {
    const info = parseElfHeaderOpt(bytes, bytes.len, max_phnum) orelse return false;
    if (info.e_type != ET_DYN) return false;
    for (0..info.phnum) |i| {
        const off: usize = @intCast(info.phoff + @as(u64, i) * info.phentsize);
        const p_type = std.mem.readInt(u32, bytes[off..][0..4], info.endian);
        if (p_type == PT_INTERP) return false;
    }
    return true;
}

// =============================================================================
// Version parsing & dynamic-link policy helpers
// =============================================================================

/// Parses a dotted numeric version (`"15"`, `"15.0"`, `"26.2"`, `"26.2.1"`).
/// Rejects empty strings, empty segments, non-ASCII-digit characters, and >3 segments.
pub fn parseVersion(raw: []const u8) ?VersionTriple {
    const s = std.mem.trim(u8, raw, " \t\r\n");
    if (s.len == 0) return null;
    var parts: [3]u32 = .{ 0, 0, 0 };
    var idx: usize = 0;
    var it = std.mem.splitScalar(u8, s, '.');
    while (it.next()) |seg| {
        if (idx >= 3 or seg.len == 0) return null;
        var acc: u32 = 0;
        for (seg) |c| {
            if (c < '0' or c > '9') return null;
            const mul_r = @mulWithOverflow(acc, @as(u32, 10));
            if (mul_r[1] != 0) return null;
            const add_r = @addWithOverflow(mul_r[0], @as(u32, c - '0'));
            if (add_r[1] != 0) return null;
            acc = add_r[0];
        }
        parts[idx] = acc;
        idx += 1;
    }
    if (idx == 0) return null;
    return .{ .major = parts[0], .minor = parts[1], .patch = parts[2] };
}

pub fn compareVersion(a: VersionTriple, b: VersionTriple) std.math.Order {
    if (a.major != b.major) return std.math.order(a.major, b.major);
    if (a.minor != b.minor) return std.math.order(a.minor, b.minor);
    return std.math.order(a.patch, b.patch);
}

fn hasDotDotSegment(path: []const u8) bool {
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return true;
    }
    return false;
}

fn isAllowedMachoLoadDylib(path: []const u8) bool {
    if (path.len == 0 or hasDotDotSegment(path)) return false;
    return std.mem.startsWith(u8, path, "/usr/lib/") or
        std.mem.startsWith(u8, path, "/System/Library/Frameworks/");
}

fn isAllowedMachoIdDylib(path: []const u8) bool {
    if (path.len == 0 or hasDotDotSegment(path)) return false;
    if (std.mem.startsWith(u8, path, "@rpath/") or std.mem.startsWith(u8, path, "@loader_path/")) {
        return true;
    }
    return path[0] != '/';
}

fn isAllowedMachoRpath(path: []const u8) bool {
    if (path.len == 0 or hasDotDotSegment(path)) return false;
    return std.mem.eql(u8, path, "@loader_path") or
        std.mem.startsWith(u8, path, "@loader_path/") or
        std.mem.eql(u8, path, "@executable_path") or
        std.mem.startsWith(u8, path, "@executable_path/");
}

fn isAllowedElfNeeded(path: []const u8) bool {
    if (path.len == 0 or hasDotDotSegment(path)) return false;
    if (std.mem.indexOfScalar(u8, path, '/') == null) return true;
    return std.mem.startsWith(u8, path, "/lib/") or
        std.mem.startsWith(u8, path, "/lib64/") or
        std.mem.startsWith(u8, path, "/usr/lib/");
}

/// Rejects empty ELF rpath entries (which POSIX ld.so interprets as CWD `.`) and any non-`$ORIGIN` path.
fn isAllowedElfRpathEntry(entry: []const u8) bool {
    if (entry.len == 0 or hasDotDotSegment(entry)) return false;
    return std.mem.eql(u8, entry, "$ORIGIN") or
        std.mem.startsWith(u8, entry, "$ORIGIN/") or
        std.mem.eql(u8, entry, "${ORIGIN}") or
        std.mem.startsWith(u8, entry, "${ORIGIN}/");
}

fn expectedMachoCpuType(arch: []const u8) ?u32 {
    if (std.mem.eql(u8, arch, "arm64")) return CPU_TYPE_ARM64;
    if (std.mem.eql(u8, arch, "x86_64")) return CPU_TYPE_X86_64;
    return null;
}

fn expectedElfMachine(arch: []const u8) ?u16 {
    if (std.mem.eql(u8, arch, "x86_64")) return EM_X86_64;
    if (std.mem.eql(u8, arch, "arm64")) return EM_AARCH64;
    return null;
}

fn extractCStringInSlice(buf: []const u8, offset: usize) ?[]const u8 {
    if (offset >= buf.len) return null;
    const tail = buf[offset..];
    const nul = std.mem.indexOfScalar(u8, tail, 0) orelse tail.len;
    return tail[0..nul];
}

fn decodeMachoVersion(packed_ver: u32) VersionTriple {
    return .{
        .major = (packed_ver >> 16) & 0xffff,
        .minor = (packed_ver >> 8) & 0xff,
        .patch = packed_ver & 0xff,
    };
}

// =============================================================================
// Gate 3 Inspection (single implementation via Source)
// =============================================================================

fn inspectMachoThinSlice(
    a: Allocator,
    src: Source,
    slice_off: u64,
    slice_size: u64,
    policy: InspectPolicy,
    require_exact_arch: bool,
) Error!InspectResult {
    var hdr32: [32]u8 = undefined;
    try src.readExact(slice_off, &hdr32);
    const hdr = try parseMacho64Header(&hdr32, slice_size);

    const want_cpu = expectedMachoCpuType(policy.expected_arch) orelse return error.WrongOsOrArch;
    if (require_exact_arch and hdr.cputype != want_cpu) return error.WrongOsOrArch;

    const want_ft: u32 = switch (policy.role) {
        .executable => MH_EXECUTE,
        .shared_library => MH_DYLIB,
    };
    if (hdr.filetype != want_ft) return error.WrongBinaryRole;

    const hdr_buf = try a.alloc(u8, hdr.cmds_end);
    defer a.free(hdr_buf);
    try src.readExact(slice_off, hdr_buf);

    var res: InspectResult = .{};
    var iter = try MachoLoadCmdIter.init(hdr_buf, hdr);
    while (try iter.next()) |lc| {
        const off = lc.offset;
        const cmdsize = lc.size;
        switch (lc.cmd) {
            LC_BUILD_VER_CMD => {
                if (cmdsize < 24) return error.InvalidBinaryHeader;
                const minos_packed = std.mem.readInt(u32, hdr_buf[off + 12 ..][0..4], hdr.endian);
                const mv = decodeMachoVersion(minos_packed);
                res.minos = mv;
                if (policy.max_minos) |max_v| {
                    if (compareVersion(mv, max_v) == .gt) return error.MinOsExceeded;
                }
            },
            LC_VERSION_MIN_MACOSX => {
                if (cmdsize < 16) return error.InvalidBinaryHeader;
                const minos_packed = std.mem.readInt(u32, hdr_buf[off + 8 ..][0..4], hdr.endian);
                const mv = decodeMachoVersion(minos_packed);
                if (res.minos == null) res.minos = mv;
                if (policy.max_minos) |max_v| {
                    if (compareVersion(mv, max_v) == .gt) return error.MinOsExceeded;
                }
            },
            LC_CODE_SIGNATURE => {
                if (cmdsize < 16) return error.InvalidBinaryHeader;
                const dataoff = std.mem.readInt(u32, hdr_buf[off + 8 ..][0..4], hdr.endian);
                const datasize = std.mem.readInt(u32, hdr_buf[off + 12 ..][0..4], hdr.endian);
                const sig_end = std.math.add(u64, dataoff, datasize) catch return error.InvalidBinaryHeader;
                if (datasize == 0 or sig_end > slice_size) return error.InvalidBinaryHeader;
                res.has_code_signature = true;
            },
            LC_ID_DYLIB => {
                if (cmdsize < 24) return error.InvalidBinaryHeader;
                const name_off = std.mem.readInt(u32, hdr_buf[off + 8 ..][0..4], hdr.endian);
                if (name_off < 24 or name_off >= cmdsize) return error.InvalidBinaryHeader;
                const path = extractCStringInSlice(hdr_buf[off .. off + cmdsize], name_off) orelse return error.InvalidBinaryHeader;
                if (!isAllowedMachoIdDylib(path)) return error.DisallowedDynamicLibPath;
            },
            LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_LAZY_LOAD_DYLIB, LC_LOAD_UPWARD_DYLIB => {
                if (cmdsize < 24) return error.InvalidBinaryHeader;
                const name_off = std.mem.readInt(u32, hdr_buf[off + 8 ..][0..4], hdr.endian);
                if (name_off < 24 or name_off >= cmdsize) return error.InvalidBinaryHeader;
                const path = extractCStringInSlice(hdr_buf[off .. off + cmdsize], name_off) orelse return error.InvalidBinaryHeader;
                if (!isAllowedMachoLoadDylib(path)) return error.DisallowedDynamicLibPath;
            },
            LC_RPATH => {
                if (cmdsize < 12) return error.InvalidBinaryHeader;
                const path_off = std.mem.readInt(u32, hdr_buf[off + 8 ..][0..4], hdr.endian);
                if (path_off < 12 or path_off >= cmdsize) return error.InvalidBinaryHeader;
                const path = extractCStringInSlice(hdr_buf[off .. off + cmdsize], path_off) orelse return error.InvalidBinaryHeader;
                if (!isAllowedMachoRpath(path)) return error.DisallowedRpath;
            },
            else => {},
        }
    }

    if (policy.max_minos != null and res.minos == null) {
        return error.MinOsExceeded;
    }
    if (policy.require_code_signature_on_macos_arm64 and hdr.cputype == CPU_TYPE_ARM64 and !res.has_code_signature) {
        return error.MissingCodeSignature;
    }
    return res;
}

fn inspectMachoSource(a: Allocator, src: Source, policy: InspectPolicy) Error!InspectResult {
    if (src.len() < 32) return error.InvalidBinaryHeader;
    var lead: [8]u8 = undefined;
    try src.readExact(0, &lead);
    if (parseFatHeader(&lead) != null) {
        const slices = try decodeFatTableAlloc(a, src, MAX_FAT_ARCHES);
        defer a.free(slices);
        const want_cpu = expectedMachoCpuType(policy.expected_arch) orelse return error.WrongOsOrArch;
        var matched: ?InspectResult = null;
        // Inspect EVERY slice in the fat archive so no hidden slice can smuggle
        // non-system dylibs, bad rpaths, excessive minos, or missing arm64 signatures.
        for (slices) |sl| {
            if (sl.size < 32) return error.InvalidBinaryHeader;
            const r = try inspectMachoThinSlice(a, src, sl.offset, sl.size, policy, false);
            if (sl.cputype == want_cpu) matched = r;
        }
        return matched orelse error.WrongOsOrArch;
    }
    return inspectMachoThinSlice(a, src, 0, src.len(), policy, true);
}

const ElfLoadSeg = struct {
    offset: u64,
    vaddr: u64,
    filesz: u64,
};

fn vaddrToFileOffset(loads: []const ElfLoadSeg, vaddr: u64, size: u64) ?u64 {
    for (loads) |seg| {
        if (vaddr >= seg.vaddr and vaddr - seg.vaddr < seg.filesz) {
            const delta = vaddr - seg.vaddr;
            if (size <= seg.filesz - delta) {
                const sum, const ov = @addWithOverflow(seg.offset, delta);
                if (ov != 0) return null;
                return sum;
            }
        }
    }
    return null;
}

fn validateElfDynamicSection(dyn_bytes: []const u8, strtab: []const u8) Error!void {
    const count = @min(dyn_bytes.len / 16, MAX_ELF_DYN_ENTRIES);
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const tag = std.mem.readInt(i64, dyn_bytes[i * 16 ..][0..8], .little);
        const val = std.mem.readInt(u64, dyn_bytes[i * 16 + 8 ..][0..8], .little);
        if (tag == DT_NULL) break;
        if (tag == DT_NEEDED) {
            const off: usize = std.math.cast(usize, val) orelse return error.InvalidBinaryHeader;
            const name = extractCStringInSlice(strtab, off) orelse return error.InvalidBinaryHeader;
            if (!isAllowedElfNeeded(name)) return error.DisallowedDynamicLibPath;
        } else if (tag == DT_RPATH or tag == DT_RUNPATH) {
            const off: usize = std.math.cast(usize, val) orelse return error.InvalidBinaryHeader;
            const raw = extractCStringInSlice(strtab, off) orelse return error.InvalidBinaryHeader;
            if (raw.len == 0) return error.DisallowedRpath;
            var it = std.mem.splitScalar(u8, raw, ':');
            while (it.next()) |ent| {
                if (!isAllowedElfRpathEntry(ent)) return error.DisallowedRpath;
            }
        }
    }
}

fn inspectElfSource(a: Allocator, src: Source, policy: InspectPolicy) Error!InspectResult {
    if (src.len() < 64) return error.InvalidBinaryHeader;
    var ehdr: [64]u8 = undefined;
    try src.readExact(0, &ehdr);
    const hdr = try parseElfHeader(&ehdr, src.len(), MAX_ELF_PHDRS);
    if (hdr.ei_class != ELFCLASS64 or hdr.endian != .little) return error.WrongOsOrArch;

    const want_machine = expectedElfMachine(policy.expected_arch) orelse return error.WrongOsOrArch;
    if (hdr.e_machine != want_machine) return error.WrongOsOrArch;

    var has_pt_interp = false;
    var dyn_off: ?u64 = null;
    var dyn_filesz: u64 = 0;
    var loads: [MAX_ELF_PHDRS]ElfLoadSeg = undefined;
    var load_count: usize = 0;

    if (hdr.phnum > 0) {
        const ph_total = std.math.mul(u64, hdr.phentsize, hdr.phnum) catch return error.InvalidBinaryHeader;
        if (ph_total > MAX_HEADER_BYTES) return error.InvalidBinaryHeader;
        const ph_buf = try a.alloc(u8, @intCast(ph_total));
        defer a.free(ph_buf);
        try src.readExact(hdr.phoff, ph_buf);

        var i: usize = 0;
        while (i < hdr.phnum) : (i += 1) {
            const ph = ph_buf[i * hdr.phentsize ..][0..56];
            const p_type = std.mem.readInt(u32, ph[0..4], .little);
            const p_offset = std.mem.readInt(u64, ph[8..16], .little);
            const p_vaddr = std.mem.readInt(u64, ph[16..24], .little);
            const p_filesz = std.mem.readInt(u64, ph[32..40], .little);
            if (p_type == PT_INTERP) {
                has_pt_interp = true;
            } else if (p_type == PT_LOAD) {
                if (load_count < loads.len) {
                    loads[load_count] = .{ .offset = p_offset, .vaddr = p_vaddr, .filesz = p_filesz };
                    load_count += 1;
                }
            } else if (p_type == PT_DYNAMIC) {
                dyn_off = p_offset;
                dyn_filesz = p_filesz;
            }
        }
    }

    switch (policy.role) {
        .executable => {
            if (hdr.e_type != ET_EXEC and hdr.e_type != ET_DYN) return error.WrongBinaryRole;
        },
        .shared_library => {
            if (hdr.e_type != ET_DYN or has_pt_interp) return error.WrongBinaryRole;
        },
    }

    if (dyn_off) |doff| {
        const dend = std.math.add(u64, doff, dyn_filesz) catch return error.InvalidBinaryHeader;
        if (dend > src.len() or dyn_filesz > MAX_HEADER_BYTES) return error.InvalidBinaryHeader;
        const dyn_buf = try a.alloc(u8, @intCast(dyn_filesz));
        defer a.free(dyn_buf);
        try src.readExact(doff, dyn_buf);

        var strtab_vaddr: ?u64 = null;
        var strsz: ?u64 = null;
        var has_strtab_dependent = false;
        const dcount = @min(dyn_buf.len / 16, MAX_ELF_DYN_ENTRIES);
        var di: usize = 0;
        while (di < dcount) : (di += 1) {
            const tag = std.mem.readInt(i64, dyn_buf[di * 16 ..][0..8], .little);
            const val = std.mem.readInt(u64, dyn_buf[di * 16 + 8 ..][0..8], .little);
            if (tag == DT_NULL) break;
            if (tag == DT_STRTAB) strtab_vaddr = val;
            if (tag == DT_STRSZ) strsz = val;
            if (tag == DT_NEEDED or tag == DT_RPATH or tag == DT_RUNPATH) has_strtab_dependent = true;
        }
        if (strtab_vaddr != null and strsz != null) {
            const sv = strtab_vaddr.?;
            const ss = strsz.?;
            if (ss == 0 or ss > MAX_ELF_STRTAB_BYTES) return error.InvalidBinaryHeader;
            const soff = vaddrToFileOffset(loads[0..load_count], sv, ss) orelse return error.InvalidBinaryHeader;
            const send = std.math.add(u64, soff, ss) catch return error.InvalidBinaryHeader;
            if (send > src.len()) return error.InvalidBinaryHeader;
            const str_buf = try a.alloc(u8, @intCast(ss));
            defer a.free(str_buf);
            try src.readExact(soff, str_buf);
            try validateElfDynamicSection(dyn_buf, str_buf);
        } else if (has_strtab_dependent) {
            // DT_NEEDED / DT_RPATH / DT_RUNPATH present without DT_STRTAB/DT_STRSZ: fail closed.
            return error.InvalidBinaryHeader;
        }
    }

    return .{};
}

pub fn inspectBinarySource(a: Allocator, src: Source, policy: InspectPolicy) Error!InspectResult {
    if (std.mem.eql(u8, policy.expected_os, "macos")) {
        return inspectMachoSource(a, src, policy);
    }
    if (std.mem.eql(u8, policy.expected_os, "linux")) {
        return inspectElfSource(a, src, policy);
    }
    return error.WrongOsOrArch;
}

pub fn inspectBinaryBytes(a: Allocator, bytes: []const u8, policy: InspectPolicy) Error!InspectResult {
    return inspectBinarySource(a, .{ .bytes = bytes }, policy);
}

fn mapFsErr(err: fsopen.Error) Error {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.PathEscape, fsopen.Error.IsSymlink => error.PathEscape,
        fsopen.Error.NotRegular => error.NotRegular,
        else => error.IoFailed,
    };
}

/// Opens `rel_path` beneath `dir_fd` with `fsopen` (`O_NOFOLLOW`, regular-file verified)
/// and runs bounded Mach-O / ELF inspection without loading the entire binary into memory.
pub fn inspectBinaryFile(
    a: Allocator,
    dir_fd: fsopen.Fd,
    rel_path: []const u8,
    policy: InspectPolicy,
) Error!InspectResult {
    var f = fsopen.openFile(a, dir_fd, rel_path, .{ .source = .project, .max_bytes = MAX_BINARY_FILE_BYTES }) catch |err| return mapFsErr(err);
    defer f.close();
    return inspectBinarySource(a, .{ .fd = .{ .fd = f.fd, .size = f.size } }, policy);
}

fn readMachoThinSliceMinos(a: Allocator, src: Source, slice_off: u64, slice_size: u64) Error!?VersionTriple {
    var hdr32: [32]u8 = undefined;
    try src.readExact(slice_off, &hdr32);
    const hdr = try parseMacho64Header(&hdr32, slice_size);
    const hdr_buf = try a.alloc(u8, hdr.cmds_end);
    defer a.free(hdr_buf);
    try src.readExact(slice_off, hdr_buf);

    var minos: ?VersionTriple = null;
    var iter = try MachoLoadCmdIter.init(hdr_buf, hdr);
    while (try iter.next()) |lc| {
        switch (lc.cmd) {
            LC_BUILD_VER_CMD => {
                if (lc.size < 24) return error.InvalidBinaryHeader;
                const packed_v = std.mem.readInt(u32, hdr_buf[lc.offset + 12 ..][0..4], hdr.endian);
                minos = decodeMachoVersion(packed_v);
            },
            LC_VERSION_MIN_MACOSX => {
                if (lc.size < 16) return error.InvalidBinaryHeader;
                if (minos == null) {
                    const packed_v = std.mem.readInt(u32, hdr_buf[lc.offset + 8 ..][0..4], hdr.endian);
                    minos = decodeMachoVersion(packed_v);
                }
            },
            else => {},
        }
    }
    return minos;
}

/// Reads the Mach-O minimum macOS deployment version (`LC_BUILD_VERSION` or
/// `LC_VERSION_MIN_MACOSX`) from a thin or fat Mach-O `Source` without enforcing
/// signing or install-name policies.
pub fn readMachoMinosSource(a: Allocator, src: Source) Error!?VersionTriple {
    const file_len = src.len();
    if (file_len < 32) return error.InvalidBinaryHeader;
    var lead: [32]u8 = undefined;
    try src.readExact(0, &lead);
    if (parseFatHeader(&lead) != null) {
        const slices = try decodeFatTableAlloc(a, src, MAX_FAT_ARCHES);
        defer a.free(slices);
        const want_cpu: u32 = if (comptime builtin.cpu.arch == .aarch64) CPU_TYPE_ARM64 else CPU_TYPE_X86_64;
        for (slices) |sl| {
            if (sl.cputype == want_cpu) {
                return readMachoThinSliceMinos(a, src, sl.offset, sl.size);
            }
        }
        if (slices.len > 0) {
            return readMachoThinSliceMinos(a, src, slices[0].offset, slices[0].size);
        }
        return null;
    }
    return readMachoThinSliceMinos(a, src, 0, file_len);
}

/// Reads the Mach-O minimum macOS deployment version from a file at `path` using bounded
/// `fsopen` header reads (never loads the entire dylib into memory).
pub fn readMachoMinosPath(a: Allocator, path: []const u8) Error!?VersionTriple {
    var f = fsopen.openFile(a, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = MAX_BINARY_FILE_BYTES,
    }) catch |err| return mapFsErr(err);
    defer f.close();
    return readMachoMinosSource(a, .{ .fd = .{ .fd = f.fd, .size = f.size } });
}

// =============================================================================
// Synthetic binary builders & unit tests (all reject tests exercise inspectBinaryFile)
// =============================================================================

pub const TestBuilders = struct {
    pub fn buildSyntheticMachoAlloc(
        a: Allocator,
        cputype: u32,
        filetype: u32,
        minos: ?VersionTriple,
        include_codesig: bool,
        id_dylib: ?[]const u8,
        load_dylibs: []const []const u8,
        rpaths: []const []const u8,
    ) ![]u8 {
        var cmds: std.ArrayListUnmanaged(u8) = .empty;
        defer cmds.deinit(a);
        var ncmds: u32 = 0;

        if (minos) |mv| {
            var b: [24]u8 = @splat(0);
            std.mem.writeInt(u32, b[0..4], LC_BUILD_VER_CMD, .little);
            std.mem.writeInt(u32, b[4..8], 24, .little);
            std.mem.writeInt(u32, b[8..12], 1, .little); // PLATFORM_MACOS
            const packed_v: u32 = (mv.major << 16) | ((mv.minor & 0xff) << 8) | (mv.patch & 0xff);
            std.mem.writeInt(u32, b[12..16], packed_v, .little);
            try cmds.appendSlice(a, &b);
            ncmds += 1;
        }

        if (id_dylib) |name| {
            const raw_sz = 24 + name.len + 1;
            const aligned_sz = (raw_sz + 7) & ~@as(usize, 7);
            const start = cmds.items.len;
            try cmds.appendNTimes(a, 0, aligned_sz);
            std.mem.writeInt(u32, cmds.items[start..][0..4], LC_ID_DYLIB, .little);
            std.mem.writeInt(u32, cmds.items[start + 4 ..][0..4], @intCast(aligned_sz), .little);
            std.mem.writeInt(u32, cmds.items[start + 8 ..][0..4], 24, .little);
            @memcpy(cmds.items[start + 24 .. start + 24 + name.len], name);
            ncmds += 1;
        }

        for (load_dylibs) |name| {
            const raw_sz = 24 + name.len + 1;
            const aligned_sz = (raw_sz + 7) & ~@as(usize, 7);
            const start = cmds.items.len;
            try cmds.appendNTimes(a, 0, aligned_sz);
            std.mem.writeInt(u32, cmds.items[start..][0..4], LC_LOAD_DYLIB, .little);
            std.mem.writeInt(u32, cmds.items[start + 4 ..][0..4], @intCast(aligned_sz), .little);
            std.mem.writeInt(u32, cmds.items[start + 8 ..][0..4], 24, .little);
            @memcpy(cmds.items[start + 24 .. start + 24 + name.len], name);
            ncmds += 1;
        }

        for (rpaths) |rp| {
            const raw_sz = 12 + rp.len + 1;
            const aligned_sz = (raw_sz + 7) & ~@as(usize, 7);
            const start = cmds.items.len;
            try cmds.appendNTimes(a, 0, aligned_sz);
            std.mem.writeInt(u32, cmds.items[start..][0..4], LC_RPATH, .little);
            std.mem.writeInt(u32, cmds.items[start + 4 ..][0..4], @intCast(aligned_sz), .little);
            std.mem.writeInt(u32, cmds.items[start + 8 ..][0..4], 12, .little);
            @memcpy(cmds.items[start + 12 .. start + 12 + rp.len], rp);
            ncmds += 1;
        }

        const sig_payload_len: usize = if (include_codesig) 16 else 0;
        const cmds_len_with_sig = cmds.items.len + (if (include_codesig) @as(usize, 16) else 0);
        const sig_off: u32 = @intCast(32 + cmds_len_with_sig);
        if (include_codesig) {
            var b: [16]u8 = @splat(0);
            std.mem.writeInt(u32, b[0..4], LC_CODE_SIGNATURE, .little);
            std.mem.writeInt(u32, b[4..8], 16, .little);
            std.mem.writeInt(u32, b[8..12], sig_off, .little);
            std.mem.writeInt(u32, b[12..16], @intCast(sig_payload_len), .little);
            try cmds.appendSlice(a, &b);
            ncmds += 1;
        }

        const total = 32 + cmds.items.len + sig_payload_len;
        const out = try a.alloc(u8, total);
        @memset(out, 0);
        std.mem.writeInt(u32, out[0..4], MH_MAGIC_64, .little);
        std.mem.writeInt(u32, out[4..8], cputype, .little);
        std.mem.writeInt(u32, out[12..16], filetype, .little);
        std.mem.writeInt(u32, out[16..20], ncmds, .little);
        std.mem.writeInt(u32, out[20..24], @intCast(cmds.items.len), .little);
        @memcpy(out[32 .. 32 + cmds.items.len], cmds.items);
        return out;
    }

    fn buildSyntheticFatAlloc(a: Allocator, slices: []const struct { cpu: u32, data: []const u8 }) ![]u8 {
        const hdr_len = 8 + slices.len * 20;
        var total = hdr_len;
        for (slices) |s| total += s.data.len;
        const out = try a.alloc(u8, total);
        @memset(out, 0);
        std.mem.writeInt(u32, out[0..4], FAT_MAGIC, .big);
        std.mem.writeInt(u32, out[4..8], @intCast(slices.len), .big);
        var cur: usize = hdr_len;
        for (slices, 0..) |s, i| {
            const eoff = 8 + i * 20;
            std.mem.writeInt(u32, out[eoff..][0..4], s.cpu, .big);
            std.mem.writeInt(u32, out[eoff + 8 ..][0..4], @intCast(cur), .big);
            std.mem.writeInt(u32, out[eoff + 12 ..][0..4], @intCast(s.data.len), .big);
            @memcpy(out[cur .. cur + s.data.len], s.data);
            cur += s.data.len;
        }
        return out;
    }

    fn buildSyntheticElfAlloc(
        a: Allocator,
        e_type: u16,
        e_machine: u16,
        include_interp: bool,
        needed: []const []const u8,
        runpath: ?[]const u8,
    ) ![]u8 {
        var strtab: std.ArrayListUnmanaged(u8) = .empty;
        defer strtab.deinit(a);
        try strtab.append(a, 0);

        var dyn_tags: std.ArrayListUnmanaged(struct { tag: i64, val: u64 }) = .empty;
        defer dyn_tags.deinit(a);
        for (needed) |n| {
            const off = strtab.items.len;
            try strtab.appendSlice(a, n);
            try strtab.append(a, 0);
            try dyn_tags.append(a, .{ .tag = DT_NEEDED, .val = off });
        }
        if (runpath) |rp| {
            const off = strtab.items.len;
            try strtab.appendSlice(a, rp);
            try strtab.append(a, 0);
            try dyn_tags.append(a, .{ .tag = DT_RUNPATH, .val = off });
        }

        const phnum: u16 = if (include_interp) 3 else 2;
        const phoff: u64 = 64;
        const dyn_off: u64 = phoff + @as(u64, phnum) * 56;
        const dyn_entries = dyn_tags.items.len + 3; // + STRTAB, STRSZ, NULL
        const dyn_size: u64 = dyn_entries * 16;
        const str_off: u64 = dyn_off + dyn_size;
        const total: usize = @intCast(str_off + strtab.items.len);

        const out = try a.alloc(u8, total);
        @memset(out, 0);
        @memcpy(out[0..4], ELF_MAGIC);
        out[4] = ELFCLASS64;
        out[5] = ELFDATA2LSB;
        out[6] = 1;
        std.mem.writeInt(u16, out[16..18], e_type, .little);
        std.mem.writeInt(u16, out[18..20], e_machine, .little);
        std.mem.writeInt(u64, out[32..40], phoff, .little);
        std.mem.writeInt(u16, out[54..56], 56, .little);
        std.mem.writeInt(u16, out[56..58], phnum, .little);

        var pi: usize = 0;
        {
            const p = out[@intCast(phoff + pi * 56) ..][0..56];
            std.mem.writeInt(u32, p[0..4], PT_LOAD, .little);
            std.mem.writeInt(u64, p[8..16], 0, .little);
            std.mem.writeInt(u64, p[16..24], 0, .little);
            std.mem.writeInt(u64, p[32..40], total, .little);
            std.mem.writeInt(u64, p[40..48], total, .little);
            pi += 1;
        }
        {
            const p = out[@intCast(phoff + pi * 56) ..][0..56];
            std.mem.writeInt(u32, p[0..4], PT_DYNAMIC, .little);
            std.mem.writeInt(u64, p[8..16], dyn_off, .little);
            std.mem.writeInt(u64, p[16..24], dyn_off, .little);
            std.mem.writeInt(u64, p[32..40], dyn_size, .little);
            std.mem.writeInt(u64, p[40..48], dyn_size, .little);
            pi += 1;
        }
        if (include_interp) {
            const p = out[@intCast(phoff + pi * 56) ..][0..56];
            std.mem.writeInt(u32, p[0..4], PT_INTERP, .little);
            std.mem.writeInt(u64, p[8..16], 0, .little);
            std.mem.writeInt(u64, p[32..40], 1, .little);
        }

        var dpos: usize = @intCast(dyn_off);
        std.mem.writeInt(i64, out[dpos..][0..8], DT_STRTAB, .little);
        std.mem.writeInt(u64, out[dpos + 8 ..][0..8], str_off, .little);
        dpos += 16;
        std.mem.writeInt(i64, out[dpos..][0..8], DT_STRSZ, .little);
        std.mem.writeInt(u64, out[dpos + 8 ..][0..8], strtab.items.len, .little);
        dpos += 16;
        for (dyn_tags.items) |dt| {
            std.mem.writeInt(i64, out[dpos..][0..8], dt.tag, .little);
            std.mem.writeInt(u64, out[dpos + 8 ..][0..8], dt.val, .little);
            dpos += 16;
        }
        std.mem.writeInt(i64, out[dpos..][0..8], DT_NULL, .little);
        std.mem.writeInt(u64, out[dpos + 8 ..][0..8], 0, .little);
        @memcpy(out[@intCast(str_off)..], strtab.items);
        return out;
    }

    fn writeAndInspect(
        a: Allocator,
        dir_fd: fsopen.Fd,
        name: []const u8,
        data: []const u8,
        policy: InspectPolicy,
    ) Error!InspectResult {
        fsopen.replaceFile(a, dir_fd, name, data, .{ .source = .project, .max_bytes = 0 }) catch |err| return switch (err) {
            fsopen.Error.OutOfMemory => error.OutOfMemory,
            else => error.IoFailed,
        };
        return inspectBinaryFile(a, dir_fd, name, policy);
    }
};

test "binary_inspect: parseVersion and compareVersion numeric dotted tuples" {
    const v15 = parseVersion("15.0").?;
    const v15_2 = parseVersion("15.2").?;
    const v26_2 = parseVersion("26.2").?;
    const v26_10 = parseVersion("26.10").?;
    try std.testing.expectEqual(std.math.Order.lt, compareVersion(v15, v15_2));
    try std.testing.expectEqual(std.math.Order.lt, compareVersion(v15_2, v26_2));
    try std.testing.expectEqual(std.math.Order.lt, compareVersion(v26_2, v26_10));
    try std.testing.expectEqual(std.math.Order.eq, compareVersion(parseVersion("15").?, v15));
    try std.testing.expect(parseVersion("") == null);
    try std.testing.expect(parseVersion("15..0") == null);
    try std.testing.expect(parseVersion("15.0.0.1") == null);
    try std.testing.expect(parseVersion("15.0-beta") == null);
}

test "binary_inspect: inspectBinaryFile accepts clean Mach-O dylib/exec and rejects every violation" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();
    const dir_fd = root_dir.fd;

    const good_dylib = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        "@rpath/libquickmetal.dylib",
        &.{ "/usr/lib/libSystem.B.dylib", "/System/Library/Frameworks/Metal.framework/Versions/A/Metal" },
        &.{"@loader_path"},
    );
    defer a.free(good_dylib);

    const dylib_pol: InspectPolicy = .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .shared_library,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    };
    const r = try TestBuilders.writeAndInspect(a, dir_fd, "good.dylib", good_dylib, dylib_pol);
    try std.testing.expect(r.has_code_signature);
    try std.testing.expectEqual(@as(u32, 15), r.minos.?.major);

    // Wrong role (executable policy against MH_DYLIB)
    try std.testing.expectError(error.WrongBinaryRole, TestBuilders.writeAndInspect(a, dir_fd, "role.dylib", good_dylib, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .executable,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // Wrong arch (x86_64 policy against arm64 binary)
    try std.testing.expectError(error.WrongOsOrArch, TestBuilders.writeAndInspect(a, dir_fd, "arch.dylib", good_dylib, .{
        .expected_os = "macos",
        .expected_arch = "x86_64",
        .role = .shared_library,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // Excessive minos (26.2 > 15.0)
    const high_minos = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_DYLIB,
        .{ .major = 26, .minor = 2, .patch = 0 },
        true,
        "@rpath/libqwen4.dylib",
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(high_minos);
    try std.testing.expectError(error.MinOsExceeded, TestBuilders.writeAndInspect(a, dir_fd, "himinos.dylib", high_minos, dylib_pol));

    // Missing LC_CODE_SIGNATURE on macOS arm64
    const unsigned = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_EXECUTE,
        .{ .major = 15, .minor = 0, .patch = 0 },
        false,
        null,
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(unsigned);
    try std.testing.expectError(error.MissingCodeSignature, TestBuilders.writeAndInspect(a, dir_fd, "unsigned", unsigned, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .executable,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // Forbidden Homebrew dylib load path
    const bad_dep = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        "@rpath/libfoo.dylib",
        &.{"/opt/homebrew/lib/libfoo.dylib"},
        &.{},
    );
    defer a.free(bad_dep);
    try std.testing.expectError(error.DisallowedDynamicLibPath, TestBuilders.writeAndInspect(a, dir_fd, "baddep.dylib", bad_dep, dylib_pol));

    // Forbidden absolute LC_ID_DYLIB
    const bad_id = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        "/Users/builder/libfoo.dylib",
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(bad_id);
    try std.testing.expectError(error.DisallowedDynamicLibPath, TestBuilders.writeAndInspect(a, dir_fd, "badid.dylib", bad_id, dylib_pol));

    // Forbidden absolute LC_RPATH
    const bad_rpath = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_EXECUTE,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        null,
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{"/opt/homebrew/lib"},
    );
    defer a.free(bad_rpath);
    try std.testing.expectError(error.DisallowedRpath, TestBuilders.writeAndInspect(a, dir_fd, "badrpath", bad_rpath, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .executable,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));
}

test "binary_inspect: Fat Mach-O checks every slice (accepts clean multi-slice, rejects poisoned non-host slice)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();
    const dir_fd = root_dir.fd;

    const arm64_ok = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        "@rpath/libok.dylib",
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(arm64_ok);
    const x64_ok = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_X86_64,
        MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        false,
        "@rpath/libok.dylib",
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(x64_ok);
    const x64_poison = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_X86_64,
        MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        false,
        "@rpath/libok.dylib",
        &.{"/opt/homebrew/lib/libevil.dylib"},
        &.{},
    );
    defer a.free(x64_poison);

    const fat_ok = try TestBuilders.buildSyntheticFatAlloc(a, &.{
        .{ .cpu = CPU_TYPE_ARM64, .data = arm64_ok },
        .{ .cpu = CPU_TYPE_X86_64, .data = x64_ok },
    });
    defer a.free(fat_ok);

    const fat_poison = try TestBuilders.buildSyntheticFatAlloc(a, &.{
        .{ .cpu = CPU_TYPE_ARM64, .data = arm64_ok },
        .{ .cpu = CPU_TYPE_X86_64, .data = x64_poison },
    });
    defer a.free(fat_poison);

    const pol: InspectPolicy = .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .shared_library,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    };
    _ = try TestBuilders.writeAndInspect(a, dir_fd, "fat_ok.dylib", fat_ok, pol);
    try std.testing.expectError(error.DisallowedDynamicLibPath, TestBuilders.writeAndInspect(a, dir_fd, "fat_poison.dylib", fat_poison, pol));

    // Fat binary with NO slice matching the host arch must fail closed with WrongOsOrArch.
    const fat_x64_only = try TestBuilders.buildSyntheticFatAlloc(a, &.{
        .{ .cpu = CPU_TYPE_X86_64, .data = x64_ok },
    });
    defer a.free(fat_x64_only);
    try std.testing.expectError(error.WrongOsOrArch, TestBuilders.writeAndInspect(a, dir_fd, "fat_x64_only.dylib", fat_x64_only, pol));

    // Malformed / truncated fat and Mach-O inputs
    try std.testing.expectError(error.InvalidBinaryHeader, TestBuilders.writeAndInspect(a, dir_fd, "trunc", "short", pol));
    var bad_fat: [32]u8 = @splat(0);
    std.mem.writeInt(u32, bad_fat[0..4], FAT_MAGIC, .big);
    std.mem.writeInt(u32, bad_fat[4..8], 99, .big); // > MAX_FAT_ARCHES
    try std.testing.expectError(error.InvalidBinaryHeader, TestBuilders.writeAndInspect(a, dir_fd, "badfat", &bad_fat, pol));
}

test "binary_inspect: inspectBinaryFile validates ELF64 role, DT_NEEDED, DT_RUNPATH (including empty segment), and rejects malformed" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();
    const dir_fd = root_dir.fd;

    const good_elf = try TestBuilders.buildSyntheticElfAlloc(a, ET_DYN, EM_X86_64, false, &.{ "libc.so.6", "libm.so.6" }, "$ORIGIN");
    defer a.free(good_elf);
    _ = try TestBuilders.writeAndInspect(a, dir_fd, "good.so", good_elf, .{
        .expected_os = "linux",
        .expected_arch = "x86_64",
        .role = .shared_library,
    });

    // PIE executable (ET_DYN + PT_INTERP) rejected as shared_library, accepted as executable
    const pie_exec = try TestBuilders.buildSyntheticElfAlloc(a, ET_DYN, EM_AARCH64, true, &.{"libc.so.6"}, null);
    defer a.free(pie_exec);
    _ = try TestBuilders.writeAndInspect(a, dir_fd, "pie_ok", pie_exec, .{
        .expected_os = "linux",
        .expected_arch = "arm64",
        .role = .executable,
    });
    try std.testing.expectError(error.WrongBinaryRole, TestBuilders.writeAndInspect(a, dir_fd, "pie_as_so", pie_exec, .{
        .expected_os = "linux",
        .expected_arch = "arm64",
        .role = .shared_library,
    }));

    // Wrong arch (arm64 policy vs x86_64 binary)
    try std.testing.expectError(error.WrongOsOrArch, TestBuilders.writeAndInspect(a, dir_fd, "elf_wrong_arch", good_elf, .{
        .expected_os = "linux",
        .expected_arch = "arm64",
        .role = .shared_library,
    }));

    // Forbidden DT_NEEDED absolute path
    const bad_needed = try TestBuilders.buildSyntheticElfAlloc(a, ET_DYN, EM_X86_64, false, &.{"/home/builder/libfoo.so"}, null);
    defer a.free(bad_needed);
    try std.testing.expectError(error.DisallowedDynamicLibPath, TestBuilders.writeAndInspect(a, dir_fd, "bad_needed.so", bad_needed, .{
        .expected_os = "linux",
        .expected_arch = "x86_64",
        .role = .shared_library,
    }));

    // Forbidden DT_RUNPATH absolute path
    const bad_runpath = try TestBuilders.buildSyntheticElfAlloc(a, ET_DYN, EM_X86_64, false, &.{"libc.so.6"}, "/opt/custom/lib");
    defer a.free(bad_runpath);
    try std.testing.expectError(error.DisallowedRpath, TestBuilders.writeAndInspect(a, dir_fd, "bad_rp.so", bad_runpath, .{
        .expected_os = "linux",
        .expected_arch = "x86_64",
        .role = .shared_library,
    }));

    // Empty rpath entry (`$ORIGIN:` -> POSIX CWD `.`) must be refused!
    const empty_seg_rp = try TestBuilders.buildSyntheticElfAlloc(a, ET_DYN, EM_X86_64, false, &.{"libc.so.6"}, "$ORIGIN:");
    defer a.free(empty_seg_rp);
    try std.testing.expectError(error.DisallowedRpath, TestBuilders.writeAndInspect(a, dir_fd, "empty_rp.so", empty_seg_rp, .{
        .expected_os = "linux",
        .expected_arch = "x86_64",
        .role = .shared_library,
    }));

    // DT_NEEDED present with DT_STRTAB omitted must fail closed (cannot bypass dynamic-link checks).
    const no_strtab = try a.dupe(u8, good_elf);
    defer a.free(no_strtab);
    // Zero out DT_STRTAB (tag 5) in PT_DYNAMIC by replacing it with DT_DEBUG (tag 21) so DT_NEEDED remains.
    const dyn_p_off = std.mem.readInt(u64, no_strtab[64 + 56 + 8 ..][0..8], .little);
    const dyn_p_sz = std.mem.readInt(u64, no_strtab[64 + 56 + 32 ..][0..8], .little);
    var di_m: usize = 0;
    while (di_m < dyn_p_sz / 16) : (di_m += 1) {
        const off: usize = @intCast(dyn_p_off + di_m * 16);
        const tag = std.mem.readInt(i64, no_strtab[off..][0..8], .little);
        if (tag == DT_STRTAB) {
            std.mem.writeInt(i64, no_strtab[off..][0..8], 21, .little);
        }
    }
    try std.testing.expectError(error.InvalidBinaryHeader, TestBuilders.writeAndInspect(a, dir_fd, "no_strtab.so", no_strtab, .{
        .expected_os = "linux",
        .expected_arch = "x86_64",
        .role = .shared_library,
    }));
}

test "error-path: VersionTriple.formatBuf, decodeFatTableAlloc, parseMacho64Header, parseElfHeader, inspectBinarySource, inspectBinaryBytes, inspectBinaryFile, readMachoMinosSource, readMachoMinosPath, TestBuilders.buildSyntheticMachoAlloc, TestBuilders.buildSyntheticFatAlloc, TestBuilders.buildSyntheticElfAlloc, TestBuilders.writeAndInspect" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    var root_dir = try fsopen.openDir(a, fsopen.CWD, root_abs, .{ .source = .typed, .max_bytes = 0 });
    defer root_dir.close();

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, dir_fd: fsopen.Fd, root_path: []const u8) !void {
            var vbuf: [32]u8 = undefined;
            const v_s = try (VersionTriple{ .major = 27, .minor = 2, .patch = 0 }).formatBuf(&vbuf);
            try std.testing.expectEqualStrings("27.2", v_s);
            const vp_s = try (VersionTriple{ .major = 27, .minor = 2, .patch = 1 }).formatBuf(&vbuf);
            try std.testing.expectEqualStrings("27.2.1", vp_s);

            const m_bytes = try TestBuilders.buildSyntheticMachoAlloc(
                alloc,
                CPU_TYPE_ARM64,
                MH_DYLIB,
                .{ .major = 15, .minor = 0, .patch = 0 },
                true,
                "@rpath/libdemo.dylib",
                &.{"/usr/lib/libSystem.B.dylib"},
                &.{"@loader_path"},
            );
            defer alloc.free(m_bytes);
            const f_bytes = try TestBuilders.buildSyntheticFatAlloc(alloc, &.{
                .{ .cpu = CPU_TYPE_ARM64, .data = m_bytes },
            });
            defer alloc.free(f_bytes);
            const e_bytes = try TestBuilders.buildSyntheticElfAlloc(alloc, ET_DYN, EM_X86_64, false, &.{"libc.so.6"}, "$ORIGIN");
            defer alloc.free(e_bytes);

            const slices = try decodeFatTableAlloc(alloc, .{ .bytes = f_bytes }, MAX_FAT_ARCHES);
            defer alloc.free(slices);
            _ = try parseMacho64Header(m_bytes, m_bytes.len);
            _ = try parseElfHeader(e_bytes, e_bytes.len, MAX_ELF_PHDRS);
            try std.testing.expect(isValidMachoSharedLib(m_bytes, MAX_FAT_ARCHES));
            try std.testing.expect(isValidMachoSharedLib(f_bytes, MAX_FAT_ARCHES));
            try std.testing.expect(isValidElfSharedLib(e_bytes, MAX_ELF_PHDRS));
            const mv_thin = (try readMachoMinosSource(alloc, .{ .bytes = m_bytes })).?;
            try std.testing.expectEqual(@as(u32, 15), mv_thin.major);
            const mv_fat = (try readMachoMinosSource(alloc, .{ .bytes = f_bytes })).?;
            try std.testing.expectEqual(@as(u32, 15), mv_fat.major);
            _ = try inspectBinaryBytes(alloc, m_bytes, .{
                .expected_os = "macos",
                .expected_arch = "arm64",
                .role = .shared_library,
                .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
            });
            _ = try inspectBinarySource(alloc, .{ .bytes = e_bytes }, .{
                .expected_os = "linux",
                .expected_arch = "x86_64",
                .role = .shared_library,
            });
            _ = try TestBuilders.writeAndInspect(alloc, dir_fd, "demo.dylib", m_bytes, .{
                .expected_os = "macos",
                .expected_arch = "arm64",
                .role = .shared_library,
                .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
            });
            _ = try TestBuilders.writeAndInspect(alloc, dir_fd, "demo.fat", f_bytes, .{
                .expected_os = "macos",
                .expected_arch = "arm64",
                .role = .shared_library,
                .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
            });
            _ = try TestBuilders.writeAndInspect(alloc, dir_fd, "demo.so", e_bytes, .{
                .expected_os = "linux",
                .expected_arch = "x86_64",
                .role = .shared_library,
            });
            _ = try inspectBinaryFile(alloc, dir_fd, "demo.dylib", .{
                .expected_os = "macos",
                .expected_arch = "arm64",
                .role = .shared_library,
                .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
            });
            const demo_abs = try std.fs.path.join(alloc, &.{ root_path, "demo.dylib" });
            defer alloc.free(demo_abs);
            const mv_path = (try readMachoMinosPath(alloc, demo_abs)).?;
            try std.testing.expectEqual(@as(u32, 15), mv_path.major);
        }
    }.body, .{ root_dir.fd, root_abs });
    try std.testing.expect(runs >= 4);
}
