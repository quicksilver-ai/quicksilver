// SPDX-License-Identifier: Apache-2.0
//! Single owner for reading Mach-O 64-bit and Fat headers, load commands and the minimum macOS version.
//!
//! Used by `plugin_boundary.open` (the check before `dlopen`) and by quickpack's `binary_inspect.zig`
//! (`qpk inspect`, `qpk scan` and the checks on ready-built packages).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen.zig");

const Allocator = std.mem.Allocator;

pub const MH_MAGIC_64: u32 = 0xfeedfacf;
pub const MH_CIGAM_64: u32 = 0xcffaedfe;
pub const FAT_MAGIC: u32 = 0xcafebabe;
pub const FAT_MAGIC_64: u32 = 0xcafebabf;

pub const CPU_TYPE_X86_64: u32 = 0x01000007;
pub const CPU_TYPE_ARM64: u32 = 0x0100000c;

pub const LC_VERSION_MIN_MACOSX: u32 = 0x00000024;
pub const LC_BUILD_VER_CMD: u32 = 0x00000032;

pub const MAX_HEADER_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_FAT_ARCHES: u32 = 16;

pub const Error = error{
    OutOfMemory,
    IoFailed,
    PathEscape,
    NotRegular,
    InvalidBinaryHeader,
    WrongOsOrArch,
};

pub fn mapFsErr(err: fsopen.Error) Error {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.PathEscape, fsopen.Error.IsSymlink => error.PathEscape,
        fsopen.Error.NotRegular => error.NotRegular,
        else => error.IoFailed,
    };
}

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

pub fn decodeFatSliceAt(table: []const u8, is_fat64: bool, i: usize, total_len: u64) ?FatSlice {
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

pub const VersionTriple = struct {
    major: u32,
    minor: u32,
    patch: u32,
};

pub fn decodeMachoVersion(packed_ver: u32) VersionTriple {
    return .{
        .major = (packed_ver >> 16) & 0xffff,
        .minor = (packed_ver >> 8) & 0xff,
        .patch = packed_ver & 0xff,
    };
}

pub fn compareVersion(a: VersionTriple, b: VersionTriple) std.math.Order {
    if (a.major != b.major) return std.math.order(a.major, b.major);
    if (a.minor != b.minor) return std.math.order(a.minor, b.minor);
    return std.math.order(a.patch, b.patch);
}

pub const PLATFORM_MACOS: u32 = 1;

/// The platform that a slice is built for, and its minimum version there.
pub const BuildVersion = struct {
    platform: u32,
    minos: VersionTriple,

    /// The one that counts of two build versions of a slice: macOS before another platform, then the higher version.
    pub fn forMacos(old: ?BuildVersion, new: BuildVersion) BuildVersion {
        const o = old orelse return new;
        const old_is_macos = o.platform == PLATFORM_MACOS;
        if (old_is_macos != (new.platform == PLATFORM_MACOS)) return if (old_is_macos) o else new;
        return if (compareVersion(new.minos, o.minos) == .gt) new else o;
    }
};

/// Decodes `LC_BUILD_VERSION` or `LC_VERSION_MIN_MACOSX`. Returns null for any other load command.
pub fn decodeBuildVersion(cmds: []const u8, lc: MachoLoadCmd, endian: std.builtin.Endian) Error!?BuildVersion {
    switch (lc.cmd) {
        LC_BUILD_VER_CMD => {
            if (lc.size < 24) return error.InvalidBinaryHeader;
            return .{
                .platform = std.mem.readInt(u32, cmds[lc.offset + 8 ..][0..4], endian),
                .minos = decodeMachoVersion(std.mem.readInt(u32, cmds[lc.offset + 12 ..][0..4], endian)),
            };
        },
        LC_VERSION_MIN_MACOSX => {
            if (lc.size < 16) return error.InvalidBinaryHeader;
            return .{
                .platform = PLATFORM_MACOS,
                .minos = decodeMachoVersion(std.mem.readInt(u32, cmds[lc.offset + 8 ..][0..4], endian)),
            };
        },
        else => return null,
    }
}

/// Reads the build version of a thin or Fat Mach-O file. A Fat file is read at the slice of this
/// machine's architecture. Returns null if that slice or its version command is missing.
pub fn readBuildVersion(a: Allocator, src: Source) Error!?BuildVersion {
    var lead: [8]u8 = undefined;
    try src.readExact(0, &lead);
    if (parseFatHeader(&lead) == null) return readSliceBuildVersion(a, src, 0, src.len());

    const host_cpu: u32 = if (comptime builtin.cpu.arch == .aarch64) CPU_TYPE_ARM64 else CPU_TYPE_X86_64;
    const slices = try decodeFatTableAlloc(a, src, MAX_FAT_ARCHES);
    defer a.free(slices);
    for (slices) |sl| {
        if (sl.cputype == host_cpu) return readSliceBuildVersion(a, src, sl.offset, sl.size);
    }
    return null;
}

fn readSliceBuildVersion(a: Allocator, src: Source, slice_off: u64, slice_size: u64) Error!?BuildVersion {
    var hdr32: [32]u8 = undefined;
    try src.readExact(slice_off, &hdr32);
    const hdr = try parseMacho64Header(&hdr32, slice_size);
    const cmds = try a.alloc(u8, hdr.cmds_end);
    defer a.free(cmds);
    try src.readExact(slice_off, cmds);

    var found: ?BuildVersion = null;
    var iter = try MachoLoadCmdIter.init(cmds, hdr);
    while (try iter.next()) |lc| {
        if (try decodeBuildVersion(cmds, lc, hdr.endian)) |v| found = .forMacos(found, v);
    }
    return found;
}
