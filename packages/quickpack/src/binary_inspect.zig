// SPDX-License-Identifier: Apache-2.0
//! Single owner for ready-built native binary header & dynamic-link inspection (#1641).
//!
//! Used by both `qpk publish --asset`/`--check` and `qpk install` Gate 3 so publish-time
//! and install-time Mach-O / ELF checks cannot drift:
//! - Verifies OS/arch magic (`MH_MAGIC_64` / Fat on macOS, ELF64 LE on Linux).
//! - Verifies binary role (`MH_EXECUTE` / ELF exec or PIE for `bin:`; `MH_DYLIB` / ELF
//!   `ET_DYN` without `PT_INTERP` for `entrypoints.*.library`).
//! - On macOS: checks `LC_BUILD_VERSION` (or `LC_VERSION_MIN_MACOSX`) `minos <= max_minos`,
//!   requires `LC_CODE_SIGNATURE` on `arm64` (D1), checks `LC_ID_DYLIB` has no non-system
//!   absolute path, checks every `LC_LOAD*_DYLIB` is strictly under `/usr/lib/` or
//!   `/System/Library/Frameworks/`, and rejects non-system absolute `LC_RPATH` entries.
//! - On Linux: parses `PT_DYNAMIC` (`DT_NEEDED`, `DT_RPATH`, `DT_RUNPATH`) via `PT_LOAD`
//!   address translation and rejects non-system absolute library or rpath entries.

const std = @import("std");
const fsopen = @import("fsopen");
const qsgate = @import("qsgate");

const Allocator = std.mem.Allocator;

pub const BinaryRole = enum {
    executable,
    shared_library,
};

pub const VersionTriple = struct {
    major: u32,
    minor: u32,
    patch: u32,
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

const MAX_HEADER_BYTES: usize = 4 * 1024 * 1024;
const MAX_ELF_PHDRS: usize = 256;
const MAX_ELF_DYN_ENTRIES: usize = 4096;
const MAX_ELF_STRTAB_BYTES: usize = 4 * 1024 * 1024;
const MAX_FAT_ARCHES: usize = 16;

// Mach-O constants
const MH_MAGIC_64: u32 = 0xfeedfacf;
const MH_CIGAM_64: u32 = 0xcffaedfe;
const FAT_MAGIC: u32 = 0xcafebabe;
const FAT_MAGIC_64: u32 = 0xcafebabf;

const CPU_TYPE_X86_64: u32 = 0x01000007;
const CPU_TYPE_ARM64: u32 = 0x0100000c;

const MH_EXECUTE: u32 = 2;
const MH_DYLIB: u32 = 6;

const LC_LOAD_DYLIB: u32 = 0x0000000c;
const LC_ID_DYLIB: u32 = 0x0000000d;
const LC_LOAD_WEAK_DYLIB: u32 = 0x80000018;
const LC_RPATH: u32 = 0x8000001c;
const LC_CODE_SIGNATURE: u32 = 0x0000001d;
const LC_REEXPORT_DYLIB: u32 = 0x8000001f;
const LC_LAZY_LOAD_DYLIB: u32 = 0x00000020;
const LC_LOAD_UPWARD_DYLIB: u32 = 0x80000023;
const LC_VERSION_MIN_MACOSX: u32 = 0x00000024;
const LC_BUILD_VER_CMD: u32 = 0x00000032;

// ELF64 constants
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_STRTAB: i64 = 5;
const DT_STRSZ: i64 = 10;
const DT_RPATH: i64 = 15;
const DT_RUNPATH: i64 = 29;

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
    // Reject any absolute install name (e.g. /opt/homebrew/..., /Users/..., /tmp/...).
    return path[0] != '/';
}

fn isAllowedMachoRpath(path: []const u8) bool {
    if (path.len == 0) return false;
    if (std.mem.eql(u8, path, "@loader_path") or
        std.mem.startsWith(u8, path, "@loader_path/") or
        std.mem.eql(u8, path, "@executable_path") or
        std.mem.startsWith(u8, path, "@executable_path/"))
    {
        return true;
    }
    return false;
}

fn isAllowedElfNeeded(path: []const u8) bool {
    if (path.len == 0 or hasDotDotSegment(path)) return false;
    if (std.mem.indexOfScalar(u8, path, '/') == null) return true;
    return std.mem.startsWith(u8, path, "/lib/") or
        std.mem.startsWith(u8, path, "/lib64/") or
        std.mem.startsWith(u8, path, "/usr/lib/");
}

fn isAllowedElfRpathEntry(entry: []const u8) bool {
    if (entry.len == 0) return true;
    if (std.mem.eql(u8, entry, "$ORIGIN") or
        std.mem.startsWith(u8, entry, "$ORIGIN/") or
        std.mem.eql(u8, entry, "${ORIGIN}") or
        std.mem.startsWith(u8, entry, "${ORIGIN}/"))
    {
        return true;
    }
    return false;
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

fn inspectMachoThinHeader(
    header_bytes: []const u8,
    slice_file_size: u64,
    policy: InspectPolicy,
) Error!InspectResult {
    if (header_bytes.len < 32) return error.InvalidBinaryHeader;
    const magic_le = std.mem.readInt(u32, header_bytes[0..4], .little);
    const endian: std.builtin.Endian = if (magic_le == MH_MAGIC_64)
        .little
    else if (magic_le == MH_CIGAM_64)
        .big
    else
        return error.WrongOsOrArch;

    const want_cpu = expectedMachoCpuType(policy.expected_arch) orelse return error.WrongOsOrArch;
    const cputype = std.mem.readInt(u32, header_bytes[4..8], endian);
    if (cputype != want_cpu) return error.WrongOsOrArch;

    const filetype = std.mem.readInt(u32, header_bytes[12..16], endian);
    const want_ft: u32 = switch (policy.role) {
        .executable => MH_EXECUTE,
        .shared_library => MH_DYLIB,
    };
    if (filetype != want_ft) return error.WrongBinaryRole;

    const ncmds = std.mem.readInt(u32, header_bytes[16..20], endian);
    const sizeofcmds = std.mem.readInt(u32, header_bytes[20..24], endian);
    const cmds_end: usize = std.math.add(usize, 32, @intCast(sizeofcmds)) catch return error.InvalidBinaryHeader;
    if (cmds_end > header_bytes.len or cmds_end > slice_file_size) return error.InvalidBinaryHeader;

    var res: InspectResult = .{};
    var off: usize = 32;
    var i: u32 = 0;
    while (i < ncmds) : (i += 1) {
        if (off + 8 > cmds_end) return error.InvalidBinaryHeader;
        const cmd = std.mem.readInt(u32, header_bytes[off..][0..4], endian);
        const cmdsize: usize = @intCast(std.mem.readInt(u32, header_bytes[off + 4 ..][0..4], endian));
        if (cmdsize < 8 or off + cmdsize > cmds_end) return error.InvalidBinaryHeader;
        const cmd_bytes = header_bytes[off .. off + cmdsize];

        switch (cmd) {
            LC_BUILD_VER_CMD => {
                if (cmdsize < 24) return error.InvalidBinaryHeader;
                const minos = decodeMachoVersion(std.mem.readInt(u32, cmd_bytes[12..16], endian));
                res.minos = minos;
                if (policy.max_minos) |max_v| {
                    if (compareVersion(minos, max_v) == .gt) return error.MinOsExceeded;
                }
            },
            LC_VERSION_MIN_MACOSX => {
                if (cmdsize < 16) return error.InvalidBinaryHeader;
                const minos = decodeMachoVersion(std.mem.readInt(u32, cmd_bytes[8..12], endian));
                res.minos = minos;
                if (policy.max_minos) |max_v| {
                    if (compareVersion(minos, max_v) == .gt) return error.MinOsExceeded;
                }
            },
            LC_CODE_SIGNATURE => {
                if (cmdsize < 16) return error.InvalidBinaryHeader;
                const dataoff: u64 = std.mem.readInt(u32, cmd_bytes[8..12], endian);
                const datasize: u64 = std.mem.readInt(u32, cmd_bytes[12..16], endian);
                const sig_end = std.math.add(u64, dataoff, datasize) catch return error.InvalidBinaryHeader;
                if (datasize > 0 and sig_end <= slice_file_size) {
                    res.has_code_signature = true;
                }
            },
            LC_ID_DYLIB => {
                if (cmdsize < 24) return error.InvalidBinaryHeader;
                const str_off: usize = @intCast(std.mem.readInt(u32, cmd_bytes[8..12], endian));
                const name = extractCStringInSlice(cmd_bytes, str_off) orelse return error.InvalidBinaryHeader;
                if (!isAllowedMachoIdDylib(name)) return error.DisallowedDynamicLibPath;
            },
            LC_LOAD_DYLIB, LC_LOAD_WEAK_DYLIB, LC_REEXPORT_DYLIB, LC_LAZY_LOAD_DYLIB, LC_LOAD_UPWARD_DYLIB => {
                if (cmdsize < 24) return error.InvalidBinaryHeader;
                const str_off: usize = @intCast(std.mem.readInt(u32, cmd_bytes[8..12], endian));
                const name = extractCStringInSlice(cmd_bytes, str_off) orelse return error.InvalidBinaryHeader;
                if (!isAllowedMachoLoadDylib(name)) return error.DisallowedDynamicLibPath;
            },
            LC_RPATH => {
                if (cmdsize < 12) return error.InvalidBinaryHeader;
                const str_off: usize = @intCast(std.mem.readInt(u32, cmd_bytes[8..12], endian));
                const rpath = extractCStringInSlice(cmd_bytes, str_off) orelse return error.InvalidBinaryHeader;
                if (!isAllowedMachoRpath(rpath)) return error.DisallowedRpath;
            },
            else => {},
        }
        off += cmdsize;
    }

    if (policy.max_minos != null and res.minos == null) {
        return error.MinOsExceeded;
    }
    if (policy.require_code_signature_on_macos_arm64 and
        std.mem.eql(u8, policy.expected_arch, "arm64") and
        !res.has_code_signature)
    {
        return error.MissingCodeSignature;
    }
    return res;
}

const ElfLoadSeg = struct {
    vaddr: u64,
    memsz: u64,
    offset: u64,
    filesz: u64,
};

fn vaddrToFileOffset(loads: []const ElfLoadSeg, vaddr: u64, size: u64) ?u64 {
    for (loads) |seg| {
        if (vaddr < seg.vaddr) continue;
        const delta = vaddr - seg.vaddr;
        if (delta > seg.filesz) continue;
        if (size > seg.filesz - delta) continue;
        if (seg.offset > std.math.maxInt(u64) - delta) return null;
        return seg.offset + delta;
    }
    return null;
}

fn validateElfDynamicSection(
    dyn_bytes: []const u8,
    strtab_bytes: []const u8,
) Error!void {
    const count = dyn_bytes.len / 16;
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const entry = dyn_bytes[i * 16 ..][0..16];
        const tag = std.mem.readInt(i64, entry[0..8], .little);
        const val = std.mem.readInt(u64, entry[8..16], .little);
        if (tag == DT_NULL) break;
        switch (tag) {
            DT_NEEDED => {
                if (val >= strtab_bytes.len) return error.InvalidBinaryHeader;
                const name = extractCStringInSlice(strtab_bytes, @intCast(val)) orelse return error.InvalidBinaryHeader;
                if (!isAllowedElfNeeded(name)) return error.DisallowedDynamicLibPath;
            },
            DT_RPATH, DT_RUNPATH => {
                if (val >= strtab_bytes.len) return error.InvalidBinaryHeader;
                const raw_rpath = extractCStringInSlice(strtab_bytes, @intCast(val)) orelse return error.InvalidBinaryHeader;
                var it = std.mem.splitScalar(u8, raw_rpath, ':');
                while (it.next()) |seg| {
                    if (!isAllowedElfRpathEntry(seg)) return error.DisallowedRpath;
                }
            },
            else => {},
        }
    }
}

fn inspectElfBytes(bytes: []const u8, policy: InspectPolicy) Error!InspectResult {
    if (bytes.len < 64) return error.InvalidBinaryHeader;
    if (!std.mem.eql(u8, bytes[0..4], "\x7fELF")) return error.WrongOsOrArch;
    if (bytes[4] != 2 or bytes[5] != 1) return error.WrongOsOrArch; // ELF64 LE

    const want_machine = expectedElfMachine(policy.expected_arch) orelse return error.WrongOsOrArch;
    const e_type = std.mem.readInt(u16, bytes[16..18], .little);
    const e_machine = std.mem.readInt(u16, bytes[18..20], .little);
    if (e_machine != want_machine) return error.WrongOsOrArch;

    const e_phoff = std.mem.readInt(u64, bytes[32..40], .little);
    const e_phentsize = std.mem.readInt(u16, bytes[54..56], .little);
    const e_phnum = std.mem.readInt(u16, bytes[56..58], .little);

    var has_pt_interp = false;
    var dyn_off: ?u64 = null;
    var dyn_filesz: u64 = 0;
    var loads: [MAX_ELF_PHDRS]ElfLoadSeg = undefined;
    var load_count: usize = 0;

    if (e_phnum > 0) {
        if (e_phentsize < 56 or e_phnum > MAX_ELF_PHDRS) return error.InvalidBinaryHeader;
        const ph_total = std.math.mul(u64, e_phentsize, e_phnum) catch return error.InvalidBinaryHeader;
        const ph_end = std.math.add(u64, e_phoff, ph_total) catch return error.InvalidBinaryHeader;
        if (ph_end > bytes.len) return error.InvalidBinaryHeader;

        var i: usize = 0;
        while (i < e_phnum) : (i += 1) {
            const off: usize = @intCast(e_phoff + i * e_phentsize);
            const ph = bytes[off .. off + 56];
            const p_type = std.mem.readInt(u32, ph[0..4], .little);
            const p_offset = std.mem.readInt(u64, ph[8..16], .little);
            const p_vaddr = std.mem.readInt(u64, ph[16..24], .little);
            const p_filesz = std.mem.readInt(u64, ph[32..40], .little);
            const p_memsz = std.mem.readInt(u64, ph[40..48], .little);
            switch (p_type) {
                PT_INTERP => has_pt_interp = true,
                PT_LOAD => {
                    loads[load_count] = .{
                        .vaddr = p_vaddr,
                        .memsz = p_memsz,
                        .offset = p_offset,
                        .filesz = p_filesz,
                    };
                    load_count += 1;
                },
                PT_DYNAMIC => {
                    dyn_off = p_offset;
                    dyn_filesz = p_filesz;
                },
                else => {},
            }
        }
    }

    switch (policy.role) {
        .shared_library => {
            if (e_type != ET_DYN or has_pt_interp) return error.WrongBinaryRole;
        },
        .executable => {
            if (e_type != ET_EXEC and !(e_type == ET_DYN and has_pt_interp)) return error.WrongBinaryRole;
        },
    }

    if (dyn_off) |doff| {
        const capped = @min(dyn_filesz, @as(u64, MAX_ELF_DYN_ENTRIES * 16));
        const dend = std.math.add(u64, doff, capped) catch return error.InvalidBinaryHeader;
        if (dend > bytes.len) return error.InvalidBinaryHeader;
        const dyn_slice = bytes[@intCast(doff)..@intCast(dend)];
        var strtab_vaddr: ?u64 = null;
        var strtab_sz: ?u64 = null;
        var has_str_refs = false;
        const count = dyn_slice.len / 16;
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const entry = dyn_slice[i * 16 ..][0..16];
            const tag = std.mem.readInt(i64, entry[0..8], .little);
            const val = std.mem.readInt(u64, entry[8..16], .little);
            if (tag == DT_NULL) break;
            switch (tag) {
                DT_STRTAB => strtab_vaddr = val,
                DT_STRSZ => strtab_sz = val,
                DT_NEEDED, DT_RPATH, DT_RUNPATH => has_str_refs = true,
                else => {},
            }
        }
        if (has_str_refs) {
            const sv = strtab_vaddr orelse return error.InvalidBinaryHeader;
            const ss = strtab_sz orelse return error.InvalidBinaryHeader;
            if (ss == 0 or ss > MAX_ELF_STRTAB_BYTES) return error.InvalidBinaryHeader;
            const soff = vaddrToFileOffset(loads[0..load_count], sv, ss) orelse return error.InvalidBinaryHeader;
            const send = std.math.add(u64, soff, ss) catch return error.InvalidBinaryHeader;
            if (send > bytes.len) return error.InvalidBinaryHeader;
            try validateElfDynamicSection(dyn_slice, bytes[@intCast(soff)..@intCast(send)]);
        }
    }

    return .{};
}

/// Inspects an in-memory binary buffer (used by unit tests and small buffers).
pub fn inspectBinaryBytes(bytes: []const u8, policy: InspectPolicy) Error!InspectResult {
    if (std.mem.eql(u8, policy.expected_os, "macos")) {
        if (bytes.len < 8) return error.InvalidBinaryHeader;
        const magic_be = std.mem.readInt(u32, bytes[0..4], .big);
        if (magic_be == FAT_MAGIC or magic_be == FAT_MAGIC_64) {
            const is_fat64 = (magic_be == FAT_MAGIC_64);
            const nfat = std.mem.readInt(u32, bytes[4..8], .big);
            if (nfat == 0 or nfat > MAX_FAT_ARCHES) return error.InvalidBinaryHeader;
            const entry_sz: usize = if (is_fat64) 32 else 20;
            const table_end = 8 + @as(usize, nfat) * entry_sz;
            if (table_end > bytes.len) return error.InvalidBinaryHeader;
            const want_cpu = expectedMachoCpuType(policy.expected_arch) orelse return error.WrongOsOrArch;
            var matched: ?InspectResult = null;
            var i: usize = 0;
            while (i < nfat) : (i += 1) {
                const eoff = 8 + i * entry_sz;
                const cpu = std.mem.readInt(u32, bytes[eoff..][0..4], .big);
                const s_off: u64 = if (is_fat64)
                    std.mem.readInt(u64, bytes[eoff + 8 ..][0..8], .big)
                else
                    std.mem.readInt(u32, bytes[eoff + 8 ..][0..4], .big);
                const s_size: u64 = if (is_fat64)
                    std.mem.readInt(u64, bytes[eoff + 16 ..][0..8], .big)
                else
                    std.mem.readInt(u32, bytes[eoff + 12 ..][0..4], .big);
                const s_end = std.math.add(u64, s_off, s_size) catch return error.InvalidBinaryHeader;
                if (s_end > bytes.len) return error.InvalidBinaryHeader;
                if (cpu == want_cpu) {
                    matched = try inspectMachoThinHeader(bytes[@intCast(s_off)..@intCast(s_end)], s_size, policy);
                }
            }
            return matched orelse error.WrongOsOrArch;
        }
        return inspectMachoThinHeader(bytes, bytes.len, policy);
    }
    if (std.mem.eql(u8, policy.expected_os, "linux")) {
        return inspectElfBytes(bytes, policy);
    }
    return error.WrongOsOrArch;
}

fn mapFsErr(err: fsopen.Error) Error {
    return switch (err) {
        fsopen.Error.OutOfMemory => error.OutOfMemory,
        fsopen.Error.PathEscape, fsopen.Error.IsSymlink => error.PathEscape,
        fsopen.Error.NotRegular => error.NotRegular,
        else => error.IoFailed,
    };
}

fn inspectMachoFd(a: Allocator, fd: fsopen.Fd, file_size: u64, policy: InspectPolicy) Error!InspectResult {
    if (file_size < 32) return error.InvalidBinaryHeader;
    var lead: [32]u8 = undefined;
    fsopen.preadExact(fd, 0, &lead) catch |err| return mapFsErr(err);
    const magic_be = std.mem.readInt(u32, lead[0..4], .big);

    var slice_off: u64 = 0;
    var slice_size: u64 = file_size;
    var hdr32: [32]u8 = lead;

    if (magic_be == FAT_MAGIC or magic_be == FAT_MAGIC_64) {
        const is_fat64 = (magic_be == FAT_MAGIC_64);
        const nfat = std.mem.readInt(u32, lead[4..8], .big);
        if (nfat == 0 or nfat > MAX_FAT_ARCHES) return error.InvalidBinaryHeader;
        const entry_sz: usize = if (is_fat64) 32 else 20;
        const table_len = @as(usize, nfat) * entry_sz;
        if (8 + table_len > file_size) return error.InvalidBinaryHeader;
        const table = try a.alloc(u8, table_len);
        defer a.free(table);
        fsopen.preadExact(fd, 8, table) catch |err| return mapFsErr(err);

        const want_cpu = expectedMachoCpuType(policy.expected_arch) orelse return error.WrongOsOrArch;
        var found = false;
        var i: usize = 0;
        while (i < nfat) : (i += 1) {
            const eoff = i * entry_sz;
            const cpu = std.mem.readInt(u32, table[eoff..][0..4], .big);
            const s_off: u64 = if (is_fat64)
                std.mem.readInt(u64, table[eoff + 8 ..][0..8], .big)
            else
                std.mem.readInt(u32, table[eoff + 8 ..][0..4], .big);
            const s_sz: u64 = if (is_fat64)
                std.mem.readInt(u64, table[eoff + 16 ..][0..8], .big)
            else
                std.mem.readInt(u32, table[eoff + 12 ..][0..4], .big);
            const s_end = std.math.add(u64, s_off, s_sz) catch return error.InvalidBinaryHeader;
            if (s_end > file_size or s_sz < 32) return error.InvalidBinaryHeader;
            if (cpu == want_cpu) {
                slice_off = s_off;
                slice_size = s_sz;
                found = true;
            }
        }
        if (!found) return error.WrongOsOrArch;
        fsopen.preadExact(fd, slice_off, &hdr32) catch |err| return mapFsErr(err);
    }

    const magic_le = std.mem.readInt(u32, hdr32[0..4], .little);
    const endian: std.builtin.Endian = if (magic_le == MH_MAGIC_64)
        .little
    else if (magic_le == MH_CIGAM_64)
        .big
    else
        return error.WrongOsOrArch;
    const sizeofcmds: u64 = std.mem.readInt(u32, hdr32[20..24], endian);
    const total_hdr = std.math.add(u64, 32, sizeofcmds) catch return error.InvalidBinaryHeader;
    if (total_hdr > MAX_HEADER_BYTES or total_hdr > slice_size) return error.InvalidBinaryHeader;
    const hdr_buf = try a.alloc(u8, @intCast(total_hdr));
    defer a.free(hdr_buf);
    fsopen.preadExact(fd, slice_off, hdr_buf) catch |err| return mapFsErr(err);
    return inspectMachoThinHeader(hdr_buf, slice_size, policy);
}

fn inspectElfFd(a: Allocator, fd: fsopen.Fd, file_size: u64, policy: InspectPolicy) Error!InspectResult {
    if (file_size < 64) return error.InvalidBinaryHeader;
    var ehdr: [64]u8 = undefined;
    fsopen.preadExact(fd, 0, &ehdr) catch |err| return mapFsErr(err);
    if (!std.mem.eql(u8, ehdr[0..4], "\x7fELF")) return error.WrongOsOrArch;
    if (ehdr[4] != 2 or ehdr[5] != 1) return error.WrongOsOrArch;

    const want_machine = expectedElfMachine(policy.expected_arch) orelse return error.WrongOsOrArch;
    const e_type = std.mem.readInt(u16, ehdr[16..18], .little);
    const e_machine = std.mem.readInt(u16, ehdr[18..20], .little);
    if (e_machine != want_machine) return error.WrongOsOrArch;

    const e_phoff = std.mem.readInt(u64, ehdr[32..40], .little);
    const e_phentsize = std.mem.readInt(u16, ehdr[54..56], .little);
    const e_phnum = std.mem.readInt(u16, ehdr[56..58], .little);

    var has_pt_interp = false;
    var dyn_off: ?u64 = null;
    var dyn_filesz: u64 = 0;
    var loads: [MAX_ELF_PHDRS]ElfLoadSeg = undefined;
    var load_count: usize = 0;

    if (e_phnum > 0) {
        if (e_phentsize < 56 or e_phnum > MAX_ELF_PHDRS) return error.InvalidBinaryHeader;
        const ph_total = std.math.mul(u64, e_phentsize, e_phnum) catch return error.InvalidBinaryHeader;
        const ph_end = std.math.add(u64, e_phoff, ph_total) catch return error.InvalidBinaryHeader;
        if (ph_end > file_size or ph_total > MAX_HEADER_BYTES) return error.InvalidBinaryHeader;
        const ph_buf = try a.alloc(u8, @intCast(ph_total));
        defer a.free(ph_buf);
        fsopen.preadExact(fd, e_phoff, ph_buf) catch |err| return mapFsErr(err);

        var i: usize = 0;
        while (i < e_phnum) : (i += 1) {
            const ph = ph_buf[i * e_phentsize ..][0..56];
            const p_type = std.mem.readInt(u32, ph[0..4], .little);
            const p_offset = std.mem.readInt(u64, ph[8..16], .little);
            const p_vaddr = std.mem.readInt(u64, ph[16..24], .little);
            const p_filesz = std.mem.readInt(u64, ph[32..40], .little);
            const p_memsz = std.mem.readInt(u64, ph[40..48], .little);
            switch (p_type) {
                PT_INTERP => has_pt_interp = true,
                PT_LOAD => {
                    loads[load_count] = .{
                        .vaddr = p_vaddr,
                        .memsz = p_memsz,
                        .offset = p_offset,
                        .filesz = p_filesz,
                    };
                    load_count += 1;
                },
                PT_DYNAMIC => {
                    dyn_off = p_offset;
                    dyn_filesz = p_filesz;
                },
                else => {},
            }
        }
    }

    switch (policy.role) {
        .shared_library => {
            if (e_type != ET_DYN or has_pt_interp) return error.WrongBinaryRole;
        },
        .executable => {
            if (e_type != ET_EXEC and !(e_type == ET_DYN and has_pt_interp)) return error.WrongBinaryRole;
        },
    }

    if (dyn_off) |doff| {
        const capped = @min(dyn_filesz, @as(u64, MAX_ELF_DYN_ENTRIES * 16));
        const dend = std.math.add(u64, doff, capped) catch return error.InvalidBinaryHeader;
        if (dend > file_size) return error.InvalidBinaryHeader;
        const dyn_buf = try a.alloc(u8, @intCast(capped));
        defer a.free(dyn_buf);
        fsopen.preadExact(fd, doff, dyn_buf) catch |err| return mapFsErr(err);

        var strtab_vaddr: ?u64 = null;
        var strtab_sz: ?u64 = null;
        var has_str_refs = false;
        const count = dyn_buf.len / 16;
        var i: usize = 0;
        while (i < count) : (i += 1) {
            const entry = dyn_buf[i * 16 ..][0..16];
            const tag = std.mem.readInt(i64, entry[0..8], .little);
            const val = std.mem.readInt(u64, entry[8..16], .little);
            if (tag == DT_NULL) break;
            switch (tag) {
                DT_STRTAB => strtab_vaddr = val,
                DT_STRSZ => strtab_sz = val,
                DT_NEEDED, DT_RPATH, DT_RUNPATH => has_str_refs = true,
                else => {},
            }
        }
        if (has_str_refs) {
            const sv = strtab_vaddr orelse return error.InvalidBinaryHeader;
            const ss = strtab_sz orelse return error.InvalidBinaryHeader;
            if (ss == 0 or ss > MAX_ELF_STRTAB_BYTES) return error.InvalidBinaryHeader;
            const soff = vaddrToFileOffset(loads[0..load_count], sv, ss) orelse return error.InvalidBinaryHeader;
            const send = std.math.add(u64, soff, ss) catch return error.InvalidBinaryHeader;
            if (send > file_size) return error.InvalidBinaryHeader;
            const str_buf = try a.alloc(u8, @intCast(ss));
            defer a.free(str_buf);
            fsopen.preadExact(fd, soff, str_buf) catch |err| return mapFsErr(err);
            try validateElfDynamicSection(dyn_buf, str_buf);
        }
    }

    return .{};
}

const MAX_BINARY_FILE_BYTES: usize = 1024 * 1024 * 1024;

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

    if (std.mem.eql(u8, policy.expected_os, "macos")) {
        return inspectMachoFd(a, f.fd, f.size, policy);
    }
    if (std.mem.eql(u8, policy.expected_os, "linux")) {
        return inspectElfFd(a, f.fd, f.size, policy);
    }
    return error.WrongOsOrArch;
}

// =============================================================================
// Synthetic binary builders & unit tests
// =============================================================================

const TestBuilders = struct {
    fn buildSyntheticMachoAlloc(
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
        if (include_codesig) {
            const sig_off: u32 = @intCast(32 + cmds.items.len + 16);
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

    fn buildSyntheticElf64Alloc(
        a: Allocator,
        e_type: u16,
        e_machine: u16,
        has_interp: bool,
        needed: []const []const u8,
        runpath: ?[]const u8,
    ) ![]u8 {
        var strtab: std.ArrayListUnmanaged(u8) = .empty;
        defer strtab.deinit(a);
        try strtab.append(a, 0);

        var needed_offs: std.ArrayListUnmanaged(u64) = .empty;
        defer needed_offs.deinit(a);
        for (needed) |n| {
            try needed_offs.append(a, strtab.items.len);
            try strtab.appendSlice(a, n);
            try strtab.append(a, 0);
        }
        var runpath_off: ?u64 = null;
        if (runpath) |rp| {
            runpath_off = strtab.items.len;
            try strtab.appendSlice(a, rp);
            try strtab.append(a, 0);
        }

        const phnum: u16 = if (has_interp) 3 else 2;
        const ph_start: usize = 64;
        const dyn_start: usize = ph_start + phnum * 56;
        const dyn_count: usize = needed_offs.items.len + (if (runpath_off != null) @as(usize, 1) else 0) + 3;
        const dyn_len: usize = dyn_count * 16;
        const str_start: usize = dyn_start + dyn_len;
        const total: usize = str_start + strtab.items.len;

        const out = try a.alloc(u8, total);
        @memset(out, 0);
        @memcpy(out[0..4], "\x7fELF");
        out[4] = 2;
        out[5] = 1;
        std.mem.writeInt(u16, out[16..18], e_type, .little);
        std.mem.writeInt(u16, out[18..20], e_machine, .little);
        std.mem.writeInt(u64, out[32..40], ph_start, .little);
        std.mem.writeInt(u16, out[54..56], 56, .little);
        std.mem.writeInt(u16, out[56..58], phnum, .little);

        const load_vaddr: u64 = 0x10000;
        const ph0 = out[ph_start..][0..56];
        std.mem.writeInt(u32, ph0[0..4], PT_LOAD, .little);
        std.mem.writeInt(u64, ph0[8..16], 0, .little);
        std.mem.writeInt(u64, ph0[16..24], load_vaddr, .little);
        std.mem.writeInt(u64, ph0[32..40], total, .little);
        std.mem.writeInt(u64, ph0[40..48], total, .little);

        const ph1 = out[ph_start + 56 ..][0..56];
        std.mem.writeInt(u32, ph1[0..4], PT_DYNAMIC, .little);
        std.mem.writeInt(u64, ph1[8..16], dyn_start, .little);
        std.mem.writeInt(u64, ph1[16..24], load_vaddr + dyn_start, .little);
        std.mem.writeInt(u64, ph1[32..40], dyn_len, .little);
        std.mem.writeInt(u64, ph1[40..48], dyn_len, .little);

        if (has_interp) {
            const ph2 = out[ph_start + 112 ..][0..56];
            std.mem.writeInt(u32, ph2[0..4], PT_INTERP, .little);
        }

        var d_idx: usize = 0;
        const writeDyn = struct {
            fn put(buf: []u8, base: usize, idx: *usize, tag: i64, val: u64) void {
                const p = buf[base + idx.* * 16 ..][0..16];
                std.mem.writeInt(i64, p[0..8], tag, .little);
                std.mem.writeInt(u64, p[8..16], val, .little);
                idx.* += 1;
            }
        }.put;

        writeDyn(out, dyn_start, &d_idx, DT_STRTAB, load_vaddr + str_start);
        writeDyn(out, dyn_start, &d_idx, DT_STRSZ, strtab.items.len);
        for (needed_offs.items) |no| writeDyn(out, dyn_start, &d_idx, DT_NEEDED, no);
        if (runpath_off) |ro| writeDyn(out, dyn_start, &d_idx, DT_RUNPATH, ro);
        writeDyn(out, dyn_start, &d_idx, DT_NULL, 0);

        @memcpy(out[str_start..][0..strtab.items.len], strtab.items);
        return out;
    }
};

test "binary_inspect (#1641): parseVersion and compareVersion numeric ordering" {
    try std.testing.expectEqual(@as(?VersionTriple, .{ .major = 15, .minor = 0, .patch = 0 }), parseVersion("15.0"));
    try std.testing.expectEqual(@as(?VersionTriple, .{ .major = 26, .minor = 2, .patch = 1 }), parseVersion("26.2.1"));
    try std.testing.expectEqual(@as(?VersionTriple, .{ .major = 26, .minor = 0, .patch = 0 }), parseVersion("26"));
    try std.testing.expectEqual(@as(?VersionTriple, null), parseVersion(""));
    try std.testing.expectEqual(@as(?VersionTriple, null), parseVersion("26.2.0.1"));
    try std.testing.expectEqual(@as(?VersionTriple, null), parseVersion("26.x"));
    try std.testing.expectEqual(@as(?VersionTriple, null), parseVersion("26."));
    try std.testing.expectEqual(std.math.Order.gt, compareVersion(parseVersion("15.10").?, parseVersion("15.2").?));
    try std.testing.expectEqual(std.math.Order.lt, compareVersion(parseVersion("15.9").?, parseVersion("26.2").?));
}

test "binary_inspect (#1641): Mach-O arm64 dylib & exec validation (minos, LC_CODE_SIGNATURE, dylib paths)" {
    const a = std.testing.allocator;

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

    const ok_res = try inspectBinaryBytes(good_dylib, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .shared_library,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    });
    try std.testing.expect(ok_res.has_code_signature);
    try std.testing.expectEqual(@as(?VersionTriple, .{ .major = 15, .minor = 0, .patch = 0 }), ok_res.minos);

    // Wrong role (dylib passed as executable).
    try std.testing.expectError(error.WrongBinaryRole, inspectBinaryBytes(good_dylib, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .executable,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // Wrong arch (arm64 passed as x86_64).
    try std.testing.expectError(error.WrongOsOrArch, inspectBinaryBytes(good_dylib, .{
        .expected_os = "macos",
        .expected_arch = "x86_64",
        .role = .shared_library,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // minos > max_minos refused (26.2 dylib against macOS 15.0 host/min_os).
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
    try std.testing.expectError(error.MinOsExceeded, inspectBinaryBytes(high_minos, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .shared_library,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // Unsigned arm64 Mach-O refused under D1.
    const unsigned_arm64 = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_EXECUTE,
        .{ .major = 15, .minor = 0, .patch = 0 },
        false,
        null,
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(unsigned_arm64);
    try std.testing.expectError(error.MissingCodeSignature, inspectBinaryBytes(unsigned_arm64, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .executable,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // Non-system /opt/homebrew dylib refused.
    const brew_dep = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_EXECUTE,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        null,
        &.{"/opt/homebrew/opt/openssl@3/lib/libcrypto.3.dylib"},
        &.{},
    );
    defer a.free(brew_dep);
    try std.testing.expectError(error.DisallowedDynamicLibPath, inspectBinaryBytes(brew_dep, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .executable,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // Builder home path in LC_ID_DYLIB refused.
    const bad_id = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        "/Users/builder/out/libquickmetal.dylib",
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(bad_id);
    try std.testing.expectError(error.DisallowedDynamicLibPath, inspectBinaryBytes(bad_id, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .shared_library,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));

    // Absolute LC_RPATH refused.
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
    try std.testing.expectError(error.DisallowedRpath, inspectBinaryBytes(bad_rpath, .{
        .expected_os = "macos",
        .expected_arch = "arm64",
        .role = .executable,
        .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
    }));
}

test "binary_inspect (#1641): ELF64 exec/so role and DT_NEEDED/DT_RUNPATH validation" {
    const a = std.testing.allocator;

    const good_so = try TestBuilders.buildSyntheticElf64Alloc(a, ET_DYN, EM_X86_64, false, &.{ "libc.so.6", "libm.so.6" }, "$ORIGIN");
    defer a.free(good_so);
    _ = try inspectBinaryBytes(good_so, .{ .expected_os = "linux", .expected_arch = "x86_64", .role = .shared_library });
    try std.testing.expectError(error.WrongBinaryRole, inspectBinaryBytes(good_so, .{ .expected_os = "linux", .expected_arch = "x86_64", .role = .executable }));

    const good_pie = try TestBuilders.buildSyntheticElf64Alloc(a, ET_DYN, EM_AARCH64, true, &.{"libc.so.6"}, null);
    defer a.free(good_pie);
    _ = try inspectBinaryBytes(good_pie, .{ .expected_os = "linux", .expected_arch = "arm64", .role = .executable });
    try std.testing.expectError(error.WrongBinaryRole, inspectBinaryBytes(good_pie, .{ .expected_os = "linux", .expected_arch = "arm64", .role = .shared_library }));

    const bad_needed = try TestBuilders.buildSyntheticElf64Alloc(a, ET_DYN, EM_X86_64, false, &.{"/home/builder/libfoo.so"}, null);
    defer a.free(bad_needed);
    try std.testing.expectError(error.DisallowedDynamicLibPath, inspectBinaryBytes(bad_needed, .{ .expected_os = "linux", .expected_arch = "x86_64", .role = .shared_library }));

    const bad_runpath = try TestBuilders.buildSyntheticElf64Alloc(a, ET_DYN, EM_X86_64, false, &.{"libc.so.6"}, "/opt/custom/lib");
    defer a.free(bad_runpath);
    try std.testing.expectError(error.DisallowedRpath, inspectBinaryBytes(bad_runpath, .{ .expected_os = "linux", .expected_arch = "x86_64", .role = .shared_library }));
}

test "error-path: inspectBinaryBytes, inspectBinaryFile, TestBuilders.buildSyntheticMachoAlloc, TestBuilders.buildSyntheticElf64Alloc" {
    const a = std.testing.allocator;
    const tmp_dir_z = try fsopen.makeTempDir(a, "/tmp", "qpk-bi-ep-");
    defer a.free(tmp_dir_z);
    defer fsopen.deleteRelTreeBestEffort(a, tmp_dir_z);

    var td = try fsopen.openDir(a, fsopen.CWD, tmp_dir_z, .{ .source = .typed, .max_bytes = 0 });
    defer td.close();

    const good_dylib = try TestBuilders.buildSyntheticMachoAlloc(
        a,
        CPU_TYPE_ARM64,
        MH_DYLIB,
        .{ .major = 15, .minor = 0, .patch = 0 },
        true,
        "@rpath/libdemo.dylib",
        &.{"/usr/lib/libSystem.B.dylib"},
        &.{},
    );
    defer a.free(good_dylib);
    try fsopen.replaceFile(a, td.fd, "libdemo.dylib", good_dylib, .{ .source = .project, .max_bytes = 0 });

    const good_elf = try TestBuilders.buildSyntheticElf64Alloc(a, ET_DYN, EM_X86_64, false, &.{"libc.so.6"}, "$ORIGIN");
    defer a.free(good_elf);
    try fsopen.replaceFile(a, td.fd, "libdemo.so", good_elf, .{ .source = .project, .max_bytes = 0 });

    const runs = try qsgate.run(struct {
        fn body(alloc: Allocator, dir_fd: fsopen.Fd, macho_bytes: []const u8) !void {
            const m_tmp = try TestBuilders.buildSyntheticMachoAlloc(
                alloc,
                CPU_TYPE_ARM64,
                MH_DYLIB,
                .{ .major = 15, .minor = 0, .patch = 0 },
                true,
                "@rpath/libdemo.dylib",
                &.{"/usr/lib/libSystem.B.dylib"},
                &.{"@loader_path"},
            );
            defer alloc.free(m_tmp);
            const e_tmp = try TestBuilders.buildSyntheticElf64Alloc(alloc, ET_DYN, EM_X86_64, false, &.{"libc.so.6"}, "$ORIGIN");
            defer alloc.free(e_tmp);
            _ = try inspectBinaryBytes(macho_bytes, .{
                .expected_os = "macos",
                .expected_arch = "arm64",
                .role = .shared_library,
                .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
            });
            _ = try inspectBinaryFile(alloc, dir_fd, "libdemo.dylib", .{
                .expected_os = "macos",
                .expected_arch = "arm64",
                .role = .shared_library,
                .max_minos = .{ .major = 15, .minor = 0, .patch = 0 },
            });
            _ = try inspectBinaryFile(alloc, dir_fd, "libdemo.so", .{
                .expected_os = "linux",
                .expected_arch = "x86_64",
                .role = .shared_library,
            });
        }
    }.body, .{ td.fd, good_dylib });
    try std.testing.expect(runs >= 2);
}
