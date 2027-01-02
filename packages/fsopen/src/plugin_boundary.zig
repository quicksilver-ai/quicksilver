// SPDX-License-Identifier: Apache-2.0
//! Single owner of the dynamic plugin boundary (plugin-vtable class, #896).
//!
//! Invariant: the host never follows a pointer stored inside data that a plugin supplied.
//! All dynamic library loading (`open`), symbol lookup (`lookupSymbol`), image identity
//! (`imageOf`, `selfImage`, `pinImage`), code-pointer verification (`acceptCode`), and
//! host-copy validation (`acceptStruct`, `acceptStr`, `acceptLen`) live exclusively here.
//!
//! Enforced by `zigcheck` row `PLG-DLOPEN` (owners: `packages/fsopen/src/plugin_boundary.zig`
//! and `packages/quicksilver-core/backend/cuda_api.zig` for trusted system CUDA libraries).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");

pub const Error = error{
    PluginLoadFailed,
    PluginAbiMismatch,
    /// The library's minimum macOS version is newer than this machine's. `lastOpenError` names both.
    HostOsTooOld,
};

pub const Image = struct {
    handle: ?*anyopaque = null,
    base: usize = 0,
    fname: ?[*:0]const u8 = null,
};

pub const SelfImages = struct {
    self_base: usize = 0,
    main_base: usize = 0,
};

const DlInfo = extern struct {
    dli_fname: ?[*:0]const u8 = null,
    dli_fbase: ?*anyopaque = null,
    dli_sname: ?[*:0]const u8 = null,
    dli_saddr: ?*anyopaque = null,
};

pub const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = if (builtin.os.tag == .macos) 0x4 else 0x0;
pub const RTLD_NOLOAD: c_int = if (builtin.os.tag == .macos) 0x10 else 0x4;

/// Single-owner `dlopen` mode for opening plugin images.
pub const rtld_open_mode: c_int = RTLD_NOW | RTLD_LOCAL;

/// Single-owner `dlopen` mode for `RTLD_NOLOAD` image pinning and residency probes.
/// POSIX `dlopen(3)` and Linux glibc require one of `RTLD_LAZY` or `RTLD_NOW` on every
/// `dlopen` call including `RTLD_NOLOAD`; omitting the binding mode fails on glibc with
/// `EINVAL` ("invalid mode for dlopen()").
pub const rtld_noload_mode: c_int = RTLD_NOW | RTLD_NOLOAD | RTLD_LOCAL;

extern "c" fn dlopen(path: ?[*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlerror() ?[*:0]const u8;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;
extern "c" fn dladdr(addr: ?*const anyopaque, info: *DlInfo) c_int;

const darwin_dyld = if (builtin.os.tag == .macos) struct {
    extern "c" fn _dyld_image_count() u32;
    extern "c" fn _dyld_get_image_header(image_index: u32) ?*const anyopaque;
    extern "c" fn _dyld_get_image_name(image_index: u32) ?[*:0]const u8;

    const BuildVersion = extern struct { platform: u32, version: u32 };
    /// The libSystem call behind clang's `@available`.
    extern "c" fn _availability_version_check(count: u32, versions: [*]const BuildVersion) bool;
} else struct {};

const linux_dl = if (builtin.os.tag == .linux) struct {
    const RTLD_DI_LINKMAP: c_int = 2;
    const LinkMap = extern struct {
        l_addr: usize,
        l_name: ?[*:0]const u8,
        l_ld: ?*anyopaque,
        l_next: ?*LinkMap,
        l_prev: ?*LinkMap,
    };
    extern "c" fn dlinfo(handle: ?*anyopaque, request: c_int, info: *anyopaque) c_int;
} else struct {};

var g_self_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
var g_self_init_done: bool = false;
var g_self_images: SelfImages = .{};

fn selfImageAnchor() void {}

/// Returns the image bases of the host library image and the main executable.
pub fn selfImage() SelfImages {
    _ = std.c.pthread_mutex_lock(&g_self_mu);
    defer _ = std.c.pthread_mutex_unlock(&g_self_mu);
    if (g_self_init_done) return g_self_images;
    g_self_init_done = true;

    var self_info: DlInfo = .{};
    if (dladdr(@ptrCast(&selfImageAnchor), &self_info) != 0) {
        if (self_info.dli_fbase) |fb| {
            g_self_images.self_base = @intFromPtr(fb);
        }
    }

    if (comptime builtin.os.tag == .macos) {
        if (darwin_dyld._dyld_get_image_header(0)) |hdr| {
            g_self_images.main_base = @intFromPtr(hdr);
        }
    } else {
        if (dlopen(null, RTLD_NOW)) |main_h| {
            if (dlsym(main_h, "main")) |main_sym| {
                var main_info: DlInfo = .{};
                if (dladdr(main_sym, &main_info) != 0) {
                    if (main_info.dli_fbase) |fb| {
                        g_self_images.main_base = @intFromPtr(fb);
                    }
                }
            }
        }
    }
    return g_self_images;
}

/// Resolves the exact loaded image base for a freshly `dlopen`ed library handle on macOS
/// by matching `(dev, ino)` against `_dyld_get_image_name` / `_dyld_get_image_header`.
/// Never resolves to a dependent library.
fn resolveOpenedImageBaseDarwin(path: []const u8, target_stat: fsopen.Stat) usize {
    if (comptime builtin.os.tag != .macos) return 0;
    const base_name = if (std.mem.lastIndexOfScalar(u8, path, '/')) |slash| path[slash + 1 ..] else path;
    const count = darwin_dyld._dyld_image_count();
    var idx: u32 = count;
    while (idx > 0) {
        idx -= 1;
        const name_z = darwin_dyld._dyld_get_image_name(idx) orelse continue;
        const img_name = std.mem.span(name_z);
        const img_base = if (std.mem.lastIndexOfScalar(u8, img_name, '/')) |slash| img_name[slash + 1 ..] else img_name;
        if (!std.mem.eql(u8, img_base, base_name)) continue;
        var f = fsopen.openFile(std.heap.c_allocator, fsopen.CWD, img_name, .{
            .source = .typed,
            .max_bytes = std.math.maxInt(usize),
        }) catch continue;
        defer f.close();
        const st = fsopen.fstatFd(f.fd) catch continue;
        if (st.dev == target_stat.dev and st.ino == target_stat.ino) {
            if (darwin_dyld._dyld_get_image_header(idx)) |hdr| {
                return @intFromPtr(hdr);
            }
        }
    }
    // Second pass without basename filter in case path was a symlink to a differently named file.
    idx = count;
    while (idx > 0) {
        idx -= 1;
        const name_z = darwin_dyld._dyld_get_image_name(idx) orelse continue;
        const img_name = std.mem.span(name_z);
        if (img_name.len == 0 or img_name[0] != '/') continue;
        var f = fsopen.openFile(std.heap.c_allocator, fsopen.CWD, img_name, .{
            .source = .typed,
            .max_bytes = std.math.maxInt(usize),
        }) catch continue;
        defer f.close();
        const st = fsopen.fstatFd(f.fd) catch continue;
        if (st.dev == target_stat.dev and st.ino == target_stat.ino) {
            if (darwin_dyld._dyld_get_image_header(idx)) |hdr| {
                return @intFromPtr(hdr);
            }
        }
    }
    return 0;
}

threadlocal var tl_last_open_err_buf: [512]u8 = undefined;
threadlocal var tl_last_open_err_len: usize = 0;

/// Why the most recent `open` call on this thread failed: both macOS versions for `HostOsTooOld`,
/// a sentence for a library of another platform, the `dlerror()` text if `dlopen` failed, else empty.
pub fn lastOpenError() []const u8 {
    return tl_last_open_err_buf[0..tl_last_open_err_len];
}

fn hostMacosVersion(buf: []u8) []const u8 {
    var len: usize = buf.len;
    if (std.c.sysctlbyname("kern.osproductversion", buf.ptr, &len, null, 0) != 0) return "(unknown version)";
    return std.mem.sliceTo(buf[0..len], 0);
}

/// Refuses a library built for another platform than macOS, and one whose minimum macOS version is
/// newer than this machine's. `dlopen` does not refuse the second: dyld loads such a library, and it
/// fails later. A file whose build version cannot be read is left to `dlopen` to judge.
fn checkBuildVersion(f: *const fsopen.File) Error!void {
    if (comptime builtin.os.tag != .macos) return;
    const build = (fsopen.macho.readBuildVersion(std.heap.c_allocator, .{ .fd = .{ .fd = f.fd, .size = f.size } }) catch |err| switch (err) {
        error.OutOfMemory => return Error.PluginLoadFailed,
        else => return,
    }) orelse return;
    if (build.platform != fsopen.macho.PLATFORM_MACOS) {
        const why = "the library is built for another Apple platform, not for macOS";
        @memcpy(tl_last_open_err_buf[0..why.len], why);
        tl_last_open_err_len = why.len;
        return Error.PluginLoadFailed;
    }
    const min = build.minos;
    const min_packed = (min.major << 16) | (min.minor << 8) | min.patch;
    if (darwin_dyld._availability_version_check(1, &.{.{ .platform = fsopen.macho.PLATFORM_MACOS, .version = min_packed }})) return;

    var w: std.Io.Writer = .fixed(&tl_last_open_err_buf);
    var host_buf: [64]u8 = undefined;
    w.print("needs macOS {d}.{d}", .{ min.major, min.minor }) catch unreachable;
    if (min.patch != 0) w.print(".{d}", .{min.patch}) catch unreachable;
    w.print(" or newer (this machine runs macOS {s})", .{hostMacosVersion(&host_buf)}) catch unreachable;
    tl_last_open_err_len = w.buffered().len;
    return Error.HostOsTooOld;
}

/// Preflights `path_z` through `fsopen` (rejecting relative bare names, `@rpath`, FIFOs, and
/// directories), refuses a library built for a newer macOS or another platform, opens it with
/// `dlopen(RTLD_NOW | RTLD_LOCAL)`, and captures its exact loaded image base (`dli_fbase`).
/// Never calls any plugin symbol.
pub fn open(path_z: [:0]const u8) Error!Image {
    tl_last_open_err_len = 0;
    const path: []const u8 = path_z;
    if (path.len == 0 or path[0] == '@' or std.mem.indexOfScalar(u8, path, '/') == null) {
        return Error.PluginLoadFailed;
    }
    var f = fsopen.openFile(std.heap.c_allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = std.math.maxInt(usize),
    }) catch return Error.PluginLoadFailed;
    const target_stat = blk: {
        defer f.close();
        try checkBuildVersion(&f);
        break :blk fsopen.fstatFd(f.fd) catch return Error.PluginLoadFailed;
    };

    const handle = dlopen(path_z.ptr, rtld_open_mode) orelse {
        if (dlerror()) |raw_err| {
            const msg = std.mem.span(raw_err);
            const n = @min(msg.len, tl_last_open_err_buf.len);
            @memcpy(tl_last_open_err_buf[0..n], msg[0..n]);
            tl_last_open_err_len = n;
        }
        return Error.PluginLoadFailed;
    };

    const base: usize = if (comptime builtin.os.tag == .macos)
        resolveOpenedImageBaseDarwin(path, target_stat)
    else if (comptime builtin.os.tag == .linux) blk: {
        var lm: ?*linux_dl.LinkMap = null;
        if (linux_dl.dlinfo(handle, linux_dl.RTLD_DI_LINKMAP, @ptrCast(&lm)) != 0) break :blk 0;
        const map = lm orelse break :blk 0;
        break :blk map.l_addr;
    } else 0;

    if (base == 0) {
        _ = dlclose(handle);
        return Error.PluginLoadFailed;
    }
    return .{
        .handle = handle,
        .base = base,
        // Never keep `path_z.ptr` (caller frees it right after `open`); `fname` is only
        // populated by `imageOf` from `dladdr`'s image-resident string.
        .fname = null,
    };
}

/// Looks up an exported symbol in an opened plugin image handle.
/// Callers MUST validate code symbols through `acceptCode(image, @intFromPtr(sym))` before calling.
pub fn lookupSymbol(image: Image, sym_z: [:0]const u8) ?*anyopaque {
    const h = image.handle orelse return null;
    return dlsym(h, sym_z.ptr);
}

/// Closes an opened image handle before any plugin init symbol has been invoked
/// (e.g. missing symbol, legacy ABI refusal, or `acceptCode` refusal on init).
/// Note that `dlopen` itself may already have executed shared-library constructors;
/// once plugin code has been invoked, the image stays resident for process lifetime.
pub fn closeUnused(image: Image) void {
    if (image.handle) |h| {
        _ = dlclose(h);
    }
}

/// Resolves the image containing `fp` via `dladdr`.
/// Fails closed with `Error.PluginAbiMismatch` when `fp == 0`, `dladdr` fails, or `dli_fbase == 0`
/// (there is NO `image_base == 0` exemption).
pub fn imageOf(fp: usize) Error!Image {
    if (fp == 0) return Error.PluginAbiMismatch;
    var dl_info: DlInfo = .{};
    if (dladdr(@ptrFromInt(fp), &dl_info) == 0) return Error.PluginAbiMismatch;
    const fb = dl_info.dli_fbase orelse return Error.PluginAbiMismatch;
    const base = @intFromPtr(fb);
    if (base == 0) return Error.PluginAbiMismatch;
    return .{
        .handle = null,
        .base = base,
        .fname = dl_info.dli_fname,
    };
}

/// Pins a foreign image resolved by `imageOf` via `dlopen(rtld_noload_mode)` so it
/// cannot be unloaded while registered callbacks exist.
pub fn pinImage(image: Image) Error!void {
    const fname = image.fname orelse return Error.PluginLoadFailed;
    if (dlopen(fname, rtld_noload_mode) == null) {
        return Error.PluginLoadFailed;
    }
}

fn machOAddressInInstructionSection(image_base: usize, fp: usize) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (image_base == 0 or fp == 0) return false;
    const hdr: *const std.macho.mach_header_64 = @ptrFromInt(image_base);
    if (hdr.magic != std.macho.MH_MAGIC_64) return false;

    const cmds_start = image_base + @sizeOf(std.macho.mach_header_64);
    const cmds_size: usize = hdr.sizeofcmds;

    // Pass 1: locate the `__TEXT` segment (`fileoff == 0 && filesize > 0`) to recover ASLR slide.
    var text_vmaddr: u64 = 0;
    var found_text = false;
    var off: usize = 0;
    var i: u32 = 0;
    while (i < hdr.ncmds and off + @sizeOf(std.macho.load_command) <= cmds_size) : (i += 1) {
        const lc: *const std.macho.load_command = @ptrFromInt(cmds_start + off);
        if (lc.cmdsize < @sizeOf(std.macho.load_command) or off + lc.cmdsize > cmds_size) return false;
        if (lc.cmd == .SEGMENT_64 and lc.cmdsize >= @sizeOf(std.macho.segment_command_64)) {
            const seg: *const std.macho.segment_command_64 = @ptrFromInt(cmds_start + off);
            if (seg.fileoff == 0 and seg.filesize > 0) {
                text_vmaddr = seg.vmaddr;
                found_text = true;
                break;
            }
        }
        off += lc.cmdsize;
    }
    if (!found_text) return false;

    // Pass 2: find the containing `section_64` and require instruction attributes
    // (`S_ATTR_PURE_INSTRUCTIONS` or `S_ATTR_SOME_INSTRUCTIONS`), refusing `__TEXT,__const`,
    // `__TEXT,__cstring`, and all writable data sections.
    const inst_mask: u32 = std.macho.S_ATTR_PURE_INSTRUCTIONS | std.macho.S_ATTR_SOME_INSTRUCTIONS;
    const slide: usize = image_base -% @as(usize, @intCast(text_vmaddr));
    off = 0;
    i = 0;
    while (i < hdr.ncmds and off + @sizeOf(std.macho.load_command) <= cmds_size) : (i += 1) {
        const lc: *const std.macho.load_command = @ptrFromInt(cmds_start + off);
        if (lc.cmdsize < @sizeOf(std.macho.load_command) or off + lc.cmdsize > cmds_size) return false;
        if (lc.cmd == .SEGMENT_64 and lc.cmdsize >= @sizeOf(std.macho.segment_command_64)) {
            const seg: *const std.macho.segment_command_64 = @ptrFromInt(cmds_start + off);
            const sects_bytes = std.math.mul(usize, seg.nsects, @sizeOf(std.macho.section_64)) catch return false;
            if (@sizeOf(std.macho.segment_command_64) + sects_bytes > lc.cmdsize) return false;
            const sects_ptr: [*]const std.macho.section_64 = @ptrFromInt(cmds_start + off + @sizeOf(std.macho.segment_command_64));
            for (sects_ptr[0..seg.nsects]) |sec| {
                if (sec.size == 0) continue;
                const sec_start: usize = slide +% @as(usize, @intCast(sec.addr));
                const sec_end: usize = sec_start +% @as(usize, @intCast(sec.size));
                if (sec_end < sec_start) continue;
                if (fp >= sec_start and fp < sec_end) {
                    return (sec.flags & inst_mask) != 0;
                }
            }
        }
        off += lc.cmdsize;
    }
    return false;
}

fn linuxAddressInExecPtLoad(image_base: usize, fp: usize) bool {
    if (comptime builtin.os.tag != .linux) return false;
    const Ctx = struct {
        base: usize,
        fp: usize,
        matched: bool = false,
    };
    const Cb = struct {
        fn visit(info: *std.c.dl_phdr_info, _: usize, data: ?*anyopaque) callconv(.c) c_int {
            const ctx: *Ctx = @ptrCast(@alignCast(data orelse return 0));
            // On Linux, `dladdr`'s `dli_fbase` equals the ELF image load address
            // (`dlpi_addr + min_pt_load_vaddr`), which equals `dlpi_addr` for PIE/DSO
            // (`min_pt_load_vaddr == 0`) and `min_pt_load_vaddr` for non-PIE executables
            // (`dlpi_addr == 0`).
            var min_vaddr: usize = std.math.maxInt(usize);
            for (info.phdr[0..info.phnum]) |ph| {
                if (ph.type == .LOAD and ph.vaddr < min_vaddr) {
                    min_vaddr = ph.vaddr;
                }
            }
            if (min_vaddr == std.math.maxInt(usize)) return 0;
            const img_base = info.addr +% min_vaddr;
            if (img_base != ctx.base) return 0;
            for (info.phdr[0..info.phnum]) |ph| {
                if (ph.type != .LOAD) continue;
                if (!ph.flags.X) continue;
                const seg_start = info.addr +% ph.vaddr;
                const seg_end = seg_start +% ph.memsz;
                if (seg_end < seg_start) continue;
                if (ctx.fp >= seg_start and ctx.fp < seg_end) {
                    ctx.matched = true;
                    return 1;
                }
            }
            return 1;
        }
    };
    var ctx: Ctx = .{ .base = image_base, .fp = fp };
    _ = std.c.dl_iterate_phdr(Cb.visit, &ctx);
    return ctx.matched;
}

/// Validates a plugin code pointer WITHOUT reading memory at `fp`:
/// 1. `dladdr(fp)` succeeds and `dli_fbase == image.base` (refuses unmapped, libc, and
///    dependent-library symbols).
/// 2. On macOS, `fp` lies in a Mach-O section of `image` marked with `S_ATTR_PURE_INSTRUCTIONS`
///    or `S_ATTR_SOME_INSTRUCTIONS` (refuses `__TEXT,__const`, `__TEXT,__cstring`, and data).
/// 3. On Linux, `fp` lies in a `PF_X` `PT_LOAD` segment of `image` via `dl_iterate_phdr`
///    (executable mapping guarantee; `.rodata` may share R-X under GNU ld).
pub fn acceptCode(image: Image, fp: usize) bool {
    if (fp == 0 or image.base == 0) return false;
    var dl_info: DlInfo = .{};
    if (dladdr(@ptrFromInt(fp), &dl_info) == 0) return false;
    const fb = dl_info.dli_fbase orelse return false;
    if (@intFromPtr(fb) != image.base) return false;

    if (comptime builtin.os.tag == .macos) {
        return machOAddressInInstructionSection(image.base, fp);
    } else if (comptime builtin.os.tag == .linux) {
        return linuxAddressInExecPtLoad(image.base, fp);
    } else {
        return false;
    }
}

/// Resolves the loaded image containing `fp` and verifies `acceptCode(img, fp)` in one call.
/// Used for in-process registrations (custom ops, `QsModelVtable`) and linked helper symbols
/// where the caller does not hold a single `open()` handle. Fails closed on null, unmapped,
/// anonymous/JIT, or non-executable data addresses.
pub fn acceptCodeInResolvedImage(fp: usize) Error!Image {
    const img = try imageOf(fp);
    if (!acceptCode(img, fp)) return Error.PluginAbiMismatch;
    return img;
}

/// Validates a copy-out struct header (`written == @sizeOf(T)` and `abi == expected_abi`).
pub fn acceptStruct(comptime T: type, written: u32, abi: u32, expected_abi: u32) Error!void {
    if (abi != expected_abi) return Error.PluginAbiMismatch;
    if (written != @sizeOf(T)) return Error.PluginAbiMismatch;
}

/// Validates a fixed inline C string buffer copied from a plugin: requires a NUL terminator
/// strictly inside `buf` and returns the NUL-terminated prefix slice.
pub fn acceptStr(buf: []const u8) Error![]const u8 {
    const nul = std.mem.indexOfScalar(u8, buf, 0) orelse return Error.PluginAbiMismatch;
    return buf[0..nul];
}

/// Validates a returned byte length against the host-requested length.
pub fn acceptLen(requested: usize, returned: usize) Error!void {
    if (returned != requested) return Error.PluginAbiMismatch;
}

fn validateFieldBytes(comptime FT: type, bytes: *const [@sizeOf(FT)]u8) Error!void {
    switch (@typeInfo(FT)) {
        .bool => {
            if (bytes[0] > 1) return Error.PluginAbiMismatch;
        },
        .@"enum" => |en| {
            const raw = std.mem.bytesToValue(en.tag_type, bytes);
            _ = std.enums.fromInt(FT, raw) orelse return Error.PluginAbiMismatch;
        },
        .@"struct" => |st| {
            if (st.layout == .@"extern") {
                try validateCopiedBytes(FT, bytes);
            }
        },
        .array => |arr| {
            const elem_needs_check = comptime typeNeedsByteValidation(arr.child);
            if (elem_needs_check) {
                const elem_sz = @sizeOf(arr.child);
                var i: usize = 0;
                while (i < arr.len) : (i += 1) {
                    const elem_bytes: *const [elem_sz]u8 = bytes[i * elem_sz ..][0..elem_sz];
                    try validateFieldBytes(arr.child, elem_bytes);
                }
            }
        },
        else => {},
    }
}

fn typeNeedsByteValidation(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .bool, .@"enum" => true,
        .@"struct" => |st| blk: {
            if (st.layout != .@"extern") break :blk false;
            for (st.field_types) |FT| {
                if (typeNeedsByteValidation(FT)) break :blk true;
            }
            break :blk false;
        },
        .array => |arr| typeNeedsByteValidation(arr.child),
        else => false,
    };
}

fn validateCopiedBytes(comptime T: type, bytes: *const [@sizeOf(T)]u8) Error!void {
    const st = switch (@typeInfo(T)) {
        .@"struct" => |s| s,
        else => @compileError("plugin_boundary.copyIn requires extern struct: " ++ @typeName(T)),
    };
    comptime {
        if (st.layout != .@"extern") {
            @compileError("plugin_boundary.copyIn requires extern struct: " ++ @typeName(T));
        }
    }
    comptime var off: usize = 0;
    inline for (st.field_types) |FT| {
        off = comptime std.mem.alignForward(usize, off, @alignOf(FT));
        const field_bytes: *const [@sizeOf(FT)]u8 = bytes[off..][0..@sizeOf(FT)];
        try validateFieldBytes(FT, field_bytes);
        off += @sizeOf(FT);
    }
    comptime {
        const total = std.mem.alignForward(usize, off, @alignOf(T));
        if (total != @sizeOf(T)) {
            @compileError("plugin_boundary.copyIn extern struct layout mismatch: " ++ @typeName(T));
        }
    }
}

fn comptimeCheckSizedExternStruct(comptime T: type) void {
    const st = switch (@typeInfo(T)) {
        .@"struct" => |s| s,
        else => @compileError("plugin_boundary.copyIn requires extern struct: " ++ @typeName(T)),
    };
    if (st.layout != .@"extern") {
        @compileError("plugin_boundary.copyIn requires extern struct: " ++ @typeName(T));
    }
    if (st.field_types.len == 0 or st.field_types[0] != u32) {
        @compileError("plugin_boundary.copyIn requires u32 size header at offset 0: " ++ @typeName(T));
    }
}

/// Single owner for reading plugin-to-host sized structs (#896).
///
/// 1. Reads ONLY the leading `u32` size field first (never reads past `reported_size`).
/// 2. Refuses `raw_ptr == null` or `reported_size < min_size`.
/// 3. Copies `@min(reported_size, @sizeOf(T))` bytes into a zero-initialized host buffer.
/// 4. Validates every `enum` and `bool` field recursively on the raw copied bytes BEFORE
///    constructing `T` (preventing UB on invalid enum discriminants or bool bytes > 1).
pub fn copyIn(comptime T: type, raw_ptr: ?*const anyopaque, min_size: usize) Error!T {
    comptime comptimeCheckSizedExternStruct(T);
    if (min_size < @sizeOf(u32) or min_size > @sizeOf(T)) return Error.PluginAbiMismatch;
    const ptr = raw_ptr orelse return Error.PluginAbiMismatch;
    const src: [*]const u8 = @ptrCast(ptr);

    var size_bytes: [@sizeOf(u32)]u8 = undefined;
    @memcpy(&size_bytes, src[0..@sizeOf(u32)]);
    const reported_size = std.mem.bytesToValue(u32, &size_bytes);
    if (reported_size < min_size) return Error.PluginAbiMismatch;

    var out_bytes: [@sizeOf(T)]u8 = @splat(0);
    const copy_len: usize = @min(@as(usize, reported_size), @sizeOf(T));
    @memcpy(out_bytes[0..copy_len], src[0..copy_len]);

    try validateCopiedBytes(T, &out_bytes);
    return std.mem.bytesToValue(T, &out_bytes);
}

/// Strict variant of `copyIn` for fixed-size ABI v2/v3 structs: refuses both truncated
/// (`reported_size < @sizeOf(T)`) and oversized (`reported_size > @sizeOf(T)`) structs
/// after reading ONLY the leading 4-byte `u32` size field.
pub fn copyInExact(comptime T: type, raw_ptr: ?*const anyopaque) Error!T {
    comptime comptimeCheckSizedExternStruct(T);
    const ptr = raw_ptr orelse return Error.PluginAbiMismatch;
    const src: [*]const u8 = @ptrCast(ptr);

    var size_bytes: [@sizeOf(u32)]u8 = undefined;
    @memcpy(&size_bytes, src[0..@sizeOf(u32)]);
    const reported_size = std.mem.bytesToValue(u32, &size_bytes);
    if (reported_size != @sizeOf(T)) return Error.PluginAbiMismatch;

    var out_bytes: [@sizeOf(T)]u8 = @splat(0);
    @memcpy(&out_bytes, src[0..@sizeOf(T)]);

    try validateCopiedBytes(T, &out_bytes);
    return std.mem.bytesToValue(T, &out_bytes);
}
