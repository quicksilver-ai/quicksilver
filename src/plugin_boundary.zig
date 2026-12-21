// SPDX-License-Identifier: Apache-2.0
//! Single owner of the dynamic plugin boundary (plugin-vtable class, #896).
//!
//! Invariant: the host never follows a pointer stored inside data that a plugin supplied.
//! All dynamic library loading (`open`), symbol lookup (`lookupSymbol`), image identity
//! (`imageOf`, `selfImage`, `pinImage`), code-pointer verification (`acceptCode`), and
//! host-copy validation (`acceptStruct`, `acceptStr`, `acceptLen`) live exclusively here.
//!
//! Enforced by `zigcheck` row `PLG-DLOPEN` (owners: `src/plugin_boundary.zig` and
//! `src/backend/cuda_api.zig` for trusted system CUDA libraries).

const std = @import("std");
const builtin = @import("builtin");
const fsopen = @import("fsopen");
const types = @import("types.zig");

const Error = types.Error;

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

const RTLD_NOW: c_int = 0x2;
const RTLD_LOCAL: c_int = if (builtin.os.tag == .macos) 0x4 else 0x0;
const RTLD_NOLOAD: c_int = if (builtin.os.tag == .macos) 0x10 else 0x4;

/// Single-owner `dlopen` mode for opening plugin images.
pub const rtld_open_mode: c_int = RTLD_NOW | RTLD_LOCAL;

/// Single-owner `dlopen` mode for `RTLD_NOLOAD` image pinning and residency probes.
/// POSIX `dlopen(3)` and Linux glibc require one of `RTLD_LAZY` or `RTLD_NOW` on every
/// `dlopen` call including `RTLD_NOLOAD`; omitting the binding mode fails on glibc with
/// `EINVAL` ("invalid mode for dlopen()").
pub const rtld_noload_mode: c_int = RTLD_NOW | RTLD_NOLOAD | RTLD_LOCAL;

extern "c" fn dlopen(path: ?[*:0]const u8, mode: c_int) ?*anyopaque;
extern "c" fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
extern "c" fn dlclose(handle: ?*anyopaque) c_int;
extern "c" fn dladdr(addr: ?*const anyopaque, info: *DlInfo) c_int;

const darwin_dyld = if (builtin.os.tag == .macos) struct {
    extern "c" fn _dyld_image_count() u32;
    extern "c" fn _dyld_get_image_header(image_index: u32) ?*const anyopaque;
    extern "c" fn _dyld_get_image_name(image_index: u32) ?[*:0]const u8;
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

/// Returns the image bases of the Quicksilver library image and the main executable.
/// Moved from `src/ext/plugin_registry.zig` so all `dladdr`/`_dyld_get_image_header`
/// queries stay in one owner.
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

/// Preflights `path_z` through `fsopen` (rejecting relative bare names, `@rpath`, FIFOs, and
/// directories), opens it with `dlopen(RTLD_NOW | RTLD_LOCAL)`, and captures its exact loaded
/// image base (`dli_fbase`). Never calls any plugin symbol.
pub fn open(path_z: [:0]const u8) Error!Image {
    const path: []const u8 = path_z;
    if (path.len == 0 or path[0] == '@' or std.mem.indexOfScalar(u8, path, '/') == null) {
        return Error.PluginLoadFailed;
    }
    var f = fsopen.openFile(std.heap.c_allocator, fsopen.CWD, path, .{
        .source = .typed,
        .max_bytes = std.math.maxInt(usize),
    }) catch return Error.PluginLoadFailed;
    const target_stat = fsopen.fstatFd(f.fd) catch {
        f.close();
        return Error.PluginLoadFailed;
    };
    f.close();

    const canon = fsopen.canonicalPath(std.heap.c_allocator, path) catch return Error.PluginLoadFailed;
    defer std.heap.c_allocator.free(canon);
    const canon_z = std.heap.c_allocator.dupeSentinel(u8, canon, 0) catch return Error.PluginLoadFailed;
    defer std.heap.c_allocator.free(canon_z);

    const handle = dlopen(canon_z.ptr, rtld_open_mode) orelse return Error.PluginLoadFailed;

    var resolved_fname: ?[*:0]const u8 = path_z.ptr;
    const base: usize = if (comptime builtin.os.tag == .macos)
        resolveOpenedImageBaseDarwin(canon, target_stat)
    else if (comptime builtin.os.tag == .linux) blk: {
        var lm: ?*linux_dl.LinkMap = null;
        if (linux_dl.dlinfo(handle, linux_dl.RTLD_DI_LINKMAP, @ptrCast(&lm)) != 0) break :blk 0;
        const map = lm orelse break :blk 0;
        if (map.l_name) |ln| resolved_fname = ln;
        break :blk map.l_addr;
    } else 0;

    if (base == 0) {
        _ = dlclose(handle);
        return Error.PluginLoadFailed;
    }
    return .{
        .handle = handle,
        .base = base,
        .fname = resolved_fname,
    };
}

/// Looks up an exported symbol in an opened plugin image handle.
/// Callers MUST validate code symbols through `acceptCode(image, @intFromPtr(sym))` before calling.
pub fn lookupSymbol(image: Image, sym_z: [:0]const u8) ?*anyopaque {
    const h = image.handle orelse return null;
    return dlsym(h, sym_z.ptr);
}

/// Closes an opened image handle before any plugin init symbol has been invoked
/// (e.g. missing symbol, legacy ABI-2 refusal, or `acceptCode` refusal on init).
/// Note that `dlopen` itself may already have executed shared-library constructors;
/// once `qs_backend_plugin_init_v3` is invoked, the image stays resident for process lifetime.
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
            if (info.addr != ctx.base) return 0;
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

test "plugin_boundary: acceptStr, acceptStruct, acceptLen, and self acceptCode" {
    // acceptStr: NUL required inside fixed buffer
    var good = [_]u8{ 'a', 'b', 0, 'x' };
    try std.testing.expectEqualStrings("ab", try acceptStr(&good));
    var empty = [_]u8{ 0, 'x' };
    try std.testing.expectEqualStrings("", try acceptStr(&empty));
    var unterminated = [_]u8{ 'a', 'b', 'c', 'd' };
    try std.testing.expectError(Error.PluginAbiMismatch, acceptStr(&unterminated));

    // acceptStruct
    const Dummy = extern struct { a: u64, b: u32, _pad: u32 };
    try acceptStruct(Dummy, @sizeOf(Dummy), 3, 3);
    try std.testing.expectError(Error.PluginAbiMismatch, acceptStruct(Dummy, @sizeOf(Dummy) - 4, 3, 3));
    try std.testing.expectError(Error.PluginAbiMismatch, acceptStruct(Dummy, @sizeOf(Dummy), 2, 3));

    // acceptLen
    try acceptLen(4096, 4096);
    try std.testing.expectError(Error.PluginAbiMismatch, acceptLen(4096, 2048));
    try std.testing.expectError(Error.PluginAbiMismatch, acceptLen(4096, 8192));

    // imageOf + acceptCode on host function vs writable data vs zero
    try std.testing.expectError(Error.PluginAbiMismatch, imageOf(0));
    const self_fn_addr = @intFromPtr(&selfImageAnchor);
    const self_img = try imageOf(self_fn_addr);
    try std.testing.expect(acceptCode(self_img, self_fn_addr));
    try std.testing.expect(!acceptCode(self_img, 0));

    // RTLD_NOLOAD mode must include a binding flag (RTLD_NOW) for POSIX / Linux glibc (#997).
    try std.testing.expect((rtld_noload_mode & RTLD_NOW) != 0);
    try std.testing.expect((rtld_noload_mode & RTLD_NOLOAD) != 0);

    // Writable data variable in our own image MUST be refused by acceptCode.
    const DataHolder = struct {
        var writable_data: [64]u8 align(16) = @splat(0x42);
    };
    try std.testing.expect(!acceptCode(self_img, @intFromPtr(&DataHolder.writable_data)));
}
