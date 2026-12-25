// SPDX-License-Identifier: Apache-2.0
//! Thin `types.Error`-mapped re-export of the single-owner `plugin_boundary` module
//! (`packages/fsopen/src/plugin_boundary.zig`, #896).
//!
//! All dynamic library loading (`open`), symbol lookup (`lookupSymbol`), image identity
//! (`imageOf`, `selfImage`, `pinImage`), code-pointer verification (`acceptCode`), and
//! host-copy validation (`acceptStruct`, `acceptStr`, `acceptLen`) live exclusively in
//! `packages/fsopen/src/plugin_boundary.zig`, enforced by `zigcheck` row `PLG-DLOPEN`.

const pb = @import("plugin_boundary");
const types = @import("types.zig");

const Error = types.Error;

pub const Image = pb.Image;
pub const SelfImages = pb.SelfImages;
pub const rtld_open_mode = pb.rtld_open_mode;
pub const rtld_noload_mode = pb.rtld_noload_mode;

fn mapError(err: pb.Error) Error {
    return switch (err) {
        error.PluginLoadFailed => Error.PluginLoadFailed,
        error.PluginAbiMismatch => Error.PluginAbiMismatch,
    };
}

pub fn selfImage() SelfImages {
    return pb.selfImage();
}

pub fn open(path_z: [:0]const u8) Error!Image {
    return pb.open(path_z) catch |err| return mapError(err);
}

pub fn lookupSymbol(image: Image, sym_z: [:0]const u8) ?*anyopaque {
    return pb.lookupSymbol(image, sym_z);
}

pub fn closeUnused(image: Image) void {
    pb.closeUnused(image);
}

pub fn imageOf(fp: usize) Error!Image {
    return pb.imageOf(fp) catch |err| return mapError(err);
}

pub fn pinImage(image: Image) Error!void {
    return pb.pinImage(image) catch |err| return mapError(err);
}

pub fn acceptCode(image: Image, fp: usize) bool {
    return pb.acceptCode(image, fp);
}

pub fn acceptCodeInResolvedImage(fp: usize) Error!Image {
    return pb.acceptCodeInResolvedImage(fp) catch |err| return mapError(err);
}

pub fn acceptStruct(comptime T: type, written: u32, abi: u32, expected_abi: u32) Error!void {
    return pb.acceptStruct(T, written, abi, expected_abi) catch |err| return mapError(err);
}

pub fn acceptStr(buf: []const u8) Error![]const u8 {
    return pb.acceptStr(buf) catch |err| return mapError(err);
}

pub fn acceptLen(requested: usize, returned: usize) Error!void {
    return pb.acceptLen(requested, returned) catch |err| return mapError(err);
}

pub fn copyIn(comptime T: type, raw_ptr: ?*const anyopaque, min_size: usize) Error!T {
    return pb.copyIn(T, raw_ptr, min_size) catch |err| return mapError(err);
}

pub fn copyInExact(comptime T: type, raw_ptr: ?*const anyopaque) Error!T {
    return pb.copyInExact(T, raw_ptr) catch |err| return mapError(err);
}

test {
    _ = pb;
}
