// SPDX-License-Identifier: Apache-2.0
//! Headless artifact validators for portable GPU kernels (PTX, AMDGPU HSACO ELF, and MSL).
//! Runs with zero GPU hardware in `zig build test` and CI.

const std = @import("std");

pub const ValidationError = error{
    EmptyArtifact,
    InvalidPtxHeader,
    MissingEntrypoint,
    UnexpectedFmaContraction,
    InvalidElfMagic,
    InvalidElfType,
    InvalidElfMachine,
    InvalidRdna4Flags,
    MissingAmdhsaMetadata,
    MissingKernelDescriptor,
    InvalidMslOutput,
};

/// ELF64 constants for AMDGPU RDNA 4 (`gfx1201`) HSACO code objects.
pub const ET_DYN: u16 = 3;
pub const EM_AMDGPU: u16 = 0xe0;
pub const EF_AMDGPU_MACH_AMDGCN_GFX1201: u32 = 0x4e;

pub const PtxExpectations = struct {
    entry_names: []const []const u8,
    min_target: []const u8 = ".target sm_86",
    forbid_fma_contraction: bool = false,
};

pub fn validatePtx(ptx: []const u8, exp: PtxExpectations) ValidationError!void {
    if (ptx.len == 0) return ValidationError.EmptyArtifact;
    if (std.mem.indexOf(u8, ptx, ".version ") == null) return ValidationError.InvalidPtxHeader;
    if (std.mem.indexOf(u8, ptx, exp.min_target) == null) return ValidationError.InvalidPtxHeader;
    for (exp.entry_names) |name| {
        var needle_buf: [128]u8 = undefined;
        const needle = std.fmt.bufPrint(&needle_buf, ".visible .entry {s}(", .{name}) catch return ValidationError.MissingEntrypoint;
        if (std.mem.indexOf(u8, ptx, needle) == null) return ValidationError.MissingEntrypoint;
    }
    if (exp.forbid_fma_contraction) {
        if (std.mem.indexOf(u8, ptx, "fma.rn.f32") != null) return ValidationError.UnexpectedFmaContraction;
    }
}

pub fn validateRdna4Hsaco(elf: []const u8, entry_names: []const []const u8) ValidationError!void {
    if (elf.len < 64) return ValidationError.EmptyArtifact;
    if (!std.mem.eql(u8, elf[0..4], "\x7fELF")) return ValidationError.InvalidElfMagic;
    if (elf[4] != 2 or elf[5] != 1) return ValidationError.InvalidElfMagic; // ELFCLASS64, ELFDATA2LSB

    const e_type = std.mem.readInt(u16, elf[16..18], .little);
    const e_machine = std.mem.readInt(u16, elf[18..20], .little);
    const e_flags = std.mem.readInt(u32, elf[48..52], .little);
    if (e_type != ET_DYN) return ValidationError.InvalidElfType;
    if (e_machine != EM_AMDGPU) return ValidationError.InvalidElfMachine;
    if ((e_flags & 0xff) != EF_AMDGPU_MACH_AMDGCN_GFX1201) return ValidationError.InvalidRdna4Flags;

    if (std.mem.indexOf(u8, elf, "amdhsa.kernels") == null) return ValidationError.MissingAmdhsaMetadata;
    for (entry_names) |name| {
        var kd_buf: [128]u8 = undefined;
        const kd = std.fmt.bufPrint(&kd_buf, "{s}.kd", .{name}) catch return ValidationError.MissingKernelDescriptor;
        if (std.mem.indexOf(u8, elf, kd) == null) return ValidationError.MissingKernelDescriptor;
    }
}

pub fn validateMsl(msl: []const u8, entry_names: []const []const u8) ValidationError!void {
    if (msl.len == 0) return ValidationError.EmptyArtifact;
    if (std.mem.indexOf(u8, msl, "#include <metal_stdlib>") == null) return ValidationError.InvalidMslOutput;
    if (std.mem.indexOf(u8, msl, "qk.") != null) return ValidationError.InvalidMslOutput;
    for (entry_names) |name| {
        var needle_buf: [128]u8 = undefined;
        const needle = std.fmt.bufPrint(&needle_buf, "kernel void {s}(", .{name}) catch return ValidationError.MissingEntrypoint;
        if (std.mem.indexOf(u8, msl, needle) == null) return ValidationError.MissingEntrypoint;
    }
}
