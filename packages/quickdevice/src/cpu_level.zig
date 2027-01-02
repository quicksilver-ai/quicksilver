//! The x86-64 level of this computer, from its processor and its operating system. It is not part of the device
//! profile, because a profile can be declared by hand or come from another computer.

const std = @import("std");
const builtin = @import("builtin");

/// The names are those of `zig build -Dcpu=`. Each level includes the ones before it.
pub const X86Level = enum { x86_64, x86_64_v2, x86_64_v3, x86_64_v4 };

/// The registers that name the features. A CPUID leaf that the processor does not have is 0.
pub const Registers = packed struct(u128) {
    leaf1_ecx: u32 = 0,
    leaf7_ebx: u32 = 0,
    extended1_ecx: u32 = 0,
    /// The registers that the operating system saves. Without that, a program cannot use them.
    xcr0: u32 = 0,

    fn has(self: Registers, need: Registers) bool {
        const have: u128 = @bitCast(self);
        const mask: u128 = @bitCast(need);
        return have & mask == mask;
    }
};

const OSXSAVE: u32 = 1 << 27;

const Step = struct { level: X86Level, adds: Registers };

/// What each level adds, by the x86-64 psABI.
const steps = [_]Step{
    .{ .level = .x86_64_v2, .adds = .{
        // SSE3, SSSE3, CMPXCHG16B, SSE4.1, SSE4.2, POPCNT
        .leaf1_ecx = 1 << 0 | 1 << 9 | 1 << 13 | 1 << 19 | 1 << 20 | 1 << 23,
        // LAHF
        .extended1_ecx = 1 << 0,
    } },
    .{ .level = .x86_64_v3, .adds = .{
        // FMA, MOVBE, OSXSAVE, AVX, F16C
        .leaf1_ecx = 1 << 12 | 1 << 22 | OSXSAVE | 1 << 28 | 1 << 29,
        // BMI1, AVX2, BMI2
        .leaf7_ebx = 1 << 3 | 1 << 5 | 1 << 8,
        // LZCNT. An older processor runs it as BSR, which gives another number and no error.
        .extended1_ecx = 1 << 5,
        // XMM, YMM
        .xcr0 = 1 << 1 | 1 << 2,
    } },
    .{ .level = .x86_64_v4, .adds = .{
        // AVX512F, AVX512DQ, AVX512CD, AVX512BW, AVX512VL
        .leaf7_ebx = 1 << 16 | 1 << 17 | 1 << 28 | 1 << 30 | 1 << 31,
        // the mask registers, and both parts of ZMM
        .xcr0 = 1 << 5 | 1 << 6 | 1 << 7,
    } },
};

pub fn levelOf(registers: Registers) X86Level {
    var level: X86Level = .x86_64;
    for (steps) |step| {
        if (!registers.has(step.adds)) break;
        level = step.level;
    }
    return level;
}

/// The level of this computer, or null if it is not an x86-64 one.
pub fn host() ?X86Level {
    if (comptime builtin.cpu.arch != .x86_64) return null;
    const leaf1_ecx = cpuid(1).ecx;
    return levelOf(.{
        .leaf1_ecx = leaf1_ecx,
        .leaf7_ebx = if (cpuid(0).eax >= 7) cpuid(7).ebx else 0,
        .extended1_ecx = if (cpuid(0x8000_0000).eax >= 0x8000_0001) cpuid(0x8000_0001).ecx else 0,
        .xcr0 = if (leaf1_ecx & OSXSAVE != 0) readXcr0() else 0,
    });
}

const Leaf = struct { eax: u32, ebx: u32, ecx: u32 };

fn cpuid(leaf: u32) Leaf {
    var eax: u32 = undefined;
    var ebx: u32 = undefined;
    var ecx: u32 = undefined;
    var edx: u32 = undefined;
    asm volatile ("cpuid"
        : [eax] "={eax}" (eax),
          [ebx] "={ebx}" (ebx),
          [ecx] "={ecx}" (ecx),
          [edx] "={edx}" (edx),
        : [leaf] "{eax}" (leaf),
          [subleaf] "{ecx}" (@as(u32, 0)),
    );
    return .{ .eax = eax, .ebx = ebx, .ecx = ecx };
}

fn readXcr0() u32 {
    // As in std/zig/system/x86.zig, which has no public function for it.
    return asm volatile (
        \\ xor %%ecx, %%ecx
        \\ xgetbv
        : [_] "={eax}" (-> u32),
        :
        : .{ .edx = true, .ecx = true });
}

test "cpu_level: a processor has a level only with every feature of it and of the levels below" {
    var all: u128 = 0;
    var below: X86Level = .x86_64;
    try std.testing.expectEqual(below, levelOf(.{}));
    for (steps) |step| {
        const adds: u128 = @bitCast(step.adds);
        all |= adds;
        try std.testing.expectEqual(step.level, levelOf(@bitCast(all)));
        for (0..128) |bit| {
            const mask = @as(u128, 1) << @intCast(bit);
            if (adds & mask != 0) try std.testing.expectEqual(below, levelOf(@bitCast(all & ~mask)));
        }
        below = step.level;
    }

    // All of v3 and v4, without one feature of v2.
    var registers: Registers = @bitCast(all);
    registers.extended1_ecx &= ~@as(u32, 1);
    try std.testing.expectEqual(X86Level.x86_64, levelOf(registers));
}

test "cpu_level: real processors" {
    const nehalem: Registers = .{ .leaf1_ecx = 0x0098e3bd, .extended1_ecx = 0x1 };
    try std.testing.expectEqual(X86Level.x86_64_v2, levelOf(nehalem));
    var haswell: Registers = .{ .leaf1_ecx = 0x7ffafbbf, .leaf7_ebx = 0x000027ab, .extended1_ecx = 0x21, .xcr0 = 0b111 };
    try std.testing.expectEqual(X86Level.x86_64_v3, levelOf(haswell));
    haswell.xcr0 = 0b011;
    try std.testing.expectEqual(X86Level.x86_64_v2, levelOf(haswell));
}

test "cpu_level: this computer has at least the level that this test is built for" {
    if (comptime builtin.cpu.arch != .x86_64) return std.testing.expectEqual(null, host());
    const built_for: X86Level = if (comptime builtin.cpu.has(.x86, .avx2)) .x86_64_v3 else .x86_64;
    try std.testing.expect(@backingInt(host().?) >= @backingInt(built_for));
}
