// SPDX-License-Identifier: Apache-2.0
//! Quicksilver-only internal exemption for raw compute-encoder vtable dispatch (`#1747` PR 2).
//!
//! This module is NEVER exported via `b.addModule` or `src/root.zig` (`quicksilver`), so external
//! packages importing `quicksilver` cannot construct, unwrap, or invoke raw compute-encoder
//! backend hooks (`encSetKernel`, `encSetBuffer`, `encSetBuffers`, `encReplayBatch`,
//! `encSetBytes`, `encSetSharedMem`, `encBarrier`, `encLaunchBlocks`, `encLaunchThreads`,
//! `encEnd`). Within Quicksilver itself, `zigcheck` rule `OA-V1-Z2` confines access strictly
//! to the declared encoder, replay, backend, and order-window owners.

/// Opaque type-erased pointer target carried by `hal.VTable._raw_enc_vt`.
/// External callers cannot dereference or unwrap this handle because `Table` is not exported.
pub const OpaqueEncoderVTable = opaque {};

pub fn Table(
    comptime Err: type,
    comptime ReplayCmd: type,
    comptime ReplayBind: type,
    comptime ReplayPatchTensor: type,
) type {
    return struct {
        const Self = @This();

        encSetKernel: *const fn (enc: *anyopaque, kernel: *anyopaque) void,
        encSetBuffer: *const fn (enc: *anyopaque, buf: *anyopaque, offset: usize, slot: u32) void,
        encSetBuffers: ?*const fn (enc: *anyopaque, bufs: [*]const *anyopaque, offsets: [*]const usize, start_slot: u32, count: u32) Err!void,
        encReplayBatch: ?*const fn (
            enc: *anyopaque,
            cmds: [*]const ReplayCmd,
            n_cmds: u32,
            binds: [*]const ReplayBind,
            n_binds: u32,
            bytes_pool: ?[*]const u8,
            bytes_pool_len: usize,
            patches: ?[*]const ReplayPatchTensor,
            n_patches: u32,
            barrier_mode: u8,
        ) Err!void,
        encSetBytes: *const fn (enc: *anyopaque, ptr: *const anyopaque, len: usize, slot: u32) void,
        encSetSharedMem: *const fn (enc: *anyopaque, len: usize, slot: u32) void,
        encBarrier: *const fn (enc: *anyopaque) void,
        encLaunchBlocks: *const fn (enc: *anyopaque, grid: [3]u32, block: [3]u32) void,
        encLaunchThreads: *const fn (enc: *anyopaque, grid: [3]u32, block: [3]u32) void,
        encEnd: *const fn (enc: *anyopaque) void,

        pub inline fn erase(self: *const Self) *const OpaqueEncoderVTable {
            return @ptrCast(self);
        }

        pub inline fn unwrap(opaque_vt: *const OpaqueEncoderVTable) *const Self {
            return @ptrCast(@alignCast(opaque_vt));
        }
    };
}
