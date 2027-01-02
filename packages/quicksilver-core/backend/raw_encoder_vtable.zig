// SPDX-License-Identifier: Apache-2.0
//! Quicksilver-only internal exemption for raw compute-encoder vtable dispatch (`#1747` PR 2).
//!
//! This module is NEVER exported via `b.addModule` or `packages/quicksilver-core/root.zig` (`quicksilver`), so callers
//! using the public API cannot inadvertently construct, unwrap, or invoke raw compute-encoder
//! backend hooks (`encSetKernel`, `encSetBuffer`, `encSetBuffers`, `encReplayBatch`,
//! `encSetBytes`, `encSetSharedMem`, `encBarrier`, `encLaunchBlocks`, `encLaunchThreads`,
//! `encEnd`). Within Quicksilver itself, `zigcheck` rule `OA-V1-Z2` confines access strictly
//! to the declared encoder, replay, backend, plugin-export, and order-window owners.
//!
//! Threat model (aligned with `DispatchTicket`): this boundary stops mistakes, accidental raw
//! dispatch, and edited/copied public vtable fields across packages. It does not defend against
//! deliberate same-process memory casts (`@ptrCast` of `_raw_enc_vt`), `dlsym` of a loaded backend
//! plugin's `qs_backend_plugin_init_v3` C symbol, or test-only helpers compiled under
//! `builtin.is_test`. Stock MLX custom kernels (`mlx_fast_metal_kernel_apply` and its CUDA
//! equivalent, guarded by `validateCustomWriteInputs`) remain the one sanctioned runtime
//! exemption that launches caller-supplied kernel source.

/// Opaque type-erased pointer target carried by `hal.VTable._raw_enc_vt`.
/// Public callers cannot dereference or unwrap this handle without a deliberate unsafe cast
/// because `Table` is not exported.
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
