// SPDX-License-Identifier: Apache-2.0
//! `quicksilver.readback.Readback(T, Job)` — Single-owner typed D2H readback over landed `Hold`.
//!
//! Epic #464 Rev 2.8 §3.3 invariants:
//! - Explicit producer binding (no nameless writer): every readback names its producer
//!   when bound (`.stream_epoch`, `.command_buffer`, or `.scheduler_slot`). Reading an unbound
//!   readback fails closed with `Error.UnsupportedOperation`.
//! - Zero duplicate fault state on `Hold`: `read()` queries the recorded producer's own single
//!   fault fact (`ActiveStream.failed_epochs`, `CommandBuffer.wait()`, or
//!   `DoubleBufferedScheduler.poisoned`).
//! - Discrete VRAM guard: `init` checks `dev.info.has_unified_memory` and fails closed with
//!   `Error.UnsupportedOperation` on non-UMA devices (never dereferencing a null host pointer).
//! - Allocates via `Buffer.allocDomainWithHoldContext(..., .unified_shared, ctx.holdContext())`
//!   so D4 context-lost faults stay scoped to the owning `Context` (never `fallbackContext()`).
//! - `deinit()` calls `self.buf.deinit()` (single CPU ref drop; if GPU holds are still in flight,
//!   GPU completion frees the underlying buffer).

const std = @import("std");
const types = @import("types.zig");
const device = @import("device.zig");
const buffer_mod = @import("buffer.zig");
const encoder_mod = @import("encoder.zig");
const hold_mod = @import("lifecycle/hold.zig");
const scheduler_mod = @import("ext/scheduler.zig");

const Error = types.Error;
const DType = types.DType;
const Tensor = types.Tensor;
const Buffer = buffer_mod.Buffer;
const CommandBuffer = encoder_mod.CommandBuffer;
const Encoder = encoder_mod.Encoder;
const HoldContext = hold_mod.HoldContext;
const DoubleBufferedScheduler = scheduler_mod.DoubleBufferedScheduler;

/// Explicit named producer bound to a `Readback(T, Job)` (zero nameless writers).
pub fn Producer(comptime Job: type) type {
    return union(enum) {
        /// An `ActiveStream` epoch: `check_fn(ctx, epoch)` queries Slice A's `failed_epochs`
        /// directly and returns `Error.CommandBufferExecutionFailed` if `epoch` failed or aborted.
        stream_epoch: struct {
            ctx: *anyopaque,
            epoch: u64,
            check_fn: *const fn (ctx: *anyopaque, epoch: u64) Error!void,
        },
        /// A raw `CommandBuffer`: `read()` awaits `cb.wait()` (propagating execution failure) before
        /// verifying hold completion via `Hold.waitForReuse()`.
        command_buffer: *CommandBuffer,
        /// A `DoubleBufferedScheduler(Job)` ping-pong slot: `read()` awaits `sched.waitSlot(slot)` if
        /// still in-flight for `gen` and checks `sched.poisoned`.
        scheduler_slot: struct {
            sched: *DoubleBufferedScheduler(Job),
            slot: u1,
            gen: u64,
        },
    };
}

fn comptimeDType(comptime T: type) DType {
    return switch (T) {
        bool => .bool_,
        u8 => .uint8,
        u16 => .uint16,
        u32 => .uint32,
        u64 => .uint64,
        i8 => .int8,
        i16 => .int16,
        i32 => .int32,
        i64 => .int64,
        f16 => .float16,
        f32 => .float32,
        else => @compileError("Readback(T): unsupported scalar type " ++ @typeName(T)),
    };
}

/// `Job` is the job type of the `DoubleBufferedScheduler` that may produce this readback.
pub fn Readback(comptime T: type, comptime Job: type) type {
    comptime {
        _ = comptimeDType(T);
    }

    const CmdState = enum(u8) {
        pending,
        succeeded,
        failed,
    };

    return struct {
        const Self = @This();

        buf: Buffer,
        count: usize,
        producer: ?Producer(Job) = null,
        cmd_state: CmdState = .pending,

        /// Allocate a unified-memory readback buffer bound to `hold_ctx` (obtain via `ctx.holdContext()`).
        /// Fails closed with `Error.UnsupportedOperation` on non-UMA / discrete-VRAM devices.
        pub fn initWithHoldContext(dev: device.Device, hold_ctx: *HoldContext, count: usize) Error!Self {
            if (!dev.info.has_unified_memory) return Error.UnsupportedOperation;
            const elem_bytes = @sizeOf(T);
            const raw_bytes = std.math.mul(usize, count, elem_bytes) catch return Error.InvalidShape;
            const alloc_bytes = @max(raw_bytes, 16);
            var buf = try Buffer.allocDomainWithHoldContext(dev, alloc_bytes, .unified_shared, hold_ctx);
            errdefer buf.deinit();
            if (buf.ptr == null) return Error.UnsupportedOperation;
            return .{
                .buf = buf,
                .count = count,
            };
        }

        /// Convenience constructor accepting any context value providing `.dev` and `.holdContext()`.
        pub fn init(ctx: anytype, count: usize) Error!Self {
            return initWithHoldContext(ctx.dev, ctx.holdContext(), count);
        }

        /// Drop the CPU reference. If GPU holds are still in flight on the underlying buffer,
        /// GPU completion frees the buffer safely via `BufferHold.drop`.
        pub fn deinit(self: *Self) void {
            self.producer = null;
            self.count = 0;
            self.buf.deinit();
        }

        /// Build a 1-D `Tensor` view over this readback buffer (carrying `buf.ownerHold()`).
        pub fn tensor(self: *const Self) Error!Tensor {
            if (self.count > std.math.maxInt(i32)) return Error.InvalidShape;
            const dims = [_]i32{@intCast(self.count)};
            return self.buf.asTensor(&dims, comptimeDType(T));
        }

        /// Bind this readback tensor as a write target on `enc` at `slot` (taking a GPU hold via
        /// `Encoder.setTensor` -> `setTensorAccess`) and record its explicit named `producer`.
        pub fn bind(self: *Self, enc: *Encoder, slot: u32, producer: Producer(Job)) Error!void {
            const t = try self.tensor();
            try enc.setTensor(t, slot);
            self.producer = producer;
            self.cmd_state = .pending;
        }

        /// Record a named `producer` after binding `self.tensor()` manually through a higher-level
        /// kernel launcher (e.g. `ops.*` or `ext.llm.*`) that already called `enc.setTensor`.
        pub fn attachProducer(self: *Self, producer: Producer(Job)) void {
            self.producer = producer;
            self.cmd_state = .pending;
        }

        fn hostSlice(self: *const Self) Error![]const T {
            const raw_ptr = self.buf.ptr orelse return Error.UnsupportedOperation;
            if (self.count == 0) return &.{};
            const aligned: [*]const T = @ptrCast(@alignCast(raw_ptr));
            return aligned[0..self.count];
        }

        /// Wait for GPU holds to drop via `Hold.waitForReuse()` and verify the named producer's
        /// own single failure fact before returning the host-readable slice.
        /// Fails closed if unbound, if the producer failed/poisoned, if uncommitted holds remain
        /// (`Error.Busy`), or if the `HoldContext` was lost (`Error.ContextLost`).
        pub fn read(self: *Self) Error![]const T {
            const prod = self.producer orelse return Error.UnsupportedOperation;
            const hold = self.buf.ownerHold() orelse return Error.UnsupportedOperation;

            switch (prod) {
                .stream_epoch => |se| {
                    try hold.waitForReuse();
                    try se.check_fn(se.ctx, se.epoch);
                },
                .command_buffer => |cb| {
                    switch (self.cmd_state) {
                        .failed => return Error.CommandBufferExecutionFailed,
                        .pending => {
                            _ = cb.wait() catch |e| {
                                self.cmd_state = .failed;
                                return e;
                            };
                            try hold.waitForReuse();
                            self.cmd_state = .succeeded;
                        },
                        .succeeded => {
                            try hold.waitForReuse();
                        },
                    }
                },
                .scheduler_slot => |ss| {
                    if (ss.sched.poisoned) return Error.CommandBufferExecutionFailed;
                    if (ss.sched.inflight[ss.slot] != null and ss.sched.active_gen[ss.slot] == ss.gen) {
                        _ = try ss.sched.waitSlot(ss.slot);
                    }
                    try hold.waitForReuse();
                    if (ss.sched.poisoned) return Error.CommandBufferExecutionFailed;
                },
            }

            return self.hostSlice();
        }
    };
}
