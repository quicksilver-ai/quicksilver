//! `quicksilver.ext.DoubleBufferedScheduler` — Async Pipelined Decode Round Overlap.
//!
//! Alternates two static scratch `Arena`s and a GPU `Event` timeline counter so round `N+1`
//! encodes and submits on the GPU while the CPU reads round `N`'s outputs from slot `N`'s
//! shared buffer — eliminating CPU-side GPU idle bubbles between decode rounds!
//!
//! Safety invariants (enforced by runtime guards and verified by `src/tests.zig`):
//! - At most ONE unsubmitted recording reservation (`recording_slot`) may be active on the
//!   ordered timeline at any time; calling `beginRound()` twice before `submitAsync()` or
//!   `abortRound()` is rejected so two tickets can never share a `signal_value`.
//! - `committed_timeline` only advances inside `submitAsync` AFTER `cb.commitAsync()` succeeds,
//!   and checks against `u64` overflow (`maxInt(u64)`), so `abortRound()` leaves no dangling wait.
//! - `submitAsync` takes `cb: *CommandBuffer`, moves ownership into `inflight[slot]` via
//!   `cb.take()` (clearing both `cb.raw` and `cb.handle`) so caller `errdefer cb.release()`
//!   can never double-release.
//! - `waitSlot` always clears `inflight[slot] = null` (even on execution error); GPU execution
//!   failure marks the timeline `poisoned = true`, blocking new acquisitions/commits until all
//!   in-flight work is drained and `resetTimeline(dev)` installs a fresh event timeline.
//! - `drainAll()` always drains BOTH slots unconditionally before returning the first error.

const std = @import("std");
const types = @import("../types.zig");
const device = @import("../device.zig");
const arena_mod = @import("../arena.zig");
const encoder_mod = @import("../encoder.zig");
const hold_mod = @import("../lifecycle/hold.zig");
const Error = types.Error;
const Arena = arena_mod.Arena;
const Event = device.Event;
const CommandBuffer = encoder_mod.CommandBuffer;
const GpuTiming = encoder_mod.GpuTiming;
const HoldContext = hold_mod.HoldContext;

pub const DoubleBufferedScheduler = struct {
    arenas: [2]Arena,
    inflight: [2]?CommandBuffer = .{ null, null },
    active_gen: [2]u64 = .{ 0, 0 },
    slot_signal: [2]u64 = .{ 0, 0 },
    recording_slot: ?u1 = null,
    event: Event,
    next_slot: u1 = 0,
    committed_timeline: u64 = 0,
    poisoned: bool = false,
    trace_sink: ?*const TraceSink = null,

    pub const TraceOp = enum {
        acquire,
        abort,
        commit,
        complete,
        retire,
        reset,
    };

    pub const TerminalStatus = enum {
        none,
        completed,
        failed,
    };

    pub const TraceEvent = struct {
        op: TraceOp,
        slot: u1,
        gen: u64,
        wait_value: u64,
        signal_value: u64,
        terminal: TerminalStatus,
    };

    pub const TraceSink = struct {
        ctx: *anyopaque,
        recordFn: *const fn (ctx: *anyopaque, ev: TraceEvent) void,
    };

    fn emitTrace(self: *const DoubleBufferedScheduler, ev: TraceEvent) void {
        if (self.trace_sink) |sink| {
            sink.recordFn(sink.ctx, ev);
        }
    }

    /// Context-free convenience constructor: attaches both ping-pong arenas to the process-wide
    /// fallback `HoldContext`, whose fault state after `CMD_STATUS_NOT_TERMINAL` requires a
    /// process restart to clear. Prefer `initWithContext` or `initWithHoldContext` whenever a
    /// `Context` is in scope.
    pub fn init(dev: device.Device, arena_capacity_bytes: usize) Error!DoubleBufferedScheduler {
        return initWithHoldContext(dev, arena_capacity_bytes, hold_mod.fallbackContext());
    }

    /// Context-owned constructor (Epic #464 Rev 2.8 §4.2): binds both ping-pong arenas directly
    /// to `ctx.holdContext()` so D4 context-lost faults stay scoped to `ctx` (never `fallbackContext()`).
    pub fn initWithContext(ctx: anytype, arena_capacity_bytes: usize) Error!DoubleBufferedScheduler {
        return initWithHoldContext(ctx.dev, arena_capacity_bytes, ctx.holdContext());
    }

    pub fn initWithHoldContext(
        dev: device.Device,
        arena_capacity_bytes: usize,
        hold_ctx: *HoldContext,
    ) Error!DoubleBufferedScheduler {
        var a0 = try Arena.initWithHoldContext(dev, arena_capacity_bytes, hold_ctx);
        errdefer a0.deinit();
        var a1 = try Arena.initWithHoldContext(dev, arena_capacity_bytes, hold_ctx);
        errdefer a1.deinit();
        const ev = try dev.createEvent();
        return .{
            .arenas = .{ a0, a1 },
            .event = ev,
        };
    }

    pub fn deinit(self: *DoubleBufferedScheduler) void {
        self.drainAll() catch {};
        self.recording_slot = null;
        self.event.deinit();
        self.arenas[0].deinit();
        self.arenas[1].deinit();
    }

    pub const RoundTicket = struct {
        slot: u1,
        gen: u64,
        arena: *Arena,
        wait_value: u64,
        signal_value: u64,
        event: Event,
    };

    /// Acquire the next ping-pong slot. Permits at most one active unsubmitted recording
    /// per ordered timeline. Waits for any in-flight command buffer in the target slot
    /// before resetting its `Arena`, while the other slot remains running asynchronously.
    /// Does NOT advance `committed_timeline` until `submitAsync` succeeds.
    pub fn beginRound(self: *DoubleBufferedScheduler) Error!RoundTicket {
        if (self.poisoned) return Error.UnsupportedOperation;
        if (self.recording_slot != null) return Error.UnsupportedOperation;
        const s = self.next_slot;
        if (self.inflight[s] != null) {
            _ = try self.waitSlot(s);
        }
        if (self.poisoned) return Error.UnsupportedOperation;
        if (self.committed_timeline == std.math.maxInt(u64)) return Error.UnsupportedOperation;
        if (self.active_gen[s] == std.math.maxInt(u64)) return Error.UnsupportedOperation;
        try self.arenas[s].reset();
        self.next_slot ^= 1;
        self.active_gen[s] += 1;
        const wait_v = self.committed_timeline;
        const sig_v = wait_v + 1;
        self.recording_slot = s;
        self.slot_signal[s] = sig_v;
        self.emitTrace(.{
            .op = .acquire,
            .slot = s,
            .gen = self.active_gen[s],
            .wait_value = wait_v,
            .signal_value = sig_v,
            .terminal = .none,
        });
        return .{
            .slot = s,
            .gen = self.active_gen[s],
            .arena = &self.arenas[s],
            .wait_value = wait_v,
            .signal_value = sig_v,
            .event = self.event,
        };
    }

    /// Release an unsubmitted recording reservation without advancing `committed_timeline`.
    /// Permitted even on a poisoned timeline so callers can unwind before `drainAll` + `resetTimeline`.
    pub fn abortRound(self: *DoubleBufferedScheduler, ticket: RoundTicket) Error!void {
        const rec = self.recording_slot orelse return Error.UnsupportedOperation;
        if (rec != ticket.slot) return Error.UnsupportedOperation;
        if (ticket.arena != &self.arenas[ticket.slot]) return Error.UnsupportedOperation;
        if (ticket.gen != self.active_gen[ticket.slot]) return Error.UnsupportedOperation;
        if (ticket.signal_value != self.slot_signal[ticket.slot]) return Error.UnsupportedOperation;
        if (self.inflight[ticket.slot] != null) return Error.UnsupportedOperation;
        self.recording_slot = null;
        self.slot_signal[ticket.slot] = 0;
        self.emitTrace(.{
            .op = .abort,
            .slot = ticket.slot,
            .gen = ticket.gen,
            .wait_value = ticket.wait_value,
            .signal_value = ticket.signal_value,
            .terminal = .none,
        });
    }

    /// Submit `cb` asynchronously for `ticket.slot`, consuming the active recording reservation,
    /// transferring command buffer ownership into the scheduler (`cb.raw` is nulled on success),
    /// and advancing `committed_timeline` strictly by 1.
    /// Refuses a forged `ticket.arena` or a `cb` that holds the opposite slot's scratch arena (K20).
    pub fn submitAsync(self: *DoubleBufferedScheduler, ticket: RoundTicket, cb: *CommandBuffer) Error!void {
        if (self.poisoned) return Error.UnsupportedOperation;
        const rec = self.recording_slot orelse return Error.UnsupportedOperation;
        if (rec != ticket.slot) return Error.UnsupportedOperation;
        if (ticket.arena != &self.arenas[ticket.slot]) return Error.UnsupportedOperation;
        if (ticket.gen != self.active_gen[ticket.slot]) return Error.UnsupportedOperation;
        if (self.inflight[ticket.slot] != null) return Error.UnsupportedOperation;
        if (self.committed_timeline == std.math.maxInt(u64)) return Error.UnsupportedOperation;
        if (ticket.wait_value != self.committed_timeline) return Error.UnsupportedOperation;
        if (ticket.signal_value != self.committed_timeline + 1 or ticket.signal_value != self.slot_signal[ticket.slot]) {
            return Error.UnsupportedOperation;
        }
        const other_slot: u1 = ticket.slot ^ 1;
        if (self.arenas[other_slot].ownerHold()) |other_hold| {
            if (cb.hasHold(other_hold)) return Error.UnsupportedOperation;
        }
        try cb.commitAsync();
        self.recording_slot = null;
        self.inflight[ticket.slot] = cb.take();
        self.committed_timeline = ticket.signal_value;
        self.emitTrace(.{
            .op = .commit,
            .slot = ticket.slot,
            .gen = ticket.gen,
            .wait_value = ticket.wait_value,
            .signal_value = ticket.signal_value,
            .terminal = .none,
        });
    }

    /// Wait for a specific submitted slot and return its GPU execution timing.
    /// Always clears `inflight[slot]` even if GPU execution failed; failure poisons the timeline.
    pub fn waitSlot(self: *DoubleBufferedScheduler, slot: u1) Error!GpuTiming {
        if (self.inflight[slot]) |*cb| {
            const gen = self.active_gen[slot];
            const sig = self.slot_signal[slot];
            const wait_v = if (sig > 0) sig - 1 else 0;
            defer {
                self.inflight[slot] = null;
                self.slot_signal[slot] = 0;
            }
            const timing = cb.wait() catch |e| {
                self.poisoned = true;
                self.emitTrace(.{
                    .op = .complete,
                    .slot = slot,
                    .gen = gen,
                    .wait_value = wait_v,
                    .signal_value = sig,
                    .terminal = .failed,
                });
                self.emitTrace(.{
                    .op = .retire,
                    .slot = slot,
                    .gen = gen,
                    .wait_value = wait_v,
                    .signal_value = sig,
                    .terminal = .failed,
                });
                return e;
            };
            self.emitTrace(.{
                .op = .complete,
                .slot = slot,
                .gen = gen,
                .wait_value = wait_v,
                .signal_value = sig,
                .terminal = .completed,
            });
            self.emitTrace(.{
                .op = .retire,
                .slot = slot,
                .gen = gen,
                .wait_value = wait_v,
                .signal_value = sig,
                .terminal = .completed,
            });
            return timing;
        }
        return .{};
    }

    /// Install a fresh GPU event timeline after draining all in-flight work and clearing
    /// any active recording. Preserves monotonic slot generations so prior tickets stay stale.
    pub fn resetTimeline(self: *DoubleBufferedScheduler, dev: device.Device) Error!void {
        if (self.recording_slot != null or self.inflight[0] != null or self.inflight[1] != null) {
            return Error.UnsupportedOperation;
        }
        const fresh_event = try dev.createEvent();
        self.event.deinit();
        self.event = fresh_event;
        self.committed_timeline = 0;
        self.poisoned = false;
        self.emitTrace(.{
            .op = .reset,
            .slot = 0,
            .gen = 0,
            .wait_value = 0,
            .signal_value = 0,
            .terminal = .none,
        });
    }

    /// Unconditionally drains BOTH slots before returning any error so `deinit()` never frees
    /// an active `Arena` or `Event` while slot 1 is still executing on GPU.
    pub fn drainAll(self: *DoubleBufferedScheduler) Error!void {
        var first_err: ?Error = null;
        _ = self.waitSlot(0) catch |e| {
            first_err = e;
        };
        _ = self.waitSlot(1) catch |e| {
            if (first_err == null) first_err = e;
        };
        if (first_err) |e| return e;
    }
};
