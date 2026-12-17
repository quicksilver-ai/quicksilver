//! `quicksilver.ext.DoubleBufferedScheduler` — Async Pipelined Decode Round Overlap.
//!
//! Alternates two static scratch `Arena`s and a GPU `Event` timeline counter so round `N+1`
//! encodes and submits on the GPU while the CPU reads round `N`'s outputs from slot `N`'s
//! shared buffer — eliminating CPU-side GPU idle bubbles between decode rounds!
//!
//! Safety invariants (modeled in `QuicksilverProofs.SchedulerProtocol`):
//! - At most ONE unsubmitted recording reservation (`recording_slot`) may be active on the
//!   ordered timeline at any time; calling `beginRound()` twice before `submitAsync()` or
//!   `abortRound()` is rejected so two tickets can never share a `signal_value`.
//! - `committed_timeline` only advances inside `submitAsync` AFTER `cb.commitAsync()` succeeds,
//!   and checks against `u64` overflow (`maxInt(u64)`), so `abortRound()` leaves no dangling wait.
//! - `submitAsync` takes `step: *qs.llm.Step`, submits via `step.submitForScheduler`, moves
//!   ownership into `inflight[slot]`, and marks caller's `step` moved so `defer step.deinit()`
//!   keeps all KV leases pinned until `waitSlot` calls `step.wait()` (`D01`).
//! - `waitSlot` always clears `inflight[slot] = null` (even on execution error); GPU execution
//!   failure marks the timeline `poisoned = true`, blocking new acquisitions/commits until all
//!   in-flight work is drained and `resetTimeline(dev)` installs a fresh event timeline.
//! - `drainAll()` always drains BOTH slots unconditionally before returning the first error.

const std = @import("std");
const types = @import("../types.zig");
const device = @import("../device.zig");
const arena_mod = @import("../arena.zig");
const encoder_mod = @import("../encoder.zig");
const llm_mod = @import("../llm.zig");
const Error = types.Error;
const Arena = arena_mod.Arena;
const Event = device.Event;
const Step = llm_mod.Step;
const GpuTiming = encoder_mod.GpuTiming;

pub const DoubleBufferedScheduler = struct {
    arenas: [2]Arena,
    inflight: [2]?Step = .{ null, null },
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

    pub fn init(dev: device.Device, arena_capacity_bytes: usize) Error!DoubleBufferedScheduler {
        var a0 = try Arena.init(dev, arena_capacity_bytes);
        errdefer a0.deinit();
        var a1 = try Arena.init(dev, arena_capacity_bytes);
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
        self.arenas[s].reset();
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

    /// Submit `step` asynchronously for `ticket.slot`, consuming the active recording reservation,
    /// transferring step ownership (including all bound KV leases) into the scheduler, marking the
    /// caller's `step` moved (`defer step.deinit()` becomes a no-op keeping pins alive until `waitSlot`),
    /// and advancing `committed_timeline` strictly by 1.
    pub fn submitAsync(self: *DoubleBufferedScheduler, ticket: RoundTicket, step: *Step) Error!void {
        if (self.poisoned) return Error.UnsupportedOperation;
        const rec = self.recording_slot orelse return Error.UnsupportedOperation;
        if (rec != ticket.slot) return Error.UnsupportedOperation;
        if (ticket.gen != self.active_gen[ticket.slot]) return Error.UnsupportedOperation;
        if (self.inflight[ticket.slot] != null) return Error.UnsupportedOperation;
        if (self.committed_timeline == std.math.maxInt(u64)) return Error.UnsupportedOperation;
        if (ticket.wait_value != self.committed_timeline) return Error.UnsupportedOperation;
        if (ticket.signal_value != self.committed_timeline + 1 or ticket.signal_value != self.slot_signal[ticket.slot]) {
            return Error.UnsupportedOperation;
        }
        try step.submitForScheduler(
            if (ticket.wait_value > 0) ticket.event else null,
            ticket.wait_value,
            ticket.event,
            ticket.signal_value,
        );
        self.recording_slot = null;
        self.inflight[ticket.slot] = step.*;
        step.markMovedToScheduler();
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

    /// Wait for a specific submitted slot via `step.wait()`, completing any bound KV leases,
    /// and return its GPU execution timing. Always clears `inflight[slot]` even on failure.
    pub fn waitSlot(self: *DoubleBufferedScheduler, slot: u1) Error!GpuTiming {
        if (self.inflight[slot]) |*step| {
            const gen = self.active_gen[slot];
            const sig = self.slot_signal[slot];
            const wait_v = if (sig > 0) sig - 1 else 0;
            defer {
                step.deinit();
                self.inflight[slot] = null;
                self.slot_signal[slot] = 0;
            }
            const timing = step.wait() catch |e| {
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
