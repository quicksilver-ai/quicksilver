// SPDX-License-Identifier: Apache-2.0
//! The one owner of how an engine closes: which call begins it, who finishes it, and who waits.
//!
//! `quickengine.h` gives the rule: any thread may call `close`, more than once; every `close` returns after the engine has
//! closed; inside a callback it returns at once, and the engine closes after the callback. Every engine that exports the
//! engine table uses this file, so that the rule has one implementation.
//!
//! `EngineHandles` also owns the end of the worker thread. After an open, the engine itself never joins or detaches it.

const std = @import("std");
const lifecycle = @import("qslifecycle");
const ModelSlot = @import("model_slot.zig").ModelSlot;

/// Live engine handles: opaque `*anyopaque` handles through `qslifecycle.SlotTable` (generation-checked), with every
/// concurrent entry gated by `Runtime.gate`.
///
/// `slot` is held from the open to the end of the close. `io` is the one that `Runtime` uses. `Runtime` has these fields:
/// - `gate: lifecycle.KillableRef = .{}`
/// - `worker: std.Thread`
/// - `worker_finishes_close: bool = false`, which only this file changes
/// - `handle: ?lifecycle.Handle = null`, which only this file changes
///
/// and these functions:
/// - `refuseNewWork()`: refuses new requests, cancels all others and wakes the worker. It sends no event.
/// - `onWorker()`: true on the worker thread.
/// - `cancel(id)`: cancels one request. It may send the `finished` event itself.
/// - `destroy()`: frees the engine. No call is running, and the worker has ended or is the caller.
///
/// The last thing that the worker does is to call `workerEnded`.
pub fn EngineHandles(comptime Runtime: type, comptime slot: *ModelSlot, comptime io: std.Io) type {
    return struct {
        var table: lifecycle.SlotTable(*Runtime) = .{};

        /// The engine that is closing now. A process runs one model at a time, so there is at most one.
        var close_mu: std.Io.Mutex = .init;
        var close_cond: std.Io.Condition = .init;
        var closing: ?lifecycle.Handle = null;

        /// `cancel` calls of this thread that are running, and the engine that a callback in one of them closed.
        threadlocal var cancel_depth: u32 = 0;
        threadlocal var closed_in_cancel: ?*Runtime = null;

        pub fn register(rt: *Runtime) error{OutOfMemory}!*anyopaque {
            const h = try table.acquire(std.heap.smp_allocator, rt);
            std.debug.assert(h.toU64() != 0);
            rt.handle = h;
            return @ptrFromInt(h.toU64());
        }

        fn decode(e: *anyopaque) lifecycle.Handle {
            return lifecycle.Handle.fromU64(@intFromPtr(e));
        }

        fn acquireCb(slot_rt: **Runtime, _: void) ?*Runtime {
            const rt = slot_rt.*;
            return if (rt.gate.tryAcquire()) rt else null;
        }

        pub fn acquireLive(e: *anyopaque) ?*Runtime {
            return (table.withLocked(decode(e), {}, acquireCb) orelse return null);
        }

        pub fn releaseLive(rt: *Runtime) void {
            rt.gate.release(io);
        }

        const Closer = struct { rt: *Runtime, first: bool, on_worker: bool };

        fn beginCloseCb(slot_rt: **Runtime, h: lifecycle.Handle) Closer {
            const rt = slot_rt.*;
            const first = rt.gate.beginClose();
            if (first) {
                close_mu.lockUncancelable(io);
                closing = h;
                close_mu.unlock(io);
            }
            return .{ .rt = rt, .first = first, .on_worker = rt.onWorker() };
        }

        /// The first close refuses new work at once. The rest waits for the worker and for all running calls, so inside a
        /// callback it must wait until the callback has returned: `cancel` or the worker then does it.
        /// Every other close waits until the first one has finished, but not inside a callback.
        pub fn closeHandle(e: *anyopaque) void {
            const h = decode(e);
            const found: ?Closer = table.withLocked(h, h, beginCloseCb);
            if (found) |c| {
                if (c.first) {
                    c.rt.refuseNewWork();
                    if (c.on_worker) {
                        c.rt.worker_finishes_close = true;
                    } else if (cancel_depth > 0) {
                        closed_in_cancel = c.rt;
                    } else {
                        c.rt.worker.join();
                        finishClose(c.rt);
                    }
                    return;
                }
                if (c.on_worker) return;
            }
            if (cancel_depth > 0) return;
            close_mu.lockUncancelable(io);
            defer close_mu.unlock(io);
            while (closing) |now| {
                if (!lifecycle.Handle.eql(now, h)) return;
                close_cond.waitUncancelable(io, &close_mu);
            }
        }

        /// Closes an engine that has no handle: a Zig program opened it, or `register` failed. Only after all other calls
        /// on it have returned, and not inside the callback of a `cancel`.
        pub fn closeUnregistered(rt: *Runtime) void {
            std.debug.assert(rt.handle == null);
            if (!rt.gate.beginClose()) return;
            rt.refuseNewWork();
            if (rt.onWorker()) {
                rt.worker_finishes_close = true;
                return;
            }
            rt.worker.join();
            finishClose(rt);
        }

        /// The last call of the worker thread, also after a failed open. Every other thread that frees `rt` joins the worker
        /// first.
        pub fn workerEnded(rt: *Runtime) void {
            if (!rt.worker_finishes_close) return;
            rt.worker.detach();
            finishClose(rt);
        }

        /// The worker has ended or is the caller. Retires the handle generation before `rt` is freed, so that a stale handle
        /// never finds it, and frees the model slot last.
        fn finishClose(rt: *Runtime) void {
            const registered = rt.handle;
            if (registered) |h| {
                rt.gate.waitDrained(io);
                _ = table.retire(h);
            }
            rt.destroy();
            close_mu.lockUncancelable(io);
            defer close_mu.unlock(io);
            slot.release();
            if (registered == null) return;
            closing = null;
            close_cond.broadcast(io);
        }

        pub fn cancel(e: *anyopaque, id: u64) void {
            const rt = acquireLive(e) orelse return;
            cancel_depth += 1;
            rt.cancel(id);
            cancel_depth -= 1;
            releaseLive(rt);
            if (cancel_depth > 0) return;
            const closed = closed_in_cancel orelse return;
            closed_in_cancel = null;
            closed.worker.join();
            finishClose(closed);
        }
    };
}
