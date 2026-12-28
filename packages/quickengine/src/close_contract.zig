// SPDX-License-Identifier: Apache-2.0
//! Tests of the `close` rule in `quickengine.h`, for every engine that exports the engine table. The engine's own test file
//! calls each function here from a test.

const std = @import("std");

/// `abi` is `engine_abi.zig`. `Harness` has:
/// - `engine: abi.Engine`
/// - `open() ?*anyopaque`: opens an engine with one running request at a time.
/// - `worker_event: abi.EventKind`: an event that every request gets on the engine's own thread.
pub fn CloseContract(comptime abi: type, comptime Harness: type) type {
    return struct {
        // Everything is static, because a failing close can leave threads behind.
        const eng: abi.Engine = Harness.engine;
        const prompt = [_]u32{ 1, 2 };
        const req: abi.Request = .{
            .prompt = abi.span(u32, &prompt),
            .max_tokens = 4,
            .sampling = .{ .temperature = 0.0 },
            .no_drafts = true,
            .cache = .{ .cold = true, .keep = false },
        };
        var handle: *anyopaque = undefined;
        var running: Watcher = .{};

        /// Counts the `finished` events of one request. It can hold the engine's thread, or close the engine, in the first
        /// callback for `act_on`.
        const Watcher = struct {
            act_on: abi.EventKind = Harness.worker_event,
            hold: bool = false,
            close: bool = false,
            acted: std.atomic.Value(bool) = .init(false),
            closed: std.atomic.Value(bool) = .init(false),
            release: std.atomic.Value(bool) = .init(false),
            finished: std.atomic.Value(u32) = .init(0),
            submit_after_close: bool = true,

            fn sink(self: *Watcher) abi.Sink {
                return .{ .ctx = self, .event = onEvent };
            }

            fn onEvent(ctx: *anyopaque, _: u64, raw_ev: *const abi.Event) callconv(.c) abi.Action {
                const self: *Watcher = @ptrCast(@alignCast(ctx));
                const ev = abi.copyInExact(abi.Event, raw_ev) catch return .stop;
                if (ev.kind == self.act_on and !self.acted.swap(true, .acq_rel)) {
                    if (self.hold) while (!self.release.load(.acquire)) std.atomic.spinLoopHint();
                    if (self.close) {
                        eng.close.?(handle);
                        eng.close.?(handle); // A second close in the callback returns too.
                        self.submit_after_close = eng.submit.?(handle, 99, &req, running.sink()).isOk();
                        self.closed.store(true, .release);
                    }
                }
                if (ev.kind == .finished) _ = self.finished.fetchAdd(1, .acq_rel);
                return .go;
            }
        };

        /// A call on its own thread, which runs `run`. `ended` waits at most `ms` for it.
        const Call = struct {
            done: std.atomic.Value(bool) = .init(false),

            fn run(self: *Call, f: *const fn () void) void {
                f();
                self.done.store(true, .release);
            }

            fn start(self: *Call, f: *const fn () void) !void {
                (try std.Thread.spawn(.{}, run, .{ self, f })).detach();
            }

            fn ended(self: *Call, ms: usize) bool {
                return waitFor(ms, self, isDone);
            }

            fn isDone(self: *Call) bool {
                return self.done.load(.acquire);
            }
        };

        fn waitFor(ms: usize, ctx: anytype, comptime done: fn (@TypeOf(ctx)) bool) bool {
            for (0..ms) |_| {
                if (done(ctx)) return true;
                std.testing.io.sleep(std.Io.Duration.fromMilliseconds(1), .awake) catch {};
            }
            return done(ctx);
        }

        fn wasClosed(w: *Watcher) bool {
            return w.closed.load(.acquire);
        }

        fn hasFinished(w: *Watcher) bool {
            return w.finished.load(.acquire) > 0;
        }

        fn close() void {
            eng.close.?(handle);
        }

        fn cancelSecond() void {
            eng.cancel.?(handle, 2);
        }

        fn openAndCloseAgain() !void {
            eng.close.?(Harness.open() orelse return error.TheNextOpenWasRefused);
        }

        /// Opens an engine and runs request 1, which holds the engine's thread in its first callback for `worker_event`.
        fn openWithRunning(first: Watcher) !void {
            handle = Harness.open() orelse return error.OpenFailed;
            running = first;
            running.hold = true;
            try std.testing.expect(eng.submit.?(handle, 1, &req, running.sink()).isOk());
            while (!running.acted.load(.acquire)) std.atomic.spinLoopHint();
        }

        /// A second close waits until the first one has finished.
        pub fn secondCloseWaits() !void {
            const S = struct {
                var first: Call = .{};
                var second: Call = .{};
            };
            try openWithRunning(.{});
            try S.first.start(&close);
            // The first close has begun when the engine refuses new work.
            while (eng.submit.?(handle, 2, &req, running.sink()).isOk()) eng.cancel.?(handle, 2);
            try S.second.start(&close);
            const too_early = S.second.ended(100);
            running.release.store(true, .release);
            try std.testing.expect(S.first.ended(10_000));
            try std.testing.expect(S.second.ended(10_000));
            try std.testing.expect(!too_early);
            try openAndCloseAgain();
        }

        /// A close in the callback of a cancelled waiting request ends before that `cancel` returns.
        pub fn closeInCancelCallback() !void {
            const S = struct {
                var waiting: Watcher = .{ .act_on = .finished, .close = true };
                var call: Call = .{};
            };
            try openWithRunning(.{});
            try std.testing.expect(eng.submit.?(handle, 2, &req, S.waiting.sink()).isOk());
            try S.call.start(&cancelSecond);
            const returned = waitFor(10_000, &S.waiting, wasClosed);
            running.release.store(true, .release);
            try std.testing.expect(returned);
            try std.testing.expect(S.call.ended(10_000));
            try std.testing.expectEqual(@as(u32, 1), S.waiting.finished.load(.acquire));
            try std.testing.expect(!S.waiting.submit_after_close);
            try openAndCloseAgain();
        }

        /// A close in a callback on the engine's own thread returns at once, and another thread can wait for its end.
        pub fn closeOnWorker() !void {
            const S = struct {
                var only: Watcher = .{ .close = true };
                var second: Call = .{};
            };
            handle = Harness.open() orelse return error.OpenFailed;
            try std.testing.expect(eng.submit.?(handle, 1, &req, S.only.sink()).isOk());
            try std.testing.expect(waitFor(10_000, &S.only, hasFinished));
            try std.testing.expect(!S.only.submit_after_close);
            try S.second.start(&close);
            try std.testing.expect(S.second.ended(10_000));
            try std.testing.expectEqual(@as(u32, 1), S.only.finished.load(.acquire));
            try openAndCloseAgain();
        }

        /// The same while other requests wait: each of them gets exactly one `finished` event.
        pub fn closeOnWorkerWithWaiting() !void {
            const S = struct {
                var waiting: [3]Watcher = @splat(.{ .act_on = .prefilled });
                var second: Call = .{};
            };
            try openWithRunning(.{ .close = true });
            for (&S.waiting, 2..) |*w, id| try std.testing.expect(eng.submit.?(handle, id, &req, w.sink()).isOk());
            running.release.store(true, .release);
            try std.testing.expect(waitFor(10_000, &running, wasClosed));
            try std.testing.expect(!running.submit_after_close);
            try S.second.start(&close);
            try std.testing.expect(S.second.ended(10_000));
            try std.testing.expectEqual(@as(u32, 1), running.finished.load(.acquire));
            for (&S.waiting) |*w| try std.testing.expectEqual(@as(u32, 1), w.finished.load(.acquire));
            try openAndCloseAgain();
        }
    };
}
