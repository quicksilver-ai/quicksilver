//! The one owner of the end of a submitted command buffer, for backends whose driver does not call
//! completion handlers itself. Each stream has one `Completer`. Commands join it in queue order and
//! end in that order, on its thread or on a thread that waits.
const std = @import("std");
const alloc = std.heap.c_allocator;

pub fn monotonicNs() i128 {
    var ts: std.c.timespec = undefined;
    if (std.c.clock_gettime(.MONOTONIC, &ts) != 0) return 0;
    return @as(i128, ts.sec) * std.time.ns_per_s + @as(i128, ts.nsec);
}

pub const Completer = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    work: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    changed: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,
    head: ?*Entry = null,
    tail: ?*Entry = null,
    stopping: bool = false,
    ended: bool = false,
    thread: std.Thread = undefined,
    worker_id: std.atomic.Value(std.Thread.Id) = .init(0),
    /// The thread that completes the first command now, 0 for none. Changes under `mu`.
    busy: std.atomic.Value(std.Thread.Id) = .init(0),
    /// One for the stream and one for the thread.
    refs: std.atomic.Value(usize) = .init(2),

    /// Part of a backend's command. A queued entry owns one reference to its command, and the
    /// command owns one to the stream.
    pub const Entry = struct {
        vt: *const VTable,
        next: ?*Entry = null,
        /// Guarded by `mu`.
        done: bool = false,
        /// When the command became the first in the queue. Its time limit starts here.
        head_ns: i128 = 0,

        pub const VTable = struct {
            /// Waits for the GPU. True only if the GPU is proven done with the command. Several
            /// threads may be inside for one command.
            awaitGpu: *const fn (e: *Entry, spin_ns: u64) bool,
            /// Runs once, without `mu`: gives back what the proof allows and calls the handler.
            complete: *const fn (e: *Entry, proven: bool) void,
            retain: *const fn (e: *Entry) void,
            release: *const fn (e: *Entry) void,
        };
    };

    pub fn start() error{ OutOfMemory, ThreadStartFailed }!*Completer {
        const q = try alloc.create(Completer);
        errdefer alloc.destroy(q);
        q.* = .{};
        q.thread = std.Thread.spawn(.{}, run, .{q}) catch return error.ThreadStartFailed;
        return q;
    }

    /// Call once, before the last `unref` of the stream. Returns after all queued commands have ended,
    /// except in a completion handler or on the completion thread, which cannot wait for themselves.
    pub fn stop(q: *Completer) void {
        q.lock();
        q.stopping = true;
        _ = std.c.pthread_cond_signal(&q.work);
        q.unlock();
        if (q.inHandler() or q.worker_id.load(.acquire) == std.Thread.getCurrentId()) {
            q.thread.detach();
        } else {
            q.thread.join();
        }
    }

    pub fn unref(q: *Completer) void {
        if (q.refs.fetchSub(1, .acq_rel) != 1) return;
        _ = std.c.pthread_cond_destroy(&q.changed);
        _ = std.c.pthread_cond_destroy(&q.work);
        _ = std.c.pthread_mutex_destroy(&q.mu);
        alloc.destroy(q);
    }

    /// Takes over one reference to the command. The caller holds the lock that orders submissions.
    pub fn push(q: *Completer, e: *Entry) void {
        q.lock();
        defer q.unlock();
        if (q.tail) |t| {
            t.next = e;
        } else {
            e.head_ns = monotonicNs();
            q.head = e;
        }
        q.tail = e;
        if (!q.ended) {
            _ = std.c.pthread_cond_signal(&q.work);
        } else if (!q.inHandler()) {
            // The stream was released before this commit, so no thread is left to end the command.
            while (!e.done) q.completeHeadLocked(0);
        }
    }

    /// True inside a completion handler of this stream. Waiting for the stream there would never end.
    pub fn inHandler(q: *const Completer) bool {
        return q.busy.load(.acquire) == std.Thread.getCurrentId();
    }

    pub fn isDone(q: *Completer, e: *const Entry) bool {
        q.lock();
        defer q.unlock();
        return e.done;
    }

    /// Sleeps until the thread has completed `e`.
    pub fn waitDone(q: *Completer, e: *const Entry) void {
        q.lock();
        defer q.unlock();
        while (!e.done) _ = std.c.pthread_cond_wait(&q.changed, &q.mu);
    }

    /// Waits for the GPU on the calling thread too, so that no thread switch delays the caller.
    pub fn helpUntilDone(q: *Completer, e: *const Entry, spin_ns: u64) void {
        q.lock();
        defer q.unlock();
        while (!e.done) q.completeHeadLocked(spin_ns);
    }

    fn lock(q: *Completer) void {
        _ = std.c.pthread_mutex_lock(&q.mu);
    }

    fn unlock(q: *Completer) void {
        _ = std.c.pthread_mutex_unlock(&q.mu);
    }

    fn run(q: *Completer) void {
        q.worker_id.store(std.Thread.getCurrentId(), .release);
        defer q.unref();
        q.lock();
        defer q.unlock();
        while (true) {
            while (q.head == null and !q.stopping) _ = std.c.pthread_cond_wait(&q.work, &q.mu);
            if (q.head == null) break;
            q.completeHeadLocked(0);
        }
        q.ended = true;
    }

    /// `mu` is held on entry and on return, but not while this waits or while a handler runs.
    fn completeHeadLocked(q: *Completer, spin_ns: u64) void {
        const e = q.head.?;
        e.vt.retain(e);
        q.unlock();
        const proven = e.vt.awaitGpu(e, spin_ns);
        q.lock();
        while (q.busy.load(.monotonic) != 0) _ = std.c.pthread_cond_wait(&q.changed, &q.mu);
        // Another thread may have completed `e` in the meantime; then this result is out of date.
        const mine = q.head == e;
        if (mine) {
            q.busy.store(std.Thread.getCurrentId(), .release);
            q.unlock();
            e.vt.complete(e, proven);
            q.lock();
            q.head = e.next;
            if (e.next) |next| next.head_ns = monotonicNs() else q.tail = null;
            e.done = true;
            q.busy.store(0, .release);
            _ = std.c.pthread_cond_broadcast(&q.changed);
        }
        q.unlock();
        if (mine) e.vt.release(e);
        e.vt.release(e);
        q.lock();
    }
};

const TestCommand = struct {
    q: *Completer,
    entry: Completer.Entry = .{ .vt = &vt },
    refs: std.atomic.Value(i32) = .init(1),
    /// The completion thread finds no proof, and only after this is set.
    worker_may_return: std.atomic.Value(bool) = .init(false),
    worker_waits: std.atomic.Value(bool) = .init(false),
    calls: u32 = 0,
    proven: bool = false,
    ran_on: std.Thread.Id = 0,
    in_handler: bool = false,

    const vt: Completer.Entry.VTable = .{ .awaitGpu = awaitGpu, .complete = complete, .retain = retain, .release = release };

    fn from(e: *Completer.Entry) *TestCommand {
        return @fieldParentPtr("entry", e);
    }
    fn awaitGpu(e: *Completer.Entry, _: u64) bool {
        const c = from(e);
        if (std.Thread.getCurrentId() != c.q.worker_id.load(.acquire)) return true;
        c.worker_waits.store(true, .release);
        while (!c.worker_may_return.load(.acquire)) std.atomic.spinLoopHint();
        return false;
    }
    fn complete(e: *Completer.Entry, proven: bool) void {
        const c = from(e);
        c.calls += 1;
        c.proven = proven;
        c.ran_on = std.Thread.getCurrentId();
        c.in_handler = c.q.inHandler();
    }
    fn retain(e: *Completer.Entry) void {
        _ = from(e).refs.fetchAdd(1, .monotonic);
    }
    fn release(e: *Completer.Entry) void {
        _ = from(e).refs.fetchSub(1, .acq_rel);
    }
};

test "completer: a caller completes the command on its own thread, and the late result of the completion thread counts for nothing" {
    const q = try Completer.start();
    var c: TestCommand = .{ .q = q };
    q.push(&c.entry);
    while (!c.worker_waits.load(.acquire)) std.atomic.spinLoopHint();
    q.helpUntilDone(&c.entry, 0);
    try std.testing.expect(q.isDone(&c.entry));
    // The pin of the completion thread keeps the command alive while it still waits.
    try std.testing.expectEqual(@as(i32, 1), c.refs.load(.acquire));
    c.worker_may_return.store(true, .release);
    q.stop();
    try std.testing.expectEqual(@as(i32, 0), c.refs.load(.acquire));
    try std.testing.expectEqual(@as(u32, 1), c.calls);
    try std.testing.expect(c.proven);
    try std.testing.expectEqual(std.Thread.getCurrentId(), c.ran_on);
    try std.testing.expect(c.in_handler);
    try std.testing.expect(!q.inHandler());

    // Without a thread the push itself ends the command.
    var late: TestCommand = .{ .q = q };
    q.push(&late.entry);
    try std.testing.expectEqual(@as(u32, 1), late.calls);
    try std.testing.expectEqual(@as(i32, 0), late.refs.load(.acquire));
    q.unref();
}

test "completer: commands end in the order of their push, on the completion thread, without a caller" {
    const q = try Completer.start();
    var cmds: [8]TestCommand = undefined;
    for (&cmds) |*c| c.* = .{ .q = q, .worker_may_return = .init(true) };
    for (&cmds) |*c| q.push(&c.entry);
    q.stop();
    for (&cmds, 0..) |*c, i| {
        try std.testing.expectEqual(@as(u32, 1), c.calls);
        try std.testing.expect(!c.proven);
        try std.testing.expect(c.in_handler);
        if (i > 0) try std.testing.expect(c.entry.head_ns >= cmds[i - 1].entry.head_ns);
    }
    q.unref();
}
