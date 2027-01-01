// SPDX-License-Identifier: Apache-2.0

//! The one owner of the life of every program that `qpk` and `qsrv` start and wait for (#2028).
//!
//! Rule: the command ends only after its program has ended, and it passes every stop on. A caller
//! says only which `Kind` its program is. Process groups, signals and the terminal are set here and
//! nowhere else.
//!
//! One program runs at a time: the signal handler has one place to report to. A second thread waits
//! for its turn; one thread must not start a program while another of its programs runs.

const std = @import("std");
const builtin = @import("builtin");

const SIG = std.posix.SIG;
const W = std.posix.W;
const pid_t = std.posix.pid_t;
const fd_t = std.posix.fd_t;

const c = struct {
    extern "c" fn getpgrp() pid_t;
    extern "c" fn tcgetpgrp(fd: fd_t) pid_t;
    extern "c" fn tcsetpgrp(fd: fd_t, pgrp: pid_t) c_int;
};

pub const Kind = enum {
    /// Runs for the user: scripts, signing, a push. It may use the terminal, so it stays in our
    /// process group when we are in front of one. After a stop signal it has all the time it wants.
    user,
    /// Works for us: builds, downloads, unpacking. It always has its own process group, may not use
    /// the terminal, and leaves nothing running. After a stop signal it has `STOP_GRACE_MS`.
    work,
};

pub const STOP_GRACE_MS = 2000;

/// The signals that stop a command. When several came at once, the command ends by the first one here.
const STOPS = [_]SIG{ .TERM, .HUP, .INT, .QUIT };
const WATCHED = STOPS ++ [_]SIG{ .TSTP, .CONT, .CHLD };

/// Held from `Program.start` to `Program.deinit`.
var g_turn: std.Io.Mutex = .init;
var g_came: std.atomic.Value(u64) = .init(0);
var g_wake_fd: std.atomic.Value(fd_t) = .init(-1);

fn bit(sig: SIG) u64 {
    return @as(u64, 1) << @intCast(@backingInt(sig));
}

fn onSignal(sig: SIG) callconv(.c) void {
    const errno = std.c._errno().*;
    _ = g_came.fetchOr(bit(sig), .acq_rel);
    _ = std.c.write(g_wake_fd.load(.acquire), "s", 1);
    std.c._errno().* = errno;
}

fn firstStop(came: u64) ?SIG {
    for (STOPS) |sig| {
        if (came & bit(sig) != 0) return sig;
    }
    return null;
}

fn setDefault(sig: SIG, before: ?*std.posix.Sigaction) void {
    std.posix.sigaction(sig, &.{ .handler = .{ .handler = SIG.DFL }, .mask = std.posix.sigemptyset(), .flags = 0 }, before);
}

/// While a program runs, a signal only leaves a note and wakes `Program.poll` through a pipe.
const Signals = struct {
    wake: [2]fd_t,
    before: [WATCHED.len]std.posix.Sigaction,

    fn install() error{NoSignalPipe}!Signals {
        var self: Signals = undefined;
        if (std.c.pipe(&self.wake) != 0) return error.NoSignalPipe;
        for (self.wake) |fd| {
            _ = std.c.fcntl(fd, std.posix.F.SETFD, @as(c_int, std.posix.FD_CLOEXEC));
            setNonBlocking(fd);
        }
        g_came.store(0, .release);
        g_wake_fd.store(self.wake[1], .release);
        const note: std.posix.Sigaction = .{
            .handler = .{ .handler = onSignal },
            .mask = std.posix.sigemptyset(),
            .flags = std.posix.SA.RESTART,
        };
        for (WATCHED, &self.before) |sig, *before| {
            std.posix.sigaction(sig, &note, before);
            // A signal that our caller ignores stays ignored (`nohup`). We need the note of the last two.
            if (sig != .CHLD and sig != .CONT and before.handler.handler == SIG.IGN) std.posix.sigaction(sig, before, null);
        }
        return self;
    }

    /// Returns the signals that nobody has looked at.
    fn restore(self: *Signals) u64 {
        for (WATCHED, &self.before) |sig, *before| std.posix.sigaction(sig, before, null);
        g_wake_fd.store(-1, .release);
        for (self.wake) |fd| _ = std.c.close(fd);
        return g_came.swap(0, .acq_rel);
    }
};

pub const Program = struct {
    io: std.Io,
    /// For its pipes. Only this file waits for it or signals it.
    process: std.process.Child,
    kind: Kind,
    pid: pid_t,
    own_group: bool,
    signals: Signals,
    term: ?std.process.Child.Term = null,
    /// The first stop signal that came. We end by it after the program has ended.
    stopped_by: ?SIG = null,
    kill_at_ns: ?i96 = null,
    /// Time that we spent stopped by Ctrl-Z.
    paused_ns: i96 = 0,
    /// The terminal belongs to the group of the program (see `onStopped`).
    has_terminal: bool = false,
    asked_for_input: bool = false,

    pub const StartError = std.process.SpawnError || error{NoSignalPipe};
    pub const WaitError = error{
        TimedOut,
        /// The program was ended because it wanted to read from a terminal that it may not use.
        AskedForInput,
    };

    /// Always followed by `deinit`.
    pub fn start(io: std.Io, kind: Kind, options: std.process.SpawnOptions) StartError!Program {
        g_turn.lockUncancelable(io);
        errdefer g_turn.unlock(io);
        const own_group = kind == .work or !inFrontOfTerminal();
        var signals = try Signals.install();
        errdefer if (firstStop(signals.restore())) |sig| endBy(sig);
        var with_group = options;
        with_group.pgid = if (own_group) 0 else null;
        adoptOrphans(true);
        errdefer adoptOrphans(false);
        const process = try std.process.spawn(io, with_group);
        // `spawn` returns after the exec, so the group exists. A Ctrl-C before the exec reached only
        // the copy of our handler in the child.
        if (!own_group) for ([_]SIG{ .INT, .QUIT }) |sig| {
            if (g_came.load(.acquire) & bit(sig) != 0) _ = std.posix.system.kill(process.id.?, sig);
        };
        return .{
            .io = io,
            .process = process,
            .kind = kind,
            .pid = process.id.?,
            .own_group = own_group,
            .signals = signals,
        };
    }

    /// A clock that stands still while we are stopped by Ctrl-Z. Every time limit uses it.
    pub fn now(self: *const Program) i96 {
        return awakeNs(self.io) - self.paused_ns;
    }

    /// Waits until one of `fds` is ready, a signal came, or `timeout_ms` is over, and acts on what
    /// came. The last entry of `fds` belongs to this function. Returns how many others are ready.
    pub fn poll(self: *Program, fds: []std.posix.pollfd, timeout_ms: ?i96) usize {
        var limit = timeout_ms;
        if (self.kill_at_ns) |at| {
            const left = @max(0, @divTrunc(at - self.now(), std.time.ns_per_ms) + 1);
            limit = @min(left, limit orelse left);
        }
        const wake = &fds[fds.len - 1];
        wake.* = .{ .fd = self.signals.wake[0], .events = std.posix.POLL.IN, .revents = 0 };
        const ready = std.posix.poll(fds, if (limit) |ms| @intCast(std.math.clamp(ms, 0, std.math.maxInt(i32))) else -1) catch 0;
        const woken = ready > 0 and wake.revents != 0;
        self.heed();
        return ready - @intFromBool(woken);
    }

    fn heed(self: *Program) void {
        var buf: [64]u8 = undefined;
        while (std.c.read(self.signals.wake[0], &buf, buf.len) > 0) {}
        // After the read: a signal from here on leaves a new byte in the pipe.
        const came = g_came.swap(0, .acq_rel);
        for (STOPS) |sig| {
            if (came & bit(sig) == 0) continue;
            if (self.stopped_by == null or self.programDecides()) {
                self.stopped_by = sig;
                if (self.kind == .work) self.kill_at_ns = self.now() + STOP_GRACE_MS * std.time.ns_per_ms;
            }
            self.passOn(sig);
        }
        if (came & bit(.TSTP) != 0) self.pause();
        while (self.term == null and self.collect(W.NOHANG | W.UNTRACED)) {}
        if (self.kill_at_ns) |at| {
            // Not only `kill`: a helper that left the group can hold a pipe open that our caller reads.
            if (self.now() >= at) self.deinit();
        }
    }

    /// Waits for the end of the program, at most until `deadline_ns` on the clock `now`. After a stop
    /// signal it does not return: we end by that signal.
    pub fn wait(self: *Program, deadline_ns: ?i96) WaitError!std.process.Child.Term {
        while (self.term == null) {
            const left_ms: ?i96 = if (deadline_ns) |at| blk: {
                const left_ns = at - self.now();
                if (left_ns <= 0) {
                    self.kill();
                    return error.TimedOut;
                }
                break :blk @divTrunc(left_ns, std.time.ns_per_ms) + 1;
            } else null;
            var fds: [1]std.posix.pollfd = undefined;
            _ = self.poll(&fds, left_ms);
        }
        if (self.endsBy() != null) self.deinit();
        if (self.asked_for_input) return error.AskedForInput;
        return self.term.?;
    }

    /// Asks a work program to end, so that it can remove its lock files, and ends it hard after
    /// `grace_ms`. It counts as ended only with its helpers: they can hold a connection or a lock file.
    /// Returns whether all of them ended without force.
    pub fn endWithin(self: *Program, grace_ms: u64) bool {
        std.debug.assert(self.own_group);
        self.send(.TERM);
        // A process that stands still gets the first signal only when it goes on.
        self.send(.CONT);
        const end = self.now() + @as(i96, grace_ms) * std.time.ns_per_ms;
        while (self.now() < end) {
            // In a container whose first process does not collect ended ones, they stay in the group
            // for ever, but their pipes are closed.
            const closed = pipeIsClosed(self.process.stdout) and pipeIsClosed(self.process.stderr);
            if (self.term != null and (closed or !self.groupRuns())) return true;
            var fds: [1]std.posix.pollfd = undefined;
            _ = self.poll(&fds, 5);
        }
        self.kill();
        return false;
    }

    /// Ends the program at once, with its group if it has one, and collects it.
    pub fn kill(self: *Program) void {
        self.send(.KILL);
        while (self.term == null) _ = self.collect(0);
    }

    /// Ends what still runs. After a stop signal it does not return: we end by that signal.
    pub fn deinit(self: *Program) void {
        for ([_]*?std.Io.File{ &self.process.stdin, &self.process.stdout, &self.process.stderr }) |pipe| {
            if (pipe.*) |file| file.close(self.io);
            pipe.* = null;
        }
        if (self.term == null) self.kill();
        if (self.own_group) {
            // What the program started got the signal too, and may still be saving its data.
            while (self.stopped_by != null and self.groupRuns()) {
                if (self.kill_at_ns) |at| {
                    if (self.now() >= at) break;
                }
                var fds: [1]std.posix.pollfd = undefined;
                _ = self.poll(&fds, 10);
            }
            if (self.kind == .work) self.killGroup();
        }
        if (self.has_terminal) giveTerminalTo(c.getpgrp());
        adoptOrphans(false);
        const unseen = self.signals.restore();
        if (self.endsBy() orelse firstStop(unseen)) |sig| endBy(sig);
        g_turn.unlock(self.io);
    }

    /// Ctrl-C in front of a terminal goes to the program as well, and may be no stop for it: a prompt
    /// for commands only drops the line.
    fn programDecides(self: *const Program) bool {
        return !self.own_group and (self.stopped_by == .INT or self.stopped_by == .QUIT);
    }

    /// The signal by which we end after the program.
    fn endsBy(self: *const Program) ?SIG {
        if (!self.programDecides()) return self.stopped_by;
        const term = self.term orelse return null;
        return if (term == .signal and term.signal == self.stopped_by.?) term.signal else null;
    }

    fn passOn(self: *Program, sig: SIG) void {
        // The terminal sends these two to our whole group, so the program has them already. Many
        // servers read a second Ctrl-C as "stop now".
        if (!self.own_group and (sig == .INT or sig == .QUIT)) return;
        self.send(sig);
    }

    fn send(self: *const Program, sig: SIG) void {
        if (self.own_group) _ = std.posix.system.kill(-self.pid, sig);
        // The kernel can give the number of a collected program to a new one.
        if (!self.own_group and self.term == null) _ = std.posix.system.kill(self.pid, sig);
    }

    /// Returns false when the program has nothing to report.
    fn collect(self: *Program, flags: u32) bool {
        var raw: c_int = 0;
        const rc = std.c.waitpid(self.pid, &raw, @intCast(flags));
        if (rc == 0) return false;
        const status: u32 = @bitCast(raw);
        if (rc < 0) {
            if (std.posix.errno(rc) == .INTR) return true;
            self.term = .{ .unknown = 0 };
        } else if (W.IFSTOPPED(status)) {
            self.onStopped(W.STOPSIG(status));
            return true;
        } else if (W.IFEXITED(status)) {
            self.term = .{ .exited = W.EXITSTATUS(status) };
        } else if (W.IFSIGNALED(status)) {
            self.term = .{ .signal = W.TERMSIG(status) };
        } else {
            self.term = .{ .unknown = status };
        }
        self.process.id = null;
        return true;
    }

    /// A program in its own group is behind the terminal: it stops when it wants to use it.
    fn onStopped(self: *Program, sig: SIG) void {
        const wants_terminal = sig == .TTIN or sig == .TTOU;
        if (self.kind == .user) {
            if (!self.own_group) return;
            // Ctrl-Z reached only the program, so the shell does not know about it yet.
            if (self.has_terminal) return self.pause();
            if (!wants_terminal) return;
            // `qpk run x &`: stop as the program did, so that the shell says so. After `fg` we are in
            // front, and the program gets the terminal. After `bg` it asks again, and stops again.
            const continued = !inFrontOfTerminal() and self.stopSelf(.TTIN);
            self.has_terminal = inFrontOfTerminal();
            if (self.has_terminal) giveTerminalTo(self.pid);
            if (self.has_terminal or continued) return self.send(.CONT);
        }
        if (!wants_terminal) return;
        self.asked_for_input = true;
        self.kill();
    }

    /// Ctrl-Z: the program stops with us, and goes on with us.
    fn pause(self: *Program) void {
        if (self.has_terminal) giveTerminalTo(c.getpgrp());
        if (self.own_group) self.send(.STOP);
        _ = self.stopSelf(.TSTP);
        if (self.has_terminal) {
            self.has_terminal = inFrontOfTerminal();
            if (self.has_terminal) giveTerminalTo(self.pid);
        }
        if (self.own_group) self.send(.CONT);
    }

    /// Returns when somebody continues us. Returns false when we did not stop: the kernel does not
    /// stop a group that has no shell to continue it.
    fn stopSelf(self: *Program, sig: SIG) bool {
        const since = awakeNs(self.io);
        _ = g_came.fetchAnd(~bit(.CONT), .acq_rel);
        var before: std.posix.Sigaction = undefined;
        setDefault(sig, &before);
        _ = std.c.pthread_kill(std.c.pthread_self(), sig);
        std.posix.sigaction(sig, &before, null);
        self.paused_ns += awakeNs(self.io) - since;
        return g_came.load(.acquire) & bit(.CONT) != 0;
    }

    fn groupRuns(self: *const Program) bool {
        // An ended process stays in the group until its parent collects it (`adoptOrphans`).
        while (std.c.waitpid(-self.pid, null, W.NOHANG) > 0) {}
        const rc = std.posix.system.kill(-self.pid, @fromBackingInt(0));
        return std.posix.errno(rc) != .SRCH;
    }

    /// Waits until the group is gone, so that nothing of a build can write into the tree that we
    /// scan next.
    fn killGroup(self: *const Program) void {
        for (0..50) |_| {
            _ = std.posix.system.kill(-self.pid, .KILL);
            if (!self.groupRuns()) return;
            const nap: std.c.timespec = .{ .sec = 0, .nsec = 5 * std.time.ns_per_ms };
            _ = std.c.nanosleep(&nap, null);
        }
    }
};

/// While a program runs, what it leaves behind becomes our child and not that of the first process of
/// the system. In many containers that one never collects an ended process, and the group of the
/// program would seem to run for ever. macOS always collects them.
///
/// A daemon that a build starts with `setsid` also becomes our child. We do not wait for it and never
/// collect it: it is not in the group, and it goes to the first process of the system when we end.
fn adoptOrphans(on: bool) void {
    if (builtin.os.tag != .linux) return;
    _ = std.os.linux.prctl(@backingInt(std.os.linux.PR.SET_CHILD_SUBREAPER), @intFromBool(on), 0, 0, 0);
}

/// Reads the rest of a pipe that does not block. Returns whether every process that held its other end
/// has closed it.
fn pipeIsClosed(pipe: ?std.Io.File) bool {
    const file = pipe orelse return true;
    var buf: [4096]u8 = undefined;
    while (true) {
        const n = std.c.read(file.handle, &buf, buf.len);
        if (n <= 0) return n == 0;
    }
}

fn awakeNs(io: std.Io) i96 {
    return std.Io.Timestamp.now(io, .awake).nanoseconds;
}

fn openTerminal() ?fd_t {
    const fd = std.c.open("/dev/tty", .{ .ACCMODE = .RDWR, .NOCTTY = true, .CLOEXEC = true });
    return if (fd < 0) null else fd;
}

fn inFrontOfTerminal() bool {
    const fd = openTerminal() orelse return false;
    defer _ = std.c.close(fd);
    return c.tcgetpgrp(fd) == c.getpgrp();
}

fn giveTerminalTo(group: pid_t) void {
    const fd = openTerminal() orelse return;
    defer _ = std.c.close(fd);
    // The kernel stops a group behind the terminal that calls tcsetpgrp, unless it ignores TTOU.
    var before: std.posix.Sigaction = undefined;
    std.posix.sigaction(.TTOU, &.{ .handler = .{ .handler = SIG.IGN }, .mask = std.posix.sigemptyset(), .flags = 0 }, &before);
    _ = c.tcsetpgrp(fd, group);
    std.posix.sigaction(.TTOU, &before, null);
}

/// Ends us by `sig`, so that our caller sees how we ended.
fn endBy(sig: SIG) noreturn {
    setDefault(sig, null);
    _ = std.c.pthread_kill(std.c.pthread_self(), sig);
    // The first process of a container does not end by a signal that it sends to itself.
    std.process.exit(@intCast(128 + @backingInt(sig)));
}

pub fn setNonBlocking(fd: fd_t) void {
    const flags = std.c.fcntl(fd, std.posix.F.GETFL, @as(c_int, 0));
    if (flags < 0) return;
    const OInt = @typeInfo(std.posix.O).@"struct".backing_integer.?;
    const o_nonblock: c_int = @intCast(@as(OInt, @bitCast(std.posix.O{ .NONBLOCK = true })));
    _ = std.c.fcntl(fd, std.posix.F.SETFL, flags | o_nonblock);
}
