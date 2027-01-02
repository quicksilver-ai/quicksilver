// SPDX-License-Identifier: Apache-2.0
//! The rule for weights that nobody has read yet (#2465): an operation on unread weights alone waits until someone needs its
//! result, as in MLX. "Needs" is an eval, a save, a host read, or an operation that runs now.
//!
//! `runApiCInt` asks `keep` for every exported call that makes arrays. A call that waits first runs for its checks and shapes
//! only, as `mx.compile` does it, so a wrong argument is refused at once. A view stays a view. Any other result becomes an
//! array that keeps the call, and the call is made when the array is needed. The calls that do not wait are all named here.

const std = @import("std");
const root = @import("quicksilver");
const m = @import("mlx.zig");
const compile_trace = @import("compile_trace.zig");
const h = m.compile_host;
const w = m.waiting_host;

const ext = root.ext;
const ArrayBox = m.ArrayBox;
const mlx_array = m.mlx_array;
const mlx_vector_array = m.mlx_vector_array;
const gpa = std.heap.c_allocator;

// ── Which calls wait ─────────────────────────────────────────────────────────

const Exception = struct { reason: []const u8, names: []const []const u8 };

/// The calls that never wait.
const runs_now = [_]Exception{
    .{
        .reason = "takes indices or positions as an array: an embedding lookup with one token number has no other large input, " ++
            "and everything after it would wait",
        .names = &.{
            "mlx_take",           "mlx_take_axis",            "mlx_gather",       "mlx_take_along_axis", "mlx_put_along_axis",
            "mlx_scatter",        "mlx_scatter_add",          "mlx_scatter_max",  "mlx_scatter_min",     "mlx_scatter_prod",
            "mlx_masked_scatter", "mlx_scatter_add_axis",     "mlx_gather_mm",    "mlx_gather_qmm",      "mlx_gather_qqmm",
            "mlx_slice_dynamic",  "mlx_slice_update_dynamic", "mlx_segmented_mm", "mlx_embed_take_tile", "mlx_fast_rope_dynamic",
        },
    },
    .{
        .reason = "takes the next random numbers of the thread at the call, when it gets no key",
        .names = &.{
            "mlx_random_bits",             "mlx_random_uniform",            "mlx_random_normal",
            "mlx_random_normal_broadcast", "mlx_random_randint",            "mlx_random_bernoulli",
            "mlx_random_truncated_normal", "mlx_random_gumbel",             "mlx_random_laplace",
            "mlx_random_categorical",      "mlx_random_categorical_shape",  "mlx_random_categorical_num_samples",
            "mlx_random_permutation",      "mlx_random_permutation_arange", "mlx_random_multivariate_normal",
        },
    },
    .{ .reason = "may write into its first array", .names = &.{"qsSliceUpdateDonate"} },
};

/// Waits on any pending array, also on random numbers and fills: a model is built and quantized before its weights load (#1059).
const waits_on_any_pending = [_][]const u8{"mlx_quantize"};

/// Waits on the CPU stream too. These two have no CPU path, and waited there before this rule.
const waits_on_cpu = [_][]const u8{ "mlx_astype", "mlx_quantize" };

const slice_updates = [_][]const u8{ "mlx_slice_update", "mlx_slice_update_add", "mlx_slice_update_max", "mlx_slice_update_min", "mlx_slice_update_prod" };

fn among(comptime names: []const []const u8, comptime name: []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

pub fn neverWaits(comptime name: []const u8) bool {
    for (runs_now) |e| if (among(e.names, name)) return true;
    return false;
}

comptime {
    @setEvalBranchQuota(100_000);
    for (runs_now) |e| for (e.names) |n| {
        if (!compile_trace.isRecorded(n, @TypeOf(compile_trace.declared(m, n)))) @compileError(n ++ " makes no arrays, so the rule never sees it");
    };
}

/// A fill with many elements beside a weight: a bank to be filled, or padding. Elsewhere it is the input of a warm-up.
fn takesFill(comptime name: []const u8, at: usize) bool {
    if (comptime among(&.{ "mlx_concatenate", "mlx_concatenate_axis" }, name)) return true;
    return at == 0 and comptime among(&slice_updates, name);
}

/// Calls that the rule let run because their shapes-only run tried to read, for tests.
pub var ran_early: std.atomic.Value(u64) = .init(0);

/// Keeps the call, if it has unread weights and nothing else. Null: the caller makes it now.
pub inline fn keep(comptime name: []const u8, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl))) ?c_int {
    if (comptime neverWaits(name)) return null;
    if (!somePending(args)) return null;
    return keepSlow(name, impl, args);
}

/// The cheap check, without a lock: the first array in memory with more than one element ends it.
inline fn somePending(args: anytype) bool {
    var pending = false;
    inline for (args) |arg| switch (@TypeOf(arg)) {
        mlx_array => if (!canBeUnread(arg, &pending)) return false,
        mlx_vector_array => for (h.vectorItems(arg)) |a| if (!canBeUnread(a, &pending)) return false,
        else => {},
    };
    return pending;
}

inline fn canBeUnread(a: mlx_array, pending: *bool) bool {
    const box = h.boxOf(a) orelse return true;
    if (box.mat_state.load(.acquire) == 0) return isSmall(box);
    pending.* = true;
    return true;
}

fn isSmall(box: *ArrayBox) bool {
    return box.storage == .empty or box.toLogical().meta().elemCount() <= 1;
}

fn keepSlow(comptime name: []const u8, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl))) ?c_int {
    @branchHint(.cold);
    if (m.currentSession() != null or compile_trace.active != null or compile_trace.shape_only != null) return null;
    if (compile_trace.Recorded(impl).onCpu(args) and !comptime among(&waits_on_cpu, name)) return null;
    if (!onlyUnread(name, args)) return null;
    inline for (args) |arg| if (@TypeOf(arg) == m.mlx_fast_metal_kernel and h.kernelWritesInputs(arg)) return null;

    var made: compile_trace.Outputs(impl) = .{};
    defer made.deinit();
    var mode: compile_trace.ShapeOnly = .{ .mode = .rule };
    compile_trace.shape_only = &mode;
    const rc = @call(.auto, impl, made.into(args));
    compile_trace.shape_only = null;
    if (mode.read_data) {
        _ = ran_early.fetchAdd(1, .monotonic);
        m.clearRecoveredError();
        return null;
    }
    if (rc != 0) return rc;

    const vector = h.vectorItems(made.vector);
    var all_ready = true;
    for ([_][]const mlx_array{ &made.arrays, vector }) |results| for (results) |r| {
        const box = h.boxOf(r) orelse return null;
        _ = m.toQsDType(box.logical_dtype) catch return null; // complex64 has no pending form
        all_ready = all_ready and isReady(box, args);
    };
    if (all_ready) return made.giveTo(args);
    return keepCall(name, impl, args, &made.arrays, vector) catch |err| m.failOpErr(name, err, &.{});
}

/// Conditions 1 and 2 of the rule, under the lock.
fn onlyUnread(comptime name: []const u8, args: anytype) bool {
    w.lock();
    defer w.unlock();
    var found = false;
    var at: usize = 0;
    inline for (args) |arg| {
        const items: []const mlx_array = switch (@TypeOf(arg)) {
            mlx_array => &.{arg},
            mlx_vector_array => h.vectorItems(arg),
            else => &.{},
        };
        for (items) |a| {
            defer at += 1;
            const box = h.boxOf(a) orelse continue;
            switch (w.pendingKind(box)) {
                .unread => found = true,
                .fill => if (comptime among(&waits_on_any_pending, name)) {
                    found = true;
                } else if (!isSmall(box) and !takesFill(name, at)) return false,
                .other => if (comptime among(&waits_on_any_pending, name)) {
                    found = true;
                } else if (!isSmall(box)) return false,
                .none => if (!isSmall(box)) return false,
            }
        }
    }
    return found;
}

/// A result of the shapes-only run that is right as it is: an input, a view of one, or an array made from constants.
fn isReady(box: *ArrayBox, args: anytype) bool {
    const from = w.rootOf(box);
    if (w.isConstant(from)) return true;
    inline for (args) |arg| switch (@TypeOf(arg)) {
        mlx_array => if (h.boxOf(arg)) |b| if (w.rootOf(b) == from) return true,
        mlx_vector_array => for (h.vectorItems(arg)) |a| if (h.boxOf(a)) |b| if (w.rootOf(b) == from) return true,
        else => {},
    };
    return false;
}

fn keepCall(comptime name: []const u8, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl)), arrays: []const mlx_array, vector: []const mlx_array) !c_int {
    const call = try WaitingCall.create(name, impl, args, arrays.len + vector.len);
    defer call.release();
    const made = call.outs;
    var n: usize = 0;
    errdefer for (made[0..n]) |a| h.boxOf(a).?.release();
    for ([_][]const mlx_array{ arrays, vector }) |results| for (results) |like| {
        made[n] = h.handleOf(try w.makeBox(h.boxOf(like).?, call, @intCast(n)));
        n += 1;
    };
    var next: usize = 0;
    inline for (args) |arg| switch (@TypeOf(arg)) {
        *mlx_array => {
            h.assign(arg, h.boxOf(made[next]).?);
            next += 1;
        },
        *mlx_vector_array => {
            const rc = h.setVector(arg, made[next..]);
            for (made[next..]) |a| h.boxOf(a).?.release();
            if (rc != 0) return rc;
        },
        else => {},
    };
    return 0;
}

// ── A call that waits ────────────────────────────────────────────────────────

/// A call that is made when one of its results is needed. Each result array holds one reference.
///
/// Threads: one lock covers all pending arrays, and no call is made while it is held. A thread claims a call only when the
/// waiting inputs of the call are done. All that it waits for after that is an input of what it has claimed, so no circle
/// can form.
pub const WaitingCall = struct {
    refs: std.atomic.Value(usize) = .init(1),
    /// Under the lock.
    state: enum { waiting, running, made } = .waiting,
    arena: std.heap.ArenaAllocator,
    name: []const u8,
    run: *const fn (*const anyopaque, []const mlx_array, []mlx_array) c_int,
    args: *const anyopaque = undefined,
    /// The arrays of the call, in the order of its parameters. Empty handles after it was made.
    in: []mlx_array = &.{},
    /// For each of them the array whose readers this call is counted in.
    counted: []?*ArrayBox = &.{},
    outs: []mlx_array = &.{},
    /// The results, until the arrays that wait take them.
    made: []?*ArrayBox = &.{},
    /// For each result that shares memory with an input someone else holds: the array it stays counted in.
    shares: []?*ArrayBox = &.{},
    /// The call may write into its first array if nobody else holds it.
    can_write: bool,
    kernel: m.mlx_fast_metal_kernel = .{},
    config: m.mlx_fast_metal_kernel_config = .{},
    next_dropped: ?*WaitingCall = null,

    fn create(comptime name: []const u8, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl)), n_results: usize) !*WaitingCall {
        const R = compile_trace.Recorded(impl);
        const self = try gpa.create(WaitingCall);
        self.* = .{ .arena = .init(gpa), .name = name, .run = R.run, .can_write = comptime std.mem.eql(u8, name, "mlx_slice_update") };
        errdefer self.release();
        const a = self.arena.allocator();
        var n: usize = 0;
        inline for (args) |arg| switch (@TypeOf(arg)) {
            mlx_array => n += 1,
            mlx_vector_array => n += h.vectorItems(arg).len,
            else => {},
        };
        // All of them before the first is set: `destroy` goes through them in pairs.
        const handles = try filled(a, mlx_array, n + n_results, .{ .ctx = null });
        const boxes = try filled(a, ?*ArrayBox, n + 2 * n_results, null);
        self.in = handles[0..n];
        self.outs = handles[n..];
        self.counted = boxes[0..n];
        self.made = boxes[n..][0..n_results];
        self.shares = boxes[n + n_results ..];
        var holder: Holder = .{ .call = self };
        self.args = try R.save(a, args, &holder);
        return self;
    }

    fn filled(a: std.mem.Allocator, comptime T: type, n: usize, value: T) ![]T {
        const out = try a.alloc(T, n);
        @memset(out, value);
        return out;
    }

    /// What `Recorded.save` takes.
    const Holder = struct {
        call: *WaitingCall,
        n: usize = 0,

        pub fn holdArray(self: *Holder, a: mlx_array) !void {
            defer self.n += 1;
            const box = h.boxOf(a) orelse return;
            if (box.storage == .empty) {
                self.call.in[self.n] = h.emptyArray();
                return;
            }
            box.retain();
            self.call.in[self.n] = a;
            self.call.counted[self.n] = w.countReader(box);
        }
        pub fn holdKernel(self: *Holder, k: m.mlx_fast_metal_kernel) !m.mlx_fast_metal_kernel {
            h.retainKernel(k);
            self.call.kernel = k;
            return k;
        }
        pub fn holdConfig(self: *Holder, c: m.mlx_fast_metal_kernel_config) !m.mlx_fast_metal_kernel_config {
            self.call.config = try h.copyConfig(c);
            return self.call.config;
        }
    };

    pub fn retain(self: *WaitingCall) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    threadlocal var dropped: ?*WaitingCall = null;
    threadlocal var is_dropping = false;

    /// A bank that is filled by many slice writes is a long chain of calls, so the last reference frees them in a loop.
    fn release(self: *WaitingCall) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        self.next_dropped = dropped;
        dropped = self;
        if (is_dropping) return;
        is_dropping = true;
        defer is_dropping = false;
        while (dropped) |call| {
            dropped = call.next_dropped;
            call.destroy();
        }
    }

    fn destroy(self: *WaitingCall) void {
        self.letGo();
        for (self.made, self.shares) |b, s| giveBack(b, s);
        _ = m.mlx_fast_metal_kernel_free(self.kernel);
        _ = m.mlx_fast_metal_kernel_config_free(self.config);
        self.arena.deinit();
        gpa.destroy(self);
    }

    fn giveBack(box: ?*ArrayBox, counted_in: ?*ArrayBox) void {
        if (counted_in) |r| w.uncount(r);
        if (box) |b| b.release();
    }

    /// Lets the inputs go. Never under the lock, because that can free other calls.
    fn letGo(self: *WaitingCall) void {
        for (self.in, self.counted) |*a, *c| {
            const box = h.boxOf(a.*);
            giveBack(if (box != null and box.?.storage != .empty) box else null, c.*);
            a.* = .{ .ctx = null };
            c.* = null;
        }
    }

    /// The result for the array that waits for it, with a reference. The call keeps its own until `dropSlot`.
    pub fn result(self: *WaitingCall, slot: u16) ext.Error!*ArrayBox {
        try self.makeInputs();
        w.lock();
        while (self.state == .running) w.wait();
        const mine = self.state == .waiting;
        if (mine) self.state = .running;
        w.unlock();
        if (mine) {
            const done = self.make();
            w.lock();
            self.state = if (done) |_| .made else |_| .waiting;
            w.wake();
            w.unlock();
            try done;
        }
        const b = self.made[slot].?;
        b.retain();
        return b;
    }

    /// The array that took result `slot` stays counted in this one.
    pub fn takeShare(self: *WaitingCall, slot: u16) ?*ArrayBox {
        defer self.shares[slot] = null;
        return self.shares[slot];
    }

    /// The array for result `slot` has it, or is gone.
    pub fn dropSlot(self: *WaitingCall, slot: u16) void {
        var b: ?*ArrayBox = null;
        var s: ?*ArrayBox = null;
        w.lock();
        if (self.state == .made) {
            std.mem.swap(?*ArrayBox, &b, &self.made[slot]);
            std.mem.swap(?*ArrayBox, &s, &self.shares[slot]);
        }
        w.unlock();
        giveBack(b, s);
        self.release();
    }

    /// Makes the waiting calls that this one reads from, deepest first, from a list and not by recursion.
    fn makeInputs(self: *WaitingCall) ext.Error!void {
        var order: std.ArrayListUnmanaged(*ArrayBox) = .empty;
        defer order.deinit(gpa);
        var n_done: usize = 0;
        defer for (order.items[n_done..]) |b| b.release();
        {
            w.lock();
            defer w.unlock();
            self.listInputs(&order) catch return ext.Error.OutOfMemory;
        }
        for (order.items) |b| {
            // Let go before the next call runs: it may write into this array if it is the only holder.
            defer b.release();
            n_done += 1;
            try w.materialize(b);
        }
    }

    fn listInputs(self: *WaitingCall, order: *std.ArrayListUnmanaged(*ArrayBox)) !void {
        const Level = struct { call: *WaitingCall, box: ?*ArrayBox, next: usize = 0 };
        var path: std.ArrayListUnmanaged(Level) = .empty;
        defer path.deinit(gpa);
        var seen: std.AutoHashMapUnmanaged(*WaitingCall, void) = .empty;
        defer seen.deinit(gpa);
        try path.append(gpa, .{ .call = self, .box = null });
        while (path.items.len > 0) {
            const top = &path.items[path.items.len - 1];
            if (top.call.state == .waiting and top.next < top.call.in.len) {
                const a = top.call.in[top.next];
                top.next += 1;
                const from = w.rootLocked(h.boxOf(a) orelse continue);
                const call = w.callOf(from) orelse continue;
                if ((try seen.getOrPut(gpa, call)).found_existing) continue;
                try path.append(gpa, .{ .call = call, .box = from });
                continue;
            }
            if (top.box) |b| {
                try order.append(gpa, b);
                b.retain();
            }
            _ = path.pop();
        }
    }

    fn make(self: *WaitingCall) ext.Error!void {
        try w.readFiles(self.in);
        // The handle of the first array is also that of the result, as in `bank = slice_update(bank, ...)`.
        const writes = self.can_write and w.isOnlyHolder(self.in[0]);
        @memset(self.outs, .{ .ctx = null });
        if (writes) {
            if (self.counted[0]) |r| w.uncount(r);
            self.counted[0] = null;
            self.outs[0] = self.in[0];
        }
        var rc = self.run(self.args, self.in, self.outs);
        if (writes) {
            if (rc == 0) self.in[0] = .{ .ctx = null } else {
                self.outs[0] = .{ .ctx = null };
                self.counted[0] = w.countReader(h.boxOf(self.in[0]).?);
            }
        }
        for (self.outs) |o| if (rc == 0 and h.boxOf(o) == null) {
            rc = m.failErrFmt("[{s}] The call that waited gave fewer results than its shapes said.", .{self.name});
        };
        if (rc != 0) {
            for (self.outs) |o| if (h.boxOf(o)) |b| b.release();
            return ext.Error.UnsupportedOperation;
        }
        for (self.outs, self.made, self.shares) |o, *b, *s| {
            b.* = h.boxOf(o).?;
            s.* = for (self.in) |a| {
                const in = h.boxOf(a) orelse continue;
                if (in.storage != .empty and w.rootOf(in) == w.rootOf(b.*.?)) break w.countReader(b.*.?);
            } else null;
        }
        self.letGo();
        // If only the result holds the memory now, nobody else can write into it.
        for (self.made, self.shares) |b, *s| if (s.*) |r| if (w.isOnlyPath(b.?)) {
            w.uncount(r);
            s.* = null;
        };
    }
};

/// The memory that the call behind this array takes while it waits, with its result arrays. 0 if none waits.
pub fn bytesForTest(a: mlx_array) usize {
    const call = w.callOf(w.rootOf(h.boxOf(a) orelse return 0)) orelse return 0;
    return @sizeOf(WaitingCall) + call.arena.queryCapacity() + call.made.len * w.BYTES_PER_RESULT;
}
