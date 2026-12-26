// SPDX-License-Identifier: Apache-2.0
//! Which operations of a compiled function share one kernel: the one owner of that decision for `mx.compile` (#1351).
//!
//! A port of three passes of MLX 0.33.0, in its order: `compile_dfs` (`mlx/compile/trace.cpp`), `compile_simplify`
//! (`simplify.cpp`) and `compile_fuse` (`fuse.cpp`). They work on the graph of the whole function, because whether two
//! operations fuse depends on every reader of their results. The unmodified MLX files are in
//! `packages/mlx_stock_metal/mlx/compile/`; the tests run them and this module on the same graphs.
//!
//! It knows nothing of buffers, kernels or `mlx_*` arrays: an array is an index. Recording a function, and MLX's check for
//! uncaptured inputs in `compile_dfs`, are the caller's. Not ported: `compile_recompute`, which MLX
//! runs only with `MLX_COMPILE_RECOMPUTE=1`, and `MLX_MAX_FUSE_DISTANCE`, which is 0 unless set.

const std = @import("std");

pub const ArrayId = u32;

/// `max_compile_depth` and `max_compile_arrays` of `fuse.cpp`.
pub const MAX_DEPTH = 11;
pub const MAX_ARRAYS = 24;
const MAX_FUSE_DISTANCE = 0;
/// `passes` of `compile_simplify` in `compile.cpp`. No graph is known where the second one still finds something.
const SIMPLIFY_PASSES = 3;

pub const Kind = enum {
    /// `is_unary`, `is_binary` or `is_ternary`: it can be in a kernel with others.
    elementwise,
    /// Can be in a kernel too, but its result is never written out.
    broadcast,
    /// `Copy` and `StopGradient`, which `compile_simplify` removes.
    noop,
    /// Has its own kernel.
    other,
};

/// MLX's primitives by class name. `kind` follows `is_unary`, `is_binary`, `is_ternary`, `is_broadcast` and `is_noop`.
pub const Primitive = enum {
    // zig fmt: off
    Abs, ArcCos, ArcCosh, ArcSin, ArcSinh, ArcTan, ArcTanh, AsType, Ceil, Cos, Conjugate, Cosh, Remainder, Erf, ErfInv, Exp,
    Floor, Log, Log1p, LogicalNot, Negative, Round, Sigmoid, Sign, SignBit, Sin, Sinh, Square, Sqrt, Tan, Tanh, Expm1, Real,
    Imag, BitwiseInvert,
    Add, ArcTan2, BitwiseBinary, Divide, Equal, FloorDivide, Greater, GreaterEqual, Less, LessEqual, LogicalAnd, LogicalOr,
    LogAddExp, Maximum, Minimum, Multiply, NotEqual, Power, Subtract,
    Select,
    Broadcast,
    Copy, StopGradient,
    AddMM, Arange, ArgPartition, ArgReduce, ArgSort, AsStrided, BlockMaskedMM, GatherMM, GroupedMM, SegmentedMM, BroadcastAxes,
    Concatenate, Contiguous, Convolution, CustomTransforms, Depends, DivMod, ExpandDims, FFT, Flatten, Full, Gather, GatherAxis,
    Hadamard, Load, LogSumExp, Matmul, NumberOfElements, Pad, Partition, QuantizedMatmul, QQMatmul, GatherQMM, GatherQQMM,
    RandomBits, Reshape, Reduce, Scan, Scatter, ScatterAxis, MaskedScatter, Slice, SliceUpdate, DynamicSlice, DynamicSliceUpdate,
    Softmax, SearchSorted, Sort, Split, Squeeze, Unflatten, View, Transpose, QRF, SVD, Inverse, Cholesky, Eig, Eigh, LUF,
    /// `mlx::core::fast`, custom kernels, and anything else with a kernel of its own.
    Custom,
    // zig fmt: on

    pub fn kind(self: Primitive) Kind {
        const p = @backingInt(self);
        if (p <= @backingInt(Primitive.Select)) return .elementwise;
        return switch (self) {
            .Broadcast => .broadcast,
            .Copy, .StopGradient => .noop,
            else => .other,
        };
    }

    /// Whether the primitive has `output_shapes`, without which MLX refuses a shapeless call.
    pub fn hasShapeRule(self: Primitive) bool {
        return switch (self) {
            .AsStrided, .BlockMaskedMM, .GroupedMM, .SegmentedMM, .CustomTransforms, .Depends, .FFT, .Load, .Pad => false,
            .RandomBits, .Scatter, .Slice, .Split, .View, .QRF, .SVD, .Inverse, .Cholesky, .LUF => false,
            else => true,
        };
    }

    /// Whether the primitive has `is_equivalent`, without which MLX never merges two calls.
    pub fn hasEquivalence(self: Primitive) bool {
        return switch (self) {
            .GroupedMM, .SegmentedMM, .CustomTransforms, .Depends, .Expm1, .Load, .Log1p, .QRF, .SVD, .Inverse, .Cholesky, .LUF => false,
            else => true,
        };
    }
};

/// One call of a primitive. `params` stands for its attributes: two calls with the same primitive and params are equal in
/// `Primitive::is_equivalent`. Null is never equal, as for the primitives without that method.
pub const Op = struct {
    primitive: Primitive,
    params: ?u64 = null,
    stream: u32 = 0,
    /// Name of the functor in MLX's kernels, if it is not the primitive's.
    name: ?[]const u8 = null,
};

pub const Array = struct {
    /// Index into `Graph.ops`; null for an input or a constant.
    op: ?u32 = null,
    /// The dtype's number and size in bytes, as the caller knows it.
    dtype: u8 = 0,
    itemsize: u8 = 4,
    shape: []const i32 = &.{},
    inputs: []ArrayId = &.{},
    /// All results of the operation in order, this one included. Empty for an operation with one result.
    outputs: []const ArrayId = &.{},
    /// The value of a 0-D constant that can be read now, widened. MLX merges equal ones.
    scalar: ?u64 = null,
    /// The array that the caller added, if this one stands for it: a copy of a broadcast, or a result of a kernel.
    origin: ArrayId,

    pub fn size(self: Array) u64 {
        var n: u64 = 1;
        for (self.shape) |d| n *= @intCast(d);
        return n;
    }
};

/// The graph of one function, as the caller recorded it. `arena` must outlive the graph and its plan.
pub const Graph = struct {
    arena: std.mem.Allocator,
    arrays: std.ArrayListUnmanaged(Array) = .empty,
    ops: std.ArrayListUnmanaged(Op) = .empty,
    /// The function's arguments and results.
    inputs: std.ArrayListUnmanaged(ArrayId) = .empty,
    outputs: std.ArrayListUnmanaged(ArrayId) = .empty,

    fn append(self: *Graph, a: Array) !ArrayId {
        const id: ArrayId = @intCast(self.arrays.items.len);
        var copy = a;
        copy.origin = id;
        try self.arrays.append(self.arena, copy);
        return id;
    }

    /// An argument, or a constant that is not a readable scalar.
    pub fn leaf(self: *Graph, dtype: u8, itemsize: u8, shape: []const i32) !ArrayId {
        return self.append(.{ .dtype = dtype, .itemsize = itemsize, .shape = try self.arena.dupe(i32, shape), .origin = 0 });
    }

    pub fn scalar(self: *Graph, dtype: u8, itemsize: u8, value: u64) !ArrayId {
        return self.append(.{ .dtype = dtype, .itemsize = itemsize, .scalar = value, .origin = 0 });
    }

    /// A copy that the passes can change. Both share the shapes.
    pub fn clone(self: *const Graph) !Graph {
        const a = self.arena;
        const g: Graph = .{ .arena = a, .arrays = try self.arrays.clone(a), .ops = try self.ops.clone(a), .inputs = try self.inputs.clone(a), .outputs = try self.outputs.clone(a) };
        for (g.arrays.items) |*x| {
            x.inputs = try a.dupe(ArrayId, x.inputs);
            x.outputs = try a.dupe(ArrayId, x.outputs);
        }
        return g;
    }

    pub const Result = struct { dtype: u8, itemsize: u8, shape: []const i32 };

    /// Adds an operation and returns its results.
    pub fn call(self: *Graph, op: Op, inputs: []const ArrayId, results: []const Result) ![]const ArrayId {
        const op_id: u32 = @intCast(self.ops.items.len);
        try self.ops.append(self.arena, op);
        const ids = try self.arena.alloc(ArrayId, results.len);
        for (ids, results) |*id, r| id.* = try self.append(.{
            .op = op_id,
            .dtype = r.dtype,
            .itemsize = r.itemsize,
            .shape = try self.arena.dupe(i32, r.shape),
            .inputs = try self.arena.dupe(ArrayId, inputs), // each result has its own list, as in MLX
            .outputs = if (results.len > 1) ids else &.{},
            .origin = 0,
        });
        return ids;
    }
};

/// Operations that become one kernel.
pub const Group = struct {
    /// In an order in which they can run.
    tape: []const ArrayId,
    inputs: []const ArrayId,
    /// Inputs whose value is written into the kernel, as indices into `inputs`.
    constants: []const u32,
    outputs: []const ArrayId,
};

pub const Step = union(enum) {
    /// An argument, a constant, or an operation with its own kernel. Of an operation with several results, the first one read.
    array: ArrayId,
    group: Group,
};

pub const Plan = struct {
    /// In MLX's order.
    steps: []const Step,
    /// What the function returns, after the passes. A result can have become another array.
    outputs: []const ArrayId,
    /// All arrays, those that the passes added included. Inputs are those after the passes.
    arrays: []const Array,
};

pub const Error = error{ OutOfMemory, DifferentOutputShapes };

/// Runs the passes. The graph is used up.
pub fn plan(g: *Graph) Error!Plan {
    var p: Passes = .{ .a = g.arena, .g = g };
    try p.dfs();
    try p.simplify();
    try p.fuse();
    return .{ .steps = p.steps.items, .outputs = g.outputs.items, .arrays = g.arrays.items };
}

/// Something that runs: what it reads and what it makes, as numbers below `n_values`.
pub const Node = struct { inputs: []const u32, outputs: []const u32 };

/// The order in which MLX runs the nodes that `outputs` need, as indices: `eval_impl` (`mlx/transforms.cpp`) walks from the
/// results back in breadth, at most 20 wide, and runs that backwards. So what waits for nothing runs before what follows a
/// long operation, where the order of the calls would put it after.
pub fn runOrder(a: std.mem.Allocator, nodes: []const Node, outputs: []const u32, n_values: usize) error{OutOfMemory}![]u32 {
    const MAX_WIDTH = 20;
    const NONE = std.math.maxInt(u32);
    const maker = try a.alloc(u32, n_values);
    @memset(maker, NONE);
    for (nodes, 0..) |n, i| for (n.outputs) |o| if (o < n_values) {
        maker[o] = @intCast(i);
    };
    const Reader = struct {
        fn madeBy(m: []const u32, value: u32) ?u32 {
            return if (value < m.len and m[value] != NONE) m[value] else null;
        }
    };
    // The results of all nodes that are needed, then how often each is read.
    const reads = try a.alloc(u32, nodes.len);
    @memset(reads, 0);
    var todo: std.ArrayListUnmanaged([]const u32) = .empty;
    try todo.append(a, outputs);
    while (todo.pop()) |values| for (values) |v| {
        const n = Reader.madeBy(maker, v) orelse continue;
        if (reads[n] == 0) try todo.append(a, nodes[n].inputs);
        reads[n] += 1;
    };

    const At = struct { node: u32, input: usize };
    var tape: std.ArrayListUnmanaged(u32) = .empty;
    try tape.append(a, NONE); // reads `outputs`
    var left: std.ArrayListUnmanaged(At) = .empty;
    var i: usize = 0;
    while (i < tape.items.len or left.items.len > 0) {
        var at: At = undefined;
        if (i < tape.items.len) {
            at = .{ .node = tape.items[i], .input = 0 };
            i += 1;
        } else at = left.pop().?;
        const values = if (at.node == NONE) outputs else nodes[at.node].inputs;
        while (at.input < values.len) : (at.input += 1) {
            const n = Reader.madeBy(maker, values[at.input]) orelse continue;
            if (tape.items.len - i >= MAX_WIDTH) {
                try left.append(a, at);
                break;
            }
            reads[n] -= 1;
            if (reads[n] == 0) try tape.append(a, n);
        }
    }
    const order = tape.items[1..];
    std.mem.reverse(u32, order);
    return order;
}

/// Moves each node of `order` whose result is small in front of the first large node after those that it waits for. MLX
/// orders a compiled function with everything around it, so there a lookup runs beside the large operation before it; alone,
/// the order above puts it behind, and what needs it waits twice. `may_move` leaves out the nodes that are not to move.
pub fn smallNodesFirst(order: []u32, nodes: []const Node, large: []const bool, may_move: []const bool) void {
    for (order, 0..) |n, i| {
        if (large[n] or !may_move[n]) continue;
        var to = i;
        var j = i;
        while (j > 0) {
            j -= 1;
            const before = order[j];
            const waits = for (nodes[before].outputs) |o| {
                if (std.mem.indexOfScalar(u32, nodes[n].inputs, o) != null) break true;
            } else false;
            if (waits) break;
            if (large[before]) to = j;
        }
        std.mem.copyBackwards(u32, order[to + 1 .. i + 1], order[to..i]);
        order[to] = n;
    }
}

/// `array` reads the result that this one is; its input number `idx`.
const Parent = struct { array: ArrayId, idx: u32 };
const Parents = std.ArrayListUnmanaged(Parent);

/// A set of arrays that is empty again after `clear`.
const Marks = struct {
    at: std.ArrayListUnmanaged(u32) = .empty,
    now: u32 = 1,

    fn clear(self: *Marks) void {
        self.now += 1;
    }
    fn has(self: *const Marks, id: ArrayId) bool {
        return id < self.at.items.len and self.at.items[id] == self.now;
    }
    /// True if it was not in the set.
    fn add(self: *Marks, a: std.mem.Allocator, id: ArrayId) !bool {
        if (id >= self.at.items.len) try self.at.appendNTimes(a, 0, id + 1 - self.at.items.len);
        if (self.at.items[id] == self.now) return false;
        self.at.items[id] = self.now;
        return true;
    }
};

const Passes = struct {
    a: std.mem.Allocator,
    g: *Graph,
    tape: std.ArrayListUnmanaged(ArrayId) = .empty,
    /// `ParentsMap`. Null: the array has no entry, which is not the same as an empty one.
    parents: std.ArrayListUnmanaged(?Parents) = .empty,
    is_input: Marks = .{},

    // Of `fuse`.
    members: std.ArrayListUnmanaged(std.ArrayListUnmanaged(ArrayId)) = .empty,
    group_of: std.ArrayListUnmanaged(i32) = .empty,
    /// The key of an entry is an output before the pass, its value the array that takes its place.
    output_map: std.AutoHashMapUnmanaged(ArrayId, ArrayId) = .empty,
    /// Of an array that a group writes: the group's step.
    made_by: std.AutoHashMapUnmanaged(ArrayId, Group) = .empty,
    steps: std.ArrayListUnmanaged(Step) = .empty,

    fn array(self: *Passes, id: ArrayId) *Array {
        return &self.g.arrays.items[id];
    }

    fn kindOf(self: *Passes, id: ArrayId) ?Kind {
        return self.g.ops.items[self.array(id).op orelse return null].primitive.kind();
    }

    fn stream(self: *Passes, id: ArrayId) u32 {
        return self.g.ops.items[self.array(id).op.?].stream;
    }

    fn parentsOf(self: *Passes, id: ArrayId) ?*Parents {
        if (id >= self.parents.items.len) return null;
        return if (self.parents.items[id]) |*p| p else null;
    }

    fn parentsMut(self: *Passes, id: ArrayId) !*Parents {
        if (id >= self.parents.items.len) try self.parents.appendNTimes(self.a, null, id + 1 - self.parents.items.len);
        if (self.parents.items[id] == null) self.parents.items[id] = .empty;
        return &self.parents.items[id].?;
    }

    fn addArray(self: *Passes, a: Array) !ArrayId {
        const id: ArrayId = @intCast(self.g.arrays.items.len);
        try self.g.arrays.append(self.a, a);
        return id;
    }

    /// All results of the operation of `id`, or `id` alone.
    fn outputsOf(self: *Passes, id: ArrayId, one: *[1]ArrayId) []const ArrayId {
        const all = self.array(id).outputs;
        if (all.len > 0) return all;
        one.* = .{id};
        return one;
    }

    // ── compile_dfs ──────────────────────────────────────────────────────────

    /// Builds the tape and the readers of each array. MLX then copies the arrays, which nothing here can notice.
    fn dfs(self: *Passes) !void {
        for (self.g.inputs.items) |id| _ = try self.is_input.add(self.a, id);
        const Frame = struct { id: ArrayId, next: u32 = 0 };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        var seen: Marks = .{};
        for (self.g.outputs.items) |out| {
            if (seen.has(out)) continue;
            try stack.append(self.a, .{ .id = out });
            while (stack.items.len > 0) {
                const f = &stack.items[stack.items.len - 1];
                const arr = self.array(f.id).*;
                if (f.next < arr.inputs.len) {
                    const in = arr.inputs[f.next];
                    const ps = try self.parentsMut(in);
                    try ps.append(self.a, .{ .array = f.id, .idx = f.next });
                    for (arr.outputs) |s| if (s != f.id) try ps.append(self.a, .{ .array = s, .idx = f.next });
                    f.next += 1;
                    if (!self.is_input.has(f.id) and !seen.has(in)) try stack.append(self.a, .{ .id = in });
                    continue;
                }
                const id = f.id;
                _ = stack.pop();
                _ = try seen.add(self.a, id);
                for (arr.outputs) |s| _ = try seen.add(self.a, s);
                try self.tape.append(self.a, id);
            }
        }
    }

    // ── compile_simplify ─────────────────────────────────────────────────────

    fn mergeOne(self: *Passes, dst: ArrayId, src: ArrayId) !void {
        const from = (self.parentsOf(src) orelse return).items;
        // `dst`'s list can move `src`'s when the table grows, but not its items.
        const pairs = try self.parentsMut(dst);
        for (from) |p| {
            self.array(p.array).inputs[p.idx] = dst;
            try pairs.append(self.a, p);
        }
        removeParent(pairs, src);
        self.parents.items[src] = null;
    }

    fn removeParent(pairs: *Parents, id: ArrayId) void {
        var n: usize = 0;
        for (pairs.items) |p| if (p.array != id) {
            pairs.items[n] = p;
            n += 1;
        };
        pairs.items.len = n;
    }

    fn merge(self: *Passes, dst: ArrayId, src: ArrayId) !void {
        var one_src: [1]ArrayId = undefined;
        var one_dst: [1]ArrayId = undefined;
        const sources = self.outputsOf(src, &one_src);
        const dests = self.outputsOf(dst, &one_dst);
        for (sources, 0..) |s, i| try self.mergeOne(dests[i], s);
    }

    /// Two operations that give the same result: the same primitive, attributes and inputs.
    fn equivalent(self: *Passes, a: ArrayId, b: ArrayId) bool {
        const oa = self.array(a).op orelse return false;
        const ob = self.array(b).op orelse return false;
        if (oa == ob) return false;
        const pa = self.g.ops.items[oa];
        const pb = self.g.ops.items[ob];
        if (pa.primitive != pb.primitive) return false;
        if (!std.mem.eql(ArrayId, self.array(a).inputs, self.array(b).inputs)) return false;
        return pa.params != null and pb.params != null and pa.params.? == pb.params.?;
    }

    fn simplify(self: *Passes) !void {
        const outputs = self.g.outputs.items;
        var is_output: Marks = .{};
        for (outputs) |o| _ = try is_output.add(self.a, o);

        // Merge equal scalars, except outputs.
        const Scalar = struct { value: u64, dtype: u8 };
        var scalars: std.AutoHashMapUnmanaged(Scalar, ArrayId) = .empty;
        for (self.tape.items) |id| if (self.array(id).scalar) |v| {
            const e = try scalars.getOrPut(self.a, .{ .value = v, .dtype = self.array(id).dtype });
            if (!e.found_existing) e.value_ptr.* = id;
        };
        var n: usize = 0;
        for (self.tape.items) |id| {
            if (self.array(id).scalar) |v| if (!is_output.has(id)) {
                const first = scalars.get(.{ .value = v, .dtype = self.array(id).dtype }).?;
                if (first != id) {
                    try self.merge(first, id);
                    continue;
                }
            };
            self.tape.items[n] = id;
            n += 1;
        }
        self.tape.items.len = n;

        // Remove no-ops.
        n = 0;
        for (self.tape.items) |id| {
            if (self.kindOf(id) != .noop) {
                self.tape.items[n] = id;
                n += 1;
                continue;
            }
            const in = self.array(id).inputs[0];
            try self.mergeOne(in, id);
            // MLX replaces an output by its first key, so an earlier no-op's own input is final here.
            for (outputs) |*o| if (o.* == id) {
                o.* = in;
            };
        }
        self.tape.items.len = n;

        const order = try self.a.alloc(u32, self.g.arrays.items.len);
        @memset(order, 0);
        for (self.tape.items, 0..) |id, i| order[id] = @intCast(i);
        is_output.clear();
        for (outputs) |o| _ = try is_output.add(self.a, o);

        // Merge readers of the same array that do the same, and drop what nobody reads.
        for (0..SIMPLIFY_PASSES) |_| {
            n = 0;
            for (self.tape.items) |id| {
                var discard = try self.mergeReaders(id, order, &is_output);
                for (self.array(id).outputs) |s| if (s != id) {
                    discard = try self.mergeReaders(s, order, &is_output) and discard;
                };
                if (discard) continue;
                self.tape.items[n] = id;
                n += 1;
            }
            self.tape.items.len = n;
        }
    }

    /// Returns whether nobody needs `id`.
    fn mergeReaders(self: *Passes, id: ArrayId, order: []const u32, is_output: *const Marks) !bool {
        if (self.parentsOf(id) == null) return !is_output.has(id);
        // MLX compares all pairs up to 100 readers, and above that only those with the same primitive and inputs, which are
        // the only ones that can be equal.
        const count = self.parentsOf(id).?.items.len;
        const gone = try self.a.alloc(bool, count);
        @memset(gone, false);
        for (0..count) |i| {
            if (gone[i]) continue;
            for (i + 1..count) |j| {
                if (gone[j]) continue;
                const items = self.parentsOf(id).?.items;
                var dst = i;
                var src = j;
                if (order[items[src].array] < order[items[dst].array]) std.mem.swap(usize, &src, &dst);
                const s = items[src].array;
                const d = items[dst].array;
                if (s != d and self.equivalent(s, d) and !is_output.has(s)) {
                    try self.merge(d, s);
                    gone[src] = true;
                }
                if (gone[i]) break;
            }
        }
        const ps = self.parentsOf(id).?;
        var n: usize = 0;
        for (ps.items, 0..) |p, i| {
            if (i < count and gone[i]) continue;
            ps.items[n] = p;
            n += 1;
        }
        ps.items.len = n;
        return false;
    }

    // ── compile_fuse ─────────────────────────────────────────────────────────

    fn find(self: *const Passes, id: ArrayId) i32 {
        return if (id < self.group_of.items.len) self.group_of.items[id] else -1;
    }

    fn setGroup(self: *Passes, id: ArrayId, group: i32) !void {
        if (id >= self.group_of.items.len) try self.group_of.appendNTimes(self.a, -1, id + 1 - self.group_of.items.len);
        self.group_of.items[id] = group;
    }

    fn list(self: *Passes, group: i32) *std.ArrayListUnmanaged(ArrayId) {
        return &self.members.items[@intCast(group)];
    }

    fn addTo(self: *Passes, group: i32, id: ArrayId) !void {
        try self.setGroup(id, group);
        try self.list(group).append(self.a, id);
    }

    fn mergeGroups(self: *Passes, dst: i32, src: i32) !void {
        for (self.list(src).items) |id| try self.addTo(dst, id);
        self.list(src).clearRetainingCapacity();
    }

    /// Undoes `mergeGroups`; `n` is the size of `dst` before it.
    fn unmergeGroups(self: *Passes, dst: i32, src: i32, n: usize) !void {
        for (self.list(dst).items[n..]) |id| try self.addTo(src, id);
        self.list(dst).items.len = n;
    }

    fn readOutside(self: *Passes, id: ArrayId) bool {
        if (self.output_map.contains(id)) return true;
        const group = self.find(id);
        const ps = self.parentsOf(id) orelse return false;
        for (ps.items) |p| if (self.find(p.array) != group) return true;
        return false;
    }

    fn hasOutputs(self: *Passes, group: i32) bool {
        for (self.list(group).items) |id| if (self.readOutside(id)) return true;
        return false;
    }

    fn sameShape(self: *Passes, a: ArrayId, b: ArrayId) bool {
        return std.mem.eql(i32, self.array(a).shape, self.array(b).shape);
    }

    /// Whether the group can be one kernel.
    fn fits(self: *Passes, group: i32) !bool {
        var n_outputs: usize = 0;
        var first: ArrayId = undefined;
        for (self.list(group).items) |id| {
            if (!self.readOutside(id)) continue;
            if (self.kindOf(id) == .broadcast and !self.output_map.contains(id)) return false;
            if (n_outputs == 0) first = id else if (!self.sameShape(id, first)) return false;
            n_outputs += 1;
        }
        var d: Depth = .{ .p = self, .group = group };
        var depth: u32 = 0;
        for (self.list(group).items) |id| depth = @max(depth, try d.of(id));
        return depth <= MAX_DEPTH and d.inputs.count() + n_outputs <= MAX_ARRAYS;
    }

    /// Longest chain in a group, and the arrays that the group reads. No group is deeper than two that fit.
    const Depth = struct {
        p: *Passes,
        group: i32,
        inputs: std.AutoHashMapUnmanaged(ArrayId, void) = .empty,
        known: std.AutoHashMapUnmanaged(ArrayId, u32) = .empty,

        fn of(self: *Depth, id: ArrayId) error{OutOfMemory}!u32 {
            if (self.p.find(id) != self.group) {
                try self.inputs.put(self.p.a, id, {});
                return 0;
            }
            if (self.known.get(id)) |d| return d;
            var depth: u32 = 0;
            for (self.p.array(id).inputs) |in| depth = @max(depth, try self.of(in));
            try self.known.put(self.p.a, id, depth + 1);
            return depth + 1;
        }
    };

    /// Gives the group its own copy of broadcast `b`. Returns whether it keeps the copy.
    fn splitBroadcast(self: *Passes, b: ArrayId, group: i32) !bool {
        // `split_one`: the readers in the group read the copy.
        var copy = self.array(b).*;
        copy.inputs = try self.a.dupe(ArrayId, copy.inputs);
        const c = try self.addArray(copy);
        _ = try self.parentsMut(c); // before the pointers below: it can move the table
        const ours = self.parentsOf(b).?;
        const theirs = self.parentsOf(c).?;
        var n: usize = 0;
        for (ours.items) |p| {
            if (self.find(p.array) == group) {
                self.array(p.array).inputs[p.idx] = c;
                try theirs.append(self.a, p);
            } else {
                ours.items[n] = p;
                n += 1;
            }
        }
        ours.items.len = n;
        for (copy.inputs, 0..) |in, i| try (try self.parentsMut(in)).append(self.a, .{ .array = c, .idx = @intCast(i) });
        try self.addTo(group, c);
        if (try self.fits(group)) return true;

        self.list(group).items.len -= 1;
        self.group_of.items[c] = -1;
        for (copy.inputs) |in| removeParent(self.parentsOf(in).?, c);
        try self.mergeOne(b, c);
        return false;
    }

    /// Merges a group into the one that reads it, if all its readers are there. Returns whether anything changed.
    fn mergeVertical(self: *Passes) !bool {
        var changed = false;
        var readers: std.ArrayListUnmanaged(i32) = .empty;
        var i = self.tape.items.len;
        while (i > 0) { // readers first
            i -= 1;
            const id = self.tape.items[i];
            const src = self.find(id);
            if (src < 0) continue;
            readers.clearRetainingCapacity();
            var all_fusable = true;
            for (self.list(src).items) |m| {
                const ps = self.parentsOf(m) orelse continue;
                for (ps.items) |p| {
                    const dst = self.find(p.array);
                    if (dst < 0) {
                        all_fusable = false;
                    } else if (dst != src and std.mem.indexOfScalar(i32, readers.items, dst) == null) {
                        try readers.append(self.a, dst);
                    }
                }
            }
            // A broadcast that is read in several places: each group gets its own copy.
            if (self.kindOf(id) == .broadcast and self.list(src).items.len == 1 and
                (readers.items.len > 1 or (readers.items.len == 1 and !all_fusable)))
            {
                for (readers.items) |dst| changed = try self.splitBroadcast(id, dst) or changed;
                continue;
            }
            if (!all_fusable or readers.items.len != 1) continue;
            const dst = readers.items[0];
            if (self.stream(id) != self.stream(self.list(dst).items[0])) continue;
            const n = self.list(dst).items.len;
            try self.mergeGroups(dst, src);
            if (try self.fits(dst)) changed = true else try self.unmergeGroups(dst, src, n);
        }
        return changed;
    }

    /// Whether a path through other arrays connects the groups, so that they cannot be one kernel.
    /// A path that enters a third group can leave it from any member. At `MAX_FUSE_DISTANCE` 0 such groups differ in level
    /// and are not tried, so no test can show that step.
    fn connected(self: *Passes, g1: i32, g2: i32) !bool {
        var stack: std.ArrayListUnmanaged(ArrayId) = .empty;
        for ([_]i32{ g1, g2 }) |group| for (self.list(group).items) |id| {
            const ps = self.parentsOf(id) orelse continue;
            for (ps.items) |p| {
                const r = self.find(p.array);
                if (r != g1 and r != g2) try stack.append(self.a, p.array);
            }
        };
        var visited: Marks = .{};
        var visited_groups: Marks = .{};
        while (stack.pop()) |id| {
            const group = self.find(id);
            if (group == g1 or group == g2) return true;
            if (!try visited.add(self.a, id)) continue;
            if (group >= 0 and try visited_groups.add(self.a, @intCast(group))) try stack.appendSlice(self.a, self.list(group).items);
            if (self.parentsOf(id)) |ps| for (ps.items) |p| try stack.append(self.a, p.array);
        }
        return false;
    }

    /// Longest path from an array to one that nobody reads.
    const Levels = struct {
        p: *Passes,
        known: std.AutoHashMapUnmanaged(ArrayId, u32) = .empty,

        fn of(self: *Levels, start: ArrayId) !u32 {
            const Frame = struct { id: ArrayId, next: u32 = 0, level: u32 = 0 };
            if (self.known.get(start)) |l| return l;
            var stack: std.ArrayListUnmanaged(Frame) = .empty;
            try stack.append(self.p.a, .{ .id = start });
            while (true) {
                const f = &stack.items[stack.items.len - 1];
                const ps: []const Parent = if (self.p.parentsOf(f.id)) |l| l.items else &.{};
                if (f.next < ps.len) {
                    const parent = ps[f.next].array;
                    if (self.known.get(parent)) |l| {
                        f.level = @max(f.level, l + 1);
                        f.next += 1;
                    } else try stack.append(self.p.a, .{ .id = parent });
                    continue;
                }
                const level = f.level;
                try self.known.put(self.p.a, f.id, level);
                _ = stack.pop();
                if (stack.items.len == 0) return level;
            }
        }

        fn ofGroup(self: *Levels, group: i32) !u32 {
            var l: u32 = 0;
            for (self.p.list(group).items) |id| if (self.p.readOutside(id)) {
                l = @max(l, try self.of(id));
            };
            return l;
        }

        fn distance(self: *Levels, g1: i32, g2: i32) !u32 {
            const a = try self.ofGroup(g1);
            const b = try self.ofGroup(g2);
            return @max(a, b) - @min(a, b);
        }
    };

    /// Merges groups that read the same arrays, if nothing connects them and they run at the same time. Returns whether
    /// anything changed.
    fn mergeHorizontal(self: *Passes) !bool {
        const Candidate = struct {
            pair: [2]i32,
            score: u64,
            distance: u32 = 0,
            a: ArrayId = 0,
            b: ArrayId = 0,

            fn byPair(_: void, x: @This(), y: @This()) bool {
                return if (x.pair[0] != y.pair[0]) x.pair[0] < y.pair[0] else x.pair[1] < y.pair[1];
            }
            fn better(x: @This(), y: @This()) bool {
                return if (x.score != y.score) x.score > y.score else x.distance < y.distance;
            }
        };
        // The bytes that each pair of groups both read.
        var scores: std.AutoHashMapUnmanaged([2]i32, u64) = .empty;
        var readers: std.ArrayListUnmanaged(i32) = .empty;
        for (self.tape.items) |id| {
            const size = self.array(id).size();
            if (size == 1) continue;
            const ps = self.parentsOf(id) orelse continue;
            readers.clearRetainingCapacity();
            for (ps.items) |p| {
                const group = self.find(p.array);
                if (group >= 0 and group != self.find(id) and std.mem.indexOfScalar(i32, readers.items, group) == null) {
                    try readers.append(self.a, group);
                }
            }
            for (readers.items, 0..) |r1, i| for (readers.items[i + 1 ..]) |r2| {
                const e = try scores.getOrPutValue(self.a, .{ @min(r1, r2), @max(r1, r2) }, 0);
                e.value_ptr.* += size * self.array(id).itemsize;
            };
        }
        var levels: Levels = .{ .p = self };
        const candidates = try self.a.alloc(Candidate, scores.count());
        var it = scores.iterator();
        for (candidates) |*c| {
            const e = it.next().?;
            c.* = .{ .pair = e.key_ptr.*, .score = e.value_ptr.* };
        }
        std.mem.sort(Candidate, candidates, {}, Candidate.byPair);
        for (candidates) |*c| {
            c.distance = try levels.distance(c.pair[0], c.pair[1]);
            c.a = self.list(c.pair[0]).items[0];
            c.b = self.list(c.pair[1]).items[0];
        }
        cxxSort(Candidate, candidates, Candidate.better);

        var changed = false;
        for (candidates) |c| {
            const g1 = self.find(c.a);
            const g2 = self.find(c.b);
            if (g1 == g2 or self.stream(c.a) != self.stream(c.b)) continue;
            if (try levels.distance(g1, g2) > MAX_FUSE_DISTANCE) continue;
            if (!self.hasOutputs(g1) or !self.hasOutputs(g2) or try self.connected(g1, g2)) continue;
            const n = self.list(g1).items.len;
            try self.mergeGroups(g1, g2);
            if (try self.fits(g1)) changed = true else try self.unmergeGroups(g1, g2, n);
        }
        return changed;
    }

    fn fuse(self: *Passes) !void {
        for (self.g.outputs.items) |o| _ = try self.output_map.getOrPutValue(self.a, o, o);
        const position = try self.a.alloc(u32, self.g.arrays.items.len);
        for (self.tape.items, 0..) |id, i| {
            position[id] = @intCast(i);
            const k = self.kindOf(id) orelse continue;
            if ((k == .elementwise or k == .broadcast) and !self.is_input.has(id)) {
                try self.members.append(self.a, .empty);
                try self.addTo(@intCast(self.members.items.len - 1), id);
            }
        }
        while (try self.mergeVertical() or try self.mergeHorizontal()) {}

        for (0..self.members.items.len) |i| try self.makeKernel(@intCast(i), position);

        // The new tape, in the order in which it runs.
        const Frame = struct { id: ArrayId, next: u32 = 0 };
        var stack: std.ArrayListUnmanaged(Frame) = .empty;
        var seen: Marks = .{};
        for (self.g.outputs.items) |*out| {
            out.* = self.output_map.get(out.*).?;
            if (seen.has(out.*)) continue;
            try stack.append(self.a, .{ .id = out.* });
            while (stack.items.len > 0) {
                const f = &stack.items[stack.items.len - 1];
                const arr = self.array(f.id).*;
                if (!self.is_input.has(f.id) and f.next < arr.inputs.len) {
                    const in = arr.inputs[f.next];
                    f.next += 1;
                    if (!seen.has(in)) try stack.append(self.a, .{ .id = in });
                    continue;
                }
                const id = f.id;
                _ = stack.pop();
                _ = try seen.add(self.a, id);
                for (arr.outputs) |s| _ = try seen.add(self.a, s);
                try self.steps.append(self.a, if (self.made_by.get(id)) |group| .{ .group = group } else .{ .array = id });
            }
        }
    }

    /// Collects what a group runs and reads, in the order of the kernel's text.
    const Tape = struct {
        p: *Passes,
        group: i32,
        tape: std.ArrayListUnmanaged(ArrayId) = .empty,
        inputs: std.ArrayListUnmanaged(ArrayId) = .empty,

        fn visit(self: *Tape, id: ArrayId) error{OutOfMemory}!void {
            if (self.p.find(id) != self.group) {
                if (std.mem.indexOfScalar(ArrayId, self.inputs.items, id) == null) try self.inputs.append(self.p.a, id);
                return;
            }
            if (std.mem.indexOfScalar(ArrayId, self.tape.items, id) != null) return;
            for (self.p.array(id).inputs) |in| try self.visit(in);
            try self.tape.append(self.p.a, id);
        }
    };

    /// `fuse_group`: one operation takes the place of a group of more than one array.
    fn makeKernel(self: *Passes, group: i32, position: []const u32) !void {
        const all = self.list(group).items;
        if (all.len <= 1) return;
        var roots: std.ArrayListUnmanaged(ArrayId) = .empty;
        for (all) |id| {
            const read_here = if (self.parentsOf(id)) |ps| for (ps.items) |p| {
                if (self.find(p.array) == group) break true;
            } else false else false;
            if (!read_here) try roots.append(self.a, id);
        }
        std.mem.sort(ArrayId, roots.items, position, struct {
            fn less(pos: []const u32, x: ArrayId, y: ArrayId) bool {
                return pos[x] < pos[y];
            }
        }.less);
        var t: Tape = .{ .p = self, .group = group };
        for (roots.items) |r| try t.visit(r);

        var outputs: std.ArrayListUnmanaged(ArrayId) = .empty;
        for (t.tape.items) |id| if (self.readOutside(id)) try outputs.append(self.a, id);
        if (outputs.items.len == 0) return;
        for (outputs.items) |o| if (!self.sameShape(o, outputs.items[outputs.items.len - 1])) return error.DifferentOutputShapes;

        const inputs = t.inputs.items;
        var constants: std.ArrayListUnmanaged(u32) = .empty;
        for (inputs, 0..) |in, i| {
            if (self.array(in).size() == 1 and self.array(in).op == null and !self.is_input.has(in)) try constants.append(self.a, @intCast(i));
        }
        for (t.tape.items) |id| {
            if (std.mem.indexOfScalar(ArrayId, outputs.items, id) != null) {
                if (self.parentsOf(id)) |ps| self.removeReadersIn(ps, group);
            } else if (id < self.parents.items.len) {
                self.parents.items[id] = null;
            }
        }

        const op: u32 = @intCast(self.g.ops.items.len);
        try self.g.ops.append(self.a, .{ .primitive = .Custom, .stream = self.stream(outputs.items[outputs.items.len - 1]) });
        const made = try self.a.alloc(ArrayId, outputs.items.len);
        for (made, outputs.items) |*m, o| {
            var a = self.array(o).*;
            a.op = op;
            a.inputs = try self.a.dupe(ArrayId, inputs);
            a.outputs = if (made.len > 1) made else &.{};
            m.* = try self.addArray(a);
        }
        const kernel: Group = .{ .tape = t.tape.items, .inputs = self.array(made[0]).inputs, .constants = constants.items, .outputs = made };
        for (made) |m| try self.made_by.put(self.a, m, kernel);
        for (inputs, 0..) |in, i| {
            const ps = try self.parentsMut(in);
            self.removeReadersIn(ps, group);
            for (made) |m| try ps.append(self.a, .{ .array = m, .idx = @intCast(i) });
        }
        for (made, outputs.items) |m, o| {
            try self.mergeOne(m, o);
            if (self.output_map.getPtr(o)) |v| v.* = m;
        }
    }

    fn removeReadersIn(self: *Passes, ps: *Parents, group: i32) void {
        var n: usize = 0;
        for (ps.items) |p| if (self.find(p.array) != group) {
            ps.items[n] = p;
            n += 1;
        };
        ps.items.len = n;
    }
};

/// `std::sort` of libc++, which MLX uses. It is not stable, and the order in which it leaves equal elements decides which
/// groups MLX merges first. Below 24 elements it is an insertion sort, which every stable sort equals.
fn cxxSort(comptime T: type, items: []T, comptime less: fn (T, T) bool) void {
    const S = struct {
        const swap = std.mem.swap;

        fn stable(v: []T) void {
            std.sort.insertion(T, v, {}, struct {
                fn f(_: void, a: T, b: T) bool {
                    return less(a, b);
                }
            }.f);
        }

        fn sort3(x: *T, y: *T, z: *T) void {
            if (!less(y.*, x.*)) {
                if (!less(z.*, y.*)) return;
                swap(T, y, z);
                if (less(y.*, x.*)) swap(T, x, y);
                return;
            }
            if (less(z.*, y.*)) return swap(T, x, z);
            swap(T, x, y);
            if (less(z.*, y.*)) swap(T, y, z);
        }

        /// Returns where the pivot is, and whether nothing had to move.
        fn equalsOnRight(v: []T) struct { usize, bool } {
            const pivot = v[0];
            var first: usize = 1;
            var last = v.len;
            while (less(v[first], pivot)) first += 1;
            if (first == 1) {
                while (first < last) {
                    last -= 1;
                    if (less(v[last], pivot)) break;
                }
            } else {
                last -= 1;
                while (!less(v[last], pivot)) last -= 1;
            }
            const partitioned = first >= last;
            while (first < last) {
                swap(T, &v[first], &v[last]);
                first += 1;
                while (less(v[first], pivot)) first += 1;
                last -= 1;
                while (!less(v[last], pivot)) last -= 1;
            }
            v[0] = v[first - 1];
            v[first - 1] = pivot;
            return .{ first - 1, partitioned };
        }

        /// Returns the first element after those that equal the pivot.
        fn equalsOnLeft(v: []T) usize {
            const pivot = v[0];
            var first: usize = 1;
            var last = v.len;
            if (less(pivot, v[last - 1])) {
                while (!less(pivot, v[first])) first += 1;
            } else {
                while (first < last and !less(pivot, v[first])) first += 1;
            }
            if (first < last) {
                last -= 1;
                while (less(pivot, v[last])) last -= 1;
            }
            while (first < last) {
                swap(T, &v[first], &v[last]);
                first += 1;
                while (!less(pivot, v[first])) first += 1;
                last -= 1;
                while (less(pivot, v[last])) last -= 1;
            }
            v[0] = v[first - 1];
            v[first - 1] = pivot;
            return first;
        }

        /// Gives up after it moved 8 elements. Returns whether the elements are sorted.
        fn incomplete(v: []T) bool {
            if (v.len <= 5) {
                stable(v);
                return true;
            }
            sort3(&v[0], &v[1], &v[2]);
            var moved: u32 = 0;
            for (3..v.len) |i| {
                if (!less(v[i], v[i - 1])) continue;
                const t = v[i];
                var j = i;
                while (true) {
                    v[j] = v[j - 1];
                    j -= 1;
                    if (j == 0 or !less(t, v[j - 1])) break;
                }
                v[j] = t;
                moved += 1;
                if (moved == 8) return i + 1 == v.len;
            }
            return true;
        }

        fn heap(v: []T) void {
            // `__make_heap`
            var start = (v.len - 2) / 2 + 1;
            while (start > 0) {
                start -= 1;
                var at = start;
                const top = v[at];
                while (at <= (v.len - 2) / 2) {
                    var child = 2 * at + 1;
                    if (child + 1 < v.len and less(v[child], v[child + 1])) child += 1;
                    if (less(v[child], top)) break;
                    v[at] = v[child];
                    at = child;
                }
                v[at] = top;
            }
            // `__sort_heap`
            var n = v.len;
            while (n > 1) : (n -= 1) {
                const top = v[0];
                var hole: usize = 0;
                while (hole <= (n - 2) / 2) {
                    var child = 2 * hole + 1;
                    if (child + 1 < n and less(v[child], v[child + 1])) child += 1;
                    v[hole] = v[child];
                    hole = child;
                }
                if (hole == n - 1) {
                    v[hole] = top;
                    continue;
                }
                const last = v[n - 1];
                v[n - 1] = top;
                while (hole > 0) {
                    const up = (hole - 1) / 2;
                    if (!less(v[up], last)) break;
                    v[hole] = v[up];
                    hole = up;
                }
                v[hole] = last;
            }
        }

        fn intro(all: []T, from: usize, to: usize, depth_left: usize, is_leftmost: bool) void {
            var first = from;
            var last = to;
            var depth = depth_left;
            var leftmost = is_leftmost;
            while (true) {
                const v = all[first..last];
                if (v.len < 24) return stable(v);
                if (depth == 0) return heap(v); // many equal elements use up the depth
                depth -= 1;
                const half = v.len / 2;
                if (v.len > 128) {
                    sort3(&v[0], &v[half], &v[v.len - 1]);
                    sort3(&v[1], &v[half - 1], &v[v.len - 2]);
                    sort3(&v[2], &v[half + 1], &v[v.len - 3]);
                    sort3(&v[half - 1], &v[half], &v[half + 1]);
                    swap(T, &v[0], &v[half]);
                } else {
                    sort3(&v[half], &v[0], &v[v.len - 1]);
                }
                if (!leftmost and !less(all[first - 1], v[0])) {
                    first += equalsOnLeft(v);
                    continue;
                }
                const pivot, const partitioned = equalsOnRight(v);
                if (partitioned) {
                    const left = incomplete(v[0..pivot]);
                    if (incomplete(v[pivot + 1 ..])) {
                        if (left) return;
                        last = first + pivot;
                        continue;
                    } else if (left) {
                        first += pivot + 1;
                        continue; // `leftmost` stays as it is, as in libc++
                    }
                }
                intro(all, first, first + pivot, depth, leftmost);
                leftmost = false;
                first += pivot + 1;
            }
        }
    };
    if (items.len < 2) return;
    S.intro(items, 0, items.len, 2 * @as(usize, std.math.log2_int(usize, items.len)), true);
}
