// SPDX-License-Identifier: Apache-2.0
//! `compile_groups.zig` against MLX's own passes: both get the same graph, and what they decide must be the same text.

const std = @import("std");
const cg = @import("quicksilver").mlx.compile_groups;

extern fn mlx_oracle_primitive(i: c_int, name: *[*:0]const u8, fusable: *c_int, broadcast: *c_int, noop: *c_int) c_int;
extern fn mlx_oracle_plan(g: [*]const i64, out: [*]u8, cap: usize) c_long;

const F32 = 0;
const BF16 = 1;
const BOOL = 2;

fn serialize(a: std.mem.Allocator, g: *const cg.Graph) ![]const i64 {
    var v: std.ArrayListUnmanaged(i64) = .empty;
    try v.append(a, @intCast(g.ops.items.len));
    for (g.ops.items) |o| try v.appendSlice(a, &.{ @backingInt(o.primitive), @intFromBool(o.params != null), @bitCast(o.params orelse 0), o.stream });
    try v.append(a, @intCast(g.arrays.items.len));
    for (g.arrays.items, 0..) |x, id| {
        const position = std.mem.indexOfScalar(cg.ArrayId, x.outputs, @intCast(id)) orelse 0;
        try v.appendSlice(a, &.{ if (x.op) |o| @as(i64, o) else -1, @intCast(position), x.dtype, x.itemsize, @intCast(x.shape.len) });
        for (x.shape) |d| try v.append(a, d);
        try v.append(a, @intCast(x.inputs.len));
        for (x.inputs) |i| try v.append(a, i);
        try v.appendSlice(a, &.{ @intFromBool(x.scalar != null), @bitCast(x.scalar orelse 0) });
    }
    for ([_][]const cg.ArrayId{ g.inputs.items, g.outputs.items }) |ids| {
        try v.append(a, @intCast(ids.len));
        for (ids) |i| try v.append(a, i);
    }
    return v.items;
}

const Text = struct {
    a: std.mem.Allocator,
    s: std.ArrayListUnmanaged(u8) = .empty,

    fn print(self: *Text, comptime fmt: []const u8, args: anytype) !void {
        const line = try std.fmt.allocPrint(self.a, fmt, args);
        try self.s.appendSlice(self.a, line);
    }

    fn ids(self: *Text, what: []const u8, p: cg.Plan, list: []const cg.ArrayId) !void {
        try self.print("{s}", .{what});
        for (list) |i| try self.print(" {d}", .{p.arrays[i].origin});
    }
};

fn describe(a: std.mem.Allocator, p: cg.Plan) ![]const u8 {
    var t: Text = .{ .a = a };
    for (p.steps) |step| {
        switch (step) {
            .group => |k| {
                try t.ids("kernel", p, k.tape);
                try t.ids(" in", p, k.inputs);
                try t.print(" const", .{});
                for (k.constants) |c| try t.print(" {d}", .{c});
                try t.ids(" out", p, k.outputs);
            },
            .array => |id| {
                try t.print("array {d}", .{p.arrays[id].origin});
                try t.ids(" in", p, p.arrays[id].inputs);
            },
        }
        try t.print("\n", .{});
    }
    try t.ids("return", p, p.outputs);
    try t.print("\nrun", .{});
    const nodes = try a.alloc(cg.Node, p.steps.len);
    for (p.steps, nodes) |step, *n| n.* = switch (step) {
        .group => |k| .{ .inputs = k.inputs, .outputs = k.outputs },
        // An argument or a constant is made by nothing.
        .array => |id| if (p.arrays[id].op == null) .{ .inputs = &.{}, .outputs = &.{} } else .{
            .inputs = p.arrays[id].inputs,
            .outputs = if (p.arrays[id].outputs.len > 0) p.arrays[id].outputs else try a.dupe(cg.ArrayId, &.{id}),
        },
    };
    for (try cg.runOrder(a, nodes, p.outputs, p.arrays.len)) |i| try t.print(" {d}", .{p.arrays[nodes[i].outputs[0]].origin});
    try t.print("\n", .{});
    return t.s.items;
}

/// Runs both and returns the text and the plan.
fn compare(g: *cg.Graph) !struct { text: []const u8, plan: ?cg.Plan } {
    const a = g.arena;
    const flat = try serialize(a, g);
    const buf = try a.alloc(u8, 1 << 20);
    const len = mlx_oracle_plan(flat.ptr, buf.ptr, buf.len);
    if (len < 0) return error.OracleTextTooLong;
    const want = buf[0..@intCast(len)];
    const plan: ?cg.Plan = cg.plan(g) catch |e| switch (e) {
        error.DifferentOutputShapes => null,
        else => return e,
    };
    const got = if (plan) |p| try describe(a, p) else "error\n";
    if (!std.mem.eql(u8, want, got)) {
        std.debug.print("MLX:\n{s}\nours:\n{s}\n", .{ want, got });
        return error.NotMlxsGroups;
    }
    return .{ .text = want, .plan = plan };
}

test "compile_groups: the kinds of all primitives are MLX's" {
    var name: [*:0]const u8 = undefined;
    var fusable: c_int = 0;
    var broadcast: c_int = 0;
    var noop: c_int = 0;
    const all = std.enums.values(cg.Primitive);
    for (all, 0..) |p, i| {
        try std.testing.expectEqual(@as(c_int, 1), mlx_oracle_primitive(@intCast(i), &name, &fusable, &broadcast, &noop));
        try std.testing.expectEqualStrings(@tagName(p), std.mem.span(name));
        const want: cg.Kind = if (broadcast != 0) .broadcast else if (fusable != 0) .elementwise else if (noop != 0) .noop else .other;
        try std.testing.expectEqual(want, p.kind());
    }
    try std.testing.expectEqual(@as(c_int, 0), mlx_oracle_primitive(@intCast(all.len), &name, &fusable, &broadcast, &noop));
}

/// Writes functions as `mlx.nn` does, broadcasts of scalars included.
const Fn = struct {
    g: *cg.Graph,
    shape: []const i32,

    fn one(self: Fn, p: cg.Primitive, in: []const cg.ArrayId) !cg.ArrayId {
        return (try self.g.call(.{ .primitive = p, .params = 0 }, in, &.{.{ .dtype = BF16, .itemsize = 2, .shape = self.shape }}))[0];
    }
    /// `x op v`: MLX broadcasts the scalar to the shape of x.
    fn withScalar(self: Fn, p: cg.Primitive, x: cg.ArrayId, v: u64) !cg.ArrayId {
        return self.one(p, &.{ x, try self.one(.Broadcast, &.{try self.g.scalar(BF16, 2, v)}) });
    }
    fn geluApprox(self: Fn, x: cg.ArrayId) !cg.ArrayId {
        const t = try self.withScalar(.Minimum, try self.withScalar(.Maximum, x, 1), 2);
        const cube = try self.withScalar(.Multiply, try self.withScalar(.Power, t, 3), 4);
        const u = try self.withScalar(.Add, try self.one(.Tanh, &.{try self.withScalar(.Multiply, try self.one(.Add, &.{ t, cube }), 5)}), 6);
        const v = try self.one(.StopGradient, &.{u});
        const p1 = try self.one(.Multiply, &.{ try self.withScalar(.Multiply, x, 7), v });
        const p2 = try self.one(.Multiply, &.{ try self.withScalar(.Multiply, t, 7), try self.one(.Subtract, &.{ u, v }) });
        return self.one(.Add, &.{ p1, p2 });
    }
    fn matmul(self: Fn, x: cg.ArrayId, w: cg.ArrayId) !cg.ArrayId {
        return self.one(.Matmul, &.{ x, w });
    }
};

fn kernels(p: cg.Plan) usize {
    var n: usize = 0;
    for (p.steps) |s| n += @intFromBool(s == .group);
    return n;
}

test "compile_groups: gelu_approx(x @ w) in 1, 3, 8 and 32 blocks, and a value taken from the middle" {
    for ([_]bool{ false, true }) |middle| {
        var per_block: usize = 0;
        for ([_]usize{ 1, 3, 8, 32 }) |blocks| {
            var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
            defer arena.deinit();
            var g: cg.Graph = .{ .arena = arena.allocator() };
            const f: Fn = .{ .g = &g, .shape = &.{ 3, 256 } };
            var x = try g.leaf(BF16, 2, f.shape);
            const w = try g.leaf(BF16, 2, &.{ 256, 256 });
            try g.inputs.appendSlice(g.arena, &.{ x, w });
            for (0..blocks) |i| {
                x = try f.geluApprox(try f.matmul(x, w));
                if (middle and i == blocks / 2) try g.outputs.append(g.arena, x);
            }
            try g.outputs.append(g.arena, try f.matmul(x, w));
            const r = try compare(&g);
            const n = kernels(r.plan.?);
            if (blocks == 1) per_block = n;
            // Each block fuses as the first one does, whatever the length.
            try std.testing.expect(per_block > 0);
            try std.testing.expectEqual(per_block * blocks, n);
        }
    }
}

test "compile_groups: activations without a matmul between them join until a kernel is 11 deep" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var g: cg.Graph = .{ .arena = arena.allocator() };
    const f: Fn = .{ .g = &g, .shape = &.{ 3, 256 } };
    var x = try g.leaf(BF16, 2, f.shape);
    try g.inputs.append(g.arena, x);
    for (0..30) |_| x = try f.one(.Exp, &.{x});
    try g.outputs.append(g.arena, x);
    const r = try compare(&g);
    try std.testing.expectEqual(@as(usize, 3), kernels(r.plan.?));
    for (r.plan.?.steps) |s| if (s == .group) try std.testing.expect(s.group.tape.len <= cg.MAX_DEPTH);
}

// The end of a mixture-of-experts layer: two products with a table of weights, and factors that only the choice of experts
// decides. MLX runs the factors with the first product, not after the second.
test "compile_groups: what waits for nothing runs before what follows a product, as in MLX" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g: cg.Graph = .{ .arena = a };
    const f: Fn = .{ .g = &g, .shape = &.{ 8, 256 } };
    var in: [6]cg.ArrayId = undefined;
    for (&in) |*x| x.* = try g.leaf(BF16, 2, f.shape);
    try g.inputs.appendSlice(a, &in);
    const x, const w13, const w2, const s13, const s2, const residual = in;
    const chosen = try f.one(.CustomTransforms, &.{x});
    const y = try f.one(.CustomTransforms, &.{ x, w13, chosen });
    const scale = try f.one(.AsType, &.{try f.one(.Gather, &.{ s13, chosen })});
    const act = try f.one(.Multiply, &.{ try f.one(.Tanh, &.{try f.one(.Multiply, &.{ y, scale })}), y });
    const z = try f.one(.CustomTransforms, &.{ act, w2, chosen });
    const weights = try f.one(.Multiply, &.{ try f.one(.Sigmoid, &.{chosen}), try f.one(.Gather, &.{ s2, chosen }) });
    const out = try f.one(.CustomTransforms, &.{ z, weights, residual });
    try g.outputs.append(a, out);
    const r = try compare(&g);
    const run = r.text[std.mem.indexOf(u8, r.text, "\nrun").? + 4 ..];
    const place = struct {
        fn of(t: []const u8, id: cg.ArrayId) usize {
            var it = std.mem.tokenizeAny(u8, t, " \n");
            var i: usize = 0;
            while (it.next()) |word| : (i += 1) if (std.fmt.parseInt(u32, word, 10) catch unreachable == id) return i;
            return std.math.maxInt(usize);
        }
    }.of;
    // The second factor is ready before the second product starts.
    try std.testing.expect(place(run, weights) < place(run, z));
    try std.testing.expect(place(run, out) != std.math.maxInt(usize));
}

const Counts = struct { kernels: usize = 0, several_outputs: usize = 0, copies: usize = 0 };

/// A random function. Few primitives, attributes and scalars, so that equal operations are common.
fn random(rnd: std.Random, counts: *Counts, max_ops: usize) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g: cg.Graph = .{ .arena = a };
    const shapes = [_][]const i32{ &.{ 4, 8 }, &.{ 4, 8 }, &.{ 4, 8 }, &.{ 4, 1 }, &.{ 1, 8 }, &.{ 1, 1 }, &.{} };
    // Values that an operation can read.
    var live: std.ArrayListUnmanaged(cg.ArrayId) = .empty;
    for (0..rnd.intRangeAtMost(usize, 1, 4)) |_| {
        const id = try g.leaf(BF16, 2, shapes[rnd.uintLessThan(usize, 5)]);
        try g.inputs.append(a, id);
        try live.append(a, id);
    }
    for (0..rnd.uintLessThan(usize, 3)) |_| try live.append(a, try g.leaf(BF16, 2, shapes[rnd.uintLessThan(usize, shapes.len)]));
    // Constants that the function can return.
    if (rnd.uintLessThan(u8, 4) == 0) for (0..3) |_| try live.append(a, try g.scalar(BF16, 2, rnd.uintLessThan(u64, 2)));
    const local = rnd.boolean(); // a chain, or readers all over the function
    for (0..rnd.intRangeAtMost(usize, 1, max_ops)) |_| {
        const pick = struct {
            fn f(r: std.Random, l: []const cg.ArrayId, near: bool) cg.ArrayId {
                const n = if (near and r.uintLessThan(u8, 5) > 0) @min(l.len, 3) else l.len;
                return l[l.len - 1 - r.uintLessThan(usize, n)];
            }
        }.f;
        const x = pick(rnd, live.items, local);
        const shape = g.arrays.items[x].shape;
        const op_params: ?u64 = if (rnd.uintLessThan(u8, 10) == 0) null else rnd.uintLessThan(u64, 2);
        const stream: u32 = @intFromBool(rnd.uintLessThan(u8, 40) == 0);
        const kind = rnd.uintLessThan(u8, 100);
        const result: cg.Graph.Result = .{ .dtype = BF16, .itemsize = 2, .shape = shape };
        if (kind < 30) {
            const p = ([_]cg.Primitive{ .Exp, .Tanh, .Abs, .Remainder })[rnd.uintLessThan(usize, 4)];
            try live.append(a, (try g.call(.{ .primitive = p, .params = op_params, .stream = stream }, &.{x}, &.{result}))[0]);
        } else if (kind < 70) {
            // Two operands, broadcast to one shape as MLX's `broadcast_arrays` does.
            var y = if (rnd.boolean()) try g.scalar(BF16, 2, rnd.uintLessThan(u64, 3)) else pick(rnd, live.items, local);
            var lhs = x;
            const sx = g.arrays.items[x].shape;
            const sy = g.arrays.items[y].shape;
            const full: []const i32 = if (std.mem.eql(i32, sx, sy)) sx else &.{ 4, 8 };
            const wide: cg.Graph.Result = .{ .dtype = BF16, .itemsize = 2, .shape = full };
            if (!std.mem.eql(i32, sx, full)) lhs = (try g.call(.{ .primitive = .Broadcast, .params = 0 }, &.{lhs}, &.{wide}))[0];
            if (!std.mem.eql(i32, sy, full)) y = (try g.call(.{ .primitive = .Broadcast, .params = 0 }, &.{y}, &.{wide}))[0];
            const p = ([_]cg.Primitive{ .Add, .Multiply, .Maximum, .Less })[rnd.uintLessThan(usize, 4)];
            const dtype: u8 = if (p == .Less) BOOL else if (rnd.uintLessThan(u8, 8) == 0) F32 else BF16;
            const size: u8 = switch (dtype) {
                BOOL => 1,
                F32 => 4,
                else => 2,
            };
            try live.append(a, (try g.call(.{ .primitive = p, .params = op_params, .stream = stream }, &.{ lhs, y }, &.{.{ .dtype = dtype, .itemsize = size, .shape = full }}))[0]);
        } else if (kind < 76) {
            const y = (try g.call(.{ .primitive = .StopGradient, .params = 0 }, &.{x}, &.{result}))[0];
            try live.append(a, y);
        } else if (kind < 82) {
            const y = (try g.call(.{ .primitive = .Broadcast, .params = 0 }, &.{x}, &.{.{ .dtype = BF16, .itemsize = 2, .shape = &.{ 4, 8 } }}))[0];
            try live.append(a, y);
        } else if (kind < 92) {
            const to = shapes[rnd.uintLessThan(usize, 5)];
            const y = pick(rnd, live.items, local);
            try live.append(a, (try g.call(.{ .primitive = .Matmul, .params = op_params }, &.{ x, y }, &.{.{ .dtype = BF16, .itemsize = 2, .shape = to }}))[0]);
        } else {
            const both = try g.call(.{ .primitive = if (rnd.boolean()) .DivMod else .Split, .params = op_params }, &.{x}, &.{ result, result });
            try live.appendSlice(a, both);
        }
    }
    for (0..rnd.intRangeAtMost(usize, 1, 4)) |_| {
        // The last value most often. A result can be an argument, a constant or the same array twice.
        const near = rnd.uintLessThan(usize, @min(live.items.len, 4));
        try g.outputs.append(a, live.items[live.items.len - 1 - if (rnd.boolean()) near else rnd.uintLessThan(usize, live.items.len)]);
    }
    const n_arrays = g.arrays.items.len;
    const r = try compare(&g);
    const p = r.plan.?;
    var made: usize = 0;
    for (p.steps) |s| if (s == .group) {
        counts.kernels += 1;
        counts.several_outputs += @intFromBool(s.group.outputs.len > 1);
        made += s.group.outputs.len;
    };
    counts.copies += p.arrays.len - n_arrays - made;
}

test "compile_groups: MLX's kernels, order and results for random functions" {
    var counts: Counts = .{};
    for (0..60_000) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        random(prng.random(), &counts, if (seed % 50 == 0) 400 else 40) catch |e| {
            std.debug.print("seed {d}\n", .{seed});
            return e;
        };
    }
    std.debug.print("[compile_groups] {any}\n", .{counts});
    // All of these must be common, or the comparison above says little.
    try std.testing.expect(counts.kernels > 50_000 and counts.several_outputs > 2_000 and counts.copies > 2_000);
}

/// Many operations that read the same few arrays and run at the same time: which of them share a kernel depends on the order
/// in which MLX tries pairs with the same score, and above 100 readers it looks for equal operations in another way.
fn star(rnd: std.Random, counts: *Counts) !void {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var g: cg.Graph = .{ .arena = a };
    const shape: []const i32 = &.{ 4, 8 };
    const result: cg.Graph.Result = .{ .dtype = BF16, .itemsize = 2, .shape = shape };
    var x: [6]cg.ArrayId = undefined;
    for (&x) |*id| {
        id.* = try g.leaf(BF16, 2, shape);
        try g.inputs.append(a, id.*);
    }
    const shared = rnd.intRangeAtMost(usize, 1, x.len);
    const kinds: u64 = if (rnd.boolean()) 1000 else 3;
    for (0..if (rnd.uintLessThan(u8, 10) == 0) 130 else rnd.intRangeAtMost(usize, 2, 60)) |_| {
        const op: cg.Op = .{ .primitive = .Add, .params = rnd.uintLessThan(u64, kinds) };
        var y = (try g.call(op, &.{ x[rnd.uintLessThan(usize, shared)], x[rnd.uintLessThan(usize, shared)] }, &.{result}))[0];
        if (rnd.boolean()) y = (try g.call(.{ .primitive = .Matmul }, &.{ y, y }, &.{result}))[0];
        if (rnd.uintLessThan(u8, 4) == 0) y = (try g.call(.{ .primitive = .Exp }, &.{y}, &.{result}))[0];
        try g.outputs.append(a, y);
    }
    const r = try compare(&g);
    for (r.plan.?.steps) |s| counts.kernels += @intFromBool(s == .group);
}

test "compile_groups: MLX's kernels when many operations read the same arrays" {
    var counts: Counts = .{};
    for (0..10_000) |seed| {
        var prng = std.Random.DefaultPrng.init(seed);
        star(prng.random(), &counts) catch |e| {
            std.debug.print("seed {d}\n", .{seed});
            return e;
        };
    }
    try std.testing.expect(counts.kernels > 10_000);
}

test "compile_groups: a small node runs in front of the large one before it" {
    // 0 routes; 1 a large product of them; 2 a lookup by the routes; 3 reads the product and the lookup; 4 a lookup that stays.
    const nodes = [_]cg.Node{
        .{ .inputs = &.{0}, .outputs = &.{1} },
        .{ .inputs = &.{1}, .outputs = &.{2} },
        .{ .inputs = &.{1}, .outputs = &.{3} },
        .{ .inputs = &.{ 2, 3 }, .outputs = &.{4} },
        .{ .inputs = &.{1}, .outputs = &.{5} },
    };
    var order = [_]u32{ 0, 1, 2, 3, 4 };
    cg.smallNodesFirst(&order, &nodes, &.{ false, true, false, true, false }, &.{ true, true, true, true, false });
    try std.testing.expectEqualSlices(u32, &.{ 0, 2, 1, 3, 4 }, &order);
    // Two small ones keep their order, and one that reads the other stays behind it.
    const pair = [_]cg.Node{
        .{ .inputs = &.{0}, .outputs = &.{1} },
        .{ .inputs = &.{0}, .outputs = &.{2} },
        .{ .inputs = &.{2}, .outputs = &.{3} },
    };
    var two = [_]u32{ 0, 1, 2 };
    cg.smallNodesFirst(&two, &pair, &.{ true, false, false }, &.{ true, true, true });
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 0 }, &two);
    // A small step never moves ahead of a large producer, even when an earlier large step sits before it.
    const dep_stop = [_]cg.Node{
        .{ .inputs = &.{0}, .outputs = &.{1} },
        .{ .inputs = &.{0}, .outputs = &.{2} },
        .{ .inputs = &.{2}, .outputs = &.{3} },
    };
    var blocked = [_]u32{ 0, 1, 2 };
    cg.smallNodesFirst(&blocked, &dep_stop, &.{ true, true, false }, &.{ true, true, true });
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2 }, &blocked);
    // When a large step sits between the producer and the small step, the small step moves only behind its producer.
    const mid_large = [_]cg.Node{
        .{ .inputs = &.{0}, .outputs = &.{1} },
        .{ .inputs = &.{0}, .outputs = &.{2} },
        .{ .inputs = &.{0}, .outputs = &.{3} },
        .{ .inputs = &.{2}, .outputs = &.{4} },
    };
    var partial = [_]u32{ 0, 1, 2, 3 };
    cg.smallNodesFirst(&partial, &mid_large, &.{ true, true, true, false }, &.{ true, true, true, true });
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 3, 2 }, &partial);
}
