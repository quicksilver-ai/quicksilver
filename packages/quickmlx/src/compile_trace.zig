// SPDX-License-Identifier: Apache-2.0
//! `mx.compile`: records a function once and runs the recorded plan on every call (#1351).
//!
//! While a function is traced, `runApiCInt` hands every `mlx_*` call that makes arrays to `Trace.record`, whoever calls.
//! The call runs in shape-only mode: its checks and shape rules run, `encodeOp*` returns arrays with a shape and a dtype
//! but no storage, and nothing is sent. When the function returns, `compile_groups` decides as MLX does which operations
//! share a kernel, and `Program` issues the recorded calls again with real arrays. Kernel choice, layouts and memory are
//! those of ordinary calls, so one plan serves every input that MLX's cache serves with one trace.

const std = @import("std");
const root = @import("quicksilver");
const m = @import("mlx.zig");
const h = m.compile_host;
const groups = @import("compile_groups.zig");
const compile_fuse = @import("compile_fuse.zig");
const recipes = @import("compile_recipes.zig");
const compile_kernel = @import("compile_kernel.zig");

const ext = root.ext;
const ArrayBox = m.ArrayBox;
const mlx_array = m.mlx_array;
const mlx_vector_array = m.mlx_vector_array;
const ArrayId = groups.ArrayId;
pub const Primitive = groups.Primitive;

/// The trace of the function that runs on this thread.
pub threadlocal var active: ?*Trace = null;

/// Set while a recorded call runs only for its checks and shapes.
pub threadlocal var shape_only: ?*ShapeOnly = null;
pub const ShapeOnly = struct {
    /// The call asked for bytes that it may not have: those of a traced array, or any pending ones under the rule.
    read_data: bool = false,
    /// `trace`: `mx.compile` records, and may read a constant. `rule`: `waiting` asks whether the call can wait, so nothing
    /// may be read. A try stops the call.
    mode: enum { trace, rule } = .trace,
};

/// Notes a try to read a pending array under the rule. True if the caller must stop.
pub fn refusesRead() bool {
    const so = shape_only orelse return false;
    if (so.mode == .trace) return false;
    so.read_data = true;
    return true;
}

fn dtypeCode(dt: m.mlx_dtype) u8 {
    return @intCast(@backingInt(dt));
}

fn dtypeFrom(code: u8) m.mlx_dtype {
    return @fromBackingInt(@as(c_int, code));
}

fn itemSize(dt: m.mlx_dtype) u8 {
    return @intCast(m.mlx_dtype_size(dt));
}

const NO_ARRAY: ArrayId = std.math.maxInt(ArrayId);
/// An array handle without an array, which means "not given" to several functions.
const EMPTY_ARRAY: ArrayId = NO_ARRAY - 1;

pub const TRACED_EVAL = "[eval] Attempting to eval an array during function transformations like compile or vmap is not allowed.";
pub const TRACED_ASYNC_EVAL = "[async_eval] Not allowed inside a graph transformation.";
pub const LEAKED_EVAL = "[eval] Attempting to eval an array without a primitive.\nIf you are compiling a function, make sure all the inputs " ++
    "and outputs are captured:\nhttps://ml-explore.github.io/mlx/build/html/usage/compile.html#pure-functions.\n" ++
    "If you are not using compile, this may be a bug. Please file an issue here:\nhttps://github.com/ml-explore/mlx/issues.";

/// Functions with an array result that are no operation: they move handles, or read a file into an array.
const not_operations = [_][]const u8{
    "mlx_array_set",         "mlx_array_set_data",          "mlx_array_set_int",
    "mlx_array_set_bool",    "mlx_array_set_float",         "mlx_array_set_float32",
    "mlx_array_set_float64", "mlx_vector_array_get",        "mlx_vector_array_set",
    "mlx_closure_apply",     "mlx_map_string_to_array_get", "mlx_map_string_to_array_iterator_next",
    "mlx_load",              "mlx_load_reader",
};

pub fn isRecorded(comptime name: []const u8, comptime Fn: type) bool {
    for (not_operations) |n| if (std.mem.eql(u8, n, name)) return false;
    for (@typeInfo(Fn).@"fn".param_types) |P| if (P.? == *mlx_array or P.? == *mlx_vector_array) return true;
    return false;
}

/// The text with which MLX refuses a call that needs the value of a traced array, or null.
pub fn refusal(comptime name: []const u8, args: anytype) ?[]const u8 {
    const wants = comptime for ([_][]const u8{ "mlx_eval", "mlx_async_eval", "mlx_array_eval", "mlx_array_item", "mlx_array_tostring", "mlx_save" }) |p| {
        if (std.mem.startsWith(u8, name, p)) break true;
    } else false;
    if (!wants) return null;
    inline for (args) |arg| {
        const items: []const mlx_array = switch (@TypeOf(arg)) {
            mlx_array => &.{arg},
            mlx_vector_array => h.vectorItems(arg),
            else => continue,
        };
        for (items) |a| {
            const box = h.boxOf(a) orelse continue;
            const tv = box.tracedValue() orelse continue;
            if (tv.trace.open and tv.trace.values.items[tv.id].traced) return if (comptime std.mem.eql(u8, name, "mlx_async_eval")) TRACED_ASYNC_EVAL else TRACED_EVAL;
        }
    }
    return null;
}

/// What a call is in MLX's graph. `name` is that of the functor in MLX's kernels, if it is not the primitive's.
pub const Node = struct { primitive: Primitive, name: ?[]const u8 = null };

/// Dtype and shape of one result.
pub const Result = struct {
    dtype: m.mlx_dtype,
    ndim: usize = 0,
    dims: [ext.types.MAX_DIMS]i32 = @splat(1),

    pub fn of(dt: m.mlx_dtype, shape: []const i32) Result {
        var r: Result = .{ .dtype = dt, .ndim = shape.len };
        @memcpy(r.dims[0..shape.len], shape);
        return r;
    }
    fn ofArray(a: mlx_array) !Result {
        const box = h.boxOf(a) orelse return error.InvalidShape;
        const lm = box.toLogical().meta();
        return .of(lm.dtype, lm.shapeSlice());
    }
    fn eql(a: Result, b: Result) bool {
        return a.dtype == b.dtype and std.mem.eql(i32, a.dims[0..a.ndim], b.dims[0..b.ndim]);
    }
};

/// The primitive of a function without a recipe.
pub fn primitiveOf(comptime name: []const u8) Primitive {
    @setEvalBranchQuota(100_000);
    for (recipes.operations) |entry| for (entry[1]) |n| if (std.mem.eql(u8, n, name)) return entry[0];
    @compileError("compile_recipes.zig does not say what MLX builds for " ++ name);
}

/// Drops all notes of what arrays were made from, as before the first function was compiled.
pub fn forgetForTest() void {
    m.Lineage.forget();
}

/// Calls whose shape came from a run on zeros, for tests.
pub var runs_on_zeros: std.atomic.Value(u64) = .init(0);

const Call = struct {
    run: *const fn (*const anyopaque, []const mlx_array, []mlx_array) c_int,
    args: *const anyopaque,
    n_outputs: u16,
    /// One per array that the call takes, in the order of its parameters: the array, or that none was given (`NO_ARRAY`,
    /// `EMPTY_ARRAY`). The graph's `inputs` hold only those that were given. Whoever compares, runs or replays a call goes by
    /// this list.
    slots: []const ArrayId,
};

/// What a pointer argument points to.
fn Pointee(comptime T: type) type {
    return switch (@typeInfo(T)) {
        .optional => |o| Pointee(o.child),
        .pointer => |p| p.child,
        else => unreachable,
    };
}

/// A declaration by its name, for the one name that an exported function has in the C API, in `mlx.zig` and in
/// `compile_recipes.zig`.
pub inline fn declared(comptime owner: type, comptime name: []const u8) @TypeOf(@field(owner, name)) {
    return @field(owner, name);
}
fn declares(comptime owner: type, comptime name: []const u8) bool {
    return @hasDecl(owner, name);
}

/// The arguments of one call of `impl`. Arrays are taken out: `run` gets them in the order of the parameters.
pub fn Recorded(comptime impl: anytype) type {
    const Args = std.meta.ArgsTuple(@TypeOf(impl));
    const types = @typeInfo(Args).@"struct".field_types;
    const n_vecs = blk: {
        var n: usize = 0;
        for (types) |T| n += @intFromBool(T == mlx_vector_array);
        break :blk n;
    };
    return struct {
        args: Args,
        vec_lens: [n_vecs]u32,

        const Self = @This();

        /// `holder` takes the arrays one by one, and keeps kernels and their settings alive.
        pub fn save(arena: std.mem.Allocator, args: Args, holder: anytype) !*const Self {
            const s = try arena.create(Self);
            s.args = args;
            var v: usize = 0;
            inline for (types, 0..) |T, i| {
                switch (T) {
                    mlx_array => try holder.holdArray(args[i]),
                    mlx_vector_array => {
                        const items = h.vectorItems(args[i]);
                        for (items) |a| try holder.holdArray(a);
                        s.vec_lens[v] = @intCast(items.len);
                        v += 1;
                    },
                    ?[*]const c_int, [*]const c_int, ?[*]const i64 => {
                        comptime std.debug.assert(types[i + 1] == usize);
                        const given: ?[*]const Pointee(T) = args[i];
                        if (given) |p| s.args[i] = (try arena.dupe(Pointee(T), p[0..args[i + 1]])).ptr;
                    },
                    ?[*:0]const u8, [*:0]const u8 => {
                        const given: ?[*:0]const u8 = args[i];
                        if (given) |p| s.args[i] = (try arena.dupeSentinel(u8, std.mem.span(p), 0)).ptr;
                    },
                    *mlx_array, *mlx_vector_array, m.mlx_stream => {},
                    m.mlx_fast_metal_kernel => s.args[i] = try holder.holdKernel(args[i]),
                    m.mlx_fast_metal_kernel_config => s.args[i] = try holder.holdConfig(args[i]),
                    m.mlx_fast_cuda_kernel, m.mlx_fast_cuda_kernel_config => {}, // the call always refuses
                    c_int, u32, u64, usize, bool, f32, f64, m.mlx_dtype, m.mlx_optional_int, m.mlx_optional_float, m.mlx_optional_dtype, m.mlx_fft_norm => {},
                    else => @compileError("a traced call cannot keep an argument of type " ++ @typeName(T)),
                }
            }
            return s;
        }

        /// A hash of what the call does apart from its arrays, for `is_equivalent`. It holds which arrays were given: those
        /// with a weight and no bias and with a bias and no weight have the same inputs.
        fn attributes(self: *const Self, args: Args, slots: []const ArrayId) u64 {
            var hash = std.hash.Wyhash.init(@intFromPtr(&impl));
            for (slots) |id| hash.update(&.{if (id == NO_ARRAY) 1 else if (id == EMPTY_ARRAY) 2 else 0});
            hash.update(std.mem.sliceAsBytes(&self.vec_lens));
            inline for (types, 0..) |T, i| switch (T) {
                ?[*]const c_int, [*]const c_int, ?[*]const i64 => {
                    const given: ?[*]const Pointee(T) = args[i];
                    if (given) |p| hash.update(std.mem.sliceAsBytes(p[0..args[i + 1]]));
                },
                ?[*:0]const u8, [*:0]const u8 => {
                    const given: ?[*:0]const u8 = args[i];
                    if (given) |p| hash.update(std.mem.span(p));
                },
                mlx_array, mlx_vector_array, *mlx_array, *mlx_vector_array => {},
                m.mlx_optional_int, m.mlx_optional_float, m.mlx_optional_dtype => {
                    hash.update(&.{@intFromBool(args[i].has_value)});
                    if (args[i].has_value) hash.update(std.mem.asBytes(&args[i].value));
                },
                m.mlx_fft_norm => hash.update(std.mem.asBytes(&args[i])),
                else => hash.update(std.mem.asBytes(&args[i])),
            };
            return hash.final();
        }

        pub fn onCpu(args: Args) bool {
            inline for (types, 0..) |T, i| if (T == m.mlx_stream) return m.isCpuStream(args[i]);
            return false;
        }

        pub fn run(ctx: *const anyopaque, in: []const mlx_array, outs: []mlx_array) c_int {
            const s: *const Self = @ptrCast(@alignCast(ctx));
            var args = s.args;
            var vecs: [n_vecs]h.Vector = undefined;
            var made: mlx_vector_array = .{ .ctx = null };
            var next: usize = 0;
            var out: usize = 0;
            var v: usize = 0;
            inline for (types, 0..) |T, i| {
                switch (T) {
                    mlx_array => {
                        args[i] = in[next];
                        next += 1;
                    },
                    mlx_vector_array => {
                        vecs[v] = h.borrowedVector(in[next..][0..s.vec_lens[v]]);
                        args[i] = .{ .ctx = @ptrCast(&vecs[v]) };
                        next += s.vec_lens[v];
                        v += 1;
                    },
                    *mlx_array => {
                        args[i] = &outs[out];
                        out += 1;
                    },
                    *mlx_vector_array => args[i] = &made,
                    else => {},
                }
            }
            const rc = @call(.auto, impl, args);
            if (made.ctx != null) {
                defer _ = m.mlx_vector_array_free(made);
                if (rc == 0) {
                    const items = h.vectorItems(made);
                    if (out + items.len > outs.len) return m.failErrFmt("[compile] a recorded call gives {d} arrays and not {d}", .{ out + items.len, outs.len });
                    for (items, outs[out..][0..items.len]) |a, *o| _ = m.mlx_array_set(o, a);
                }
            }
            return rc;
        }
    };
}

/// Places for the results of a call of `impl` that runs for its shapes. The caller's handle can be that of an argument, which
/// lets some functions write into it.
pub fn Outputs(comptime impl: anytype) type {
    const Args = std.meta.ArgsTuple(@TypeOf(impl));
    const n = blk: {
        var n: usize = 0;
        for (@typeInfo(Args).@"struct".field_types) |T| n += @intFromBool(T == *mlx_array);
        break :blk n;
    };
    return struct {
        arrays: [n]mlx_array = @splat(.{ .ctx = null }),
        vector: mlx_vector_array = .{ .ctx = null },

        pub fn into(self: *@This(), args: Args) Args {
            var full = args;
            var next: usize = 0;
            inline for (args, 0..) |a, i| switch (@TypeOf(a)) {
                *mlx_array => {
                    full[i] = &self.arrays[next];
                    next += 1;
                },
                *mlx_vector_array => full[i] = &self.vector,
                else => {},
            };
            return full;
        }

        fn sameAs(self: *const @This(), args: Args) bool {
            var next: usize = 0;
            inline for (args) |a| switch (@TypeOf(a)) {
                *mlx_array => {
                    if (!same(self.arrays[next], a.*)) return false;
                    next += 1;
                },
                *mlx_vector_array => {
                    const want = h.vectorItems(self.vector);
                    const got = h.vectorItems(a.*);
                    if (want.len != got.len) return false;
                    for (want, got) |x, y| if (!same(x, y)) return false;
                },
                else => {},
            };
            return true;
        }

        /// Whether every result is an array that the call was given, itself.
        fn areAmong(self: *const @This(), args: Args) bool {
            for (self.arrays) |x| if (!given(x, args)) return false;
            for (h.vectorItems(self.vector)) |x| if (!given(x, args)) return false;
            return true;
        }

        fn given(x: mlx_array, args: Args) bool {
            inline for (args) |a| if (@TypeOf(a) == mlx_array and h.boxOf(a) != null and h.boxOf(a) == h.boxOf(x)) return true;
            return false;
        }

        pub fn giveTo(self: *const @This(), args: Args) c_int {
            var next: usize = 0;
            inline for (args) |a| {
                const rc = switch (@TypeOf(a)) {
                    *mlx_array => blk: {
                        defer next += 1;
                        break :blk m.mlx_array_set(a, self.arrays[next]);
                    },
                    *mlx_vector_array => h.setVector(a, h.vectorItems(self.vector)),
                    else => 0,
                };
                if (rc != 0) return rc;
            }
            return 0;
        }

        fn same(x: mlx_array, y: mlx_array) bool {
            const want = Result.ofArray(x) catch return false;
            return want.eql(Result.ofArray(y) catch return false);
        }

        pub fn deinit(self: *@This()) void {
            for (self.arrays) |a| _ = m.mlx_array_free(a);
            if (self.vector.ctx != null) _ = m.mlx_vector_array_free(self.vector);
        }
    };
}

/// `slice`, `split`, `view` and what MLX makes of them give their input itself if nothing changes (ops.cpp), and build no
/// primitive. The direct calls do the same. The other primitives are built in any case, or have a recipe.
fn canReturnInput(p: Primitive) bool {
    return switch (p) {
        .Slice, .Split, .View => true,
        else => false,
    };
}

pub const Trace = struct {
    refs: std.atomic.Value(usize) = .init(1),
    arena_state: std.heap.ArenaAllocator,
    graph: groups.Graph,
    /// One per operation of the graph.
    calls: std.ArrayListUnmanaged(Call) = .empty,
    /// One per array of the graph.
    values: std.ArrayListUnmanaged(Value) = .empty,
    constants: std.AutoHashMapUnmanaged(*ArrayBox, ArrayId) = .empty,
    kernels: std.ArrayListUnmanaged(m.mlx_fast_metal_kernel) = .empty,
    configs: std.ArrayListUnmanaged(m.mlx_fast_metal_kernel_config) = .empty,
    n_args: u32 = 0,
    /// The arrays that the traced call was made with.
    arguments: std.ArrayListUnmanaged(*const ArrayBox) = .empty,
    shapeless: bool,
    /// The function still runs.
    open: bool = true,
    /// Memory ran out while a call was recorded, so the lists may not agree. The trace takes no more calls and gives no plan.
    broken: bool = false,

    const Value = struct {
        /// The array itself: a constant, or a result that was asked for while tracing.
        box: ?*ArrayBox = null,
        /// Depends on an argument.
        traced: bool = false,
    };

    fn create(shapeless: bool) !*Trace {
        const t = try std.heap.c_allocator.create(Trace);
        t.* = .{ .arena_state = .init(std.heap.c_allocator), .graph = undefined, .shapeless = shapeless };
        t.graph = .{ .arena = t.arena_state.allocator() };
        return t;
    }

    pub fn retain(self: *Trace) void {
        _ = self.refs.fetchAdd(1, .monotonic);
    }

    pub fn release(self: *Trace) void {
        if (self.refs.fetchSub(1, .acq_rel) != 1) return;
        for (self.values.items) |v| if (v.box) |b| b.release();
        for (self.kernels.items) |k| _ = m.mlx_fast_metal_kernel_free(k);
        for (self.configs.items) |c| _ = m.mlx_fast_metal_kernel_config_free(c);
        self.arena_state.deinit();
        std.heap.c_allocator.destroy(self);
    }

    /// What `Recorded.save` takes: the trace, and the list for the arrays of this call.
    const Holder = struct {
        t: *Trace,
        ids: *std.ArrayListUnmanaged(ArrayId),

        pub fn holdArray(self: Holder, a: mlx_array) !void {
            try self.ids.append(self.t.graph.arena, try self.t.idOf(a));
        }
        pub fn holdKernel(self: Holder, k: m.mlx_fast_metal_kernel) !m.mlx_fast_metal_kernel {
            return self.t.holdKernel(k);
        }
        pub fn holdConfig(self: Holder, c: m.mlx_fast_metal_kernel_config) !m.mlx_fast_metal_kernel_config {
            return self.t.holdConfig(c);
        }
    };

    /// The caller can free a kernel and its settings after the call.
    fn holdKernel(self: *Trace, k: m.mlx_fast_metal_kernel) !m.mlx_fast_metal_kernel {
        h.retainKernel(k);
        errdefer _ = m.mlx_fast_metal_kernel_free(k);
        try self.kernels.append(self.graph.arena, k);
        return k;
    }

    fn holdConfig(self: *Trace, c: m.mlx_fast_metal_kernel_config) !m.mlx_fast_metal_kernel_config {
        const own = try h.copyConfig(c);
        errdefer _ = m.mlx_fast_metal_kernel_config_free(own);
        try self.configs.append(self.graph.arena, own);
        return own;
    }

    fn addValue(self: *Trace, id: ArrayId, v: Value) !void {
        std.debug.assert(id == self.values.items.len);
        try self.values.append(self.graph.arena, v);
    }

    /// The array of an argument, which has no bytes while the function is traced.
    fn addArgument(self: *Trace, box: *ArrayBox) !*ArrayBox {
        try self.arguments.append(self.graph.arena, box);
        const lm = box.toLogical().meta();
        const id = try self.graph.leaf(dtypeCode(lm.dtype), @intCast(lm.byteSize()), lm.shapeSlice());
        try self.addValue(id, .{ .traced = true });
        try self.graph.inputs.append(self.graph.arena, id);
        self.n_args += 1;
        return h.makeTracedBox(self, id, lm.shapeSlice(), lm.dtype);
    }

    /// The function's arguments go into this value.
    pub fn isTraced(self: *const Trace, a: mlx_array) bool {
        const tv = (h.boxOf(a) orelse return false).tracedValue() orelse return false;
        return tv.trace == self and self.values.items[tv.id].traced;
    }

    pub fn idOf(self: *Trace, a: mlx_array) !ArrayId {
        const box = h.boxOf(a) orelse return NO_ARRAY;
        if (box.storage == .empty) return EMPTY_ARRAY;
        if (box.tracedValue()) |tv| if (tv.trace == self) return tv.id;
        const found = try self.constants.getOrPut(self.graph.arena, box);
        if (found.found_existing) return found.value_ptr.*;
        errdefer _ = self.constants.remove(box);
        const lm = box.toLogical().meta();
        const size: u8 = @intCast(lm.byteSize());
        const id = if (h.readyScalarBits(box)) |bits|
            try self.graph.scalar(dtypeCode(lm.dtype), size, bits)
        else
            try self.graph.leaf(dtypeCode(lm.dtype), size, lm.shapeSlice());
        found.value_ptr.* = id;
        try self.addValue(id, .{ .box = box });
        box.retain();
        return id;
    }

    /// Records one call of an exported function. The function itself checks the arguments first, so that a refusal has the
    /// text and the moment of a direct call.
    pub fn record(self: *Trace, comptime name: []const u8, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl))) c_int {
        if (comptime !declares(recipes, name) and !declares(recipes.by_tuple, name)) return self.recordInner(name, impl, args);
        var checked: Outputs(impl) = .{};
        defer checked.deinit();
        var mode: ShapeOnly = .{};
        const rc = self.shapeOnly(impl, checked.into(args), &mode);
        if (rc != 0 and !mode.read_data) return rc;
        const done = self.recordInner(name, impl, args);
        if (done != 0 or rc != 0) return done;
        return if (checked.sameAs(args)) 0 else m.failErrFmt("[compile] the operations of {s} give another dtype or shape than {s}", .{ name, name });
    }

    /// `record` without the check.
    pub fn recordInner(self: *Trace, comptime name: []const u8, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl))) c_int {
        if (comptime declares(recipes, name)) return @call(.auto, declared(recipes, name), .{self} ++ args);
        if (comptime declares(recipes.by_tuple, name)) return declared(recipes.by_tuple, name).run(self, args);
        return self.call(impl, args, .{ .primitive = comptime primitiveOf(name) });
    }

    /// The result of a call for its shape, without a record of it.
    pub fn resultOf(self: *Trace, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl))) ?Result {
        var out: mlx_array = .{ .ctx = null };
        defer _ = m.mlx_array_free(out);
        var full = args;
        full[0] = &out;
        var mode: ShapeOnly = .{};
        if (self.shapeOnly(impl, full, &mode) != 0) return null;
        return Result.ofArray(out) catch null;
    }

    fn shapeOnly(self: *Trace, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl)), mode: *ShapeOnly) c_int {
        active = null;
        shape_only = mode;
        defer {
            active = self;
            shape_only = null;
        }
        return @call(.auto, impl, args);
    }

    /// Records one operation.
    pub fn call(self: *Trace, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl)), node: Node) c_int {
        if (self.broken) return m.failOpErr("mlx_compile", error.OutOfMemory, &.{});
        return self.tryCall(impl, args, node) catch |err| {
            if (err == error.OutOfMemory) self.broken = true;
            return m.failOpErr("mlx_compile", err, &.{});
        };
    }

    fn tryCall(self: *Trace, comptime impl: anytype, args: std.meta.ArgsTuple(@TypeOf(impl)), node: Node) !c_int {
        const R = Recorded(impl);
        const a = self.graph.arena;
        var ids: std.ArrayListUnmanaged(ArrayId) = .empty;
        const saved = try R.save(a, args, Holder{ .t = self, .ids = &ids });

        var made_now: Outputs(impl) = .{};
        defer made_now.deinit();
        var mode: ShapeOnly = .{};
        const rc = self.shapeOnly(impl, made_now.into(args), &mode);
        var results: std.ArrayListUnmanaged(Result) = .empty;
        if (mode.read_data) {
            var known: [3]Result = undefined;
            if (recipes.resultsOf(impl, args, &known)) |n| {
                try results.appendSlice(a, known[0..n]);
            } else {
                const zeros = try self.runOnZeros(R, saved, ids.items, &results);
                if (zeros != 0) return zeros;
            }
        } else if (rc != 0) {
            return rc;
        } else if (canReturnInput(node.primitive) and made_now.areAmong(args)) {
            return made_now.giveTo(args);
        } else {
            for (made_now.arrays) |x| try results.append(a, try .ofArray(x));
            for (h.vectorItems(made_now.vector)) |x| try results.append(a, try .ofArray(x));
        }

        var inputs: std.ArrayListUnmanaged(ArrayId) = .empty;
        var traced = false;
        for (ids.items) |id| if (id < EMPTY_ARRAY) {
            try inputs.append(a, id);
            traced = traced or self.values.items[id].traced;
        };
        const made = try a.alloc(groups.Graph.Result, results.items.len);
        for (made, results.items) |*g, *r| g.* = .{ .dtype = dtypeCode(r.dtype), .itemsize = itemSize(r.dtype), .shape = r.dims[0..r.ndim] };
        const out_ids = try self.graph.call(.{
            .primitive = node.primitive,
            .name = node.name,
            .params = if (node.primitive.hasEquivalence()) saved.attributes(args, ids.items) else null,
            .stream = @intFromBool(R.onCpu(args)),
        }, inputs.items, made);
        try self.calls.append(a, .{ .run = R.run, .args = saved, .n_outputs = @intCast(made.len), .slots = ids.items });
        std.debug.assert(self.calls.items.len == self.graph.ops.items.len);

        const boxes = try a.alloc(mlx_array, out_ids.len);
        var n_boxes: usize = 0;
        errdefer for (boxes[0..n_boxes]) |b| h.boxOf(b).?.release();
        for (out_ids, results.items, boxes) |id, *r, *b| {
            try self.addValue(id, .{ .traced = traced });
            b.* = h.handleOf(try h.makeTracedBox(self, id, r.dims[0..r.ndim], r.dtype));
            n_boxes += 1;
        }
        var next: usize = 0;
        inline for (args) |arg| switch (@TypeOf(arg)) {
            *mlx_array => {
                h.assign(arg, h.boxOf(boxes[next]).?);
                next += 1;
            },
            *mlx_vector_array => {
                const set = h.setVector(arg, boxes[next..]);
                for (boxes[next..]) |b| h.boxOf(b).?.release();
                if (set != 0) return set;
            },
            else => {},
        };
        return 0;
    }

    /// Finds the results of a call on the CPU by making it, with zeros for the arguments of the function. It runs while the
    /// function is traced and allocates what the call does.
    fn runOnZeros(self: *Trace, comptime R: type, saved: *const R, ids: []const ArrayId, results: *std.ArrayListUnmanaged(Result)) !c_int {
        _ = runs_on_zeros.fetchAdd(1, .monotonic);
        const a = self.graph.arena;
        const pause = h.LazyFill.enter();
        defer pause.exit();
        const in = try a.alloc(mlx_array, ids.len);
        @memset(in, .{ .ctx = null });
        defer for (in, ids) |x, id| if (id < EMPTY_ARRAY) {
            _ = m.mlx_array_free(x);
        };
        for (in, ids) |*x, id| {
            if (id == NO_ARRAY) continue;
            if (id == EMPTY_ARRAY) x.* = h.emptyArray() else if (!self.values.items[id].traced) {
                x.* = h.handleOf(try self.evaluate(id));
            } else {
                const arr = self.graph.arrays.items[id];
                const rc = m.mlx_zeros(x, arr.shape.ptr, arr.shape.len, dtypeFrom(arr.dtype), m.mlx_default_cpu_stream_new());
                if (rc != 0) return rc;
            }
        }
        var outs: [8]mlx_array = @splat(.{ .ctx = null });
        defer for (outs) |o| {
            _ = m.mlx_array_free(o);
        };
        const rc = R.run(saved, in, &outs);
        if (rc != 0) return rc;
        for (outs) |o| if (o.ctx != null) try results.append(a, try .ofArray(o));
        return 0;
    }

    /// The array itself, for code that needs its bytes while or after the function is traced. MLX allows it when no argument
    /// goes into it.
    pub fn evaluate(self: *Trace, id: ArrayId) ext.Error!*ArrayBox {
        const v = self.values.items[id];
        if (v.box) |b| {
            b.retain();
            return b;
        }
        if (v.traced) {
            _ = m.failErr(if (self.open) TRACED_EVAL else LEAKED_EVAL);
            return ext.Error.UnsupportedOperation;
        }
        const arr = self.graph.arrays.items[id];
        const c = self.calls.items[arr.op.?];
        const a = std.heap.c_allocator;
        const in = a.alloc(mlx_array, arr.inputs.len) catch return ext.Error.OutOfMemory;
        defer a.free(in);
        var n: usize = 0;
        defer for (in[0..n]) |x| h.boxOf(x).?.release();
        for (arr.inputs) |i| {
            in[n] = h.handleOf(try self.evaluate(i));
            n += 1;
        }
        const full = a.alloc(mlx_array, c.slots.len) catch return ext.Error.OutOfMemory;
        defer a.free(full);
        var next: usize = 0;
        for (c.slots, full) |slot, *f| {
            f.* = if (slot == NO_ARRAY) .{ .ctx = null } else if (slot == EMPTY_ARRAY) h.emptyArray() else in[next];
            if (slot < EMPTY_ARRAY) next += 1;
        }
        const outs = a.alloc(mlx_array, c.n_outputs) catch return ext.Error.OutOfMemory;
        defer a.free(outs);
        @memset(outs, .{ .ctx = null });
        defer for (outs) |o| if (h.boxOf(o)) |b| b.release();
        if (c.run(c.args, full, outs) != 0) return ext.Error.UnsupportedOperation;
        const ids: []const ArrayId = if (arr.outputs.len > 0) arr.outputs else &.{id};
        for (ids, outs) |oid, o| {
            const b = h.boxOf(o) orelse return ext.Error.InvalidShape;
            b.retain();
            self.values.items[oid].box = b;
            // As MLX detaches an evaluated array.
            self.graph.arrays.items[oid].op = null;
            self.graph.arrays.items[oid].inputs = &.{};
            self.graph.arrays.items[oid].outputs = &.{};
        }
        const b = self.values.items[id].box.?;
        b.retain();
        return b;
    }

    /// Refuses a function whose results read an array it was called with, or one made from it, by another way than its
    /// arguments. It looks at the graph as traced, like MLX's `compile_dfs`: later passes merge equal constants.
    fn refuseUncaptured(self: *const Trace) !void {
        const a = self.graph.arena;
        const seen = try a.alloc(bool, self.graph.arrays.items.len);
        @memset(seen, false);
        var todo: std.ArrayListUnmanaged(ArrayId) = .empty;
        try todo.appendSlice(a, self.graph.outputs.items);
        while (todo.pop()) |id| {
            if (seen[id]) continue;
            seen[id] = true;
            const arr = self.graph.arrays.items[id];
            if (arr.op != null) {
                try todo.appendSlice(a, arr.inputs);
            } else if (self.values.items[id].box) |box| {
                for (self.arguments.items) |arg| if (box == arg or h.dependsOn(box, arg)) return error.UncapturedInput;
            }
        }
    }
};

// ── The plan ─────────────────────────────────────────────────────────────────

const Slot = u32;
const ABSENT: Slot = std.math.maxInt(Slot);
const EMPTY: Slot = ABSENT - 1;
const MAX_STACK_SLOTS = 48;
/// A step whose results have at most this many bytes may run earlier than in MLX's order.
const SMALL_RESULT = 64 << 10;
pub const MAX_GROUP_ARRAYS = groups.MAX_ARRAYS;

const Step = struct {
    what: union(enum) {
        call: struct { run: *const fn (*const anyopaque, []const mlx_array, []mlx_array) c_int, args: *const anyopaque },
        /// Operations that MLX puts in one kernel.
        group: *const GroupStep,
        /// The result is the input: a broadcast in a group, whose results get their shape at the end.
        same,
    },
    /// For a call, one per array parameter.
    inputs: []const Slot,
    /// `ABSENT` for a result that nobody reads.
    outputs: []const Slot,
    /// Results that nobody reads after this step.
    free: []const Slot = &.{},
    /// The other arrays that the step reads: arguments, constants and results that are read again. A call holds one more
    /// reference to each while it runs, so none of them can look like an array that nobody else has and be written into.
    held: []const Slot = &.{},
    /// The call can write into its first array, which nobody reads after it.
    in_place: bool = false,
    /// The call is a slice update.
    can_write: bool = false,
};

/// The shape of a group's result. However the group runs, its results have this shape, and nothing else decides it.
const ResultShape = union(enum) {
    /// As traced.
    fixed: []const i32,
    /// Of a shapeless function: what these inputs of the group have together (`Compiled::output_shapes`), whatever the
    /// broadcasts in the group were asked for.
    of_inputs: []const u16,
};

const GroupStep = struct {
    prebuilt: union(enum) { none, one: compile_fuse.MatchResult, two: struct { match: compile_fuse.TwoOutputMatch, g_first: bool } },
    /// MLX's kernel for the group, from its text. Null for what the GPU cannot take.
    kernel: ?*compile_kernel.Kernel,
    /// The same operations, one kernel each, without their broadcasts.
    separate: []const Step,
    /// One per result.
    shapes: []const ResultShape,
};

const ArgSpec = struct { dtype: m.mlx_dtype, ndim: u8, shape: [ext.types.MAX_DIMS]i32 };

pub const Program = struct {
    trace: *Trace,
    /// The default stream at the time of the trace. The function can have asked for it.
    default_stream: ?*anyopaque,
    args: []const ArgSpec,
    n_slots: u32,
    constants: []const mlx_array,
    steps: []const Step,
    outputs: []const Slot,
    /// The primitive that has no shape rule, for which MLX refuses every shapeless call.
    no_shape: ?[]const u8,

    pub fn destroy(self: *const Program) void {
        self.trace.release(); // the program is in its arena
    }

    fn fits(self: *const Program, args: []const mlx_array, default_stream: ?*anyopaque) bool {
        if (self.default_stream != default_stream or args.len != self.args.len) return false;
        for (args, self.args) |a, *want| {
            const box = h.boxOf(a) orelse return false;
            if (!box.hasSpec(want.dtype, want.shape[0..want.ndim], self.trace.shapeless)) return false;
        }
        return true;
    }

    fn run(self: *const Program, args: []const mlx_array, res: *mlx_vector_array) c_int {
        if (self.no_shape) |name| return m.failErrFmt("[Primitive::output_shapes] {s} cannot infer output shapes.", .{name});
        var stack: [MAX_STACK_SLOTS]mlx_array = undefined;
        const slots = if (self.n_slots <= MAX_STACK_SLOTS)
            stack[0..self.n_slots]
        else
            std.heap.c_allocator.alloc(mlx_array, self.n_slots) catch return m.failOp("mlx_closure_apply", "out of memory", &.{});
        defer if (slots.len > MAX_STACK_SLOTS) std.heap.c_allocator.free(slots);
        const n_given = args.len + self.constants.len;
        @memcpy(slots[0..args.len], args);
        @memcpy(slots[args.len..n_given], self.constants);
        @memset(slots[n_given..], .{ .ctx = null });
        defer for (slots[n_given..]) |a| if (h.boxOf(a)) |b| b.release();
        for (self.steps) |*s| {
            const rc = runStep(s, slots);
            if (rc != 0) return rc;
        }
        return h.assignOutVec(res, slots, self.outputs);
    }
};

fn runStep(s: *const Step, slots: []mlx_array) c_int {
    const rc = switch (s.what) {
        .call => |c| runCall(c.run, c.args, s, slots),
        .group => |g| runGroup(g, s, slots),
        .same => blk: {
            h.boxOf(slots[s.inputs[0]]).?.retain();
            slots[s.outputs[0]] = slots[s.inputs[0]];
            break :blk 0;
        },
    };
    for (s.free) |f| {
        if (h.boxOf(slots[f])) |b| b.release();
        slots[f] = .{ .ctx = null };
    }
    return rc;
}

fn gather(from: []const Slot, slots: []const mlx_array, to: []mlx_array) []const mlx_array {
    for (from, to[0..from.len]) |f, *t| t.* = switch (f) {
        ABSENT => .{ .ctx = null },
        EMPTY => h.emptyArray(),
        else => slots[f],
    };
    return to[0..from.len];
}

fn runCall(run: *const fn (*const anyopaque, []const mlx_array, []mlx_array) c_int, args: *const anyopaque, s: *const Step, slots: []mlx_array) c_int {
    const N = 16;
    var in_small: [N]mlx_array = undefined;
    var out_small: [N]mlx_array = undefined;
    const a = std.heap.c_allocator;
    const in = if (s.inputs.len <= N) in_small[0..s.inputs.len] else a.alloc(mlx_array, s.inputs.len) catch return m.failErr("out of memory");
    defer if (s.inputs.len > N) a.free(in);
    const outs = if (s.outputs.len <= N) out_small[0..s.outputs.len] else a.alloc(mlx_array, s.outputs.len) catch return m.failErr("out of memory");
    defer if (s.outputs.len > N) a.free(outs);
    @memset(outs, .{ .ctx = null });
    const given = gather(s.inputs, slots, in);
    if (s.in_place) {
        // The function sees that its result takes the place of its argument.
        outs[0] = given[0];
        slots[s.inputs[0]] = .{ .ctx = null };
    }
    for (s.held) |f| h.boxOf(slots[f]).?.retain();
    defer for (s.held) |f| h.boxOf(slots[f]).?.release();
    const rc = run(args, given, outs);
    for (outs, s.outputs) |o, slot| {
        if (rc == 0 and slot != ABSENT) slots[slot] = o else if (h.boxOf(o)) |b| b.release();
    }
    return rc;
}

/// Runs a group in one kernel if there is one for it and for the layout of these inputs, else each operation on its own.
fn runGroup(g: *const GroupStep, s: *const Step, slots: []mlx_array) c_int {
    var given: [groups.MAX_ARRAYS]mlx_array = undefined;
    const in = gather(s.inputs, slots, &given);
    var in_boxes: [groups.MAX_ARRAYS]*ArrayBox = undefined;
    for (in, in_boxes[0..in.len]) |a, *b| b.* = h.boxOf(a).?;
    const boxes_in = in_boxes[0..in.len];
    var shapes: [groups.MAX_ARRAYS]h.Shape = undefined;
    for (g.shapes, shapes[0..g.shapes.len]) |want, *shape| shape.* = switch (want) {
        .fixed => |dims| .of(dims),
        .of_inputs => |which| blk: {
            var some: [groups.MAX_ARRAYS]mlx_array = undefined;
            for (which, some[0..which.len]) |i, *a| a.* = in[i];
            break :blk h.commonShape(some[0..which.len]) orelse return m.failErr("[broadcast_shapes] Shapes cannot be broadcast.");
        },
    };
    const ran = runOnePath(g, s, slots, in, boxes_in, shapes[0].slice());
    if (ran != 0) return ran;
    for (s.outputs, shapes[0..g.shapes.len]) |o, *shape| {
        const rc = h.giveCompiledShape(&slots[o], shape.slice());
        if (rc != 0) return rc;
    }
    return 0;
}

/// Test-only switch to bypass prebuilt KGDAG fusions and exercise the on-demand `compile_kernel` fallback.
var g_skip_prebuilt_for_test: bool = false;

pub fn setSkipPrebuiltForTest(skip: bool) void {
    g_skip_prebuilt_for_test = skip;
}

/// Sets the slots of the group's results. They can still have a smaller shape than the group gives them.
fn runOnePath(g: *const GroupStep, s: *const Step, slots: []mlx_array, in: []const mlx_array, boxes_in: []const *ArrayBox, shape: []const i32) c_int {
    if (!g_skip_prebuilt_for_test) switch (g.prebuilt) {
        .none => {},
        .one => |match| if (h.runChain(boxes_in, match)) |box| {
            compile_fuse.recordFused(match.kind);
            slots[s.outputs[0]] = h.handleOf(box);
            return 0;
        } else |_| {},
        .two => |t| if (h.runGdnPair(boxes_in, t.match)) |boxes| {
            compile_fuse.recordFused(t.match.kind);
            slots[s.outputs[0]] = h.handleOf(boxes[if (t.g_first) 0 else 1]);
            slots[s.outputs[1]] = h.handleOf(boxes[if (t.g_first) 1 else 0]);
            return 0;
        } else |_| {},
    };
    if (g.kernel) |k| {
        var outs: [groups.MAX_ARRAYS]*ArrayBox = undefined;
        const ran = h.runGenerated(k, boxes_in, shape, outs[0..s.outputs.len]) catch |err| return m.failOpErr("mlx_closure_apply", err, &.{});
        if (ran) {
            compile_fuse.recordGenerated();
            for (s.outputs, outs[0..s.outputs.len]) |slot, b| slots[slot] = h.handleOf(b);
            return 0;
        }
    }
    compile_fuse.recordUnfused();
    for (g.separate) |*one| {
        const rc = runStep(one, slots);
        if (rc != 0) return rc;
    }
    // MLX's kernel for the group would give the results this layout.
    for (s.outputs) |o| {
        const rc = h.giveCompiledLayout(&slots[o], in);
        if (rc != 0) return rc;
    }
    return 0;
}

/// Turns the plan of a trace into steps on slots. Slots are the arguments, then the constants, then the results.
const Builder = struct {
    t: *Trace,
    /// The copy of the trace's graph that the plan has changed. Its operations are those of the trace, and more after them.
    g: *const groups.Graph,
    a: std.mem.Allocator,
    p: groups.Plan,
    slot_of: std.AutoHashMapUnmanaged(ArrayId, Slot) = .empty,
    constants: std.ArrayListUnmanaged(mlx_array) = .empty,
    n_slots: u32 = 0,

    fn given(self: *Builder, id: ArrayId) !void {
        if (self.slot_of.contains(id)) return;
        const box = self.t.values.items[id].box orelse return error.UncapturedInput;
        try self.slot_of.put(self.a, id, self.n_slots);
        self.n_slots += 1;
        try self.constants.append(self.a, h.handleOf(box));
    }

    fn result(self: *Builder, id: ArrayId) !Slot {
        const found = try self.slot_of.getOrPut(self.a, id);
        if (!found.found_existing) {
            found.value_ptr.* = self.n_slots;
            self.n_slots += 1;
        }
        return found.value_ptr.*;
    }

    fn slotsOf(self: *Builder, ids: []const ArrayId) ![]Slot {
        const out = try self.a.alloc(Slot, ids.len);
        for (ids, out) |id, *s| s.* = self.slot_of.get(id) orelse return error.UncapturedInput;
        return out;
    }

    /// One recorded call. `inputs` are the slots of the arrays that were given.
    fn callStep(self: *Builder, op: u32, inputs: []const Slot, outputs: []const Slot) !Step {
        const c = self.t.calls.items[op];
        const in = try self.a.alloc(Slot, c.slots.len);
        var n: usize = 0;
        for (c.slots, in) |id, *s| {
            s.* = if (id == NO_ARRAY) ABSENT else if (id == EMPTY_ARRAY) EMPTY else inputs[n];
            if (id < EMPTY_ARRAY) n += 1;
        }
        std.debug.assert(n == inputs.len);
        return .{
            .what = .{ .call = .{ .run = c.run, .args = c.args } },
            .inputs = in,
            .outputs = outputs,
            .can_write = self.g.ops.items[op].primitive == .SliceUpdate,
        };
    }

    fn arrayStep(self: *Builder, id: ArrayId) !?Step {
        const arr = self.p.arrays[id];
        const op = arr.op orelse return null;
        const outs = try self.a.alloc(Slot, self.t.calls.items[op].n_outputs);
        const ids: []const ArrayId = if (arr.outputs.len > 0) arr.outputs else &.{id};
        for (ids, outs) |o, *s| s.* = try self.result(o);
        return try self.callStep(op, try self.slotsOf(arr.inputs), outs);
    }

    fn groupStep(self: *Builder, g: groups.Group) !Step {
        const arrays = self.p.arrays;
        const outs = try self.a.alloc(Slot, g.outputs.len);
        for (g.outputs, outs) |o, *s| s.* = try self.result(o);
        const inputs = try self.slotsOf(g.inputs);

        // Another group's kernel can have replaced what an operation reads, and only `inputs` follows. `origin` stays.
        var of: std.AutoHashMapUnmanaged(ArrayId, Slot) = .empty;
        for (g.inputs, inputs) |id, s| try of.put(self.a, arrays[id].origin, s);
        var separate: std.ArrayListUnmanaged(Step) = .empty;
        for (g.tape) |id| {
            const arr = arrays[id];
            const is_broadcast = self.kindOf(id) == .broadcast;
            // The other inputs of a broadcast only give their shape.
            const from = if (is_broadcast) arr.inputs[0..1] else arr.inputs;
            const in = try self.a.alloc(Slot, from.len);
            for (from, in) |i, *s| s.* = of.get(i) orelse of.get(arrays[i].origin) orelse return error.UncapturedInput;
            const result_slot: ?Slot = for (g.outputs, outs) |o, s| {
                if (self.madeBy(o) == id) break s;
            } else null;
            if (is_broadcast and result_slot == null) {
                try of.put(self.a, id, in[0]);
                continue;
            }
            const slot = result_slot orelse blk: {
                defer self.n_slots += 1;
                break :blk self.n_slots;
            };
            try of.put(self.a, id, slot);
            if (self.kindOf(id) == .elementwise) try of.put(self.a, arr.origin, slot);
            const out = try self.a.dupe(Slot, &.{slot});
            try separate.append(self.a, if (is_broadcast) .{ .what = .same, .inputs = in, .outputs = out } else try self.callStep(arr.op.?, in, out));
        }
        try self.addFrees(separate.items, outs);
        const step = try self.a.create(GroupStep);
        const shapes = try self.a.alloc(ResultShape, g.outputs.len);
        const all = try self.a.alloc(u16, g.inputs.len);
        for (all, 0..) |*x, i| x.* = @intCast(i);
        for (g.outputs, shapes) |o, *x| x.* = if (self.t.shapeless) .{ .of_inputs = all } else .{ .fixed = arrays[o].shape };
        step.* = .{ .prebuilt = try self.prebuilt(g), .kernel = try self.generated(g), .separate = separate.items, .shapes = shapes };
        return .{ .what = .{ .group = step }, .inputs = inputs, .outputs = outs };
    }

    /// The array of the group's tape that result `o` stands for: an operation, or a broadcast that is a result of the function.
    /// A copy of that broadcast in the same tape has the same `origin` and another number.
    fn madeBy(self: *const Builder, o: ArrayId) ArrayId {
        return self.p.arrays[o].origin;
    }

    fn kindOf(self: *const Builder, id: ArrayId) groups.Kind {
        return self.g.ops.items[self.p.arrays[id].op.?].primitive.kind();
    }

    fn generated(self: *Builder, g: groups.Group) !?*compile_kernel.Kernel {
        const arrays = self.p.arrays;
        const inputs = try self.a.alloc(compile_kernel.Input, g.inputs.len);
        for (g.inputs, inputs, 0..) |id, *x, i| {
            const dt = dtypeFrom(arrays[id].dtype);
            if (!compile_kernel.Kernel.supports(dt)) return null;
            const is_constant = std.mem.indexOfScalar(u32, g.constants, @intCast(i)) != null;
            x.* = .{ .dtype = dt, .scalar = arrays[id].shape.len == 0, .constant = if (is_constant) h.oneElement(self.t.values.items[id].box.?) orelse return null else null };
        }
        const ops = try self.a.alloc(compile_kernel.Op, g.tape.len);
        for (g.tape, ops) |id, *op| {
            const arr = arrays[id];
            const made = self.g.ops.items[arr.op.?];
            const dt = dtypeFrom(arr.dtype);
            if (!compile_kernel.Kernel.supports(dt) or made.stream != 0) return null;
            const cast = made.primitive == .Broadcast or made.primitive == .AsType;
            const args = try self.a.alloc(u16, if (cast) 1 else arr.inputs.len);
            for (args, arr.inputs[0..args.len]) |*x, i| x.* = self.nameIn(g, i) orelse return error.UncapturedInput;
            op.* = .{ .dtype = dt, .cast = cast, .args = args, .name = made.name orelse @tagName(made.primitive) };
        }
        const outputs = try self.a.alloc(u16, g.outputs.len);
        for (g.outputs, outputs) |o, *x| x.* = for (g.tape, 0..) |id, k| {
            if (self.madeBy(o) == id) break @intCast(k);
        } else return error.UncapturedInput;
        const k = try self.a.create(compile_kernel.Kernel);
        k.* = .{ .inputs = inputs, .ops = ops, .outputs = outputs };
        return k;
    }

    /// The number of an array in the kernel's text: inputs first, then operations.
    fn nameIn(self: *const Builder, g: groups.Group, id: ArrayId) ?u16 {
        const arrays = self.p.arrays;
        if (std.mem.indexOfScalar(ArrayId, g.tape, id)) |k| return @intCast(g.inputs.len + k);
        for (g.inputs, 0..) |in, k| if (in == id or arrays[in].origin == arrays[id].origin) return @intCast(k);
        return null;
    }

    /// The kernel for the group in the table of `compile_fuse`, if any.
    fn prebuilt(self: *Builder, g: groups.Group) !@FieldType(GroupStep, "prebuilt") {
        const arrays = self.p.arrays;
        if (g.outputs.len > 2 or g.inputs.len > compile_fuse.MAX_TAPE_INPUTS) return .none;
        var dtypes: [compile_fuse.MAX_TAPE_INPUTS]ext.DType = undefined;
        for (g.inputs, 0..) |id, i| dtypes[i] = m.toQsDType(dtypeFrom(arrays[id].dtype)) catch return .none;
        var nodes: std.ArrayListUnmanaged(compile_fuse.TapeNode) = .empty;
        var node_of: std.AutoHashMapUnmanaged(ArrayId, u16) = .empty;
        for (g.tape) |id| {
            const arr = arrays[id];
            // The kernels of the table run on the GPU.
            if (self.g.ops.items[arr.op.?].stream != 0) return .none;
            const p = self.g.ops.items[arr.op.?].primitive;
            if (p == .Broadcast) continue;
            const op: compile_fuse.TapeOp = switch (p) {
                .Sigmoid => .sigmoid,
                .Tanh => .tanh,
                .Erf => .erf,
                .Exp => .exp,
                .Abs => .abs,
                .Negative => .negative,
                .Square => .square,
                .AsType => .astype,
                .Add => .add,
                .Subtract => .subtract,
                .Multiply => .multiply,
                .Divide => .divide,
                .Power => .power,
                .Maximum => .maximum,
                .Minimum => .minimum,
                .LogAddExp => .logaddexp,
                else => return .none,
            };
            const dt = m.toQsDType(dtypeFrom(arr.dtype)) catch return .none;
            var operands: [2]?compile_fuse.Operand = .{ null, null };
            for (arr.inputs, 0..) |i, k| operands[k] = self.operand(g, i, dt, &node_of) orelse return .none;
            try node_of.put(self.a, id, @intCast(nodes.items.len));
            try node_of.put(self.a, arr.origin, @intCast(nodes.items.len));
            try nodes.append(self.a, .{ .op = op, .dtype = dt, .lhs = operands[0].?, .rhs = operands[1] });
        }
        var at: [2]u16 = undefined;
        for (g.outputs, 0..) |o, k| at[k] = for (g.tape) |id| {
            if (self.madeBy(o) == id) break node_of.get(id) orelse return .none; // none for a broadcast
        } else return .none;
        const ins = dtypes[0..g.inputs.len];
        if (g.outputs.len == 1) {
            return if (compile_fuse.matchChain(nodes.items, at[0], ins)) |found| .{ .one = found } else .none;
        }
        const found = compile_fuse.matchTwoOutputChain(nodes.items, @min(at[0], at[1]), @max(at[0], at[1]), ins) orelse return .none;
        return .{ .two = .{ .match = found, .g_first = found.g_root == at[0] } };
    }

    fn operand(self: *Builder, g: groups.Group, id: ArrayId, dt: ext.DType, node_of: *const std.AutoHashMapUnmanaged(ArrayId, u16)) ?compile_fuse.Operand {
        const arrays = self.p.arrays;
        var i = id;
        while (std.mem.indexOfScalar(ArrayId, g.tape, i) != null and self.kindOf(i) == .broadcast) i = arrays[i].inputs[0];
        if (node_of.get(i) orelse node_of.get(arrays[i].origin)) |n| return .{ .node = n };
        const at: u16 = for (g.inputs, 0..) |in, k| {
            if (in == i or arrays[in].origin == arrays[i].origin) break @intCast(k);
        } else return null;
        if (std.mem.indexOfScalar(u32, g.constants, at) != null) {
            if (self.t.values.items[g.inputs[at]].box) |b| if (h.scalarBitsAs(b, dt)) |bits| return .{ .scalar_bits = bits };
        }
        return .{ .input = at };
    }

    const Join = struct { members: []const bool, group: groups.Group, kernel: @FieldType(GroupStep, "prebuilt"), shapes: []const ResultShape };

    /// What a step does, as a group. For an operation with its own kernel that is a group of one.
    fn asGroup(self: *Builder, s: groups.Step) !?groups.Group {
        const id = switch (s) {
            .group => |g| return g,
            .array => |id| id,
        };
        const arr = self.p.arrays[id];
        if (arr.op == null or self.kindOf(id) != .elementwise) return null;
        return .{ .tape = try self.a.dupe(ArrayId, &.{id}), .inputs = arr.inputs, .constants = &.{}, .outputs = try self.a.dupe(ArrayId, &.{id}) };
    }

    /// Group `last` and groups before it that one prebuilt kernel does together. MLX splits a long chain, but every operation of
    /// these groups is in a compiled kernel there too, so the bits are the same. Values that go from one to the other must have
    /// no other reader. `last` can have a partner, whose result is the kernel's second one.
    fn join(self: *Builder, last: usize, done: []const bool) !?Join {
        const steps = self.p.steps;
        const g = try self.asGroup(steps[last]) orelse return null;
        if (steps[last] == .group) if (try self.joinWith(last, g, null, null, done)) |j| return j;
        for (steps[0..last], 0..) |s, i| {
            if (done[i] or (s != .group and steps[last] != .group)) continue;
            const partner = try self.asGroup(s) orelse continue;
            if (!self.canWaitUntil(partner, i, last)) continue;
            if (try self.joinWith(last, g, i, partner, done)) |j| return j;
        }
        return null;
    }

    /// Whether no step between them reads what step `i` makes.
    fn canWaitUntil(self: *const Builder, g: groups.Group, i: usize, last: usize) bool {
        for (g.outputs) |o| for (self.p.steps[i + 1 .. last + 1]) |s| {
            if (std.mem.indexOfScalar(ArrayId, self.readsOf(s), o) != null) return false;
        };
        return true;
    }

    fn joinWith(self: *Builder, last: usize, last_group: groups.Group, partner: ?usize, partner_group: ?groups.Group, done: []const bool) !?Join {
        const steps = self.p.steps;
        const parts = try self.a.alloc(?groups.Group, steps.len);
        @memset(parts, null);
        parts[last] = last_group;
        if (partner) |i| parts[i] = partner_group;
        var grew = true;
        var n: usize = if (partner != null) 2 else 1;
        while (grew) {
            grew = false;
            for (steps[0..last], parts[0..last], done[0..last]) |s, *part, is_done| {
                if (part.* != null or is_done or s != .group or !self.onlyReadBy(s.group, parts)) continue;
                part.* = s.group;
                grew = true;
                n += 1;
            }
        }
        if (n == 1) return null;
        var tape: std.ArrayListUnmanaged(ArrayId) = .empty;
        var inputs: std.ArrayListUnmanaged(ArrayId) = .empty;
        var outputs: std.ArrayListUnmanaged(ArrayId) = .empty;
        var constants: std.ArrayListUnmanaged(u32) = .empty;
        const members = try self.a.alloc(bool, steps.len);
        for (parts, members, 0..) |maybe, *is_in, at| {
            is_in.* = maybe != null;
            const g = maybe orelse continue;
            for (g.inputs, 0..) |id, k| {
                const made_here = for (parts) |other| {
                    if (other != null and std.mem.indexOfScalar(ArrayId, other.?.outputs, id) != null) break true;
                } else false;
                if (made_here or std.mem.indexOfScalar(ArrayId, inputs.items, id) != null) continue;
                if (std.mem.indexOfScalar(u32, g.constants, @intCast(k)) != null) try constants.append(self.a, @intCast(inputs.items.len));
                try inputs.append(self.a, id);
            }
            try tape.appendSlice(self.a, g.tape);
            if (at == last or at == partner) try outputs.appendSlice(self.a, g.outputs);
        }
        const g: groups.Group = .{ .tape = tape.items, .inputs = inputs.items, .constants = constants.items, .outputs = outputs.items };
        const kernel = try self.prebuilt(g);
        if (kernel == .none) return null;
        const shapes = try self.a.alloc(ResultShape, g.outputs.len);
        for (g.outputs, shapes) |o, *x| x.* = if (self.t.shapeless) .{ .of_inputs = try self.reads(parts, g.inputs, o) } else .{ .fixed = self.p.arrays[o].shape };
        return .{ .members = members, .group = g, .kernel = kernel, .shapes = shapes };
    }

    /// Which of `inputs` go into result `o` of several groups that run as one. Each of them gives its results the shape of all
    /// that it reads.
    fn reads(self: *Builder, parts: []const ?groups.Group, inputs: []const ArrayId, o: ArrayId) ![]const u16 {
        var found: std.ArrayListUnmanaged(u16) = .empty;
        var todo: std.ArrayListUnmanaged(ArrayId) = .empty;
        try todo.append(self.a, o);
        while (todo.pop()) |id| {
            const maker = for (parts) |part| {
                if (part) |g| if (std.mem.indexOfScalar(ArrayId, g.outputs, id) != null) break g;
            } else {
                const at: u16 = @intCast(std.mem.indexOfScalar(ArrayId, inputs, id).?);
                if (std.mem.indexOfScalar(u16, found.items, at) == null) try found.append(self.a, at);
                continue;
            };
            try todo.appendSlice(self.a, maker.inputs);
        }
        return found.items;
    }

    fn readsOf(self: *const Builder, s: groups.Step) []const ArrayId {
        return switch (s) {
            .array => |id| self.p.arrays[id].inputs,
            .group => |g| g.inputs,
        };
    }

    fn onlyReadBy(self: *const Builder, g: groups.Group, parts: []const ?groups.Group) bool {
        for (g.outputs) |o| {
            if (std.mem.indexOfScalar(ArrayId, self.p.outputs, o) != null) return false;
            for (self.p.steps, parts) |s, part| if (part == null and std.mem.indexOfScalar(ArrayId, self.readsOf(s), o) != null) return false;
        }
        return true;
    }

    fn joinStep(self: *Builder, j: Join) !Step {
        var separate: std.ArrayListUnmanaged(Step) = .empty;
        for (self.p.steps, j.members) |s, is_in| if (is_in) try separate.append(self.a, switch (s) {
            .group => |g| try self.groupStep(g),
            .array => |id| (try self.arrayStep(id)).?,
        });
        const outs = try self.slotsOf(j.group.outputs);
        try self.addFrees(separate.items, outs);
        const step = try self.a.create(GroupStep);
        step.* = .{ .prebuilt = j.kernel, .kernel = null, .separate = separate.items, .shapes = j.shapes };
        return .{ .what = .{ .group = step }, .inputs = try self.slotsOf(j.group.inputs), .outputs = outs };
    }

    /// Lets each step free the results that no later step reads. `kept` stay.
    fn addFrees(self: *Builder, steps: []Step, kept: []const Slot) !void {
        var last: std.AutoHashMapUnmanaged(Slot, usize) = .empty;
        const n_given = self.t.n_args + self.constants.items.len;
        for (steps, 0..) |s, i| {
            for (s.outputs) |o| if (o < EMPTY) try last.put(self.a, o, i);
            for (s.inputs) |in| if (in < EMPTY and in >= n_given and last.contains(in)) try last.put(self.a, in, i);
        }
        for (kept) |k| _ = last.remove(k);
        for (steps, 0..) |*s, i| {
            var free: std.ArrayListUnmanaged(Slot) = .empty;
            for (s.inputs) |in| if (last.get(in) == i) {
                if (std.mem.indexOfScalar(Slot, free.items, in) == null) try free.append(self.a, in);
            };
            for (s.outputs) |o| if (last.get(o) == i) try free.append(self.a, o);
            s.free = free.items;
            var held: std.ArrayListUnmanaged(Slot) = .empty;
            for (s.inputs) |in| if (in < EMPTY and std.mem.indexOfScalar(Slot, free.items, in) == null and std.mem.indexOfScalar(Slot, held.items, in) == null) {
                try held.append(self.a, in);
            };
            s.held = held.items;
            s.in_place = s.can_write and free.items.len > 0 and std.mem.count(Slot, s.inputs, s.inputs[0..1]) == 1 and std.mem.indexOfScalar(Slot, free.items, s.inputs[0]) != null;
        }
    }
};

fn build(t: *Trace, args: []const mlx_array, default_stream: ?*anyopaque) !*Program {
    const a = t.graph.arena;
    try t.refuseUncaptured();
    // The trace keeps its own graph: the caller can still ask for the value of an array that the function put aside.
    var graph = try t.graph.clone();
    var b: Builder = .{ .t = t, .g = &graph, .a = a, .p = try groups.plan(&graph) };
    for (graph.inputs.items) |id| try b.slot_of.put(a, id, try b.result(id));
    for (b.p.steps) |s| switch (s) {
        .array => |id| if (b.p.arrays[id].op == null and !b.slot_of.contains(id)) try b.given(id),
        .group => {},
    };
    // A constant in a kernel's text is still an argument when the operations run one by one.
    for (b.p.steps) |s| if (s == .group) for (s.group.inputs) |id| {
        if (b.p.arrays[id].op == null) try b.given(id);
    };
    for (b.p.outputs) |id| if (b.p.arrays[id].op == null) try b.given(id);
    // Last group first, so that a kernel for a whole chain goes before one for a part of it.
    const done = try a.alloc(bool, b.p.steps.len);
    @memset(done, false);
    const joins = try a.alloc(?Builder.Join, b.p.steps.len);
    @memset(joins, null);
    var i = b.p.steps.len;
    while (i > 0) {
        i -= 1;
        if (done[i]) continue;
        joins[i] = try b.join(i, done) orelse continue;
        for (joins[i].?.members, done) |is_in, *d| d.* = d.* or is_in;
    }
    var steps: std.ArrayListUnmanaged(Step) = .empty;
    for (b.p.steps, joins, done) |s, maybe_join, is_done| {
        if (maybe_join) |j| {
            try steps.append(a, try b.joinStep(j));
        } else if (!is_done) switch (s) {
            .array => |id| if (try b.arrayStep(id)) |one| try steps.append(a, one),
            .group => |g| try steps.append(a, try b.groupStep(g)),
        };
    }
    const outputs = try b.slotsOf(b.p.outputs);
    const nodes = try a.alloc(groups.Node, steps.items.len);
    for (steps.items, nodes) |s, *n| n.* = .{ .inputs = s.inputs, .outputs = s.outputs };
    const order = try groups.runOrder(a, nodes, outputs, b.n_slots);
    // A step that can write into its input stays: moved, it could come before another reader and would copy.
    const bytes = try a.alloc(u64, b.n_slots);
    @memset(bytes, std.math.maxInt(u64));
    var slots = b.slot_of.iterator();
    while (slots.next()) |e| {
        const arr = graph.arrays.items[e.key_ptr.*];
        bytes[e.value_ptr.*] = arr.size() * arr.itemsize;
    }
    const large = try a.alloc(bool, nodes.len);
    const may_move = try a.alloc(bool, nodes.len);
    for (steps.items, large, may_move) |s, *is_large, *may| {
        is_large.* = for (s.outputs) |o| {
            if (bytes[o] > SMALL_RESULT) break true;
        } else false;
        may.* = !s.can_write;
    }
    groups.smallNodesFirst(order, nodes, large, may_move);
    const in_order = try a.alloc(Step, order.len);
    for (order, in_order) |from, *to| to.* = steps.items[from];
    try b.addFrees(in_order, outputs);
    const specs = try a.alloc(ArgSpec, args.len);
    for (args, specs) |arg, *s| {
        const lm = h.boxOf(arg).?.toLogical().meta();
        s.* = .{ .dtype = lm.dtype, .ndim = lm.ndim, .shape = lm.shape };
    }
    const no_shape: ?[]const u8 = if (!t.shapeless) null else for (b.p.steps) |s| {
        if (s != .array) continue;
        const op = graph.ops.items[b.p.arrays[s.array].op orelse continue];
        if (!op.primitive.hasShapeRule()) break if (op.primitive == .CustomTransforms) "CustomKernel" else @tagName(op.primitive);
    } else null;
    const p = try a.create(Program);
    p.* = .{ .no_shape = no_shape, .trace = t, .default_stream = default_stream, .args = specs, .n_slots = b.n_slots, .constants = b.constants.items, .steps = in_order, .outputs = outputs };
    return p;
}

/// The programs of one compiled function.
pub const Cache = struct {
    mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    programs: std.ArrayListUnmanaged(*const Program) = .empty,

    pub fn deinit(self: *Cache) void {
        for (self.programs.items) |p| p.destroy();
        self.programs.deinit(std.heap.c_allocator);
        _ = std.c.pthread_mutex_destroy(&self.mu);
    }

    fn find(self: *Cache, args: []const mlx_array) ?*const Program {
        const stream = h.defaultStream();
        _ = std.c.pthread_mutex_lock(&self.mu);
        defer _ = std.c.pthread_mutex_unlock(&self.mu);
        for (self.programs.items) |p| if (p.fits(args, stream)) return p;
        return null;
    }
};

/// Runs a compiled function: the plan for these inputs, or a trace that makes one. `f` calls the function itself.
pub fn apply(cache: *Cache, shapeless: bool, res: *mlx_vector_array, input: mlx_vector_array, f: anytype) c_int {
    const args = h.vectorItems(input);
    for (args) |a| if (!h.isArray(a)) return m.failErr("expected a non-empty mlx_array");
    if (cache.find(args)) |p| return p.run(args, res);
    var rc: c_int = 0;
    const p = traceFunction(cache, shapeless, args, f, &rc) catch |err| return switch (err) {
        error.FunctionFailed => rc,
        error.UncapturedInput => m.failErr("[compile] Attempting to compile a function with uncaptured inputs is not allowed."),
        error.DifferentOutputShapes => m.failErr("[compile] The outputs of a kernel have different shapes."),
        else => m.failOpErr("mlx_closure_apply", err, &.{}),
    };
    return p.run(args, res);
}

/// `rc` gets what a function that fails returns.
fn traceFunction(cache: *Cache, shapeless: bool, args: []const mlx_array, f: anytype, rc: *c_int) !*const Program {
    m.Lineage.watch();
    const t = try Trace.create(shapeless);
    errdefer t.release();
    const a = t.graph.arena;
    const default_stream = h.defaultStream();
    const tracers = try a.alloc(mlx_array, args.len);
    var n: usize = 0;
    defer for (tracers[0..n]) |x| h.boxOf(x).?.release();
    for (args) |arg| {
        tracers[n] = h.handleOf(try t.addArgument(h.boxOf(arg).?));
        n += 1;
    }
    var in = h.borrowedVector(tracers);
    var out: mlx_vector_array = .{ .ctx = null };
    defer if (out.ctx != null) {
        _ = m.mlx_vector_array_free(out);
    };
    {
        active = t;
        defer {
            active = null;
            t.open = false;
        }
        rc.* = f.call(&out, .{ .ctx = @ptrCast(&in) });
        if (rc.* != 0) return error.FunctionFailed;
        if (t.broken) return error.OutOfMemory;
    }
    for (h.vectorItems(out)) |o| {
        const id = try t.idOf(o);
        if (id >= EMPTY_ARRAY) return error.InvalidShape;
        try t.graph.outputs.append(a, id);
    }
    const p = try build(t, args, default_stream);
    _ = std.c.pthread_mutex_lock(&cache.mu);
    defer _ = std.c.pthread_mutex_unlock(&cache.mu);
    try cache.programs.append(std.heap.c_allocator, p);
    return p;
}

test "compile_trace: a step runs before a large one if its result has at most 64 KiB and it cannot write (#1663)" {
    const api = @import("api.zig"); // a trace records the calls that go through its wrappers
    const F = struct {
        /// Steps run from the last result to the first, before any of them moves.
        fn call(_: @This(), res: *mlx_vector_array, input: mlx_vector_array) c_int {
            const in = h.vectorItems(input);
            const s = m.mlx_default_gpu_stream_new();
            var out: [4]mlx_array = @splat(.{ .ctx = null });
            defer for (out) |o| if (h.boxOf(o)) |b| b.release();
            // No two of them read the same array: they would become one kernel.
            var rc = api.mlx_slice_update(&out[0], in[0], in[1], &[_]c_int{0}, 1, &[_]c_int{2}, 1, &[_]c_int{1}, 1, s);
            for (out[1..], in[2..]) |*o, x| if (rc == 0) {
                rc = api.mlx_negative(o, x, s);
            };
            return if (rc == 0) h.setVector(res, &out) else rc;
        }
    };
    // Arguments with a shape and no bytes: nothing here runs on a device.
    const shapes = try Trace.create(false);
    defer shapes.release();
    var args: [5]mlx_array = undefined;
    var n: usize = 0;
    defer for (args[0..n]) |a| h.boxOf(a).?.release();
    // Two bytes each, so that 64 KiB is not 64 Ki elements.
    for ([_]i32{ 4, 2, 32769, 32768, 32769 }) |len| {
        args[n] = h.handleOf(try h.makeTracedBox(shapes, @intCast(n), &.{len}, .int16));
        n += 1;
    }
    var cache: Cache = .{};
    defer cache.deinit();
    var rc: c_int = 0;
    const p = try traceFunction(&cache, false, &args, F{}, &rc);

    try std.testing.expectEqual(@as(usize, 4), p.steps.len);
    // The result of exactly 64 KiB moves in front. One element more stays, and so does the slice update, although it is small.
    for ([_]usize{ 2, 3, 1, 0 }, p.steps) |result, step| try std.testing.expectEqual(p.outputs[result], step.outputs[0]);
    for ([_]bool{ false, false, false, true }, p.steps) |want, step| try std.testing.expectEqual(want, step.can_write);
}
