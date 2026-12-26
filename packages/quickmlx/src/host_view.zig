// SPDX-License-Identifier: Apache-2.0
//! The one owner (#1457) that turns a strided view plus an index into a host element.
//!
//! Stock MLX views carry signed element strides (a reversed slice has a negative stride) and a data
//! pointer into a larger backing buffer. Every host loop over such a view reads or writes through
//! `HostView`: element offsets stay signed, the pointer shift happens only here, and `init` proves
//! once that every element the view can reach lies inside the backing, so the accessors need no
//! per-element bounds arithmetic in the callers. zigcheck row HV-1 refuses casts of offsets or
//! strides to unsigned indices anywhere else in `packages/quickmlx/src`.

const std = @import("std");
const op_contract = @import("op_contract");

pub const MAX_DIMS: usize = op_contract.MAX_DIMS;

pub const Error = error{InvalidShape};

/// Valid bytes `[ptr, ptr + len)` of a backing allocation.
pub const Backing = struct {
    ptr: [*]const u8,
    len: usize,

    /// The bytes a layout reaches from `ptr`, at least `data_size` elements (stock's buffer size
    /// for contiguous and broadcast layouts). A negative stride reaches below `ptr`.
    pub fn ofLayout(ptr: [*]const u8, elem_bytes: usize, shape: []const i32, strides: []const i64, data_size: usize) Error!Backing {
        var sh: [MAX_DIMS]i64 = undefined;
        const r = try reach(try widen(shape, &sh), strides);
        const eb: i128 = elem_bytes;
        const lo: i128 = if (r.count == 0) 0 else @as(i128, r.lo) * eb;
        const hi_reach: i128 = if (r.count == 0) 0 else (@as(i128, r.hi) + 1) * eb;
        const hi: i128 = @max(hi_reach, @as(i128, data_size) * eb);
        const start = try shiftAddr(@intFromPtr(ptr), lo);
        const len = std.math.cast(usize, hi - lo) orelse return Error.InvalidShape;
        return .{ .ptr = @ptrFromInt(start), .len = len };
    }
};

const Reach = struct { lo: i64, hi: i64, count: usize };

/// Lowest and highest element offset a layout reaches from its data pointer.
fn reach(shape: []const i64, strides: []const i64) Error!Reach {
    if (shape.len != strides.len or shape.len > MAX_DIMS) return Error.InvalidShape;
    var count: usize = 1;
    var lo: i64 = 0;
    var hi: i64 = 0;
    for (shape, strides) |d, st| {
        if (d < 0) return Error.InvalidShape;
        count = std.math.mul(usize, count, @intCast(d)) catch return Error.InvalidShape;
        if (d == 0) continue;
        const delta = std.math.mul(i64, st, d - 1) catch return Error.InvalidShape;
        if (delta >= 0) {
            hi = std.math.add(i64, hi, delta) catch return Error.InvalidShape;
        } else {
            lo = std.math.add(i64, lo, delta) catch return Error.InvalidShape;
        }
    }
    return .{ .lo = lo, .hi = hi, .count = count };
}

fn widen(shape: []const i32, buf: *[MAX_DIMS]i64) Error![]const i64 {
    if (shape.len > MAX_DIMS) return Error.InvalidShape;
    for (shape, 0..) |d, i| buf[i] = d;
    return buf[0..shape.len];
}

fn shiftAddr(addr: usize, delta: i128) Error!usize {
    const r: i128 = @as(i128, addr) + delta;
    if (r <= 0) return Error.InvalidShape;
    return std.math.cast(usize, r) orelse Error.InvalidShape;
}

/// One strided view of host memory: data pointer, shape, signed element strides, element size,
/// and the byte range of the backing it may touch.
pub const HostView = struct {
    base: [*]u8,
    elem_bytes: usize,
    ndim: usize,
    shape: [MAX_DIMS]i64 = @splat(0),
    strides: [MAX_DIMS]i64 = @splat(0),
    count: usize,
    row_contiguous: bool,
    /// Allowed byte offsets from `base`: `[lo, hi)`.
    lo: i64,
    hi: i64,

    /// Builds a view and checks that every element it can reach lies inside `backing`.
    /// An empty view needs no backing; `base` may then be null.
    pub fn init(base: ?[*]const u8, elem_bytes: usize, shape: []const i32, strides: []const i64, backing: ?Backing) Error!HostView {
        var sh: [MAX_DIMS]i64 = undefined;
        return initWide(base, elem_bytes, try widen(shape, &sh), strides, backing);
    }

    /// `len` elements in memory order from `base` (a contiguous array's `data_size` block).
    pub fn block(base: ?[*]const u8, elem_bytes: usize, len: usize, backing: ?Backing) Error!HostView {
        const n = std.math.cast(i64, len) orelse return Error.InvalidShape;
        return initWide(base, elem_bytes, &.{n}, &.{1}, backing);
    }

    fn initWide(base: ?[*]const u8, elem_bytes: usize, shape: []const i64, strides: []const i64, backing: ?Backing) Error!HostView {
        if (elem_bytes == 0) return Error.InvalidShape;
        const r = try reach(shape, strides);
        var v: HostView = .{
            .base = @ptrFromInt(@alignOf(u64)),
            .elem_bytes = elem_bytes,
            .ndim = shape.len,
            .count = r.count,
            .row_contiguous = true,
            .lo = 0,
            .hi = 0,
        };
        var expect: i64 = 1;
        var d = shape.len;
        while (d > 0) {
            d -= 1;
            v.shape[d] = shape[d];
            v.strides[d] = strides[d];
            if (shape[d] != 1 and strides[d] != expect) v.row_contiguous = false;
            expect *%= shape[d];
        }
        if (r.count == 0) return v;
        const b = backing orelse return Error.InvalidShape;
        const p = base orelse return Error.InvalidShape;
        v.base = @constCast(p);
        const rel: i128 = @as(i128, @intFromPtr(b.ptr)) - @as(i128, @intFromPtr(p));
        v.lo = std.math.cast(i64, rel) orelse return Error.InvalidShape;
        v.hi = std.math.cast(i64, rel + @as(i128, b.len)) orelse return Error.InvalidShape;
        const eb: i128 = elem_bytes;
        if (@as(i128, r.lo) * eb < v.lo or (@as(i128, r.hi) + 1) * eb > v.hi) return Error.InvalidShape;
        return v;
    }

    /// A dense row-major view over `len` bytes at `ptr` (a fresh output).
    pub fn dense(data: ?[*]u8, elem_bytes: usize, shape: []const i32) Error!HostView {
        if (shape.len > MAX_DIMS) return Error.InvalidShape;
        var st: [MAX_DIMS]i64 = @splat(0);
        var acc: i64 = 1;
        var d = shape.len;
        while (d > 0) {
            d -= 1;
            if (shape[d] < 0) return Error.InvalidShape;
            st[d] = acc;
            acc = std.math.mul(i64, acc, @max(shape[d], 1)) catch return Error.InvalidShape;
        }
        var sh: [MAX_DIMS]i64 = undefined;
        const r = try reach(try widen(shape, &sh), st[0..shape.len]);
        const len = std.math.mul(usize, r.count, elem_bytes) catch return Error.InvalidShape;
        const backing: ?Backing = if (data) |p| .{ .ptr = p, .len = len } else null;
        return init(data, elem_bytes, shape, st[0..shape.len], backing);
    }

    /// The block of this view starting at `origin` with `shape` (same strides), checked again.
    pub fn window(self: HostView, origin: []const i64, shape: []const i64) Error!HostView {
        if (origin.len != self.ndim or shape.len != self.ndim) return Error.InvalidShape;
        var off: i64 = 0;
        for (0..self.ndim) |d| {
            if (origin[d] < 0 or shape[d] < 0 or origin[d] + shape[d] > self.shape[d]) return Error.InvalidShape;
            off += origin[d] * self.strides[d];
        }
        const r = try reach(shape, self.strides[0..self.ndim]);
        var w = self;
        w.count = r.count;
        if (r.count != 0) {
            w.base = self.bytesAtOffset(off);
            w.lo = self.lo - off * @as(i64, @intCast(self.elem_bytes));
            w.hi = self.hi - off * @as(i64, @intCast(self.elem_bytes));
        }
        var expect: i64 = 1;
        w.row_contiguous = true;
        var d = self.ndim;
        while (d > 0) {
            d -= 1;
            w.shape[d] = shape[d];
            if (shape[d] != 1 and w.strides[d] != expect) w.row_contiguous = false;
            expect *%= shape[d];
        }
        return w;
    }

    /// A subview of `self`'s backing starting at signed element offset `elem_off` from `self.base`
    /// with `shape` and `self`'s strides, failing closed if any reachable element falls outside
    /// `[self.lo, self.hi)`. Matches Stock MLX `compute_dynamic_offset` + `copy_general`.
    pub fn shiftedWindow(self: HostView, elem_off: i64, shape: []const i32) Error!HostView {
        if (shape.len != self.ndim) return Error.InvalidShape;
        var sh: [MAX_DIMS]i64 = undefined;
        const sw = try widen(shape, &sh);
        const r = try reach(sw, self.strides[0..self.ndim]);
        var w = self;
        w.count = r.count;
        if (r.count != 0) {
            const eb: i128 = self.elem_bytes;
            const byte_off: i128 = @as(i128, elem_off) * eb;
            const min_b: i128 = byte_off + @as(i128, r.lo) * eb;
            const max_b: i128 = byte_off + (@as(i128, r.hi) + 1) * eb;
            if (min_b < self.lo or max_b > self.hi) return Error.InvalidShape;
            const new_base = try shiftAddr(@intFromPtr(self.base), byte_off);
            w.base = @ptrFromInt(new_base);
            w.lo = std.math.cast(i64, @as(i128, self.lo) - byte_off) orelse return Error.InvalidShape;
            w.hi = std.math.cast(i64, @as(i128, self.hi) - byte_off) orelse return Error.InvalidShape;
        }
        var expect: i64 = 1;
        w.row_contiguous = true;
        var d = self.ndim;
        while (d > 0) {
            d -= 1;
            w.shape[d] = sw[d];
            if (sw[d] != 1 and w.strides[d] != expect) w.row_contiguous = false;
            expect *%= sw[d];
        }
        return w;
    }

    pub inline fn shapeSlice(self: *const HostView) []const i64 {
        return self.shape[0..self.ndim];
    }

    pub inline fn stridesSlice(self: *const HostView) []const i64 {
        return self.strides[0..self.ndim];
    }

    /// Signed element offset of row-major element `flat`.
    pub fn flatOffset(self: *const HostView, flat: usize) i64 {
        std.debug.assert(flat < self.count);
        if (self.row_contiguous) return @intCast(flat);
        var rem = flat;
        var off: i64 = 0;
        var d = self.ndim;
        while (d > 0) {
            d -= 1;
            const dim: usize = @intCast(self.shape[d]);
            const coord = rem % dim;
            rem /= dim;
            off += @as(i64, @intCast(coord)) * self.strides[d];
        }
        return off;
    }

    /// Signed element offset of the element at `coords` (one per dimension, each in range).
    pub fn coordOffset(self: *const HostView, coords: []const i64) i64 {
        std.debug.assert(coords.len == self.ndim);
        var off: i64 = 0;
        for (0..self.ndim) |d| {
            std.debug.assert(coords[d] >= 0 and coords[d] < self.shape[d]);
            off += coords[d] * self.strides[d];
        }
        return off;
    }

    fn bytesAtOffset(self: *const HostView, elem_off: i64) [*]u8 {
        const b = elem_off * @as(i64, @intCast(self.elem_bytes));
        std.debug.assert(self.count == 0 or (b >= self.lo and b + @as(i64, @intCast(self.elem_bytes)) <= self.hi));
        const addr: usize = if (b >= 0) @intFromPtr(self.base) + @as(usize, @intCast(b)) else @intFromPtr(self.base) - @as(usize, @intCast(-b));
        return @ptrFromInt(addr);
    }

    /// Bytes of row-major element `flat`.
    pub inline fn bytes(self: *const HostView, flat: usize) [*]u8 {
        return self.bytesAtOffset(self.flatOffset(flat));
    }

    /// Bytes of the element at `coords`.
    pub inline fn bytesAt(self: *const HostView, coords: []const i64) [*]u8 {
        return self.bytesAtOffset(self.coordOffset(coords));
    }

    pub inline fn ptr(self: *const HostView, comptime T: type, flat: usize) *T {
        std.debug.assert(@sizeOf(T) == self.elem_bytes);
        return @ptrCast(@alignCast(self.bytes(flat)));
    }

    pub inline fn get(self: *const HostView, comptime T: type, flat: usize) T {
        return self.ptr(T, flat).*;
    }

    pub inline fn set(self: *const HostView, comptime T: type, flat: usize, v: T) void {
        self.ptr(T, flat).* = v;
    }

    pub inline fn getAt(self: *const HostView, comptime T: type, coords: []const i64) T {
        std.debug.assert(@sizeOf(T) == self.elem_bytes);
        return @as(*const T, @ptrCast(@alignCast(self.bytesAt(coords)))).*;
    }

    pub inline fn setAt(self: *const HostView, comptime T: type, coords: []const i64, v: T) void {
        std.debug.assert(@sizeOf(T) == self.elem_bytes);
        @as(*T, @ptrCast(@alignCast(self.bytesAt(coords)))).* = v;
    }

    /// The elements as one slice in row-major order, when the view is row-contiguous.
    pub fn contiguous(self: *const HostView, comptime T: type) ?[]T {
        std.debug.assert(@sizeOf(T) == self.elem_bytes);
        if (!self.row_contiguous) return null;
        if (self.count == 0) return &.{};
        const p: [*]T = @ptrCast(@alignCast(self.base));
        return p[0..self.count];
    }

    /// The 1-D line through `coords` along `axis` (`coords[axis]` is ignored).
    pub fn line(self: *const HostView, coords: []const i64, axis: usize) Line {
        std.debug.assert(axis < self.ndim);
        var c: [MAX_DIMS]i64 = @splat(0);
        @memcpy(c[0..self.ndim], coords[0..self.ndim]);
        c[axis] = 0;
        return .{
            .view = self,
            .start = self.coordOffset(c[0..self.ndim]),
            .stride = self.strides[axis],
            .len = @intCast(self.shape[axis]),
        };
    }

    /// The number of 1-D lines along `axis`: the product of the other dimensions.
    pub fn lineCount(self: *const HostView, axis: usize) usize {
        std.debug.assert(axis < self.ndim);
        var n: usize = 1;
        for (0..self.ndim) |d| {
            if (d != axis) n *= @intCast(self.shape[d]);
        }
        return n;
    }

    /// Line `outer` along `axis`, counting the other dimensions in row-major order (the order of
    /// stock pocketfft's `multi_iter`).
    pub fn lineAt(self: *const HostView, axis: usize, outer: usize) Line {
        std.debug.assert(axis < self.ndim);
        var c: [MAX_DIMS]i64 = @splat(0);
        var rem = outer;
        var d = self.ndim;
        while (d > 0) {
            d -= 1;
            if (d == axis) continue;
            const dim: usize = @intCast(self.shape[d]);
            c[d] = @intCast(rem % dim);
            rem /= dim;
        }
        std.debug.assert(rem == 0);
        return self.line(c[0..self.ndim], axis);
    }

    /// The prefix block of row-major outer index `outer` over the first `k` dimensions: a pointer
    /// to its first element. The caller walks the remaining dimensions, which `init` covered.
    pub fn outerBytes(self: *const HostView, k: usize, outer: usize) [*]u8 {
        std.debug.assert(k <= self.ndim);
        var rem = outer;
        var off: i64 = 0;
        var d = k;
        while (d > 0) {
            d -= 1;
            const dim: usize = @intCast(self.shape[d]);
            off += @as(i64, @intCast(rem % dim)) * self.strides[d];
            rem /= dim;
        }
        std.debug.assert(rem == 0);
        return self.bytesAtOffset(off);
    }

    /// Row-major coordinates of `flat`.
    pub fn coordsOf(self: *const HostView, flat: usize, out: []i64) void {
        var rem = flat;
        var d = self.ndim;
        while (d > 0) {
            d -= 1;
            const dim: usize = @intCast(self.shape[d]);
            out[d] = @intCast(rem % dim);
            rem /= dim;
        }
    }

    /// Copies `src` into `dst` element by element in row-major order (same shape and element size).
    pub fn copy(dst: HostView, src: HostView) Error!void {
        if (dst.elem_bytes != src.elem_bytes or dst.ndim != src.ndim) return Error.InvalidShape;
        if (!std.mem.eql(i64, dst.shapeSlice(), src.shapeSlice())) return Error.InvalidShape;
        if (dst.count == 0) return;
        if (dst.row_contiguous and src.row_contiguous) {
            const n = dst.count * dst.elem_bytes;
            @memcpy(dst.base[0..n], src.base[0..n]);
            return;
        }
        const eb = dst.elem_bytes;
        var it_d = dst.iter();
        var it_s = src.iter();
        while (it_d.next()) |dp| {
            const sp = it_s.next().?;
            @memcpy(dp[0..eb], sp[0..eb]);
        }
    }

    /// Row-major iterator over element bytes, advancing offsets incrementally.
    pub fn iter(self: *const HostView) Iter {
        return .{ .view = self };
    }

    pub const Iter = struct {
        view: *const HostView,
        idx: usize = 0,
        off: i64 = 0,
        coords: [MAX_DIMS]i64 = @splat(0),

        pub fn next(it: *Iter) ?[*]u8 {
            const v = it.view;
            if (it.idx >= v.count) return null;
            const p = v.bytesAtOffset(it.off);
            it.idx += 1;
            if (it.idx < v.count) {
                var d = v.ndim;
                while (d > 0) {
                    d -= 1;
                    it.coords[d] += 1;
                    it.off += v.strides[d];
                    if (it.coords[d] < v.shape[d]) break;
                    it.off -= v.strides[d] * v.shape[d];
                    it.coords[d] = 0;
                }
            }
            return p;
        }
    };

    pub const Line = struct {
        view: *const HostView,
        start: i64,
        stride: i64,
        len: usize,

        pub inline fn bytes(l: Line, k: usize) [*]u8 {
            std.debug.assert(k < l.len);
            return l.view.bytesAtOffset(l.start + @as(i64, @intCast(k)) * l.stride);
        }

        pub inline fn get(l: Line, comptime T: type, k: usize) T {
            std.debug.assert(@sizeOf(T) == l.view.elem_bytes);
            return @as(*const T, @ptrCast(@alignCast(l.bytes(k)))).*;
        }

        pub inline fn set(l: Line, comptime T: type, k: usize, v: T) void {
            std.debug.assert(@sizeOf(T) == l.view.elem_bytes);
            @as(*T, @ptrCast(@alignCast(l.bytes(k)))).* = v;
        }
    };
};

test "HostView: reversed views read in order, refuse a reach outside the backing" {
    var data = [_]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
    const all: Backing = .{ .ptr = @ptrCast(&data), .len = @sizeOf(@TypeOf(data)) };
    const p: [*]const u8 = @ptrCast(&data);

    // [3,4] reversed along axis 0: base at row 2, stride -4.
    const rev0 = try HostView.init(p + 8 * 4, 4, &.{ 3, 4 }, &.{ -4, 1 }, all);
    const want0 = [_]u32{ 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3 };
    for (want0, 0..) |w, i| try std.testing.expectEqual(w, rev0.get(u32, i));
    var it = rev0.iter();
    var i: usize = 0;
    while (it.next()) |b| : (i += 1) try std.testing.expectEqual(want0[i], std.mem.readInt(u32, b[0..4], .little));
    try std.testing.expectEqual(@as(usize, 12), i);

    // Reversed along the last axis, then reversed again along axis 0 (a view of a view).
    const rev1 = try HostView.init(p + 3 * 4, 4, &.{ 3, 4 }, &.{ 4, -1 }, all);
    try std.testing.expectEqual(@as(u32, 3), rev1.get(u32, 0));
    try std.testing.expectEqual(@as(u32, 8), rev1.get(u32, 11));
    const rr = try HostView.init(p + 11 * 4, 4, &.{ 3, 4 }, &.{ -4, -1 }, all);
    try std.testing.expectEqual(@as(u32, 11), rr.get(u32, 0));
    try std.testing.expectEqual(@as(u32, 0), rr.get(u32, 11));
    try std.testing.expectEqual(@as(u32, 6), rr.getAt(u32, &.{ 1, 1 }));
    const ln = rr.line(&.{ 0, 2 }, 0);
    try std.testing.expectEqual(@as(u32, 9), ln.get(u32, 0));
    try std.testing.expectEqual(@as(u32, 1), ln.get(u32, 2));

    // A reach one element past either end of the backing is refused.
    try std.testing.expectError(Error.InvalidShape, HostView.init(p + 7 * 4, 4, &.{ 3, 4 }, &.{ -4, 1 }, all));
    try std.testing.expectError(Error.InvalidShape, HostView.init(p + 1 * 4, 4, &.{ 3, 4 }, &.{ 4, 1 }, all));

    // Copy a reversed view into a dense window of a larger output.
    var out: [20]u32 = @splat(0);
    const dst = try HostView.dense(@ptrCast(&out), 4, &.{ 4, 5 });
    const win = try dst.window(&.{ 1, 1 }, &.{ 3, 4 });
    try HostView.copy(win, rev0);
    try std.testing.expectEqual(@as(u32, 8), out[6]);
    try std.testing.expectEqual(@as(u32, 3), out[19]);
    try std.testing.expectEqual(@as(u32, 0), out[5]);
    try std.testing.expectError(Error.InvalidShape, dst.window(&.{ 2, 2 }, &.{ 3, 4 }));
}
