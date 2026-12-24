// SPDX-License-Identifier: Apache-2.0
//! 1-to-1 port of Stock MLX v0.33.0's `mlx/3rdparty/pocketfft.h` `sincos_2pibyn` and `cfftp<float>`
//! for bit-exact Rader (`b_q_fft`) and Bluestein (`w_q`) CPU constants and CPU-stream FFTs (#1369).

const std = @import("std");

pub const Complex = extern struct {
    r: f32,
    i: f32,

    pub inline fn add(a: Complex, b: Complex) Complex {
        @setFloatMode(.strict);
        return .{ .r = a.r + b.r, .i = a.i + b.i };
    }

    pub inline fn sub(a: Complex, b: Complex) Complex {
        @setFloatMode(.strict);
        return .{ .r = a.r - b.r, .i = a.i - b.i };
    }

    pub inline fn scale(a: Complex, s: f32) Complex {
        @setFloatMode(.strict);
        return .{ .r = a.r * s, .i = a.i * s };
    }
};

const Complex64 = struct {
    r: f64,
    i: f64,
};

inline fn pm(a: *Complex, b: *Complex, c: Complex, d: Complex) void {
    @setFloatMode(.strict);
    a.* = Complex.add(c, d);
    b.* = Complex.sub(c, d);
}

inline fn pmInplace(a: *Complex, b: *Complex) void {
    @setFloatMode(.strict);
    const t = a.*;
    a.* = Complex.add(t, b.*);
    b.* = Complex.sub(t, b.*);
}

inline fn specialMul(comptime fwd: bool, v1: Complex, v2: Complex) Complex {
    @setFloatMode(.strict);
    return if (fwd)
        .{
            .r = @mulAdd(f32, v1.r, v2.r, v1.i * v2.i),
            .i = @mulAdd(f32, v1.i, v2.r, -(v1.r * v2.i)),
        }
    else
        .{
            .r = @mulAdd(f32, v1.r, v2.r, -(v1.i * v2.i)),
            .i = @mulAdd(f32, v1.i, v2.r, v1.r * v2.i),
        };
}

inline fn rotX90(comptime fwd: bool, a: *Complex) void {
    @setFloatMode(.strict);
    const tmp = if (fwd) -a.r else a.r;
    a.r = if (fwd) a.i else -a.i;
    a.i = tmp;
}

inline fn rotX45(comptime fwd: bool, a: *Complex) void {
    @setFloatMode(.strict);
    const hsqt2: f32 = 0.707106781186547524400844362104849;
    const tmp = a.r;
    if (fwd) {
        a.r = hsqt2 * (a.r + a.i);
        a.i = hsqt2 * (a.i - tmp);
    } else {
        a.r = hsqt2 * (a.r - a.i);
        a.i = hsqt2 * (a.i + tmp);
    }
}

inline fn rotX135(comptime fwd: bool, a: *Complex) void {
    @setFloatMode(.strict);
    const hsqt2: f32 = 0.707106781186547524400844362104849;
    const tmp = a.r;
    if (fwd) {
        a.r = hsqt2 * (a.i - a.r);
        a.i = hsqt2 * (-tmp - a.i);
    } else {
        a.r = hsqt2 * (-a.r - a.i);
        a.i = hsqt2 * (tmp - a.i);
    }
}

/// Stock `pocketfft::sincos_2pibyn<float>` (`pocketfft.h:301-365`).
const SinCos2PiByN = struct {
    n: usize,
    mask: usize,
    shift: u6,
    v1: []Complex64,
    v2: []Complex64,

    fn calc(x_in: usize, n: usize, ang: f64) Complex64 {
        @setFloatMode(.strict);
        var x = x_in << 3;
        if (x < 4 * n) {
            if (x < 2 * n) {
                if (x < n) {
                    const a = @as(f64, @floatFromInt(x)) * ang;
                    return .{ .r = @cos(a), .i = @sin(a) };
                }
                const a = @as(f64, @floatFromInt(2 * n - x)) * ang;
                return .{ .r = @sin(a), .i = @cos(a) };
            } else {
                x -= 2 * n;
                if (x < n) {
                    const a = @as(f64, @floatFromInt(x)) * ang;
                    return .{ .r = -@sin(a), .i = @cos(a) };
                }
                const a = @as(f64, @floatFromInt(2 * n - x)) * ang;
                return .{ .r = -@cos(a), .i = @sin(a) };
            }
        } else {
            x = 8 * n - x;
            if (x < 2 * n) {
                if (x < n) {
                    const a = @as(f64, @floatFromInt(x)) * ang;
                    return .{ .r = @cos(a), .i = -@sin(a) };
                }
                const a = @as(f64, @floatFromInt(2 * n - x)) * ang;
                return .{ .r = @sin(a), .i = -@cos(a) };
            } else {
                x -= 2 * n;
                if (x < n) {
                    const a = @as(f64, @floatFromInt(x)) * ang;
                    return .{ .r = -@sin(a), .i = -@cos(a) };
                }
                const a = @as(f64, @floatFromInt(2 * n - x)) * ang;
                return .{ .r = -@cos(a), .i = -@sin(a) };
            }
        }
    }

    fn init(allocator: std.mem.Allocator, n: usize) !SinCos2PiByN {
        @setFloatMode(.strict);
        const pi: f64 = 3.141592653589793238462643383279502884197;
        const ang: f64 = (0.25 * pi) / @as(f64, @floatFromInt(n));
        const nval: usize = (n + 2) / 2;
        var shift: u6 = 1;
        while ((@as(usize, 1) << shift) * (@as(usize, 1) << shift) < nval) : (shift += 1) {}
        const mask: usize = (@as(usize, 1) << shift) - 1;
        const v1 = try allocator.alloc(Complex64, mask + 1);
        errdefer allocator.free(v1);
        v1[0] = .{ .r = 1.0, .i = 0.0 };
        for (1..v1.len) |i| v1[i] = calc(i, n, ang);
        const v2 = try allocator.alloc(Complex64, (nval + mask) / (mask + 1));
        v2[0] = .{ .r = 1.0, .i = 0.0 };
        for (1..v2.len) |i| v2[i] = calc(i * (mask + 1), n, ang);
        return .{ .n = n, .mask = mask, .shift = shift, .v1 = v1, .v2 = v2 };
    }

    fn deinit(self: *const SinCos2PiByN, allocator: std.mem.Allocator) void {
        allocator.free(self.v1);
        allocator.free(self.v2);
    }

    fn at(self: *const SinCos2PiByN, idx_in: usize) Complex {
        @setFloatMode(.strict);
        if (2 * idx_in <= self.n) {
            const x1 = self.v1[idx_in & self.mask];
            const x2 = self.v2[idx_in >> self.shift];
            return .{
                .r = @floatCast(@mulAdd(f64, x1.r, x2.r, -(x1.i * x2.i))),
                .i = @floatCast(@mulAdd(f64, x1.r, x2.i, x1.i * x2.r)),
            };
        }
        const idx = self.n - idx_in;
        const x1 = self.v1[idx & self.mask];
        const x2 = self.v2[idx >> self.shift];
        return .{
            .r = @floatCast(@mulAdd(f64, x1.r, x2.r, -(x1.i * x2.i))),
            .i = @floatCast(-@mulAdd(f64, x1.r, x2.i, x1.i * x2.r)),
        };
    }
};

const FctData = struct {
    fct: usize,
    tw_off: usize = 0,
    tws_off: usize = 0,
};

fn pass2(comptime fwd: bool, ido: usize, l1: usize, cc: []const Complex, ch: []Complex, wa: []const Complex) void {
    @setFloatMode(.strict);
    if (ido == 1) {
        for (0..l1) |k| {
            ch[k] = Complex.add(cc[2 * k], cc[1 + 2 * k]);
            ch[k + l1] = Complex.sub(cc[2 * k], cc[1 + 2 * k]);
        }
    } else {
        for (0..l1) |k| {
            ch[ido * k] = Complex.add(cc[ido * (2 * k)], cc[ido * (1 + 2 * k)]);
            ch[ido * (k + l1)] = Complex.sub(cc[ido * (2 * k)], cc[ido * (1 + 2 * k)]);
            for (1..ido) |i| {
                const c0 = cc[i + ido * (2 * k)];
                const c1 = cc[i + ido * (1 + 2 * k)];
                ch[i + ido * k] = Complex.add(c0, c1);
                ch[i + ido * (k + l1)] = specialMul(fwd, Complex.sub(c0, c1), wa[i - 1]);
            }
        }
    }
}

fn pass3(comptime fwd: bool, ido: usize, l1: usize, cc: []const Complex, ch: []Complex, wa: []const Complex) void {
    @setFloatMode(.strict);
    const tw1r: f32 = -0.5;
    const tw1i: f32 = (if (fwd) @as(f32, -1.0) else @as(f32, 1.0)) * @as(f32, 0.8660254037844386467637231707529362);

    for (0..l1) |k| {
        {
            const t0 = cc[ido * (3 * k)];
            var t1: Complex = undefined;
            var t2: Complex = undefined;
            pm(&t1, &t2, cc[ido * (1 + 3 * k)], cc[ido * (2 + 3 * k)]);
            ch[ido * k] = Complex.add(t0, t1);
            const ca = Complex{ .r = @mulAdd(f32, t1.r, tw1r, t0.r), .i = @mulAdd(f32, t1.i, tw1r, t0.i) };
            const cb = Complex{ .r = -t2.i * tw1i, .i = t2.r * tw1i };
            pm(&ch[ido * (k + l1)], &ch[ido * (k + 2 * l1)], ca, cb);
        }
        if (ido > 1) {
            for (1..ido) |i| {
                const t0 = cc[i + ido * (3 * k)];
                var t1: Complex = undefined;
                var t2: Complex = undefined;
                pm(&t1, &t2, cc[i + ido * (1 + 3 * k)], cc[i + ido * (2 + 3 * k)]);
                ch[i + ido * k] = Complex.add(t0, t1);
                const ca = Complex{ .r = @mulAdd(f32, t1.r, tw1r, t0.r), .i = @mulAdd(f32, t1.i, tw1r, t0.i) };
                const cb = Complex{ .r = -t2.i * tw1i, .i = t2.r * tw1i };
                ch[i + ido * (k + l1)] = specialMul(fwd, Complex.add(ca, cb), wa[i - 1]);
                ch[i + ido * (k + 2 * l1)] = specialMul(fwd, Complex.sub(ca, cb), wa[i - 1 + (ido - 1)]);
            }
        }
    }
}

fn pass4(comptime fwd: bool, ido: usize, l1: usize, cc: []const Complex, ch: []Complex, wa: []const Complex) void {
    @setFloatMode(.strict);
    for (0..l1) |k| {
        {
            var t1: Complex = undefined;
            var t2: Complex = undefined;
            var t3: Complex = undefined;
            var t4: Complex = undefined;
            pm(&t2, &t1, cc[ido * (4 * k)], cc[ido * (2 + 4 * k)]);
            pm(&t3, &t4, cc[ido * (1 + 4 * k)], cc[ido * (3 + 4 * k)]);
            rotX90(fwd, &t4);
            pm(&ch[ido * k], &ch[ido * (k + 2 * l1)], t2, t3);
            pm(&ch[ido * (k + l1)], &ch[ido * (k + 3 * l1)], t1, t4);
        }
        if (ido > 1) {
            for (1..ido) |i| {
                var t1: Complex = undefined;
                var t2: Complex = undefined;
                var t3: Complex = undefined;
                var t4: Complex = undefined;
                pm(&t2, &t1, cc[i + ido * (4 * k)], cc[i + ido * (2 + 4 * k)]);
                pm(&t3, &t4, cc[i + ido * (1 + 4 * k)], cc[i + ido * (3 + 4 * k)]);
                rotX90(fwd, &t4);
                ch[i + ido * k] = Complex.add(t2, t3);
                ch[i + ido * (k + l1)] = specialMul(fwd, Complex.add(t1, t4), wa[i - 1]);
                ch[i + ido * (k + 2 * l1)] = specialMul(fwd, Complex.sub(t2, t3), wa[i - 1 + (ido - 1)]);
                ch[i + ido * (k + 3 * l1)] = specialMul(fwd, Complex.sub(t1, t4), wa[i - 1 + 2 * (ido - 1)]);
            }
        }
    }
}

fn pass5(comptime fwd: bool, ido: usize, l1: usize, cc: []const Complex, ch: []Complex, wa: []const Complex) void {
    @setFloatMode(.strict);
    const tw1r: f32 = 0.3090169943749474241022934171828191;
    const tw1i: f32 = (if (fwd) @as(f32, -1.0) else @as(f32, 1.0)) * @as(f32, 0.9510565162951535721164393333793821);
    const tw2r: f32 = -0.8090169943749474241022934171828191;
    const tw2i: f32 = (if (fwd) @as(f32, -1.0) else @as(f32, 1.0)) * @as(f32, 0.5877852522924731291687059546390728);

    for (0..l1) |k| {
        {
            const t0 = cc[ido * (5 * k)];
            var t1: Complex = undefined;
            var t2: Complex = undefined;
            var t3: Complex = undefined;
            var t4: Complex = undefined;
            pm(&t1, &t4, cc[ido * (1 + 5 * k)], cc[ido * (4 + 5 * k)]);
            pm(&t2, &t3, cc[ido * (2 + 5 * k)], cc[ido * (3 + 5 * k)]);
            ch[ido * k] = .{ .r = t0.r + t1.r + t2.r, .i = t0.i + t1.i + t2.i };
            {
                const ca = Complex{
                    .r = @mulAdd(f32, tw2r, t2.r, @mulAdd(f32, tw1r, t1.r, t0.r)),
                    .i = @mulAdd(f32, tw2r, t2.i, @mulAdd(f32, tw1r, t1.i, t0.i)),
                };
                const cb = Complex{
                    .r = -@mulAdd(f32, tw1i, t4.i, tw2i * t3.i),
                    .i = @mulAdd(f32, tw1i, t4.r, tw2i * t3.r),
                };
                pm(&ch[ido * (k + 1 * l1)], &ch[ido * (k + 4 * l1)], ca, cb);
            }
            {
                const ca = Complex{
                    .r = @mulAdd(f32, tw1r, t2.r, @mulAdd(f32, tw2r, t1.r, t0.r)),
                    .i = @mulAdd(f32, tw1r, t2.i, @mulAdd(f32, tw2r, t1.i, t0.i)),
                };
                const cb = Complex{
                    .r = -@mulAdd(f32, tw2i, t4.i, -(tw1i * t3.i)),
                    .i = @mulAdd(f32, tw2i, t4.r, -(tw1i * t3.r)),
                };
                pm(&ch[ido * (k + 2 * l1)], &ch[ido * (k + 3 * l1)], ca, cb);
            }
        }
        if (ido > 1) {
            for (1..ido) |i| {
                const t0 = cc[i + ido * (5 * k)];
                var t1: Complex = undefined;
                var t2: Complex = undefined;
                var t3: Complex = undefined;
                var t4: Complex = undefined;
                pm(&t1, &t4, cc[i + ido * (1 + 5 * k)], cc[i + ido * (4 + 5 * k)]);
                pm(&t2, &t3, cc[i + ido * (2 + 5 * k)], cc[i + ido * (3 + 5 * k)]);
                ch[i + ido * k] = .{ .r = t0.r + t1.r + t2.r, .i = t0.i + t1.i + t2.i };
                {
                    const ca = Complex{
                        .r = @mulAdd(f32, tw2r, t2.r, @mulAdd(f32, tw1r, t1.r, t0.r)),
                        .i = @mulAdd(f32, tw2r, t2.i, @mulAdd(f32, tw1r, t1.i, t0.i)),
                    };
                    const cb = Complex{
                        .r = -@mulAdd(f32, tw1i, t4.i, tw2i * t3.i),
                        .i = @mulAdd(f32, tw1i, t4.r, tw2i * t3.r),
                    };
                    ch[i + ido * (k + 1 * l1)] = specialMul(fwd, Complex.add(ca, cb), wa[i - 1]);
                    ch[i + ido * (k + 4 * l1)] = specialMul(fwd, Complex.sub(ca, cb), wa[i - 1 + 3 * (ido - 1)]);
                }
                {
                    const ca = Complex{
                        .r = @mulAdd(f32, tw1r, t2.r, @mulAdd(f32, tw2r, t1.r, t0.r)),
                        .i = @mulAdd(f32, tw1r, t2.i, @mulAdd(f32, tw2r, t1.i, t0.i)),
                    };
                    const cb = Complex{
                        .r = -@mulAdd(f32, tw2i, t4.i, -(tw1i * t3.i)),
                        .i = @mulAdd(f32, tw2i, t4.r, -(tw1i * t3.r)),
                    };
                    ch[i + ido * (k + 2 * l1)] = specialMul(fwd, Complex.add(ca, cb), wa[i - 1 + 1 * (ido - 1)]);
                    ch[i + ido * (k + 3 * l1)] = specialMul(fwd, Complex.sub(ca, cb), wa[i - 1 + 2 * (ido - 1)]);
                }
            }
        }
    }
}

fn pass7(comptime fwd: bool, ido: usize, l1: usize, cc: []const Complex, ch: []Complex, wa: []const Complex) void {
    @setFloatMode(.strict);
    const tw1r: f32 = 0.6234898018587335305250048840042398;
    const tw1i: f32 = (if (fwd) @as(f32, -1.0) else @as(f32, 1.0)) * @as(f32, 0.7818314824680298087084445266740578);
    const tw2r: f32 = -0.2225209339563144042889025644967948;
    const tw2i: f32 = (if (fwd) @as(f32, -1.0) else @as(f32, 1.0)) * @as(f32, 0.9749279121818236070181316829939312);
    const tw3r: f32 = -0.9009688679024191262361023195074451;
    const tw3i: f32 = (if (fwd) @as(f32, -1.0) else @as(f32, 1.0)) * @as(f32, 0.433883739117558120475768332848359);

    const step = struct {
        inline fn pair(t1: Complex, t2: Complex, t3: Complex, t4: Complex, t5: Complex, t6: Complex, t7: Complex, x1: f32, x2: f32, x3: f32, y1: f32, y2: f32, y3: f32, o1: *Complex, o2: *Complex) void {
            @setFloatMode(.strict);
            const ca = Complex{
                .r = @mulAdd(f32, x3, t4.r, @mulAdd(f32, x2, t3.r, @mulAdd(f32, x1, t2.r, t1.r))),
                .i = @mulAdd(f32, x3, t4.i, @mulAdd(f32, x2, t3.i, @mulAdd(f32, x1, t2.i, t1.i))),
            };
            const cb = Complex{
                .r = -@mulAdd(f32, y3, t5.i, @mulAdd(f32, y1, t7.i, y2 * t6.i)),
                .i = @mulAdd(f32, y3, t5.r, @mulAdd(f32, y1, t7.r, y2 * t6.r)),
            };
            pm(o1, o2, ca, cb);
        }
    }.pair;

    for (0..l1) |k| {
        {
            const t1 = cc[ido * (7 * k)];
            var t2: Complex = undefined;
            var t3: Complex = undefined;
            var t4: Complex = undefined;
            var t5: Complex = undefined;
            var t6: Complex = undefined;
            var t7: Complex = undefined;
            pm(&t2, &t7, cc[ido * (1 + 7 * k)], cc[ido * (6 + 7 * k)]);
            pm(&t3, &t6, cc[ido * (2 + 7 * k)], cc[ido * (5 + 7 * k)]);
            pm(&t4, &t5, cc[ido * (3 + 7 * k)], cc[ido * (4 + 7 * k)]);
            ch[ido * k] = .{ .r = t1.r + t2.r + t3.r + t4.r, .i = t1.i + t2.i + t3.i + t4.i };
            step(t1, t2, t3, t4, t5, t6, t7, tw1r, tw2r, tw3r, tw1i, tw2i, tw3i, &ch[ido * (k + 1 * l1)], &ch[ido * (k + 6 * l1)]);
            step(t1, t2, t3, t4, t5, t6, t7, tw2r, tw3r, tw1r, tw2i, -tw3i, -tw1i, &ch[ido * (k + 2 * l1)], &ch[ido * (k + 5 * l1)]);
            step(t1, t2, t3, t4, t5, t6, t7, tw3r, tw1r, tw2r, tw3i, -tw1i, tw2i, &ch[ido * (k + 3 * l1)], &ch[ido * (k + 4 * l1)]);
        }
        if (ido > 1) {
            for (1..ido) |i| {
                const t1 = cc[i + ido * (7 * k)];
                var t2: Complex = undefined;
                var t3: Complex = undefined;
                var t4: Complex = undefined;
                var t5: Complex = undefined;
                var t6: Complex = undefined;
                var t7: Complex = undefined;
                pm(&t2, &t7, cc[i + ido * (1 + 7 * k)], cc[i + ido * (6 + 7 * k)]);
                pm(&t3, &t6, cc[i + ido * (2 + 7 * k)], cc[i + ido * (5 + 7 * k)]);
                pm(&t4, &t5, cc[i + ido * (3 + 7 * k)], cc[i + ido * (4 + 7 * k)]);
                ch[i + ido * k] = .{ .r = t1.r + t2.r + t3.r + t4.r, .i = t1.i + t2.i + t3.i + t4.i };
                var da: Complex = undefined;
                var db: Complex = undefined;
                step(t1, t2, t3, t4, t5, t6, t7, tw1r, tw2r, tw3r, tw1i, tw2i, tw3i, &da, &db);
                ch[i + ido * (k + 1 * l1)] = specialMul(fwd, da, wa[i - 1 + 0 * (ido - 1)]);
                ch[i + ido * (k + 6 * l1)] = specialMul(fwd, db, wa[i - 1 + 5 * (ido - 1)]);
                step(t1, t2, t3, t4, t5, t6, t7, tw2r, tw3r, tw1r, tw2i, -tw3i, -tw1i, &da, &db);
                ch[i + ido * (k + 2 * l1)] = specialMul(fwd, da, wa[i - 1 + 1 * (ido - 1)]);
                ch[i + ido * (k + 5 * l1)] = specialMul(fwd, db, wa[i - 1 + 4 * (ido - 1)]);
                step(t1, t2, t3, t4, t5, t6, t7, tw3r, tw1r, tw2r, tw3i, -tw1i, tw2i, &da, &db);
                ch[i + ido * (k + 3 * l1)] = specialMul(fwd, da, wa[i - 1 + 2 * (ido - 1)]);
                ch[i + ido * (k + 4 * l1)] = specialMul(fwd, db, wa[i - 1 + 3 * (ido - 1)]);
            }
        }
    }
}

fn pass8(comptime fwd: bool, ido: usize, l1: usize, cc: []const Complex, ch: []Complex, wa: []const Complex) void {
    @setFloatMode(.strict);
    for (0..l1) |k| {
        {
            var a0: Complex = undefined;
            var a1: Complex = undefined;
            var a2: Complex = undefined;
            var a3: Complex = undefined;
            var a4: Complex = undefined;
            var a5: Complex = undefined;
            var a6: Complex = undefined;
            var a7: Complex = undefined;
            pm(&a1, &a5, cc[ido * (1 + 8 * k)], cc[ido * (5 + 8 * k)]);
            pm(&a3, &a7, cc[ido * (3 + 8 * k)], cc[ido * (7 + 8 * k)]);
            pmInplace(&a1, &a3);
            rotX90(fwd, &a3);
            rotX90(fwd, &a7);
            pmInplace(&a5, &a7);
            rotX45(fwd, &a5);
            rotX135(fwd, &a7);
            pm(&a0, &a4, cc[ido * (0 + 8 * k)], cc[ido * (4 + 8 * k)]);
            pm(&a2, &a6, cc[ido * (2 + 8 * k)], cc[ido * (6 + 8 * k)]);
            pm(&ch[ido * (k + 0 * l1)], &ch[ido * (k + 4 * l1)], Complex.add(a0, a2), a1);
            pm(&ch[ido * (k + 2 * l1)], &ch[ido * (k + 6 * l1)], Complex.sub(a0, a2), a3);
            rotX90(fwd, &a6);
            pm(&ch[ido * (k + 1 * l1)], &ch[ido * (k + 5 * l1)], Complex.add(a4, a6), a5);
            pm(&ch[ido * (k + 3 * l1)], &ch[ido * (k + 7 * l1)], Complex.sub(a4, a6), a7);
        }
        if (ido > 1) {
            for (1..ido) |i| {
                var a0: Complex = undefined;
                var a1: Complex = undefined;
                var a2: Complex = undefined;
                var a3: Complex = undefined;
                var a4: Complex = undefined;
                var a5: Complex = undefined;
                var a6: Complex = undefined;
                var a7: Complex = undefined;
                pm(&a1, &a5, cc[i + ido * (1 + 8 * k)], cc[i + ido * (5 + 8 * k)]);
                pm(&a3, &a7, cc[i + ido * (3 + 8 * k)], cc[i + ido * (7 + 8 * k)]);
                rotX90(fwd, &a7);
                pmInplace(&a1, &a3);
                rotX90(fwd, &a3);
                pmInplace(&a5, &a7);
                rotX45(fwd, &a5);
                rotX135(fwd, &a7);
                pm(&a0, &a4, cc[i + ido * (0 + 8 * k)], cc[i + ido * (4 + 8 * k)]);
                pm(&a2, &a6, cc[i + ido * (2 + 8 * k)], cc[i + ido * (6 + 8 * k)]);
                pmInplace(&a0, &a2);
                ch[i + ido * (k + 0 * l1)] = Complex.add(a0, a1);
                ch[i + ido * (k + 4 * l1)] = specialMul(fwd, Complex.sub(a0, a1), wa[i - 1 + 3 * (ido - 1)]);
                ch[i + ido * (k + 2 * l1)] = specialMul(fwd, Complex.add(a2, a3), wa[i - 1 + 1 * (ido - 1)]);
                ch[i + ido * (k + 6 * l1)] = specialMul(fwd, Complex.sub(a2, a3), wa[i - 1 + 5 * (ido - 1)]);
                rotX90(fwd, &a6);
                pmInplace(&a4, &a6);
                ch[i + ido * (k + 1 * l1)] = specialMul(fwd, Complex.add(a4, a5), wa[i - 1 + 0 * (ido - 1)]);
                ch[i + ido * (k + 5 * l1)] = specialMul(fwd, Complex.sub(a4, a5), wa[i - 1 + 4 * (ido - 1)]);
                ch[i + ido * (k + 3 * l1)] = specialMul(fwd, Complex.add(a6, a7), wa[i - 1 + 2 * (ido - 1)]);
                ch[i + ido * (k + 7 * l1)] = specialMul(fwd, Complex.sub(a6, a7), wa[i - 1 + 6 * (ido - 1)]);
            }
        }
    }
}

fn pass11(comptime fwd: bool, ido: usize, l1: usize, cc: []const Complex, ch: []Complex, wa: []const Complex) void {
    @setFloatMode(.strict);
    const sgn: f32 = if (fwd) -1.0 else 1.0;
    const tw1r: f32 = 0.8412535328311811688618116489193677;
    const tw1i: f32 = sgn * @as(f32, 0.5406408174555975821076359543186917);
    const tw2r: f32 = 0.4154150130018864255292741492296232;
    const tw2i: f32 = sgn * @as(f32, 0.9096319953545183714117153830790285);
    const tw3r: f32 = -0.1423148382732851404437926686163697;
    const tw3i: f32 = sgn * @as(f32, 0.9898214418809327323760920377767188);
    const tw4r: f32 = -0.6548607339452850640569250724662936;
    const tw4i: f32 = sgn * @as(f32, 0.7557495743542582837740358439723444);
    const tw5r: f32 = -0.9594929736144973898903680570663277;
    const tw5i: f32 = sgn * @as(f32, 0.2817325568414296977114179153466169);

    const step = struct {
        inline fn pair(
            t: [11]Complex,
            x1: f32, x2: f32, x3: f32, x4: f32, x5: f32,
            y1: f32, y2: f32, y3: f32, y4: f32, y5: f32,
            o1: *Complex, o2: *Complex,
        ) void {
            @setFloatMode(.strict);
            // Match Clang `-O3` on `pocketfft.h:1231`: `ca` uses operator+/operator* (no FMA);
            // `cb` uses FMA starting from `y1 * t11 + (y2 * t10)`.
            const ca = Complex.add(
                Complex.add(
                    Complex.add(
                        Complex.add(
                            Complex.add(t[0], Complex.scale(t[1], x1)),
                            Complex.scale(t[2], x2),
                        ),
                        Complex.scale(t[3], x3),
                    ),
                    Complex.scale(t[4], x4),
                ),
                Complex.scale(t[5], x5),
            );
            const cb = Complex{
                .r = -@mulAdd(f32, y5, t[6].i, @mulAdd(f32, y4, t[7].i, @mulAdd(f32, y3, t[8].i, @mulAdd(f32, y1, t[10].i, y2 * t[9].i)))),
                .i = @mulAdd(f32, y5, t[6].r, @mulAdd(f32, y4, t[7].r, @mulAdd(f32, y3, t[8].r, @mulAdd(f32, y1, t[10].r, y2 * t[9].r)))),
            };
            pm(o1, o2, ca, cb);
        }
    }.pair;

    for (0..l1) |k| {
        {
            var t: [11]Complex = undefined;
            t[0] = cc[ido * (11 * k)];
            pm(&t[1], &t[10], cc[ido * (1 + 11 * k)], cc[ido * (10 + 11 * k)]);
            pm(&t[2], &t[9], cc[ido * (2 + 11 * k)], cc[ido * (9 + 11 * k)]);
            pm(&t[3], &t[8], cc[ido * (3 + 11 * k)], cc[ido * (8 + 11 * k)]);
            pm(&t[4], &t[7], cc[ido * (4 + 11 * k)], cc[ido * (7 + 11 * k)]);
            pm(&t[5], &t[6], cc[ido * (5 + 11 * k)], cc[ido * (6 + 11 * k)]);
            ch[ido * k] = .{
                .r = t[0].r + t[1].r + t[2].r + t[3].r + t[4].r + t[5].r,
                .i = t[0].i + t[1].i + t[2].i + t[3].i + t[4].i + t[5].i,
            };
            step(t, tw1r, tw2r, tw3r, tw4r, tw5r, tw1i, tw2i, tw3i, tw4i, tw5i, &ch[ido * (k + 1 * l1)], &ch[ido * (k + 10 * l1)]);
            step(t, tw2r, tw4r, tw5r, tw3r, tw1r, tw2i, tw4i, -tw5i, -tw3i, -tw1i, &ch[ido * (k + 2 * l1)], &ch[ido * (k + 9 * l1)]);
            step(t, tw3r, tw5r, tw2r, tw1r, tw4r, tw3i, -tw5i, -tw2i, tw1i, tw4i, &ch[ido * (k + 3 * l1)], &ch[ido * (k + 8 * l1)]);
            step(t, tw4r, tw3r, tw1r, tw5r, tw2r, tw4i, -tw3i, tw1i, tw5i, -tw2i, &ch[ido * (k + 4 * l1)], &ch[ido * (k + 7 * l1)]);
            step(t, tw5r, tw1r, tw4r, tw2r, tw3r, tw5i, -tw1i, tw4i, -tw2i, tw3i, &ch[ido * (k + 5 * l1)], &ch[ido * (k + 6 * l1)]);
        }
        if (ido > 1) {
            for (1..ido) |i| {
                var t: [11]Complex = undefined;
                t[0] = cc[i + ido * (11 * k)];
                pm(&t[1], &t[10], cc[i + ido * (1 + 11 * k)], cc[i + ido * (10 + 11 * k)]);
                pm(&t[2], &t[9], cc[i + ido * (2 + 11 * k)], cc[i + ido * (9 + 11 * k)]);
                pm(&t[3], &t[8], cc[i + ido * (3 + 11 * k)], cc[i + ido * (8 + 11 * k)]);
                pm(&t[4], &t[7], cc[i + ido * (4 + 11 * k)], cc[i + ido * (7 + 11 * k)]);
                pm(&t[5], &t[6], cc[i + ido * (5 + 11 * k)], cc[i + ido * (6 + 11 * k)]);
                ch[i + ido * k] = .{
                    .r = t[0].r + t[1].r + t[2].r + t[3].r + t[4].r + t[5].r,
                    .i = t[0].i + t[1].i + t[2].i + t[3].i + t[4].i + t[5].i,
                };
                var da: Complex = undefined;
                var db: Complex = undefined;
                step(t, tw1r, tw2r, tw3r, tw4r, tw5r, tw1i, tw2i, tw3i, tw4i, tw5i, &da, &db);
                ch[i + ido * (k + 1 * l1)] = specialMul(fwd, da, wa[i - 1 + 0 * (ido - 1)]);
                ch[i + ido * (k + 10 * l1)] = specialMul(fwd, db, wa[i - 1 + 9 * (ido - 1)]);
                step(t, tw2r, tw4r, tw5r, tw3r, tw1r, tw2i, tw4i, -tw5i, -tw3i, -tw1i, &da, &db);
                ch[i + ido * (k + 2 * l1)] = specialMul(fwd, da, wa[i - 1 + 1 * (ido - 1)]);
                ch[i + ido * (k + 9 * l1)] = specialMul(fwd, db, wa[i - 1 + 8 * (ido - 1)]);
                step(t, tw3r, tw5r, tw2r, tw1r, tw4r, tw3i, -tw5i, -tw2i, tw1i, tw4i, &da, &db);
                ch[i + ido * (k + 3 * l1)] = specialMul(fwd, da, wa[i - 1 + 2 * (ido - 1)]);
                ch[i + ido * (k + 8 * l1)] = specialMul(fwd, db, wa[i - 1 + 7 * (ido - 1)]);
                step(t, tw4r, tw3r, tw1r, tw5r, tw2r, tw4i, -tw3i, tw1i, tw5i, -tw2i, &da, &db);
                ch[i + ido * (k + 4 * l1)] = specialMul(fwd, da, wa[i - 1 + 3 * (ido - 1)]);
                ch[i + ido * (k + 7 * l1)] = specialMul(fwd, db, wa[i - 1 + 6 * (ido - 1)]);
                step(t, tw5r, tw1r, tw4r, tw2r, tw3r, tw5i, -tw1i, tw4i, -tw2i, tw3i, &da, &db);
                ch[i + ido * (k + 5 * l1)] = specialMul(fwd, da, wa[i - 1 + 4 * (ido - 1)]);
                ch[i + ido * (k + 6 * l1)] = specialMul(fwd, db, wa[i - 1 + 5 * (ido - 1)]);
            }
        }
    }
}

fn passg(
    comptime fwd: bool,
    allocator: std.mem.Allocator,
    ido: usize,
    ip: usize,
    l1: usize,
    cc: []Complex,
    ch: []Complex,
    wa: []const Complex,
    csarr: []const Complex,
) !void {
    @setFloatMode(.strict);
    const cdim = ip;
    const ipph = (ip + 1) / 2;
    const idl1 = ido * l1;

    const wal = try allocator.alloc(Complex, ip);
    defer allocator.free(wal);
    wal[0] = .{ .r = 1.0, .i = 0.0 };
    for (1..ip) |i| wal[i] = .{ .r = csarr[i].r, .i = if (fwd) -csarr[i].i else csarr[i].i };

    for (0..l1) |k| {
        for (0..ido) |i| ch[i + ido * k] = cc[i + ido * (cdim * k)];
    }
    var j: usize = 1;
    var jc: usize = ip - 1;
    while (j < ipph) : ({
        j += 1;
        jc -= 1;
    }) {
        for (0..l1) |k| {
            for (0..ido) |i| {
                pm(&ch[i + ido * (k + l1 * j)], &ch[i + ido * (k + l1 * jc)], cc[i + ido * (j + cdim * k)], cc[i + ido * (jc + cdim * k)]);
            }
        }
    }
    for (0..l1) |k| {
        for (0..ido) |i| {
            var tmp = ch[i + ido * k];
            for (1..ipph) |jj| tmp = Complex.add(tmp, ch[i + ido * (k + l1 * jj)]);
            cc[i + ido * k] = tmp;
        }
    }

    var l: usize = 1;
    var lc: usize = ip - 1;
    while (l < ipph) : ({
        l += 1;
        lc -= 1;
    }) {
        for (0..idl1) |ik| {
            cc[ik + idl1 * l].r = @mulAdd(f32, wal[2 * l].r, ch[ik + idl1 * 2].r, @mulAdd(f32, wal[l].r, ch[ik + idl1].r, ch[ik].r));
            cc[ik + idl1 * l].i = @mulAdd(f32, wal[2 * l].r, ch[ik + idl1 * 2].i, @mulAdd(f32, wal[l].r, ch[ik + idl1].i, ch[ik].i));
            cc[ik + idl1 * lc].r = -@mulAdd(f32, wal[l].i, ch[ik + idl1 * (ip - 1)].i, wal[2 * l].i * ch[ik + idl1 * (ip - 2)].i);
            cc[ik + idl1 * lc].i = @mulAdd(f32, wal[l].i, ch[ik + idl1 * (ip - 1)].r, wal[2 * l].i * ch[ik + idl1 * (ip - 2)].r);
        }
        var iwal: usize = 2 * l;
        var jj: usize = 3;
        var jjc: usize = ip - 3;
        while (jj + 1 < ipph) : ({
            jj += 2;
            jjc -= 2;
        }) {
            iwal += l;
            if (iwal > ip) iwal -= ip;
            const xwal = wal[iwal];
            iwal += l;
            if (iwal > ip) iwal -= ip;
            const xwal2 = wal[iwal];
            for (0..idl1) |ik| {
                cc[ik + idl1 * l].r += @mulAdd(f32, ch[ik + idl1 * jj].r, xwal.r, ch[ik + idl1 * (jj + 1)].r * xwal2.r);
                cc[ik + idl1 * l].i += @mulAdd(f32, ch[ik + idl1 * jj].i, xwal.r, ch[ik + idl1 * (jj + 1)].i * xwal2.r);
                cc[ik + idl1 * lc].r -= @mulAdd(f32, ch[ik + idl1 * jjc].i, xwal.i, ch[ik + idl1 * (jjc - 1)].i * xwal2.i);
                cc[ik + idl1 * lc].i += @mulAdd(f32, ch[ik + idl1 * jjc].r, xwal.i, ch[ik + idl1 * (jjc - 1)].r * xwal2.i);
            }
        }
        while (jj < ipph) : ({
            jj += 1;
            jjc -= 1;
        }) {
            iwal += l;
            if (iwal > ip) iwal -= ip;
            const xwal = wal[iwal];
            for (0..idl1) |ik| {
                cc[ik + idl1 * l].r = @mulAdd(f32, ch[ik + idl1 * jj].r, xwal.r, cc[ik + idl1 * l].r);
                cc[ik + idl1 * l].i = @mulAdd(f32, ch[ik + idl1 * jj].i, xwal.r, cc[ik + idl1 * l].i);
                cc[ik + idl1 * lc].r = @mulAdd(f32, -ch[ik + idl1 * jjc].i, xwal.i, cc[ik + idl1 * lc].r);
                cc[ik + idl1 * lc].i = @mulAdd(f32, ch[ik + idl1 * jjc].r, xwal.i, cc[ik + idl1 * lc].i);
            }
        }
    }

    if (ido == 1) {
        j = 1;
        jc = ip - 1;
        while (j < ipph) : ({
            j += 1;
            jc -= 1;
        }) {
            for (0..idl1) |ik| {
                const t1 = cc[ik + idl1 * j];
                const t2 = cc[ik + idl1 * jc];
                pm(&cc[ik + idl1 * j], &cc[ik + idl1 * jc], t1, t2);
            }
        }
    } else {
        j = 1;
        jc = ip - 1;
        while (j < ipph) : ({
            j += 1;
            jc -= 1;
        }) {
            for (0..l1) |k| {
                const t1 = cc[ido * (k + l1 * j)];
                const t2 = cc[ido * (k + l1 * jc)];
                pm(&cc[ido * (k + l1 * j)], &cc[ido * (k + l1 * jc)], t1, t2);
                for (1..ido) |i| {
                    var x1: Complex = undefined;
                    var x2: Complex = undefined;
                    pm(&x1, &x2, cc[i + ido * (k + l1 * j)], cc[i + ido * (k + l1 * jc)]);
                    const idij1 = (j - 1) * (ido - 1) + i - 1;
                    cc[i + ido * (k + l1 * j)] = specialMul(fwd, x1, wa[idij1]);
                    const idij2 = (jc - 1) * (ido - 1) + i - 1;
                    cc[i + ido * (k + l1 * jc)] = specialMul(fwd, x2, wa[idij2]);
                }
            }
        }
    }
}

/// 1D complex-to-complex FFT matching `pocketfft::cfftp<float>::exec` (`pocketfft.h:826-1540`).
/// Performs an in-place transform on `c` of length `c.len` with scale `fct` and direction `fwd`.
pub fn c2c1dInplace(allocator: std.mem.Allocator, c: []Complex, fct: f32, fwd: bool) !void {
    @setFloatMode(.strict);
    const length = c.len;
    if (length == 0) return;
    if (length == 1) {
        if (fct != 1.0) c[0] = Complex.scale(c[0], fct);
        return;
    }

    // Factorize (exact pocketfft::cfftp::factorize order).
    var fact_buf: [64]FctData = undefined;
    var fact_len: usize = 0;
    var rem = length;
    while ((rem & 7) == 0) {
        fact_buf[fact_len] = .{ .fct = 8 };
        fact_len += 1;
        rem >>= 3;
    }
    while ((rem & 3) == 0) {
        fact_buf[fact_len] = .{ .fct = 4 };
        fact_len += 1;
        rem >>= 2;
    }
    if ((rem & 1) == 0) {
        rem >>= 1;
        fact_buf[fact_len] = .{ .fct = 2 };
        fact_len += 1;
        std.mem.swap(usize, &fact_buf[0].fct, &fact_buf[fact_len - 1].fct);
    }
    var divisor: usize = 3;
    while (divisor * divisor <= rem) : (divisor += 2) {
        while (rem % divisor == 0) {
            fact_buf[fact_len] = .{ .fct = divisor };
            fact_len += 1;
            rem /= divisor;
        }
    }
    if (rem > 1) {
        fact_buf[fact_len] = .{ .fct = rem };
        fact_len += 1;
    }
    const facts = fact_buf[0..fact_len];

    // Compute twiddle buffer size.
    var tw_size: usize = 0;
    {
        var l1: usize = 1;
        for (facts) |f| {
            const ip = f.fct;
            const ido = length / (l1 * ip);
            tw_size += (ip - 1) * (ido - 1);
            if (ip > 11) tw_size += ip;
            l1 *= ip;
        }
    }
    const mem = try allocator.alloc(Complex, tw_size);
    defer allocator.free(mem);

    var twiddle = try SinCos2PiByN.init(allocator, length);
    defer twiddle.deinit(allocator);
    {
        var l1: usize = 1;
        var memofs: usize = 0;
        for (facts) |*f| {
            const ip = f.fct;
            const ido = length / (l1 * ip);
            f.tw_off = memofs;
            memofs += (ip - 1) * (ido - 1);
            for (1..ip) |j| {
                for (1..ido) |i| {
                    mem[f.tw_off + (j - 1) * (ido - 1) + i - 1] = twiddle.at(j * l1 * i);
                }
            }
            if (ip > 11) {
                f.tws_off = memofs;
                memofs += ip;
                for (0..ip) |j| {
                    mem[f.tws_off + j] = twiddle.at(j * l1 * ido);
                }
            }
            l1 *= ip;
        }
    }

    const ch = try allocator.alloc(Complex, length);
    defer allocator.free(ch);
    var p1: []Complex = c;
    var p2: []Complex = ch;
    var l1: usize = 1;

    for (facts) |f| {
        const ip = f.fct;
        const l2 = ip * l1;
        const ido = length / l2;
        const tw = mem[f.tw_off..];
        if (fwd) {
            if (ip == 4) pass4(true, ido, l1, p1, p2, tw)
            else if (ip == 8) pass8(true, ido, l1, p1, p2, tw)
            else if (ip == 2) pass2(true, ido, l1, p1, p2, tw)
            else if (ip == 3) pass3(true, ido, l1, p1, p2, tw)
            else if (ip == 5) pass5(true, ido, l1, p1, p2, tw)
            else if (ip == 7) pass7(true, ido, l1, p1, p2, tw)
            else if (ip == 11) pass11(true, ido, l1, p1, p2, tw)
            else {
                try passg(true, allocator, ido, ip, l1, p1, p2, tw, mem[f.tws_off..]);
                std.mem.swap([]Complex, &p1, &p2);
            }
        } else {
            if (ip == 4) pass4(false, ido, l1, p1, p2, tw)
            else if (ip == 8) pass8(false, ido, l1, p1, p2, tw)
            else if (ip == 2) pass2(false, ido, l1, p1, p2, tw)
            else if (ip == 3) pass3(false, ido, l1, p1, p2, tw)
            else if (ip == 5) pass5(false, ido, l1, p1, p2, tw)
            else if (ip == 7) pass7(false, ido, l1, p1, p2, tw)
            else if (ip == 11) pass11(false, ido, l1, p1, p2, tw)
            else {
                try passg(false, allocator, ido, ip, l1, p1, p2, tw, mem[f.tws_off..]);
                std.mem.swap([]Complex, &p1, &p2);
            }
        }
        std.mem.swap([]Complex, &p1, &p2);
        l1 = l2;
    }

    if (p1.ptr != c.ptr) {
        if (fct != 1.0) {
            for (0..length) |i| c[i] = Complex.scale(p1[i], fct);
        } else {
            @memcpy(c, p1);
        }
    } else if (fct != 1.0) {
        for (0..length) |i| c[i] = Complex.scale(c[i], fct);
    }
}
