// SPDX-License-Identifier: Apache-2.0

//! The shared harness's cool gate, ported: before a measured request, wait until the hottest SoC die sensor reads
//! at most the target (40 C), checking every `interval_s` for at most `max_wait_s`.
//!
//! macOS reads the IOHIDEventSystem temperature sensors without sudo (usage page 0xff00, usage 5). Sensors whose
//! name holds "tdie" are used when any exist, else every sensor. A reading outside (0, 150) C is dropped.
//! Outcomes: `pass` (the run is measured), `timeout` (the run is measured and flagged), `noread` (no sensor ever gave a
//! reading: the gate did not run, so the run stops). Other systems have no reader yet and refuse.

const std = @import("std");
const builtin = @import("builtin");

pub const Outcome = enum { pass, timeout, noread };

pub const Reading = struct {
    max_c: f64,
    mean_c: f64,
    count: usize,
    kind: []const u8,
};

pub const GateResult = struct {
    outcome: Outcome,
    waited_s: f64,
    start: ?Reading,
    last: ?Reading,
};

pub const Error = error{UnsupportedPlatform};

/// One temperature per sensor name (the maximum over sensors that share a name).
pub const Sample = struct { name: []const u8, celsius: f64 };

/// The harness's summary: "tdie" sensors when any, else all. Null when there is no sensor.
pub fn summarize(samples: []const Sample) ?Reading {
    var die_n: usize = 0;
    for (samples) |s| {
        if (containsIgnoreCase(s.name, "tdie")) die_n += 1;
    }
    const use_die = die_n > 0;
    var n: usize = 0;
    var max: f64 = 0;
    var sum: f64 = 0;
    for (samples) |s| {
        if (use_die and !containsIgnoreCase(s.name, "tdie")) continue;
        if (n == 0 or s.celsius > max) max = s.celsius;
        sum += s.celsius;
        n += 1;
    }
    if (n == 0) return null;
    return .{ .max_c = max, .mean_c = sum / @as(f64, @floatFromInt(n)), .count = n, .kind = if (use_die) "tdie" else "all sensors" };
}

fn containsIgnoreCase(hay: []const u8, needle: []const u8) bool {
    if (needle.len > hay.len) return false;
    var i: usize = 0;
    while (i + needle.len <= hay.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(hay[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// The gate's decision loop, with the reader and the clock passed in so tests can drive it.
pub fn waitBelow(
    ctx: anytype,
    comptime readFn: fn (@TypeOf(ctx)) ?Reading,
    comptime nowFn: fn (@TypeOf(ctx)) f64,
    comptime sleepFn: fn (@TypeOf(ctx), f64) void,
    target_c: f64,
    max_wait_s: f64,
    interval_s: f64,
) GateResult {
    const t0 = nowFn(ctx);
    var cur = readFn(ctx);
    var start = cur;
    var last = cur;
    while (true) {
        if (cur) |r| {
            if (r.max_c <= target_c) return .{ .outcome = .pass, .waited_s = nowFn(ctx) - t0, .start = start, .last = r };
        }
        if (nowFn(ctx) - t0 >= max_wait_s) {
            return .{ .outcome = if (start == null) .noread else .timeout, .waited_s = nowFn(ctx) - t0, .start = start, .last = last };
        }
        sleepFn(ctx, interval_s);
        cur = readFn(ctx);
        if (cur) |r| {
            if (start == null) start = r;
            last = r;
        }
    }
}

const SystemCtx = struct { io: std.Io };

fn systemRead(ctx: SystemCtx) ?Reading {
    _ = ctx;
    // Room for every temperature service of the largest chips (an Ultra has well over 64).
    var buf: [256]Sample = undefined;
    var names: [256][128]u8 = undefined;
    const n = readDarwin(&buf, &names);
    return summarize(buf[0..n]);
}

fn systemNow(ctx: SystemCtx) f64 {
    const ns = std.Io.Clock.awake.now(ctx.io).nanoseconds;
    return @as(f64, @floatFromInt(ns)) / 1_000_000_000.0;
}

fn systemSleep(ctx: SystemCtx, s: f64) void {
    const ns: i96 = @intFromFloat(s * 1_000_000_000.0);
    ctx.io.sleep(.fromNanoseconds(ns), .awake) catch {};
}

/// Runs the gate on this machine's sensors.
pub fn gate(io: std.Io, target_c: f64, max_wait_s: f64, interval_s: f64) Error!GateResult {
    if (builtin.os.tag != .macos) return error.UnsupportedPlatform;
    const ctx: SystemCtx = .{ .io = io };
    return waitBelow(ctx, systemRead, systemNow, systemSleep, target_c, max_wait_s, interval_s);
}

/// One reading of every sensor now (for the progress line before the wait).
pub fn readNow() ?Reading {
    if (builtin.os.tag != .macos) return null;
    return systemRead(.{ .io = undefined });
}

// ---- macOS IOHIDEventSystem (the harness's soc_temp.py read_darwin)

const CFTypeRef = ?*anyopaque;
const CFIndex = isize;
const K_CF_STRING_ENCODING_UTF8: u32 = 0x08000100;
const K_CF_NUMBER_SINT32: c_int = 3;
const K_IOHID_EVENT_TYPE_TEMPERATURE: i64 = 15;
const K_IOHID_TEMPERATURE_FIELD: i32 = 15 << 16;

extern "c" fn CFStringCreateWithCString(alloc: CFTypeRef, s: [*:0]const u8, enc: u32) CFTypeRef;
extern "c" fn CFNumberCreate(alloc: CFTypeRef, t: c_int, v: *const anyopaque) CFTypeRef;
extern "c" fn IOServiceMatching(name: [*:0]const u8) CFTypeRef;
extern "c" fn CFDictionaryRemoveAllValues(d: CFTypeRef) void;
extern "c" fn CFDictionarySetValue(d: CFTypeRef, k: CFTypeRef, v: CFTypeRef) void;
extern "c" fn CFArrayGetCount(a: CFTypeRef) CFIndex;
extern "c" fn CFArrayGetValueAtIndex(a: CFTypeRef, i: CFIndex) CFTypeRef;
extern "c" fn CFStringGetCString(s: CFTypeRef, buf: [*]u8, len: CFIndex, enc: u32) bool;
extern "c" fn CFRelease(o: CFTypeRef) void;
extern "c" fn IOHIDEventSystemClientCreate(alloc: CFTypeRef) CFTypeRef;
extern "c" fn IOHIDEventSystemClientSetMatching(client: CFTypeRef, match: CFTypeRef) void;
extern "c" fn IOHIDEventSystemClientCopyServices(client: CFTypeRef) CFTypeRef;
extern "c" fn IOHIDServiceClientCopyProperty(svc: CFTypeRef, key: CFTypeRef) CFTypeRef;
extern "c" fn IOHIDServiceClientCopyEvent(svc: CFTypeRef, t: i64, options: i32, ts: i64) CFTypeRef;
extern "c" fn IOHIDEventGetFloatValue(ev: CFTypeRef, field: i32) f64;

fn readDarwin(out: []Sample, names: [][128]u8) usize {
    if (builtin.os.tag != .macos) return 0;
    const client = IOHIDEventSystemClientCreate(null) orelse return 0;
    defer CFRelease(client);
    // A mutable dictionary with the standard CF type callbacks (the harness builds the same one with
    // kCFTypeDictionary*CallBacks), emptied before the two usage keys go in.
    const match = IOServiceMatching("IOService") orelse return 0;
    defer CFRelease(match);
    CFDictionaryRemoveAllValues(match);
    const page: i32 = 0xFF00;
    const usage: i32 = 5;
    const k_page = CFStringCreateWithCString(null, "PrimaryUsagePage", K_CF_STRING_ENCODING_UTF8);
    defer CFRelease(k_page);
    const k_usage = CFStringCreateWithCString(null, "PrimaryUsage", K_CF_STRING_ENCODING_UTF8);
    defer CFRelease(k_usage);
    const v_page = CFNumberCreate(null, K_CF_NUMBER_SINT32, &page);
    defer CFRelease(v_page);
    const v_usage = CFNumberCreate(null, K_CF_NUMBER_SINT32, &usage);
    defer CFRelease(v_usage);
    CFDictionarySetValue(match, k_page, v_page);
    CFDictionarySetValue(match, k_usage, v_usage);
    IOHIDEventSystemClientSetMatching(client, match);
    const services = IOHIDEventSystemClientCopyServices(client) orelse return 0;
    defer CFRelease(services);
    const k_product = CFStringCreateWithCString(null, "Product", K_CF_STRING_ENCODING_UTF8);
    defer CFRelease(k_product);

    var n: usize = 0;
    const count = CFArrayGetCount(services);
    var i: CFIndex = 0;
    while (i < count) : (i += 1) {
        const svc = CFArrayGetValueAtIndex(services, i) orelse continue;
        const name_ref = IOHIDServiceClientCopyProperty(svc, k_product) orelse continue;
        defer CFRelease(name_ref);
        var nbuf: [128]u8 = @splat(0);
        if (!CFStringGetCString(name_ref, &nbuf, nbuf.len, K_CF_STRING_ENCODING_UTF8)) continue;
        const name = std.mem.sliceTo(&nbuf, 0);
        const ev = IOHIDServiceClientCopyEvent(svc, K_IOHID_EVENT_TYPE_TEMPERATURE, 0, 0) orelse continue;
        defer CFRelease(ev);
        const t = IOHIDEventGetFloatValue(ev, K_IOHID_TEMPERATURE_FIELD);
        if (!(t > 0 and t < 150)) continue;
        // One value per name: the maximum.
        var found = false;
        for (out[0..n]) |*s| {
            if (std.mem.eql(u8, s.name, name)) {
                if (t > s.celsius) s.celsius = t;
                found = true;
                break;
            }
        }
        if (found or n >= out.len) continue;
        @memcpy(names[n][0..name.len], name);
        out[n] = .{ .name = names[n][0..name.len], .celsius = t };
        n += 1;
    }
    return n;
}
