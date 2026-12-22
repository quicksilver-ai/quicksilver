// SPDX-License-Identifier: Apache-2.0

//! Thread-local diagnostic error buffer for `packages/quicktok`.
//!
//! Replaces the previous Rust FFI `LAST_ERROR` thread-local without locks or
//! cross-thread mutable state (TSan-clean across concurrent `quickserve` workers).

const std = @import("std");

const Allocator = std.mem.Allocator;

const BUF_CAP: usize = 1024;

threadlocal var g_buf: [BUF_CAP]u8 = undefined;
threadlocal var g_len: usize = 0;

pub fn clear() void {
    g_len = 0;
}

pub fn set(msg: []const u8) void {
    var n = @min(msg.len, BUF_CAP);
    // Avoid splitting a UTF-8 codepoint on truncation.
    if (msg.len > BUF_CAP) {
        while (n > 0 and (msg[n] & 0xC0) == 0x80) : (n -= 1) {}
    }
    @memcpy(g_buf[0..n], msg[0..n]);
    g_len = n;
}

pub fn setFmt(comptime fmt: []const u8, args: anytype) void {
    var w = std.Io.Writer.fixed(&g_buf);
    w.print(fmt, args) catch {};
    var n = w.end;
    if (n == BUF_CAP) {
        while (n > 0 and (g_buf[n - 1] & 0xC0) == 0x80) : (n -= 1) {}
        if (n > 0 and (g_buf[n - 1] & 0x80) != 0) n -= 1;
    }
    g_len = n;
}

pub fn slice() []const u8 {
    return g_buf[0..g_len];
}

pub fn lastErrorAlloc(allocator: Allocator) Allocator.Error![]u8 {
    return allocator.dupe(u8, g_buf[0..g_len]);
}
