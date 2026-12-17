// SPDX-License-Identifier: Apache-2.0
//! Shared thread-local C-ABI last-error module for Quicksilver C APIs (`quickdevice` and `ext`).
//!
//! Enforces the standard `errno` / `GetLastError` contract across every exported C function:
//!   1. Every exported C function (except the `*_last_error()` getter itself) enters through
//!      a `Slot` wrapper (`callValue`, `callPtr`, `callStatus`, or `callOrDefault`), which
//!      clears the calling thread's last error on entry and on success.
//!   2. Every failing return leaves a non-empty, NUL-terminated diagnostic on the calling
//!      thread: if the inner implementation already recorded a specific message, it is
//!      preserved; otherwise the wrapper formats `"<fn_name>: <errorName>"`.
//!   3. `*_last_error()` only reads `Slot.getCString()` and never clears the slot.
//!   4. `auditExports()` tokenizes a C-ABI source file with `std.zig.Tokenizer` and fails
//!      closed if any `export fn` bypasses the shared module, declares a local `threadlocal`
//!      error buffer, or is missing from the expected export list.

const std = @import("std");

/// Thread-local C-ABI last-error slot parameterized by an opaque `Tag` type so independent
/// C APIs (`quickdevice`, `ext`) keep isolated thread-local buffers while sharing one
/// implementation and one enforcement contract.
pub fn Slot(comptime Tag: type, comptime capacity: usize) type {
    comptime {
        if (capacity < 64) {
            @compileError("cabi_error.Slot capacity must be at least 64 bytes");
        }
    }

    return struct {
        pub const tag_type = Tag;
        pub const buf_capacity: usize = capacity;

        threadlocal var buf: [capacity]u8 = @splat(0);
        threadlocal var len: usize = 0;

        /// Returns the calling thread's current NUL-terminated error string (`""` when clear).
        /// Never clears the slot.
        pub fn getCString() [*:0]const u8 {
            return @ptrCast(&buf);
        }

        /// Returns the calling thread's current error slice (`""` when clear).
        /// Never clears the slot.
        pub fn get() []const u8 {
            return buf[0..len];
        }

        /// True when no error is recorded on the calling thread.
        pub fn isEmpty() bool {
            return len == 0;
        }

        /// Clears the calling thread's last-error slot.
        pub fn clear() void {
            buf[0] = 0;
            len = 0;
        }

        /// Records a non-empty, NUL-terminated diagnostic on the calling thread.
        /// Empty messages are replaced with `"error"`; embedded NUL bytes are replaced with
        /// spaces; messages longer than `capacity - 1` are truncated while preserving their
        /// prefix and NUL terminator.
        pub fn set(msg: []const u8) void {
            const effective = if (msg.len > 0) msg else "error";
            const max_n = capacity - 1;
            const n = @min(effective.len, max_n);
            for (effective[0..n], 0..) |ch, i| {
                buf[i] = if (ch == 0) ' ' else ch;
            }
            buf[n] = 0;
            len = n;
        }

        /// Formats and records a non-empty, NUL-terminated diagnostic on the calling thread,
        /// preserving the truncated prefix if formatted output exceeds `capacity - 1`.
        pub fn setFmt(comptime fmt: []const u8, args: anytype) void {
            var tmp: [capacity - 1]u8 = undefined;
            var w = TruncatingWriter.init(&tmp);
            w.writer.print(fmt, args) catch {};
            set(w.written());
        }

        /// Records `msg` only if the calling thread's slot is currently empty.
        pub fn setIfEmpty(msg: []const u8) void {
            if (len == 0) set(msg);
        }

        /// Formats and records a diagnostic only if the calling thread's slot is currently empty.
        pub fn setFmtIfEmpty(comptime fmt: []const u8, args: anytype) void {
            if (len == 0) setFmt(fmt, args);
        }

        /// Entry wrapper for infallible or void C-ABI exports (e.g. version query, free).
        /// Clears the calling thread's last error on entry and exit.
        pub fn callValue(comptime T: type, comptime func: anytype, args: anytype) T {
            clear();
            if (T == void) {
                @call(.auto, func, args);
                clear();
                return;
            }
            const result = @call(.auto, func, args);
            clear();
            return result;
        }

        /// Entry wrapper for nullable-pointer C-ABI exports (`?*T` / `?[*:0]u8` / `?[*:0]const u8`).
        /// `func` must return an error union whose payload is a non-optional pointer `Ptr`.
        /// Clears the slot on entry and on success; on error guarantees a non-empty diagnostic
        /// and returns `null`.
        pub fn callPtr(
            comptime Ptr: type,
            comptime fn_name: []const u8,
            comptime func: anytype,
            args: anytype,
        ) ?Ptr {
            comptime {
                if (@typeInfo(Ptr) != .pointer) {
                    @compileError("cabi_error.Slot.callPtr requires a non-optional pointer payload type");
                }
            }
            clear();
            const ptr: Ptr = @call(.auto, func, args) catch |err| {
                setFmtIfEmpty("{s}: {s}", .{ fn_name, @errorName(err) });
                return null;
            };
            clear();
            return ptr;
        }

        /// Entry wrapper for `c_int` status-returning C-ABI exports (`>= 0` on success,
        /// `< 0` on error via `mapErr`). Clears the slot on entry and on success; on error
        /// guarantees a non-empty diagnostic and returns the mapped negative status code.
        pub fn callStatus(
            comptime fn_name: []const u8,
            comptime mapErr: anytype,
            comptime func: anytype,
            args: anytype,
        ) c_int {
            clear();
            const rc: c_int = @call(.auto, func, args) catch |err| {
                setFmtIfEmpty("{s}: {s}", .{ fn_name, @errorName(err) });
                const code: c_int = mapErr(err);
                std.debug.assert(code < 0);
                return code;
            };
            std.debug.assert(rc >= 0);
            clear();
            return rc;
        }

        /// Entry wrapper for exports returning a non-`c_int` value with a sentinel on error
        /// (e.g. `bool` returning `false` or `usize` returning `0`). Clears the slot on entry
        /// and on success; on error guarantees a non-empty diagnostic and returns `default_on_err`.
        pub fn callOrDefault(
            comptime T: type,
            comptime fn_name: []const u8,
            default_on_err: T,
            comptime func: anytype,
            args: anytype,
        ) T {
            clear();
            const val: T = @call(.auto, func, args) catch |err| {
                setFmtIfEmpty("{s}: {s}", .{ fn_name, @errorName(err) });
                return default_on_err;
            };
            clear();
            return val;
        }
    };
}

const TruncatingWriter = struct {
    buf: []u8,
    pos: usize = 0,
    writer: std.Io.Writer,

    fn init(buf: []u8) TruncatingWriter {
        return .{
            .buf = buf,
            .pos = 0,
            .writer = .{
                .vtable = &.{ .drain = drain },
                .buffer = &.{},
            },
        };
    }

    fn written(self: *const TruncatingWriter) []const u8 {
        return self.buf[0..self.pos];
    }

    fn appendSlice(self: *TruncatingWriter, bytes: []const u8) void {
        const rem = self.buf.len - self.pos;
        const n = @min(rem, bytes.len);
        if (n > 0) {
            @memcpy(self.buf[self.pos .. self.pos + n], bytes[0..n]);
            self.pos += n;
        }
    }

    fn drain(w: *std.Io.Writer, data: []const []const u8, splat: usize) std.Io.Writer.Error!usize {
        const self: *TruncatingWriter = @fieldParentPtr("writer", w);
        var total: usize = 0;
        if (w.end > 0) {
            self.appendSlice(w.buffer[0..w.end]);
            w.end = 0;
        }
        if (data.len == 0) return 0;
        for (data[0 .. data.len - 1]) |slice| {
            self.appendSlice(slice);
            total += slice.len;
        }
        const last = data[data.len - 1];
        for (0..splat) |_| {
            self.appendSlice(last);
            total += last.len;
        }
        return total;
    }
};

// ── Static Export Enforcement Audit (std.zig.Tokenizer) ─────────────────────

pub const AuditError = error{
    MissingCabiErrorImport,
    MissingSlotBinding,
    LocalThreadlocalForbidden,
    NoExportsFound,
    MalformedExport,
    InvalidGetterBody,
    ExportBypassesCabiError,
    ExportFnNameMismatch,
    UnexpectedExport,
    MissingExpectedExport,
    MissingGetterExport,
    ForbiddenAtExport,
};

pub const AuditConfig = struct {
    /// Identifier of the instantiated `cabi_error.Slot(...)` alias inside the C-ABI file
    /// (for example `"Err"`).
    slot_ident: []const u8 = "Err",
    /// Name of the exported `*_last_error()` getter function (for example `"qs_device_last_error"`).
    getter_name: []const u8,
    /// Optional exhaustive list of expected exported C function names in the file. When non-empty,
    /// every `export fn` must appear here and every listed name must be present in the file.
    expected_exports: []const []const u8 = &.{},
    /// When true, rejects `@export(...)` builtins so exports cannot bypass `export fn` auditing.
    forbid_at_export: bool = false,
};

pub const AuditReport = struct {
    export_count: usize = 0,
    getter_found: bool = false,
};

const Tok = struct {
    tag: std.zig.Token.Tag,
    text: []const u8,
};

fn isWrapperName(name: []const u8) bool {
    return std.mem.eql(u8, name, "callValue") or
        std.mem.eql(u8, name, "callPtr") or
        std.mem.eql(u8, name, "callStatus") or
        std.mem.eql(u8, name, "callOrDefault");
}

fn fnNameArgIndex(wrapper: []const u8) ?usize {
    if (std.mem.eql(u8, wrapper, "callStatus")) return 0;
    if (std.mem.eql(u8, wrapper, "callPtr")) return 1;
    if (std.mem.eql(u8, wrapper, "callOrDefault")) return 1;
    return null;
}

fn unquoteSimpleString(lit: []const u8) ?[]const u8 {
    if (lit.len < 2 or lit[0] != '"' or lit[lit.len - 1] != '"') return null;
    return lit[1 .. lit.len - 1];
}

fn auditExportBody(
    export_name: []const u8,
    body: []const Tok,
    config: AuditConfig,
) AuditError!void {
    if (std.mem.eql(u8, export_name, config.getter_name)) {
        // Getter body must be strictly: `return <slot_ident>.getCString();`
        if (body.len != 7) return error.InvalidGetterBody;
        if (body[0].tag != .keyword_return) return error.InvalidGetterBody;
        if (body[1].tag != .identifier or !std.mem.eql(u8, body[1].text, config.slot_ident)) {
            return error.InvalidGetterBody;
        }
        if (body[2].tag != .period) return error.InvalidGetterBody;
        if (body[3].tag != .identifier or !std.mem.eql(u8, body[3].text, "getCString")) {
            return error.InvalidGetterBody;
        }
        if (body[4].tag != .l_paren or body[5].tag != .r_paren or body[6].tag != .semicolon) {
            return error.InvalidGetterBody;
        }
        return;
    }

    // Every other `export fn` body must be strictly a single statement:
    //   `return <slot_ident>.<wrapper>(<args>);`
    // or (for `void` exports):
    //   `<slot_ident>.callValue(void, <args>);`
    var pos: usize = 0;
    var has_return = false;
    if (pos < body.len and body[pos].tag == .keyword_return) {
        has_return = true;
        pos += 1;
    }
    if (pos + 5 >= body.len) return error.ExportBypassesCabiError;
    if (body[pos].tag != .identifier or !std.mem.eql(u8, body[pos].text, config.slot_ident)) {
        return error.ExportBypassesCabiError;
    }
    pos += 1;
    if (body[pos].tag != .period) return error.ExportBypassesCabiError;
    pos += 1;
    if (body[pos].tag != .identifier) return error.ExportBypassesCabiError;
    const wrapper = body[pos].text;
    if (!isWrapperName(wrapper)) return error.ExportBypassesCabiError;
    if (!has_return and !std.mem.eql(u8, wrapper, "callValue")) {
        return error.ExportBypassesCabiError;
    }
    pos += 1;
    if (body[pos].tag != .l_paren) return error.ExportBypassesCabiError;
    const args_open = pos;

    // Walk matching parentheses to the closing `)` and reject any `return` inside the args
    // or any second statement after the terminating `;`.
    var depth: usize = 0;
    var close_idx: ?usize = null;
    var cur = args_open;
    while (cur < body.len) : (cur += 1) {
        const tag = body[cur].tag;
        if (tag == .keyword_return) return error.ExportBypassesCabiError;
        if (tag == .l_paren) {
            depth += 1;
        } else if (tag == .r_paren) {
            depth -= 1;
            if (depth == 0) {
                close_idx = cur;
                break;
            }
        }
    }
    const args_close = close_idx orelse return error.ExportBypassesCabiError;
    if (args_close + 2 != body.len or body[args_close + 1].tag != .semicolon) {
        return error.ExportBypassesCabiError;
    }

    // For fallible wrappers, verify the `fn_name` string literal argument matches `export_name`.
    if (fnNameArgIndex(wrapper)) |want_arg_idx| {
        var arg_idx: usize = 0;
        var pdepth: usize = 0;
        var bdepth: usize = 0;
        var kdepth: usize = 0;
        var arg_start = args_open + 1;
        var i = args_open + 1;
        var checked = false;
        while (i <= args_close) : (i += 1) {
            const at_end = (i == args_close);
            const at_comma = !at_end and pdepth == 0 and bdepth == 0 and kdepth == 0 and body[i].tag == .comma;
            if (at_end or at_comma) {
                if (arg_idx == want_arg_idx) {
                    if (i != arg_start + 1 or body[arg_start].tag != .string_literal) {
                        return error.ExportFnNameMismatch;
                    }
                    const lit = unquoteSimpleString(body[arg_start].text) orelse return error.ExportFnNameMismatch;
                    if (!std.mem.eql(u8, lit, export_name)) {
                        return error.ExportFnNameMismatch;
                    }
                    checked = true;
                    break;
                }
                arg_idx += 1;
                arg_start = i + 1;
                continue;
            }
            switch (body[i].tag) {
                .l_paren => pdepth += 1,
                .r_paren => if (pdepth > 0) {
                    pdepth -= 1;
                },
                .l_brace => bdepth += 1,
                .r_brace => if (bdepth > 0) {
                    bdepth -= 1;
                },
                .l_bracket => kdepth += 1,
                .r_bracket => if (kdepth > 0) {
                    kdepth -= 1;
                },
                else => {},
            }
        }
        if (!checked) return error.ExportFnNameMismatch;
    }
}

/// Audits a Zig C-ABI source file using `std.zig.Tokenizer` to guarantee every `export fn`
/// goes through the shared `cabi_error` module.
pub fn auditExports(
    allocator: std.mem.Allocator,
    source_z: [:0]const u8,
    config: AuditConfig,
) (AuditError || std.mem.Allocator.Error)!AuditReport {
    var tokens: std.ArrayListUnmanaged(Tok) = .empty;
    defer tokens.deinit(allocator);

    var tokenizer = std.zig.Tokenizer.init(source_z);
    while (true) {
        const tok = tokenizer.next();
        if (tok.tag == .eof) break;
        if (tok.tag == .doc_comment or tok.tag == .container_doc_comment) continue;
        try tokens.append(allocator, .{
            .tag = tok.tag,
            .text = source_z[tok.loc.start..tok.loc.end],
        });
    }

    const toks = tokens.items;
    var has_import = false;
    var has_slot_binding = false;
    var i: usize = 0;
    while (i < toks.len) : (i += 1) {
        if (toks[i].tag == .keyword_threadlocal) {
            return error.LocalThreadlocalForbidden;
        }
        if (config.forbid_at_export and toks[i].tag == .builtin and std.mem.eql(u8, toks[i].text, "@export")) {
            return error.ForbiddenAtExport;
        }
        if (i + 3 < toks.len and
            toks[i].tag == .builtin and std.mem.eql(u8, toks[i].text, "@import") and
            toks[i + 1].tag == .l_paren and
            toks[i + 2].tag == .string_literal and
            toks[i + 3].tag == .r_paren)
        {
            if (unquoteSimpleString(toks[i + 2].text)) |mod_name| {
                if (std.mem.eql(u8, mod_name, "cabi_error")) {
                    has_import = true;
                }
            }
        }
        if (i + 6 < toks.len and
            toks[i].tag == .keyword_const and
            toks[i + 1].tag == .identifier and std.mem.eql(u8, toks[i + 1].text, config.slot_ident) and
            toks[i + 2].tag == .equal and
            toks[i + 3].tag == .identifier and std.mem.eql(u8, toks[i + 3].text, "cabi_error") and
            toks[i + 4].tag == .period and
            toks[i + 5].tag == .identifier and std.mem.eql(u8, toks[i + 5].text, "Slot") and
            toks[i + 6].tag == .l_paren)
        {
            has_slot_binding = true;
        }
    }
    if (!has_import) return error.MissingCabiErrorImport;
    if (!has_slot_binding) return error.MissingSlotBinding;

    var seen_expected = try allocator.alloc(bool, config.expected_exports.len);
    defer allocator.free(seen_expected);
    @memset(seen_expected, false);

    var report: AuditReport = .{};
    i = 0;
    while (i < toks.len) : (i += 1) {
        if (toks[i].tag == .keyword_export and i + 2 < toks.len and
            toks[i + 1].tag == .keyword_fn and
            toks[i + 2].tag == .identifier)
        {
            const export_name = toks[i + 2].text;
            // Find opening `{` of the function body (skipping parameter list and return type).
            var j = i + 3;
            var pdepth: usize = 0;
            var body_open: ?usize = null;
            while (j < toks.len) : (j += 1) {
                switch (toks[j].tag) {
                    .l_paren => pdepth += 1,
                    .r_paren => if (pdepth > 0) {
                        pdepth -= 1;
                    },
                    .l_brace => if (pdepth == 0) {
                        body_open = j;
                        break;
                    },
                    .semicolon => if (pdepth == 0) return error.MalformedExport,
                    else => {},
                }
            }
            const open_idx = body_open orelse return error.MalformedExport;

            // Find matching closing `}` of the function body.
            var k = open_idx + 1;
            var depth: usize = 1;
            var body_close: ?usize = null;
            while (k < toks.len) : (k += 1) {
                if (toks[k].tag == .l_brace) {
                    depth += 1;
                } else if (toks[k].tag == .r_brace) {
                    depth -= 1;
                    if (depth == 0) {
                        body_close = k;
                        break;
                    }
                }
            }
            const close_idx = body_close orelse return error.MalformedExport;

            try auditExportBody(export_name, toks[open_idx + 1 .. close_idx], config);
            report.export_count += 1;
            if (std.mem.eql(u8, export_name, config.getter_name)) {
                report.getter_found = true;
            }
            if (config.expected_exports.len > 0) {
                var matched = false;
                for (config.expected_exports, 0..) |exp, idx| {
                    if (std.mem.eql(u8, exp, export_name)) {
                        seen_expected[idx] = true;
                        matched = true;
                        break;
                    }
                }
                if (!matched) return error.UnexpectedExport;
            }

            i = close_idx;
        }
    }

    if (report.export_count == 0) return error.NoExportsFound;
    if (!report.getter_found) return error.MissingGetterExport;
    for (seen_expected) |was_seen| {
        if (!was_seen) return error.MissingExpectedExport;
    }
    return report;
}

// ── Unit Tests ──────────────────────────────────────────────────────────────

test "cabi_error: Slot set, clear, empty fallback, embedded NUL strip, and prefix truncation" {
    const Tag = struct {};
    const S = Slot(Tag, 64);

    S.clear();
    try std.testing.expect(S.isEmpty());
    try std.testing.expectEqualStrings("", S.get());
    try std.testing.expectEqualStrings("", std.mem.span(S.getCString()));

    S.set("boom");
    try std.testing.expect(!S.isEmpty());
    try std.testing.expectEqualStrings("boom", S.get());
    // Reading must never clear.
    try std.testing.expectEqualStrings("boom", std.mem.span(S.getCString()));
    try std.testing.expectEqualStrings("boom", S.get());

    // Empty message gets non-empty fallback.
    S.set("");
    try std.testing.expectEqualStrings("error", S.get());

    // Embedded NULs are sanitized so C strlen sees the full message.
    S.set("ab\x00cd");
    try std.testing.expectEqualStrings("ab cd", std.mem.span(S.getCString()));

    // setIfEmpty / setFmtIfEmpty preserve an existing message and populate when clear.
    S.setIfEmpty("should not overwrite");
    try std.testing.expectEqualStrings("ab cd", S.get());
    S.setFmtIfEmpty("nope {d}", .{42});
    try std.testing.expectEqualStrings("ab cd", S.get());
    S.clear();
    S.setFmtIfEmpty("code={d}", .{7});
    try std.testing.expectEqualStrings("code=7", S.get());

    // Truncation preserves the prefix up to capacity - 1 bytes with NUL termination.
    const long = "01234567890123456789012345678901234567890123456789012345678901234567890123456789"; // 80 bytes > 63
    S.set(long);
    try std.testing.expectEqual(@as(usize, 63), S.get().len);
    try std.testing.expectEqualStrings(long[0..63], std.mem.span(S.getCString()));

    S.setFmt("prefix:{s}:suffix", .{long});
    try std.testing.expectEqual(@as(usize, 63), S.get().len);
    try std.testing.expect(std.mem.startsWith(u8, std.mem.span(S.getCString()), "prefix:0123456789"));
    S.clear();
}

test "cabi_error: distinct Slot tags are isolated on the same thread" {
    const TagA = struct {};
    const TagB = struct {};
    const A = Slot(TagA, 128);
    const B = Slot(TagB, 128);

    A.clear();
    B.clear();
    A.set("alpha error");
    try std.testing.expectEqualStrings("alpha error", A.get());
    try std.testing.expectEqualStrings("", B.get());

    B.set("beta error");
    A.clear();
    try std.testing.expectEqualStrings("", A.get());
    try std.testing.expectEqualStrings("beta error", B.get());
    B.clear();
}

test "cabi_error: thread-local isolation across concurrent threads" {
    const Tag = struct {};
    const S = Slot(Tag, 128);

    S.set("main thread error");
    const Worker = struct {
        fn run() void {
            // Worker starts clean and mutating its slot cannot touch main's slot.
            std.debug.assert(S.isEmpty());
            S.set("worker thread error");
            std.debug.assert(std.mem.eql(u8, S.get(), "worker thread error"));
            S.clear();
            std.debug.assert(S.isEmpty());
        }
    };
    const t = try std.Thread.spawn(.{}, Worker.run, .{});
    t.join();
    try std.testing.expectEqualStrings("main thread error", S.get());
    S.clear();
}

test "cabi_error: callValue, callPtr, callStatus, and callOrDefault enforce clear-on-entry and set-on-error" {
    const Tag = struct {};
    const S = Slot(Tag, 256);
    const Err = error{ InvalidArg, Boom };

    const Impl = struct {
        var dummy: u32 = 99;
        var saw_empty_on_entry: bool = false;

        fn okVal(x: u32) u32 {
            saw_empty_on_entry = S.isEmpty();
            // Even if an internal helper transiently wrote to the slot, callValue clears on exit.
            S.set("transient");
            return x + 1;
        }
        fn okVoid() void {
            saw_empty_on_entry = S.isEmpty();
            S.set("transient");
        }
        fn ptrFn(mode: u8) Err!*u32 {
            saw_empty_on_entry = S.isEmpty();
            return switch (mode) {
                0 => blk: {
                    S.set("transient");
                    break :blk &dummy;
                },
                1 => error.InvalidArg,
                else => blk: {
                    S.set("detailed pointer failure");
                    break :blk error.Boom;
                },
            };
        }
        fn statusFn(mode: u8) Err!c_int {
            saw_empty_on_entry = S.isEmpty();
            return switch (mode) {
                0 => blk: {
                    S.set("transient");
                    break :blk 1;
                },
                1 => error.InvalidArg,
                else => blk: {
                    S.set("detailed status failure");
                    break :blk error.Boom;
                },
            };
        }
        fn boolFn(mode: u8) Err!bool {
            saw_empty_on_entry = S.isEmpty();
            return switch (mode) {
                0 => blk: {
                    S.set("transient");
                    break :blk true;
                },
                else => error.InvalidArg,
            };
        }
        fn mapErr(err: Err) c_int {
            return switch (err) {
                error.InvalidArg => -1,
                error.Boom => -2,
            };
        }
    };

    // callValue (non-void and void) clears pre-seeded stale error on entry and transient error on exit.
    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expectEqual(@as(u32, 42), S.callValue(u32, Impl.okVal, .{@as(u32, 41)}));
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("", S.get());

    S.set("stale");
    Impl.saw_empty_on_entry = false;
    S.callValue(void, Impl.okVoid, .{});
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("", S.get());

    // callPtr: clears on entry before both success and failure; default failure formats "<fn>: <err>"; custom failure preserved.
    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expect(S.callPtr(*u32, "demo_ptr", Impl.ptrFn, .{@as(u8, 0)}) != null);
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("", S.get());

    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expect(S.callPtr(*u32, "demo_ptr", Impl.ptrFn, .{@as(u8, 1)}) == null);
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("demo_ptr: InvalidArg", S.get());

    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expect(S.callPtr(*u32, "demo_ptr", Impl.ptrFn, .{@as(u8, 2)}) == null);
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("detailed pointer failure", S.get());

    // callStatus: clears on entry before both success and failure; failures map negative codes and populate error.
    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expectEqual(@as(c_int, 1), S.callStatus("demo_status", Impl.mapErr, Impl.statusFn, .{@as(u8, 0)}));
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("", S.get());

    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expectEqual(@as(c_int, -1), S.callStatus("demo_status", Impl.mapErr, Impl.statusFn, .{@as(u8, 1)}));
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("demo_status: InvalidArg", S.get());

    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expectEqual(@as(c_int, -2), S.callStatus("demo_status", Impl.mapErr, Impl.statusFn, .{@as(u8, 2)}));
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("detailed status failure", S.get());

    // callOrDefault: clears on entry before both success and failure; failure returns default and sets error.
    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expect(S.callOrDefault(bool, "demo_bool", false, Impl.boolFn, .{@as(u8, 0)}));
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("", S.get());

    S.set("stale");
    Impl.saw_empty_on_entry = false;
    try std.testing.expect(!S.callOrDefault(bool, "demo_bool", false, Impl.boolFn, .{@as(u8, 1)}));
    try std.testing.expect(Impl.saw_empty_on_entry);
    try std.testing.expectEqualStrings("demo_bool: InvalidArg", S.get());
    S.clear();
}

test "cabi_error: auditExports accepts compliant files and rejects every bypass class" {
    const a = std.testing.allocator;
    const expected = [_][]const u8{
        "demo_last_error",
        "demo_ver",
        "demo_free",
        "demo_open",
        "demo_op",
        "demo_has",
    };

    const valid_src =
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 {
        \\    return Err.getCString();
        \\}
        \\export fn demo_ver() callconv(.c) u32 {
        \\    return Err.callValue(u32, implVer, .{});
        \\}
        \\pub export fn demo_free(p: ?*anyopaque) callconv(.c) void {
        \\    Err.callValue(void, implFree, .{p});
        \\}
        \\pub export fn demo_open(x: u32) callconv(.c) ?*anyopaque {
        \\    return Err.callPtr(*anyopaque, "demo_open", implOpen, .{x});
        \\}
        \\pub export fn demo_op(x: u32) callconv(.c) c_int {
        \\    return Err.callStatus("demo_op", mapErr, implOp, .{x});
        \\}
        \\export fn demo_has(x: u32) callconv(.c) bool {
        \\    return Err.callOrDefault(bool, "demo_has", false, implHas, .{x});
        \\}
    ;
    const report = try auditExports(a, valid_src, .{
        .slot_ident = "Err",
        .getter_name = "demo_last_error",
        .expected_exports = &expected,
    });
    try std.testing.expectEqual(@as(usize, 6), report.export_count);
    try std.testing.expect(report.getter_found);

    // 1. Missing @import("cabi_error").
    try std.testing.expectError(error.MissingCabiErrorImport, auditExports(a,
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
    , .{ .getter_name = "demo_last_error" }));

    // 1b. Missing `const Err = cabi_error.Slot(...)` binding (shadowed mock rejected).
    try std.testing.expectError(error.MissingSlotBinding, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = FakeSlot;
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
    , .{ .getter_name = "demo_last_error" }));

    // 2. Local threadlocal buffer forbidden.
    try std.testing.expectError(error.LocalThreadlocalForbidden, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\threadlocal var local_err: [64]u8 = @splat(0);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
    , .{ .getter_name = "demo_last_error" }));

    // 3. Export bypassing wrapper with direct return.
    try std.testing.expectError(error.ExportBypassesCabiError, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\pub export fn demo_bad() callconv(.c) c_int { return -1; }
    , .{ .getter_name = "demo_last_error" }));

    // 4. Early return before wrapper call.
    try std.testing.expectError(error.ExportBypassesCabiError, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\pub export fn demo_bad(p: ?*anyopaque) callconv(.c) ?*anyopaque {
        \\    if (p == null) return null;
        \\    return Err.callPtr(*anyopaque, "demo_bad", implBad, .{p});
        \\}
    , .{ .getter_name = "demo_last_error" }));

    // 5. Trailing statement after void wrapper.
    try std.testing.expectError(error.ExportBypassesCabiError, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\pub export fn demo_bad() callconv(.c) void {
        \\    Err.callValue(void, implFree, .{});
        \\    extraWork();
        \\}
    , .{ .getter_name = "demo_last_error" }));

    // 6. Fake wrapper call inside comment / string literal cannot fool tokenizer.
    try std.testing.expectError(error.ExportBypassesCabiError, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\pub export fn demo_bad() callconv(.c) c_int {
        \\    // return Err.callStatus("demo_bad", mapErr, implBad, .{});
        \\    _ = "return Err.callStatus(\"demo_bad\", mapErr, implBad, .{});";
        \\    return 0;
        \\}
    , .{ .getter_name = "demo_last_error" }));

    // 7. Manual clear() instead of call* wrapper rejected.
    try std.testing.expectError(error.ExportBypassesCabiError, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\pub export fn demo_bad() callconv(.c) c_int {
        \\    Err.clear();
        \\    return 0;
        \\}
    , .{ .getter_name = "demo_last_error" }));

    // 8. Mismatched fn_name string literal and wrong slot identifier caught.
    try std.testing.expectError(error.ExportFnNameMismatch, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\pub export fn demo_op() callconv(.c) c_int {
        \\    return Err.callStatus("wrong_name", mapErr, implOp, .{});
        \\}
    , .{ .getter_name = "demo_last_error" }));
    try std.testing.expectError(error.ExportBypassesCabiError, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\pub export fn demo_op() callconv(.c) c_int {
        \\    return Other.callStatus("demo_op", mapErr, implOp, .{});
        \\}
    , .{ .getter_name = "demo_last_error" }));

    // 9. Getter calling clear() rejected.
    try std.testing.expectError(error.InvalidGetterBody, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 {
        \\    Err.clear();
        \\    return Err.getCString();
        \\}
    , .{ .getter_name = "demo_last_error" }));

    // 10. Unlisted new export rejected when expected_exports is enforced.
    try std.testing.expectError(error.UnexpectedExport, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\pub export fn demo_unlisted() callconv(.c) u32 { return Err.callValue(u32, implVer, .{}); }
    , .{ .getter_name = "demo_last_error", .expected_exports = &.{"demo_last_error"} }));

    // 11. Missing expected export rejected.
    try std.testing.expectError(error.MissingExpectedExport, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
    , .{ .getter_name = "demo_last_error", .expected_exports = &.{ "demo_last_error", "demo_missing" } }));

    // 12. Nested `export fn` inside a struct cannot hide from auditing.
    try std.testing.expectError(error.ExportBypassesCabiError, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\const Hidden = struct {
        \\    pub export fn demo_hidden() callconv(.c) c_int { return -1; }
        \\};
    , .{ .getter_name = "demo_last_error" }));

    // 13. `@export(...)` rejected when forbid_at_export is enabled.
    try std.testing.expectError(error.ForbiddenAtExport, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_last_error() callconv(.c) [*:0]const u8 { return Err.getCString(); }
        \\comptime { @export(&foo, .{ .name = "demo_sneaky" }); }
    , .{ .getter_name = "demo_last_error", .forbid_at_export = true }));

    // 14. Missing getter and zero exports both fail closed.
    try std.testing.expectError(error.NoExportsFound, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
    , .{ .getter_name = "demo_last_error" }));
    try std.testing.expectError(error.MissingGetterExport, auditExports(a,
        \\const cabi_error = @import("cabi_error");
        \\const Err = cabi_error.Slot(struct {}, 256);
        \\pub export fn demo_ver() callconv(.c) u32 { return Err.callValue(u32, implVer, .{}); }
    , .{ .getter_name = "demo_last_error" }));
}
