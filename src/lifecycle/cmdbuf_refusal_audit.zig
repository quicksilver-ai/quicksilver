// SPDX-License-Identifier: Apache-2.0
//! Build-time audit enforcing Area 4 Slice B (#392) invariants:
//!   1. `src/encoder.zig` is the sole owner of `CommandBuffer` / `Encoder` lifecycle refusals:
//!      recursively walks `src/backend/` (failing closed on symlinks), tokenizes every non-test
//!      `.zig` file with `std.zig.Tokenizer`, flags any string literal equal to a forbidden error
//!      name (`@field(Error, "...")`), and allows forbidden error identifiers ONLY in exact
//!      statement-level backend-API translation shapes (zero raw-line substring matching).
//!   2. Header ownership contracts (K07): verifies `include/quicksilver_backend.h` documents that
//!      `cmd_wait`, `cmd_commit_and_wait`, and `cmd_release` consume `cmd`, and
//!      `include/quicksilver_ext.h` documents that `encoder_raw` is borrowed.

const std = @import("std");

pub const AuditError = error{
    UnexpectedBackendLifecycleRefusal,
    MissingHeaderOwnershipContract,
    SymlinkForbidden,
};

const forbidden_errors = [_][]const u8{
    "EncoderBeginFailed",
    "CommandBufferCommitFailed",
    "CommandBufferExecutionFailed",
    "SharedEventOpFailed",
};

const registry_allowed_calls = [_][]const u8{
    "copy_h2d",
    "copy_d2h",
    "cmd_wait_event",
    "cmd_signal_event",
    "cmd_begin_compute",
    "cmd_commit_async",
    "cmd_wait",
    "cmd_commit_and_wait",
};

pub const Finding = struct {
    line_no: usize,
    line: []const u8,
};

fn isForbiddenName(name: []const u8) bool {
    for (forbidden_errors) |e| {
        if (std.mem.eql(u8, name, e)) return true;
    }
    return false;
}

fn isRegistryAllowedCall(name: []const u8) bool {
    for (registry_allowed_calls) |fn_name| {
        if (std.mem.eql(u8, name, fn_name)) return true;
    }
    return false;
}

fn tokSlice(src: []const u8, tok: std.zig.Token) []const u8 {
    return src[tok.loc.start..tok.loc.end];
}

fn isErrorPrefix(src: []const u8, tok: std.zig.Token) bool {
    if (tok.tag == .keyword_error) return true;
    if (tok.tag == .identifier) {
        const s = tokSlice(src, tok);
        return std.mem.eql(u8, s, "Error") or std.mem.eql(u8, s, "error");
    }
    return false;
}

fn lineInfo(src: []const u8, offset: usize) Finding {
    var line_no: usize = 1;
    var start: usize = 0;
    for (src[0..offset], 0..) |ch, i| {
        if (ch == '\n') {
            line_no += 1;
            start = i + 1;
        }
    }
    const end = std.mem.indexOfScalarPos(u8, src, offset, '\n') orelse src.len;
    return .{ .line_no = line_no, .line = std.mem.trim(u8, src[start..end], " \t\r") };
}

/// Find the matching opening `(` for the closing `)` at `close_idx`.
fn findMatchingLParen(tokens: []const std.zig.Token, close_idx: usize) ?usize {
    if (tokens[close_idx].tag != .r_paren) return null;
    var depth: usize = 1;
    var j = close_idx;
    while (j > 0) {
        j -= 1;
        switch (tokens[j].tag) {
            .r_paren => depth += 1,
            .l_paren => {
                depth -= 1;
                if (depth == 0) return j;
            },
            else => {},
        }
    }
    return null;
}

/// Find the matching opening `{` for a position inside braces.
fn findEnclosingLBrace(tokens: []const std.zig.Token, pos: usize) ?usize {
    var depth: usize = 0;
    var j = pos;
    while (j > 0) {
        j -= 1;
        switch (tokens[j].tag) {
            .r_brace => depth += 1,
            .l_brace => {
                if (depth == 0) return j;
                depth -= 1;
            },
            else => {},
        }
    }
    return null;
}

/// Shape A (`cuda.zig`): `check(s.d.cu.cu*(...), <arg2>, error.<Forbidden>)`.
fn matchesCudaCheckShape(src: []const u8, tokens: []const std.zig.Token, idx: usize) bool {
    if (idx < 2 or tokens[idx - 1].tag != .period or !isErrorPrefix(src, tokens[idx - 2])) return false;

    // Walk backward to the enclosing `(` counting top-level commas; abort on statement boundary.
    var depth: usize = 0;
    var commas: usize = 0;
    var j = idx - 2;
    var open_paren: ?usize = null;
    while (j > 0) {
        j -= 1;
        switch (tokens[j].tag) {
            .r_paren => depth += 1,
            .l_paren => {
                if (depth == 0) {
                    open_paren = j;
                    break;
                }
                depth -= 1;
            },
            .comma => if (depth == 0) {
                commas += 1;
            },
            .semicolon, .l_brace, .r_brace => if (depth == 0) return false,
            else => {},
        }
    }
    const lp = open_paren orelse return false;
    if (commas != 2 or lp < 1) return false;
    if (tokens[lp - 1].tag != .identifier or !std.mem.eql(u8, tokSlice(src, tokens[lp - 1]), "check")) return false;

    // First arg inside `check(` must be `s . d . cu . cu* (`.
    if (lp + 8 >= tokens.len) return false;
    return tokens[lp + 1].tag == .identifier and std.mem.eql(u8, tokSlice(src, tokens[lp + 1]), "s") and
        tokens[lp + 2].tag == .period and
        tokens[lp + 3].tag == .identifier and std.mem.eql(u8, tokSlice(src, tokens[lp + 3]), "d") and
        tokens[lp + 4].tag == .period and
        tokens[lp + 5].tag == .identifier and std.mem.eql(u8, tokSlice(src, tokens[lp + 5]), "cu") and
        tokens[lp + 6].tag == .period and
        tokens[lp + 7].tag == .identifier and std.mem.startsWith(u8, tokSlice(src, tokens[lp + 7]), "cu") and
        tokens[lp + 8].tag == .l_paren;
}

/// Shared statement shape: `if ( c . <fn>(...) != 0 ) [ { ] return Error.<X> ;`
fn matchesIfCNeZeroReturn(
    src: []const u8,
    tokens: []const std.zig.Token,
    idx: usize,
    comptime allowFn: fn ([]const u8) bool,
) bool {
    if (idx < 4) return false;
    if (tokens[idx - 1].tag != .period or !isErrorPrefix(src, tokens[idx - 2]) or tokens[idx - 3].tag != .keyword_return) {
        return false;
    }
    var pos = idx - 4;
    if (tokens[pos].tag == .l_brace) {
        if (pos == 0) return false;
        pos -= 1;
    }
    // Expect: `... ) != 0 )`
    if (pos < 4) return false;
    if (tokens[pos].tag != .r_paren) return false;
    if (tokens[pos - 1].tag != .number_literal or !std.mem.eql(u8, tokSlice(src, tokens[pos - 1]), "0")) return false;
    if (tokens[pos - 2].tag != .bang_equal) return false;
    const call_close = pos - 3;
    const call_open = findMatchingLParen(tokens, call_close) orelse return false;
    // Expect: `if ( c . <fn> (`
    if (call_open < 5) return false;
    if (tokens[call_open - 1].tag != .identifier) return false;
    if (!allowFn(tokSlice(src, tokens[call_open - 1]))) return false;
    if (tokens[call_open - 2].tag != .period) return false;
    if (tokens[call_open - 3].tag != .identifier or !std.mem.eql(u8, tokSlice(src, tokens[call_open - 3]), "c")) return false;
    if (tokens[call_open - 4].tag != .l_paren) return false;
    if (tokens[call_open - 5].tag != .keyword_if) return false;
    return true;
}

fn isMetalQsCall(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "qs_");
}

fn isMetalBeginComputeCall(name: []const u8) bool {
    return std.mem.eql(u8, name, "qs_cmdbuf_begin_compute") or
        std.mem.eql(u8, name, "qs_cmdbuf_begin_compute_concurrent");
}

/// `metal.zig` shapes:
///   (a) `if (c.qs_*(...) != 0) [{] return Error.<X>;`
///   (b) `return c.qs_cmdbuf_begin_compute[_concurrent](...) orelse Error.EncoderBeginFailed;`
///   (c) `else => Error.EncoderBeginFailed` inside `switch (rc)` fed by `c.qs_encoder_replay_batch(...)`
fn matchesMetalShape(src: []const u8, tokens: []const std.zig.Token, idx: usize) bool {
    if (matchesIfCNeZeroReturn(src, tokens, idx, isMetalQsCall)) return true;

    // Shape (b): `return c . qs_cmdbuf_begin_compute* (...) orelse Error . EncoderBeginFailed`
    if (idx >= 5 and
        std.mem.eql(u8, tokSlice(src, tokens[idx]), "EncoderBeginFailed") and
        tokens[idx - 1].tag == .period and
        isErrorPrefix(src, tokens[idx - 2]) and
        tokens[idx - 3].tag == .keyword_orelse)
    {
        if (findMatchingLParen(tokens, idx - 4)) |call_open| {
            if (call_open >= 4 and
                tokens[call_open - 1].tag == .identifier and
                isMetalBeginComputeCall(tokSlice(src, tokens[call_open - 1])) and
                tokens[call_open - 2].tag == .period and
                tokens[call_open - 3].tag == .identifier and
                std.mem.eql(u8, tokSlice(src, tokens[call_open - 3]), "c") and
                tokens[call_open - 4].tag == .keyword_return)
            {
                return true;
            }
        }
    }

    // Shape (c): `else => Error . EncoderBeginFailed` inside `switch (rc) { ... }` preceded by `c.qs_encoder_replay_batch(`
    if (idx >= 4 and
        std.mem.eql(u8, tokSlice(src, tokens[idx]), "EncoderBeginFailed") and
        tokens[idx - 1].tag == .period and
        isErrorPrefix(src, tokens[idx - 2]) and
        tokens[idx - 3].tag == .equal_angle_bracket_right and
        tokens[idx - 4].tag == .keyword_else)
    {
        const sw_brace = findEnclosingLBrace(tokens, idx - 4) orelse return false;
        // Expect `switch ( rc ) {`
        if (sw_brace >= 4 and
            tokens[sw_brace - 1].tag == .r_paren and
            tokens[sw_brace - 2].tag == .identifier and
            std.mem.eql(u8, tokSlice(src, tokens[sw_brace - 2]), "rc") and
            tokens[sw_brace - 3].tag == .l_paren and
            tokens[sw_brace - 4].tag == .keyword_switch)
        {
            // Verify `const rc = c.qs_encoder_replay_batch(` appears immediately before this switch statement.
            var k = sw_brace - 4;
            if (k > 0 and tokens[k - 1].tag == .keyword_return) k -= 1;
            if (k > 0 and tokens[k - 1].tag == .semicolon) {
                if (findMatchingLParen(tokens, k - 2)) |call_open| {
                    if (call_open >= 3 and
                        tokens[call_open - 1].tag == .identifier and
                        std.mem.eql(u8, tokSlice(src, tokens[call_open - 1]), "qs_encoder_replay_batch") and
                        tokens[call_open - 2].tag == .period and
                        tokens[call_open - 3].tag == .identifier and
                        std.mem.eql(u8, tokSlice(src, tokens[call_open - 3]), "c"))
                    {
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

/// `registry.zig` shapes:
///   (a) `if (c.<allowed>(...) != 0) return Error.<X>;`
///   (b) `return raw orelse Error.EncoderBeginFailed;` directly after `if (c.cmd_begin_compute(...) != 0) return Error.EncoderBeginFailed;`
fn matchesRegistryShape(src: []const u8, tokens: []const std.zig.Token, idx: usize) bool {
    if (matchesIfCNeZeroReturn(src, tokens, idx, isRegistryAllowedCall)) return true;

    // Shape (b): `return raw orelse Error . EncoderBeginFailed` directly after `cmd_begin_compute` check.
    if (idx >= 6 and
        std.mem.eql(u8, tokSlice(src, tokens[idx]), "EncoderBeginFailed") and
        tokens[idx - 1].tag == .period and
        isErrorPrefix(src, tokens[idx - 2]) and
        tokens[idx - 3].tag == .keyword_orelse and
        tokens[idx - 4].tag == .identifier and
        std.mem.eql(u8, tokSlice(src, tokens[idx - 4]), "raw") and
        tokens[idx - 5].tag == .keyword_return and
        tokens[idx - 6].tag == .semicolon)
    {
        if (idx >= 7 and std.mem.eql(u8, tokSlice(src, tokens[idx - 7]), "EncoderBeginFailed")) {
            return matchesIfCNeZeroReturn(src, tokens, idx - 7, isRegistryAllowedCall);
        }
    }
    return false;
}

fn isAllowedToken(file_name: []const u8, src: []const u8, tokens: []const std.zig.Token, idx: usize) bool {
    if (std.mem.eql(u8, file_name, "cuda.zig")) return matchesCudaCheckShape(src, tokens, idx);
    if (std.mem.eql(u8, file_name, "metal.zig")) return matchesMetalShape(src, tokens, idx);
    if (std.mem.eql(u8, file_name, "registry.zig")) return matchesRegistryShape(src, tokens, idx);
    return false;
}

pub fn auditSource(allocator: std.mem.Allocator, file_name: []const u8, src: [:0]const u8, out_finding: ?*Finding) (AuditError || error{OutOfMemory})!void {
    var tok_list: std.ArrayListUnmanaged(std.zig.Token) = .empty;
    defer tok_list.deinit(allocator);

    var tok = std.zig.Tokenizer.init(src);
    while (true) {
        const t = tok.next();
        if (t.tag == .eof) break;
        try tok_list.append(allocator, t);
    }

    const tokens = tok_list.items;
    for (tokens, 0..) |t, i| {
        if (t.tag == .string_literal) {
            const raw = tokSlice(src, t);
            if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') {
                const inner = raw[1 .. raw.len - 1];
                if (isForbiddenName(inner)) {
                    if (out_finding) |f| f.* = lineInfo(src, t.loc.start);
                    return AuditError.UnexpectedBackendLifecycleRefusal;
                }
            }
            continue;
        }
        if (t.tag != .identifier) continue;
        if (!isForbiddenName(tokSlice(src, t))) continue;

        if (!isAllowedToken(file_name, src, tokens, i)) {
            if (out_finding) |f| f.* = lineInfo(src, t.loc.start);
            return AuditError.UnexpectedBackendLifecycleRefusal;
        }
    }
}

/// K07 header ownership contract check (fails on `origin/main` before K07 text was added).
pub fn auditBackendHeaderContract(backend_h: []const u8, ext_h: []const u8) AuditError!void {
    const has_consume = std.mem.indexOf(u8, backend_h, "consume `cmd`") != null and
        std.mem.indexOf(u8, backend_h, "cmd_wait") != null and
        std.mem.indexOf(u8, backend_h, "cmd_commit_and_wait") != null and
        std.mem.indexOf(u8, backend_h, "cmd_release") != null;
    if (!has_consume) return AuditError.MissingHeaderOwnershipContract;

    const has_borrowed = std.mem.indexOf(u8, ext_h, "Borrowed") != null and
        std.mem.indexOf(u8, ext_h, "encoder_raw") != null;
    if (!has_borrowed) return AuditError.MissingHeaderOwnershipContract;
}

fn isTestFile(name: []const u8) bool {
    return std.mem.endsWith(u8, name, "_test.zig") or std.mem.endsWith(u8, name, "_tests.zig");
}

pub fn scanBackendDir(allocator: std.mem.Allocator, io: std.Io, dir_path: []const u8, files_checked: *usize) !void {
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var dir_it = dir.iterate();
    while (try dir_it.next(io)) |entry| {
        const full_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ dir_path, entry.name });
        defer allocator.free(full_path);

        if (entry.kind == .sym_link) {
            std.debug.print("cmdbuf-refusal-audit FAIL ({s}): symlinks are forbidden in audited backend tree\n", .{full_path});
            return AuditError.SymlinkForbidden;
        }
        if (entry.kind == .directory) {
            try scanBackendDir(allocator, io, full_path, files_checked);
            continue;
        }
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".zig")) continue;
        if (isTestFile(entry.name)) continue;

        const src = try std.Io.Dir.cwd().readFileAllocOptions(
            io,
            full_path,
            allocator,
            .limited(4 * 1024 * 1024),
            .of(u8),
            0,
        );
        defer allocator.free(src);

        var finding: Finding = undefined;
        auditSource(allocator, entry.name, src, &finding) catch |err| {
            std.debug.print(
                "cmdbuf-refusal-audit FAIL ({s}:{d}): unexpected backend lifecycle refusal: {s}\n",
                .{ full_path, finding.line_no, finding.line },
            );
            return err;
        };
        files_checked.* += 1;
    }
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try arg_list.append(gpa, a);

    if (arg_list.items.len != 4) {
        std.debug.print("usage: cmdbuf-refusal-audit <src_backend_dir> <quicksilver_backend_h> <quicksilver_ext_h>\n", .{});
        std.process.exit(1);
    }
    const backend_dir = arg_list.items[1];
    const backend_h_path = arg_list.items[2];
    const ext_h_path = arg_list.items[3];

    var files_checked: usize = 0;
    scanBackendDir(gpa, io, backend_dir, &files_checked) catch {
        std.process.exit(1);
    };
    if (files_checked == 0) {
        std.debug.print("cmdbuf-refusal-audit FAIL: no .zig files found in {s}\n", .{backend_dir});
        std.process.exit(1);
    }

    const backend_h = try std.Io.Dir.cwd().readFileAlloc(io, backend_h_path, gpa, .limited(2 * 1024 * 1024));
    defer gpa.free(backend_h);
    const ext_h = try std.Io.Dir.cwd().readFileAlloc(io, ext_h_path, gpa, .limited(2 * 1024 * 1024));
    defer gpa.free(ext_h);
    auditBackendHeaderContract(backend_h, ext_h) catch {
        std.debug.print("cmdbuf-refusal-audit FAIL: missing K07 consume/borrowed ownership contract in headers\n", .{});
        std.process.exit(1);
    };
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "cmdbuf-refusal-audit: rejects all deleted cuda.zig lifecycle refusal branches and QA bypasses" {
    const a = std.testing.allocator;
    const bad_cuda = [_][:0]const u8{
        "fn drain(c: *Command) Error!void { if (!c.submitted) return error.CommandBufferExecutionFailed; }",
        "fn beginCompute(p: H) Error!H { if (c.submitted or c.encoding) return error.EncoderBeginFailed; }",
        "fn launch(p: H) void { if (!c.encoding or c.submitted) { c.failure = error.EncoderBeginFailed; return; } }",
        "fn commit(p: H) Error!void { if (c.submitted or c.encoding) return error.CommandBufferCommitFailed; }",
        "fn signalEvent(p: H) Error!void { if (c.submitted or c.encoding) return error.SharedEventOpFailed; }",
        // QA L4 bypass: @field string lookup
        "fn f() Error!void { return @field(Error, \"CommandBufferCommitFailed\"); }",
        // Mutant audit_bypass: string literal spoofing check(s.d.cu.cu on the same line
        "fn f() Error!void { if (c.submitted) return error.CommandBufferCommitFailed; _ = \"check(s.d.cu.cu\"; }",
        // Multi-statement on one line: real check() plus refusal on same line
        "fn f() Error!void { try check(s.d.cu.cuStreamSynchronize(s.raw), \"sync\", error.CommandBufferExecutionFailed); if (c.submitted) return error.CommandBufferCommitFailed; }",
    };
    for (bad_cuda) |src| {
        try std.testing.expectError(AuditError.UnexpectedBackendLifecycleRefusal, auditSource(a, "cuda.zig", src, null));
    }

    const bad_metal = [_][:0]const u8{
        "fn commit(cmd: *anyopaque) Error!void { if (committed) return Error.CommandBufferCommitFailed; }",
        // QA L4 bypass: string literal spoofing c.qs_cmdbuf_ on same line
        "fn commit() Error!void { _ = \"c.qs_cmdbuf_\"; if (committed) return Error.EncoderBeginFailed; }",
        // QA L4 bypass: real c.qs_cmdbuf_commit plus refusal on same line
        "fn commit() Error!void { if (c.qs_cmdbuf_commit(x) != 0) return Error.CommandBufferCommitFailed; if (committed) return Error.CommandBufferCommitFailed; }",
        // QA L4 bypass: string-only previous line spoofing blit helper
        "fn f() Error!void {\n    _ = \"c.qs_cmdbuf_blit_\";\n    return Error.EncoderBeginFailed;\n}",
    };
    for (bad_metal) |src| {
        try std.testing.expectError(AuditError.UnexpectedBackendLifecycleRefusal, auditSource(a, "metal.zig", src, null));
    }

    try std.testing.expectError(
        AuditError.UnexpectedBackendLifecycleRefusal,
        auditSource(a, "hip.zig", "fn begin(cmd: *anyopaque) Error!void { return Error.EncoderBeginFailed; }", null),
    );
}

test "cmdbuf-refusal-audit: allows exact tokenized backend API translations and verifies K07 header contract" {
    const a = std.testing.allocator;
    try auditSource(a, "cuda.zig", "fn sync(s: *Stream) Error!void { try check(s.d.cu.cuStreamSynchronize(s.raw), \"sync\", error.CommandBufferExecutionFailed); }", null);
    try auditSource(a, "metal.zig", "fn commit(cmd: *anyopaque) Error!void { if (c.qs_cmdbuf_commit(cmd) != 0) return Error.CommandBufferCommitFailed; }", null);
    try auditSource(a, "metal.zig", "fn blitCopy() Error!void {\n    if (c.qs_cmdbuf_blit_copy(cb, s, 0, d, 0, n) != 0) {\n        return Error.EncoderBeginFailed;\n    }\n}", null);
    try auditSource(a, "metal.zig", "fn bc(cmd: *anyopaque) Error!*anyopaque { return c.qs_cmdbuf_begin_compute(cmd) orelse Error.EncoderBeginFailed; }", null);
    try auditSource(a, "metal.zig", "fn rb() Error!void { const rc = c.qs_encoder_replay_batch(e); return switch (rc) { 0 => {}, else => Error.EncoderBeginFailed }; }", null);
    try auditSource(a, "registry.zig", "fn wait(cmd: *anyopaque) Error!void { if (c.cmd_wait(cmd, &t) != 0) return Error.CommandBufferExecutionFailed; }", null);
    try auditSource(a, "registry.zig", "fn bc(cmd: *anyopaque) Error!*anyopaque { var raw: ?*anyopaque = null; if (c.cmd_begin_compute(cmd, &raw) != 0) return Error.EncoderBeginFailed; return raw orelse Error.EncoderBeginFailed; }", null);
    try auditSource(a, "cuda.zig", "// CommandBufferCommitFailed is owned by encoder.zig\nfn ok() void {}", null);

    // K07 header contract test (fails on main headers lacking consume/borrowed text).
    try std.testing.expectError(AuditError.MissingHeaderOwnershipContract, auditBackendHeaderContract("// cmd_wait cmd_release", "// encoder_raw"));
    try std.testing.expectError(
        AuditError.MissingHeaderOwnershipContract,
        auditBackendHeaderContract("// cmd_wait, cmd_commit_and_wait, and cmd_release consume `cmd`", "void* encoder_raw;"),
    );
    try auditBackendHeaderContract(
        "// Ownership: `cmd_wait`, `cmd_commit_and_wait`, and `cmd_release` consume `cmd`",
        "// Borrowed from caller\nvoid* encoder_raw;",
    );
}

test "cmdbuf-refusal-audit: recursive subdirectory scan and symlink fail-closed" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDir(io, "sub", .default_dir);
    try tmp.dir.writeFile(io, .{
        .sub_path = "sub/extra.zig",
        .data = "fn bad() Error!void { if (c.submitted) return error.CommandBufferCommitFailed; }\n",
    });

    const sub_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(sub_path);
    var checked: usize = 0;
    try std.testing.expectError(
        AuditError.UnexpectedBackendLifecycleRefusal,
        scanBackendDir(a, io, sub_path, &checked),
    );

    // Replace bad file with clean file + add a symlink -> must fail closed with SymlinkForbidden.
    try tmp.dir.writeFile(io, .{ .sub_path = "sub/extra.zig", .data = "fn ok() void {}\n" });
    try tmp.dir.symLink(io, "sub/extra.zig", "linked.zig", .{});
    checked = 0;
    try std.testing.expectError(
        AuditError.SymlinkForbidden,
        scanBackendDir(a, io, sub_path, &checked),
    );
}
