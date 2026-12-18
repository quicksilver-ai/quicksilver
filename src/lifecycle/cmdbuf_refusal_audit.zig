// SPDX-License-Identifier: Apache-2.0
//! Build-time audit enforcing that `src/encoder.zig` is the sole owner of
//! `CommandBuffer` / `Encoder` lifecycle refusals (Area 4 Slice B, #392).
//!
//! Scans every non-test `.zig` file in `src/backend/` using `std.zig.Tokenizer`
//! (ignoring comments and string literals) and fails closed if any line mentions
//! `EncoderBeginFailed`, `CommandBufferCommitFailed`, or `CommandBufferExecutionFailed`
//! outside the explicit allowlist of real backend-API error translations.

const std = @import("std");

pub const AuditError = error{
    UnexpectedBackendLifecycleRefusal,
};

const forbidden_errors = [_][]const u8{
    "EncoderBeginFailed",
    "CommandBufferCommitFailed",
    "CommandBufferExecutionFailed",
    "SharedEventOpFailed",
};

const AllowRule = struct {
    file: []const u8,
    substring: []const u8,
};

// Real backend API failure translations only (never command-buffer lifecycle guards).
const allowlist = [_]AllowRule{
    .{ .file = "cuda.zig", .substring = "check(s.d.cu.cu" },
    .{ .file = "metal.zig", .substring = "c.qs_cmdbuf_" },
    .{ .file = "metal.zig", .substring = "c.qs_encoder_" },
    .{ .file = "metal.zig", .substring = "else => Error.EncoderBeginFailed" },
    .{ .file = "metal.zig", .substring = "return Error.EncoderBeginFailed;" }, // blit copy/fill checked via helper
    .{ .file = "registry.zig", .substring = "c.copy_h2d(" },
    .{ .file = "registry.zig", .substring = "c.copy_d2h(" },
    .{ .file = "registry.zig", .substring = "c.cmd_wait_event(" },
    .{ .file = "registry.zig", .substring = "c.cmd_signal_event(" },
    .{ .file = "registry.zig", .substring = "c.cmd_begin_compute(" },
    .{ .file = "registry.zig", .substring = "return raw orelse Error.EncoderBeginFailed" },
    .{ .file = "registry.zig", .substring = "c.cmd_commit_async(" },
    .{ .file = "registry.zig", .substring = "c.cmd_wait(" },
    .{ .file = "registry.zig", .substring = "c.cmd_commit_and_wait(" },
};

fn isForbiddenErrorIdent(ident: []const u8) bool {
    for (forbidden_errors) |name| {
        if (std.mem.eql(u8, ident, name)) return true;
    }
    return false;
}

fn lineBounds(src: []const u8, offset: usize) struct { line_no: usize, line: []const u8 } {
    var line_no: usize = 1;
    var start: usize = 0;
    for (src[0..offset], 0..) |ch, i| {
        if (ch == '\n') {
            line_no += 1;
            start = i + 1;
        }
    }
    const end = std.mem.indexOfScalarPos(u8, src, offset, '\n') orelse src.len;
    return .{ .line_no = line_no, .line = src[start..end] };
}

fn stripLineComment(line: []const u8) []const u8 {
    if (std.mem.indexOf(u8, line, "//")) |idx| {
        return std.mem.trim(u8, line[0..idx], " \t\r");
    }
    return std.mem.trim(u8, line, " \t\r");
}

fn isAllowlistedMetalHelper(src: []const u8, line_start: usize, code_line: []const u8) bool {
    if (!std.mem.eql(u8, code_line, "return Error.EncoderBeginFailed;")) return false;
    // Allow only immediately inside `blitCopy`/`blitFill` translating `c.qs_cmdbuf_blit_*` failures.
    if (line_start == 0) return false;
    const prev_end = line_start - 1;
    const prev_start = if (std.mem.lastIndexOfScalar(u8, src[0..prev_end], '\n')) |nl| nl + 1 else 0;
    const prev_line = stripLineComment(src[prev_start..prev_end]);
    return std.mem.indexOf(u8, prev_line, "c.qs_cmdbuf_blit_") != null;
}

fn isAllowed(file_name: []const u8, src: []const u8, offset: usize, code_line: []const u8) bool {
    const start = if (std.mem.lastIndexOfScalar(u8, src[0..offset], '\n')) |nl| nl + 1 else 0;
    if (std.mem.eql(u8, file_name, "metal.zig") and isAllowlistedMetalHelper(src, start, code_line)) {
        return true;
    }
    for (allowlist) |rule| {
        if (std.mem.eql(u8, rule.file, "metal.zig") and std.mem.eql(u8, rule.substring, "return Error.EncoderBeginFailed;")) {
            continue; // handled strictly via isAllowlistedMetalHelper above
        }
        if (std.mem.eql(u8, rule.file, file_name) and std.mem.indexOf(u8, code_line, rule.substring) != null) {
            return true;
        }
    }
    return false;
}

pub const Finding = struct {
    line_no: usize,
    line: []const u8,
};

pub fn auditSource(file_name: []const u8, src: [:0]const u8, out_finding: ?*Finding) AuditError!void {
    var tok = std.zig.Tokenizer.init(src);
    while (true) {
        const t = tok.next();
        if (t.tag == .eof) break;
        if (t.tag != .identifier) continue;
        const ident = src[t.loc.start..t.loc.end];
        if (!isForbiddenErrorIdent(ident)) continue;

        const info = lineBounds(src, t.loc.start);
        const code_line = stripLineComment(info.line);
        if (!isAllowed(file_name, src, t.loc.start, code_line)) {
            if (out_finding) |f| {
                f.* = .{ .line_no = info.line_no, .line = code_line };
            }
            return AuditError.UnexpectedBackendLifecycleRefusal;
        }
    }
}

fn isTestFile(name: []const u8) bool {
    return std.mem.endsWith(u8, name, "_test.zig") or std.mem.endsWith(u8, name, "_tests.zig");
}

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const io = init.io;

    var arg_list: std.ArrayListUnmanaged([]const u8) = .empty;
    defer arg_list.deinit(gpa);
    var it = try init.minimal.args.iterateAllocator(gpa);
    defer it.deinit();
    while (it.next()) |a| try arg_list.append(gpa, a);

    if (arg_list.items.len != 2) {
        std.debug.print("usage: cmdbuf-refusal-audit <src_backend_dir>\n", .{});
        std.process.exit(1);
    }
    const backend_dir = arg_list.items[1];

    var dir = try std.Io.Dir.cwd().openDir(io, backend_dir, .{ .iterate = true });
    defer dir.close(io);
    var dir_it = dir.iterate();
    var files_checked: usize = 0;
    while (try dir_it.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!std.mem.endsWith(u8, entry.name, ".zig")) continue;
        if (isTestFile(entry.name)) continue;

        const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ backend_dir, entry.name });
        defer gpa.free(full_path);
        const src = try std.Io.Dir.cwd().readFileAllocOptions(
            io,
            full_path,
            gpa,
            .limited(4 * 1024 * 1024),
            .of(u8),
            0,
        );
        defer gpa.free(src);

        var finding: Finding = undefined;
        auditSource(entry.name, src, &finding) catch {
            std.debug.print(
                "cmdbuf-refusal-audit FAIL ({s}:{d}): unexpected backend lifecycle refusal: {s}\n",
                .{ full_path, finding.line_no, finding.line },
            );
            std.process.exit(1);
        };
        files_checked += 1;
    }

    if (files_checked == 0) {
        std.debug.print("cmdbuf-refusal-audit FAIL: no .zig files found in {s}\n", .{backend_dir});
        std.process.exit(1);
    }
}

// ── Unit Tests ───────────────────────────────────────────────────────────────

test "cmdbuf-refusal-audit: rejects all deleted cuda.zig lifecycle refusal branches" {
    const cases = [_][:0]const u8{
        "fn drain(c: *Command) Error!void { if (!c.submitted) return error.CommandBufferExecutionFailed; }",
        "fn beginCompute(p: H) Error!H { if (c.submitted or c.encoding) return error.EncoderBeginFailed; }",
        "fn launch(p: H) void { if (!c.encoding or c.submitted) { c.failure = error.EncoderBeginFailed; return; } }",
        "fn commit(p: H) Error!void { if (c.submitted or c.encoding) return error.CommandBufferCommitFailed; }",
        "fn signalEvent(p: H) Error!void { if (c.submitted or c.encoding) return error.SharedEventOpFailed; }",
    };
    for (cases) |src| {
        try std.testing.expectError(AuditError.UnexpectedBackendLifecycleRefusal, auditSource("cuda.zig", src, null));
    }
}

test "cmdbuf-refusal-audit: rejects synthetic metal.zig lifecycle refusal and allows real API translations" {
    try std.testing.expectError(
        AuditError.UnexpectedBackendLifecycleRefusal,
        auditSource("metal.zig", "fn commit(cmd: *anyopaque) Error!void { if (committed) return Error.CommandBufferCommitFailed; }", null),
    );
    try std.testing.expectError(
        AuditError.UnexpectedBackendLifecycleRefusal,
        auditSource("hip.zig", "fn begin(cmd: *anyopaque) Error!void { return Error.EncoderBeginFailed; }", null),
    );

    try auditSource("cuda.zig", "fn sync(s: *Stream) Error!void { try check(s.d.cu.cuStreamSynchronize(s.raw), \"sync\", error.CommandBufferExecutionFailed); }", null);
    try auditSource("metal.zig", "fn commit(cmd: *anyopaque) Error!void { if (c.qs_cmdbuf_commit(cmd) != 0) return Error.CommandBufferCommitFailed; }", null);
    try auditSource("metal.zig", "fn blitCopy() Error!void {\n    if (c.qs_cmdbuf_blit_copy(cb, s, 0, d, 0, n) != 0) {\n        return Error.EncoderBeginFailed;\n    }\n}", null);
    try auditSource("registry.zig", "fn wait(cmd: *anyopaque) Error!void { if (c.cmd_wait(cmd, &t) != 0) return Error.CommandBufferExecutionFailed; }", null);
    // Comments mentioning error names are ignored.
    try auditSource("cuda.zig", "// CommandBufferCommitFailed is owned by encoder.zig\nfn ok() void {}", null);
}
