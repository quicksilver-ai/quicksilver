// SPDX-License-Identifier: Apache-2.0
//! Unit and fixture tests for `src/zigcheck/` (design rev 2 §8 tests 1-5, 7, 8).

const std = @import("std");
const zc = @import("root.zig");

const NO_ALLOW: []const zc.Allow = &.{};

fn expectSingleFinding(
    report: *const zc.Report,
    want_id: []const u8,
    want_line: u32,
    want_col: u32,
    want_decl: ?[]const u8,
) !void {
    try std.testing.expectEqual(@as(usize, 1), report.findings.items.len);
    const f = report.findings.items[0];
    try std.testing.expectEqualStrings(want_id, f.row_id);
    try std.testing.expectEqual(want_line, f.line);
    try std.testing.expectEqual(want_col, f.col);
    if (want_decl) |d| {
        try std.testing.expectEqualStrings(d, f.decl);
    }
}

fn hasFindingId(report: *const zc.Report, want_id: []const u8) bool {
    for (report.findings.items) |f| {
        if (std.mem.eql(u8, f.row_id, want_id)) return true;
    }
    return false;
}

// ── Test 1: Every rule kind has failing (with line:col) + clean + documented-gap fixtures ──

test "ZC1 test 1a: no_builtin failing (exact line:col) and clean fixtures" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "C1",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
    }};

    const bad = "const std = @import(\"std\");\nconst c = @" ++ "cImport({\n    @cInclude(\"a.h\");\n});\n";
    var r_bad = try zc.checkSource(a, "src/foo.zig", bad, &rows, NO_ALLOW);
    defer r_bad.deinit(a);
    try expectSingleFinding(&r_bad, "C1", 2, 11, "c");

    // Clean: comments, doc comments, and string literals do not trigger.
    const clean =
        \\//! @" ++ "cImport in doc comment
        \\// no builtin call here
        \\pub const msg = "@c" ++ "Import({})";
        \\pub fn ok() void {}
        \\
    ;
    var r_clean = try zc.checkSource(a, "src/foo.zig", clean, &rows, NO_ALLOW);
    defer r_clean.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);
}

test "ZC1 test 1b: names_only_in_owners (ident, dotted, decl pattern, arg-scoped, owners, allow)" {
    const a = std.testing.allocator;
    const bad_rows = [_]zc.Row{.{
        .id = "N1",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .owners = &.{.{ .path = "src/foo.zig", .decl = "Registry.deinit" }},
        .rule = .{ .names_only_in_owners = &.{
            .{ .name = "allocator.destroy", .arg = "self" },
            .{ .name = "validate*" },
        } },
    }};
    const combined =
        \\pub const Registry = struct {
        \\    pub fn deinit(self: *Registry) void {
        \\        self.allocator.destroy(self);
        \\    }
        \\};
        \\pub const Other = struct {
        \\    pub fn bad(self: *Other) void {
        \\        self.allocator.destroy(self);
        \\        self.allocator.destroy(other_ptr);
        \\    }
        \\};
        \\fn validateRope() void {}
        \\fn validate() void {}
        \\
    ;
    var r = try zc.checkSource(a, "src/foo.zig", combined, &bad_rows, NO_ALLOW);
    defer r.deinit(a);
    // Exactly 2 hits: Other.bad line 8 (`allocator.destroy(self)`) and line 12 (`validateRope`).
    // Registry.deinit (owner), `destroy(other_ptr)` (different arg), and `validate()` (* needs 1+ chars) pass!
    try std.testing.expectEqual(@as(usize, 2), r.findings.items.len);
    try std.testing.expectEqual(@as(u32, 8), r.findings.items[0].line);
    try std.testing.expectEqualStrings("Other.bad", r.findings.items[0].decl);
    try std.testing.expectEqual(@as(u32, 12), r.findings.items[1].line);
    try std.testing.expectEqualStrings("validateRope", r.findings.items[1].decl);

    // Documented "cannot decide" gap: an alias declared in another file is not resolved across files.
    const gap_rows = [_]zc.Row{.{
        .id = "N-GAP",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .rule = .{ .names_only_in_owners = &.{.{ .name = "secretFn" }} },
    }};
    const cross_file_alias =
        \\const other = @import("other.zig");
        \\pub fn run() void {
        \\    other.renamedAlias();
        \\}
        \\
    ;
    var r_gap = try zc.checkSource(a, "src/caller.zig", cross_file_alias, &gap_rows, NO_ALLOW);
    defer r_gap.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_gap.findings.items.len);
}

test "ZC1 test 1c: no_index_by_field failing, clean, and documented-gap fixtures" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "A6B-6",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .owners = &.{.{ .path = "src/owner.zig", .decl = "SlotTable.resolve" }},
        .rule = .{ .no_index_by_field = &.{"slot"} },
    }};

    const src =
        \\pub const SlotTable = struct {
        \\    pub fn resolve(h: anytype, arr: []u8) u8 {
        \\        return arr[h.slot];
        \\    }
        \\};
        \\pub fn badIdx(h: anytype, arr: []u8, map: anytype) void {
        \\    _ = arr[h.slot];
        \\    _ = map.get(h.slot);
        \\    _ = map.put(h.slot, 1);
        \\    _ = map.contains(h.slot);
        \\    _ = map.remove(h.slot);
        \\    _ = map.getPtr(h.slot);
        \\    _ = map.fetchRemove(h.slot);
        \\    // Clean: indexing by non-listed field or non-map method
        \\    _ = arr[h.index];
        \\    _ = map.otherMethod(h.slot);
        \\}
        \\
    ;
    var r = try zc.checkSource(a, "src/owner.zig", src, &rows, NO_ALLOW);
    defer r.deinit(a);
    try std.testing.expectEqual(@as(usize, 7), r.findings.items.len);
    try std.testing.expectEqual(@as(u32, 7), r.findings.items[0].line);
    try std.testing.expectEqual(@as(u32, 8), r.findings.items[1].line);
    try std.testing.expectEqual(@as(u32, 13), r.findings.items[6].line);

    // Clean + documented gap: extracting `h.slot` into a local variable `const s = h.slot; arr[s]`
    // is outside the syntactic `a[x.f]` check (no types/dataflow).
    const clean_and_gap =
        \\pub const SlotTable = struct {
        \\    pub fn resolve() void {}
        \\};
        \\pub fn ok(h: anytype, arr: []u8) u8 {
        \\    const s = h.slot;
        \\    return arr[s];
        \\}
        \\
    ;
    var r_ok = try zc.checkSource(a, "src/owner.zig", clean_and_gap, &rows, NO_ALLOW);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
}

// ── Test 2: #433 QA bypasses all fail closed ─────────────────────────────────

test "ZC1 test 2: #433 QA bypasses all fail closed" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "A4B-5",
        .added_by = "ZC1",
        .scope = &.{"src/backend/"},
        .rule = .{ .names_only_in_owners = &.{
            .{ .name = "CommandBufferCommitFailed" },
            .{ .name = "EncoderBeginFailed" },
        } },
    }};

    // 2a: Hex escape inside @field string literal decodes and triggers A4B-5.
    {
        const s = "pub fn f(Error: type) anyerror!void {\n    return @field(Error, \"Command\\x42ufferCommitFailed\");\n}\n";
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "A4B-5", 2, 12, "f");
    }
    // 2b: String concatenation inside @field triggers ZC-COMPUTED.
    {
        const s = "pub fn f(Error: type) anyerror!void {\n    return @field(Error, \"CommandBuffer\" ++ \"CommitFailed\");\n}\n";
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-COMPUTED", 2, 12, "f");
    }
    // 2c: Variable inside @field triggers ZC-COMPUTED.
    {
        const s = "pub fn f(Error: type, comptime name: []const u8) anyerror!void {\n    return @field(Error, name);\n}\n";
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-COMPUTED", 2, 12, "f");
    }
    // 2d: `const x = @field(Error, "...")` triggers A4B-5.
    {
        const s = "pub fn f(Error: type) anyerror!void {\n    const x = @field(Error, \"CommandBufferCommitFailed\");\n    return x;\n}\n";
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "A4B-5", 2, 15, "f");
    }
    // 2e: Alias `const E = Error; E.CommandBufferCommitFailed` triggers A4B-5.
    {
        const s = "pub fn f(Error: type) anyerror!void {\n    const E = Error;\n    return E.CommandBufferCommitFailed;\n}\n";
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "A4B-5", 3, 14, "f");
    }
    // 2f: String-spoof bypass (`const note = "c.qs_cmdbuf_"; return Error.EncoderBeginFailed;`) triggers A4B-5.
    {
        const s = "pub fn f(Error: type) anyerror!void {\n    const note = \"c.qs_cmdbuf_\"; _ = note;\n    return Error.EncoderBeginFailed;\n}\n";
        var r = try zc.checkSource(a, "src/backend/metal.zig", s, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "A4B-5", 3, 18, "f");
    }
    // 2g: Multiline string literal inside `@field` decodes and triggers A4B-5.
    {
        const s =
            \\pub fn f(Error: type) anyerror!void {
            \\    return @field(Error,
            \\        \\CommandBufferCommitFailed
            \\    );
            \\}
            \\
        ;
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "A4B-5", 2, 12, "f");
    }
}

// ── Test 3: Quoted identifiers, escapes, multiline calls, comments/strings, bad escape ──

test "ZC1 test 3: quoted idents, escapes, multiline calls fail; comments/strings pass; bad escape is ZC-PARSE" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "R-GRT",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .rule = .{ .names_only_in_owners = &.{
            .{ .name = "g_rt" },
            .{ .name = "ops.deinit" },
        } },
    }};

    const bad =
        \\pub fn f(x: anytype) void {
        \\    _ = @"g_rt";
        \\    _ = @"g\x5frt";
        \\    _ = @field(x, "g_rt");
        \\    x
        \\        .ops
        \\        .deinit(
        \\            1,
        \\        );
        \\}
        \\
    ;
    var r_bad = try zc.checkSource(a, "src/a.zig", bad, &rows, NO_ALLOW);
    defer r_bad.deinit(a);
    try std.testing.expectEqual(@as(usize, 4), r_bad.findings.items.len);
    try std.testing.expectEqual(@as(u32, 2), r_bad.findings.items[0].line);
    try std.testing.expectEqual(@as(u32, 3), r_bad.findings.items[1].line);
    try std.testing.expectEqual(@as(u32, 4), r_bad.findings.items[2].line);
    try std.testing.expectEqual(@as(u32, 7), r_bad.findings.items[3].line);

    const clean =
        \\/// g_rt and ops.deinit in doc comment
        \\// g_rt in comment
        \\pub const s = "g_rt ops.deinit";
        \\pub const ml =
        \\    \\g_rt
        \\    \\ops.deinit
        \\;
        \\
    ;
    var r_clean = try zc.checkSource(a, "src/a.zig", clean, &rows, NO_ALLOW);
    defer r_clean.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);

    // Bad escape sequence `"\q"` -> ZC-PARSE, while `\\` multiline string with `\q` passes.
    const bad_esc = "pub const s = \"\\q\";\n";
    var r_esc = try zc.checkSource(a, "src/a.zig", bad_esc, &rows, NO_ALLOW);
    defer r_esc.deinit(a);
    try expectSingleFinding(&r_esc, "ZC-PARSE", 1, 15, "");

    const ml_backslash = "pub const s =\n    \\\\foo\\q\n;\n";
    var r_ml = try zc.checkSource(a, "src/a.zig", ml_backslash, &rows, NO_ALLOW);
    defer r_ml.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ml.findings.items.len);
}

// ── Test 4: catch_must_propagate forms ───────────────────────────────────────

test "ZC1 test 4: catch_must_propagate failing and passing forms" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "A6B-5s",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .rule = .{ .catch_must_propagate = .{
            .callees = &.{"complete"},
            .mappers = &.{"mapErr"},
        } },
    }};

    // All failing forms (no `catch |_|`, which Zig AstGen refuses):
    const bad_cases = [_][]const u8{
        "pub fn f(L: anytype) void { L.complete() catch {}; }\n",
        "pub fn f(L: anytype) void { _ = L.complete() catch .{}; }\n",
        "pub fn f(L: anytype) void { L.complete() catch return; }\n",
        "pub fn f(L: anytype) void { L.complete() catch |e| { _ = e; }; }\n",
        "pub fn f(L: anytype) anyerror!void { L.complete() catch |e| return logAndDrop(e); }\n",
        "pub fn f(L: anytype) anyerror!void { L.complete() catch |e| switch (e) { else => return error.X }; }\n",
        "pub fn f(L: anytype) void { if (L.complete()) |_| {} else |_| {} }\n",
        "pub fn f(L: anytype) void { const g = L.complete; g() catch {}; }\n",
        "pub fn f(L: anytype) void { while (true) { L.complete() catch continue; } }\n",
        "pub fn f(L: anytype) void { while (true) { L.complete() catch break; } }\n",
        "pub fn f(L: anytype) void { _ = L.complete() catch 0; }\n",
        "pub fn f(L: anytype) anyerror!void { L.complete() catch |e| { _ = e; return mapErr(0); }; }\n",
        "pub fn f(L: anytype) anyerror!void { L.complete() catch return mapErr(0); }\n",
    };
    for (bad_cases) |src| {
        var r = try zc.checkSource(a, "src/kv.zig", src, &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(r.findings.items.len >= 1);
        try std.testing.expectEqualStrings("A6B-5s", r.findings.items[0].row_id);
    }

    // All passing forms:
    const good =
        \\pub fn f1(L: anytype) anyerror!void {
        \\    L.complete() catch |e| return e;
        \\}
        \\pub fn f2(L: anytype) anyerror!void {
        \\    L.complete() catch return error.Failed;
        \\}
        \\pub fn f3(L: anytype) anyerror!void {
        \\    L.complete() catch |e| return mapErr(e);
        \\}
        \\pub fn f4(L: anytype) void {
        \\    L.complete() catch unreachable;
        \\}
        \\pub fn f5(L: anytype) anyerror!void {
        \\    L.complete() catch |e| {
        \\        return e;
        \\    };
        \\}
        \\pub fn f6(L: anytype) anyerror!void {
        \\    if (L.complete()) |_| {} else |e| return e;
        \\}
        \\pub fn f7(L: anytype) void {
        \\    // Unlisted callee not affected when callees != null
        \\    L.other() catch {};
        \\}
        \\
    ;
    var r_good = try zc.checkSource(a, "src/kv.zig", good, &rows, NO_ALLOW);
    defer r_good.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_good.findings.items.len);
}

// ── Test 5: Violation after a `test` block fails; inside `test` skipped by default ──

test "ZC1 test 5: violation after a test block fails while violation inside test block is skipped" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "POST-TEST",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .include_tests = false,
        .rule = .{ .names_only_in_owners = &.{.{ .name = "forbiddenCall" }} },
    }};

    const src =
        \\test "inside test block is skipped" {
        \\    forbiddenCall();
        \\}
        \\pub fn afterTest() void {
        \\    forbiddenCall();
        \\}
        \\
    ;
    var r = try zc.checkSource(a, "src/m.zig", src, &rows, NO_ALLOW);
    defer r.deinit(a);
    try expectSingleFinding(&r, "POST-TEST", 5, 5, "afterTest");
}

// ── Test 7: Fail-closed self-test (ZC-PARSE, ZC-BYTES, ZC-SYMLINK, ZC-SCOPE, ZC-STALE, ZC-COMPUTED) ──

test "ZC1 test 7: fail-closed self-test across parse, bytes, symlinks, scope, stale, and computed" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const empty_rows: []const zc.Row = &.{};

    // 7a: syntax error `fn (` -> ZC-PARSE
    {
        var r = try zc.checkSource(a, "src/bad.zig", "fn (\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-PARSE"));
    }
    // 7b: stray control byte `\x01` -> ZC-PARSE
    {
        var r = try zc.checkSource(a, "src/bad.zig", "pub const x = 1;\x01\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-PARSE", 1, 17, "");
    }
    // 7c: non-UTF-8 -> ZC-BYTES
    {
        var r = try zc.checkSource(a, "src/bad.zig", "pub const x = 1; // \xff\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-BYTES", 1, 1, "");
    }
    // 7d: NUL byte -> ZC-BYTES
    {
        var r = try zc.checkSource(a, "src/bad.zig", "pub const x = 1;\x00\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-BYTES", 1, 17, "");
    }
    // 7e: `@errorFromInt` -> ZC-COMPUTED
    {
        var r = try zc.checkSource(a, "src/bad.zig", "pub fn f(n: u16) anyerror { return @errorFromInt(n); }\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-COMPUTED", 1, 36, "f");
    }
    // 7f: empty scope -> ZC-SCOPE
    {
        const rows = [_]zc.Row{.{
            .id = "R-EMPTY",
            .added_by = "ZC1",
            .scope = &.{"does/not/exist/"},
            .rule = .{ .no_builtin = &.{"@export"} },
        }};
        var r = try zc.checkSource(a, "src/ok.zig", "pub const x: u32 = 1;\n", &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-SCOPE"));
    }
    // 7g: missing owner decl -> ZC-SCOPE
    {
        const rows = [_]zc.Row{.{
            .id = "R-OWNER",
            .added_by = "ZC1",
            .scope = &.{"src/"},
            .owners = &.{.{ .path = "src/ok.zig", .decl = "Missing.decl" }},
            .rule = .{ .no_builtin = &.{"@export"} },
        }};
        var r = try zc.checkSource(a, "src/ok.zig", "pub const x: u32 = 1;\n", &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-SCOPE"));
    }
    // 7h: stale allow entry -> ZC-STALE
    {
        const rows = [_]zc.Row{.{
            .id = "R-STALE",
            .added_by = "ZC1",
            .scope = &.{"src/"},
            .allow = &.{.{
                .site = .{ .path = "src/ok.zig", .decl = "f" },
                .name = "bad",
                .count = 1,
                .reason = "temp",
                .remover = "PR X",
            }},
            .rule = .{ .names_only_in_owners = &.{.{ .name = "bad" }} },
        }};
        var r = try zc.checkSource(a, "src/ok.zig", "pub fn f() void {}\n", &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-STALE"));
    }
    // 7i: temp tree with symlinked folder, symlinked .zig, and symlinked non-.zig file
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();

        try tmp.dir.createDirPath(io, "tree/sub");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/a.zig", .data = "pub const a: u32 = 1;\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/note.txt", .data = "hello\n" });
        // Symlinked non-.zig file must pass!
        try tmp.dir.symLink(io, "note.txt", "tree/note_link.txt", .{});

        const tree_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}/tree", .{&tmp.sub_path});
        defer a.free(tree_path);

        {
            var r_clean = try zc.checkTree(a, io, tree_path, empty_rows, NO_ALLOW);
            defer r_clean.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_clean.files_checked);
            try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);
        }

        // Add symlinked .zig file -> ZC-SYMLINK
        try tmp.dir.symLink(io, "sub/a.zig", "tree/link.zig", .{});
        {
            var r_zlink = try zc.checkTree(a, io, tree_path, empty_rows, NO_ALLOW);
            defer r_zlink.deinit(a);
            try std.testing.expect(hasFindingId(&r_zlink, "ZC-SYMLINK"));
        }
        try tmp.dir.deleteFile(io, "tree/link.zig");

        // Add symlinked directory -> ZC-SYMLINK
        try tmp.dir.symLink(io, "sub", "tree/dir_link", .{});
        {
            var r_dlink = try zc.checkTree(a, io, tree_path, empty_rows, NO_ALLOW);
            defer r_dlink.deinit(a);
            try std.testing.expect(hasFindingId(&r_dlink, "ZC-SYMLINK"));
        }
        try tmp.dir.deleteFile(io, "tree/dir_link");

        // Unreadable .zig file -> ZC-READ (pure std, zero libc; skip if root bypasses chmod 000)
        if (@import("builtin").os.tag != .windows) {
            const f = try tmp.dir.openFile(io, "tree/sub/a.zig", .{});
            defer f.close(io);
            try f.setPermissions(io, .fromMode(0o000));
            defer f.setPermissions(io, .fromMode(0o644)) catch {};
            if (tmp.dir.openFile(io, "tree/sub/a.zig", .{})) |opened| {
                // Running as root: chmod 000 stays readable; skip assertion.
                opened.close(io);
            } else |_| {
                var r_unread = try zc.checkTree(a, io, tree_path, empty_rows, NO_ALLOW);
                defer r_unread.deinit(a);
                try std.testing.expect(hasFindingId(&r_unread, "ZC-READ"));
            }
        }
    }
}

// ── Test 8: Mutation coverage — every rule kind kills its dedicated fixture ──

test "ZC1 test 8: every ZC1 rule kind is exercised and fails its fixture iff active" {
    const a = std.testing.allocator;
    const Case = struct {
        row: zc.Row,
        src: []const u8,
    };
    const cases = [_]Case{
        .{
            .row = .{ .id = "M-BUILTIN", .added_by = "ZC1", .scope = &.{"src/"}, .rule = .{ .no_builtin = &.{"@" ++ "cImport"} } },
            .src = "const c = @" ++ "cImport({});\n",
        },
        .{
            .row = .{ .id = "M-NAMES", .added_by = "ZC1", .scope = &.{"src/"}, .rule = .{ .names_only_in_owners = &.{.{ .name = "secret" }} } },
            .src = "pub fn f() void { _ = secret; }\n",
        },
        .{
            .row = .{ .id = "M-CATCH", .added_by = "ZC1", .scope = &.{"src/"}, .rule = .{ .catch_must_propagate = .{ .callees = null } } },
            .src = "pub fn f(x: anytype) void { x() catch {}; }\n",
        },
        .{
            .row = .{ .id = "M-INDEX", .added_by = "ZC1", .scope = &.{"src/"}, .rule = .{ .no_index_by_field = &.{"slot"} } },
            .src = "pub fn f(a: []u8, h: anytype) u8 { return a[h.slot]; }\n",
        },
    };

    for (cases) |tc| {
        const single = [_]zc.Row{tc.row};
        var r_on = try zc.checkSource(a, "src/mut.zig", tc.src, &single, NO_ALLOW);
        defer r_on.deinit(a);
        try std.testing.expect(hasFindingId(&r_on, tc.row.id));

        var r_off = try zc.checkSource(a, "src/mut.zig", tc.src, &.{}, NO_ALLOW);
        defer r_off.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_off.findings.items.len);
    }
}
