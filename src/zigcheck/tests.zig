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

    // Clean: comments, doc comments, and string literals containing the literal builtin name do not trigger.
    const clean =
        "//! @" ++ "cImport({}) in doc comment\n" ++
        "// @" ++ "cImport({}) in line comment\n" ++
        "pub const msg = \"@" ++ "cImport({})\";\n" ++
        "pub fn ok() void {}\n";
    var r_clean = try zc.checkSource(a, "src/foo.zig", clean, &rows, NO_ALLOW);
    defer r_clean.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);
}

test "ZC1 test 1b: names_only_in_owners (ident, dotted, decl pattern, arg-scoped, F1 non-call, owners, allow)" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const bad_rows = [_]zc.Row{.{
        .id = "N1",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .owners = &.{.{ .path = "src/foo.zig", .decl = "Registry.deinit" }},
        .rule = .{ .names_only_in_owners = &.{
            .{ .name = "allocator.destroy", .arg = "self" },
            .{ .name = "std.mem.Allocator.destroy", .arg = "self" },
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
        \\        const d = std.mem.Allocator.destroy;
        \\        d(self.allocator, self);
        \\        @call(.auto, std.mem.Allocator.destroy, .{ self.allocator, self });
        \\    }
        \\};
        \\fn validateRope() void {}
        \\fn validate() void {}
        \\
    ;
    var r = try zc.checkSource(a, "src/foo.zig", combined, &bad_rows, NO_ALLOW);
    defer r.deinit(a);
    // 4 hits:
    //  line 8: direct `self.allocator.destroy(self)`
    //  line 10: F1 aliasing `std.mem.Allocator.destroy` outside direct call
    //  line 12: F1 `@call(.auto, std.mem.Allocator.destroy, ...)` outside direct call
    //  line 15: `validateRope`
    // Registry.deinit (owner), `destroy(other_ptr)` (different arg), and `validate()` (* needs 1+ chars) pass!
    try std.testing.expectEqual(@as(usize, 4), r.findings.items.len);
    try std.testing.expectEqual(@as(u32, 8), r.findings.items[0].line);
    try std.testing.expectEqualStrings("Other.bad", r.findings.items[0].decl);
    try std.testing.expectEqual(@as(u32, 10), r.findings.items[1].line);
    try std.testing.expectEqualStrings("Other.bad", r.findings.items[1].decl);
    try std.testing.expectEqual(@as(u32, 12), r.findings.items[2].line);
    try std.testing.expectEqualStrings("Other.bad", r.findings.items[2].decl);
    try std.testing.expectEqual(@as(u32, 15), r.findings.items[3].line);
    try std.testing.expectEqualStrings("validateRope", r.findings.items[3].decl);

    // Documented "cannot decide" gap: an owner file re-exporting an alias `pub const renamedAlias = secretFn;`
    // is allowed inside the owner, and a caller in another file calling `other.renamedAlias()` is not resolved across files.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tree/src");
    try tmp.dir.writeFile(io, .{
        .sub_path = "tree/src/other.zig",
        .data = "pub fn secretFn() void {}\npub const renamedAlias = secretFn;\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = "tree/src/caller.zig",
        .data = "const other = @import(\"other.zig\");\npub fn run() void { other.renamedAlias(); }\n",
    });
    const tree_path = try tmp.dir.realPathFileAlloc(io, "tree", a);
    defer a.free(tree_path);

    const gap_rows = [_]zc.Row{.{
        .id = "N-GAP",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .owners = &.{.{ .path = "src/other.zig" }},
        .rule = .{ .names_only_in_owners = &.{.{ .name = "secretFn" }} },
    }};
    var r_gap = try zc.checkTree(a, io, tree_path, &gap_rows, NO_ALLOW);
    defer r_gap.deinit(a);
    try std.testing.expectEqual(@as(usize, 2), r_gap.files_checked);
    try std.testing.expectEqual(@as(usize, 0), r_gap.findings.items.len);
}

test "ZC1 test 1c: no_index_by_field failing (incl. F5 casts/arith/slices/@field), clean, and documented-gap fixtures" {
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
        \\    _ = arr[@intCast(h.slot)];
        \\    _ = arr[h.slot + 0];
        \\    _ = arr[h.slot..][0];
        \\    _ = arr[0..h.slot];
        \\    _ = map.get(@as(u32, h.slot));
        \\    _ = arr[@field(h, "slot")];
        \\    // Clean: indexing by non-listed field or non-map method
        \\    _ = arr[h.index];
        \\    _ = map.otherMethod(h.slot);
        \\}
        \\
    ;
    var r = try zc.checkSource(a, "src/owner.zig", src, &rows, NO_ALLOW);
    defer r.deinit(a);
    try std.testing.expectEqual(@as(usize, 13), r.findings.items.len);
    const want_lines = [_]u32{ 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19 };
    for (want_lines, 0..) |wl, i| {
        try std.testing.expectEqual(wl, r.findings.items[i].line);
        try std.testing.expectEqualStrings("A6B-6", r.findings.items[i].row_id);
        try std.testing.expectEqualStrings("badIdx", r.findings.items[i].decl);
    }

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

    // All failing forms with exact line:col (no `catch |_|`, which Zig AstGen refuses):
    const BadCase = struct { src: []const u8, line: u32, col: u32 };
    const bad_cases = [_]BadCase{
        .{ .src = "pub fn f(L: anytype) void { L.complete() catch {}; }\n", .line = 1, .col = 42 },
        .{ .src = "pub fn f(L: anytype) void { _ = L.complete() catch .{}; }\n", .line = 1, .col = 46 },
        .{ .src = "pub fn f(L: anytype) void { L.complete() catch return; }\n", .line = 1, .col = 42 },
        .{ .src = "pub fn f(L: anytype) void { L.complete() catch |e| { _ = e; }; }\n", .line = 1, .col = 42 },
        .{ .src = "pub fn f(L: anytype) anyerror!void { L.complete() catch |e| return logAndDrop(e); }\n", .line = 1, .col = 51 },
        .{ .src = "pub fn f(L: anytype) anyerror!void { L.complete() catch |e| switch (e) { else => return error.X }; }\n", .line = 1, .col = 51 },
        .{ .src = "pub fn f(L: anytype) void { if (L.complete()) |_| {} else |_| {} }\n", .line = 1, .col = 54 },
        .{ .src = "pub fn f(L: anytype) void { while (L.complete()) |_| {} else |_| {} }\n", .line = 1, .col = 57 },
        .{ .src = "pub fn f(L: anytype) void { const r = L.complete(); r catch {}; }\n", .line = 1, .col = 49 },
        .{ .src = "pub fn f(L: anytype) void { const r = L.complete(); if (r) |_| {} else |_| {} }\n", .line = 1, .col = 49 },
        .{ .src = "pub fn f(L: anytype) anyerror!void { _ = try wrap(L.complete()); }\n", .line = 1, .col = 61 },
        .{ .src = "pub fn f(L: anytype) void { const g = L.complete; g() catch {}; }\n", .line = 1, .col = 41 },
        .{ .src = "pub fn f(L: anytype) void { while (true) { L.complete() catch continue; } }\n", .line = 1, .col = 57 },
        .{ .src = "pub fn f(L: anytype) void { while (true) { L.complete() catch break; } }\n", .line = 1, .col = 57 },
        .{ .src = "pub fn f(L: anytype) void { _ = L.complete() catch 0; }\n", .line = 1, .col = 46 },
        .{ .src = "pub fn f(L: anytype) anyerror!void { L.complete() catch |e| { _ = e; return mapErr(0); }; }\n", .line = 1, .col = 51 },
        .{ .src = "pub fn f(L: anytype) anyerror!void { L.complete() catch return mapErr(0); }\n", .line = 1, .col = 51 },
    };
    for (bad_cases) |tc| {
        var r = try zc.checkSource(a, "src/kv.zig", tc.src, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "A6B-5s", tc.line, tc.col, "f");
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
        \\pub fn f7(L: anytype) anyerror!void {
        \\    while (L.complete()) |_| {} else |e| return e;
        \\}
        \\pub fn f8(L: anytype) anyerror!void {
        \\    try L.complete();
        \\}
        \\pub fn f9(L: anytype) anyerror!void {
        \\    return L.complete();
        \\}
        \\pub fn f10(L: anytype) void {
        \\    // Unlisted callee not affected when callees != null
        \\    L.other() catch {};
        \\}
        \\
    ;
    var r_good = try zc.checkSource(a, "src/kv.zig", good, &rows, NO_ALLOW);
    defer r_good.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_good.findings.items.len);
}

// ── Test 5: Violation after a `test` block fails; inside `test` skipped by default; *_tests.zig checked (F6) ──

test "ZC1 test 5: violation after a test block fails; *_test.zig skipped while *_tests.zig is checked" {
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

    // F6: `*_tests.zig` is NOT exempted when `include_tests = false`; `*_test.zig` IS exempted.
    var r_tests = try zc.checkSource(a, "src/foo_tests.zig", src, &rows, NO_ALLOW);
    defer r_tests.deinit(a);
    try expectSingleFinding(&r_tests, "POST-TEST", 5, 5, "afterTest");

    // `*_test.zig` is skipped for this rule (need a non-test file in scope so ZC-SCOPE doesn't fire).
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.createDirPath(io, "tree/src");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/src/ok.zig", .data = "pub fn ok() void {}\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/src/foo_test.zig", .data = src });
    const tree_path = try tmp.dir.realPathFileAlloc(io, "tree", a);
    defer a.free(tree_path);

    var r_test = try zc.checkTree(a, io, tree_path, &rows, NO_ALLOW);
    defer r_test.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_test.findings.items.len);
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
    // 7d2: file > 16 MiB -> ZC-BYTES (F8)
    {
        const big = try a.alloc(u8, zc.walk.MAX_FILE_BYTES + 1);
        defer a.free(big);
        @memset(big, ' ');
        var r = try zc.checkSource(a, "src/big.zig", big, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-BYTES", 1, 1, "");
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
    // 7g2: folder-prefix owner path `"src/"` does NOT match `"src/ok.zig"` (F7)
    {
        const rows = [_]zc.Row{.{
            .id = "R-DIR-OWNER",
            .added_by = "ZC1",
            .scope = &.{"src/"},
            .owners = &.{.{ .path = "src/" }},
            .rule = .{ .names_only_in_owners = &.{.{ .name = "secret" }} },
        }};
        var r = try zc.checkSource(a, "src/ok.zig", "pub fn f() void { _ = secret; }\n", &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "R-DIR-OWNER"));
        try std.testing.expect(hasFindingId(&r, "ZC-SCOPE"));
    }
    // 7h: stale allow entry -> ZC-STALE; hit count > allow.count -> excess reported; stale computed_allow -> ZC-STALE (F8)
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

        // 2 hits with allow.count = 1 -> 1st consumed, 2nd reported as R-STALE at line 3.
        var r_over = try zc.checkSource(a, "src/ok.zig", "pub fn f() void {\n    _ = bad;\n    _ = bad;\n}\n", &rows, NO_ALLOW);
        defer r_over.deinit(a);
        try expectSingleFinding(&r_over, "R-STALE", 3, 9, "f");

        // Stale computed_allow -> ZC-STALE.
        const stale_comp = [_]zc.Allow{.{
            .site = .{ .path = "src/ok.zig", .decl = "f" },
            .name = "@field",
            .count = 1,
            .reason = "temp",
            .remover = "PR X",
        }};
        var r_comp = try zc.checkSource(a, "src/ok.zig", "pub fn f() void {}\n", empty_rows, &stale_comp);
        defer r_comp.deinit(a);
        try std.testing.expect(hasFindingId(&r_comp, "ZC-STALE"));
    }
    // 7i: temp tree with symlinks, unreadable file & folder, nested zig-out (F3), .ZIG (F9),
    // `--skip-root-dir` (CI), and `resolveEntryKind(.unknown)` (F4)
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();

        try tmp.dir.createDirPath(io, "tree/sub");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/a.zig", .data = "pub const a: u32 = 1;\n" });
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/note.txt", .data = "hello\n" });
        // Symlinked non-.zig file must pass!
        try tmp.dir.symLink(io, "note.txt", "tree/note_link.txt", .{});

        const tree_path = try tmp.dir.realPathFileAlloc(io, "tree", a);
        defer a.free(tree_path);

        {
            var r_clean = try zc.checkTree(a, io, tree_path, empty_rows, NO_ALLOW);
            defer r_clean.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_clean.files_checked);
            try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);
        }

        // F4: direct test of `resolveEntryKind` when readdir returns `.unknown` (no d_type).
        {
            var tdir = try tmp.dir.openDir(io, "tree", .{});
            defer tdir.close(io);
            try std.testing.expectEqual(std.Io.File.Kind.directory, try zc.walk.resolveEntryKind(tdir, io, "sub", .unknown));
            try std.testing.expectEqual(std.Io.File.Kind.file, try zc.walk.resolveEntryKind(tdir, io, "note.txt", .unknown));
            try std.testing.expectEqual(std.Io.File.Kind.sym_link, try zc.walk.resolveEntryKind(tdir, io, "note_link.txt", .unknown));
            try std.testing.expectError(error.FileNotFound, zc.walk.resolveEntryKind(tdir, io, "does_not_exist", .unknown));
        }

        // F3: root `zig-out/` is skipped, but nested `sub/zig-out/evil.zig` MUST be walked and caught.
        const cimport_rows = [_]zc.Row{.{
            .id = "C1",
            .added_by = "ZC1",
            .scope = &.{"sub/"},
            .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
        }};
        try tmp.dir.createDirPath(io, "tree/zig-out");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/zig-out/ok.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_root_skip = try zc.checkTree(a, io, tree_path, &cimport_rows, NO_ALLOW);
            defer r_root_skip.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_root_skip.findings.items.len);
        }
        try tmp.dir.createDirPath(io, "tree/sub/zig-out");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/zig-out/evil.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_nested = try zc.checkTree(a, io, tree_path, &cimport_rows, NO_ALLOW);
            defer r_nested.deinit(a);
            try expectSingleFinding(&r_nested, "C1", 1, 11, "c");
        }
        try tmp.dir.deleteTree(io, "tree/sub/zig-out");
        try tmp.dir.deleteTree(io, "tree/zig-out");

        // CI toolchain dir: `extra_skip_root_dir` skips only at root, never nested.
        try tmp.dir.createDirPath(io, "tree/zig-toolchain/lib");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/zig-toolchain/lib/std.zig", .data = "pub fn f(n: u16) anyerror { return @errorFromInt(n); }\n" });
        {
            var r_tc = try zc.checkTreeWithOptions(a, io, tree_path, .{ .extra_skip_root_dir = "zig-toolchain" }, &cimport_rows, NO_ALLOW);
            defer r_tc.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_tc.findings.items.len);
        }
        try tmp.dir.createDirPath(io, "tree/sub/zig-toolchain");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/zig-toolchain/evil.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_tc_nested = try zc.checkTreeWithOptions(a, io, tree_path, .{ .extra_skip_root_dir = "zig-toolchain" }, &cimport_rows, NO_ALLOW);
            defer r_tc_nested.deinit(a);
            try expectSingleFinding(&r_tc_nested, "C1", 1, 11, "c");
        }
        try tmp.dir.deleteTree(io, "tree/sub/zig-toolchain");
        try tmp.dir.deleteTree(io, "tree/zig-toolchain");

        // F9 (case-insensitive APFS bypass): `sub/Evil.ZIG` MUST be walked and caught.
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/Evil.ZIG", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_upper = try zc.checkTree(a, io, tree_path, &cimport_rows, NO_ALLOW);
            defer r_upper.deinit(a);
            try expectSingleFinding(&r_upper, "C1", 1, 11, "c");
        }
        try tmp.dir.deleteFile(io, "tree/sub/Evil.ZIG");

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

        // Unreadable .zig file AND unreadable folder -> ZC-READ (pure std, zero libc; skip if root bypasses chmod 000)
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
            try f.setPermissions(io, .fromMode(0o644));

            try tmp.dir.createDirPath(io, "tree/locked_dir");
            try tmp.dir.writeFile(io, .{ .sub_path = "tree/locked_dir/hidden.zig", .data = "pub const x: u32 = 1;\n" });
            var ldir = try tmp.dir.openDir(io, "tree/locked_dir", .{});
            defer {
                ldir.setPermissions(io, .fromMode(0o755)) catch {};
                ldir.close(io);
                tmp.dir.deleteTree(io, "tree/locked_dir") catch {};
            }
            try ldir.setPermissions(io, .fromMode(0o000));
            if (tmp.dir.openDir(io, "tree/locked_dir", .{ .iterate = true })) |opened_dir| {
                var od = opened_dir;
                od.close(io);
            } else |_| {
                var r_ldir = try zc.checkTree(a, io, tree_path, empty_rows, NO_ALLOW);
                defer r_ldir.deinit(a);
                try std.testing.expect(hasFindingId(&r_ldir, "ZC-READ"));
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

    for (cases, 0..) |tc, ci| {
        const single = [_]zc.Row{tc.row};
        var r_on = try zc.checkSource(a, "src/mut.zig", tc.src, &single, NO_ALLOW);
        defer r_on.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r_on.findings.items.len);
        try std.testing.expectEqualStrings(tc.row.id, r_on.findings.items[0].row_id);

        // With all OTHER rule kinds active (this kind removed), the fixture must produce zero findings.
        var others: [cases.len - 1]zc.Row = undefined;
        var oi: usize = 0;
        for (cases, 0..) |oc, j| {
            if (j == ci) continue;
            others[oi] = oc.row;
            oi += 1;
        }
        var r_others = try zc.checkSource(a, "src/mut.zig", tc.src, &others, NO_ALLOW);
        defer r_others.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_others.findings.items.len);
    }
}
