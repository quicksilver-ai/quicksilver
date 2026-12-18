// SPDX-License-Identifier: Apache-2.0
//! Unit and fixture tests for `src/zigcheck/` (ZC1: walker, fail-closed IDs, `no_builtin`, row `C1`).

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

// ── Test 1: `no_builtin` failing (exact line:col), clean, owners, and allow ──

test "ZC1 test 1: no_builtin failing (exact line:col), clean comments/strings, owners, and allow" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "C1",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .owners = &.{.{ .path = "src/foo.zig", .decl = "Owner.allowed" }},
        .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
    }};

    const bad =
        "pub const Owner = struct {\n" ++
        "    pub fn allowed() void {\n" ++
        "        _ = @" ++ "cImport({});\n" ++
        "    }\n" ++
        "};\n" ++
        "const c = @" ++ "cImport({\n" ++
        "    @cInclude(\"a.h\");\n" ++
        "});\n";
    var r_bad = try zc.checkSource(a, "src/foo.zig", bad, &rows, NO_ALLOW);
    defer r_bad.deinit(a);
    try expectSingleFinding(&r_bad, "C1", 6, 11, "c");

    // Clean: comments, doc comments, and string literals containing the literal builtin name do not trigger.
    const clean =
        "//! @" ++ "cImport({}) in doc comment\n" ++
        "// @" ++ "cImport({}) in line comment\n" ++
        "pub const Owner = struct { pub fn allowed() void {} };\n" ++
        "pub const msg = \"@" ++ "cImport({})\";\n" ++
        "pub fn ok() void {}\n";
    var r_clean = try zc.checkSource(a, "src/foo.zig", clean, &rows, NO_ALLOW);
    defer r_clean.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);
}

// ── Test 2: Computed `@field` / `@errorFromInt` fail closed (`ZC-COMPUTED`) ──

test "ZC1 test 2: computed @field and @errorFromInt fail closed; literal @field passes" {
    const a = std.testing.allocator;
    const empty_rows: []const zc.Row = &.{};

    // 2a: String concatenation inside @field triggers ZC-COMPUTED.
    {
        const s = "pub fn f(Error: type) anyerror!void {\n    return @field(Error, \"CommandBuffer\" ++ \"CommitFailed\");\n}\n";
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-COMPUTED", 2, 12, "f");
    }
    // 2b: Variable inside @field triggers ZC-COMPUTED.
    {
        const s = "pub fn f(Error: type, comptime name: []const u8) anyerror!void {\n    return @field(Error, name);\n}\n";
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-COMPUTED", 2, 12, "f");
    }
    // 2c: Literal string and multiline string inside @field pass ZC-COMPUTED.
    {
        const s =
            \\pub fn f(T: type) void {
            \\    _ = @field(T, "a");
            \\    _ = @field(T,
            \\        \\b
            \\    );
            \\}
            \\
        ;
        var r = try zc.checkSource(a, "src/backend/cuda.zig", s, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
    // 2d: `@errorFromInt` triggers ZC-COMPUTED unless covered by computed_allow.
    {
        const s = "pub fn f(n: u16) anyerror { return @errorFromInt(n); }\n";
        var r = try zc.checkSource(a, "src/bad.zig", s, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-COMPUTED", 1, 36, "f");

        const comp_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/bad.zig", .decl = "f" },
            .name = "@errorFromInt",
            .count = 1,
            .reason = "test allow",
            .remover = "PR X",
        }};
        var r_ok = try zc.checkSource(a, "src/bad.zig", s, empty_rows, &comp_allow);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
    }
}

// ── Test 3: Bad escapes in string literals and quoted identifiers -> ZC-PARSE ──

test "ZC1 test 3: bad escape sequences in string literals and quoted idents fail with ZC-PARSE" {
    const a = std.testing.allocator;
    const empty_rows: []const zc.Row = &.{};

    // Bad escape sequence `"\q"` -> ZC-PARSE.
    const bad_esc = "pub const s = \"\\q\";\n";
    var r_esc = try zc.checkSource(a, "src/a.zig", bad_esc, empty_rows, NO_ALLOW);
    defer r_esc.deinit(a);
    try expectSingleFinding(&r_esc, "ZC-PARSE", 1, 15, "");

    // Bad escape sequence inside quoted identifier `@"\q"` -> ZC-PARSE.
    const bad_qident = "pub const @\"\\q\" = 1;\n";
    var r_qident = try zc.checkSource(a, "src/a.zig", bad_qident, empty_rows, NO_ALLOW);
    defer r_qident.deinit(a);
    try expectSingleFinding(&r_qident, "ZC-PARSE", 1, 11, "");

    // Multiline string `\\` treats backslashes literally and passes.
    const ml_backslash = "pub const s =\n    \\\\foo\\q\n;\n";
    var r_ml = try zc.checkSource(a, "src/a.zig", ml_backslash, empty_rows, NO_ALLOW);
    defer r_ml.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ml.findings.items.len);
}

// ── Test 4: Violation after a `test` block fails; `*_test.zig` skipped while `*_tests.zig` checked ──

test "ZC1 test 4: violation after a test block fails; *_test.zig skipped while *_tests.zig is checked" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "POST-TEST",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .include_tests = false,
        .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
    }};

    const src =
        "test \"inside test block is skipped\" {\n" ++
        "    _ = @" ++ "cImport({});\n" ++
        "}\n" ++
        "pub fn afterTest() void {\n" ++
        "    _ = @" ++ "cImport({});\n" ++
        "}\n";
    var r = try zc.checkSource(a, "src/m.zig", src, &rows, NO_ALLOW);
    defer r.deinit(a);
    try expectSingleFinding(&r, "POST-TEST", 5, 9, "afterTest");

    // F6: `*_tests.zig` is NOT exempted when `include_tests = false`; `*_test.zig` IS exempted.
    var r_tests = try zc.checkSource(a, "src/foo_tests.zig", src, &rows, NO_ALLOW);
    defer r_tests.deinit(a);
    try expectSingleFinding(&r_tests, "POST-TEST", 5, 9, "afterTest");

    // `*_test.zig` is skipped for this rule (with a clean non-test file in scope so ZC-SCOPE doesn't fire).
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

// ── Test 5: Fail-closed self-test (ZC-PARSE, ZC-BYTES, ZC-SYMLINK, ZC-READ, ZC-SCOPE, ZC-STALE) ──

test "ZC1 test 5: fail-closed self-test across parse, bytes, symlinks, reads, scope, stale, and skips" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const empty_rows: []const zc.Row = &.{};

    // 5a: syntax error `fn (` -> ZC-PARSE
    {
        var r = try zc.checkSource(a, "src/bad.zig", "fn (\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-PARSE"));
    }
    // 5b: stray control byte `\x01` -> ZC-PARSE
    {
        var r = try zc.checkSource(a, "src/bad.zig", "pub const x = 1;\x01\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-PARSE", 1, 17, "");
    }
    // 5c: non-UTF-8 -> ZC-BYTES
    {
        var r = try zc.checkSource(a, "src/bad.zig", "pub const x = 1; // \xff\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-BYTES", 1, 1, "");
    }
    // 5d: NUL byte -> ZC-BYTES
    {
        var r = try zc.checkSource(a, "src/bad.zig", "pub const x = 1;\x00\n", empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-BYTES", 1, 17, "");
    }
    // 5e: file > 16 MiB -> ZC-BYTES
    {
        const big = try a.alloc(u8, zc.walk.MAX_FILE_BYTES + 1);
        defer a.free(big);
        @memset(big, ' ');
        var r = try zc.checkSource(a, "src/big.zig", big, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-BYTES", 1, 1, "");
    }
    // 5f: empty scope -> ZC-SCOPE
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
    // 5g: missing owner decl -> ZC-SCOPE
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
    // 5h: folder-prefix owner path `"src/"` does NOT match `"src/ok.zig"` (F7)
    {
        const rows = [_]zc.Row{.{
            .id = "R-DIR-OWNER",
            .added_by = "ZC1",
            .scope = &.{"src/"},
            .owners = &.{.{ .path = "src/" }},
            .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
        }};
        var r = try zc.checkSource(a, "src/ok.zig", "const c = @" ++ "cImport({});\n", &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "R-DIR-OWNER"));
        try std.testing.expect(hasFindingId(&r, "ZC-SCOPE"));
    }
    // 5i: stale allow entry -> ZC-STALE; hit count > allow.count -> excess reported; stale computed_allow -> ZC-STALE
    {
        const rows = [_]zc.Row{.{
            .id = "R-STALE",
            .added_by = "ZC1",
            .scope = &.{"src/"},
            .allow = &.{.{
                .site = .{ .path = "src/ok.zig", .decl = "f" },
                .name = "@" ++ "cImport",
                .count = 1,
                .reason = "temp",
                .remover = "PR X",
            }},
            .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
        }};
        var r = try zc.checkSource(a, "src/ok.zig", "pub fn f() void {}\n", &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-STALE"));

        // 2 hits with allow.count = 1 -> 1st consumed, 2nd reported at line 3.
        const two_hits =
            "pub fn f() void {\n" ++
            "    _ = @" ++ "cImport({});\n" ++
            "    _ = @" ++ "cImport({});\n" ++
            "}\n";
        var r_over = try zc.checkSource(a, "src/ok.zig", two_hits, &rows, NO_ALLOW);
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
    // 5j: temp tree with symlinks, unreadable file & folder, non-vacuous root skip & nested catch (F3),
    // case-insensitive `.ZIG` (F9), non-vacuous `--skip-root-dir` (CI), and `resolveEntryKind(.unknown)` (F4)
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

        // Scope `""` covers the entire tree so root-level files are strictly in scope (non-vacuous!).
        const whole_tree_cimport = [_]zc.Row{.{
            .id = "C1",
            .added_by = "ZC1",
            .scope = &.{""},
            .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
        }};

        // F3: root `zig-out/ok.zig` is in scope `""` and skipped ONLY because of root `SKIP_ROOT_DIRS`,
        // while nested `sub/zig-out/evil.zig` MUST be walked and caught.
        try tmp.dir.createDirPath(io, "tree/zig-out");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/zig-out/ok.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_root_skip = try zc.checkTree(a, io, tree_path, &whole_tree_cimport, NO_ALLOW);
            defer r_root_skip.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_root_skip.files_checked);
            try std.testing.expectEqual(@as(usize, 0), r_root_skip.findings.items.len);
        }
        try tmp.dir.createDirPath(io, "tree/sub/zig-out");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/zig-out/evil.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_nested = try zc.checkTree(a, io, tree_path, &whole_tree_cimport, NO_ALLOW);
            defer r_nested.deinit(a);
            try expectSingleFinding(&r_nested, "C1", 1, 11, "c");
        }
        try tmp.dir.deleteTree(io, "tree/sub/zig-out");
        try tmp.dir.deleteTree(io, "tree/zig-out");

        // CI toolchain dir: `tree/zig-toolchain/lib/std.zig` is in scope `""` and triggers C1 WITHOUT
        // `extra_skip_root_dir`, passes WITH `extra_skip_root_dir = "zig-toolchain"`, and a nested
        // `tree/sub/zig-toolchain/evil.zig` still fails WITH `extra_skip_root_dir = "zig-toolchain"`.
        try tmp.dir.createDirPath(io, "tree/zig-toolchain/lib");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/zig-toolchain/lib/std.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_tc_noskip = try zc.checkTree(a, io, tree_path, &whole_tree_cimport, NO_ALLOW);
            defer r_tc_noskip.deinit(a);
            try expectSingleFinding(&r_tc_noskip, "C1", 1, 11, "c");
        }
        {
            var r_tc = try zc.checkTreeWithOptions(a, io, tree_path, .{ .extra_skip_root_dir = "zig-toolchain" }, &whole_tree_cimport, NO_ALLOW);
            defer r_tc.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_tc.files_checked);
            try std.testing.expectEqual(@as(usize, 0), r_tc.findings.items.len);
        }
        try tmp.dir.createDirPath(io, "tree/sub/zig-toolchain");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/zig-toolchain/evil.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_tc_nested = try zc.checkTreeWithOptions(a, io, tree_path, .{ .extra_skip_root_dir = "zig-toolchain" }, &whole_tree_cimport, NO_ALLOW);
            defer r_tc_nested.deinit(a);
            try expectSingleFinding(&r_tc_nested, "C1", 1, 11, "c");
        }
        try tmp.dir.deleteTree(io, "tree/sub/zig-toolchain");
        try tmp.dir.deleteTree(io, "tree/zig-toolchain");

        // F9 (case-insensitive APFS bypass): `sub/Evil.ZIG` MUST be walked and caught.
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/Evil.ZIG", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_upper = try zc.checkTree(a, io, tree_path, &whole_tree_cimport, NO_ALLOW);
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

// ── Test 6: Mutation coverage — `no_builtin` kills its fixture iff active ──

test "ZC1 test 6: no_builtin kills its fixture iff active" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "M-BUILTIN",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .rule = .{ .no_builtin = &.{"@" ++ "cImport"} },
    }};
    const other_rows = [_]zc.Row{.{
        .id = "M-OTHER",
        .added_by = "ZC1",
        .scope = &.{"src/"},
        .rule = .{ .no_builtin = &.{"@export"} },
    }};
    const src = "const c = @" ++ "cImport({});\n";

    var r_on = try zc.checkSource(a, "src/mut.zig", src, &rows, NO_ALLOW);
    defer r_on.deinit(a);
    try expectSingleFinding(&r_on, "M-BUILTIN", 1, 11, "c");

    var r_other = try zc.checkSource(a, "src/mut.zig", src, &other_rows, NO_ALLOW);
    defer r_other.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_other.findings.items.len);
}
