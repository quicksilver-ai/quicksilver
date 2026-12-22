// SPDX-License-Identifier: Apache-2.0
//! Unit and fixture tests for `src/zigcheck/` (ZC1: walker, fail-closed IDs, `no_builtin`, row `C1`).

const std = @import("std");
const zc = @import("root.zig");
const zc_test_opts = @import("zc_test_opts");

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

fn expectCleanParse(allocator: std.mem.Allocator, src: []const u8) !void {
    const sz = try allocator.allocSentinel(u8, src.len, 0);
    defer allocator.free(sz);
    @memcpy(sz, src);
    var parsed = try std.zig.Ast.parse(allocator, sz, .{ .mode = .zig });
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), parsed.errors.len);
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

// ── Test 4: Violation after a `test` block fails; `*_test.zig` and `*_tests.zig` are both checked ──

test "ZC1 test 4: violation after a test block fails; *_test.zig and *_tests.zig are both checked" {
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

    // Neither `*_tests.zig` nor `*_test.zig` is exempted by filename; only `test` blocks are skipped.
    var r_tests = try zc.checkSource(a, "src/foo_tests.zig", src, &rows, NO_ALLOW);
    defer r_tests.deinit(a);
    try expectSingleFinding(&r_tests, "POST-TEST", 5, 9, "afterTest");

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
    try expectSingleFinding(&r_test, "POST-TEST", 5, 9, "afterTest");

    // A `*_test.zig` whose violation lives strictly inside a `test` block is still skipped when `include_tests = false`.
    const test_block_only =
        "test \"inside test block only\" {\n" ++
        "    _ = @" ++ "cImport({});\n" ++
        "}\n";
    var r_block_only = try zc.checkSource(a, "src/only_test.zig", test_block_only, &rows, NO_ALLOW);
    defer r_block_only.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_block_only.findings.items.len);
}

test "zigcheck (#861): src/x_test.zig with extern \"c\" fn dlopen gives PLG-DLOPEN finding" {
    const a = std.testing.allocator;

    var plg_dlopen: ?zc.Row = null;
    for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "PLG-DLOPEN")) plg_dlopen = row;
    }
    var dl_row = plg_dlopen orelse return error.MissingPlgDlopenRow;
    try std.testing.expect(!dl_row.include_tests);
    dl_row.allow = &.{};
    const single = [_]zc.Row{dl_row};

    const bad_test_file =
        "extern \"c\" fn dlopen([*:0]const u8, c_int) ?*anyopaque;\n" ++
        "pub fn load() ?*anyopaque { return dlopen(\"x\", 0); }\n";
    const owner_ok = "const std = @import(\"std\");\npub fn load() ?*anyopaque { return std.c.dlopen(null, .{}); }\n";

    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    var rep: zc.Report = .{};
    defer rep.deinit(a);
    try zc.rules.checkBytes(a, "src/plugin_boundary.zig", owner_ok, &single, NO_ALLOW, &st, &rep);
    try zc.rules.checkBytes(a, "src/backend/cuda_api.zig", owner_ok, &single, NO_ALLOW, &st, &rep);
    try zc.rules.checkBytes(a, "src/x_test.zig", bad_test_file, &single, NO_ALLOW, &st, &rep);
    try st.finalize(a, &single, NO_ALLOW, &rep);
    try std.testing.expect(hasFindingId(&rep, "PLG-DLOPEN"));
    for (rep.findings.items) |f| {
        try std.testing.expectEqualStrings("PLG-DLOPEN", f.row_id);
        try std.testing.expectEqualStrings("src/x_test.zig", f.path);
    }

    // Code strictly inside a `test` block in `src/x_test.zig` remains skipped when `include_tests = false`.
    const inside_test_only =
        "test \"test-only dlopen probe\" {\n" ++
        "    const std = @import(\"std\");\n" ++
        "    _ = std.c.dlopen;\n" ++
        "}\n";
    var st2 = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st2.deinit(a);
    var rep2: zc.Report = .{};
    defer rep2.deinit(a);
    try zc.rules.checkBytes(a, "src/plugin_boundary.zig", owner_ok, &single, NO_ALLOW, &st2, &rep2);
    try zc.rules.checkBytes(a, "src/backend/cuda_api.zig", owner_ok, &single, NO_ALLOW, &st2, &rep2);
    try zc.rules.checkBytes(a, "src/x_test.zig", inside_test_only, &single, NO_ALLOW, &st2, &rep2);
    try st2.finalize(a, &single, NO_ALLOW, &rep2);
    try std.testing.expectEqual(@as(usize, 0), rep2.findings.items.len);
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
            var ldir = try tmp.dir.openDir(io, "tree/locked_dir", .{ .iterate = true });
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

// ── Test 7: `names_only_in_owners` bypass fixtures (exact line:col) + passing controls ──

test "names_only_in_owners: all bypass forms caught at exact line:col with passing controls" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "N-OWN",
        .added_by = "ZC1b",
        .scope = &.{"src/"},
        .owners = &.{.{ .path = "src/owner.zig", .decl = "Owner.allowed" }},
        .include_tests = false,
        .rule = .{ .names_only_in_owners = .{ .names = &.{
            .{ .exact = "prologue" },
            .{ .exact = "destroy" },
            .{ .prefix = "validate" },
            .{ .suffix = "_VERSION_STR" },
        } } },
    }};

    const Case = struct {
        src: []const u8,
        line: u32,
        col: u32,
        decl: []const u8,
        want_count: usize = 1,
    };

    const cases = [_]Case{
        // Plain identifier reference
        .{ .src = "pub fn f(x: u32) u32 {\n    return prologue + x;\n}\n", .line = 2, .col = 12, .decl = "f" },
        // Field access on pattern name (B5)
        .{ .src = "pub fn f(x: anytype) void {\n    _ = x.validateFoo;\n}\n", .line = 2, .col = 11, .decl = "f" },
        // Non-call reference (F1)
        .{ .src = "pub fn f(Foo: type) void {\n    const d = Foo.destroy;\n    _ = d;\n}\n", .line = 2, .col = 19, .decl = "f" },
        // Quoted identifier @"prologue"
        .{ .src = "pub fn f() u32 {\n    return @\"prologue\";\n}\n", .line = 2, .col = 12, .decl = "f" },
        // Quoted identifier with hex escape @"pro\x6cogue"
        .{ .src = "pub fn f() u32 {\n    return @\"pro\\x6cogue\";\n}\n", .line = 2, .col = 12, .decl = "f" },
        // Literal @field on call receiver (B1-B3)
        .{ .src = "pub fn f(getA: anytype, self: anytype) void {\n    @field(getA(), \"destroy\")(self);\n}\n", .line = 2, .col = 20, .decl = "f" },
        // Parenthesized literal @field
        .{ .src = "pub fn f(obj: anytype) void {\n    _ = @field(obj, (\"prologue\"));\n}\n", .line = 2, .col = 22, .decl = "f" },
        // Comptime-wrapped literal @field: unified unwrapNameExpr emits exactly 1 name finding (zero duplicate ZC-COMPUTED)
        .{ .src = "pub fn f(obj: anytype) void {\n    _ = @field(obj, comptime \"prologue\");\n}\n", .line = 2, .col = 30, .decl = "f" },
        // Multiline string literal in @field
        .{
            .src =
            \\pub fn f(obj: anytype) void {
            \\    _ = @field(obj,
            \\        \\prologue
            \\    );
            \\}
            \\
            ,
            .line = 3,
            .col = 9,
            .decl = "f",
        },
        // @import("prologue")
        .{ .src = "pub const m = @import(\"prologue\");\n", .line = 1, .col = 23, .decl = "m" },
        // @hasDecl(T, "prologue")
        .{ .src = "pub fn f(T: type) bool {\n    return @hasDecl(T, \"prologue\");\n}\n", .line = 2, .col = 24, .decl = "f" },
        // @hasField(T, "prologue")
        .{ .src = "pub fn f(T: type) bool {\n    return @hasField(T, \"prologue\");\n}\n", .line = 2, .col = 25, .decl = "f" },
        // @offsetOf(T, "prologue") — caught by deny-by-default builtin rule
        .{ .src = "pub fn f(T: type) usize {\n    return @offsetOf(T, \"prologue\");\n}\n", .line = 2, .col = 25, .decl = "f" },
        // @bitOffsetOf(T, "prologue") — caught by deny-by-default builtin rule
        .{ .src = "pub fn f(T: type) usize {\n    return @bitOffsetOf(T, \"prologue\");\n}\n", .line = 2, .col = 28, .decl = "f" },
        // @FieldType(T, "prologue") — caught by deny-by-default builtin rule
        .{ .src = "pub fn f(T: type) type {\n    return @FieldType(T, \"prologue\");\n}\n", .line = 2, .col = 26, .decl = "f" },
        // @unionInit(T, "prologue", 1) — caught by deny-by-default builtin rule
        .{ .src = "pub fn f(T: type) T {\n    return @unionInit(T, \"prologue\", 1);\n}\n", .line = 2, .col = 26, .decl = "f" },
        // @fieldParentPtr("prologue", p) — caught by deny-by-default builtin rule
        .{ .src = "pub fn f(p: anytype) *u8 {\n    return @fieldParentPtr(\"prologue\", p);\n}\n", .line = 2, .col = 28, .decl = "f" },
        // @Struct / @Union / @Enum with literal tuple/array field-name slices (E1 + E2)
        .{ .src = "pub const S = @Struct(.auto, null, &.{\"prologue\"}, &.{u32}, &.{.{}});\n", .line = 1, .col = 39, .decl = "S" },
        .{ .src = "pub const U = @Union(.auto, null, &[_][]const u8{ \"ok\", \"prologue\" }, &.{ u32, u32 }, &.{ .{}, .{} });\n", .line = 1, .col = 57, .decl = "U" },
        .{ .src = "pub const E = @Enum(u8, .exhaustive, &.{\"prologue\"}, &.{0});\n", .line = 1, .col = 41, .decl = "E" },
        // @export(&fn, .{ .name = "prologue" })
        .{ .src = "fn h() callconv(.c) void {}\ncomptime {\n    @export(&h, .{ .name = \"prologue\" });\n}\n", .line = 3, .col = 28, .decl = "" },
        // @export with quoted field name .@"name"
        .{ .src = "fn h() callconv(.c) void {}\ncomptime {\n    @export(&h, .{ .@\"name\" = \"prologue\" });\n}\n", .line = 3, .col = 31, .decl = "" },
        // @export with typed struct init and comptime wrapper
        .{ .src = "fn h() callconv(.c) void {}\ncomptime {\n    @export(&h, comptime Opts{ .name = comptime \"prologue\" });\n}\n", .line = 3, .col = 49, .decl = "" },
        // @import with comptime wrapper
        .{ .src = "pub const m = @import(comptime \"prologue\");\n", .line = 1, .col = 32, .decl = "m" },
        // @extern with .name = "FOO_VERSION_STR" (suffix matcher)
        .{ .src = "pub fn f() *const u32 {\n    return @extern(*const u32, .{ .name = \"FOO_VERSION_STR\" });\n}\n", .line = 2, .col = 43, .decl = "f" },
        // Struct-init field
        .{ .src = "pub fn f() void {\n    const s = .{ .prologue = 1 };\n    _ = s;\n}\n", .line = 2, .col = 19, .decl = "f" },
        // Container field
        .{ .src = "pub const S = struct {\n    prologue: u32,\n};\n", .line = 2, .col = 5, .decl = "S" },
        // Error-set member
        .{ .src = "pub const E = error{\n    prologue,\n};\n", .line = 2, .col = 5, .decl = "E" },
        // Function parameter
        .{ .src = "pub fn f(prologue: u32) void {\n    _ = 1;\n}\n", .line = 1, .col = 10, .decl = "f" },
        // Capture |prologue|
        .{ .src = "pub fn f(opt: ?u32) void {\n    if (opt) |prologue| _ = 1;\n}\n", .line = 2, .col = 15, .decl = "f" },
        // Labeled block (`prologue:` + `break :prologue` = 2 occurrences)
        .{ .src = "pub fn f() u32 {\n    return prologue: {\n        break :prologue 1;\n    };\n}\n", .line = 2, .col = 12, .decl = "f", .want_count = 2 },
        // Enum literal
        .{ .src = "pub fn f() void {\n    const e = .prologue;\n    _ = e;\n}\n", .line = 2, .col = 16, .decl = "f" },
        // Suffix matcher on plain identifier
        .{ .src = "pub const PKG_VERSION_STR = \"0.1.0\";\n", .line = 1, .col = 11, .decl = "PKG_VERSION_STR" },
    };

    const owner_src = "pub const Owner = struct {\n    pub fn allowed(x: anytype) void {\n        _ = x.prologue;\n        _ = @field(x, \"destroy\");\n    }\n};\n";

    for (cases) |c| {
        // Every fixture must parse cleanly with zero syntax errors.
        try expectCleanParse(a, c.src);

        // Multi-file check: owner decl present in src/owner.zig, violation in src/bad.zig.
        var state = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer state.deinit(a);
        var report: zc.Report = .{};
        defer report.deinit(a);

        try zc.rules.checkBytes(a, "src/owner.zig", owner_src, &rows, NO_ALLOW, &state, &report);
        try zc.rules.checkBytes(a, "src/bad.zig", c.src, &rows, NO_ALLOW, &state, &report);
        try state.finalize(a, &rows, NO_ALLOW, &report);

        // Assert exact finding count (no missing hits and no duplicate/spurious findings).
        try std.testing.expectEqual(c.want_count, report.findings.items.len);
        const f = report.findings.items[0];
        try std.testing.expectEqualStrings("N-OWN", f.row_id);
        try std.testing.expectEqual(c.line, f.line);
        try std.testing.expectEqual(c.col, f.col);
        try std.testing.expectEqualStrings(c.decl, f.decl);
    }

    // Comptime-wrapped allowed @field name produces 0 findings (neither N-OWN nor ZC-COMPUTED).
    {
        const ok_ct = "pub const Owner = struct { pub fn allowed() void {} };\npub fn f(obj: anytype) void {\n    _ = @field(obj, comptime \"ok_field\");\n}\n";
        var r_ct = try zc.checkSource(a, "src/owner.zig", ok_ct, &rows, NO_ALLOW);
        defer r_ct.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ct.findings.items.len);
    }

    // Proven non-name builtin exceptions (`ast.NON_NAME_BUILTIN_ARGS`): each exception takes a
    // file path, diagnostic message, or runtime/value operand (NOT a Zig name) and produces 0 hits.
    {
        const exception_cases = [_][]const u8{
            "pub const Owner = struct { pub fn allowed() void {} };\npub const data = @embedFile(\"prologue\");\n",
            "pub const Owner = struct { pub fn allowed() void {} };\npub fn f() void { @compileError(\"prologue\"); }\n",
            "pub const Owner = struct { pub fn allowed() void {} };\npub fn f() void { @compileLog(\"prologue\"); }\n",
            "pub const Owner = struct { pub fn allowed() void {} };\npub fn f() void { @panic(\"prologue\"); }\n",
            "pub const Owner = struct { pub fn allowed() void {} };\npub fn f() []const u8 { return @as([]const u8, \"prologue\"); }\n",
            "pub const Owner = struct { pub fn allowed() void {} };\npub fn f() type { return @TypeOf(\"prologue\"); }\n",
            "pub const Owner = struct { pub fn allowed() void {} };\npub fn f(dst: []u8) void { @memcpy(dst, \"prologue\"); }\n",
            "pub const Owner = struct { pub fn allowed() void {} };\npub fn f(g: anytype) void { @call(.auto, g, .{\"prologue\"}); }\n",
        };
        for (exception_cases) |ex_src| {
            try expectCleanParse(a, ex_src);
            var r_ex = try zc.checkSource(a, "src/owner.zig", ex_src, &rows, NO_ALLOW);
            defer r_ex.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_ex.findings.items.len);
        }
        try std.testing.expectEqual(zc.ast.NON_NAME_BUILTIN_ARGS.len, exception_cases.len);

        // Empty literal field lists `&.{}` in `@Struct` / `@Union` / `@Enum` pass (no false ZC-COMPUTED),
        // while non-empty struct-init `&.{ .a = "ok" }` still fails closed with ZC-COMPUTED.
        const empty_name_slices = [_][]const u8{
            "pub const EmptyS = @Struct(.auto, null, &.{}, &.{}, &.{});\n",
            "pub const EmptyU = @Union(.auto, null, &.{}, &.{}, &.{});\n",
            "pub const EmptyE = @Enum(u8, .exhaustive, &.{}, &.{});\n",
        };
        const no_rows: []const zc.Row = &.{};
        for (empty_name_slices) |es| {
            try expectCleanParse(a, es);
            var r_es = try zc.checkSource(a, "src/empty_meta.zig", es, no_rows, NO_ALLOW);
            defer r_es.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_es.findings.items.len);
        }
        {
            const bad_struct_slice = "pub const BadS = @Struct(.auto, null, &.{ .a = \"ok\" }, &.{u32}, &.{.{}});\n";
            try expectCleanParse(a, bad_struct_slice);
            var r_bs = try zc.checkSource(a, "src/bad_meta.zig", bad_struct_slice, no_rows, NO_ALLOW);
            defer r_bs.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_bs.findings.items.len);
            try std.testing.expectEqualStrings("ZC-COMPUTED", r_bs.findings.items[0].row_id);
        }
    }

    // Non-literal argument in ANY builtin name position fails closed with ZC-COMPUTED.
    {
        const empty_rows: []const zc.Row = &.{};
        const computed_cases = [_][]const u8{
            "pub fn f(T: type, comptime n: []const u8) usize { return @offsetOf(T, n); }\n",
            "pub fn f(T: type, comptime n: []const u8) usize { return @bitOffsetOf(T, n); }\n",
            "pub fn f(T: type, comptime n: []const u8) type { return @FieldType(T, n); }\n",
            "pub fn f(T: type, comptime n: []const u8) T { return @unionInit(T, n, 1); }\n",
            "pub fn f(T: type, comptime n: []const u8) bool { return @hasDecl(T, n); }\n",
            "pub fn f(T: type, comptime n: []const u8) bool { return @hasField(T, n); }\n",
            "pub fn f(comptime n: []const u8, p: anytype) *u8 { return @fieldParentPtr(n, p); }\n",
            "pub fn f(comptime n: []const u8) type { return @import(n); }\n",
            "fn h() callconv(.c) void {}\npub fn f(comptime n: []const u8) void { @export(&h, .{ .name = n }); }\n",
            "fn h() callconv(.c) void {}\npub fn f(comptime opts: anytype) void { @export(&h, opts); }\n",
            "pub fn f(comptime n: []const u8) *const u32 { return @extern(*const u32, .{ .name = n }); }\n",
            "pub fn f(comptime names: []const []const u8) type { return @Struct(.auto, null, names, &.{u32}, &.{.{}}); }\n",
            "pub fn f(comptime n: []const u8) type { return @Struct(.auto, null, &.{ \"ok\", n }, &.{ u32, u32 }, &.{ .{}, .{} }); }\n",
            "pub fn f(comptime names: []const []const u8) type { return @Union(.auto, null, names, &.{u32}, &.{.{}}); }\n",
            "pub fn f(comptime names: []const []const u8) type { return @Enum(u8, .exhaustive, names, &.{0}); }\n",
            "pub fn f(n: u8) E { return @enumFromInt(n); }\n",
        };
        for (computed_cases) |comp_src| {
            try expectCleanParse(a, comp_src);
            var r_comp = try zc.checkSource(a, "src/comp.zig", comp_src, empty_rows, NO_ALLOW);
            defer r_comp.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_comp.findings.items.len);
            try std.testing.expectEqualStrings("ZC-COMPUTED", r_comp.findings.items[0].row_id);
        }
    }

    // Passing controls: comments, doc comments, plain strings, inside owner decl, inside test block.
    {
        const clean =
            \\//! prologue destroy validateFoo PKG_VERSION_STR
            \\// prologue destroy validateFoo PKG_VERSION_STR
            \\pub const Owner = struct {
            \\    pub fn allowed(x: anytype) void {
            \\        _ = x.prologue;
            \\        _ = @field(x, "validateBar");
            \\    }
            \\};
            \\pub const msg = "prologue";
            \\pub const ml =
            \\    \\destroy
            \\;
            \\test "in test skipped" {
            \\    const prologue = 1;
            \\    _ = prologue;
            \\}
            \\
        ;
        var r = try zc.checkSource(a, "src/owner.zig", clean, &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // Violation AFTER a test block is still caught when `include_tests = false`.
    {
        const after_test =
            \\pub const Owner = struct { pub fn allowed() void {} };
            \\test "ok inside test" {
            \\    const prologue = 1;
            \\    _ = prologue;
            \\}
            \\pub fn leaked() u32 {
            \\    return prologue;
            \\}
            \\
        ;
        var r = try zc.checkSource(a, "src/owner.zig", after_test, &rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "N-OWN", 7, 12, "leaked");
    }

    // `include_tests = true` DOES catch inside a test block.
    {
        const inc_rows = [_]zc.Row{.{
            .id = "N-INC-TEST",
            .added_by = "ZC1b",
            .scope = &.{"src/"},
            .include_tests = true,
            .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "prologue" }} } },
        }};
        const in_test = "test \"caught\" {\n    _ = prologue;\n}\n";
        var r = try zc.checkSource(a, "src/t.zig", in_test, &inc_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "N-INC-TEST", 2, 9, "test:caught");
    }

    // Owner with `.decl` located OUTSIDE `row.scope` still marks owner_seen (no false ZC-SCOPE).
    {
        const ext_owner_rows = [_]zc.Row{.{
            .id = "N-EXT-OWNER",
            .added_by = "ZC1b",
            .scope = &.{"src/"},
            .owners = &.{.{ .path = "packages/own.zig", .decl = "Own.fn1" }},
            .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "prologue" }} } },
        }};
        var state = try zc.rules.RunState.init(a, &ext_owner_rows, NO_ALLOW);
        defer state.deinit(a);
        var report: zc.Report = .{};
        defer report.deinit(a);
        try zc.rules.checkBytes(a, "packages/own.zig", "pub const Own = struct { pub fn fn1() void { _ = prologue; } };\n", &ext_owner_rows, NO_ALLOW, &state, &report);
        try zc.rules.checkBytes(a, "src/user.zig", "pub fn ok() void {}\n", &ext_owner_rows, NO_ALLOW, &state, &report);
        try state.finalize(a, &ext_owner_rows, NO_ALLOW, &report);
        try std.testing.expectEqual(@as(usize, 0), report.findings.items.len);
    }

    // Allowlist exact count = 1, stale (0 -> ZC-STALE), exceeded (2 -> reports 2nd in source-token order
    // even when 1st hit is `@field` and 2nd hit is `.identifier`).
    {
        const allow_rows = [_]zc.Row{.{
            .id = "N-ALLOW",
            .added_by = "ZC1b",
            .scope = &.{"src/"},
            .allow = &.{.{
                .site = .{ .path = "src/c.zig", .decl = "use" },
                .name = "prologue",
                .count = 1,
                .reason = "test allow",
                .remover = "PR X",
            }},
            .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "prologue" }} } },
        }};
        var r_exact = try zc.checkSource(a, "src/c.zig", "pub fn use(x: anytype) void {\n    _ = @field(x, \"prologue\");\n}\n", &allow_rows, NO_ALLOW);
        defer r_exact.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_exact.findings.items.len);

        var r_stale = try zc.checkSource(a, "src/c.zig", "pub fn use() void {}\n", &allow_rows, NO_ALLOW);
        defer r_stale.deinit(a);
        try std.testing.expect(hasFindingId(&r_stale, "ZC-STALE"));

        const two_hits =
            \\pub fn use(x: anytype) void {
            \\    _ = @field(x, "prologue");
            \\    _ = x.prologue;
            \\}
            \\
        ;
        var r_over = try zc.checkSource(a, "src/c.zig", two_hits, &allow_rows, NO_ALLOW);
        defer r_over.deinit(a);
        try expectSingleFinding(&r_over, "N-ALLOW", 3, 11, "use");
    }
}

// ── Test 8: Template property test over `names_only_in_owners` ──

test "names_only_in_owners: template property test across wrappers, receivers, positions, and aliases" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "PROP-NAME",
        .added_by = "ZC1b",
        .scope = &.{"src/"},
        .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "forbiddenOp" }} } },
    }};

    const operand_wrappers = [_][]const u8{
        "({s})",
        "{s}.*",
        "{s}.?",
        "&{s}",
        "comptime {s}",
        "nosuspend {s}",
        "@as(usize, {s})",
        "@intCast({s})",
        "@truncate({s})",
        "@bitCast({s})",
        "@ptrCast({s})",
        "@alignCast({s})",
        "@constCast({s})",
        "@volatileCast({s})",
        "@floatCast({s})",
        "@intFromEnum({s})",
        "@enumFromInt({s})",
        "@intFromPtr({s})",
        "@ptrFromInt({s})",
        "@errorCast({s})",
        "@floatFromInt({s})",
        "@intFromFloat({s})",
        "@intFromBool({s})",
        "blk: {{ break :blk {s}; }}",
        "if (cond) {s} else other",
        "if (cond) other else {s}",
        "switch (tag) {{ 0 => {s}, else => other }}",
        "switch (tag) {{ 0 => other, else => {s} }}",
        "opt orelse {s}",
        "err_val catch {s}",
        ".{{{s}}}",
        "@call(.auto, {s}, .{{}})",
    };

    const receiver_wrappers = [_][]const u8{
        "getR().{s}",
        "arr[0].{s}",
        "(if (cond) r1 else r2).{s}",
        "(opt orelse r1).{s}",
        "(try getErrR()).{s}",
        "@This().{s}",
        "@field(getR(), \"{s}\")",
        "@field(arr[0], \"{s}\")",
        "@field(if (cond) r1 else r2, \"{s}\")",
        "@field(@This(), \"{s}\")",
        "(if (cond) r1.{s} else r2.{s})(arg)",
        ".{s}(arg)",
    };

    const position_templates = [_][]const u8{
        "pub fn t() !void {{ const v = {s}; _ = v; }}\n",
        "pub fn t() !void {{ var v = {s}; _ = v; }}\n",
        "pub fn t() !void {{ var v: usize = 0; v = {s}; _ = v; }}\n",
        "pub fn t() !void {{ sink({s}); }}\n",
        "pub fn t() !void {{ const s = .{{ .f = {s} }}; _ = s; }}\n",
        "pub fn t() !void {{ const arr2 = .{{{s}}}; _ = arr2; }}\n",
        "pub fn t() !void {{ _ = {s}; }}\n",
        "pub fn t() !void {{ defer _ = {s}; }}\n",
        "pub fn t() !void {{ errdefer _ = {s}; }}\n",
        "pub fn t() !void {{ switch ({s}) {{ else => {{}} }} }}\n",
        "pub fn t() !void {{ _ = outer: {{ break :outer {s}; }}; }}\n",
        "pub fn t() !void {{ @call(.auto, sink, .{{{s}}}); }}\n",
        // Alias contexts: local alias, capture, destructure
        "pub fn t() !void {{ const a = {s}; sink(a); }}\n",
        "pub fn t() !void {{ if ({s}) |a| sink(a); }}\n",
        "pub fn t() !void {{ const a, const b = .{{ {s}, 0 }}; sink(a); _ = b; }}\n",
    };

    // 1. Every operand wrapper placed in a valid statement parses cleanly and gives exact count = 1
    //    (`@enumFromInt` also fires ZC-COMPUTED, giving exact count = 2: 1 ZC-COMPUTED + 1 PROP-NAME).
    inline for (operand_wrappers) |wrap| {
        const expr = try std.fmt.allocPrint(a, wrap, .{"forbiddenOp"});
        defer a.free(expr);
        const src = try std.fmt.allocPrint(a, "pub fn t() !void {{ _ = {s}; }}\n", .{expr});
        defer a.free(src);

        try expectCleanParse(a, src);

        var r = try zc.checkSource(a, "src/prop.zig", src, &rows, NO_ALLOW);
        defer r.deinit(a);
        const is_enum_from_int = comptime std.mem.startsWith(u8, wrap, "@enumFromInt(");
        if (is_enum_from_int) {
            try std.testing.expectEqual(@as(usize, 2), r.findings.items.len);
            try std.testing.expect(hasFindingId(&r, "ZC-COMPUTED"));
            try std.testing.expect(hasFindingId(&r, "PROP-NAME"));
        } else {
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("PROP-NAME", r.findings.items[0].row_id);
        }
    }

    // 2. Every receiver wrapper parses cleanly and gives exact count (1 or 2).
    inline for (receiver_wrappers) |rwrap| {
        const want_n: usize = comptime std.mem.count(u8, rwrap, "{s}");
        const expr = if (want_n == 2)
            try std.fmt.allocPrint(a, rwrap, .{ "forbiddenOp", "forbiddenOp" })
        else
            try std.fmt.allocPrint(a, rwrap, .{"forbiddenOp"});
        defer a.free(expr);
        const src = try std.fmt.allocPrint(a, "pub fn t() !void {{ _ = {s}; }}\n", .{expr});
        defer a.free(src);

        try expectCleanParse(a, src);

        var r = try zc.checkSource(a, "src/prop.zig", src, &rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(want_n, r.findings.items.len);
        for (r.findings.items) |f| {
            try std.testing.expectEqualStrings("PROP-NAME", f.row_id);
        }
    }

    // 3. Every position + alias template parses cleanly and gives exact count = 1 (plain and `@field`).
    inline for (position_templates) |ptmpl| {
        for ([_][]const u8{ "forbiddenOp", "@field(obj, \"forbiddenOp\")" }) |expr| {
            const src = try std.fmt.allocPrint(a, ptmpl, .{expr});
            defer a.free(src);

            try expectCleanParse(a, src);

            var r = try zc.checkSource(a, "src/prop.zig", src, &rows, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("PROP-NAME", r.findings.items[0].row_id);
        }
    }

    // 4. Positive property: the LISTED forbidden name wrapped in grouping passes inside an owner
    //    declaration and inside an exact-count allow entry, while failing outside both.
    {
        const pos_rows = [_]zc.Row{.{
            .id = "PROP-POS",
            .added_by = "ZC1b",
            .scope = &.{"src/"},
            .owners = &.{.{ .path = "src/prop.zig", .decl = "Owner.ok" }},
            .allow = &.{.{
                .site = .{ .path = "src/prop.zig", .decl = "allowedConsumer" },
                .name = "forbiddenOp",
                .count = 1,
                .reason = "positive property test",
                .remover = "PR X",
            }},
            .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "forbiddenOp" }} } },
        }};
        const pos_src =
            \\pub const Owner = struct {
            \\    pub fn ok() void {
            \\        _ = ((forbiddenOp));
            \\    }
            \\};
            \\pub fn allowedConsumer() void {
            \\    _ = ((forbiddenOp));
            \\}
            \\
        ;
        var r_ok = try zc.checkSource(a, "src/prop.zig", pos_src, &pos_rows, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

        const pos_bad = pos_src ++ "pub fn unowned() void {\n    _ = ((forbiddenOp));\n}\n";
        var r_bad = try zc.checkSource(a, "src/prop.zig", pos_bad, &pos_rows, NO_ALLOW);
        defer r_bad.deinit(a);
        try expectSingleFinding(&r_bad, "PROP-POS", 10, 11, "unowned");
    }
}

// ── Test 9: `ast.children` reachability over every `.zig` file in the repo and Zig `lib/std` ──

fn verifyTreeReachability(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_path: []const u8,
    extra_skip_root_dir: ?[]const u8,
    min_files: usize,
    allow_parse_errors: bool,
) !struct { files: usize, nodes: usize, zombies: usize } {
    var report: zc.Report = .{};
    defer report.deinit(allocator);
    var files = try zc.walk.collectZigFiles(
        allocator,
        io,
        root_path,
        .{ .extra_skip_root_dir = extra_skip_root_dir },
        &report,
    );
    defer {
        for (files.items) |*f| f.deinit(allocator);
        files.deinit(allocator);
    }

    if (!allow_parse_errors) {
        try std.testing.expectEqual(@as(usize, 0), report.findings.items.len);
    }

    var checked: usize = 0;
    var total_nodes: usize = 0;
    var total_zombies: usize = 0;
    for (files.items) |wf| {
        const bytes = wf.bytes;
        const source_z = try allocator.allocSentinel(u8, bytes.len, 0);
        defer allocator.free(source_z);
        @memcpy(source_z, bytes);

        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();

        var tree = try std.zig.Ast.parse(aa, source_z, .{ .mode = .zig });
        if (tree.errors.len > 0) {
            if (!allow_parse_errors) return error.UnexpectedParseError;
            continue;
        }

        const reach = try zc.ast.checkReachability(aa, &tree);
        if (reach.duplicate_node != null or reach.unreached_node != null) {
            std.debug.print(
                "reachability failure in {s}: total={d} reached={d} dup={any} unreached={any}\n",
                .{ wf.rel_path, reach.total_nodes, reach.reached_nodes, reach.duplicate_node, reach.unreached_node },
            );
            return error.ReachabilityFailed;
        }
        try std.testing.expectEqual(reach.total_nodes, reach.reached_nodes + reach.zombie_nodes);
        checked += 1;
        total_nodes += reach.total_nodes;
        total_zombies += reach.zombie_nodes;
    }

    try std.testing.expect(checked >= min_files);
    return .{ .files = checked, .nodes = total_nodes, .zombies = total_zombies };
}

test "ast.children reachability: every node in every repo .zig file and Zig lib/std visited once" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const repo_root = zc_test_opts.repo_root orelse return error.MissingRepoRootOption;
    const repo = try verifyTreeReachability(a, io, repo_root, zc_test_opts.skip_root_dir, 50, false);
    try std.testing.expect(repo.files >= 50 and repo.nodes > 10_000);

    const std_dir = zc_test_opts.zig_std_dir orelse return error.MissingZigStdDirOption;
    const std_res = try verifyTreeReachability(a, io, std_dir, null, 100, true);
    try std.testing.expect(std_res.files >= 100 and std_res.nodes > 100_000);

    // Real `unreachable` expression in source has `keyword_unreachable` and is NOT a parser zombie.
    {
        const src_z = try a.allocSentinel(u8, "pub fn f() void { unreachable; }\n".len, 0);
        defer a.free(src_z);
        @memcpy(src_z, "pub fn f() void { unreachable; }\n");
        var tree = try std.zig.Ast.parse(a, src_z, .{ .mode = .zig });
        defer tree.deinit(a);
        var found_real_unreachable = false;
        for (0..tree.nodes.len) |idx| {
            const node: std.zig.Ast.Node.Index = @fromBackingInt(@intCast(idx));
            if (tree.nodeTag(node) == .unreachable_literal and tree.tokenTag(tree.nodeMainToken(node)) == .keyword_unreachable) {
                found_real_unreachable = true;
                try std.testing.expect(!zc.ast.isParserZombieNode(&tree, node));
            }
        }
        try std.testing.expect(found_real_unreachable);
    }
}

// ── Test 10: Live table rows `FUS-1` and `VER-1` kill their target mutations ──

test "live rows FUS-1 and VER-1: kill unauthorized KernelNode traversal and version constant bypasses" {
    const a = std.testing.allocator;

    // Locate live FUS-1 and VER-1 rows from table.rows.
    var fus_row: ?zc.Row = null;
    var ver_row: ?zc.Row = null;
    for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "FUS-1")) fus_row = row;
        if (std.mem.eql(u8, row.id, "VER-1")) ver_row = row;
    }
    const fus = fus_row orelse return error.MissingFusRow;
    const ver = ver_row orelse return error.MissingVerRow;

    // FUS-1: unauthorized traversal in codegen.zig, in graphs.zig outside static node_*/graph_*
    // decls, AND in tree.zig outside the traversal owner functions ALL fail.
    {
        const fus_rows = [_]zc.Row{fus};
        var state = try zc.rules.RunState.init(a, &fus_rows, NO_ALLOW);
        defer state.deinit(a);
        var report: zc.Report = .{};
        defer report.deinit(a);

        try zc.rules.checkBytes(
            a,
            "packages/groups/fusion/src/tree.zig",
            "pub const KernelNode = struct { prologue: u32, epilogue: u32 };\n" ++
                "pub const GemvCore = struct { slots: u32, slot_contracts: u32 };\n" ++
                "pub const MapCore = struct { slots: u32, slot_contracts: u32 };\n" ++
                "pub const RopeSlots = struct { epilogue: u32 };\n" ++
                "pub const RopeSlotContracts = struct { epilogue: u32 };\n" ++
                "pub const RopeCore = struct { slots: u32, slot_contracts: u32 };\n" ++
                "fn walkNode(n: KernelNode) u32 { return n.prologue + n.epilogue; }\n" ++
                "pub fn walk(c: GemvCore) u32 { return c.slots; }\n" ++
                "pub fn rogueTreeHelper(n: KernelNode) u32 { return n.prologue; }\n",
            &fus_rows,
            NO_ALLOW,
            &state,
            &report,
        );
        try zc.rules.checkBytes(
            a,
            "packages/groups/fusion/src/graphs.zig",
            "pub fn rogueGraphWalk(n: anytype) void { _ = n.epilogue; }\n",
            &fus_rows,
            NO_ALLOW,
            &state,
            &report,
        );
        try zc.rules.checkBytes(
            a,
            "packages/groups/fusion/src/codegen.zig",
            "pub fn walkBad(n: anytype) void {\n    _ = n.prologue;\n    _ = @field(n, \"epilogue\");\n    _ = n.slots;\n}\n",
            &fus_rows,
            NO_ALLOW,
            &state,
            &report,
        );

        // Expect 5 FUS-1 findings: 1 in tree.zig (rogueTreeHelper), 1 in graphs.zig (rogueGraphWalk),
        // and 3 in codegen.zig (walkBad).
        try std.testing.expectEqual(@as(usize, 5), report.findings.items.len);
        for (report.findings.items) |f| {
            try std.testing.expectEqualStrings("FUS-1", f.row_id);
        }
        try std.testing.expectEqualStrings("rogueTreeHelper", report.findings.items[0].decl);
        try std.testing.expectEqualStrings("rogueGraphWalk", report.findings.items[1].decl);
        try std.testing.expectEqualStrings("walkBad", report.findings.items[2].decl);
    }

    // Every allow entry in `table.rows` and `table.computed_allow` must pin `.name` (E3).
    for (zc.table.rows) |row| {
        for (row.allow) |al| {
            try std.testing.expect(al.name != null and al.name.?.len > 0);
        }
    }
    for (zc.table.computed_allow) |al| {
        try std.testing.expect(al.name != null and al.name.?.len > 0);
    }

    // VER-1: replacing `version.VERSION` with a literal triggers ZC-STALE; re-adding `VERSION`,
    // bare `VERSION_STR`/`VERSION_STRING`, prefixed `PKG_VERSION`/`QPK_VERSION`/`*_VERSION_STRING`,
    // or non-listed `FOO_ABI_VERSION`/`FOO_SCHEMA_VERSION` triggers VER-1 (exact count = 1 each),
    // while exact non-semver constants remain allowed (exact VER-1 count = 0).
    {
        const ver_rows = [_]zc.Row{ver};
        const qpk_no_ref = "pub fn main() void { _ = \"0.1.0\"; }\n";
        var r_stale = try zc.checkSource(a, "packages/quickpack/src/main.zig", qpk_no_ref, &ver_rows, NO_ALLOW);
        defer r_stale.deinit(a);
        try std.testing.expect(hasFindingId(&r_stale, "ZC-STALE"));

        const bad_decls = [_][]const u8{
            "const VERSION = \"0.1.0\";\n",
            "pub const VERSION_STR = \"0.1.0\";\n",
            "pub const VERSION_STRING = \"0.1.0\";\n",
            "pub const PKG_VERSION = \"0.1.0\";\n",
            "pub const QPK_VERSION = \"0.1.0\";\n",
            "pub const ENGINE_VERSION_STRING = \"0.2.0\";\n",
            "pub const FOO_ABI_VERSION = \"0.3.1\";\n",
            "pub const FOO_SCHEMA_VERSION = \"0.3.1\";\n",
        };
        for (bad_decls) |decl_src| {
            var state = try zc.rules.RunState.init(a, &ver_rows, NO_ALLOW);
            defer state.deinit(a);
            var report: zc.Report = .{};
            defer report.deinit(a);
            try zc.rules.checkBytes(a, "packages/quickengine/src/root.zig", decl_src, &ver_rows, NO_ALLOW, &state, &report);
            try std.testing.expectEqual(@as(usize, 1), report.findings.items.len);
            try std.testing.expectEqualStrings("VER-1", report.findings.items[0].row_id);
        }

        const ok_schema =
            "pub const CURRENT_SCHEMA_VERSION: u32 = 1;\n" ++
            "pub const ABI_VERSION: u32 = 2;\n" ++
            "pub const QS_BACKEND_ABI_VERSION: u32 = 1;\n" ++
            "pub const LOCK_MAX_VERSION: i64 = 2;\n";
        var state_ok = try zc.rules.RunState.init(a, &ver_rows, NO_ALLOW);
        defer state_ok.deinit(a);
        var report_ok: zc.Report = .{};
        defer report_ok.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickengine/src/root.zig", ok_schema, &ver_rows, NO_ALLOW, &state_ok, &report_ok);
        try std.testing.expectEqual(@as(usize, 0), report_ok.findings.items.len);
    }

    // TL-1: every process-spawn entry point (std.process.spawn, std.process.run, std.process.Child /
    // Child.init, std.process.replace, processSpawn, execve, fork, posix_spawn, popen, and @field
    // indirections) is caught outside packages/quickpack/src/tools.zig across both packages/ and src/,
    // while allowed inside the sole owner packages/quickpack/src/tools.zig.
    {
        var tl_row: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "TL-1")) tl_row = row;
        }
        const tl = tl_row orelse return error.MissingTlRow;
        try std.testing.expectEqual(@as(usize, 1), tl.owners.len);
        try std.testing.expectEqualStrings("packages/quickpack/src/tools.zig", tl.owners[0].path);
        try std.testing.expect(tl.owners[0].decl == null);
        try std.testing.expectEqual(@as(usize, 2), tl.scope.len);
        try std.testing.expectEqualStrings("packages/", tl.scope[0]);
        try std.testing.expectEqualStrings("src/", tl.scope[1]);
        const tl_rows = [_]zc.Row{tl};

        const bad_spawns = [_][]const u8{
            "const std = @import(\"std\");\npub fn f(io: std.Io) !void { _ = try std.process.spawn(io, .{ .argv = &.{\"sh\"} }); }\n",
            "const std = @import(\"std\");\npub fn f(a: std.mem.Allocator, io: std.Io) !void { _ = try std.process.run(a, io, .{ .argv = &.{\"sh\"} }); }\n",
            "const std = @import(\"std\");\npub fn f(a: std.mem.Allocator) void { _ = std.process.Child.init(&.{\"sh\"}, a); }\n",
            "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = std.process.replace(io, .{ .argv = &.{\"sh\"} }); }\n",
            "pub fn f(opts: anytype) void { _ = opts.processSpawn; }\n",
            "extern \"c\" fn execve(p: [*:0]const u8, a: anytype, e: anytype) c_int;\npub fn f() void { _ = execve; }\n",
            "pub fn f(x: anytype) void { _ = x.execveZ; }\n",
            "pub fn f(x: anytype) void { _ = x.execvpeZ; }\n",
            "pub fn f(x: anytype) void { _ = x.execvpeZ_expandArg0; }\n",
            "extern \"c\" fn fork() c_int;\npub fn f() void { _ = fork(); }\n",
            "extern \"c\" fn clone3() c_long;\npub fn f() void { _ = clone3(); }\n",
            "extern \"c\" fn posix_spawn() c_int;\npub fn f() void { _ = posix_spawn(); }\n",
            "extern \"c\" fn popen(cmd: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;\npub fn f() void { _ = popen; }\n",
            "extern \"c\" fn _popen(cmd: [*:0]const u8, mode: [*:0]const u8) ?*anyopaque;\npub fn f() void { _ = _popen; }\n",
            "const std = @import(\"std\");\npub fn f() void { _ = @field(std.process, \"spawn\"); }\n",
            "const std = @import(\"std\");\npub fn f() void { _ = @field(std.process, \"Child\"); }\n",
        };
        const target_paths = [_][]const u8{
            "packages/quickpack/src/rogue_spawn.zig",
            "src/rogue_spawn.zig",
        };
        for (target_paths) |tpath| {
            for (bad_spawns) |src_code| {
                var st = try zc.rules.RunState.init(a, &tl_rows, NO_ALLOW);
                defer st.deinit(a);
                var rep: zc.Report = .{};
                defer rep.deinit(a);
                try zc.rules.checkBytes(a, tpath, src_code, &tl_rows, NO_ALLOW, &st, &rep);
                try std.testing.expect(rep.findings.items.len >= 1);
                for (rep.findings.items) |f| {
                    try std.testing.expectEqualStrings("TL-1", f.row_id);
                }
            }
        }

        // Same spawn forms inside the sole owner packages/quickpack/src/tools.zig produce 0 findings.
        for (bad_spawns) |src_code| {
            var st_ok = try zc.rules.RunState.init(a, &tl_rows, NO_ALLOW);
            defer st_ok.deinit(a);
            var rep_ok: zc.Report = .{};
            defer rep_ok.deinit(a);
            try zc.rules.checkBytes(a, "packages/quickpack/src/tools.zig", src_code, &tl_rows, NO_ALLOW, &st_ok, &rep_ok);
            try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
        }
    }
}

// ── Test 11: Robustness — iterative walk on deep nesting, capped ZC-PARSE, and exact 16 MiB boundary ──

test "robustness: iterative walk on deep nesting, single ZC-PARSE finding per file, exact 16 MiB walk boundary" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const empty_rows: []const zc.Row = &.{};

    // 11a: Deep unbracketed `+` chain (50,000 terms) walks iteratively in Debug build without crash.
    {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "pub fn deepAdd(x: u32) u32 {\n    return x");
        for (0..50_000) |_| {
            try buf.appendSlice(a, " + 1");
        }
        try buf.appendSlice(a, ";\n}\n");

        const name_rows = [_]zc.Row{.{
            .id = "DEEP-N",
            .added_by = "ZC1b",
            .scope = &.{"src/"},
            .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "prologue" }} } },
        }};
        var r = try zc.checkSource(a, "src/deep_add.zig", buf.items, &name_rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 11b: Deep unbracketed field chain (50,000 accesses `a.b.b...b.prologue`) walks iteratively in
    //      Debug build without crash and still catches the forbidden name at the tail.
    {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(a);
        try buf.appendSlice(a, "pub fn deepField(x: anytype) void {\n    _ = x");
        for (0..50_000) |_| {
            try buf.appendSlice(a, ".b");
        }
        try buf.appendSlice(a, ".prologue;\n}\n");

        const name_rows = [_]zc.Row{.{
            .id = "DEEP-FLD",
            .added_by = "ZC1b",
            .scope = &.{"src/"},
            .rule = .{ .names_only_in_owners = .{ .names = &.{.{ .exact = "prologue" }} } },
        }};
        var r = try zc.checkSource(a, "src/deep_field.zig", buf.items, &name_rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("DEEP-FLD", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("deepField", r.findings.items[0].decl);
    }

    // 11c: Parse-error cap — 250 invalid tokens produce exactly ONE ZC-PARSE finding with count.
    {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(a);
        for (0..250) |_| {
            try buf.appendSlice(a, "pub const x = 1;\x01\n");
        }
        var r = try zc.checkSource(a, "src/many_tok_err.zig", buf.items, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("ZC-PARSE", r.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "+ 249 more parse error(s)") != null);
    }

    // 11d: Parse-error cap — 200 recoverable syntax errors produce exactly ONE ZC-PARSE finding with count.
    {
        var buf: std.ArrayListUnmanaged(u8) = .empty;
        defer buf.deinit(a);
        for (0..200) |_| {
            try buf.appendSlice(a, "pub const a = ;\n");
        }
        var r = try zc.checkSource(a, "src/many_syn_err.zig", buf.items, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("ZC-PARSE", r.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "more parse error(s)") != null);
    }

    // 11e: Exact 16 MiB boundary through `checkTree` (`walk.zig`):
    //      exact `MAX_FILE_BYTES` passes (0 findings, files_checked == 1);
    //      `MAX_FILE_BYTES + 1` fails with exactly 1 `ZC-BYTES` finding.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "exact/src");
        try tmp.dir.createDirPath(io, "over/src");

        const exact_buf = try a.alloc(u8, zc.walk.MAX_FILE_BYTES);
        defer a.free(exact_buf);
        const header = "pub const ok: u32 = 1;\n";
        @memcpy(exact_buf[0..header.len], header);
        @memset(exact_buf[header.len..], ' ');
        exact_buf[exact_buf.len - 1] = '\n';
        try tmp.dir.writeFile(io, .{ .sub_path = "exact/src/ok16m.zig", .data = exact_buf });

        const over_buf = try a.alloc(u8, zc.walk.MAX_FILE_BYTES + 1);
        defer a.free(over_buf);
        @memcpy(over_buf[0..header.len], header);
        @memset(over_buf[header.len..], ' ');
        over_buf[over_buf.len - 1] = '\n';
        try tmp.dir.writeFile(io, .{ .sub_path = "over/src/over16m.zig", .data = over_buf });

        const exact_path = try tmp.dir.realPathFileAlloc(io, "exact", a);
        defer a.free(exact_path);
        var r_exact = try zc.checkTree(a, io, exact_path, empty_rows, NO_ALLOW);
        defer r_exact.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r_exact.files_checked);
        try std.testing.expectEqual(@as(usize, 0), r_exact.findings.items.len);

        const over_path = try tmp.dir.realPathFileAlloc(io, "over", a);
        defer a.free(over_path);
        var r_over = try zc.checkTree(a, io, over_path, empty_rows, NO_ALLOW);
        defer r_over.deinit(a);
        try expectSingleFinding(&r_over, "ZC-BYTES", 1, 1, "");
    }
}

test "#467 item 1: HandlerChecker walks deep expressions iteratively without stack overflow" {
    const a = std.testing.allocator;
    const empty_rows: []const zc.Row = &.{};
    const handler_rows = [_]zc.Row{.{
        .id = "DEEP-OR",
        .added_by = "467",
        .scope = &.{"src/"},
        .rule = .{ .no_error_dropping_handlers = .{} },
    }};

    var buf_ok: std.ArrayListUnmanaged(u8) = .empty;
    defer buf_ok.deinit(a);
    try buf_ok.appendSlice(a, "pub fn ok(x: u32) !void {\n    try f() catch |err| {\n        _ = x");
    for (0..50_000) |_| try buf_ok.appendSlice(a, " + 1");
    try buf_ok.appendSlice(a, ";\n        return err;\n    };\n}\n");
    var r_ok = try zc.checkSource(a, "src/deep_catch_ok.zig", buf_ok.items, &handler_rows, NO_ALLOW);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

    var buf_drop: std.ArrayListUnmanaged(u8) = .empty;
    defer buf_drop.deinit(a);
    try buf_drop.appendSlice(a, "pub fn bad(x: anytype) void {\n    f() catch {\n        _ = x");
    for (0..50_000) |_| try buf_drop.appendSlice(a, ".b");
    try buf_drop.appendSlice(a, ";\n    };\n}\n");
    var r_drop = try zc.checkSource(a, "src/deep_catch_bad.zig", buf_drop.items, &handler_rows, NO_ALLOW);
    defer r_drop.deinit(a);
    try std.testing.expectEqual(@as(usize, 1), r_drop.findings.items.len);
    try std.testing.expectEqualStrings("DEEP-OR", r_drop.findings.items[0].row_id);

    // Control: valid 300-branch else-if chain continues to pass cleanly (no artificial cap).
    var buf_ei: std.ArrayListUnmanaged(u8) = .empty;
    defer buf_ei.deinit(a);
    try buf_ei.appendSlice(a, "pub fn chain(c: bool) void {\n    ");
    for (0..300) |idx| {
        if (idx > 0) try buf_ei.appendSlice(a, " else ");
        try buf_ei.appendSlice(a, "if (c) {}");
    }
    try buf_ei.appendSlice(a, "\n}\n");
    var r_ei = try zc.checkSource(a, "src/chain300.zig", buf_ei.items, empty_rows, NO_ALLOW);
    defer r_ei.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ei.findings.items.len);
}

test "#467 items 2 & 3: 500k semicolons parse-error cap & shared 16 MiB exact boundary in resolved_graph" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    const empty_rows: []const zc.Row = &.{};

    // Item 2: 500,000 ';' lines must not stall and must emit exactly ONE ZC-PARSE finding.
    {
        var buf = try a.alloc(u8, 500_000 * 2);
        defer a.free(buf);
        for (0..500_000) |i| {
            buf[i * 2] = ';';
            buf[i * 2 + 1] = '\n';
        }
        var r = try zc.checkSource(a, "src/many_semi.zig", buf, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("ZC-PARSE", r.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "more parse error(s)") != null);
    }

    // Item 3: shared walk.readFileLimited boundary at exact 16 MiB in resolved_graph
    // (both .zig file and manifest file pass at MAX_FILE_BYTES and emit ZC-BYTES at MAX_FILE_BYTES + 1).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const exact_buf = try a.alloc(u8, zc.walk.MAX_FILE_BYTES);
        defer a.free(exact_buf);
        const header = "pub const ok: u32 = 1;\n";
        @memcpy(exact_buf[0..header.len], header);
        @memset(exact_buf[header.len..], ' ');
        exact_buf[exact_buf.len - 1] = '\n';
        try tmp.dir.writeFile(io, .{ .sub_path = "ok16m.zig", .data = exact_buf });

        const over_buf = try a.alloc(u8, zc.walk.MAX_FILE_BYTES + 1);
        defer a.free(over_buf);
        @memcpy(over_buf[0..header.len], header);
        @memset(over_buf[header.len..], ' ');
        over_buf[over_buf.len - 1] = '\n';
        try tmp.dir.writeFile(io, .{ .sub_path = "over16m.zig", .data = over_buf });

        const ok_path = try tmp.dir.realPathFileAlloc(io, "ok16m.zig", a);
        defer a.free(ok_path);
        const over_path = try tmp.dir.realPathFileAlloc(io, "over16m.zig", a);
        defer a.free(over_path);

        const m_ok = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}\n", .{ok_path});
        defer a.free(m_ok);
        var r_ok = try zc.resolved_graph.checkManifestBytes(a, io, "ok.tsv", m_ok);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

        const m_over = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}\n", .{over_path});
        defer a.free(m_over);
        var r_over = try zc.resolved_graph.checkManifestBytes(a, io, "over.tsv", m_over);
        defer r_over.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r_over.findings.items.len);
        try std.testing.expectEqualStrings("ZC-BYTES", r_over.findings.items[0].row_id);

        // Manifest file itself at exact MAX_FILE_BYTES passes; MAX_FILE_BYTES + 1 fails with ZC-BYTES.
        try tmp.dir.writeFile(io, .{ .sub_path = "tiny.zig", .data = "pub const ok: u32 = 1;\n" });
        const tiny_path = try tmp.dir.realPathFileAlloc(io, "tiny.zig", a);
        defer a.free(tiny_path);
        const m_line = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}\n", .{tiny_path});
        defer a.free(m_line);
        const mf_exact = try a.alloc(u8, zc.walk.MAX_FILE_BYTES);
        defer a.free(mf_exact);
        @memcpy(mf_exact[0..m_line.len], m_line);
        @memset(mf_exact[m_line.len..], '\n');
        try tmp.dir.writeFile(io, .{ .sub_path = "exact.tsv", .data = mf_exact });
        const mf_exact_path = try tmp.dir.realPathFileAlloc(io, "exact.tsv", a);
        defer a.free(mf_exact_path);
        var r_mf_ok = try zc.resolved_graph.checkManifestFile(a, io, mf_exact_path);
        defer r_mf_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_mf_ok.findings.items.len);

        const mf_over = try a.alloc(u8, zc.walk.MAX_FILE_BYTES + 1);
        defer a.free(mf_over);
        @memcpy(mf_over[0..m_line.len], m_line);
        @memset(mf_over[m_line.len..], '\n');
        try tmp.dir.writeFile(io, .{ .sub_path = "over.tsv", .data = mf_over });
        const mf_over_path = try tmp.dir.realPathFileAlloc(io, "over.tsv", a);
        defer a.free(mf_over_path);
        var r_mf_over = try zc.resolved_graph.checkManifestFile(a, io, mf_over_path);
        defer r_mf_over.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r_mf_over.findings.items.len);
        try std.testing.expectEqualStrings("ZC-BYTES", r_mf_over.findings.items[0].row_id);
    }
}

// ── Test 12: `ast.position` & `ast.tokenPosition` — parent classification & grouping rules ──

fn expectTokenPos(a: std.mem.Allocator, src: []const u8, target_name: []const u8, want: zc.ast.Position) !void {
    const src_z = try a.allocSentinel(u8, src.len, 0);
    defer a.free(src_z);
    @memcpy(src_z, src);
    var tree = try std.zig.Ast.parse(a, src_z, .{ .mode = .zig });
    defer tree.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), tree.errors.len);

    var pm = try zc.ast.buildParents(a, &tree);
    defer pm.deinit(a);

    var toks = try zc.ast.collectNameTokens(a, &tree);
    defer {
        for (toks.items) |nt| a.free(nt.name);
        toks.deinit(a);
    }

    var found: usize = 0;
    for (toks.items) |nt| {
        if (std.mem.eql(u8, nt.name, target_name)) {
            found += 1;
            const got = zc.ast.tokenPosition(&tree, &pm, nt.tok);
            try std.testing.expectEqual(want, got);
        }
    }
    try std.testing.expectEqual(@as(usize, 1), found);
}

test "ast.position: classifies parent roles, strips ONLY grouped_expression, distinguishes tuple vs named container fields" {
    const a = std.testing.allocator;

    try expectTokenPos(a, "pub const S = struct { tgt: usize = 0 };\n", "tgt", .container_field_decl);
    try expectTokenPos(a, "pub const S = struct { x: tgt };\n", "tgt", .container_field_type);
    try expectTokenPos(a, "pub const S = struct { tgt };\n", "tgt", .container_field_type);
    try expectTokenPos(a, "pub const S = struct { x: usize align(tgt) };\n", "tgt", .container_field_align);
    try expectTokenPos(a, "pub const S = struct { x: usize = tgt };\n", "tgt", .container_field_default);
    try expectTokenPos(a, "pub const s = .{ .tgt = 0 };\n", "tgt", .struct_init_field_name);
    try expectTokenPos(a, "pub const s = .{ .x = a.tgt };\n", "tgt", .struct_init_field_value);
    try expectTokenPos(a, "pub const s = tgt{ .x = 0 };\n", "tgt", .struct_init_type);
    try expectTokenPos(a, "pub const arr = .{a.tgt};\n", "tgt", .array_init_elem);
    try expectTokenPos(a, "pub fn f(a: anytype) void { const v = a.tgt; _ = v; }\n", "tgt", .var_init);
    try expectTokenPos(a, "pub fn f(a: anytype) void { a.tgt = 1; }\n", "tgt", .assign_lhs);
    try expectTokenPos(a, "pub fn f(a: anytype, v: *usize) void { v.* = a.tgt; }\n", "tgt", .assign_rhs);
    try expectTokenPos(a, "pub fn f(a: anytype) void { a.tgt +|= 1; }\n", "tgt", .assign_compound_lhs);
    try expectTokenPos(a, "pub fn f(a: anytype, v: *usize) void { v.* +|= a.tgt; }\n", "tgt", .assign_compound_rhs);
    try expectTokenPos(a, "pub fn f(a: anytype) void { a.tgt(); }\n", "tgt", .call_callee);
    try expectTokenPos(a, "pub fn f(a: anytype) void { g(a.tgt); }\n", "tgt", .call_arg);
    try expectTokenPos(a, "pub fn f(a: anytype) usize { return @as(usize, a.tgt); }\n", "tgt", .builtin_arg);
    try expectTokenPos(a, "pub fn f(a: anytype) void { _ = a.tgt.sub; }\n", "tgt", .field_access_base);
    try expectTokenPos(a, "pub fn f(a: anytype) void { _ = a.tgt[0]; }\n", "tgt", .index_base);
    try expectTokenPos(a, "pub fn f(a: anytype, arr: []u8) u8 { return arr[a.tgt]; }\n", "tgt", .index_key);
    try expectTokenPos(a, "pub fn f(a: anytype) void { _ = a.tgt[0..1]; }\n", "tgt", .slice_base);
    try expectTokenPos(a, "pub fn f(a: anytype, arr: []u8) []u8 { return arr[0..a.tgt]; }\n", "tgt", .slice_bound);
    try expectTokenPos(a, "pub fn f(a: anytype) bool { return a.tgt < 10; }\n", "tgt", .compare);
    try expectTokenPos(a, "pub fn f(a: anytype) bool { return (((a.tgt))) >= 10; }\n", "tgt", .compare);
    try expectTokenPos(a, "pub fn f(a: anytype) usize { return a.tgt +| 1; }\n", "tgt", .binop_arith);
    try expectTokenPos(a, "pub fn f(a: anytype) usize { return (((@field(a, \"tgt\")))) +| 1; }\n", "tgt", .binop_arith);
    try expectTokenPos(a, "pub fn f(a: anytype) usize { return a.tgt & 15; }\n", "tgt", .binop_bitwise);
    try expectTokenPos(a, "pub fn f(a: anytype) bool { return a.tgt and true; }\n", "tgt", .binop_bool);
    try expectTokenPos(a, "pub fn f(a: anytype) usize { return a.tgt orelse 0; }\n", "tgt", .binop_other);
    try expectTokenPos(a, "pub fn f(a: anytype) void { _ = &a.tgt; }\n", "tgt", .unary_address_of);
    try expectTokenPos(a, "pub fn f(a: anytype) void { _ = a.tgt.*; }\n", "tgt", .unary_deref);
    try expectTokenPos(a, "pub fn f(a: anytype) !void { _ = try a.tgt; }\n", "tgt", .unary_try);
    try expectTokenPos(a, "pub fn f(a: anytype) bool { return !a.tgt; }\n", "tgt", .unary_other);
    try expectTokenPos(a, "pub fn f(a: anytype) usize { return (a.tgt catch 0); }\n", "tgt", .catch_lhs);
    try expectTokenPos(a, "pub fn f(a: anytype, e: anytype) usize { return e catch a.tgt; }\n", "tgt", .catch_rhs);
    try expectTokenPos(a, "pub fn f(a: anytype) usize { return (a.tgt); }\n", "tgt", .return_val);
    try expectTokenPos(a, "pub fn f(a: anytype) usize { return blk: { break :blk a.tgt; }; }\n", "tgt", .break_or_continue_val);
    try expectTokenPos(a, "pub fn f(a: anytype) void { defer a.tgt; }\n", "tgt", .defer_or_errdefer);
    try expectTokenPos(a, "pub fn f(a: anytype) void { if (a.tgt) {} }\n", "tgt", .if_cond);
    try expectTokenPos(a, "pub fn f(a: anytype, c: bool) usize { return if (c) a.tgt else 0; }\n", "tgt", .if_branch);
    try expectTokenPos(a, "pub fn f(a: anytype) void { while (a.tgt) break; }\n", "tgt", .while_part);
    try expectTokenPos(a, "pub fn f(a: anytype) void { for (a.tgt) |_| {} }\n", "tgt", .for_part);
    try expectTokenPos(a, "pub fn f(a: anytype) void { switch (a.tgt) { else => {} } }\n", "tgt", .switch_cond);
    try expectTokenPos(a, "pub fn f(a: anytype, k: u8) usize { return switch (k) { else => a.tgt }; }\n", "tgt", .switch_case);
    try expectTokenPos(a, "pub fn f(a: anytype) void { a.tgt; }\n", "tgt", .block_stmt);
    try expectTokenPos(a, "pub fn f() type { return *tgt; }\n", "tgt", .type_expr);
    try expectTokenPos(a, "pub fn f(a: anytype) void { var x: usize = 0; x, _ = a.tgt; }\n", "tgt", .destructure);
    try expectTokenPos(a, "pub fn f(tgt: usize) void {}\n", "tgt", .decl_other);

    // Non-grouping wrapper is NEVER stripped: `@as(usize, a.tgt) >= 10` is `.builtin_arg`, NOT `.compare`.
    try expectTokenPos(a, "pub fn f(a: anytype) bool { return @as(usize, a.tgt) >= 10; }\n", "tgt", .builtin_arg);
}

// ── Test 13: Inverted `no_binop_on_field` fixtures + template property test ──

test "no_binop_on_field: inverted position checks, exact line:col, passing controls, and template property test" {
    const a = std.testing.allocator;
    const rows = [_]zc.Row{.{
        .id = "BO-1",
        .added_by = "op-args-1b",
        .scope = &.{"src/"},
        .owners = &.{.{ .path = "src/owner.zig" }},
        .rule = .{ .no_binop_on_field = .{ .fields = &.{"byte_offset"} } },
    }};

    const Case = struct { src: []const u8, line: u32, col: u32, decl: []const u8 };
    const cases = [_]Case{
        .{ .src = "pub fn f(a: anytype, n: usize) usize {\n    return a.byte_offset +| n;\n}\n", .line = 2, .col = 14, .decl = "f" },
        .{ .src = "pub fn f(a: anytype, n: usize) void {\n    a.byte_offset +|= n;\n}\n", .line = 2, .col = 7, .decl = "f" },
        .{ .src = "pub fn f(a: anytype, n: usize) usize {\n    return (((a.byte_offset))) +| n;\n}\n", .line = 2, .col = 17, .decl = "f" },
        .{ .src = "pub fn f(a: anytype, n: usize) usize {\n    return @field(a, \"byte_offset\") +| n;\n}\n", .line = 2, .col = 22, .decl = "f" },
        .{ .src = "pub fn f(a: anytype, n: usize) usize {\n    return a.@\"byte_offset\" +| n;\n}\n", .line = 2, .col = 14, .decl = "f" },
        .{ .src = "pub fn f(a: anytype) usize {\n    const o = a.byte_offset;\n    return o;\n}\n", .line = 2, .col = 17, .decl = "f" },
        .{ .src = "pub fn f(a: anytype) usize {\n    return addSat(a.byte_offset, 1);\n}\n", .line = 2, .col = 21, .decl = "f" },
        .{ .src = "pub fn f(a: anytype) usize {\n    return (a.byte_offset & 0xff) +| 1;\n}\n", .line = 2, .col = 15, .decl = "f" },
        .{ .src = "pub fn f(a: anytype) usize {\n    const s = .{ .other = a.byte_offset };\n    return s.other;\n}\n", .line = 2, .col = 29, .decl = "f" },
        .{ .src = "pub const BadTuple = struct {\n    byte_offset,\n};\n", .line = 2, .col = 5, .decl = "BadTuple" },
    };

    const owner_src = "pub fn compute(a: anytype, n: usize) usize { return a.byte_offset +| n; }\n";
    for (cases) |c| {
        try expectCleanParse(a, c.src);
        var state = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer state.deinit(a);
        var report: zc.Report = .{};
        defer report.deinit(a);
        try zc.rules.checkBytes(a, "src/owner.zig", owner_src, &rows, NO_ALLOW, &state, &report);
        try zc.rules.checkBytes(a, "src/bad.zig", c.src, &rows, NO_ALLOW, &state, &report);
        try state.finalize(a, &rows, NO_ALLOW, &report);
        try expectSingleFinding(&report, "BO-1", c.line, c.col, c.decl);
    }

    // Passing controls: container field decl, struct-init field name (including grouped struct init & quoted ident), comments, strings, owner.
    {
        const clean =
            \\// a.byte_offset +| n
            \\pub const S = struct {
            \\    byte_offset: usize = 0,
            \\};
            \\pub fn initView() S {
            \\    const s1: S = .{ .byte_offset = (0) };
            \\    const s2: S = (.{ .@"byte_offset" = 4 });
            \\    _ = "byte_offset";
            \\    return if (true) s1 else s2;
            \\}
            \\
        ;
        try expectCleanParse(a, clean);
        var state = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer state.deinit(a);
        var report: zc.Report = .{};
        defer report.deinit(a);
        try zc.rules.checkBytes(a, "src/owner.zig", owner_src, &rows, NO_ALLOW, &state, &report);
        try zc.rules.checkBytes(a, "src/clean.zig", clean, &rows, NO_ALLOW, &state, &report);
        try state.finalize(a, &rows, NO_ALLOW, &report);
        try std.testing.expectEqual(@as(usize, 0), report.findings.items.len);
    }

    // Positive grouping property: when `.compare` is explicitly in `passing_positions`,
    // `(((x.byte_offset))) >= max` passes while `@as(usize, x.byte_offset) >= max` fails.
    {
        const cmp_rows = [_]zc.Row{.{
            .id = "BO-CMP",
            .added_by = "op-args-1b",
            .scope = &.{"src/"},
            .rule = .{ .no_binop_on_field = .{
                .fields = &.{"byte_offset"},
                .passing_positions = &.{ .container_field_decl, .struct_init_field_name, .compare },
            } },
        }};
        const ok_grp = "pub fn f(x: anytype, max: usize) bool { return (((x.byte_offset))) >= max; }\n";
        try expectCleanParse(a, ok_grp);
        var r_ok = try zc.checkSource(a, "src/ok.zig", ok_grp, &cmp_rows, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

        const bad_cast = "pub fn f(x: anytype, max: usize) bool { return @as(usize, x.byte_offset) >= max; }\n";
        try expectCleanParse(a, bad_cast);
        var r_bad = try zc.checkSource(a, "src/bad.zig", bad_cast, &cmp_rows, NO_ALLOW);
        defer r_bad.deinit(a);
        try expectSingleFinding(&r_bad, "BO-CMP", 1, 61, "f");

        // Under the default `no_binop_on_field` passing_positions (no `.compare`), a compare fails.
        const def_rows = [_]zc.Row{.{
            .id = "BO-DEF",
            .added_by = "op-args-1b",
            .scope = &.{"src/"},
            .rule = .{ .no_binop_on_field = .{ .fields = &.{"byte_offset"} } },
        }};
        var r_def_cmp = try zc.checkSource(a, "src/bad_cmp.zig", ok_grp, &def_rows, NO_ALLOW);
        defer r_def_cmp.deinit(a);
        try expectSingleFinding(&r_def_cmp, "BO-DEF", 1, 53, "f");
    }

    // Template property test across operand wrappers E, receiver wrappers R, position slots P, and aliases.
    {
        const prop_rows = [_]zc.Row{.{
            .id = "PROP-BO",
            .added_by = "op-args-1b",
            .scope = &.{"src/"},
            .rule = .{ .no_binop_on_field = .{ .fields = &.{"byte_offset"} } },
        }};

        const e_wrappers = [_][]const u8{
            "({s})",
            "{s}.*",
            "{s}.?",
            "&{s}",
            "comptime {s}",
            "nosuspend {s}",
            "@as(usize, {s})",
            "@intCast({s})",
            "@truncate({s})",
            "@bitCast({s})",
            "blk: {{ break :blk {s}; }}",
            "if (c) {s} else other",
            "switch (tag) {{ 0 => {s}, else => other }}",
            "opt orelse {s}",
            "err_v catch {s}",
            ".{{{s}}}",
            "{s} +| n",
            "{s} + n",
        };
        inline for (e_wrappers) |wrap| {
            const expr = try std.fmt.allocPrint(a, wrap, .{"a.byte_offset"});
            defer a.free(expr);
            const src = try std.fmt.allocPrint(a, "pub fn t(a: anytype) void {{ _ = {s}; }}\n", .{expr});
            defer a.free(src);
            try expectCleanParse(a, src);
            var r = try zc.checkSource(a, "src/prop_bo.zig", src, &prop_rows, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("PROP-BO", r.findings.items[0].row_id);
        }

        const r_wrappers = [_][]const u8{
            "getT().byte_offset",
            "arr[0].byte_offset",
            "(if (c) t1 else t2).byte_offset",
            "(opt orelse t1).byte_offset",
            "(try getErr()).byte_offset",
            "@field(getT(), \"byte_offset\")",
            "@field(arr[0], \"byte_offset\")",
        };
        for (r_wrappers) |rexpr| {
            const src = try std.fmt.allocPrint(a, "pub fn t() !void {{ _ = {s} +| 1; }}\n", .{rexpr});
            defer a.free(src);
            try expectCleanParse(a, src);
            var r = try zc.checkSource(a, "src/prop_bo_r.zig", src, &prop_rows, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("PROP-BO", r.findings.items[0].row_id);
        }

        const p_templates = [_][]const u8{
            "pub fn t(a: anytype) void {{ const v = {s}; _ = v; }}\n",
            "pub fn t(a: anytype) void {{ var v = {s}; _ = v; }}\n",
            "pub fn t(a: anytype) void {{ var v: usize = 0; v = {s}; _ = v; }}\n",
            "pub fn t(a: anytype) void {{ sink({s}); }}\n",
            "pub fn t(a: anytype) void {{ const s = .{{ .f = {s} }}; _ = s; }}\n",
            "pub fn t(a: anytype) void {{ const arr2 = .{{{s}}}; _ = arr2; }}\n",
            "pub fn t(a: anytype) void {{ _ = {s}; }}\n",
            "pub fn t(a: anytype) void {{ defer _ = {s}; }}\n",
            "pub fn t(a: anytype) void {{ errdefer _ = {s}; }}\n",
            "pub fn t(a: anytype) void {{ switch ({s}) {{ else => {{}} }} }}\n",
            "pub fn t(a: anytype) void {{ _ = outer: {{ break :outer {s}; }}; }}\n",
            "pub fn t(a: anytype) void {{ @call(.auto, sink, .{{{s}}}); }}\n",
            "pub fn t(a: anytype) void {{ const al = {s}; sink(al); }}\n",
            "pub fn t(a: anytype) void {{ if ({s}) |al| sink(al); }}\n",
            "pub fn t(a: anytype) void {{ const al, const b = .{{ {s}, 0 }}; sink(al); _ = b; }}\n",
        };
        inline for (p_templates) |ptmpl| {
            const src = try std.fmt.allocPrint(a, ptmpl, .{"a.byte_offset"});
            defer a.free(src);
            try expectCleanParse(a, src);
            var r = try zc.checkSource(a, "src/prop_bo_p.zig", src, &prop_rows, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("PROP-BO", r.findings.items[0].row_id);
        }
    }
}

// ── Test 14: Live OA-V1 / OA-V1-W / OA-V1-OLD / OA-V1-Z2 row checks ──

test "OA-V1, OA-V1-W, OA-V1-OLD, OA-V1-Z2: validate* camel_prefix semantics, witness refusal, and dispatch confinement" {
    const a = std.testing.allocator;

    // 1. OA-V1 `camel_prefix = "validate"` passes `validate` and non-uppercase continuations
    //    (`validated`, `validate_X`, `validate2X`), and catches both `validateRope` and `validateInputs`.
    {
        var oa_v1: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "OA-V1")) {
                oa_v1 = row;
                break;
            }
        }
        var row_no_allow = oa_v1.?;
        row_no_allow.allow = &.{};
        const single = [_]zc.Row{row_no_allow};

        const src_ok =
            \\pub fn f() !void {
            \\    _ = try op_contract.validate(&c, r, &facts, {});
            \\    const validated = true;
            \\    const validate_X = 1;
            \\    const validate2X = 2;
            \\    _ = .{ validated, validate_X, validate2X };
            \\}
            \\
        ;
        var st_ok = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st_ok.deinit(a);
        var rep_ok: zc.Report = .{};
        defer rep_ok.deinit(a);
        try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub fn validate() void {}\n", &single, NO_ALLOW, &st_ok, &rep_ok);
        try zc.rules.checkBytes(a, "src/ops.zig", src_ok, &single, NO_ALLOW, &st_ok, &rep_ok);
        try st_ok.finalize(a, &single, NO_ALLOW, &rep_ok);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);

        for ([_][]const u8{ "validateRope", "validateInputs" }) |bad_name| {
            const src_bad = try std.fmt.allocPrint(a, "pub fn {s}() void {{}}\n", .{bad_name});
            defer a.free(src_bad);
            var st_bad = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st_bad.deinit(a);
            var rep_bad: zc.Report = .{};
            defer rep_bad.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub fn validate() void {}\n", &single, NO_ALLOW, &st_bad, &rep_bad);
            try zc.rules.checkBytes(a, "src/ops.zig", src_bad, &single, NO_ALLOW, &st_bad, &rep_bad);
            try st_bad.finalize(a, &single, NO_ALLOW, &rep_bad);
            try expectSingleFinding(&rep_bad, "OA-V1", 1, 8, bad_name);
        }
    }

    // 2. OA-V1-W refuses witness/ticket-field/mint construction outside `src/op_contract/root.zig`,
    //    and OA-V1-T / OA-V1-TM / OA-V1-TR confine DispatchTicket and exemption mints to their owners.
    {
        var oa_w: ?zc.Row = null;
        var oa_t: ?zc.Row = null;
        var oa_tm: ?zc.Row = null;
        var oa_tr: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "OA-V1-W")) oa_w = row;
            if (std.mem.eql(u8, row.id, "OA-V1-T")) oa_t = row;
            if (std.mem.eql(u8, row.id, "OA-V1-TM")) oa_tm = row;
            if (std.mem.eql(u8, row.id, "OA-V1-TR")) oa_tr = row;
        }
        const single_w = [_]zc.Row{oa_w.?};
        const forge = "pub fn forge() V { return .{ .route = .metal, .dims = .{}, ._witness = .{} }; }\n";
        var st = try zc.rules.RunState.init(a, &single_w, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "src/op_contract/root.zig", "const ValidateWitness = struct { _route_kernels: []const u64 };\n", &single_w, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/ext/llm.zig", forge, &single_w, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single_w, NO_ALLOW, &rep);
        try expectSingleFinding(&rep, "OA-V1-W", 1, 61, "forge");

        // Each restricted ticket field / mint name in OA-V1-W is caught outside `src/op_contract/root.zig`.
        const bad_w_cases = [_]struct { src: []const u8, col: u32 }{
            .{ .src = "pub fn f() T { return .{ .dispatch_ticket_kernels = null }; }\n", .col = 27 },
            .{ .src = "pub fn f(v: anytype) void { _ = v._route_kernels; }\n", .col = 35 },
            .{ .src = "pub fn f() void { _ = oc.mintTestTicket(); }\n", .col = 26 },
        };
        for (bad_w_cases) |c| {
            var st_w = try zc.rules.RunState.init(a, &single_w, NO_ALLOW);
            defer st_w.deinit(a);
            var r_w: zc.Report = .{};
            defer r_w.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_w, NO_ALLOW, &st_w, &r_w);
            try zc.rules.checkBytes(a, "src/ops.zig", c.src, &single_w, NO_ALLOW, &st_w, &r_w);
            try st_w.finalize(a, &single_w, NO_ALLOW, &r_w);
            try expectSingleFinding(&r_w, "OA-V1-W", 1, c.col, "f");
        }

        // OA-V1-T allows DispatchTicket in all 4 owners and refuses it in op files.
        const single_t = [_]zc.Row{oa_t.?};
        const dt_src = "pub fn f(t: op_contract.DispatchTicket) void { _ = t; }\n";
        {
            var st_t = try zc.rules.RunState.init(a, &single_t, NO_ALLOW);
            defer st_t.deinit(a);
            var r_t: zc.Report = .{};
            defer r_t.deinit(a);
            for ([_][]const u8{ "src/encoder.zig", "src/mlx_compat/mlx.zig", "src/op_contract/root.zig", "src/replay.zig" }) |owner_p| {
                try zc.rules.checkBytes(a, owner_p, dt_src, &single_t, NO_ALLOW, &st_t, &r_t);
            }
            try st_t.finalize(a, &single_t, NO_ALLOW, &r_t);
            try std.testing.expectEqual(@as(usize, 0), r_t.findings.items.len);
        }
        {
            var st_t = try zc.rules.RunState.init(a, &single_t, NO_ALLOW);
            defer st_t.deinit(a);
            var r_bad_t: zc.Report = .{};
            defer r_bad_t.deinit(a);
            for ([_][]const u8{ "src/encoder.zig", "src/mlx_compat/mlx.zig", "src/op_contract/root.zig", "src/replay.zig" }) |owner_p| {
                try zc.rules.checkBytes(a, owner_p, "pub const ok = 1;\n", &single_t, NO_ALLOW, &st_t, &r_bad_t);
            }
            try zc.rules.checkBytes(a, "src/ops.zig", dt_src, &single_t, NO_ALLOW, &st_t, &r_bad_t);
            try st_t.finalize(a, &single_t, NO_ALLOW, &r_bad_t);
            try expectSingleFinding(&r_bad_t, "OA-V1-T", 1, 25, "f");
        }

        // OA-V1-TM confines mintMlxCompatTicket to mlx.zig & op_contract (refused in replay.zig).
        const single_tm = [_]zc.Row{oa_tm.?};
        const tm_src = "pub fn f() void { _ = oc.mintMlxCompatTicket(); }\n";
        {
            var st_tm = try zc.rules.RunState.init(a, &single_tm, NO_ALLOW);
            defer st_tm.deinit(a);
            var r_tm: zc.Report = .{};
            defer r_tm.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_tm, NO_ALLOW, &st_tm, &r_tm);
            try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", tm_src, &single_tm, NO_ALLOW, &st_tm, &r_tm);
            try st_tm.finalize(a, &single_tm, NO_ALLOW, &r_tm);
            try std.testing.expectEqual(@as(usize, 0), r_tm.findings.items.len);
        }
        {
            var st_tm = try zc.rules.RunState.init(a, &single_tm, NO_ALLOW);
            defer st_tm.deinit(a);
            var r_tm_bad: zc.Report = .{};
            defer r_tm_bad.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_tm, NO_ALLOW, &st_tm, &r_tm_bad);
            try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", "pub const ok = 1;\n", &single_tm, NO_ALLOW, &st_tm, &r_tm_bad);
            try zc.rules.checkBytes(a, "src/replay.zig", tm_src, &single_tm, NO_ALLOW, &st_tm, &r_tm_bad);
            try st_tm.finalize(a, &single_tm, NO_ALLOW, &r_tm_bad);
            try expectSingleFinding(&r_tm_bad, "OA-V1-TM", 1, 26, "f");
        }

        // OA-V1-TR confines mintReplayTicket to replay.zig & op_contract (refused in mlx.zig).
        const single_tr = [_]zc.Row{oa_tr.?};
        const tr_src = "pub fn f() void { _ = oc.mintReplayTicket(); }\n";
        {
            var st_tr = try zc.rules.RunState.init(a, &single_tr, NO_ALLOW);
            defer st_tr.deinit(a);
            var r_tr: zc.Report = .{};
            defer r_tr.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_tr, NO_ALLOW, &st_tr, &r_tr);
            try zc.rules.checkBytes(a, "src/replay.zig", tr_src, &single_tr, NO_ALLOW, &st_tr, &r_tr);
            try st_tr.finalize(a, &single_tr, NO_ALLOW, &r_tr);
            try std.testing.expectEqual(@as(usize, 0), r_tr.findings.items.len);
        }
        {
            var st_tr = try zc.rules.RunState.init(a, &single_tr, NO_ALLOW);
            defer st_tr.deinit(a);
            var r_tr_bad: zc.Report = .{};
            defer r_tr_bad.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_tr, NO_ALLOW, &st_tr, &r_tr_bad);
            try zc.rules.checkBytes(a, "src/replay.zig", "pub const ok = 1;\n", &single_tr, NO_ALLOW, &st_tr, &r_tr_bad);
            try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", tr_src, &single_tr, NO_ALLOW, &st_tr, &r_tr_bad);
            try st_tr.finalize(a, &single_tr, NO_ALLOW, &r_tr_bad);
            try expectSingleFinding(&r_tr_bad, "OA-V1-TR", 1, 26, "f");
        }
    }

    // 3. Live OA-V1-OLD row confines unticketed Encoder dispatch methods to encoder.zig + mlx.zig
    //    and refuses unauthorized callers in op files; live OA-V1-Z2 confines backend dispatch symbols
    //    below Encoder to src/encoder.zig + src/backend/*.zig.
    {
        var oa_old: ?zc.Row = null;
        var oa_z2: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "OA-V1-OLD")) oa_old = row;
            if (std.mem.eql(u8, row.id, "OA-V1-Z2")) oa_z2 = row;
        }
        var row_old = oa_old.?;
        row_old.allow = &.{};
        const single_old = [_]zc.Row{row_old};
        const bad_old_cases = [_]struct { src: []const u8, col: u32 }{
            .{ .src = "pub fn bad(enc: anytype, p: anytype) void { enc.setPipeline(p); }\n", .col = 49 },
            .{ .src = "pub fn bad(enc: anytype) !void { try enc.dispatchThreadgroups(.{1,1,1}, .{1,1,1}); }\n", .col = 42 },
            .{ .src = "pub fn bad(enc: anytype) !void { try enc.dispatchThreads(.{1,1,1}, .{1,1,1}); }\n", .col = 42 },
        };
        for (bad_old_cases) |c| {
            var st_o = try zc.rules.RunState.init(a, &single_old, NO_ALLOW);
            defer st_o.deinit(a);
            var r_o: zc.Report = .{};
            defer r_o.deinit(a);
            try zc.rules.checkBytes(a, "src/encoder.zig", "pub const ok = 1;\n", &single_old, NO_ALLOW, &st_o, &r_o);
            try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", "pub const ok = 1;\n", &single_old, NO_ALLOW, &st_o, &r_o);
            try zc.rules.checkBytes(a, "src/ops.zig", c.src, &single_old, NO_ALLOW, &st_o, &r_o);
            try st_o.finalize(a, &single_old, NO_ALLOW, &r_o);
            try expectSingleFinding(&r_o, "OA-V1-OLD", 1, c.col, "bad");
        }

        var row_z2 = oa_z2.?;
        row_z2.allow = &.{};
        const single_z2 = [_]zc.Row{row_z2};
        const z2_owners = [_][]const u8{
            "src/encoder.zig",
            "src/backend/backend.zig",
            "src/backend/metal.zig",
            "src/backend/cuda.zig",
            "src/backend/hip.zig",
            "src/backend/rdna4_hsa.zig",
            "src/backend/registry.zig",
        };
        const bad_z2_cases = [_]struct { src: []const u8, col: u32 }{
            .{ .src = "pub fn bad(vt: anytype, r: anytype, p: anytype) void { vt.encSetKernel(r, p); }\n", .col = 59 },
            .{ .src = "pub fn bad(vt: anytype) void { _ = vt.encReplayBatch; }\n", .col = 39 },
            .{ .src = "pub fn bad(vt: anytype, r: anytype) void { vt.encLaunchBlocks(r, .{1,1,1}, .{1,1,1}); }\n", .col = 47 },
            .{ .src = "pub fn bad(vt: anytype, r: anytype) void { vt.encLaunchThreads(r, .{1,1,1}, .{1,1,1}); }\n", .col = 47 },
            .{ .src = "pub fn bad(c: anytype) void { _ = c.enc_set_kernel; }\n", .col = 37 },
            .{ .src = "pub fn bad(c: anytype) void { _ = c.enc_replay_batch; }\n", .col = 37 },
            .{ .src = "pub fn bad(c: anytype) void { c.qs_encoder_set_pso(null, null); }\n", .col = 33 },
            .{ .src = "pub fn bad(c: anytype) void { c.qs_encoder_dispatch_threadgroups(null, 1,1,1,1,1,1); }\n", .col = 33 },
            .{ .src = "pub fn bad(c: anytype) void { c.qs_encoder_dispatch_threads(null, 1,1,1,1,1,1); }\n", .col = 33 },
            .{ .src = "pub fn bad(c: anytype) void { _ = c.qs_encoder_replay_batch; }\n", .col = 37 },
        };
        for (bad_z2_cases) |c| {
            var st_z = try zc.rules.RunState.init(a, &single_z2, NO_ALLOW);
            defer st_z.deinit(a);
            var r_z: zc.Report = .{};
            defer r_z.deinit(a);
            for (z2_owners) |owner_p| {
                try zc.rules.checkBytes(a, owner_p, "pub const ok = 1;\n", &single_z2, NO_ALLOW, &st_z, &r_z);
            }
            try zc.rules.checkBytes(
                a,
                "src/replay.zig",
                "pub const ReplayGraph = struct { pub fn bakeReplayBatch() void {} pub fn replayWithMode() void {} };\n",
                &single_z2,
                NO_ALLOW,
                &st_z,
                &r_z,
            );
            try zc.rules.checkBytes(a, "src/ops.zig", c.src, &single_z2, NO_ALLOW, &st_z, &r_z);
            try st_z.finalize(a, &single_z2, NO_ALLOW, &r_z);
            try expectSingleFinding(&r_z, "OA-V1-Z2", 1, c.col, "bad");
        }
    }

    // 4. Live OA-V1-TU row confines mintUnmigratedOpTicket to its per-decl allowlist,
    //    enforces exact mint count, and reports ZC-STALE when an allowed decl stops minting.
    {
        var oa_tu: ?zc.Row = null;
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, "OA-V1-TU")) {
                oa_tu = row;
                break;
            }
        }
        try std.testing.expect(oa_tu != null);
        try std.testing.expectEqual(@as(usize, 1), oa_tu.?.owners.len);
        try std.testing.expectEqualStrings("src/op_contract/root.zig", oa_tu.?.owners[0].path);
        try std.testing.expect(!oa_tu.?.include_tests);

        const tu_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/ops.zig", .decl = "rmsNorm" },
            .name = "mintUnmigratedOpTicket",
            .count = 1,
            .reason = "test allow",
            .remover = "op-args PR 5",
        }};
        var row_tu = oa_tu.?;
        row_tu.allow = &tu_allow;
        const single_tu = [_]zc.Row{row_tu};

        // 4a. Allowed decl minting once passes cleanly.
        {
            const ok_src = "pub fn rmsNorm() void { _ = oc.mintUnmigratedOpTicket(); }\n";
            var st = try zc.rules.RunState.init(a, &single_tu, NO_ALLOW);
            defer st.deinit(a);
            var r: zc.Report = .{};
            defer r.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_tu, NO_ALLOW, &st, &r);
            try zc.rules.checkBytes(a, "src/ops.zig", ok_src, &single_tu, NO_ALLOW, &st, &r);
            try st.finalize(a, &single_tu, NO_ALLOW, &r);
            try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
        }

        // 4b. Mint in a decl NOT on the allowlist gives an OA-V1-TU finding.
        {
            const unlisted_src =
                \\pub fn rmsNorm() void { _ = oc.mintUnmigratedOpTicket(); }
                \\pub fn unlistedOp() void { _ = oc.mintUnmigratedOpTicket(); }
                \\
            ;
            var st = try zc.rules.RunState.init(a, &single_tu, NO_ALLOW);
            defer st.deinit(a);
            var r: zc.Report = .{};
            defer r.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_tu, NO_ALLOW, &st, &r);
            try zc.rules.checkBytes(a, "src/ops.zig", unlisted_src, &single_tu, NO_ALLOW, &st, &r);
            try st.finalize(a, &single_tu, NO_ALLOW, &r);
            try expectSingleFinding(&r, "OA-V1-TU", 2, 35, "unlistedOp");
        }

        // 4c. Mint in an allowed decl used twice with count = 1 gives an OA-V1-TU finding.
        {
            const twice_src =
                \\pub fn rmsNorm() void {
                \\    _ = oc.mintUnmigratedOpTicket();
                \\    _ = oc.mintUnmigratedOpTicket();
                \\}
                \\
            ;
            var st = try zc.rules.RunState.init(a, &single_tu, NO_ALLOW);
            defer st.deinit(a);
            var r: zc.Report = .{};
            defer r.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_tu, NO_ALLOW, &st, &r);
            try zc.rules.checkBytes(a, "src/ops.zig", twice_src, &single_tu, NO_ALLOW, &st, &r);
            try st.finalize(a, &single_tu, NO_ALLOW, &r);
            try expectSingleFinding(&r, "OA-V1-TU", 3, 12, "rmsNorm");
        }

        // 4d. Allow entry whose decl no longer mints gives ZC-STALE.
        {
            const stale_src = "pub fn rmsNorm() void {}\n";
            var st = try zc.rules.RunState.init(a, &single_tu, NO_ALLOW);
            defer st.deinit(a);
            var r: zc.Report = .{};
            defer r.deinit(a);
            try zc.rules.checkBytes(a, "src/op_contract/root.zig", "pub const ok = 1;\n", &single_tu, NO_ALLOW, &st, &r);
            try zc.rules.checkBytes(a, "src/ops.zig", stale_src, &single_tu, NO_ALLOW, &st, &r);
            try st.finalize(a, &single_tu, NO_ALLOW, &r);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("ZC-STALE", r.findings.items[0].row_id);
        }
    }
}

test "MP-1 and MP-2 enforce single-caller timeline acquire and timeline CB begin" {
    const a = std.testing.allocator;
    const mp1_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "MP-1")) break row;
    } else return error.MissingRow;
    const mp2_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "MP-2")) break row;
    } else return error.MissingRow;
    const mp1 = [_]zc.Row{mp1_row};
    const mp2 = [_]zc.Row{mp2_row};

    // 1. MP-1: allowed inside the 3 timeline owners; refused in `allocOutputBox` / `mlx_empty`.
    {
        const ok_src =
            \\fn encodeOpImpl() void { _ = pool.acquireForGpuTimeline(64); }
            \\fn encodeCustomOp() void { _ = pool.acquireForGpuAvoidingTimeline(64, &.{}, &.{}); }
            \\const NativeGraph = struct {
            \\    pub fn replayIntoOpenStream() void { _ = pool.acquireForGpuAvoidingTimeline(64, &.{}, &.{}); }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp1, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/pool.zig", "pub const ok = 1;\n", &mp1, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", ok_src, &mp1, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp1, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
    {
        const bad_src =
            \\fn encodeOpImpl() void {}
            \\fn encodeCustomOp() void {}
            \\const NativeGraph = struct { pub fn replayIntoOpenStream() void {} };
            \\fn allocOutputBox() void { _ = pool.acquireForGpuTimeline(64); }
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp1, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/pool.zig", "pub const ok = 1;\n", &mp1, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", bad_src, &mp1, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp1, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MP-1", 4, 37, "allocOutputBox");
    }

    // 2. MP-2: allowed inside `ActiveStream.openEagerLocked`; refused in `openExternalLocked` or direct `.is_timeline` write.
    const enc_stub =
        \\const CommandBuffer = struct {
        \\    pub fn beginTimelineWithHoldContext() void {}
        \\    fn beginWithHoldContextImpl() void {}
        \\};
        \\
    ;
    {
        const ok_src =
            \\const ActiveStream = struct {
            \\    fn openEagerLocked() void { _ = CommandBuffer.beginTimelineWithHoldContext(q, false, hc); }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp2, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", "pub const ok = 1;\n", &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/encoder.zig", enc_stub, &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", ok_src, &mp2, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp2, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
    {
        const bad_src =
            \\const ActiveStream = struct {
            \\    fn openEagerLocked() void {}
            \\    fn openExternalLocked() void { _ = CommandBuffer.beginTimelineWithHoldContext(q, false, hc); }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp2, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", "pub const ok = 1;\n", &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/encoder.zig", enc_stub, &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", bad_src, &mp2, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp2, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MP-2", 3, 54, "ActiveStream.openExternalLocked");
    }
    {
        const mlx_stub =
            \\const ActiveStream = struct { fn openEagerLocked() void {} };
            \\
        ;
        const bad_field_src =
            \\fn rogue() void { cb.holds.is_timeline = true; }
            \\
        ;
        var st = try zc.rules.RunState.init(a, &mp2, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", "pub const ok = 1;\n", &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/encoder.zig", enc_stub, &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", mlx_stub, &mp2, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/llm.zig", bad_field_src, &mp2, NO_ALLOW, &st, &r);
        try st.finalize(a, &mp2, NO_ALLOW, &r);
        try expectSingleFinding(&r, "MP-2", 1, 28, "rogue");
    }
}

test "OG-1..OG-4 enforce owner gate, residency ownership, commit path, and Hold single-RMW release" {
    const a = std.testing.allocator;
    const og1_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "OG-1")) break row;
    } else unreachable;
    const og1b_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "OG-1b")) break row;
    } else unreachable;
    const og2b_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "OG-2b")) break row;
    } else unreachable;
    const og4_row = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "OG-4")) break row;
    } else unreachable;

    // 1. OG-1 refuses `withOwner` outside `src/lifecycle/hold.zig`.
    {
        const rows = [_]zc.Row{og1_row};
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", "pub const ok = 1;\n", &rows, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/buffer.zig", "fn bad(hc: anytype) void { _ = hc.withOwner({}, f); }\n", &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "OG-1", 1, 35, "bad");
    }

    // 2. OG-1b refuses host callback / `g_mu` names inside `HoldContext.withOwner` / `evictResident`
    //    AND fails closed (`ZC-SCOPE`) if any listed decl is renamed/missing.
    {
        const rows = [_]zc.Row{og1b_row};
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const bad =
            \\pub const HoldContext = struct {
            \\    pub fn withOwner(self: *HoldContext) void { _ = self; }
            \\    pub fn addResident(self: *HoldContext) void { _ = self; }
            \\    pub fn commitResident(self: *HoldContext) void { _ = self; }
            \\    pub fn evictResident(self: *HoldContext) void { _ = self; dtor(); }
            \\};
            \\
        ;
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", bad, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "OG-1b", 5, 63, "HoldContext.evictResident");
    }
    {
        const rows = [_]zc.Row{og1b_row};
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const renamed =
            \\pub const HoldContext = struct {
            \\    pub fn withOwner(self: *HoldContext) void { _ = self; }
            \\    pub fn addResident(self: *HoldContext) void { _ = self; }
            \\    pub fn commitResident(self: *HoldContext) void { _ = self; }
            \\    pub fn evictResidentRenamed(self: *HoldContext) void { _ = self; dtor(); }
            \\};
            \\
        ;
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", renamed, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, "HoldContext.evictResident");
    }

    // 3. OG-2b refuses `*Runtime` inside late-path structs (`Storage`, `GraphResources`, etc.)
    //    AND fails closed (`ZC-SCOPE`) if any listed struct is renamed/missing.
    {
        const rows = [_]zc.Row{og2b_row};
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const bad_mlx =
            \\const Storage = union(enum) { empty: void };
            \\const ArrayBox = struct { x: u32 };
            \\const GraphResources = struct {
            \\    rt: *Runtime,
            \\};
            \\
        ;
        const ok_buf =
            \\const GpuHold = struct { x: u32 };
            \\const MappedBacking = struct { x: u32 };
            \\
        ;
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", bad_mlx, &rows, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/buffer.zig", ok_buf, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "OG-2b", 4, 10, "GraphResources");
    }
    {
        const rows = [_]zc.Row{og2b_row};
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        const renamed_mlx =
            \\const Storage = union(enum) { empty: void };
            \\const ArrayBox = struct { x: u32 };
            \\const GraphResourcesRenamed = struct { rt: *Runtime };
            \\
        ;
        const ok_buf =
            \\const GpuHold = struct { x: u32 };
            \\const MappedBacking = struct { x: u32 };
            \\
        ;
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", renamed_mlx, &rows, NO_ALLOW, &st, &r);
        try zc.rules.checkBytes(a, "src/buffer.zig", ok_buf, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, "GraphResources");
    }

    // 4. OG-4 passes clean single-RMW releases, catches post-RMW `self` access outside `prev_refs == 1`,
    //    AND fails closed (`ZC-SCOPE`) if any listed release function is renamed (e.g. `releaseGpuWithKind`).
    {
        const rows = [_]zc.Row{og4_row};
        const good =
            \\pub const Hold = struct {
            \\    pub fn release(self: *Hold) void {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) {
            \\            const hc = self.ctx;
            \\            self.drop_fn(self);
            \\            hc.unref();
            \\        }
            \\    }
            \\    fn releaseOpenWithKind(self: *Hold, is_timeline: bool) void {
            \\        _ = is_timeline;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseGpuWithKind(self: *Hold, is_timeline: bool) bool {
            \\        _ = is_timeline;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\        return true;
            \\    }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", good, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
    {
        const rows = [_]zc.Row{og4_row};
        const bad =
            \\pub const Hold = struct {
            \\    pub fn release(self: *Hold) void {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseOpenWithKind(self: *Hold, is_timeline: bool) void {
            \\        _ = is_timeline;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseGpuWithKind(self: *Hold, is_timeline: bool) bool {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        if (!is_timeline) _ = self.foreign_holds.fetchSub(1, .release);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\        return true;
            \\    }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", bad, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "OG-4", 15, 31, "Hold.releaseGpuWithKind");
    }
    {
        const rows = [_]zc.Row{og4_row};
        const renamed_bypass =
            \\pub const Hold = struct {
            \\    pub fn release(self: *Hold) void {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseOpenWithKind(self: *Hold, is_timeline: bool) void {
            \\        _ = is_timeline;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseGpuWithKindRenamed(self: *Hold, is_timeline: bool) bool {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        if (!is_timeline) _ = self.foreign_holds.fetchSub(1, .release);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\        return true;
            \\    }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", renamed_bypass, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try expectSingleFinding(&r, "ZC-SCOPE", 1, 1, "Hold.releaseGpuWithKind");
    }
    // 5. OG-4 tightened checks: pre-RMW `defer self...`, pre-RMW `const h = self`, and post-`drop_fn` `self`.
    {
        const rows = [_]zc.Row{og4_row};
        const bad_defer =
            \\pub const Hold = struct {
            \\    pub fn release(self: *Hold) void {
            \\        defer _ = self.state.load(.acquire);
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseOpenWithKind(self: *Hold) void {
            \\        const h = self;
            \\        _ = h;
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) self.drop_fn(self);
            \\    }
            \\    fn releaseGpuWithKind(self: *Hold) bool {
            \\        const prev = self.state.fetchSub(1, .acq_rel);
            \\        const prev_refs: u32 = @truncate(prev);
            \\        if (prev_refs == 1) {
            \\            self.drop_fn(self);
            \\            self.ctx.unref();
            \\        }
            \\        return true;
            \\    }
            \\};
            \\
        ;
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", bad_defer, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 3), r.findings.items.len);
        try std.testing.expectEqualStrings("OG-4", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("OG-4", r.findings.items[1].row_id);
        try std.testing.expectEqualStrings("OG-4", r.findings.items[2].row_id);
    }
}

test "QPK-1: untrusted-git subcommand allowlist enforces single commit reader, listing owner, and staging clone" {
    const a = std.testing.allocator;
    var qpk_row: ?zc.Row = null;
    for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "QPK-1")) qpk_row = row;
    }
    const qpk = qpk_row orelse return error.MissingQpkRow;
    const rows = [_]zc.Row{qpk};

    const runWithFetcher = struct {
        fn check(alloc: std.mem.Allocator, fetcher_src: []const u8, extra_path: ?[]const u8, extra_src: ?[]const u8, row_slice: []const zc.Row) !zc.Report {
            var st = try zc.rules.RunState.init(alloc, row_slice, NO_ALLOW);
            defer st.deinit(alloc);
            var rep: zc.Report = .{};
            errdefer rep.deinit(alloc);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/tools.zig", "pub const Tool = enum { git_untrusted_meta, git_untrusted_fetch };\n", row_slice, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/runtime.zig", "pub fn f(t: anytype) void { t.run(.git_untrusted_meta, .{ .git_args = &.{\"rev-parse\", \"HEAD\"} }); }\n", row_slice, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/fetcher.zig", fetcher_src, row_slice, NO_ALLOW, &st, &rep);
            if (extra_path) |ep| {
                try zc.rules.checkBytes(alloc, ep, extra_src.?, row_slice, NO_ALLOW, &st, &rep);
            }
            try st.finalize(alloc, row_slice, NO_ALLOW, &rep);
            return rep;
        }
    }.check;

    // 1. Clean baseline: verifyCheckout uses rev-parse, GitListingCache uses ls-remote,
    //    fetchCheckout clones into stage_dir, stageSelection uses dynamic checkout with --literal-pathspecs,
    //    main.zig uses .git_publish rev-parse (different tool row), runtime.zig excluded per D3.
    const clean_fetcher =
        \\pub const GitListingCache = struct {
        \\    pub fn fetchListing(t: anytype, url: []const u8) void {
        \\        t.run(.git_untrusted_meta, .{ .git_args = &.{ "ls-remote", "--", url } });
        \\    }
        \\};
        \\fn verifyCheckout(t: anytype) void {
        \\    t.run(.git_untrusted_meta, .{ .git_args = &.{ "rev-parse", "HEAD^{commit}" } });
        \\}
        \\fn fetchCheckout(t: anytype, url: []const u8, stage_dir: []const u8) void {
        \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--", url, stage_dir } });
        \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = &.{ "fetch", "--depth", "1", "origin" } });
        \\    t.runVoid(.git_untrusted_meta, .{ .git_args = &.{ "update-ref", "--no-deref", "HEAD", "FETCH_HEAD^{commit}" } });
        \\    t.runVoid(.git_untrusted_meta, .{ .git_args = &.{ "ls-tree", "-z", "--name-only", "HEAD" } });
        \\}
        \\fn stageSelection(t: anytype, alloc: anytype) !void {
        \\    var args: @TypeOf(alloc) = .empty;
        \\    defer args.deinit(alloc);
        \\    try args.appendSlice(alloc, &.{ "--literal-pathspecs", "checkout", "HEAD", "--" });
        \\    try args.append(alloc, "a.txt");
        \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = args.items });
        \\}
        \\
    ;
    const clean_main =
        \\fn runPublishGit(t: anytype) void {
        \\    t.run(.git_publish, .{ .git_args = &.{ "rev-parse", "HEAD" } });
        \\}
        \\
    ;
    {
        var r = try runWithFetcher(a, clean_fetcher, "packages/quickpack/src/main.zig", clean_main, &rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Mutant: route reads commit with its own rev-parse outside verifyCheckout -> QPK-1.
    {
        const bad = clean_fetcher ++
            \\fn rogueRoute(t: anytype) void {
            \\    t.run(.git_untrusted_meta, .{ .git_args = &.{ "rev-parse", "FETCH_HEAD^{commit}" } });
            \\}
            \\
        ;
        var r = try runWithFetcher(a, bad, null, null, &rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("rogueRoute", r.findings.items[0].decl);
    }

    // 3. Mutant: route reads commit with `log --format=%H` or `show-ref` -> QPK-1.
    for ([_][]const u8{
        "fn rogueLog(t: anytype) void { t.run(.git_untrusted_meta, .{ .git_args = &.{ \"log\", \"--format=%H\" } }); }\n",
        "fn rogueShowRef(t: anytype) void { t.run(.git_untrusted_meta, .{ .git_args = &.{ \"show-ref\", \"HEAD\" } }); }\n",
    }) |snippet| {
        const bad = try std.fmt.allocPrint(a, "{s}{s}", .{ clean_fetcher, snippet });
        defer a.free(bad);
        var r = try runWithFetcher(a, bad, null, null, &rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 4. Mutant: ls-remote outside GitListingCache -> QPK-1.
    {
        const bad = clean_fetcher ++
            \\fn rogueList(t: anytype, url: []const u8) void {
            \\    t.run(.git_untrusted_meta, .{ .git_args = &.{ "ls-remote", "--", url } });
            \\}
            \\
        ;
        var r = try runWithFetcher(a, bad, null, null, &rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 5. Mutant: full route clones into install_rel instead of stage_dir -> QPK-1.
    {
        const bad_clone_dst =
            \\pub const GitListingCache = struct {};
            \\fn verifyCheckout() void {}
            \\fn fetchCheckout(t: anytype, url: []const u8, install_rel: []const u8) void {
            \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = &.{ "clone", "--depth", "1", "--", url, install_rel } });
            \\}
            \\
        ;
        var r = try runWithFetcher(a, bad_clone_dst, null, null, &rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 6. Mutant: clone outside fetchCheckout -> QPK-1.
    {
        const bad = clean_fetcher ++
            \\fn rogueClone(t: anytype, url: []const u8, stage_dir: []const u8) void {
            \\    t.runVoid(.git_untrusted_fetch, .{ .git_args = &.{ "clone", "--", url, stage_dir } });
            \\}
            \\
        ;
        var r = try runWithFetcher(a, bad, null, null, &rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 7. Fail-closed: aliased tool row, non-enum-literal spellings (field access, @field), or computed subcommand -> QPK-1.
    for ([_][]const u8{
        "fn aliasRow() void { const r = .git_untrusted_meta; _ = r; }\n",
        "fn dynSub(t: anytype, sub: []const u8) void { t.run(.git_untrusted_meta, .{ .git_args = &.{ sub, \"HEAD\" } }); }\n",
        "fn fieldAccessRow(t: anytype) void { t.run(t.Purpose.git_untrusted_meta, .{ .git_args = &.{ \"rev-parse\", \"HEAD\" } }); }\n",
        "fn fieldAccessEscaped(t: anytype) void { t.run(t.Purpose.@\"git_untrusted_fetch\", .{ .git_args = &.{ \"fetch\", \"origin\" } }); }\n",
        "fn atFieldRow(t: anytype) void { t.run(@field(t.Purpose, \"git_untrusted_meta\"), .{ .git_args = &.{ \"rev-parse\", \"HEAD\" } }); }\n",
        "fn atFieldFetchRow(t: anytype) void { t.runVoid(@field(t.Purpose, \"git_untrusted_fetch\"), .{ .git_args = &.{ \"fetch\", \"origin\" } }); }\n",
    }) |snippet| {
        const bad = try std.fmt.allocPrint(a, "{s}{s}", .{ clean_fetcher, snippet });
        defer a.free(bad);
        var r = try runWithFetcher(a, bad, null, null, &rows);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QPK-1", r.findings.items[0].row_id);
    }

    // 8. Missing owner declaration (e.g. verifyCheckout renamed) -> ZC-SCOPE.
    {
        const missing_owner =
            \\pub const GitListingCache = struct {};
            \\fn fetchCheckout() void {}
            \\
        ;
        var r = try runWithFetcher(a, missing_owner, null, null, &rows);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-SCOPE"));
    }
}

test "live row QD-PROBE-1 (#826 R9): only quickdevice probes (replaces QPK-2 and QPK-3)" {
    const a = std.testing.allocator;

    var qd_probe_1: ?zc.Row = null;
    for (zc.table.rows) |row| {
        try std.testing.expect(!std.mem.eql(u8, row.id, "QPK-2"));
        try std.testing.expect(!std.mem.eql(u8, row.id, "QPK-3"));
        if (std.mem.eql(u8, row.id, "QD-PROBE-1")) qd_probe_1 = row;
    }
    try std.testing.expect(qd_probe_1 != null);

    // Strip live allow list for isolated negative tests; keep full row for runner allow test.
    var row_no_allow = qd_probe_1.?;
    row_no_allow.allow = &.{};

    const Helper = struct {
        fn runOne(alloc: std.mem.Allocator, row: zc.Row, path: []const u8, src: []const u8) !zc.Report {
            const single = [_]zc.Row{row};
            var st = try zc.rules.RunState.init(alloc, &single, NO_ALLOW);
            defer st.deinit(alloc);
            var r: zc.Report = .{};
            errdefer r.deinit(alloc);
            for (row.owners) |o| {
                if (!std.mem.eql(u8, o.path, path)) {
                    try zc.rules.checkBytes(alloc, o.path, "pub fn _owner() void {}\n", &single, NO_ALLOW, &st, &r);
                }
            }
            try zc.rules.checkBytes(alloc, path, src, &single, NO_ALLOW, &st, &r);
            try st.finalize(alloc, &single, NO_ALLOW, &r);
            return r;
        }
    };

    // 1. Non-owners anywhere in src/ or packages/ are caught for every probing symbol.
    {
        const bad_qpk = "pub fn detect() !void { _ = try quickdevice.probeHost(a, .{}); }\n";
        var r_qpk = try Helper.runOne(a, row_no_allow, "packages/quickpack/src/recipe.zig", bad_qpk);
        defer r_qpk.deinit(a);
        try expectSingleFinding(&r_qpk, "QD-PROBE-1", 1, 45, "detect");

        const bad_rt = "pub fn detect() !void { _ = try quickdevice.probeHostDevices(a, .{}); }\n";
        var r_rt = try Helper.runOne(a, row_no_allow, "src/backend/backend.zig", bad_rt);
        defer r_rt.deinit(a);
        try expectSingleFinding(&r_rt, "QD-PROBE-1", 1, 45, "detect");

        const bad_obs = "pub fn detect() void { _ = qd_observe.observeAll(&buf); }\n";
        var r_obs = try Helper.runOne(a, row_no_allow, "packages/quickserve/src/main.zig", bad_obs);
        defer r_obs.deinit(a);
        try expectSingleFinding(&r_obs, "QD-PROBE-1", 1, 39, "detect");

        const bad_c = "pub fn detect() void { _ = qd_observe_all(null, 0, null); }\n";
        var r_c = try Helper.runOne(a, row_no_allow, "src/backend/metal.zig", bad_c);
        defer r_c.deinit(a);
        try expectSingleFinding(&r_c, "QD-PROBE-1", 1, 28, "detect");

        const bad_cabi = "pub fn detect() void { _ = quickdevice.c_abi.qs_device_probe(0); }\n";
        var r_cabi = try Helper.runOne(a, row_no_allow, "src/backend/backend.zig", bad_cabi);
        defer r_cabi.deinit(a);
        try expectSingleFinding(&r_cabi, "QD-PROBE-1", 1, 46, "detect");

        // Comments and string literals mentioning probeHost are ignored.
        const clean =
            \\// quickdevice.probeHost is mentioned in a comment only
            \\pub const msg = "quickdevice.probeHost did not observe NAX";
            \\pub fn ok() void {}
            \\
        ;
        var r_clean = try Helper.runOne(a, row_no_allow, "packages/quickpack/src/runner.zig", clean);
        defer r_clean.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);
    }

    // 2. Owners inside packages/quickdevice/src/ pass cleanly.
    {
        const owner_src =
            \\pub fn f(a: anytype) !void {
            \\    _ = try probeHost(a, .{});
            \\    _ = try probeHostDevices(a, .{});
            \\    _ = try observeHostNax(a);
            \\}
            \\
        ;
        var r_owner = try Helper.runOne(a, row_no_allow, "packages/quickdevice/src/probe.zig", owner_src);
        defer r_owner.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_owner.findings.items.len);
    }

    // 3. QD-PROBE-1 forbids observeHostNax anywhere outside quickdevice (including runner.zig, #823).
    {
        try std.testing.expectEqual(@as(usize, 0), qd_probe_1.?.allow.len);
        const bad_runner = "pub fn bad(a: anytype) !bool { return quickdevice.observeHostNax(a); }\n";
        var r_bad = try Helper.runOne(a, qd_probe_1.?, "packages/quickpack/src/runner.zig", bad_runner);
        defer r_bad.deinit(a);
        try expectSingleFinding(&r_bad, "QD-PROBE-1", 1, 51, "bad");
    }
}

// ── Test 16: `resolved_graph` multi-seed relative-`@import` alias-root closure (MG-1) ──

test "MG-1: resolved_graph multi-seed alias closure catches leaf alias_root3, direct/transitive/test-block aliases, and fails closed" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "src");
    try tmp.dir.createDirPath(io, "packages/groups/llm");
    try tmp.dir.createDirPath(io, "packages/quickdraft/src");

    try tmp.dir.writeFile(io, .{ .sub_path = "src/root.zig", .data = "pub const types = @import(\"types.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/types.zig", .data = "pub const DType = u8;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/groups/llm/root.zig", .data = "pub const llm_id = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quickdraft/src/root.zig", .data = "pub const qd = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/rms_reference.zig", .data = "pub const ref = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/gpu_tests.zig", .data = "const r = @import(\"rms_reference.zig\");\n" });
    // Alias roots to catch:
    try tmp.dir.writeFile(io, .{ .sub_path = "src/alias_root3.zig", .data = "const llm = @import(\"../packages/groups/llm/root.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/alias_direct.zig", .data = "const t = @import(\"types.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/mid.zig", .data = "pub const t = @import(\"types.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/alias_trans.zig", .data = "const m = @import(\"mid.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "src/alias_test_only.zig", .data = "test \"sneaky\" { _ = @import(\"types.zig\"); }\n" });

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const p_root = try std.fs.path.join(a, &.{ root_abs, "src/root.zig" });
    defer a.free(p_root);
    const p_types = try std.fs.path.join(a, &.{ root_abs, "src/types.zig" });
    defer a.free(p_types);
    const p_llm = try std.fs.path.join(a, &.{ root_abs, "packages/groups/llm/root.zig" });
    defer a.free(p_llm);
    const p_qd = try std.fs.path.join(a, &.{ root_abs, "packages/quickdraft/src/root.zig" });
    defer a.free(p_qd);
    const p_gpu = try std.fs.path.join(a, &.{ root_abs, "src/gpu_tests.zig" });
    defer a.free(p_gpu);
    const p_alias3 = try std.fs.path.join(a, &.{ root_abs, "src/alias_root3.zig" });
    defer a.free(p_alias3);
    const p_direct = try std.fs.path.join(a, &.{ root_abs, "src/alias_direct.zig" });
    defer a.free(p_direct);
    const p_trans = try std.fs.path.join(a, &.{ root_abs, "src/alias_trans.zig" });
    defer a.free(p_trans);
    const p_test_only = try std.fs.path.join(a, &.{ root_abs, "src/alias_test_only.zig" });
    defer a.free(p_test_only);

    // 1. Clean graph passes with 0 findings.
    {
        const m = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}\nCORE_ROOT\t{s}\nNON_CORE_ROOT\t{s}\nNON_CORE_ROOT\t{s}\n",
            .{ p_root, p_llm, p_qd, p_gpu },
        );
        defer a.free(m);
        var r = try zc.resolved_graph.checkManifestBytes(a, io, "clean.tsv", m);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. alias_root3 (`@import("../packages/groups/llm/root.zig")`) fails MG-1.
    {
        const m = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}\nCORE_ROOT\t{s}\nNON_CORE_ROOT\t{s}\n",
            .{ p_root, p_llm, p_alias3 },
        );
        defer a.free(m);
        var r = try zc.resolved_graph.checkManifestBytes(a, io, "alias3.tsv", m);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("MG-1", r.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "packages/groups/llm/root.zig") != null);
    }

    // 3. Direct, transitive, test-block, and core-internal roots all fail MG-1.
    {
        const m = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}\nNON_CORE_ROOT\t{s}\nNON_CORE_ROOT\t{s}\nNON_CORE_ROOT\t{s}\nNON_CORE_ROOT\t{s}\n",
            .{ p_root, p_direct, p_trans, p_test_only, p_types },
        );
        defer a.free(m);
        var r = try zc.resolved_graph.checkManifestBytes(a, io, "aliases.tsv", m);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 4), r.findings.items.len);
        for (r.findings.items) |f| {
            try std.testing.expectEqualStrings("MG-1", f.row_id);
        }
    }

    // 4. Fail closed: empty CORE_ROOT -> ZC-SCOPE; missing file -> ZC-READ; malformed line -> ZC-PARSE.
    {
        var r_empty = try zc.resolved_graph.checkManifestBytes(a, io, "empty.tsv", "");
        defer r_empty.deinit(a);
        try std.testing.expect(hasFindingId(&r_empty, "ZC-SCOPE"));

        const m_missing = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}/src/nonexistent.zig\n", .{root_abs});
        defer a.free(m_missing);
        var r_missing = try zc.resolved_graph.checkManifestBytes(a, io, "missing.tsv", m_missing);
        defer r_missing.deinit(a);
        try std.testing.expect(hasFindingId(&r_missing, "ZC-READ"));

        var r_bad = try zc.resolved_graph.checkManifestBytes(a, io, "bad.tsv", "BOGUS_LINE\n");
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ZC-PARSE"));
    }

    // 5. #754 (P): unparsable `.zig` file listed in manifest fails closed with ZC-PARSE
    //    (both as CORE_ROOT and as NON_CORE_ROOT).
    {
        try tmp.dir.writeFile(io, .{ .sub_path = "src/broken_syntax.zig", .data = "pub const x = ;;;\n" });
        const m_core_broken = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}/src/broken_syntax.zig\n", .{root_abs});
        defer a.free(m_core_broken);
        var r_cb = try zc.resolved_graph.checkManifestBytes(a, io, "core_broken.tsv", m_core_broken);
        defer r_cb.deinit(a);
        try std.testing.expect(hasFindingId(&r_cb, "ZC-PARSE"));

        const m_noncore_broken = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/src/root.zig\nNON_CORE_ROOT\t{s}/src/broken_syntax.zig\n",
            .{ root_abs, root_abs },
        );
        defer a.free(m_noncore_broken);
        var r_ncb = try zc.resolved_graph.checkManifestBytes(a, io, "noncore_broken.tsv", m_noncore_broken);
        defer r_ncb.deinit(a);
        try std.testing.expect(hasFindingId(&r_ncb, "ZC-PARSE"));
    }

    // 6. #754 (Q): relative `@import` through a symlink targeting a core file is canonicalized and caught (MG-1).
    {
        try tmp.dir.createDirPath(io, "consumer");
        const target_types = try std.fmt.allocPrint(a, "{s}/src/types.zig", .{root_abs});
        defer a.free(target_types);
        try tmp.dir.symLink(io, target_types, "consumer/sym_to_types.zig", .{});
        try tmp.dir.writeFile(io, .{
            .sub_path = "consumer/via_sym.zig",
            .data = "pub const T = @import(\"sym_to_types.zig\");\n",
        });
        const m_sym = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/src/root.zig\nNON_CORE_ROOT\t{s}/consumer/via_sym.zig\n",
            .{ root_abs, root_abs },
        );
        defer a.free(m_sym);
        var r_sym = try zc.resolved_graph.checkManifestBytes(a, io, "sym.tsv", m_sym);
        defer r_sym.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r_sym.findings.items.len);
        try std.testing.expectEqualStrings("MG-1", r_sym.findings.items[0].row_id);
    }

    // 7. #754 (N/O): core closure stays non-test only (a `test {}`-only `@import` inside a core file
    //    does NOT pull that helper into `core_closure`, while a `test {}` `@import` in a non-core root
    //    still flags when it reaches `core_closure`).
    {
        try tmp.dir.writeFile(io, .{ .sub_path = "src/core_test_only_helper.zig", .data = "pub const h: u32 = 7;\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "src/root_with_test.zig",
            .data = "pub const types = @import(\"types.zig\");\ntest \"core test\" { _ = @import(\"core_test_only_helper.zig\"); }\n",
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "consumer/uses_test_helper.zig",
            .data = "pub const h = @import(\"../src/core_test_only_helper.zig\");\n",
        });
        const m_nontest = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/src/root_with_test.zig\nNON_CORE_ROOT\t{s}/consumer/uses_test_helper.zig\n",
            .{ root_abs, root_abs },
        );
        defer a.free(m_nontest);
        var r_nt = try zc.resolved_graph.checkManifestBytes(a, io, "nontest.tsv", m_nontest);
        defer r_nt.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_nt.findings.items.len);

        // O: non-core candidate root importing a core file only inside `test {}` IS caught (uses `edges.all`).
        try tmp.dir.writeFile(io, .{
            .sub_path = "consumer/noncore_test_leaks_core.zig",
            .data = "pub const x: u32 = 1;\ntest \"leak\" { _ = @import(\"../src/types.zig\"); }\n",
        });
        const m_nc_test = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/src/root_with_test.zig\nNON_CORE_ROOT\t{s}/consumer/noncore_test_leaks_core.zig\n",
            .{ root_abs, root_abs },
        );
        defer a.free(m_nc_test);
        var r_nct = try zc.resolved_graph.checkManifestBytes(a, io, "nc_test.tsv", m_nc_test);
        defer r_nct.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r_nct.findings.items.len);
        try std.testing.expectEqualStrings("MG-1", r_nct.findings.items[0].row_id);
    }

    // 8. #884: unreadable or missing non-seed file imported by either a CORE_ROOT or a
    //    NON_CORE_ROOT must fail closed with ZC-READ (never skipped silently).
    {
        // 8a. Core seed imports a non-seed directory (IsDir) and a missing file (FileNotFound).
        try tmp.dir.createDirPath(io, "src/unreadable_core_sub.zig");
        try tmp.dir.writeFile(io, .{
            .sub_path = "src/core_imports_dir.zig",
            .data = "pub const sub = @import(\"unreadable_core_sub.zig\");\n",
        });
        const m_core_dir = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}/src/core_imports_dir.zig\n", .{root_abs});
        defer a.free(m_core_dir);
        var r_cdir = try zc.resolved_graph.checkManifestBytes(a, io, "core_dir.tsv", m_core_dir);
        defer r_cdir.deinit(a);
        try std.testing.expect(hasFindingId(&r_cdir, "ZC-READ"));

        try tmp.dir.writeFile(io, .{
            .sub_path = "src/core_imports_missing.zig",
            .data = "pub const sub = @import(\"no_such_core_sub.zig\");\n",
        });
        const m_core_miss = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}/src/core_imports_missing.zig\n", .{root_abs});
        defer a.free(m_core_miss);
        var r_cmiss = try zc.resolved_graph.checkManifestBytes(a, io, "core_miss.tsv", m_core_miss);
        defer r_cmiss.deinit(a);
        try std.testing.expect(hasFindingId(&r_cmiss, "ZC-READ"));

        // 8b. Non-core seed imports a non-seed directory (IsDir) and a missing file (FileNotFound).
        try tmp.dir.createDirPath(io, "consumer/unreadable_nc_sub.zig");
        try tmp.dir.writeFile(io, .{
            .sub_path = "consumer/nc_imports_dir.zig",
            .data = "pub const sub = @import(\"unreadable_nc_sub.zig\");\n",
        });
        const m_nc_dir = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/src/root.zig\nNON_CORE_ROOT\t{s}/consumer/nc_imports_dir.zig\n",
            .{ root_abs, root_abs },
        );
        defer a.free(m_nc_dir);
        var r_ncdir = try zc.resolved_graph.checkManifestBytes(a, io, "nc_dir.tsv", m_nc_dir);
        defer r_ncdir.deinit(a);
        try std.testing.expect(hasFindingId(&r_ncdir, "ZC-READ"));

        try tmp.dir.writeFile(io, .{
            .sub_path = "consumer/nc_imports_missing.zig",
            .data = "pub const sub = @import(\"no_such_nc_sub.zig\");\n",
        });
        const m_nc_miss = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/src/root.zig\nNON_CORE_ROOT\t{s}/consumer/nc_imports_missing.zig\n",
            .{ root_abs, root_abs },
        );
        defer a.free(m_nc_miss);
        var r_ncmiss = try zc.resolved_graph.checkManifestBytes(a, io, "nc_miss.tsv", m_nc_miss);
        defer r_ncmiss.deinit(a);
        try std.testing.expect(hasFindingId(&r_ncmiss, "ZC-READ"));
    }
}

// ── Test 16: PG-V3 (#531) T7 — PLG-DLOPEN & PLG-METAL-C negative fixtures ─────

test "PG-V3 T7 (#531/#776): PLG-DLOPEN and PLG-METAL-C refuse non-owner loader and Metal C symbols" {
    const a = std.testing.allocator;

    var plg_dlopen: ?zc.Row = null;
    var plg_metal_c: ?zc.Row = null;
    for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "PLG-DLOPEN")) plg_dlopen = row;
        if (std.mem.eql(u8, row.id, "PLG-METAL-C")) plg_metal_c = row;
    }
    const dl_row = plg_dlopen orelse return error.MissingPlgDlopenRow;
    const mc_row = plg_metal_c orelse return error.MissingPlgMetalCRow;

    // Pin exact scope and owners so widening either is caught red-first.
    try std.testing.expectEqual(@as(usize, 1), dl_row.scope.len);
    try std.testing.expectEqualStrings("", dl_row.scope[0]);
    try std.testing.expectEqual(@as(usize, 2), dl_row.owners.len);
    try std.testing.expectEqualStrings("src/plugin_boundary.zig", dl_row.owners[0].path);
    try std.testing.expectEqualStrings("src/backend/cuda_api.zig", dl_row.owners[1].path);

    try std.testing.expectEqual(@as(usize, 3), mc_row.scope.len);
    try std.testing.expectEqualStrings("src/", mc_row.scope[0]);
    try std.testing.expectEqualStrings("packages/", mc_row.scope[1]);
    try std.testing.expectEqualStrings("scripts/", mc_row.scope[2]);
    try std.testing.expectEqual(@as(usize, 2), mc_row.owners.len);
    try std.testing.expectEqualStrings("src/backend/backend.zig", mc_row.owners[0].path);
    try std.testing.expectEqualStrings("src/backend/metal.zig", mc_row.owners[1].path);

    // 1. PLG-DLOPEN: table-driven red case for EVERY rule.names entry (assert exact 1:1 count).
    {
        var row_no_allow = dl_row;
        row_no_allow.allow = &.{};
        const single = [_]zc.Row{row_no_allow};

        const bad_dlopen = "const std = @import(\"std\");\npub fn load() ?*anyopaque { return std.c.dlopen(null, .{}); }\n";
        var st1 = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st1.deinit(a);
        var r1: zc.Report = .{};
        defer r1.deinit(a);
        try zc.rules.checkBytes(a, "src/plugin_boundary.zig", bad_dlopen, &single, NO_ALLOW, &st1, &r1);
        try zc.rules.checkBytes(a, "src/backend/cuda_api.zig", bad_dlopen, &single, NO_ALLOW, &st1, &r1);
        try zc.rules.checkBytes(a, "src/device.zig", bad_dlopen, &single, NO_ALLOW, &st1, &r1);
        try st1.finalize(a, &single, NO_ALLOW, &r1);
        try expectSingleFinding(&r1, "PLG-DLOPEN", 2, 42, "load");

        const bad_cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "src/device.zig", .src = bad_dlopen },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn dlmopen(c_long, [*:0]const u8, c_int) ?*anyopaque;\npub fn f() ?*anyopaque { return dlmopen(0, \"x\", 0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn dlopen_preflight([*:0]const u8) bool;\npub fn f() bool { return dlopen_preflight(\"x\"); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn dlopen_from([*:0]const u8, c_int, ?*anyopaque) ?*anyopaque;\npub fn f() ?*anyopaque { return dlopen_from(\"x\", 0, null); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn dlopen_audited([*:0]const u8, c_int) ?*anyopaque;\npub fn f() ?*anyopaque { return dlopen_audited(\"x\", 0); }\n" },
            .{ .path = "packages/quickpack/src/runner.zig", .src = "extern \"c\" fn dlsym(?*anyopaque, [*:0]const u8) ?*anyopaque;\npub fn f() ?*anyopaque { return dlsym(null, \"x\"); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn dlvsym(?*anyopaque, [*:0]const u8, [*:0]const u8) ?*anyopaque;\npub fn f() ?*anyopaque { return dlvsym(null, \"x\", \"v\"); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn dlclose(?*anyopaque) c_int;\npub fn f() c_int { return dlclose(null); }\n" },
            .{ .path = "src/backend/registry.zig", .src = "extern \"c\" fn dladdr(?*const anyopaque, *anyopaque) c_int;\npub fn f(p: *anyopaque) c_int { return dladdr(p, p); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn dlinfo(?*anyopaque, c_int, *anyopaque) c_int;\npub fn f(p: *anyopaque) c_int { return dlinfo(null, 2, p); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn dl_iterate_phdr(?*anyopaque, ?*anyopaque) c_int;\npub fn f() c_int { return dl_iterate_phdr(null, null); }\n" },
            .{ .path = "src/ext/plugin_registry.zig", .src = "extern \"c\" fn _dyld_get_image_header(u32) ?*const anyopaque;\npub fn f() ?*const anyopaque { return _dyld_get_image_header(0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn _dyld_image_count() u32;\npub fn f() u32 { return _dyld_image_count(); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn _dyld_get_image_name(u32) ?[*:0]const u8;\npub fn f() ?[*:0]const u8 { return _dyld_get_image_name(0); }\n" },
            .{ .path = "src/pool.zig", .src = "const std = @import(\"std\");\npub fn f() !std.DynLib { return std.DynLib.open(\"x\"); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn NSAddImage([*:0]const u8, u32) ?*anyopaque;\npub fn f() ?*anyopaque { return NSAddImage(\"x\", 0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn NSLinkModule(?*anyopaque, [*:0]const u8, u32) ?*anyopaque;\npub fn f() ?*anyopaque { return NSLinkModule(null, \"x\", 0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn NSLookupSymbolInImage(?*anyopaque, [*:0]const u8, u32) ?*anyopaque;\npub fn f() ?*anyopaque { return NSLookupSymbolInImage(null, \"x\", 0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn CFBundleLoadExecutable(?*anyopaque) bool;\npub fn f() bool { return CFBundleLoadExecutable(null); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn CFBundleGetFunctionPointerForName(?*anyopaque, ?*anyopaque) ?*anyopaque;\npub fn f() ?*anyopaque { return CFBundleGetFunctionPointerForName(null, null); }\n" },
        };
        try std.testing.expectEqual(dl_row.rule.names_only_in_owners.names.len, bad_cases.len);
        for (bad_cases) |bc| {
            var rep = try zc.checkSource(a, bc.path, bc.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "PLG-DLOPEN"));
        }

        // Owner file produces zero PLG-DLOPEN findings (both owners already verified together above).
        var r_ok = try zc.checkSource(a, "src/plugin_boundary.zig", bad_dlopen, &single, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "PLG-DLOPEN"));
    }

    // 2. PLG-METAL-C: table-driven red case for EVERY rule.names entry (suffix, 9 prefixes, and
    //    5 exact qs_device_* Metal C entry points; assert exact 1:1 count).
    {
        var row_no_allow = mc_row;
        row_no_allow.allow = &.{};
        const single = [_]zc.Row{row_no_allow};

        const bad_c = "const c = @import(\"qs_metal_c\");\npub fn f() usize { return @sizeOf(@TypeOf(c)); }\n";
        var st1 = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st1.deinit(a);
        var r1: zc.Report = .{};
        defer r1.deinit(a);
        try zc.rules.checkBytes(a, "src/backend/backend.zig", bad_c, &single, NO_ALLOW, &st1, &r1);
        try zc.rules.checkBytes(a, "src/backend/metal.zig", bad_c, &single, NO_ALLOW, &st1, &r1);
        try zc.rules.checkBytes(a, "src/pool.zig", bad_c, &single, NO_ALLOW, &st1, &r1);
        try st1.finalize(a, &single, NO_ALLOW, &r1);
        try expectSingleFinding(&r1, "PLG-METAL-C", 1, 19, "c");

        // Dropped owner (`plugin.zig`) and expanded scope (`scripts/`) both fail closed.
        var r_plug = try zc.checkSource(a, "packages/backends/quickmetal/src/plugin.zig", bad_c, &single, NO_ALLOW);
        defer r_plug.deinit(a);
        try std.testing.expect(hasFindingId(&r_plug, "PLG-METAL-C"));

        var r_script = try zc.checkSource(a, "scripts/probe.zig", bad_c, &single, NO_ALLOW);
        defer r_script.deinit(a);
        try std.testing.expect(hasFindingId(&r_script, "PLG-METAL-C"));

        const bad_metal_cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "src/root.zig", .src = "const m = @import(\"backend/metal.zig\");\npub fn f() void { _ = m; }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_metal_last_error() ?[*:0]const u8;\npub fn f() ?[*:0]const u8 { return qs_metal_last_error(); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_queue_create(?*anyopaque) ?*anyopaque;\npub fn f() ?*anyopaque { return qs_queue_create(null); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_buffer_alloc(?*anyopaque, usize) ?*anyopaque;\npub fn f() ?*anyopaque { return qs_buffer_alloc(null, 0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_library_precompiled_count() c_int;\npub fn f() c_int { return qs_library_precompiled_count(); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_precompiled_lang_ver_matches(u32, u32) c_int;\npub fn f() c_int { return qs_precompiled_lang_ver_matches(0, 0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_pipeline_release(?*anyopaque) void;\npub fn f() void { qs_pipeline_release(null); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_shared_event_create(?*anyopaque) ?*anyopaque;\npub fn f() ?*anyopaque { return qs_shared_event_create(null); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_cmdbuf_begin(?*anyopaque, c_int) ?*anyopaque;\npub fn f() ?*anyopaque { return qs_cmdbuf_begin(null, 0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_encoder_end(?*anyopaque) void;\npub fn f() void { qs_encoder_end(null); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_device_default() ?*anyopaque;\npub fn f() ?*anyopaque { return qs_device_default(); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_device_release(?*anyopaque) void;\npub fn f() void { qs_device_release(null); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_device_info(?*anyopaque, ?*anyopaque) c_int;\npub fn f() c_int { return qs_device_info(null, null); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_device_arch_name(?*anyopaque, [*]u8, usize) c_int;\npub fn f() c_int { return qs_device_arch_name(null, undefined, 0); }\n" },
            .{ .path = "src/device.zig", .src = "extern \"c\" fn qs_device_supports_residency_sets(?*anyopaque) c_int;\npub fn f() c_int { return qs_device_supports_residency_sets(null); }\n" },
        };
        try std.testing.expectEqual(mc_row.rule.names_only_in_owners.names.len, bad_metal_cases.len);
        for (bad_metal_cases) |bc| {
            var rep = try zc.checkSource(a, bc.path, bc.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "PLG-METAL-C"));
        }

        // Non-Metal quickdevice C ABI symbol (`qs_device_probe`) must NOT trigger PLG-METAL-C.
        var r_qd = try zc.checkSource(a, "packages/quickdevice/src/c_abi.zig", "pub export fn qs_device_probe() c_int { return 0; }\n", &single, NO_ALLOW);
        defer r_qd.deinit(a);
        try std.testing.expect(!hasFindingId(&r_qd, "PLG-METAL-C"));

        // Owner file produces zero PLG-METAL-C findings.
        var r_ok = try zc.checkSource(a, "src/backend/metal.zig", bad_c, &single, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "PLG-METAL-C"));
    }
}

// ── Test 17: Live table invariants & `FS-1` raw filesystem primitive fixtures ──

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

fn findLiveRow(id: []const u8) ?zc.Row {
    for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, id)) return row;
    }
    return null;
}

fn runFsRowFixture(
    a: std.mem.Allocator,
    row: zc.Row,
    target_path: []const u8,
    src: []const u8,
) !zc.Report {
    const single = [_]zc.Row{row};
    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    var rep: zc.Report = .{};
    errdefer rep.deinit(a);
    if (!std.mem.eql(u8, target_path, "packages/fsopen/src/fsopen.zig")) {
        try zc.rules.checkBytes(a, "packages/fsopen/src/fsopen.zig", "pub const CWD = 0;\n", &single, NO_ALLOW, &st, &rep);
    }
    try zc.rules.checkBytes(a, target_path, src, &single, NO_ALLOW, &st, &rep);
    try st.finalize(a, &single, NO_ALLOW, &rep);
    return rep;
}

test "FS-1, FS-2, FS-D: live table invariants and FS-1 red/green fixtures" {
    const a = std.testing.allocator;

    // 1. Live table row-id uniqueness across all rows, FS-* placement between C1 and FUS-1,
    //    and FS-1 / FS-2 / FS-D / FS-N owner/scope/allowlist hygiene invariants.
    var idx_c1: ?usize = null;
    var idx_fs1: ?usize = null;
    var idx_fs2: ?usize = null;
    var idx_fsd: ?usize = null;
    var idx_fsn: ?usize = null;
    var idx_fsn5: ?usize = null;
    var idx_fsn6: ?usize = null;
    var idx_fus1: ?usize = null;
    for (zc.table.rows, 0..) |row, i| {
        for (zc.table.rows[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, row.id, other.id));
        }
        if (std.mem.eql(u8, row.id, "C1")) idx_c1 = i;
        if (std.mem.eql(u8, row.id, "FS-1")) idx_fs1 = i;
        if (std.mem.eql(u8, row.id, "FS-2")) idx_fs2 = i;
        if (std.mem.eql(u8, row.id, "FS-D")) idx_fsd = i;
        if (std.mem.eql(u8, row.id, "FS-N")) idx_fsn = i;
        if (std.mem.eql(u8, row.id, "FS-N5")) idx_fsn5 = i;
        if (std.mem.eql(u8, row.id, "FS-N6")) idx_fsn6 = i;
        if (std.mem.eql(u8, row.id, "FUS-1")) idx_fus1 = i;
    }
    try std.testing.expect(idx_c1.? < idx_fs1.?);
    try std.testing.expect(idx_fs1.? < idx_fs2.?);
    try std.testing.expect(idx_fs2.? < idx_fsd.?);
    try std.testing.expect(idx_fsd.? < idx_fsn.?);
    try std.testing.expect(idx_fsn.? < idx_fsn5.?);
    try std.testing.expect(idx_fsn5.? < idx_fsn6.?);
    try std.testing.expect(idx_fsn6.? < idx_fus1.?);

    const fs1_live = findLiveRow("FS-1") orelse return error.MissingFs1Row;
    const fs2_live = findLiveRow("FS-2") orelse return error.MissingFs2Row;
    const fsd_live = findLiveRow("FS-D") orelse return error.MissingFsDRow;
    const fsn_live = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    const fsn5_live = findLiveRow("FS-N5") orelse return error.MissingFsN5Row;
    const fsn6_live = findLiveRow("FS-N6") orelse return error.MissingFsN6Row;

    var temp_follow_up_count: usize = 0;
    for ([_]zc.Row{ fs1_live, fs2_live, fsd_live, fsn_live }) |row| {
        try std.testing.expectEqual(@as(usize, 1), row.owners.len);
        try std.testing.expectEqualStrings("packages/fsopen/src/fsopen.zig", row.owners[0].path);
        try std.testing.expect(row.owners[0].decl == null);
        try std.testing.expect(!row.include_tests);
        try std.testing.expectEqual(@as(usize, 2), row.scope.len);
        try std.testing.expectEqualStrings("src/", row.scope[0]);
        try std.testing.expectEqualStrings("packages/", row.scope[1]);
        for (row.allow) |al| {
            try std.testing.expect(al.name != null and al.name.?.len > 0);
            try std.testing.expect(al.count >= 1);
            // Temporary PR 1 migration reason must never appear in FS-* rows.
            try std.testing.expect(!containsIgnoreCase(al.reason, "routed in pr 2"));
            try std.testing.expect(!containsIgnoreCase(al.remover, "routed in pr 2"));
            if (std.mem.eql(u8, al.reason, "routed in a follow-up")) {
                temp_follow_up_count += 1;
                // Every temporary follow-up entry must name its tracking issue (`#NNN`).
                try std.testing.expect(std.mem.indexOfScalar(u8, al.remover, '#') != null);
            } else {
                // Non-temporary entries must be permanent (`none: ...`) and cannot smuggle follow-ups.
                try std.testing.expect(std.mem.startsWith(u8, al.remover, "none:"));
                try std.testing.expect(!containsIgnoreCase(al.reason, "follow-up"));
                try std.testing.expect(!containsIgnoreCase(al.remover, "follow-up"));
            }
        }
    }
    // Shrink-only exact pin on temporary `"routed in a follow-up"` entries across FS-1/FS-2/FS-D/FS-N:
    // 6 OUT-W writer entries (#369); all 6 #909 FS-N raw path-op entries are now routed through fsopen.
    try std.testing.expectEqual(@as(usize, 6), temp_follow_up_count);

    // FS-N5 whole-repo extern gate invariants (19 allow rows after routing all #909 quickpack externs through fsopen, 0 follow-up rows, 4 owner rows).
    try std.testing.expectEqual(@as(usize, 1), fsn5_live.scope.len);
    try std.testing.expectEqualStrings("", fsn5_live.scope[0]);
    try std.testing.expect(!fsn5_live.include_tests);
    try std.testing.expectEqual(@as(usize, 4), fsn5_live.rule.extern_gate.owner_rows.len);
    try std.testing.expectEqual(@as(usize, 19), fsn5_live.allow.len);
    var fsn5_follow_up_count: usize = 0;
    for (fsn5_live.allow) |al| {
        try std.testing.expect(al.name != null and al.name.?.len > 0);
        try std.testing.expect(al.count >= 1);
        if (std.mem.eql(u8, al.reason, "routed in a follow-up")) {
            fsn5_follow_up_count += 1;
            try std.testing.expect(std.mem.indexOfScalar(u8, al.remover, '#') != null);
        } else {
            try std.testing.expect(std.mem.startsWith(u8, al.remover, "none:"));
            try std.testing.expect(!containsIgnoreCase(al.reason, "follow-up"));
            try std.testing.expect(!containsIgnoreCase(al.remover, "follow-up"));
        }
    }
    try std.testing.expectEqual(@as(usize, 0), fsn5_follow_up_count);

    // FS-N6 whole-repo inline asm gate invariants (include_tests = true, 0 owners, 0 allow rows).
    try std.testing.expectEqual(@as(usize, 1), fsn6_live.scope.len);
    try std.testing.expectEqualStrings("", fsn6_live.scope[0]);
    try std.testing.expect(fsn6_live.include_tests);
    try std.testing.expectEqual(@as(usize, 0), fsn6_live.owners.len);
    try std.testing.expectEqual(@as(usize, 0), fsn6_live.allow.len);

    // store.zig and license.zig must carry zero raw FS-1 / FS-2 / FS-N / FS-N5 allow entries.
    for ([_]zc.Row{ fs1_live, fs2_live, fsn_live, fsn5_live }) |row| {
        for (row.allow) |al| {
            try std.testing.expect(!std.mem.eql(u8, al.site.path, "packages/quickpack/src/store.zig"));
            try std.testing.expect(!std.mem.eql(u8, al.site.path, "packages/quickpack/src/license.zig"));
        }
    }

    // 2. FS-1 red fixtures: raw FS primitives caught in both `src/` and `packages/`.
    var fs1 = fs1_live;
    fs1.allow = &.{};

    const bad_fs1_cases = [_][]const u8{
        "pub fn f(d: anytype) void { _ = d.openat(0, \"a\", 0); }\n",
        "pub fn f(d: anytype) void { _ = d.openatZ(0, \"a\", 0, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.openZ(\"a\", 0, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.fopen(\"a\", \"r\"); }\n",
        "pub fn f(d: anytype) void { _ = d.openFileAbsolute(\"/tmp/a\", .{}); }\n",
        "pub fn f(d: anytype) void { _ = d.openDirAbsolute(\"/tmp\", .{}); }\n",
        "pub fn f(d: anytype) void { _ = d.readFile(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.readFileAlloc(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.readFileAllocOptions(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.statFile(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.writeFile(\"a\", \"b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.createFile(\"a\", .{}); }\n",
        "pub fn f(d: anytype) void { _ = d.createFileAbsolute(\"/tmp/a\", .{}); }\n",
        "pub fn f(d: anytype) void { _ = d.createDirPath(\"a/b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.createDirPathOpen(\"a/b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.makePath(\"a/b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.deleteTree(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.createDir(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.deleteFile(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.deleteDir(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.dlopen(\"a.so\", 0); }\n",
        "pub fn f(d: anytype) void { _ = d.mmap(null, 4096, 1, 1, 0, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.opendir(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.fdopendir(0); }\n",
        "pub fn f(d: anytype) void { _ = d.readdir(d); }\n",
        "pub fn f(d: anytype) void { _ = d.mkdirat(0, \"a\", 0o755); }\n",
        "pub fn f(d: anytype) void { _ = d.unlinkat(0, \"a\", 0); }\n",
        "pub fn f(d: anytype) void { _ = d.fstatat(0, \"a\", null, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.lstat(\"a\", null); }\n",
        "pub fn f(d: anytype) void { _ = d.statx(0, \"a\", 0, 0, null); }\n",
        "pub fn f(d: anytype) void { _ = d.access(\"a\", 0); }\n",
        "pub fn f(d: anytype) void { _ = d.faccessat(0, \"a\", 0, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.readlink(\"a\", null, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.readlinkat(0, \"a\", null, 0); }\n",
        "pub fn f(d: anytype) void { _ = d.realpath(\"a\", null); }\n",
        "pub fn f(d: anytype) void { _ = d.realpathAlloc(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.realPath(\"a\", null); }\n",
        "pub fn f(d: anytype) void { _ = d.realPathFile(\"a\", null); }\n",
        "pub fn f(d: anytype) void { _ = d.realPathFileAlloc(\"a\"); }\n",
        "pub fn f(d: anytype) void { _ = d.rename(\"a\", \"b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.renameat(0, \"a\", 0, \"b\"); }\n",
        "pub fn f(d: anytype) void { _ = d.renameat2(0, \"a\", 0, \"b\", 0); }\n",
        "pub fn f(d: anytype) void { _ = @field(d, \"openatZ\"); }\n",
        "pub fn f(d: anytype) void { _ = d.@\"openat\"; }\n",
    };

    for ([_][]const u8{ "src/rogue.zig", "packages/quickpack/src/rogue.zig" }) |tpath| {
        for (bad_fs1_cases) |src| {
            try expectCleanParse(a, src);
            var r = try runFsRowFixture(a, fs1, tpath, src);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("FS-1", r.findings.items[0].row_id);
        }
    }

    // 3. FS-1 green fixtures: sole owner, test blocks, and safe colliding APIs pass with 0 findings.
    {
        for (bad_fs1_cases) |src| {
            var r_own = try runFsRowFixture(a, fs1, "packages/fsopen/src/fsopen.zig", src);
            defer r_own.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_own.findings.items.len);
        }

        const safe_src =
            \\const fsopen = @import("fsopen");
            \\pub fn ok(store_dir: anytype, GgufFile: anytype, ast: anytype, ent: anytype) void {
            \\    _ = fsopen.openFile(a, fsopen.CWD, "x", .{ .source = .project, .max_bytes = 10 });
            \\    _ = fsopen.openDir(a, fsopen.CWD, "d", .{ .source = .walk, .max_bytes = 0 });
            \\    _ = fsopen.iterate(a, 0);
            \\    _ = store_dir.iterate();
            \\    _ = GgufFile.open(a, "m.gguf");
            \\    _ = ast.walk(a, null, null, void);
            \\    _ = ent.stat.mode;
            \\}
            \\test "in test skipped" {
            \\    _ = std.posix.openatZ(0, "a", .{}, 0);
            \\}
            \\
        ;
        try expectCleanParse(a, safe_src);
        var r_safe = try runFsRowFixture(a, fs1, "src/safe.zig", safe_src);
        defer r_safe.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_safe.findings.items.len);
    }
}

// ── Test 18: `receiver_aware_calls` (`FS-2`) red/green fixtures ──

test "FS-2 receiver_aware_calls: catches colliding raw openFile/openDir; allows safe APIs" {
    const a = std.testing.allocator;
    var fs2 = findLiveRow("FS-2") orelse return error.MissingFs2Row;
    fs2.allow = &.{};

    const Case = struct {
        src: []const u8,
        line: u32,
        col: u32,
        decl: []const u8,
    };

    const bad_cases = [_]Case{
        // Non-fsopen .openFile / .openDir calls and non-call function values
        .{ .src = "pub fn f(dir: anytype) void {\n    _ = dir.openFile(\"a\", .{});\n}\n", .line = 2, .col = 13, .decl = "f" },
        .{ .src = "pub fn f(dir: anytype) void {\n    _ = dir.openDir(\"a\", .{});\n}\n", .line = 2, .col = 13, .decl = "f" },
        .{ .src = "pub fn f(dir: anytype) void {\n    const g = dir.openFile;\n    _ = g;\n}\n", .line = 2, .col = 19, .decl = "f" },
        .{ .src = "pub fn f(dir: anytype) void {\n    _ = @field(dir, \"openFile\")(\"a\", .{});\n}\n", .line = 2, .col = 21, .decl = "f" },
        // Bare openFile / openDir calls
        .{ .src = "pub fn f() void {\n    _ = openFile(\"a\");\n}\n", .line = 2, .col = 9, .decl = "f" },
        .{ .src = "pub fn f() void {\n    _ = openDir(\"a\");\n}\n", .line = 2, .col = 9, .decl = "f" },
        // Shadowed @import("fsopen") alias fails closed
        .{
            .src =
            \\const fsopen = @import("fsopen");
            \\pub fn f(fsopen: anytype) void {
            \\    _ = fsopen.openFile("a", .{});
            \\}
            \\
            ,
            .line = 3,
            .col = 16,
            .decl = "f",
        },
    };

    for (bad_cases) |c| {
        try expectCleanParse(a, c.src);
        var r = try runFsRowFixture(a, fs2, "src/bad_fs2.zig", c.src);
        defer r.deinit(a);
        try expectSingleFinding(&r, "FS-2", c.line, c.col, c.decl);
    }

    // Green controls: fsopen + aliased fsopen + direct import + safe colliding APIs + test block + owner.
    const clean_src =
        \\const std = @import("std");
        \\const fsopen = @import("fsopen");
        \\const fs = @import("fsopen");
        \\pub fn ok(a: anytype, store_dir: anytype, GgufFile: anytype, ast: anytype, ent: anytype) void {
        \\    _ = fsopen.openFile(a, fsopen.CWD, "x", .{ .source = .project, .max_bytes = 10 });
        \\    _ = fsopen.openDir(a, fsopen.CWD, "d", .{ .source = .walk, .max_bytes = 0 });
        \\    _ = fsopen.iterate(a, 0);
        \\    _ = fs.openFile(a, fs.CWD, "y", .{ .source = .field, .max_bytes = 10 });
        \\    _ = fs.openDir(a, fs.CWD, "e", .{ .source = .project, .max_bytes = 0 });
        \\    _ = @import("fsopen").openFile(a, 0, "z", .{ .source = .project, .max_bytes = 10 });
        \\    _ = store_dir.iterate();
        \\    _ = GgufFile.open(a, "model.gguf");
        \\    _ = ast.walk(a, null, null, void);
        \\    _ = ent.stat.mode;
        \\    _ = .{ .source = .walk };
        \\}
        \\test "raw calls inside test skipped" {
        \\    _ = std.Io.Dir.cwd().openFile(std.testing.io, "a", .{});
        \\    _ = std.posix.open;
        \\    _ = std.posix.system.open("a", .{}, 0);
        \\}
        \\
    ;
    try expectCleanParse(a, clean_src);
    var r_ok = try runFsRowFixture(a, fs2, "src/clean_fs2.zig", clean_src);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

    // Sole owner packages/fsopen/src/fsopen.zig passes even with raw calls.
    for (bad_cases) |c| {
        var r_own = try runFsRowFixture(a, fs2, "packages/fsopen/src/fsopen.zig", c.src);
        defer r_own.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_own.findings.items.len);
    }
}

// ── Test 18b: `std_path_gate` (`FS-N`, #755) N1-N3, B1/B2, O2, and rev 2.3 owned env/loader ──

test "FS-N std_path_gate: deny-by-default std paths, N1-N3, B1/B2, O2, and rev 2.3 owned env/loader" {
    const a = std.testing.allocator;
    const fsn_live = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    const env1a_live = findLiveRow("ENV-1a") orelse return error.MissingEnv1aRow;
    const env1b_live = findLiveRow("ENV-1b") orelse return error.MissingEnv1bRow;
    const plg_dlopen_live = findLiveRow("PLG-DLOPEN") orelse return error.MissingPlgDlopenRow;

    var fsn = fsn_live;
    fsn.allow = &.{};

    // 1. Red fixtures: every previously MISSED alias/root/unlisted form (#755 map §3a/§4) + B1.
    const bad_fsn_cases = [_][]const u8{
        // Direct denied paths (map 3a#1, syscalls, 16c unlisted libc path ops)
        "const std = @import(\"std\");\npub fn f() void { _ = std.posix.open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.open(\"a\", 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.os.linux.open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.posix.system.open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.posix.stat(\"a\", null); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.stat(\"a\", null); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.posix.system.creat(\"a\", 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.Io.Dir.cwd(); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.fs.cwd(); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.os.linux.syscall3(.openat, 0, 0, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.os.linux.syscall5(.renameat2, 0, 0, 0, 0, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.chmod(\"a\", 0o700); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.chdir(\"a\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.mkdir(\"a\", 0o700); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.unlink(\"a\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.rmdir(\"a\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.c.symlink(\"a\", \"b\"); }\n",
        // N1: root alias (3), pub/var/shadowed root alias (3b), inline @import("std") (13), local std, bare std value
        "const s = @import(\"std\");\npub fn f() void { _ = s.posix.open(\"a\", .{}, 0); }\n",
        "pub const std = @import(\"std\");\npub fn f() void { _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "var std = @import(\"std\");\npub fn f() void { _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "const std = @import(\"std\");\npub fn f(std: anytype) void { _ = std; }\n",
        "pub fn f(std: anytype) void { _ = std; }\n",
        "pub fn f(std: anytype) void { _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "const std = @import(\"std\");\npub fn f(opt: ?u8) void { if (opt) |std| { _ = std; } }\n",
        "pub fn f(opt: ?u8) void { if (opt) |std| { _ = std; } }\n",
        "pub fn f(opt: ?u8) void { if (opt) |std| { _ = std.mem.eql(u8, \"a\", \"b\"); } }\n",
        "const std = @import(\"other.zig\");\npub fn f() void { _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "pub fn f() void { const std = @import(\"std\"); _ = std.mem.eql(u8, \"a\", \"b\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @import(\"std\").posix.open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { const s = std; _ = s; }\n",
        "const std = @import(\"std\");\npub fn f(g: anytype) void { g(std); }\n",
        // N2/N3: local alias (2), multi-hop (4), alias-of-alias (4b), ambiguous (5), struct-const (6)
        "const std = @import(\"std\");\nconst p = std.posix;\npub fn f() void { _ = p.open; }\n",
        "const std = @import(\"std\");\nconst os = std.os;\nconst l = os.linux;\npub fn f() void { _ = l.stat; }\n",
        "const std = @import(\"std\");\nconst a = std.posix;\nconst b = a;\npub fn f() void { _ = b.open; }\n",
        "const std = @import(\"std\");\npub fn f1() void { const p = std.posix; _ = p.open; }\npub fn f2() void { const p = std.posix; _ = p.open; }\n",
        "const std = @import(\"std\");\nconst NS = struct { const p = std.posix; };\npub fn f() void { _ = NS.p.open; }\n",
        // @field literal on std (9)
        "const std = @import(\"std\");\npub fn f() void { _ = @field(std, \"posix\").open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @field(std.posix, \"open\")(\"a\", .{}, 0); }\n",
        // Function returning namespace (10), cross-file pub alias/re-export (11, 11c, 12)
        "const std = @import(\"std\");\nfn ns() type { return std.posix; }\npub fn f() void { _ = ns().open(\"a\", .{}, 0); }\n",
        "const std = @import(\"std\");\npub const p = std.posix;\n",
        "const std = @import(\"std\");\npub const sys = std.posix.system;\n",
        // switch / if gated alias (14, 14b), comptime var alias (21)
        "const std = @import(\"std\");\npub fn f(tag: u8) void { const sys = switch (tag) { 0 => std.os.linux, else => std.c }; _ = sys; }\n",
        "const std = @import(\"std\");\npub fn f(cond: bool) void { const sys = if (cond) std.posix else std.c; _ = sys; }\n",
        "const std = @import(\"std\");\npub fn f() void { comptime var p = std.posix; _ = p.open; }\n",
        // B1: deny-by-default std root & mixed-root members
        "const std = @import(\"std\");\nconst Io = std.Io;\npub fn f() void { _ = Io.Dir.cwd(); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.process.setCurrentPath(\"a\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.Io.Threaded.global_single_threaded.io(); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @typeInfo(std.Io); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @FieldType(std.Io, \"vtable\"); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @TypeOf(std.posix); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.newRoot.x(); }\n",
        "const std = @import(\"std\");\npub fn f(b: *std.crypto.Certificate.Bundle) void { _ = b; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.crypto.Certificate.Bundle.addCertsFromFilePathAbsolute; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.testing.tmpDir(.{}); }\n",
        "const std = @import(\"std\");\npub fn f(t: *std.testing.TmpDir) void { _ = t; }\n",
        // @hasDecl on denied std member
        "const std = @import(\"std\");\npub const has_open = @hasDecl(std.posix, \"open\");\n",
        // N2: every value position rejected for member, member_prefix, and type entries
        "const std = @import(\"std\");\nconst c_close = std.c.close;\npub fn f() void { _ = c_close; }\n",
        "const std = @import(\"std\");\npub fn f() @TypeOf(std.c.close) { return std.c.close; }\n",
        "const std = @import(\"std\");\npub fn f(g: anytype) void { g(std.c.close); }\n",
        "const std = @import(\"std\");\npub fn f(cond: bool) void { _ = if (cond) std.c.close else std.c.read; }\n",
        "const std = @import(\"std\");\npub fn f(k: u8) void { _ = switch (k) { 0 => std.c.close, else => std.c.read }; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @TypeOf(std.c.close); }\n",
        "const std = @import(\"std\");\nconst lock = std.c.pthread_mutex_lock;\npub fn f() void { _ = lock; }\n",
        "const std = @import(\"std\");\nconst IoPtr = *std.Io;\npub fn f() void { _ = IoPtr; }\n",
        "const std = @import(\"std\");\nconst IoErr = anyerror!std.Io;\npub fn f() void { _ = IoErr; }\n",
        // Denied path as struct-init field value and array-init element value
        "const std = @import(\"std\");\npub fn f() void { _ = .{ .f = std.c.mkdir }; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = .{ std.c.mkdir }; }\n",
        // Denied type in annotation and struct-init without an allow_type row
        "const std = @import(\"std\");\npub fn f(d: std.Io.Dir) void { _ = d; }\n",
        "const std = @import(\"std\");\npub fn f() void { const x: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 80 } }; _ = x; }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = std.Io.net.IpAddress{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 80 } }; }\n",
    };

    for (bad_fsn_cases) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsn, "src/bad_fsn.zig", src);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 2. O2: `usingnamespace std.posix;` fails closed through ZC-PARSE on Zig 0.17.1.
    {
        const using_src = "const std = @import(\"std\");\nusingnamespace std.posix;\n";
        var r = try runFsRowFixture(a, fsn, "src/bad_using.zig", using_src);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-PARSE"));
    }

    // 3. Non-literal `@field(std.posix, dyn)` fails closed under FS-N even with ZC-COMPUTED allowlisted.
    {
        const dyn_field_src =
            \\const std = @import("std");
            \\pub fn f(comptime nm: []const u8) void {
            \\    _ = @field(std.posix, nm)("a", .{}, 0);
            \\}
            \\
        ;
        try expectCleanParse(a, dyn_field_src);
        const comp_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/bad_fsn.zig", .decl = "f" },
            .name = "@field",
            .count = 1,
            .reason = "test computed allow",
            .remover = "none: test",
        }};
        const single = [_]zc.Row{fsn};
        var st = try zc.rules.RunState.init(a, &single, &comp_allow);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/fsopen/src/fsopen.zig", "pub const CWD = 0;\n", &single, &comp_allow, &st, &r);
        try zc.rules.checkBytes(a, "src/bad_fsn.zig", dyn_field_src, &single, &comp_allow, &st, &r);
        try st.finalize(a, &single, &comp_allow, &r);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 4. B2: rowed denied paths cannot escape as values; callee-only vs allow_type=true; struct-init + annotation.
    {
        const b2_allows = [_]zc.Allow{
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "mk" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "passArg" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "atCall" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "retRowed" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "structFieldVal" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "arrayElemVal" },
                .name = "std.c.mkdir",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "dirParamNoType" },
                .name = "std.Io.Dir",
                .count = 1,
                .allow_type = false,
                .reason = "test callee-only row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "ipBind" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test type row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "typedStructFieldVal" },
                .name = "std.Io.net.IpAddress",
                .count = 2,
                .allow_type = true,
                .reason = "test typed struct-init field value must stay value, not type_pos",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_test.zig", .decl = "typedArrayElemVal" },
                .name = "std.c.mkdir",
                .count = 1,
                .allow_type = true,
                .reason = "test typed array-init element value must stay value, not type_pos",
                .remover = "none: test",
            },
        };
        var fsn_b2 = fsn_live;
        fsn_b2.allow = &b2_allows;

        const b2_bad_cases = [_][]const u8{
            "const std = @import(\"std\");\npub const mk = std.c.mkdir;\n",
            "const std = @import(\"std\");\npub fn passArg(g: anytype) void { g(std.c.mkdir); }\n",
            "const std = @import(\"std\");\npub fn atCall() void { _ = @call(.auto, std.c.mkdir, .{ \"a\", 0o700 }); }\n",
            "const std = @import(\"std\");\npub fn retRowed() @TypeOf(std.c.mkdir) { return std.c.mkdir; }\n",
            "const std = @import(\"std\");\npub fn structFieldVal() void { _ = .{ .f = std.c.mkdir }; }\n",
            "const std = @import(\"std\");\npub fn arrayElemVal() void { _ = .{ std.c.mkdir }; }\n",
            "const std = @import(\"std\");\npub fn dirParamNoType(d: std.Io.Dir) void { _ = d; }\n",
            "const std = @import(\"std\");\npub const ipBind = std.Io.net.IpAddress;\n",
            "const std = @import(\"std\");\npub fn typedStructFieldVal() void { _ = std.Io.net.IpAddress{ .ip4 = std.Io.net.IpAddress }; }\n",
            "const std = @import(\"std\");\npub fn typedArrayElemVal() void { _ = [_]u32{ std.c.mkdir }; }\n",
        };
        for (b2_bad_cases) |src| {
            try expectCleanParse(a, src);
            var r = try runFsRowFixture(a, fsn_b2, "src/b2_test.zig", src);
            defer r.deinit(a);
            try std.testing.expect(hasFindingId(&r, "FS-N"));
        }

        // Nameless FS-N allow rows must never absorb N1, N2, or N3 findings (and fail ZC-STALE).
        {
            const nameless = [_]zc.Allow{.{
                .site = .{ .path = "src/nameless.zig", .decl = "bad" },
                .name = null,
                .count = 1,
                .reason = "synthetic nameless row",
                .remover = "none: test",
            }};
            var fsn_nl = fsn_live;
            fsn_nl.allow = &nameless;
            for ([_][]const u8{
                "const std = @import(\"std\");\npub fn bad() void { const s = std; _ = s; }\n",
                "const std = @import(\"std\");\npub fn bad() void { const f = std.c.close; _ = f; }\n",
                "const std = @import(\"std\");\npub fn bad() void { _ = std.c.chmod(\"a\", 0o700); }\n",
            }) |src| {
                try expectCleanParse(a, src);
                var r = try runFsRowFixture(a, fsn_nl, "src/nameless.zig", src);
                defer r.deinit(a);
                try std.testing.expect(hasFindingId(&r, "FS-N"));
                try std.testing.expect(hasFindingId(&r, "ZC-STALE"));
            }
        }

        // Green with matching callee row + matching allow_type=true rows (both annotation and struct-init).
        const b2_ok_allows = [_]zc.Allow{
            .{
                .site = .{ .path = "src/b2_ok.zig", .decl = "okCall" },
                .name = "std.c.chmod",
                .count = 1,
                .reason = "test callee row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_ok.zig", .decl = "okTypeAnnot" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test type row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/b2_ok.zig", .decl = "okStructInit" },
                .name = "std.Io.net.IpAddress",
                .count = 1,
                .allow_type = true,
                .reason = "test struct-init type row",
                .remover = "none: test",
            },
        };
        var fsn_ok = fsn_live;
        fsn_ok.allow = &b2_ok_allows;
        const b2_ok_src =
            \\const std = @import("std");
            \\pub fn okCall() void { _ = std.c.chmod("a", 0o700); }
            \\pub fn okTypeAnnot() void {
            \\    const addr: std.Io.net.IpAddress = .{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 80 } };
            \\    _ = addr;
            \\}
            \\pub fn okStructInit() void {
            \\    const addr = std.Io.net.IpAddress{ .ip4 = .{ .bytes = .{ 127, 0, 0, 1 }, .port = 80 } };
            \\    _ = addr;
            \\}
            \\
        ;
        try expectCleanParse(a, b2_ok_src);
        var r_ok = try runFsRowFixture(a, fsn_ok, "src/b2_ok.zig", b2_ok_src);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
    }

    // 5. Rev 2.3 owned env & PLG-DLOPEN fixtures (red + green, no double-count, no ZC-STALE).
    {
        var env1a_clean = env1a_live;
        env1a_clean.allow = &.{};
        var env1b_clean = env1b_live;
        env1b_clean.allow = &.{};
        var plg_clean = plg_dlopen_live;
        plg_clean.allow = &.{};
        const combo = [_]zc.Row{ env1a_clean, env1b_clean, fsn, plg_clean };

        const runCombo = struct {
            fn call(alloc: std.mem.Allocator, rows: []const zc.Row, target_path: []const u8, src: []const u8) !zc.Report {
                var st = try zc.rules.RunState.init(alloc, rows, NO_ALLOW);
                defer st.deinit(alloc);
                var r: zc.Report = .{};
                errdefer r.deinit(alloc);
                var seen: std.StringHashMapUnmanaged(void) = .empty;
                defer seen.deinit(alloc);
                try seen.put(alloc, target_path, {});
                for (rows) |row| {
                    for (row.owners) |own| {
                        if (seen.contains(own.path)) continue;
                        try seen.put(alloc, own.path, {});
                        try zc.rules.checkBytes(alloc, own.path, "pub const STUB = 0;\n", rows, NO_ALLOW, &st, &r);
                    }
                }
                try zc.rules.checkBytes(alloc, target_path, src, rows, NO_ALLOW, &st, &r);
                try st.finalize(alloc, rows, NO_ALLOW, &r);
                return r;
            }
        }.call;

        // Unknown std.process env member -> FS-N
        {
            const src = "const std = @import(\"std\");\npub fn f() void { _ = std.process.getEnvFoo(); }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "src/rogue.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "FS-N", 2, 35, "f");
        }
        // std.c.getenv outside ENV-1a owners -> single ENV-1a finding (no double-count)
        {
            const src = "const std = @import(\"std\");\npub fn f() void { _ = std.c." ++ "get" ++ "env" ++ "(\"X\"); }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "src/rogue.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "ENV-1a", 2, 29, "f");
        }
        // const E = std.process.Environ; (binding rejected even inside ENV-1b owner) -> FS-N
        {
            const src = "const std = @import(\"std\");\nconst E = std.process.Environ;\npub fn f() void { _ = E; }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "packages/quickpack/src/main.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "FS-N", 2, 23, "E");
        }
        // std.testing.environ in a *tests.zig helper outside a test block -> ENV-1a
        {
            const src = "const std = @import(\"std\");\nfn helper() void { _ = std.testing." ++ "env" ++ "iron" ++ "; }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "src/foo_tests.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "ENV-1a", 2, 36, "helper");
        }
        // std.DynLib.open outside PLG-DLOPEN owners -> PLG-DLOPEN
        {
            const src = "const std = @import(\"std\");\npub fn f() void { _ = std.DynLib.open(\"x\"); }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo, "src/rogue.zig", src);
            defer r.deinit(a);
            try expectSingleFinding(&r, "PLG-DLOPEN", 2, 27, "f");
        }
        // Green: std.process.getEnvVarOwned at a site with an ENV-1a allow row named getEnvVarOwned -> 0 findings & 0 ZC-STALE
        {
            const env_allow = [_]zc.Allow{.{
                .site = .{ .path = "src/allow_env.zig", .decl = "f" },
                .name = "getEnvVarOwned",
                .count = 1,
                .reason = "test rev 2.3 owned allow row",
                .remover = "none: test",
            }};
            var env1a_with_allow = env1a_live;
            env1a_with_allow.allow = &env_allow;
            const combo_allow = [_]zc.Row{ env1a_with_allow, env1b_clean, fsn, plg_clean };
            const src = "const std = @import(\"std\");\npub fn f(alloc: std.mem.Allocator) ![]u8 { return std.process.getEnvVarOwned(alloc, \"X\"); }\n";
            try expectCleanParse(a, src);
            var r = try runCombo(a, &combo_allow, "src/allow_env.zig", src);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
        }
        // Green: ENV-1a / ENV-1b / PLG-DLOPEN owners pass with 0 findings.
        {
            var r1 = try runCombo(a, &combo, "packages/qsenv/src/qsenv.zig", "const std = @import(\"std\");\npub fn f() void { _ = std.c." ++ "get" ++ "env" ++ "(\"X\"); }\n");
            defer r1.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r1.findings.items.len);

            var r2 = try runCombo(a, &combo, "packages/quickpack/src/main.zig", "const std = @import(\"std\");\npub fn f(m: *std.process.Environ.Map, alloc: std.mem.Allocator) void { _ = m; _ = std.process.Environ.Map.init(alloc); }\n");
            defer r2.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r2.findings.items.len);

            var r3 = try runCombo(a, &combo, "src/plugin_boundary.zig", "const std = @import(\"std\");\npub fn f() void { _ = std.c.dlopen(\"a\", .{}); }\n");
            defer r3.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r3.findings.items.len);
        }
    }

    // 6. Green fixtures for every ALLOWED_STD_PATHS kind + @hasDecl + owner + test block.
    {
        const green_src =
            \\const std = @import("std");
            \\const mem = std.mem;
            \\pub const has_sigaction = @hasDecl(std.posix, "sigaction");
            \\pub fn ok(io: std.Io, opt_io: ?*const std.Io, fd: std.posix.fd_t, m: anytype) !std.Io {
            \\    _ = opt_io;
            \\    _ = mem.eql(u8, "a", "b");
            \\    _ = std.testing.expectEqual(@as(u8, 1), 1);
            \\    _ = std.fs.path.basename("a/b");
            \\    _ = std.posix.O{};
            \\    var t: std.process.Child.Term = undefined;
            \\    _ = t;
            \\    _ = std.c.close(fd);
            \\    _ = std.c.pthread_mutex_lock(m);
            \\    return io;
            \\}
            \\test "in test block skipped" {
            \\    const p = std.posix;
            \\    _ = p.open;
            \\    _ = std.Io.Dir.cwd();
            \\    _ = std.testing.tmpDir(.{});
            \\}
            \\
        ;
        try expectCleanParse(a, green_src);
        var r_green = try runFsRowFixture(a, fsn, "src/green_fsn.zig", green_src);
        defer r_green.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_green.findings.items.len);

        // Sole owner packages/fsopen/src/fsopen.zig passes raw std paths.
        const owner_src =
            \\const std = @import("std");
            \\const p = std.posix;
            \\pub fn raw() void {
            \\    _ = p.open("a", .{}, 0);
            \\    _ = std.Io.Dir.cwd();
            \\}
            \\
        ;
        var r_own = try runFsRowFixture(a, fsn, "packages/fsopen/src/fsopen.zig", owner_src);
        defer r_own.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_own.findings.items.len);
    }
}

// ── Test 18c: `FS-N` N4 (`@TypeOf` base/init/return and `.vtable.dir[A-Z]`/`file[A-Z]`) ──

test "FS-N N4: catches @TypeOf base/init/return and .vtable.dir*/file* escapes; allows non-FS vtable and rowed @TypeOf" {
    const a = std.testing.allocator;
    const fsn_live = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    var fsn = fsn_live;
    fsn.allow = &.{};

    // 1. N4a red fixtures: @TypeOf as member-access base, @field base, decl initializer, or return (map 3a#8b).
    const bad_typeof_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = @TypeOf(io).Dir.cwd(); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = (@TypeOf(io)).Dir; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = @field(@TypeOf(io), \"Dir\"); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { const T = @TypeOf(io); _ = T; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { comptime var T = @TypeOf(io); _ = T; }\n",
        "const std = @import(\"std\");\npub fn ty(io: std.Io) type { return @TypeOf(io); }\n",
    };
    for (bad_typeof_cases) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsn, "src/bad_n4.zig", src);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 2. N4b red fixtures: <x>.vtable.dir[A-Z] and <x>.vtable.file[A-Z] + @field variants (map 3a#19).
    const bad_vtable_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(io: std.Io, d: anytype) void { _ = io.vtable.dirOpenFile(io.userdata, d, \"a\", .{}); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = io.vtable.dirSymLink; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = io.vtable.fileStat; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = io.vtable.fileOpen; }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = @field(io.vtable, \"dirOpenFile\"); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = @field(@field(io, \"vtable\"), \"fileReadPositional\"); }\n",
    };
    for (bad_vtable_cases) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsn, "src/bad_n4.zig", src);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 3. Non-literal @field on .vtable fails closed under FS-N even with ZC-COMPUTED allowlisted.
    {
        const dyn_vt_src =
            \\const std = @import("std");
            \\pub fn f(io: std.Io, comptime nm: []const u8) void {
            \\    _ = @field(io.vtable, nm);
            \\}
            \\
        ;
        try expectCleanParse(a, dyn_vt_src);
        const comp_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/bad_n4.zig", .decl = "f" },
            .name = "@field",
            .count = 1,
            .reason = "test computed allow",
            .remover = "none: test",
        }};
        const single = [_]zc.Row{fsn};
        var st = try zc.rules.RunState.init(a, &single, &comp_allow);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, "packages/fsopen/src/fsopen.zig", "pub const CWD = 0;\n", &single, &comp_allow, &st, &r);
        try zc.rules.checkBytes(a, "src/bad_n4.zig", dyn_vt_src, &single, &comp_allow, &st, &r);
        try st.finalize(a, &single, &comp_allow, &r);
        try std.testing.expect(hasFindingId(&r, "FS-N"));
    }

    // 4. Nameless FS-N row cannot absorb N4 findings; counted @TypeOf row allows decl init and enforces ZC-STALE.
    {
        const nameless = [_]zc.Allow{.{
            .site = .{ .path = "src/n4_nl.zig", .decl = "f" },
            .name = null,
            .count = 1,
            .reason = "synthetic nameless",
            .remover = "none: test",
        }};
        var fsn_nl = fsn_live;
        fsn_nl.allow = &nameless;
        for ([_][]const u8{
            "const std = @import(\"std\");\npub fn f(io: std.Io) void { const T = @TypeOf(io); _ = T; }\n",
            "const std = @import(\"std\");\npub fn f(io: std.Io) void { _ = io.vtable.dirOpenFile; }\n",
        }) |src| {
            try expectCleanParse(a, src);
            var r = try runFsRowFixture(a, fsn_nl, "src/n4_nl.zig", src);
            defer r.deinit(a);
            try std.testing.expect(hasFindingId(&r, "FS-N"));
            try std.testing.expect(hasFindingId(&r, "ZC-STALE"));
        }

        const typeof_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/n4_ok.zig", .decl = "f" },
            .name = "@TypeOf",
            .count = 1,
            .reason = "test @TypeOf allow",
            .remover = "none: test",
        }};
        var fsn_ok = fsn_live;
        fsn_ok.allow = &typeof_allow;
        const ok_rowed = "pub fn f(val: anytype) void { const T = @TypeOf(val); _ = T; }\n";
        try expectCleanParse(a, ok_rowed);
        var r_ok = try runFsRowFixture(a, fsn_ok, "src/n4_ok.zig", ok_rowed);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
    }

    // 5. Green controls: non-base/init @TypeOf, non-FS vtable members (incl. lowercase dir*/file*), owner, test block.
    {
        const green_src =
            \\const std = @import("std");
            \\pub fn ok(x: anytype, be: anytype, comptime cb: fn (@TypeOf(x)) void) void {
            \\    cb(x);
            \\    if (@TypeOf(x) == bool) {}
            \\    _ = @typeInfo(@TypeOf(x));
            \\    var copy: @TypeOf(x) = x;
            \\    _ = copy;
            \\    _ = be.vtable.alloc;
            \\    _ = be.vtable.destroy;
            \\    _ = be.vtable.direction;
            \\    _ = be.vtable.filename;
            \\    _ = be.vtable.dir;
            \\    _ = be.vtable.file;
            \\}
            \\test "N4 skipped inside test block" {
            \\    const io = std.testing.io;
            \\    const T = @TypeOf(io);
            \\    _ = T;
            \\    _ = io.vtable.dirOpenFile;
            \\}
            \\
        ;
        try expectCleanParse(a, green_src);
        var r_green = try runFsRowFixture(a, fsn, "src/green_n4.zig", green_src);
        defer r_green.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_green.findings.items.len);

        const owner_src =
            \\const std = @import("std");
            \\pub fn raw(io: std.Io) void {
            \\    const T = @TypeOf(io);
            \\    _ = T;
            \\    _ = @TypeOf(io).Dir;
            \\    _ = io.vtable.dirOpenFile;
            \\}
            \\
        ;
        var r_own = try runFsRowFixture(a, fsn, "packages/fsopen/src/fsopen.zig", owner_src);
        defer r_own.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_own.findings.items.len);
    }
}

// ── Test 19: `literal_arg` (`FS-D`) red/green fixtures, bypasses, and audited tag counts ──

test "FS-D literal_arg: enforces literal Policy, catches escapes/aliases/@field, audits typed/entry/home_config/output with ZC-STALE" {
    const a = std.testing.allocator;
    const fsd_live = findLiveRow("FS-D") orelse return error.MissingFsDRow;

    // Verify all 8 Policy-taking callees and audited link-following callees on the live FS-D row.
    const live_spec = switch (fsd_live.rule) {
        .literal_arg => |s| s,
        else => return error.UnexpectedRuleKind,
    };
    try std.testing.expectEqual(@as(usize, 9), live_spec.callees.len);
    try std.testing.expectEqual(@as(usize, 1), live_spec.audited_callees.len);
    try std.testing.expectEqualStrings("statFollow", live_spec.audited_callees[0]);

    var fsd = fsd_live;
    fsd.allow = &.{};

    // 1. Green: all 8 callees with .project/.field/.walk, expression .max_bytes, both `.{ ... }`
    //    and `fsopen.Policy{ ... }`, aliased `@import("fsopen")`, direct `@import("fsopen").openFile`,
    //    and non-policy fsopen members (`CWD`, `Error`, `iterate`, `isSafePathComponent`).
    {
        const ok_src =
            \\const fsopen = @import("fsopen");
            \\const fs = @import("fsopen");
            \\pub const isSafe = fsopen.isSafePathComponent;
            \\pub fn okAll(a: anytype, d: fsopen.Fd, cap: usize) !void {
            \\    _ = try fsopen.openDir(a, d, "a", .{ .source = .project, .max_bytes = 0 });
            \\    _ = try fsopen.makeDirBeneath(a, d, "a/b", .{ .source = .field, .max_bytes = cap });
            \\    _ = try fsopen.openFile(a, d, "f", .{ .source = .walk, .max_bytes = cap * 2 });
            \\    _ = try fsopen.readAlloc(a, d, "f", fsopen.Policy{ .source = .project, .max_bytes = 4 * 1024 * 1024 });
            \\    _ = try fsopen.mapReadOnly(a, d, "m", .{ .source = .field, .max_bytes = std.math.maxInt(usize) });
            \\    try fsopen.checkLoadable(a, "x/lib.so", .{ .source = .walk, .max_bytes = cap });
            \\    try fsopen.checkLoadableInDir(a, d, "lib.so", .{ .source = .walk, .max_bytes = cap });
            \\    try fsopen.replaceFile(a, d, "out", "bytes", fsopen.Policy{ .source = .project, .max_bytes = 0 });
            \\    try fsopen.replaceFileChunks(a, d, "out2", &.{ "a", "b" }, .{ .source = .project, .max_bytes = 0 });
            \\    _ = try fs.openFile(a, fs.CWD, "q", fs.Policy{ .source = .field, .max_bytes = cap });
            \\    _ = try @import("fsopen").openFile(a, d, "r", .{ .source = .walk, .max_bytes = cap });
            \\    _ = fsopen.iterate(a, d);
            \\    _ = try fsopen.statNoFollow(a, d, "f");
            \\    _ = fsopen.Error.NotFound;
            \\}
            \\test "test block skipped" {
            \\    const p: fsopen.Policy = .{ .source = .typed, .max_bytes = 0 };
            \\    _ = try fsopen.openFile(a, 0, "x", p);
            \\}
            \\
        ;
        try expectCleanParse(a, ok_src);
        var r = try runFsRowFixture(a, fsd, "src/ok_fsd.zig", ok_src);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Red structural violations (non-literal policy, non-literal .source, missing/duplicate .source,
    //    function-value bypass, @field bypass, escaped @import("fsopen"), aliased re-bind, shadowed alias,
    //    unknown tag, too few args). Also verify a `.typed` allow entry in the same decl NEVER swallows them!
    const bad_structural = [_][]const u8{
        // Non-literal policy variable
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, pol: fsopen.Policy) void {\n    _ = fsopen.openFile(a, d, \"x\", pol);\n}\n",
        // Conditional policy expression (not a struct literal)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, c: bool) void {\n    _ = fsopen.openFile(a, d, \"x\", if (c) .{ .source = .project, .max_bytes = 0 } else .{ .source = .walk, .max_bytes = 0 });\n}\n",
        // Non-literal .source (variable)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, src: fsopen.Source) void {\n    _ = fsopen.readAlloc(a, d, \"x\", .{ .source = src, .max_bytes = 10 });\n}\n",
        // Non-literal .source whose identifier name matches an allowed_tags entry (`project`) — tests
        // the `.enum_literal` check independently of the `allowed_tags` fallback (kills M2 mutant).
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    const project = fsopen.Source.typed;\n    _ = fsopen.readAlloc(a, d, \"x\", .{ .source = project, .max_bytes = 10 });\n}\n",
        // Non-literal .source (qualified enum rather than .enum_literal)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.readAlloc(a, d, \"x\", .{ .source = fsopen.Source.project, .max_bytes = 10 });\n}\n",
        // Non-literal .source (conditional)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, c: bool) void {\n    _ = fsopen.openDir(a, d, \"x\", .{ .source = if (c) .project else .walk, .max_bytes = 0 });\n}\n",
        // Missing .source field
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.openFile(a, d, \"x\", .{ .max_bytes = 10 });\n}\n",
        // Duplicate .source field
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.openFile(a, d, \"x\", .{ .source = .project, .source = .walk, .max_bytes = 10 });\n}\n",
        // Function-value alias bypass (const binding)
        "const fsopen = @import(\"fsopen\");\npub fn bad() void {\n    const f = fsopen.openFile;\n    _ = f;\n}\n",
        // Function-value alias bypass (passed to helper)
        "const fsopen = @import(\"fsopen\");\npub fn bad(pass: anytype) void {\n    pass(fsopen.readAlloc);\n}\n",
        // Function-value alias bypass (@call)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = @call(.auto, fsopen.openFile, .{ a, d, \"x\", .{ .source = .project, .max_bytes = 0 } });\n}\n",
        // Function-value bypass on direct @import("fsopen")
        "pub fn bad() void {\n    const f = @import(\"fsopen\").openDir;\n    _ = f;\n}\n",
        // @field bypass on fsopen alias
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = @field(fsopen, \"openFile\")(a, d, \"x\", .{ .source = .project, .max_bytes = 0 });\n}\n",
        // @import("fsopen") re-exported via `pub const`
        "pub const bad = @import(\"fsopen\");\n",
        // @import("fsopen") bound to `var`
        "pub fn bad() void {\n    var fs = @import(\"fsopen\");\n    _ = &fs;\n}\n",
        // @import("fsopen") passed directly to a helper
        "pub fn bad(helper: anytype) void {\n    helper(@import(\"fsopen\"));\n}\n",
        // Tracked alias re-bound to another const
        "const fs = @import(\"fsopen\");\npub fn bad() void {\n    const fs2 = fs;\n    _ = fs2;\n}\n",
        // Aliased @import("fsopen") passing non-literal policy to replaceFile (arg 4)
        "const fso = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype, pol: fso.Policy) void {\n    _ = fso.replaceFile(a, d, \"x\", \"data\", pol);\n}\n",
        // checkLoadable (arg 2) with non-literal policy
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, pol: fsopen.Policy) void {\n    _ = fsopen.checkLoadable(a, \"/tmp/a.so\", pol);\n}\n",
        // Missing policy arg (too few params)
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.openFile(a, d, \"x\");\n}\n",
        // Unrecognized source tag
        "const fsopen = @import(\"fsopen\");\npub fn bad(a: anytype, d: anytype) void {\n    _ = fsopen.openFile(a, d, \"x\", .{ .source = .unknown_tag, .max_bytes = 0 });\n}\n",
        // Shadowed @import("fsopen") alias fails closed
        "const fs = @import(\"fsopen\");\npub fn bad(fs: u32) u32 {\n    return fs;\n}\n",
    };

    for (bad_structural) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsd, "src/bad_fsd.zig", src);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-D", r.findings.items[0].row_id);
    }

    // Structural violation in a decl with a `"typed"` allowlist entry is NOT swallowed by that entry.
    {
        var fsd_with_typed_allow = fsd_live;
        const allow_typed = [_]zc.Allow{.{
            .site = .{ .path = "src/mix.zig", .decl = "mix" },
            .name = "typed",
            .count = 1,
            .reason = "test allow",
            .remover = "none: test",
        }};
        fsd_with_typed_allow.allow = &allow_typed;
        const mix_src =
            \\const fsopen = @import("fsopen");
            \\pub fn mix(a: anytype, d: anytype, pol: fsopen.Policy) void {
            \\    _ = fsopen.openFile(a, d, "a", .{ .source = .typed, .max_bytes = 10 });
            \\    _ = fsopen.openFile(a, d, "b", pol);
            \\}
            \\
        ;
        try expectCleanParse(a, mix_src);
        var r = try runFsRowFixture(a, fsd_with_typed_allow, "src/mix.zig", mix_src);
        defer r.deinit(a);
        try expectSingleFinding(&r, "FS-D", 4, 36, "mix");
    }

    // 3. Audited tags (.typed, .entry, .home_config, .output): unlisted fails, exact count passes,
    //    excess count reports 2nd hit, 0 hits triggers ZC-STALE, aliased import + quoted tag caught.
    for ([_][]const u8{ "typed", "entry", "home_config", "output" }) |tag| {
        const allow_one = [_]zc.Allow{.{
            .site = .{ .path = "src/aud.zig", .decl = "load" },
            .name = tag,
            .count = 1,
            .reason = "audited source test",
            .remover = "none: test",
        }};
        var fsd_allow = fsd_live;
        fsd_allow.allow = &allow_one;

        const one_src = try std.fmt.allocPrint(
            a,
            "const fs = @import(\"fsopen\");\npub fn load(a: anytype, d: anytype, cap: usize) void {{\n    _ = fs.readAlloc(a, d, \"x\", .{{ .source = .{s}, .max_bytes = cap }});\n}}\n",
            .{tag},
        );
        defer a.free(one_src);
        try expectCleanParse(a, one_src);

        // Unlisted -> 1 FS-D finding.
        {
            var r_unlisted = try runFsRowFixture(a, fsd, "src/aud.zig", one_src);
            defer r_unlisted.deinit(a);
            try expectSingleFinding(&r_unlisted, "FS-D", 3, 47, "load");
        }
        // Quoted enum literal `.@"typed"` also caught without allowlist.
        {
            const q_src = try std.fmt.allocPrint(
                a,
                "const fs = @import(\"fsopen\");\npub fn load(a: anytype, d: anytype) void {{\n    _ = fs.readAlloc(a, d, \"x\", .{{ .source = .@\"{s}\", .max_bytes = 10 }});\n}}\n",
                .{tag},
            );
            defer a.free(q_src);
            try expectCleanParse(a, q_src);
            var r_q = try runFsRowFixture(a, fsd, "src/aud.zig", q_src);
            defer r_q.deinit(a);
            try expectSingleFinding(&r_q, "FS-D", 3, 47, "load");
        }
        // Exact count = 1 -> 0 findings.
        {
            var r_ok = try runFsRowFixture(a, fsd_allow, "src/aud.zig", one_src);
            defer r_ok.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
        }
        // 2 hits with count = 1 -> 2nd hit reported as FS-D.
        {
            const two_src = try std.fmt.allocPrint(
                a,
                "const fs = @import(\"fsopen\");\npub fn load(a: anytype, d: anytype) void {{\n    _ = fs.readAlloc(a, d, \"x\", .{{ .source = .{s}, .max_bytes = 10 }});\n    _ = fs.openDir(a, d, \"y\", .{{ .source = .{s}, .max_bytes = 0 }});\n}}\n",
                .{ tag, tag },
            );
            defer a.free(two_src);
            try expectCleanParse(a, two_src);
            var r_over = try runFsRowFixture(a, fsd_allow, "src/aud.zig", two_src);
            defer r_over.deinit(a);
            try expectSingleFinding(&r_over, "FS-D", 4, 45, "load");
        }
        // 0 hits with count = 1 -> ZC-STALE.
        {
            const zero_src = "const fs = @import(\"fsopen\");\npub fn load(a: anytype, d: anytype) void {\n    _ = fs.readAlloc(a, d, \"x\", .{ .source = .project, .max_bytes = 10 });\n}\n";
            var r_stale = try runFsRowFixture(a, fsd_allow, "src/aud.zig", zero_src);
            defer r_stale.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_stale.findings.items.len);
            try std.testing.expectEqualStrings("ZC-STALE", r_stale.findings.items[0].row_id);
        }
    }

    // 4. Audited no-Policy link-following callee (`fsopen.statFollow`): unlisted fails, function-value
    //    and @field bypasses fail closed (not swallowed by allowlist), exact count passes, over-count
    //    fails, and 0 hits triggers ZC-STALE.
    {
        const allow_sf = [_]zc.Allow{.{
            .site = .{ .path = "src/sf.zig", .decl = "probe" },
            .name = "statFollow",
            .count = 1,
            .reason = "audited statFollow test",
            .remover = "none: test",
        }};
        var fsd_sf = fsd_live;
        fsd_sf.allow = &allow_sf;

        const sf_one =
            \\const fs = @import("fsopen");
            \\pub fn probe(a: anytype, d: anytype) void {
            \\    _ = fs.statFollow(a, d, "x");
            \\}
            \\
        ;
        try expectCleanParse(a, sf_one);

        // Unlisted -> 1 FS-D finding.
        {
            var r_unlisted = try runFsRowFixture(a, fsd, "src/sf.zig", sf_one);
            defer r_unlisted.deinit(a);
            try expectSingleFinding(&r_unlisted, "FS-D", 3, 12, "probe");
        }
        // Direct @import("fsopen").statFollow -> 1 FS-D finding.
        {
            const sf_direct =
                \\pub fn probe(a: anytype, d: anytype) void {
                \\    _ = @import("fsopen").statFollow(a, d, "x");
                \\}
                \\
            ;
            try expectCleanParse(a, sf_direct);
            var r_dir = try runFsRowFixture(a, fsd, "src/sf.zig", sf_direct);
            defer r_dir.deinit(a);
            try expectSingleFinding(&r_dir, "FS-D", 2, 27, "probe");
        }
        // Exact count = 1 -> 0 findings.
        {
            var r_ok = try runFsRowFixture(a, fsd_sf, "src/sf.zig", sf_one);
            defer r_ok.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
        }
        // Function-value bypass is NOT swallowed by the `"statFollow"` allowlist entry.
        {
            const sf_fnval =
                \\const fs = @import("fsopen");
                \\pub fn probe(a: anytype, d: anytype) void {
                \\    _ = fs.statFollow(a, d, "x");
                \\    const g = fs.statFollow;
                \\    _ = g;
                \\}
                \\
            ;
            try expectCleanParse(a, sf_fnval);
            var r_fnval = try runFsRowFixture(a, fsd_sf, "src/sf.zig", sf_fnval);
            defer r_fnval.deinit(a);
            try expectSingleFinding(&r_fnval, "FS-D", 4, 18, "probe");
        }
        // 2 hits with count = 1 -> 2nd hit reported as FS-D.
        {
            const sf_two =
                \\const fs = @import("fsopen");
                \\pub fn probe(a: anytype, d: anytype) void {
                \\    _ = fs.statFollow(a, d, "x");
                \\    _ = fs.statFollow(a, d, "y");
                \\}
                \\
            ;
            try expectCleanParse(a, sf_two);
            var r_over = try runFsRowFixture(a, fsd_sf, "src/sf.zig", sf_two);
            defer r_over.deinit(a);
            try expectSingleFinding(&r_over, "FS-D", 4, 12, "probe");
        }
        // 0 hits with count = 1 -> ZC-STALE.
        {
            const sf_zero =
                \\const fs = @import("fsopen");
                \\pub fn probe(a: anytype, d: anytype) void {
                \\    _ = fs.statNoFollow(a, d, "x");
                \\}
                \\
            ;
            var r_stale = try runFsRowFixture(a, fsd_sf, "src/sf.zig", sf_zero);
            defer r_stale.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_stale.findings.items.len);
            try std.testing.expectEqualStrings("ZC-STALE", r_stale.findings.items[0].row_id);
        }
    }
}

// ── Test 18d: `FS-N5` (`extern_gate` + D5 owner rows + B2) and `FS-N6` (`no_inline_asm`) ──

fn runExternGateFixture(
    a: std.mem.Allocator,
    fsn5_row: zc.Row,
    extra_files: []const struct { path: []const u8, src: []const u8 },
    comp_allow: []const zc.Allow,
) !zc.Report {
    var plg_dlopen = findLiveRow("PLG-DLOPEN") orelse return error.MissingPlgDlopen;
    plg_dlopen.allow = &.{};
    var plg_metal = findLiveRow("PLG-METAL-C") orelse return error.MissingPlgMetal;
    plg_metal.allow = &.{};
    const rows = [_]zc.Row{ fsn5_row, plg_dlopen, plg_metal };

    var st = try zc.rules.RunState.init(a, &rows, comp_allow);
    defer st.deinit(a);
    var r: zc.Report = .{};
    errdefer r.deinit(a);

    const Stub = struct { path: []const u8, src: []const u8 };
    const default_stubs = [_]Stub{
        .{ .path = "packages/fsopen/src/fsopen.zig", .src = "pub const CWD = 0;\n" },
        .{ .path = "src/backend/cuda_api.zig", .src = "pub const X = 0;\n" },
        .{ .path = "src/backend/registry.zig", .src = "pub const X = 0;\n" },
        .{ .path = "src/backend/backend.zig", .src = "pub const X = 0;\n" },
        .{ .path = "src/backend/metal.zig", .src = "pub extern \"c\" fn qs_buffer_create() void;\n" },
        .{ .path = "packages/quickdevice/src/observe.zig", .src = "const c_ffi = struct { pub extern \"c\" fn qd_observe(p: ?*anyopaque) c_int; };\n" },
        .{ .path = "packages/quickdevice/src/objc_pool.zig", .src = "const raw_pool = struct { extern \"c\" fn objc_autoreleasePoolPush() ?*anyopaque; };\n" },
        .{ .path = "src/plugin_boundary.zig", .src = "extern \"c\" fn dlopen(p: [*:0]const u8, f: c_int) ?*anyopaque;\n" },
    };

    for (default_stubs) |stub| {
        var overridden = false;
        for (extra_files) |ef| {
            if (std.mem.eql(u8, ef.path, stub.path)) {
                overridden = true;
                break;
            }
        }
        if (!overridden) {
            try zc.rules.checkBytes(a, stub.path, stub.src, &rows, comp_allow, &st, &r);
        }
    }
    for (extra_files) |ef| {
        try zc.rules.checkBytes(a, ef.path, ef.src, &rows, comp_allow, &st, &r);
    }
    try st.finalize(a, &rows, comp_allow, &r);
    return r;
}

test "FS-N5 extern_gate & FS-N6 no_inline_asm: catches all extern/asm forms, enforces B2 and D5 owner rows" {
    const a = std.testing.allocator;
    var fsn5 = findLiveRow("FS-N5") orelse return error.MissingFsN5Row;
    fsn5.allow = &.{};
    const fsn6 = findLiveRow("FS-N6") orelse return error.MissingFsN6Row;

    // 1. N6 red fixtures: asm volatile in fn, container-level comptime { asm }, asm inside test block,
    //    asm inside fsopen (no exemption), and asm inside scripts/ (whole-repo scope).
    const n6_bad = [_]struct { path: []const u8, src: []const u8 }{
        .{
            .path = "src/asm_fn.zig",
            .src =
            \\pub fn f() void {
            \\    asm volatile ("bl _dlopen");
            \\}
            \\
            ,
        },
        .{
            .path = "src/asm_operands.zig",
            .src =
            \\pub fn f() usize {
            \\    return asm volatile ("svc #0x80"
            \\        : [ret] "={x0}" (-> usize),
            \\        : [num] "{x16}" (@as(usize, 20)),
            \\    );
            \\}
            \\
            ,
        },
        .{
            .path = "src/asm_comptime.zig",
            .src =
            \\comptime {
            \\    asm (".globl foo");
            \\}
            \\
            ,
        },
        .{
            .path = "src/asm_in_test.zig",
            .src =
            \\test "asm inside test is caught by N6" {
            \\    asm volatile ("nop");
            \\}
            \\
            ,
        },
        .{
            .path = "packages/fsopen/src/fsopen.zig",
            .src =
            \\pub fn f() void {
            \\    asm volatile ("nop");
            \\}
            \\
            ,
        },
        .{
            .path = "scripts/tool.zig",
            .src =
            \\pub fn main() void {
            \\    asm volatile ("nop");
            \\}
            \\
            ,
        },
    };
    for (n6_bad) |c| {
        try expectCleanParse(a, c.src);
        const rows = [_]zc.Row{fsn6};
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var r: zc.Report = .{};
        defer r.deinit(a);
        try zc.rules.checkBytes(a, c.path, c.src, &rows, NO_ALLOW, &st, &r);
        try st.finalize(a, &rows, NO_ALLOW, &r);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N6", r.findings.items[0].row_id);
    }

    // 2. N5 red fixtures: every extern form outside owner files, including whole-repo scripts/ scope.
    const n5_bad = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "src/bad_n5.zig", .src = "extern \"c\" fn NSLookupSymbolInModule() void;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern \"c\" fn CFBundleLoadExecutableAndReturnError() void;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern \"c\" fn MTLCreateSystemDefaultDevice() ?*anyopaque;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern \"System\" fn x() void;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern fn x() void;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern var x: c_int;\n" },
        .{ .path = "src/bad_n5.zig", .src = "extern \"c\" const open: *const fn ([*:0]const u8, c_int) callconv(.c) c_int;\n" },
        .{
            .path = "src/bad_n5.zig",
            .src =
            \\pub fn f() void {
            \\    const p = @extern(*const fn () callconv(.c) void, .{ .name = "_dyld_lookup_and_bind" });
            \\    _ = p;
            \\}
            \\
            ,
        },
        .{
            .path = "scripts/tool.zig",
            .src = "extern \"c\" fn custom_sym() void;\n",
        },
    };
    for (n5_bad) |c| {
        try expectCleanParse(a, c.src);
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = c.path, .src = c.src }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N5", r.findings.items[0].row_id);
    }

    // Whole-repo scope: scripts/tool.zig with `extern "c" fn dlopen` triggers both FS-N5 and PLG-DLOPEN.
    {
        const s = "extern \"c\" fn dlopen(p: [*:0]const u8, f: c_int) ?*anyopaque;\n";
        try expectCleanParse(a, s);
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "scripts/tool.zig", .src = s }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N5"));
        try std.testing.expect(hasFindingId(&r, "PLG-DLOPEN"));
    }

    // Non-literal `@extern` `.name` fails closed under FS-N5 even when ZC-COMPUTED is allowlisted.
    {
        const dyn_src =
            \\pub fn f(comptime sym: []const u8) void {
            \\    const p = @extern(*const fn () callconv(.c) void, .{ .name = sym });
            \\    _ = p;
            \\}
            \\
        ;
        try expectCleanParse(a, dyn_src);
        const comp_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/dyn.zig", .decl = "f" },
            .name = "@extern",
            .count = 1,
            .reason = "test computed allow",
            .remover = "none: test",
        }};
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "src/dyn.zig", .src = dyn_src }}, &comp_allow);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N5", r.findings.items[0].row_id);
    }

    // 3. B2 red fixtures: `pub extern` and `pub const x = @extern(...)` are rejected even with a matching allow row.
    {
        var fsn5_with_row = fsn5;
        const rows_allow = [_]zc.Allow{.{
            .site = .{ .path = "src/b2.zig" },
            .name = "rmdir",
            .count = 1,
            .reason = "test row",
            .remover = "none: test",
        }};
        fsn5_with_row.allow = &rows_allow;

        const b2_cases = [_][]const u8{
            "pub extern \"c\" fn rmdir(p: [*:0]const u8) c_int;\n",
            "pub const rmdir = @extern(*const fn ([*:0]const u8) callconv(.c) c_int, .{ .name = \"rmdir\" });\n",
            "pub const rmdir = blk: { const p = @extern(*const fn ([*:0]const u8) callconv(.c) c_int, .{ .name = \"rmdir\" }); break :blk p; };\n",
        };
        for (b2_cases) |src| {
            try expectCleanParse(a, src);
            var r = try runExternGateFixture(a, fsn5_with_row, &.{.{ .path = "src/b2.zig", .src = src }}, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expect(hasFindingId(&r, "FS-N5"));
        }
    }

    // Owner row with `allow_pub = false` (plugin_boundary.zig) rejects `pub extern "c" fn dlopen`.
    {
        const pub_dlopen = "pub extern \"c\" fn dlopen(p: [*:0]const u8, f: c_int) ?*anyopaque;\n";
        try expectCleanParse(a, pub_dlopen);
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "src/plugin_boundary.zig", .src = pub_dlopen }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N5"));
    }

    // 4. D5 owner row precision: non-matching extern in owner file still needs its own row,
    //    and an unused owner row fails with ZC-STALE.
    {
        const metal_extra =
            \\pub extern "c" fn qs_buffer_create() void;
            \\extern "c" fn MTLCreateSystemDefaultDevice() ?*anyopaque;
            \\
        ;
        try expectCleanParse(a, metal_extra);
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "src/backend/metal.zig", .src = metal_extra }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N5", r.findings.items[0].row_id);
    }
    {
        const metal_empty = "pub const X = 0;\n";
        var r = try runExternGateFixture(a, fsn5, &.{.{ .path = "src/backend/metal.zig", .src = metal_empty }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("ZC-STALE", r.findings.items[0].row_id);
    }

    // Nameless allow row cannot absorb an FS-N5 hit (reports both FS-N5 and ZC-STALE).
    {
        var fsn5_nameless = fsn5;
        const nameless = [_]zc.Allow{.{
            .site = .{ .path = "src/nl.zig" },
            .name = null,
            .count = 1,
            .reason = "nameless test",
            .remover = "none: test",
        }};
        fsn5_nameless.allow = &nameless;
        var r = try runExternGateFixture(a, fsn5_nameless, &.{.{ .path = "src/nl.zig", .src = "extern \"c\" fn getpid() c_int;\n" }}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "FS-N5"));
        try std.testing.expect(hasFindingId(&r, "ZC-STALE"));
    }

    // 5. Green fixtures: owner rows (metal.zig pub qs_*, plugin_registry.zig non-pub dlopen),
    //    extern struct/union/enum, export/inline fn, extern inside test block, packages/fsopen/** exempt,
    //    and non-pub extern / local @extern with exact counted allow rows.
    {
        var fsn5_rowed = fsn5;
        const ok_allows = [_]zc.Allow{
            .{
                .site = .{ .path = "src/ok_n5.zig", .decl = "getpid" },
                .name = "getpid",
                .count = 1,
                .reason = "test allow row",
                .remover = "none: test",
            },
            .{
                .site = .{ .path = "src/ok_n5.zig", .decl = "callExtern" },
                .name = "getuid",
                .count = 1,
                .reason = "test local @extern allow row",
                .remover = "none: test",
            },
        };
        fsn5_rowed.allow = &ok_allows;

        const ok_src =
            \\const S = extern struct { x: i32 };
            \\const U = extern union { a: i32, b: f32 };
            \\const E = enum(c_int) { a = 0 };
            \\export fn exportedFn() void {}
            \\inline fn inlineFn() void {}
            \\extern "c" fn getpid() c_int;
            \\pub fn callExtern() c_int {
            \\    const p = @extern(*const fn () callconv(.c) c_int, .{ .name = "getuid" });
            \\    return getpid() + p();
            \\}
            \\test "extern inside test is ignored by FS-N5" {
            \\    const T = struct {
            \\        extern "c" fn mkfifo(p: [*:0]const u8, m: u32) c_int;
            \\    };
            \\    _ = T.mkfifo;
            \\}
            \\
        ;
        const fsopen_test_src =
            \\extern "c" fn openat(dirfd: c_int, p: [*:0]const u8, flags: c_int) c_int;
            \\pub const OK = openat;
            \\
        ;
        try expectCleanParse(a, ok_src);
        try expectCleanParse(a, fsopen_test_src);
        var r = try runExternGateFixture(
            a,
            fsn5_rowed,
            &.{
                .{ .path = "src/ok_n5.zig", .src = ok_src },
                .{ .path = "packages/fsopen/src/tests.zig", .src = fsopen_test_src },
            },
            NO_ALLOW,
        );
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
}

// ── Test 18: ENV-Z (ENV-1a, ENV-1b, ENV-2, ENV-3, ENV-4) V6 fixtures against production table rows ──

fn findTableRow(comptime id: []const u8) zc.Row {
    return comptime blk: {
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, id)) break :blk row;
        }
        @compileError("missing table.zig row: " ++ id);
    };
}

fn checkWithEnvRows(
    a: std.mem.Allocator,
    rows: []const zc.Row,
    rel_path: []const u8,
    src: []const u8,
) !zc.Report {
    var st = try zc.rules.RunState.init(a, rows, NO_ALLOW);
    defer st.deinit(a);
    var r: zc.Report = .{};
    errdefer r.deinit(a);
    try zc.rules.checkBytes(a, rel_path, src, rows, NO_ALLOW, &st, &r);
    try st.finalize(a, rows, NO_ALLOW, &r);
    return r;
}

test "ENV-Z V6: ENV-1a, ENV-1b, ENV-2, ENV-3, ENV-4 catch every env read/write/lookup/plugin/registry-path bypass outside owners and pass inside owners" {
    const a = std.testing.allocator;
    // Strip allowlist entries so fixtures test pure owner enforcement of the production rows.
    var env1a = findTableRow("ENV-1a");
    env1a.allow = &.{};
    var env1b = findTableRow("ENV-1b");
    env1b.allow = &.{};
    var env2 = findTableRow("ENV-2");
    env2.allow = &.{};
    var env3 = findTableRow("ENV-3");
    env3.allow = &.{};
    var env4 = findTableRow("ENV-4");
    env4.allow = &.{};

    const env1a_only = [_]zc.Row{env1a};
    const env1b_only = [_]zc.Row{env1b};
    const env2_only = [_]zc.Row{env2};
    const env3_only = [_]zc.Row{env3};
    const env4_only = [_]zc.Row{env4};

    // V6.1: std.c.getenv outside ENV-1a owners (including tools.zig and CLI mains!) -> ENV-1a hit; inside qsenv -> PASS.
    {
        const src = "const std = @import(\"std\");\npub fn f() ?[*:0]const u8 { return std.c." ++ "get" ++ "env" ++ "(\"FOO\"); }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1a_only, "src/ops.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1a"));

        // S1: spawn helper and CLI mains cannot call std.c.getenv either.
        var r_tools = try checkWithEnvRows(a, &env1a_only, "packages/quickpack/src/tools.zig", src);
        defer r_tools.deinit(a);
        try std.testing.expect(hasFindingId(&r_tools, "ENV-1a"));

        var r_qpk_main = try checkWithEnvRows(a, &env1a_only, "packages/quickpack/src/main.zig", src);
        defer r_qpk_main.deinit(a);
        try std.testing.expect(hasFindingId(&r_qpk_main, "ENV-1a"));

        var r_ok = try checkWithEnvRows(a, &env1a_only, "packages/qsenv/src/qsenv.zig", src);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "ENV-1a"));
    }

    // V6.2: std.posix.getenv outside owners -> ENV-1a hit.
    {
        const src = "const std = @import(\"std\");\npub fn f() ?[]const u8 { return std.posix." ++ "get" ++ "env" ++ "(\"FOO\"); }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1a_only, "src/pool.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1a"));
    }

    // V6.3: @field(std.c, "getenv") outside owners -> ENV-1a AND ENV-3 hit.
    {
        const src = "const std = @import(\"std\");\npub fn f() ?[*:0]const u8 { return @field(std.c, \"" ++ "get" ++ "env" ++ "\")(\"FOO\"); }\n";
        try expectCleanParse(a, src);
        var r1 = try checkWithEnvRows(a, &env1a_only, "src/types.zig", src);
        defer r1.deinit(a);
        try std.testing.expect(hasFindingId(&r1, "ENV-1a"));

        var r3 = try checkWithEnvRows(a, &env3_only, "src/types.zig", src);
        defer r3.deinit(a);
        try std.testing.expect(hasFindingId(&r3, "ENV-3"));
    }

    // V6.4: Environ.Map parameter outside ENV-1b owners -> ENV-1b hit; inside qpk main.zig / tools.zig -> PASS.
    {
        const src = "const std = @import(\"std\");\npub fn f(m: *const std.process." ++ "Env" ++ "iron" ++ ".Map) void { _ = m; }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1b_only, "packages/quickdevice/src/probe.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1b"));

        var r_ok = try checkWithEnvRows(a, &env1b_only, "packages/quickpack/src/main.zig", src);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "ENV-1b"));

        var r_tools = try checkWithEnvRows(a, &env1b_only, "packages/quickpack/src/tools.zig", src);
        defer r_tools.deinit(a);
        try std.testing.expect(!hasFindingId(&r_tools, "ENV-1b"));
    }

    // V6.5: extern "c" fn setenv (including inside a test block, include_tests=true) -> ENV-1a hit.
    {
        const src = "extern \"c\" fn " ++ "set" ++ "env" ++ "(n: [*:0]const u8, v: [*:0]const u8, o: c_int) c_int;\ntest \"t\" { _ = " ++ "set" ++ "env" ++ "(\"A\", \"1\", 1); }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1a_only, "packages/quickdevice/src/tests.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1a"));
    }

    // V6.6: secure_getenv outside owners -> ENV-1a hit.
    {
        const src = "extern \"c\" fn " ++ "secure_get" ++ "env" ++ "(n: [*:0]const u8) ?[*:0]const u8;\npub fn f() ?[*:0]const u8 { return " ++ "secure_get" ++ "env" ++ "(\"A\"); }\n";
        try expectCleanParse(a, src);
        var r_bad = try checkWithEnvRows(a, &env1a_only, "src/ops.zig", src);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "ENV-1a"));
    }

    // V6.7: @extern(..., .{ .name = "getenv" }) outside owners -> ENV-1a AND ENV-3 hit.
    {
        const src = "pub fn f() *const anyopaque { return @extern(*const anyopaque, .{ .name = \"" ++ "get" ++ "env" ++ "\" }); }\n";
        try expectCleanParse(a, src);
        var r1 = try checkWithEnvRows(a, &env1a_only, "src/ops.zig", src);
        defer r1.deinit(a);
        try std.testing.expect(hasFindingId(&r1, "ENV-1a"));

        var r3 = try checkWithEnvRows(a, &env3_only, "src/ops.zig", src);
        defer r3.deinit(a);
        try std.testing.expect(hasFindingId(&r3, "ENV-3"));
    }

    // V6.8: "getenv" passed to dlsym and "/proc/self/environ" outside owners -> ENV-3 hit; inside qsenv owner -> PASS.
    {
        const src_dlsym = "pub fn f(h: anytype) void { _ = h.lookup(usize, \"" ++ "get" ++ "env" ++ "\"); }\n";
        try expectCleanParse(a, src_dlsym);
        var r_dlsym = try checkWithEnvRows(a, &env3_only, "src/ops.zig", src_dlsym);
        defer r_dlsym.deinit(a);
        try std.testing.expect(hasFindingId(&r_dlsym, "ENV-3"));

        var r_owner = try checkWithEnvRows(a, &env3_only, "packages/qsenv/src/qsenv.zig", src_dlsym);
        defer r_owner.deinit(a);
        try std.testing.expect(!hasFindingId(&r_owner, "ENV-3"));

        const src_proc = "pub const p = \"/proc/self/" ++ "env" ++ "iron" ++ "\";\n";
        try expectCleanParse(a, src_proc);
        var r_proc = try checkWithEnvRows(a, &env3_only, "packages/quickdevice/src/probe.zig", src_proc);
        defer r_proc.deinit(a);
        try std.testing.expect(hasFindingId(&r_proc, "ENV-3"));
    }

    // V6.9: qsenv forbidden in src/backend/ and packages/backends/, allowed in src/config.zig.
    {
        const src_qsenv = "const e = @import(\"" ++ "qs" ++ "env" ++ "\");\npub fn f() void { _ = e; }\n";
        try expectCleanParse(a, src_qsenv);
        var r_be = try checkWithEnvRows(a, &env2_only, "src/backend/metal.zig", src_qsenv);
        defer r_be.deinit(a);
        try std.testing.expect(hasFindingId(&r_be, "ENV-2"));

        var r_pkg_be = try checkWithEnvRows(a, &env2_only, "packages/backends/cuda/src/root.zig", src_qsenv);
        defer r_pkg_be.deinit(a);
        try std.testing.expect(hasFindingId(&r_pkg_be, "ENV-2"));

        var r_cfg = try checkWithEnvRows(a, &env2_only, "src/config.zig", src_qsenv);
        defer r_cfg.deinit(a);
        try std.testing.expect(!hasFindingId(&r_cfg, "ENV-2"));
    }

    // V6.10 (ENV-4): setBackendSearchPath and g_backend_search_path forbidden everywhere in src/.
    {
        const src_setter = "pub fn f(r: anytype) void { r." ++ "setBackend" ++ "SearchPath" ++ "(null); }\n";
        try expectCleanParse(a, src_setter);
        var r_reg = try checkWithEnvRows(a, &env4_only, "src/backend/registry.zig", src_setter);
        defer r_reg.deinit(a);
        try std.testing.expect(hasFindingId(&r_reg, "ENV-4"));

        const src_global = "var " ++ "g_backend_" ++ "search_path" ++ ": ?[]const u8 = null;\npub fn f() ?[]const u8 { return " ++ "g_backend_" ++ "search_path" ++ "; }\n";
        try expectCleanParse(a, src_global);
        var r_cfg_g = try checkWithEnvRows(a, &env4_only, "src/config.zig", src_global);
        defer r_cfg_g.deinit(a);
        try std.testing.expect(hasFindingId(&r_cfg_g, "ENV-4"));

        const src_clean = "pub fn f(c: anytype) !?[]const u8 { return c.backendSearchPath(); }\n";
        try expectCleanParse(a, src_clean);
        var r_ok = try checkWithEnvRows(a, &env4_only, "src/backend/registry.zig", src_clean);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "ENV-4"));
    }

    // V6.11 (ENV-1a): Zig 0.17 std.Io.Threaded.environString and std.process.Environ.getPosix
    // forbidden outside ENV-1a owners (e.g. quickpack runner.zig) and allowed inside qsenv.
    {
        const src_io_env = "const std = @import(\"std\");\npub fn f() ?[:0]const u8 { return std.Io.Threaded.global_single_threaded." ++ "env" ++ "ironString" ++ "(\"HOME\"); }\n";
        try expectCleanParse(a, src_io_env);
        var r_runner = try checkWithEnvRows(a, &env1a_only, "packages/quickpack/src/runner.zig", src_io_env);
        defer r_runner.deinit(a);
        try std.testing.expect(hasFindingId(&r_runner, "ENV-1a"));

        var r_qsenv = try checkWithEnvRows(a, &env1a_only, "packages/qsenv/src/qsenv.zig", src_io_env);
        defer r_qsenv.deinit(a);
        try std.testing.expect(!hasFindingId(&r_qsenv, "ENV-1a"));

        const src_get_posix = "pub fn f(e: anytype) ?[:0]const u8 { return e." ++ "get" ++ "Posix" ++ "(\"HOME\"); }\n";
        try expectCleanParse(a, src_get_posix);
        var r_posix = try checkWithEnvRows(a, &env1a_only, "src/ops.zig", src_get_posix);
        defer r_posix.deinit(a);
        try std.testing.expect(hasFindingId(&r_posix, "ENV-1a"));
    }
}

test "live row ENV-3 (D2): comptime qsenv.TABLE names confine non-POSIX env literals to qsenv while os_standard HOME passes" {
    const a = std.testing.allocator;
    // QPK-BOUNDARY-1 is deleted and subsumed by ENV-3.
    try std.testing.expect(findLiveRow("QPK-BOUNDARY-1") == null);

    var env3 = findLiveRow("ENV-3") orelse return error.MissingEnv3Row;
    env3.allow = &.{};
    const single = [_]zc.Row{env3};

    // Owner (`packages/qsenv/src/qsenv.zig`) passes; non-owner literal `"QPK_DEVICE"` (including
    // hex-escaped) fails ENV-3; `os_standard` `"HOME"` passes outside qsenv.
    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    var r: zc.Report = .{};
    defer r.deinit(a);
    try zc.rules.checkBytes(
        a,
        "packages/qsenv/src/qsenv.zig",
        "pub const X = \"\\x51PK_DEVICE\";\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "packages/qsenv/src/tests.zig",
        "pub const Y = \"\\x51PK_ENDPOINT\";\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "packages/quickpack/src/runner.zig",
        "pub fn okHome() []const u8 { return \"HOME\"; }\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "packages/quickpack/src/runner.zig",
        "pub fn bad() []const u8 { return \"\\x51PK_DEVICE\"; }\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try st.finalize(a, &single, NO_ALLOW, &r);
    try expectSingleFinding(&r, "ENV-3", 1, 34, "bad");
}

test "live rows CAP-1 and CAP-2: confine capability rules and qd_observe to declared owners (runner.zig excluded)" {
    const a = std.testing.allocator;
    const cap1 = findLiveRow("CAP-1") orelse return error.MissingCap1Row;
    const cap2 = findLiveRow("CAP-2") orelse return error.MissingCap2Row;

    // CAP-1: packages/quickpack/src/runner.zig is NOT an owner (avoids clash with QD-PROBE-1).
    {
        const single = [_]zc.Row{cap1};
        var r_bad = try zc.checkSource(
            a,
            "packages/quickpack/src/runner.zig",
            "pub fn bad(c: anytype, o: anytype) bool { return c.naxEligible(o); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "CAP-1"));

        var r_ok = try zc.checkSource(
            a,
            "packages/quickdevice/src/probe.zig",
            "pub fn ok(c: anytype, o: anytype) bool { return c.naxEligible(o); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "CAP-1"));
    }

    // CAP-2: random core files cannot call qd_observe / observeDevice directly.
    {
        const single = [_]zc.Row{cap2};
        var r_bad = try zc.checkSource(
            a,
            "src/device.zig",
            "pub fn bad(o: anytype, d: *anyopaque) void { _ = o.observeDevice(d); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "CAP-2"));

        var r_ok = try zc.checkSource(
            a,
            "src/backend/metal.zig",
            "pub fn ok(o: anytype, d: *anyopaque) void { _ = o.observeDevice(d); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "CAP-2"));
    }
}

test "live row MU-1: rejects Metal/kernel source embeds in src/ while allowing non-Metal .tsv/.cu embeds" {
    const a = std.testing.allocator;
    var mu1 = findLiveRow("MU-1") orelse return error.MissingMu1Row;
    mu1.allow = &.{};
    const single = [_]zc.Row{mu1};

    var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
    defer st.deinit(a);
    var r: zc.Report = .{};
    defer r.deinit(a);

    // Owner (`src/metal_units.zig`) passes for `.metal`.
    try zc.rules.checkBytes(
        a,
        "src/metal_units.zig",
        "pub const OK = @" ++ "embedFile(\"unit.metal\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    // Non-Metal data (`.tsv`) and CUDA (`.cu`) pass outside `metal_units.zig`.
    try zc.rules.checkBytes(
        a,
        "src/mlx_compat/dtype_rules.zig",
        "const table = @" ++ "embedFile(\"dtype_rules.tsv\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try zc.rules.checkBytes(
        a,
        "src/ops.zig",
        "pub const CUDA_SRC = @" ++ "embedFile(\"cuda/rmsnorm.cu\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    // Metal source (`.metal`) outside `metal_units.zig` fails `MU-1`.
    try zc.rules.checkBytes(
        a,
        "src/ops.zig",
        "pub const BAD = @" ++ "embedFile(\"rogue.metal\");\n",
        &single,
        NO_ALLOW,
        &st,
        &r,
    );
    try st.finalize(a, &single, NO_ALLOW, &r);
    try expectSingleFinding(&r, "MU-1", 1, 17, "BAD");
}

test "CODEC-1: fn_decls_only confines CPU codec twin declarations to their owners while allowing callers and re-exports" {
    const a = std.testing.allocator;
    const codec1 = findLiveRow("CODEC-1") orelse return error.MissingRow;
    const single = [_]zc.Row{codec1};

    // Duplicate `fn` outside owner is rejected.
    var r_bad = try zc.checkSource(
        a,
        "src/ops.zig",
        "fn encodeE2M1(v: f32) u4 { _ = v; return 0; }\n",
        &single,
        NO_ALLOW,
    );
    defer r_bad.deinit(a);
    try std.testing.expect(hasFindingId(&r_bad, "CODEC-1"));

    // Calling or re-exporting from a non-owner is allowed.
    var r_call = try zc.checkSource(
        a,
        "src/ops.zig",
        "pub const f32ToBf16 = @import(\"quickformats\").f32ToBf16;\n" ++
            "pub fn ok(x: f32) u16 { return f32ToBf16(x); }\n",
        &single,
        NO_ALLOW,
    );
    defer r_call.deinit(a);
    try std.testing.expect(!hasFindingId(&r_call, "CODEC-1"));

    // Defining inside the owner file is allowed.
    var r_own = try zc.checkSource(
        a,
        "packages/quickformats/src/codecs/common.zig",
        "pub inline fn ftzF32(v: f32) f32 { return v; }\n",
        &single,
        NO_ALLOW,
    );
    defer r_own.deinit(a);
    try std.testing.expect(!hasFindingId(&r_own, "CODEC-1"));
}

test "resolved_graph (#962): checkAllAllocationFailures has no double free or leak" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(io, .{ .sub_path = "a.zig", .data = "pub const b = @import(\"b.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "b.zig", .data = "pub const x = 1;\n" });

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);
    const p_a = try std.fs.path.join(a, &.{ root_abs, "a.zig" });
    defer a.free(p_a);
    const manifest = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}\n", .{p_a});
    defer a.free(manifest);

    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, io_arg: std.Io, bytes: []const u8) !void {
            var report = try zc.resolved_graph.checkManifestBytes(alloc, io_arg, "test.tsv", bytes);
            defer report.deinit(alloc);
        }
    };
    try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ io, manifest });
}

test "ast.collectNameTokens (#962): checkAllAllocationFailures has no leak across all 4 append sites" {
    const a = std.testing.allocator;
    const Scenario = struct {
        fn run(alloc: std.mem.Allocator, parsed: *const std.zig.Ast) !void {
            var toks = try zc.ast.collectNameTokens(alloc, parsed);
            defer {
                for (toks.items) |nt| alloc.free(nt.name);
                toks.deinit(alloc);
            }
        }
    };

    // Dedicated inputs so each of the 4 append sites in ast.zig (:661 struct-init, :671 array-init,
    // :693 identifier loop, :714 direct builtin string arg) crosses an ArrayList growth boundary.
    const cases = [_][:0]const u8{
        // Struct-init fields (ast.zig:661) + identifiers (:693):
        \\pub const b0 = @extern(*u8, .{ .a = "s0", .b = "s1", .c = "s2", .d = "s3", .e = "s4", .f = "s5", .g = "s6", .h = "s7", .i = "s8", .j = "s9" });
        \\
        ,
        // Array-init elements (ast.zig:671): 18 string elements guarantee growth inside the array-init loop.
        \\pub const G = @Struct(.auto, null, &.{
        \\    "f0", "f1", "f2", "f3", "f4", "f5", "f6", "f7", "f8",
        \\    "f9", "f10", "f11", "f12", "f13", "f14", "f15", "f16", "f17",
        \\}, &.{}, &.{});
        \\
        ,
        // Direct builtin string args (ast.zig:714): 18 @import args guarantee growth inside CollectHooks.enter.
        \\comptime {
        \\    _ = @import("m0"); _ = @import("m1"); _ = @import("m2"); _ = @import("m3");
        \\    _ = @import("m4"); _ = @import("m5"); _ = @import("m6"); _ = @import("m7");
        \\    _ = @import("m8"); _ = @import("m9"); _ = @import("m10"); _ = @import("m11");
        \\    _ = @import("m12"); _ = @import("m13"); _ = @import("m14"); _ = @import("m15");
        \\    _ = @import("m16"); _ = @import("m17");
        \\}
        \\
    };

    for (cases) |src| {
        var tree = try std.zig.Ast.parse(a, src, .{ .mode = .zig });
        defer tree.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), tree.errors.len);
        try std.testing.checkAllAllocationFailures(a, Scenario.run, .{&tree});
    }
}

test "live rows QD-RECIPE-1 and QD-RECIPE-2 (#826): single recipe YAML parser owner in recipes.zig" {
    const a = std.testing.allocator;
    const qd_r1 = findLiveRow("QD-RECIPE-1") orelse return error.MissingRow;
    const qd_r2 = findLiveRow("QD-RECIPE-2") orelse return error.MissingRow;

    // QD-RECIPE-1: refuses recipe/target parser helpers outside recipes.zig/devmatch.zig
    // (including inside c_abi.zig:implMatchYaml for anything other than parseMatchYamlBuffer).
    {
        const single = [_]zc.Row{qd_r1};
        const cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickdevice/src/c_abi.zig", .src = "fn implMatchYaml(a: anytype, s: []const u8) !void { _ = try matcher.parseTargetSpecFromYaml(a, s); }\n" },
            .{ .path = "packages/quickdevice/src/c_abi.zig", .src = "fn implMatchYaml(a: anytype, s: []const u8) !void { _ = try devmatch.parseTargetYaml(a, s); }\n" },
            .{ .path = "packages/quickdevice/src/matcher.zig", .src = "pub fn parseTargetSpecFromYaml(a: anytype, s: []const u8) !void { _ = a; _ = s; }\n" },
            .{ .path = "packages/quickserve/src/recipes.zig", .src = "pub fn bad(a: anytype, s: []const u8) !void { _ = try devmatch.parseTargetMap(a, s); }\n" },
            .{ .path = "src/server.zig", .src = "pub fn bad(a: anytype, s: []const u8) !void { _ = try recipes.parseSchema2RecipeBytes(a, s, null, 0, null); }\n" },
        };
        for (cases) |tc| {
            var r_bad = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
            defer r_bad.deinit(a);
            try std.testing.expect(hasFindingId(&r_bad, "QD-RECIPE-1"));
        }

        // Allowed: c_abi.zig:implMatchYaml calling recipes_mod.parseMatchYamlBuffer once.
        var r_cabi_ok = try zc.checkSource(
            a,
            "packages/quickdevice/src/c_abi.zig",
            "fn implMatchYaml(a: anytype, s: []const u8) !void { _ = try recipes_mod.parseMatchYamlBuffer(a, s); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_cabi_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_cabi_ok, "QD-RECIPE-1"));

        // Allowed: packages/quickdevice/src/recipes.zig owner.
        var r_own = try zc.checkSource(
            a,
            "packages/quickdevice/src/recipes.zig",
            "pub fn ok(a: anytype, m: anytype) !void { _ = try devmatch.parseTargetMap(a, m); }\n",
            &single,
            NO_ALLOW,
        );
        defer r_own.deinit(a);
        try std.testing.expect(!hasFindingId(&r_own, "QD-RECIPE-1"));
    }

    // QD-RECIPE-2: refuses planting a brand-new YAML recipe parser (reading `recipe` / `recipe:` /
    // `recipe.schema` / `recipe.extends` / `recipe.name`) anywhere outside recipes.zig.
    {
        const single = [_]zc.Row{qd_r2};
        const bad_sources = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickserve/src/rogue_recipe.zig", .src = "pub fn parse(root: anytype) bool { return root.get(\"recipe\") != null; }\n" },
            .{ .path = "packages/quickdevice/src/c_abi.zig", .src = "pub fn scan(raw: []const u8) bool { return std.mem.indexOf(u8, raw, \"recipe:\") != null; }\n" },
            .{ .path = "src/rogue_recipe.zig", .src = "pub fn check(v: anytype) !i64 { return v.asInt(i64, \"recipe.schema\", null); }\n" },
            .{ .path = "packages/quickpack/src/rogue.zig", .src = "pub fn ext(v: anytype) ![]const u8 { return v.asString(\"recipe.extends\", null); }\n" },
            .{ .path = "packages/quickdevice/src/matcher.zig", .src = "pub fn nm(v: anytype) ![]const u8 { return v.asString(\"recipe.name\", null); }\n" },
        };
        for (bad_sources) |tc| {
            var r_bad = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
            defer r_bad.deinit(a);
            try std.testing.expect(hasFindingId(&r_bad, "QD-RECIPE-2"));
        }

        // Allowed inside owner packages/quickdevice/src/recipes.zig.
        var r_own = try zc.checkSource(
            a,
            "packages/quickdevice/src/recipes.zig",
            "pub fn ok(root: anytype) bool { return root.get(\"recipe\") != null; }\n",
            &single,
            NO_ALLOW,
        );
        defer r_own.deinit(a);
        try std.testing.expect(!hasFindingId(&r_own, "QD-RECIPE-2"));
    }
}

// ── Test 19: QP-OR-1 and QP-OR-2 (qpk optional-read enforcement) ──

test "QP-OR-1: catches every errno-level and domain absent marker in packages/quickpack/src/ and passes fsopen optional reads" {
    const a = std.testing.allocator;
    var qpor1 = findLiveRow("QP-OR-1") orelse return error.MissingQpOr1Row;
    try std.testing.expectEqual(@as(usize, 1), qpor1.scope.len);
    try std.testing.expectEqualStrings("packages/quickpack/src/", qpor1.scope[0]);
    try std.testing.expect(!qpor1.include_tests);
    qpor1.allow = &.{};
    const single = [_]zc.Row{qpor1};

    const markers = [_][]const u8{
        "FileNotFound",
        "NotFound",
        "NotDir",
        "NotInstalled",
        "ManifestNotFound",
        "LockfileNotFound",
        "RecipeNotFound",
        "DeviceProfileNotFound",
        "VersionNotInstalled",
        "NoPreviousInstallation",
        "PackageNotInstalled",
        "MissingActiveGeneration",
    };

    // Every single required absent marker triggers QP-OR-1 at exact line:col + decl.
    for (markers) |marker| {
        const src = try std.fmt.allocPrint(
            a,
            "pub fn probe(e: anyerror) bool {{\n    return e == error.{s};\n}}\n",
            .{marker},
        );
        defer a.free(src);
        try expectCleanParse(a, src);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", src, &single, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QP-OR-1", 2, 23, "probe");
    }

    // Quoted identifier and literal @field bypasses are caught.
    {
        const quoted = "pub fn probe(e: anyerror) bool {\n    return e == error.@\"NotFound\";\n}\n";
        try expectCleanParse(a, quoted);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", quoted, &single, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QP-OR-1", 2, 23, "probe");
    }
    {
        const at_field = "pub fn probe(E: type) anyerror {\n    return @field(E, \"FileNotFound\");\n}\n";
        try expectCleanParse(a, at_field);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", at_field, &single, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QP-OR-1", 2, 22, "probe");
    }

    // String-literal error-name comparison bypasses (e.g. `@errorName(err)` vs `"NotFound"`) are caught by QP-OR-1S.
    {
        const qpor1s = findLiveRow("QP-OR-1S") orelse return error.MissingQpOr1SRow;
        try std.testing.expectEqual(@as(usize, 1), qpor1s.scope.len);
        try std.testing.expectEqualStrings("packages/quickpack/src/", qpor1s.scope[0]);
        try std.testing.expect(!qpor1s.include_tests);
        try std.testing.expectEqual(@as(usize, 0), qpor1s.allow.len);
        const s_single = [_]zc.Row{qpor1s};

        const exact_bypass =
            "const std = @import(\"std\");\n" ++
            "pub fn probeD(err: anyerror) bool {\n" ++
            "    return std.mem.eql(u8, @errorName(err), \"NotFound\");\n" ++
            "}\n";
        try expectCleanParse(a, exact_bypass);
        var r_exact = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", exact_bypass, &s_single, NO_ALLOW);
        defer r_exact.deinit(a);
        try expectSingleFinding(&r_exact, "QP-OR-1S", 3, 45, "probeD");

        for (markers) |marker| {
            const src = try std.fmt.allocPrint(
                a,
                "const std = @import(\"std\");\npub fn probeS(err: anyerror) bool {{\n    return std.mem.eql(u8, @errorName(err), \"{s}\");\n}}\n",
                .{marker},
            );
            defer a.free(src);
            try expectCleanParse(a, src);
            var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", src, &s_single, NO_ALLOW);
            defer r.deinit(a);
            try expectSingleFinding(&r, "QP-OR-1S", 3, 45, "probeS");
        }

        // Test blocks are skipped (`include_tests = false`), and unrelated strings pass.
        const s_green =
            "const std = @import(\"std\");\n" ++
            "pub fn ok(err: anyerror) bool {\n" ++
            "    return std.mem.eql(u8, @errorName(err), \"OtherError\");\n" ++
            "}\n" ++
            "test \"string ok in test\" {\n" ++
            "    _ = \"NotFound\";\n" ++
            "}\n";
        try expectCleanParse(a, s_green);
        var r_g = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", s_green, &s_single, NO_ALLOW);
        defer r_g.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_g.findings.items.len);
    }

    // Green fixture: legitimate fsopen.readOptional / statOptional callers produce 0 findings.
    {
        const green =
            \\const fsopen = @import("fsopen");
            \\pub fn loadManifest(a: anytype, fd: anytype) !?[]u8 {
            \\    if (try fsopen.statOptional(a, fd, "quickpack.yaml", .{ .source = .project, .max_bytes = 0 }, .file) == null) {
            \\        return null;
            \\    }
            \\    return try fsopen.readOptional(a, fd, "quickpack.yaml", .{ .source = .project, .max_bytes = 4096 });
            \\}
            \\test "test block skipped" {
            \\    const e = error.FileNotFound;
            \\    _ = e;
            \\}
            \\
        ;
        try expectCleanParse(a, green);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", green, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // Violation AFTER a test block is still caught.
    {
        const after_test =
            \\test "ok in test" {
            \\    _ = error.NotFound;
            \\}
            \\pub fn leaked() anyerror {
            \\    return error.ManifestNotFound;
            \\}
            \\
        ;
        try expectCleanParse(a, after_test);
        var r = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", after_test, &single, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QP-OR-1", 5, 18, "leaked");
    }

    // Mutation bite check: with QP-OR-1 disabled (empty rows), planted violation is missed;
    // with QP-OR-1 active, it is killed.
    {
        const planted = "pub fn mutant() anyerror { return error.LockfileNotFound; }\n";
        const no_rows: []const zc.Row = &.{};
        var r_off = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", planted, no_rows, NO_ALLOW);
        defer r_off.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_off.findings.items.len);

        var r_on = try zc.checkSource(a, "packages/quickpack/src/probe_fixture.zig", planted, &single, NO_ALLOW);
        defer r_on.deinit(a);
        try expectSingleFinding(&r_on, "QP-OR-1", 1, 41, "mutant");
    }
}

test "QP-OR-2: catches every error-dropping handler form at exact line:col and accepts error-returning handlers and cleanup catch {}" {
    const a = std.testing.allocator;
    var qpor2 = findLiveRow("QP-OR-2") orelse return error.MissingQpOr2Row;
    try std.testing.expectEqual(@as(usize, 1), qpor2.scope.len);
    try std.testing.expectEqualStrings("packages/quickpack/src/", qpor2.scope[0]);
    try std.testing.expect(!qpor2.include_tests);
    switch (qpor2.rule) {
        .no_error_dropping_handlers => |spec| {
            try std.testing.expectEqual(@as(usize, 5), spec.cleanup_callees.len);
            try std.testing.expectEqualStrings("deleteFile", spec.cleanup_callees[0]);
            try std.testing.expectEqualStrings("deleteFileDurable", spec.cleanup_callees[1]);
            try std.testing.expectEqualStrings("deleteTree", spec.cleanup_callees[2]);
            try std.testing.expectEqualStrings("close", spec.cleanup_callees[3]);
            try std.testing.expectEqualStrings("closedir", spec.cleanup_callees[4]);
        },
        else => return error.UnexpectedRuleKind,
    }
    qpor2.allow = &.{};
    const single = [_]zc.Row{qpor2};

    const RedCase = struct {
        src: []const u8,
        line: u32,
        col: u32,
        decl: []const u8,
        want_count: usize = 1,
    };

    const red_cases = [_]RedCase{
        // Value defaults: null, false, numeric literal, enum literal
        .{
            .src = "pub fn f(g: anytype) ?u8 {\n    return g() catch null;\n}\n",
            .line = 2,
            .col = 16,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) bool {\n    return g() catch false;\n}\n",
            .line = 2,
            .col = 16,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) u32 {\n    const x = g() catch 0;\n    return x;\n}\n",
            .line = 2,
            .col = 19,
            .decl = "f",
        },
        // Empty block `{}` and `|_| {}`
        .{
            .src = "pub fn f(g: anytype) void {\n    g() catch {};\n}\n",
            .line = 2,
            .col = 9,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) void {\n    g() catch |_| {};\n}\n",
            .line = 2,
            .col = 9,
            .decl = "f",
        },
        // `catch return;` (explicitly required by design §8)
        .{
            .src = "pub fn f(g: anytype) void {\n    _ = g() catch return;\n}\n",
            .line = 2,
            .col = 19,
            .decl = "f",
        },
        // `catch return null;` and `catch return false;`
        .{
            .src = "pub fn f(g: anytype) ?u8 {\n    const x = g() catch return null;\n    return x;\n}\n",
            .line = 2,
            .col = 25,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) bool {\n    const x = g() catch return false;\n    return x;\n}\n",
            .line = 2,
            .col = 25,
            .decl = "f",
        },
        // `catch continue` and `catch break`
        .{
            .src = "pub fn f(g: anytype) void {\n    while (true) {\n        _ = g() catch continue;\n    }\n}\n",
            .line = 3,
            .col = 23,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) void {\n    while (true) {\n        _ = g() catch break;\n    }\n}\n",
            .line = 3,
            .col = 23,
            .decl = "f",
        },
        // `catch |e| switch (e) { else => {} }` (explicitly required by design §8)
        .{
            .src = "pub fn f(g: anytype) void {\n    g() catch |e| switch (e) {\n        else => {},\n    };\n}\n",
            .line = 3,
            .col = 17,
            .decl = "f",
        },
        // Multiple dropping switch arms each emit a finding (count = 2)
        .{
            .src = "pub fn f(g: anytype) !?u8 {\n    return g() catch |e| switch (e) {\n        error.A => null,\n        error.B => return null,\n        else => return e,\n    };\n}\n",
            .line = 3,
            .col = 20,
            .decl = "f",
            .want_count = 2,
        },
        // Early non-error `return null;` inside a block that otherwise ends with `return e;`
        .{
            .src = "pub fn f(g: anytype) !?u8 {\n    return g() catch |e| {\n        if (e == error.A) return null;\n        return e;\n    };\n}\n",
            .line = 3,
            .col = 27,
            .decl = "f",
        },
        // Early `return;` inside a block
        .{
            .src = "pub fn f(g: anytype) !void {\n    g() catch |e| {\n        if (e == error.A) return;\n        return e;\n    };\n}\n",
            .line = 3,
            .col = 27,
            .decl = "f",
        },
        // Early `continue` and `break` inside a block
        .{
            .src = "pub fn f(g: anytype) !void {\n    while (true) {\n        g() catch |e| {\n            if (e == error.A) continue;\n            return e;\n        };\n    }\n}\n",
            .line = 4,
            .col = 31,
            .decl = "f",
        },
        .{
            .src = "pub fn f(g: anytype) !void {\n    while (true) {\n        g() catch |e| {\n            if (e == error.A) break;\n            return e;\n        };\n    }\n}\n",
            .line = 4,
            .col = 31,
            .decl = "f",
        },
        // `if` without `else` falling through inside `catch`
        .{
            .src = "pub fn f(g: anytype) !void {\n    g() catch |e| if (e != error.A) return e;\n}\n",
            .line = 2,
            .col = 9,
            .decl = "f",
        },
        // Labeled handler block breaking with value
        .{
            .src = "pub fn f(g: anytype) ?u8 {\n    const x = g() catch |e| blk: {\n        _ = e;\n        break :blk null;\n    };\n    return x;\n}\n",
            .line = 4,
            .col = 9,
            .decl = "f",
        },
        // `if (f()) |v| ... else |_| {}` (explicitly required by design §8)
        .{
            .src = "pub fn f(g: anytype) void {\n    if (g()) |v| {\n        _ = v;\n    } else |_| {}\n}\n",
            .line = 4,
            .col = 7,
            .decl = "f",
        },
        // `if (f()) |v| ... else |e| switch (e) { error.A => {}, else => return e }`
        .{
            .src = "pub fn f(g: anytype) !void {\n    if (g()) |v| {\n        _ = v;\n    } else |e| switch (e) {\n        error.A => {},\n        else => return e,\n    }\n}\n",
            .line = 5,
            .col = 20,
            .decl = "f",
        },
        // `while (it.next()) |v| ... else |_| {}`
        .{
            .src = "pub fn f(it: anytype) void {\n    while (it.next()) |v| {\n        _ = v;\n    } else |_| {}\n}\n",
            .line = 4,
            .col = 7,
            .decl = "f",
        },
        // Non-error-returning helper called inside `catch |e| return sneaky(e)` fails closed
        .{
            .src = "fn sneaky(e: anyerror) ?u8 { _ = e; return null; }\npub fn f(g: anytype) ?u8 {\n    return g() catch |e| return sneaky(e);\n}\n",
            .line = 3,
            .col = 26,
            .decl = "f",
        },
        // Cleanup exemption non-bypass: wrong rhs (`catch return;`), captured `catch |_| {}`, non-empty block, unlisted callee
        .{
            .src = "pub fn f(d: anytype) void {\n    d.deleteFile(\"x\") catch return;\n}\n",
            .line = 2,
            .col = 29,
            .decl = "f",
        },
        .{
            .src = "pub fn f(d: anytype) void {\n    d.deleteFile(\"x\") catch |_| {};\n}\n",
            .line = 2,
            .col = 23,
            .decl = "f",
        },
        .{
            .src = "pub fn f(d: anytype, log: anytype) void {\n    d.deleteFile(\"x\") catch {\n        log();\n    };\n}\n",
            .line = 2,
            .col = 23,
            .decl = "f",
        },
        .{
            .src = "pub fn f(d: anytype) void {\n    d.myCustomDelete(\"x\") catch {};\n}\n",
            .line = 2,
            .col = 27,
            .decl = "f",
        },
        // Nested dropping catch inside an error-returning outer catch is still caught (exact count = 1)
        .{
            .src = "pub fn f(g: anytype, h: anytype) !void {\n    g() catch |e| {\n        h() catch {};\n        return e;\n    };\n}\n",
            .line = 3,
            .col = 13,
            .decl = "f",
        },
    };

    for (red_cases) |c| {
        try expectCleanParse(a, c.src);
        var r = try zc.checkSource(a, "packages/quickpack/src/qpor2_fixture.zig", c.src, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(c.want_count, r.findings.items.len);
        const f = r.findings.items[0];
        try std.testing.expectEqualStrings("QP-OR-2", f.row_id);
        try std.testing.expectEqual(c.line, f.line);
        try std.testing.expectEqual(c.col, f.col);
        try std.testing.expectEqualStrings(c.decl, f.decl);
    }

    // Green fixtures: error-returning handlers, non-error if/while, inner loop control flow,
    // non-tail switches, cleanup `catch {}` calls, and `test` blocks all pass with 0 findings.
    const green =
        \\const fsopen = @import("fsopen");
        \\const OpenError = error{ PathEscape, IoFailed };
        \\fn mapFsErr(e: anyerror) OpenError {
        \\    _ = e;
        \\    return OpenError.IoFailed;
        \\}
        \\pub fn good(g: anytype, d: anytype, f: anytype, opt: ?u8, xs: []const u8, mode: enum { a, b }) !u8 {
        \\    defer d.deleteFile("tmp") catch {};
        \\    defer deleteFileDurable("tmp") catch {};
        \\    errdefer d.deleteTree("stage") catch {};
        \\    defer f.close() catch {};
        \\    defer closedir(d) catch {};
        \\    d.deleteFile("inline") catch {};
        \\
        \\    // Optional and boolean `if`/`while` are not error handlers.
        \\    if (opt) |v| {
        \\        _ = v;
        \\    } else {}
        \\    if (xs.len > 0) {} else {}
        \\    while (opt) |_| {
        \\        break;
        \\    } else {}
        \\
        \\    // Error-returning catch forms.
        \\    _ = g() catch |e| return e;
        \\    _ = g() catch return error.IoFailed;
        \\    _ = g() catch return OpenError.PathEscape;
        \\    _ = g() catch return fsopen.Error.PathEscape;
        \\    _ = g() catch |e| return mapFsErr(e);
        \\    _ = g() catch |e| {
        \\        if (e == error.OutOfMemory) return error.OutOfMemory;
        \\        return OpenError.IoFailed;
        \\    };
        \\    _ = g() catch |e| switch (e) {
        \\        error.A => return error.B,
        \\        else => return e,
        \\    };
        \\    // Inner loop `continue`/`break` and non-tail value `switch` before `return e`.
        \\    _ = g() catch |e| {
        \\        const tag = switch (mode) {
        \\            .a => 1,
        \\            .b => 2,
        \\        };
        \\        _ = tag;
        \\        for (xs) |x| {
        \\            if (x == 0) continue;
        \\            if (x == 1) break;
        \\        }
        \\        return e;
        \\    };
        \\
        \\    // Error-union `if`/`while` returning errors.
        \\    if (g()) |v| {
        \\        _ = v;
        \\    } else |e| return e;
        \\    if (g()) |v| {
        \\        _ = v;
        \\    } else |e| return switch (e) {
        \\        error.A => error.B,
        \\        else => e,
        \\    };
        \\    while (g()) |v| {
        \\        if (v == 0) break;
        \\    } else |e| return e;
        \\
        \\    // Direct return-operand catch returning errors.
        \\    if (xs.len == 1) return g() catch error.IoFailed;
        \\    if (xs.len == 2) return g() catch OpenError.IoFailed;
        \\    if (xs.len == 3) return g() catch |e| switch (e) {
        \\        error.A => error.B,
        \\        else => e,
        \\    };
        \\    return g() catch |e| blk: {
        \\        _ = e;
        \\        break :blk error.IoFailed;
        \\    };
        \\}
        \\test "test block skipped" {
        \\    const h = struct {
        \\        fn run() !void {}
        \\    }.run;
        \\    h() catch {};
        \\}
        \\
    ;
    try expectCleanParse(a, green);
    {
        var r = try zc.checkSource(a, "packages/quickpack/src/qpor2_fixture.zig", green, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // Mutation bite check: with QP-OR-2 disabled, planted violation passes; with QP-OR-2 enabled, it fails.
    {
        const planted = "pub fn mutant(g: anytype) ?u8 { return g() catch null; }\n";
        const no_rows: []const zc.Row = &.{};
        var r_off = try zc.checkSource(a, "packages/quickpack/src/qpor2_fixture.zig", planted, no_rows, NO_ALLOW);
        defer r_off.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_off.findings.items.len);

        var r_on = try zc.checkSource(a, "packages/quickpack/src/qpor2_fixture.zig", planted, &single, NO_ALLOW);
        defer r_on.deinit(a);
        try expectSingleFinding(&r_on, "QP-OR-2", 1, 44, "mutant");
    }

    // Allocation-failure leak check over `no_error_dropping_handlers`.
    {
        const Scenario = struct {
            fn run(alloc: std.mem.Allocator, rows_arg: []const zc.Row, src_arg: []const u8) !void {
                var rep = try zc.checkSource(alloc, "packages/quickpack/src/qpor2_oom.zig", src_arg, rows_arg, NO_ALLOW);
                defer rep.deinit(alloc);
            }
        };
        const oom_src =
            \\const Err = error{ A, B };
            \\fn mapE(e: anyerror) Err { _ = e; return Err.A; }
            \\pub fn f(g: anytype) !void {
            \\    g() catch |e| switch (e) {
            \\        error.A => {},
            \\        else => return mapE(e),
            \\    };
            \\    if (g()) |_| {} else |_| {}
            \\}
            \\
        ;
        try std.testing.checkAllAllocationFailures(a, Scenario.run, .{ &single, oom_src });
    }
}

test "QPK-4: Lockfile.decodeForReader is restricted to lock_reader.zig and its manifest.zig definition" {
    const a = std.testing.allocator;
    var qpk4_row: ?zc.Row = null;
    for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "QPK-4")) {
            qpk4_row = row;
            break;
        }
    }
    const row = qpk4_row orelse return error.MissingQpk4Row;
    const single = [_]zc.Row{row};

    const clean_reader =
        \\pub fn parseBytes(a: anytype, bytes: []const u8) !void {
        \\    _ = try manifest.Lockfile.decodeForReader(a, bytes);
        \\}
        \\
    ;
    const clean_manifest =
        \\pub const Lockfile = struct {
        \\    pub fn decodeForReader(a: anytype, bytes: []const u8) !void {
        \\        return decodeForReaderPolicy(a, bytes, false);
        \\    }
        \\    pub fn decodeForReaderPolicy(a: anytype, bytes: []const u8, rewrite: bool) !void {
        \\        _ = a;
        \\        _ = bytes;
        \\        _ = rewrite;
        \\    }
        \\};
        \\
    ;

    const runWithOwners = struct {
        fn check(
            alloc: std.mem.Allocator,
            manifest_src: []const u8,
            extra_path: ?[]const u8,
            extra_src: ?[]const u8,
            row_slice: []const zc.Row,
        ) !zc.Report {
            var st = try zc.rules.RunState.init(alloc, row_slice, NO_ALLOW);
            defer st.deinit(alloc);
            var rep: zc.Report = .{};
            errdefer rep.deinit(alloc);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/lock_reader.zig", clean_reader, row_slice, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(alloc, "packages/quickpack/src/manifest.zig", manifest_src, row_slice, NO_ALLOW, &st, &rep);
            if (extra_path) |ep| {
                try zc.rules.checkBytes(alloc, ep, extra_src.?, row_slice, NO_ALLOW, &st, &rep);
            }
            try st.finalize(alloc, row_slice, NO_ALLOW, &rep);
            return rep;
        }
    }.check;

    // 1. Green baseline: owner lock_reader.zig, Lockfile.decodeForReader definition in manifest.zig, and test blocks pass.
    {
        try expectCleanParse(a, clean_reader);
        try expectCleanParse(a, clean_manifest);
        const good_test =
            \\test "unit tests may call decodeForReader directly" {
            \\    _ = try manifest.Lockfile.decodeForReader(a, bytes);
            \\}
            \\
        ;
        try expectCleanParse(a, good_test);
        var r = try runWithOwners(a, clean_manifest, "packages/quickpack/src/tests.zig", good_test, &single);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Red: caller in another quickpack source file is refused.
    {
        const bad_caller =
            \\pub fn bypass(a: anytype, bytes: []const u8) !void {
            \\    _ = try manifest.Lockfile.decodeForReader(a, bytes);
            \\}
            \\
        ;
        try expectCleanParse(a, bad_caller);
        var r = try runWithOwners(a, clean_manifest, "packages/quickpack/src/graph.zig", bad_caller, &single);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QPK-4", 2, 31, "bypass");
    }

    // 3. Red: caller in another decl inside manifest.zig (outside Lockfile.decodeForReader) is refused.
    {
        const bad_manifest_decl =
            \\pub const Lockfile = struct {
            \\    pub fn decodeForReader(a: anytype, bytes: []const u8) !void {
            \\        return decodeForReaderPolicy(a, bytes, false);
            \\    }
            \\    pub fn decodeForReaderPolicy(a: anytype, bytes: []const u8, rewrite: bool) !void {
            \\        _ = a;
            \\        _ = bytes;
            \\        _ = rewrite;
            \\    }
            \\    pub fn sneaky(a: anytype, bytes: []const u8) !void {
            \\        _ = try Lockfile.decodeForReader(a, bytes);
            \\    }
            \\};
            \\
        ;
        try expectCleanParse(a, bad_manifest_decl);
        var r = try runWithOwners(a, bad_manifest_decl, null, null, &single);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QPK-4", 11, 26, "Lockfile.sneaky");
    }

    // 4. Red: caller under src/ is also refused.
    {
        const bad_src =
            \\pub fn bypassCore(a: anytype, bytes: []const u8) !void {
            \\    _ = try Lockfile.decodeForReader(a, bytes);
            \\}
            \\
        ;
        try expectCleanParse(a, bad_src);
        var r = try runWithOwners(a, clean_manifest, "src/core_lock_probe.zig", bad_src, &single);
        defer r.deinit(a);
        try expectSingleFinding(&r, "QPK-4", 2, 22, "bypassCore");
    }

    // 5. Mutation bite check: without QPK-4, planted caller passes; with QPK-4, it fails.
    {
        const planted = "pub fn mutant(a: anytype, b: []const u8) !void { _ = try manifest.Lockfile.decodeForReader(a, b); }\n";
        const no_rows: []const zc.Row = &.{};
        var r_off = try runWithOwners(a, clean_manifest, "packages/quickpack/src/graph.zig", planted, no_rows);
        defer r_off.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_off.findings.items.len);

        var r_on = try runWithOwners(a, clean_manifest, "packages/quickpack/src/graph.zig", planted, &single);
        defer r_on.deinit(a);
        try expectSingleFinding(&r_on, "QPK-4", 1, 76, "mutant");
    }
}

test "live row QD-OVERLAY-1 (#366 / #826 Proof Test 9): confine project overlay filename to probe.project_overlay_name" {
    const a = std.testing.allocator;
    const qd_ov = findLiveRow("QD-OVERLAY-1") orelse return error.MissingRow;
    try std.testing.expectEqual(@as(usize, 0), qd_ov.allow.len);
    const single = [_]zc.Row{qd_ov};

    // Refuses bare, ./, ../, relative-subpath, absolute-path, and mixed-case variants anywhere
    // outside probe.zig:project_overlay_name (including other declarations inside probe.zig).
    const bad_cases = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn bad() []const u8 { return \"quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickdevice/src/probe.zig", .src = "pub fn other() []const u8 { return \"quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickpack/src/recipe.zig", .src = "pub fn bad() []const u8 { return \"./quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn bad() []const u8 { return \"../quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickpack/src/recipe.zig", .src = "pub fn bad() []const u8 { return \"sub/quickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickserve/src/main.zig", .src = "pub fn bad() []const u8 { return \"/proj/quickdevice.yaml\"; }\n" },
        .{ .path = "src/device.zig", .src = "pub fn bad() []const u8 { return \"QuickDevice.yaml\"; }\n" },
        .{ .path = "src/device.zig", .src = "pub fn bad() []const u8 { return \"sub/QuickDevice.YAML\"; }\n" },
    };
    for (bad_cases) |tc| {
        var r_bad = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "QD-OVERLAY-1"));
    }

    // Allows non-matching filenames (.bak, prefixed basename, user overlay path, and doc prose).
    const ok_cases = [_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn ok() []const u8 { return \"quickdevice.yaml.bak\"; }\n" },
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn ok() []const u8 { return \"myquickdevice.yaml\"; }\n" },
        .{ .path = "packages/quickdevice/src/main.zig", .src = "pub fn ok() []const u8 { return \".quickdevice/device.yaml\"; }\n" },
        .{ .path = "packages/qsenv/src/qsenv.zig", .src = "pub const doc = \"loaded after `./quickdevice.yaml`.\";\n" },
        .{ .path = "packages/quickdevice/src/probe.zig", .src = "pub const project_overlay_name = \"quickdevice.yaml\";\n" },
    };
    for (ok_cases) |tc| {
        var r_ok = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "QD-OVERLAY-1"));
    }
}

test "FS-N (#965): raw std.c.madvise, std.c.MADV, and std.posix.MADV are forbidden outside packages/fsopen" {
    const a = std.testing.allocator;
    var fsn = findLiveRow("FS-N") orelse return error.MissingFsNRow;
    fsn.allow = &.{};

    const red_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(p: *anyopaque) void { _ = std.c.madvise(p, 4096, 0); }\n",
        "const std = @import(\"std\");\npub fn f() c_int { return std.c.MADV.DONTNEED; }\n",
        "const std = @import(\"std\");\npub fn f() u32 { return std.posix.MADV.WILLNEED; }\n",
    };
    for (red_cases) |src| {
        try expectCleanParse(a, src);
        var r = try runFsRowFixture(a, fsn, "src/madvise_probe.zig", src);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("FS-N", r.findings.items[0].row_id);
    }

    // Owner packages/fsopen/src/fsopen.zig may still use std.posix.madvise / std.posix.MADV.
    const owner_src =
        \\const std = @import("std");
        \\pub fn f(p: []align(4096) u8) void {
        \\    std.posix.madvise(p.ptr, p.len, std.posix.MADV.DONTNEED) catch {};
        \\}
        \\
    ;
    try expectCleanParse(a, owner_src);
    var r_ok = try runFsRowFixture(a, fsn, "packages/fsopen/src/fsopen.zig", owner_src);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
}

test "CAP-3 (#858 PR 3): Apple Silicon SKU substring literal 'Ultra' is confined to capability.zig" {
    const a = std.testing.allocator;
    var cap3 = findLiveRow("CAP-3") orelse return error.MissingCap3Row;
    cap3.owners = &.{.{ .path = "packages/quickdevice/src/capability.zig" }};
    const single = [_]zc.Row{cap3};

    const bad = "const std = @import(\"std\");\npub fn tier(nm: []const u8) bool { return std.mem.indexOf(u8, nm, \"Ultra\") != null; }\n";
    try expectCleanParse(a, bad);
    var r_bad = try zc.checkSource(a, "src/mlx_nax_gemm.zig", bad, &single, NO_ALLOW);
    defer r_bad.deinit(a);
    try std.testing.expect(hasFindingId(&r_bad, "CAP-3"));

    var r_ok = try zc.checkSource(a, "packages/quickdevice/src/capability.zig", bad, &single, NO_ALLOW);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
}

test "PS-1..PS-6 (#306 Slice B): page-size, align-only page_size_min, wrap/alloc owners, and join-key prefix guards" {
    const a = std.testing.allocator;

    // PS-1 via FS-N: std.heap.pageSize() forbidden outside quickdevice/fsopen.
    {
        var fsn = findLiveRow("FS-N") orelse return error.MissingFsNRow;
        fsn.allow = &.{};
        var ps1 = findLiveRow("PS-1") orelse return error.MissingPs1Row;
        ps1.owners = &.{.{ .path = "packages/quickdevice/src/probe.zig" }};
        const pair = [_]zc.Row{ fsn, ps1 };
        const bad = "const std = @import(\"std\");\npub fn f() usize { return std.heap.pageSize(); }\n";
        try expectCleanParse(a, bad);
        var r_bad = try zc.checkSource(a, "src/bad_ps.zig", bad, &pair, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "PS-1"));

        var r_ok = try zc.checkSource(a, "packages/quickdevice/src/probe.zig", bad, &pair, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expect(!hasFindingId(&r_ok, "PS-1"));
    }

    // PS-2: page_size_min allowed only inside align(...) or .fromByteUnits(...).
    {
        const ps2 = findLiveRow("PS-2") orelse return error.MissingPs2Row;
        const single = [_]zc.Row{ps2};
        const ok_src =
            \\const std = @import("std");
            \\pub const S = struct { data: []align(std.heap.page_size_min) const u8 };
            \\pub fn allocBuf(al: std.mem.Allocator) ![]align(std.heap.page_size_min) u8 {
            \\    var local: [16]u8 align(std.heap.page_size_min) = undefined;
            \\    _ = &local;
            \\    return al.alignedAlloc(u8, .fromByteUnits(std.heap.page_size_min), 16);
            \\}
            \\
        ;
        try expectCleanParse(a, ok_src);
        var r_ok = try zc.checkSource(a, "src/ok_align.zig", ok_src, &single, NO_ALLOW);
        defer r_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

        const bad_cases = [_][]const u8{
            "const std = @import(\"std\");\npub fn f() bool { return std.heap.page_size_min < 16384; }\n",
            "const std = @import(\"std\");\npub fn f() usize { return std.heap.page_size_min; }\n",
            "const std = @import(\"std\");\npub fn f(x: usize) usize { return x + std.heap.page_size_min; }\n",
        };
        for (bad_cases) |src| {
            try expectCleanParse(a, src);
            var r_bad = try zc.checkSource(a, "src/bad_align.zig", src, &single, NO_ALLOW);
            defer r_bad.deinit(a);
            try std.testing.expect(hasFindingId(&r_bad, "PS-2"));
        }
    }

    // PS-3: APPLE_PAGE_SIZE forbidden everywhere outside types.zig (zero legacy allow entries).
    {
        var ps3 = findLiveRow("PS-3") orelse return error.MissingPs3Row;
        try std.testing.expectEqual(@as(usize, 0), ps3.allow.len);
        ps3.owners = &.{};
        ps3.allow = &.{};
        const single = [_]zc.Row{ps3};
        const bad = "pub fn f(t: anytype) usize { return t.APPLE_PAGE_SIZE; }\n";
        try expectCleanParse(a, bad);
        var r_bad = try zc.checkSource(a, "src/bad_apple_page.zig", bad, &single, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "PS-3"));
    }

    // PS-4: bufferWrapHostNoCopy has zero mlx.zig allow entries (managed payload routes through wrapHostRange).
    {
        const ps4 = findLiveRow("PS-4") orelse return error.MissingPs4Row;
        for (ps4.allow) |entry| {
            try std.testing.expect(!std.mem.eql(u8, entry.site.path, "src/mlx_compat/mlx.zig"));
        }
    }

    // PS-6: join-key prefix literals forbidden outside packages/quickdevice/src/probe.zig.
    {
        var ps6 = findLiveRow("PS-6") orelse return error.MissingPs6Row;
        ps6.owners = &.{.{ .path = "packages/quickdevice/src/probe.zig" }};
        ps6.allow = &.{};
        const single = [_]zc.Row{ps6};
        const bad_cases = [_][]const u8{
            "pub fn k() []const u8 { return \"metal:0x1234\"; }\n",
            "pub fn k() []const u8 { return \"pci:0000:01:00.0\"; }\n",
        };
        for (bad_cases) |src| {
            try expectCleanParse(a, src);
            var r_bad = try zc.checkSource(a, "src/bad_join.zig", src, &single, NO_ALLOW);
            defer r_bad.deinit(a);
            try std.testing.expect(hasFindingId(&r_bad, "PS-6"));

            var r_ok = try zc.checkSource(a, "packages/quickdevice/src/probe.zig", src, &single, NO_ALLOW);
            defer r_ok.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
        }
    }

    // #1056: OG-2 narrows src/root.zig to Context.initFromDeviceAndStream / Context.commitResidency
    // and removes ConstRingCore.create; MEM-2 confines recommended_working_set_bytes to its owners.
    {
        const og2 = findLiveRow("OG-2") orelse return error.MissingOg2Row;
        for (og2.owners) |own| {
            if (std.mem.eql(u8, own.path, "src/root.zig")) {
                try std.testing.expect(own.decl != null);
            }
            if (std.mem.eql(u8, own.path, "src/mlx_compat/mlx.zig") and own.decl != null) {
                try std.testing.expect(!std.mem.eql(u8, own.decl.?, "ConstRingCore.create"));
            }
        }
        const single_og2 = [_]zc.Row{og2};
        const bad_root = "pub fn sneaky(q: anytype, b: *anyopaque) void { q.makeBufferResident(b); }\n";
        try expectCleanParse(a, bad_root);
        var r_og2_bad = try zc.checkSource(a, "src/root.zig", bad_root, &single_og2, NO_ALLOW);
        defer r_og2_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_og2_bad, "OG-2"));

        var mem2 = findLiveRow("MEM-2") orelse return error.MissingMem2Row;
        mem2.owners = &.{.{ .path = "src/device_facts.zig" }};
        mem2.allow = &.{};
        const single_mem2 = [_]zc.Row{mem2};
        const bad_ws = "pub fn f(info: anytype) u64 { return info.recommended_working_set_bytes; }\n";
        try expectCleanParse(a, bad_ws);
        var r_mem2_bad = try zc.checkSource(a, "src/mlx_compat/mlx.zig", bad_ws, &single_mem2, NO_ALLOW);
        defer r_mem2_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_mem2_bad, "MEM-2"));

        var r_mem2_ok = try zc.checkSource(a, "src/device_facts.zig", bad_ws, &single_mem2, NO_ALLOW);
        defer r_mem2_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_mem2_ok.findings.items.len);
    }
}

test "REP-LOC-1: single-owner binding-location write fence catches writes and allows reads" {
    const a = std.testing.allocator;
    const rep = findLiveRow("REP-LOC-1") orelse return error.MissingRepLocRow;
    const single = [_]zc.Row{rep};

    const bad_cases = [_][]const u8{
        "pub fn f(b: anytype, p: ?*anyopaque) void { b.bind_buf = p; }\n",
        "pub fn f(b: anytype) void { b.offset_or_len = 64; }\n",
        "pub fn f(b: anytype) void { b.offset_or_len += 16; }\n",
        "pub fn f(b: anytype) void { b.host_lo = 1; }\n",
        "pub fn f(b: anytype) void { b.host_hi = 2; }\n",
        "pub fn f(b: anytype) void { b.span_back = 0; }\n",
        "pub fn f(b: anytype) void { b.span_len = 128; }\n",
        "pub fn f() void { const s = .{ .bind_buf = null, .offset_or_len = 0 }; _ = s; }\n",
        "pub fn f(b: anytype) usize { const p = &b.offset_or_len; return p.*; }\n",
    };
    for (bad_cases) |src| {
        try expectCleanParse(a, src);
        var r_bad = try zc.checkSource(a, "src/bad_binding_write.zig", src, &single, NO_ALLOW);
        defer r_bad.deinit(a);
        try std.testing.expect(hasFindingId(&r_bad, "REP-LOC-1"));

        var r_owner = try zc.checkSource(a, "src/replay.zig", src, &single, NO_ALLOW);
        defer r_owner.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_owner.findings.items.len);
    }

    const clean_reads =
        \\pub const Mirror = struct {
        \\    bind_buf: ?*anyopaque = null,
        \\    offset_or_len: usize = 0,
        \\    host_lo: usize = 0,
        \\    host_hi: usize = 0,
        \\    span_back: usize = 0,
        \\    span_len: usize = 0,
        \\};
        \\pub fn inspect(b: anytype, cap: ?*anyopaque) usize {
        \\    if (b.bind_buf == cap) return b.offset_or_len + b.span_len;
        \\    const span_len: usize = b.host_hi -| b.host_lo;
        \\    return span_len + b.span_back;
        \\}
        \\
    ;
    var rep_no_owner = rep;
    rep_no_owner.owners = &.{};
    const single_no_owner = [_]zc.Row{rep_no_owner};
    try expectCleanParse(a, clean_reads);
    var r_ok = try zc.checkSource(a, "src/clean_reader.zig", clean_reads, &single_no_owner, NO_ALLOW);
    defer r_ok.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);
}

test "live rows QPK-LOCK-1/2/3, QPK-TARGET-1, QD-RECIPE-1 (#953 R5/R6): ban device-profile & target-predicate routes in lock/selection files" {
    const a = std.testing.allocator;
    const qpk_lock_1 = findLiveRow("QPK-LOCK-1") orelse return error.MissingRow;
    const qpk_lock_2 = findLiveRow("QPK-LOCK-2") orelse return error.MissingRow;
    const qpk_lock_3 = findLiveRow("QPK-LOCK-3") orelse return error.MissingRow;
    const qpk_target_1 = findLiveRow("QPK-TARGET-1") orelse return error.MissingRow;
    var qd_recipe_1 = findLiveRow("QD-RECIPE-1") orelse return error.MissingRow;

    // #953 B4: manifest.zig:parseDepFromMap allow row is gone from QD-RECIPE-1.
    for (qd_recipe_1.allow) |al| {
        try std.testing.expect(!std.mem.eql(u8, al.site.path, "packages/quickpack/src/manifest.zig"));
    }
    for (qd_recipe_1.owners) |ow| {
        try std.testing.expect(!std.mem.eql(u8, ow.path, "packages/quickpack/src/manifest.zig"));
    }
    qd_recipe_1.owners = &.{};
    qd_recipe_1.allow = &.{};
    {
        const single = [_]zc.Row{qd_recipe_1};
        const planted = "pub fn parseDepFromMap(a: anytype, m: anytype) !void { _ = try parseTargetMap(a, m); }\n";
        try expectCleanParse(a, planted);
        var r = try zc.checkSource(a, "packages/quickpack/src/manifest.zig", planted, &single, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("QD-RECIPE-1", r.findings.items[0].row_id);
        try std.testing.expectEqualStrings("packages/quickpack/src/manifest.zig", r.findings.items[0].path);
    }

    const lock1_scope = [_][]const u8{
        "packages/quickpack/src/manifest.zig",
        "packages/quickpack/src/lock_reader.zig",
        "packages/quickpack/src/patch_command.zig",
        "packages/quickpack/src/fetcher.zig",
        "packages/quickpack/src/resolution.zig",
        "packages/quickpack/src/graph.zig",
        "packages/quickpack/src/lookup.zig",
    };

    // R6 negative-run matrix: every single QPK-LOCK-1 banned name must fire alone (findings.len == 1).
    const lock1_names = [_][]const u8{
        "DeviceProfile",
        "MatchProfile",
        "matchesDevice",
        "device_profile",
        "OwnedHostProbe",
        "HostProbe",
        "TargetContext",
        "resolveTargetContext",
        "probe",
        "fromDeviceProfile",
        "accepts",
        "acceptsWithEndpoint",
        "isAttestedFeature",
        "profileOsName",
        "profileArchName",
        "gpu_family",
        "chip",
        "features",
        "tags",
        "device_id",
        "vendor",
        "memory_gib",
        "attested_features",
        "matched_targets",
    };
    {
        const single = [_]zc.Row{qpk_lock_1};
        for (lock1_names) |name| {
            const planted = try std.fmt.allocPrint(a, "pub fn f(x: anytype) usize {{ return @intFromPtr(&x.{s}); }}\n", .{name});
            defer a.free(planted);
            try expectCleanParse(a, planted);
            var r = try zc.checkSource(a, "packages/quickpack/src/resolution.zig", planted, &single, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("QPK-LOCK-1", r.findings.items[0].row_id);
            try std.testing.expectEqualStrings("packages/quickpack/src/resolution.zig", r.findings.items[0].path);
        }
        // Every single file in QPK-LOCK-1 scope must fire on a single banned token.
        for (lock1_scope) |scope_path| {
            const planted = "pub fn f(x: anytype) usize { return x.features.len; }\n";
            try expectCleanParse(a, planted);
            var r = try zc.checkSource(a, scope_path, planted, &single, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("QPK-LOCK-1", r.findings.items[0].row_id);
            try std.testing.expectEqualStrings(scope_path, r.findings.items[0].path);
        }
        // Explicit route shapes (parameter, struct field, type alias, anytype field access, direct call):
        // each carries exactly ONE banned token and asserts findings.len == 1.
        const route_cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickpack/src/resolution.zig", .src = "pub fn pick(p: *const DeviceProfile) void { _ = p; }\n" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .src = "pub const Opts = struct { device_profile: usize = 0 };\n" },
            .{ .path = "packages/quickpack/src/lookup.zig", .src = "const DP = ext.DeviceProfile;\npub fn f(x: DP) void { _ = x; }\n" },
            .{ .path = "packages/quickpack/src/graph.zig", .src = "pub fn f(p: anytype) bool { return p.features.len > 0; }\n" },
            .{ .path = "packages/quickpack/src/patch_command.zig", .src = "pub fn f(t: anytype, p: anytype) bool { return devmatch.accepts(t, p); }\n" },
            .{ .path = "packages/quickpack/src/lock_reader.zig", .src = "pub fn f(p: *const OwnedHostProbe) void { _ = p; }\n" },
            .{ .path = "packages/quickpack/src/manifest.zig", .src = "pub fn f(x: anytype) []const u8 { return x.chip; }\n" },
        };
        for (route_cases) |tc| {
            try expectCleanParse(a, tc.src);
            var r = try zc.checkSource(a, tc.path, tc.src, &single, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("QPK-LOCK-1", r.findings.items[0].row_id);
            try std.testing.expectEqualStrings(tc.path, r.findings.items[0].path);
        }
    }

    // R6 negative-run matrix: QPK-LOCK-2 fires on BOTH forbidden import strings across EVERY scope file.
    {
        const single = [_]zc.Row{qpk_lock_2};
        const lock2_scope = [_][]const u8{
            "packages/quickpack/src/manifest.zig",
            "packages/quickpack/src/lock_reader.zig",
            "packages/quickpack/src/patch_command.zig",
            "packages/quickpack/src/fetcher.zig",
            "packages/quickpack/src/resolution.zig",
            "packages/quickpack/src/graph.zig",
            "packages/quickpack/src/lookup.zig",
            "packages/quickpack/src/target_triple.zig",
        };
        const lock2_strings = [_][]const u8{ "quickdevice", "recipe.zig" };
        for (lock2_scope) |scope_path| {
            for (lock2_strings) |imp| {
                const planted = try std.fmt.allocPrint(a, "const mod = @import(\"{s}\");\npub const x = mod;\n", .{imp});
                defer a.free(planted);
                try expectCleanParse(a, planted);
                var r = try zc.checkSource(a, scope_path, planted, &single, NO_ALLOW);
                defer r.deinit(a);
                try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
                try std.testing.expectEqualStrings("QPK-LOCK-2", r.findings.items[0].row_id);
                try std.testing.expectEqualStrings(scope_path, r.findings.items[0].path);
            }
        }
    }

    // R6 negative-run matrix: every single QPK-LOCK-3 banned name fires alone in recipe.zig.
    {
        const single = [_]zc.Row{qpk_lock_3};
        const lock3_names = [_][]const u8{
            "MatchProfile",
            "matchesDevice",
            "fromDeviceProfile",
            "accepts",
            "acceptsWithEndpoint",
            "isAttestedFeature",
            "profileOsName",
            "profileArchName",
            "attested_features",
            "matched_targets",
        };
        for (lock3_names) |name| {
            const planted = try std.fmt.allocPrint(a, "pub fn f(x: anytype) usize {{ return @intFromPtr(&x.{s}); }}\n", .{name});
            defer a.free(planted);
            try expectCleanParse(a, planted);
            var r = try zc.checkSource(a, "packages/quickpack/src/recipe.zig", planted, &single, NO_ALLOW);
            defer r.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
            try std.testing.expectEqualStrings("QPK-LOCK-3", r.findings.items[0].row_id);
            try std.testing.expectEqualStrings("packages/quickpack/src/recipe.zig", r.findings.items[0].path);
        }
    }

    // R6: clean triple-only selection code produces zero findings across all lock/selection files + recipe.zig.
    const lock_rows = [_]zc.Row{ qpk_lock_1, qpk_lock_2, qpk_lock_3 };
    const clean_src =
        \\pub fn select(lf: anytype, backend: []const u8, os: []const u8, arch: []const u8) ?usize {
        \\    return lf.sectionFor(.{ .backend = backend, .os = os, .arch = arch });
        \\}
        \\
    ;
    try expectCleanParse(a, clean_src);
    {
        var rep_ok: zc.Report = .{};
        defer rep_ok.deinit(a);
        var st_ok = try zc.rules.RunState.init(a, &lock_rows, NO_ALLOW);
        defer st_ok.deinit(a);
        for ([_][]const u8{
            "packages/quickpack/src/manifest.zig",
            "packages/quickpack/src/lock_reader.zig",
            "packages/quickpack/src/patch_command.zig",
            "packages/quickpack/src/fetcher.zig",
            "packages/quickpack/src/resolution.zig",
            "packages/quickpack/src/graph.zig",
            "packages/quickpack/src/lookup.zig",
            "packages/quickpack/src/target_triple.zig",
            "packages/quickpack/src/recipe.zig",
        }) |p| {
            try zc.rules.checkBytes(a, p, clean_src, &lock_rows, NO_ALLOW, &st_ok, &rep_ok);
        }
        try st_ok.finalize(a, &lock_rows, NO_ALLOW, &rep_ok);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }

    // R5 negative-run matrix: every QPK-TARGET-1 banned name fires alone outside owners and passes inside owners.
    {
        const target_rows = [_]zc.Row{qpk_target_1};
        const target_names = [_][]const u8{
            "resolveDeclarationWithEnvAlloc",
            "detectHostProbeAlloc",
            "detectHostProbeWithIoAlloc",
            "detectHostProbeForManifestAlloc",
            "detectHostProbeWithManifestAlloc",
            "profileOsName",
            "profileArchName",
            "hostOsName",
            "hostArchName",
            "effectiveTriple",
            "tripleFor",
        };
        const whole_file_owners = [_][]const u8{
            "packages/quickpack/src/target_context.zig",
            "packages/quickpack/src/target_triple.zig",
            "packages/quickpack/src/recipe.zig",
        };
        // 3 whole-file owners + 1 narrow decl owner (`lookup.zig:tripleFor`).
        try std.testing.expectEqual(@as(usize, 4), qpk_target_1.owners.len);
        const lookup_owner_src = "pub const tripleFor = target_triple.tripleFor;\n";
        try expectCleanParse(a, lookup_owner_src);
        for (target_names) |name| {
            const planted = try std.fmt.allocPrint(a, "pub fn f(x: anytype) usize {{ return @intFromPtr(&x.{s}); }}\n", .{name});
            defer a.free(planted);
            try expectCleanParse(a, planted);

            var rep: zc.Report = .{};
            defer rep.deinit(a);
            var st = try zc.rules.RunState.init(a, &target_rows, NO_ALLOW);
            defer st.deinit(a);
            for (whole_file_owners) |owner_path| {
                try zc.rules.checkBytes(a, owner_path, planted, &target_rows, NO_ALLOW, &st, &rep);
            }
            try zc.rules.checkBytes(a, "packages/quickpack/src/lookup.zig", lookup_owner_src, &target_rows, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "packages/quickpack/src/main.zig", planted, &target_rows, NO_ALLOW, &st, &rep);
            try st.finalize(a, &target_rows, NO_ALLOW, &rep);
            try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
            try std.testing.expectEqualStrings("QPK-TARGET-1", rep.findings.items[0].row_id);
            try std.testing.expectEqualStrings("packages/quickpack/src/main.zig", rep.findings.items[0].path);
        }
        // Calling `tripleFor` from a non-owner decl inside `lookup.zig` also fires QPK-TARGET-1.
        {
            const bad_lookup = "pub const tripleFor = target_triple.tripleFor;\npub fn other(x: anytype) usize { return @intFromPtr(&x.tripleFor); }\n";
            try expectCleanParse(a, bad_lookup);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            var st = try zc.rules.RunState.init(a, &target_rows, NO_ALLOW);
            defer st.deinit(a);
            for (whole_file_owners) |owner_path| {
                try zc.rules.checkBytes(a, owner_path, "pub fn ok() void {}\n", &target_rows, NO_ALLOW, &st, &rep);
            }
            try zc.rules.checkBytes(a, "packages/quickpack/src/lookup.zig", bad_lookup, &target_rows, NO_ALLOW, &st, &rep);
            try st.finalize(a, &target_rows, NO_ALLOW, &rep);
            try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
            try std.testing.expectEqualStrings("QPK-TARGET-1", rep.findings.items[0].row_id);
            try std.testing.expectEqualStrings("packages/quickpack/src/lookup.zig", rep.findings.items[0].path);
        }
    }
}

test "STDIO-1: refuses positional writers on stdout/stderr (direct, aliased, @field) and allows writerStreaming and non-stdio writers (#1075)" {
    const a = std.testing.allocator;
    const stdio_row = findLiveRow("STDIO-1") orelse return error.MissingStdio1Row;
    try std.testing.expect(stdio_row.include_tests);
    const single = [_]zc.Row{stdio_row};

    // Red cases: every positional write form on stdout/stderr must fire STDIO-1.
    const red_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = std.Io.File.stdout().writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = std.Io.File.stderr().writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) !void { try std.Io.File.stdout().writePositionalAll(io, \"hi\", 0); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) !void { _ = try std.Io.File.stderr().writePositional(io, &.{\"hi\"}, 0); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { const out = std.Io.File.stdout(); _ = out.writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { const e1 = std.Io.File.stderr(); const e2 = e1; _ = e2.writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = (std.Io.File.stderr()).writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @field(std.Io.File.stdout(), \"writer\"); }\n",
        "const std = @import(\"std\");\ntest \"t\" { var buf: [8]u8 = undefined; _ = std.Io.File.stderr().writer(undefined, &buf); }\n",
    };
    for (red_cases) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/quickserve/src/fixture.zig", src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("STDIO-1", rep.findings.items[0].row_id);
    }

    // Green cases: writerStreaming, writeStreamingAll, network stream.writer, and shadowed locals.
    const green_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = std.Io.File.stdout().writerStreaming(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, buf: []u8) void { _ = std.Io.File.stderr().writerStreaming(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io) !void { try std.Io.File.stdout().writeStreamingAll(io, \"ok\"); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, stream: anytype, buf: []u8) void { _ = stream.writer(io, buf); }\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, other: anytype, buf: []u8) void {\n    const out = std.Io.File.stdout();\n    _ = out.writeStreamingAll(io, \"a\") catch {};\n    {\n        const out2 = other;\n        _ = out2.writer(io, buf);\n    }\n}\n",
        "const std = @import(\"std\");\npub fn f(io: std.Io, other: anytype, buf: []u8) void {\n    const out = std.Io.File.stdout();\n    _ = out;\n    const S = struct { fn g(out: anytype, io2: std.Io, b2: []u8) void { _ = out.writer(io2, b2); } };\n    S.g(other, io, buf);\n}\n",
    };
    for (green_cases) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "packages/quickserve/src/fixture.zig", src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}

// ── Test 26: Rule EP-1 (error_path_coverage) trigger, binding, spread, listing, ratchet, and negative run ──

fn runEp1MultiFile(
    a: std.mem.Allocator,
    files: []const struct { path: []const u8, src: []const u8 },
    row: zc.Row,
) !zc.Report {
    const rows = [_]zc.Row{row};
    var report: zc.Report = .{};
    errdefer report.deinit(a);
    var state = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
    defer state.deinit(a);
    for (files) |f| {
        try zc.rules.checkBytes(a, f.path, f.src, &rows, NO_ALLOW, &state, &report);
    }
    try state.finalize(a, &rows, NO_ALLOW, &report);
    return report;
}

test "EP-1 trigger: allocator param, self-field allocator, nested folding, and non-triggers" {
    const a = std.testing.allocator;
    const base_row: zc.Row = .{
        .id = "EP-1-test",
        .added_by = "#962",
        .scope = &.{"pkg/src/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "pkg",
                .test_roots = &.{"pkg/src/root.zig"},
                .test_support = &.{"pkg/src/support_test.zig"},
                .uncovered = &.{},
            },
        },
    };

    const prod_src =
        \\const std = @import("std");
        \\const Allocator = std.mem.Allocator;
        \\const Err = error{Boom};
        \\pub fn direct(a: std.mem.Allocator) !void { _ = a; }
        \\pub fn aliasOpt(a: ?Allocator) Err!usize { _ = a; return 0; }
        \\pub const Holder = struct {
        \\    allocator: Allocator,
        \\    pub fn method(self: *Holder) !void { _ = self; }
        \\};
        \\pub const SelfAlias = struct {
        \\    const Self = @This();
        \\    alloc: std.mem.Allocator,
        \\    pub fn work(self: *Self) !void { _ = self; }
        \\};
        \\pub fn noError(a: Allocator) void { _ = a; }
        \\pub fn anyAlloc(a: anytype) !void { _ = a; }
        \\pub fn outerFolded(x: u8) !void {
        \\    const Hooks = struct {
        \\        fn enter(a: Allocator) !void { _ = a; }
        \\    };
        \\    _ = x;
        \\    _ = Hooks;
        \\}
        \\pub fn collectNameTokens(tree: u8) !void {
        \\    const CollectHooks = struct {
        \\        pub fn enter(a: std.mem.Allocator) !void { _ = a; }
        \\    };
        \\    _ = tree;
        \\    _ = CollectHooks;
        \\}
        \\test "fn inside test block is never a unit" {
        \\    const T = struct {
        \\        fn helper(a: Allocator) !void { _ = a; }
        \\    };
        \\    _ = T;
        \\}
        \\
    ;
    const support_src =
        \\const std = @import("std");
        \\pub fn fixtureHelper(a: std.mem.Allocator) !void { _ = a; }
        \\
    ;
    var r = try runEp1MultiFile(a, &.{
        .{ .path = "pkg/src/root.zig", .src = prod_src },
        .{ .path = "pkg/src/support_test.zig", .src = support_src },
    }, base_row);
    defer r.deinit(a);

    // Expect exactly 6 uncovered units: direct, aliasOpt, Holder.method, SelfAlias.work,
    // outerFolded, collectNameTokens (NOT noError, anyAlloc, test-block helper, or support_test.zig).
    try std.testing.expectEqual(@as(usize, 6), r.findings.items.len);
    const want = [_][]const u8{
        "direct",
        "aliasOpt",
        "Holder.method",
        "SelfAlias.work",
        "outerFolded",
        "collectNameTokens",
    };
    for (want) |w| {
        var found = false;
        for (r.findings.items) |f| {
            if (std.mem.eql(u8, f.row_id, "EP-1-test") and std.mem.eql(u8, f.decl, w)) {
                found = true;
                break;
            }
        }
        try std.testing.expect(found);
    }
}

test "EP-1 coverage & binding: callee forms, manifest clone collisions, spread, and negative mutations" {
    const a = std.testing.allocator;
    const base_row: zc.Row = .{
        .id = "EP-1-test",
        .added_by = "#962",
        .scope = &.{"pkg/src/"},
        .rule = .{
            .error_path_coverage = .{
                .package_name = "pkg",
                .test_roots = &.{"pkg/src/a.zig"},
                .uncovered = &.{},
            },
        },
    };

    // 1. Accepted forms: file-scope alias, test-local alias, direct @import("qsgate").run,
    //    unique method form, qualified form for colliding clones, pass-by-name runParse + same-file spread.
    const ok_src =
        \\const std = @import("std");
        \\const gate = @import("qsgate");
        \\pub fn leaf(a: std.mem.Allocator) !void { _ = a; }
        \\pub fn mid(a: std.mem.Allocator) !void { try leaf(a); }
        \\pub fn top(a: std.mem.Allocator) !void { try mid(a); }
        \\pub fn runParse(a: std.mem.Allocator) !void { try top(a); }
        \\pub const Unique = struct {
        \\    pub fn solo(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; }
        \\};
        \\pub const EntrypointSpec = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
        \\pub const PatchRef = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
        \\pub const LockEdge = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
        \\pub const LockEntry = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
        \\pub const Lockfile = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
        \\test "error-path: runParse" {
        \\    _ = try gate.run(runParse, .{});
        \\}
        \\test "error-path: Unique.solo" {
        \\    const g = @import("qsgate");
        \\    _ = try g.run(struct {
        \\        fn f(al: std.mem.Allocator) !void {
        \\            var u: Unique = .{};
        \\            try u.solo(al);
        \\        }
        \\    }.f, .{});
        \\}
        \\test "error-path: EntrypointSpec.clone, PatchRef.clone, LockEdge.clone, LockEntry.clone, Lockfile.clone" {
        \\    _ = try @import("qsgate").run(struct {
        \\        fn f(al: std.mem.Allocator) !void {
        \\            var s1: EntrypointSpec = .{};
        \\            var s2: PatchRef = .{};
        \\            var s3: LockEdge = .{};
        \\            var s4: LockEntry = .{};
        \\            var s5: Lockfile = .{};
        \\            try EntrypointSpec.clone(&s1, al);
        \\            try PatchRef.clone(&s2, al);
        \\            try LockEdge.clone(&s3, al);
        \\            try LockEntry.clone(&s4, al);
        \\            try Lockfile.clone(&s5, al);
        \\        }
        \\    }.f, .{});
        \\}
        \\
    ;
    {
        var r = try runEp1MultiFile(a, &.{.{ .path = "pkg/src/a.zig", .src = ok_src }}, base_row);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Colliding `clone` called via method form `edge.clone(al)` fails with "names 5 units".
    {
        const bad_clone_src =
            \\const std = @import("std");
            \\const gate = @import("qsgate");
            \\pub const EntrypointSpec = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
            \\pub const PatchRef = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
            \\pub const LockEdge = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
            \\pub const LockEntry = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
            \\pub const Lockfile = struct { pub fn clone(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };
            \\test "error-path: EntrypointSpec.clone" {
            \\    _ = try gate.run(struct {
            \\        fn f(al: std.mem.Allocator) !void {
            \\            var edge: LockEdge = .{};
            \\            try edge.clone(al);
            \\        }
            \\    }.f, .{});
            \\}
            \\
        ;
        var r = try runEp1MultiFile(a, &.{.{ .path = "pkg/src/a.zig", .src = bad_clone_src }}, base_row);
        defer r.deinit(a);
        var saw_five_units = false;
        for (r.findings.items) |f| {
            if (std.mem.indexOf(u8, f.message, "names 5 units") != null) saw_five_units = true;
        }
        try std.testing.expect(saw_five_units);
    }

    // 3. Negative mutations that must each produce an EP-1 finding:
    //    - call outside gate.run
    //    - wrong callee (names f, calls g)
    //    - non-unit name in test title
    //    - test inside struct
    //    - free fn called via @import receiver (`toml.parse`)
    //    - unique member called via @import receiver (`toml.parse`)
    //    - free fn called as method (`x.n`)
    //    - member called as bare (`n`)
    //    - free fn shadowed by local decl in test
    const BadCase = struct {
        src: []const u8,
        want_msg: []const u8,
    };
    const bad_cases = [_]BadCase{
        .{
            .src = "const std = @import(\"std\");\npub fn f(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: f\" { try f(std.testing.allocator); }\n",
            .want_msg = "does not call f inside qsgate.run",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub fn f(a: std.mem.Allocator) !void { _ = a; }\npub fn g(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: f\" { _ = try gate.run(g, .{}); }\n",
            .want_msg = "does not call f inside qsgate.run",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub fn f(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: noSuch\" { _ = try gate.run(f, .{}); }\n",
            .want_msg = "names 'noSuch' which is not a unit of this file",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub const S = struct {\n    pub fn f(a: std.mem.Allocator) !void { _ = a; }\n    test \"error-path: S.f\" { _ = try gate.run(S.f, .{}); }\n};\n",
            .want_msg = "must be declared at file top level",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\nconst toml = @import(\"toml.zig\");\npub fn parse(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: parse\" { _ = try gate.run(struct { fn run(al: std.mem.Allocator) !void { try toml.parse(al); } }.run, .{}); }\n",
            .want_msg = "does not call parse inside qsgate.run",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\nconst toml = @import(\"toml.zig\");\npub const Foo = struct { pub fn parse(self: *@This(), a: std.mem.Allocator) !void { _ = self; _ = a; } };\ntest \"error-path: Foo.parse\" { _ = try gate.run(struct { fn run(al: std.mem.Allocator) !void { try toml.parse(al); } }.run, .{}); }\n",
            .want_msg = "does not call Foo.parse inside qsgate.run",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub fn n(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: n\" { _ = try gate.run(struct { fn run(al: std.mem.Allocator) !void { var x: u8 = 0; try x.n(al); } }.run, .{}); }\n",
            .want_msg = "does not call n inside qsgate.run",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub const C = struct { pub fn n(a: std.mem.Allocator) !void { _ = a; } };\ntest \"error-path: C.n\" { _ = try gate.run(struct { fn run(al: std.mem.Allocator) !void { try n(al); } }.run, .{}); }\n",
            .want_msg = "does not call C.n inside qsgate.run",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub fn n(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: n\" {\n    const n = struct {};\n    _ = n;\n    _ = try gate.run(struct { fn run(al: std.mem.Allocator) !void { try n(al); } }.run, .{});\n}\n",
            .want_msg = "does not call n inside qsgate.run",
        },
        // Mask M1: swallowed qsgate.run verdict (`catch 0`) must not bind.
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub fn f(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: f\" { _ = gate.run(f, .{}) catch 0; }\n",
            .want_msg = "does not call f inside qsgate.run",
        },
        // Mask M2: dead `if (false)` branch or uncalled nested fn must not bind.
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub fn f(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: f\" { if (false) { _ = try gate.run(f, .{}); } }\n",
            .want_msg = "does not call f inside qsgate.run",
        },
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub fn f(a: std.mem.Allocator) !void { _ = a; }\ntest \"error-path: f\" { const H = struct { fn dead() !void { _ = try gate.run(f, .{}); } }; _ = H; }\n",
            .want_msg = "does not call f inside qsgate.run",
        },
        // Mask M3: callee in `extra_args` (not first arg) must not bind.
        .{
            .src = "const std = @import(\"std\");\nconst gate = @import(\"qsgate\");\npub fn f(a: std.mem.Allocator) !void { _ = a; }\nfn dummy(a: std.mem.Allocator, _: void) !void { _ = a; }\ntest \"error-path: f\" { _ = try gate.run(dummy, .{ try f(std.testing.allocator) }); }\n",
            .want_msg = "does not call f inside qsgate.run",
        },
    };
    for (bad_cases) |bc| {
        var r = try runEp1MultiFile(a, &.{.{ .path = "pkg/src/a.zig", .src = bc.src }}, base_row);
        defer r.deinit(a);
        var saw_want = false;
        for (r.findings.items) |f| {
            if (std.mem.eql(u8, f.row_id, "EP-1-test") and std.mem.indexOf(u8, f.message, bc.want_msg) != null) {
                saw_want = true;
                break;
            }
        }
        try std.testing.expect(saw_want);
    }

    // 4. Cross-file call chain does NOT spread coverage across files.
    {
        const caller_src =
            \\const std = @import("std");
            \\const gate = @import("qsgate");
            \\const b = @import("b.zig");
            \\pub fn g(a: std.mem.Allocator) !void { try b.f(a); }
            \\test "error-path: g" { _ = try gate.run(g, .{}); }
            \\
        ;
        const callee_src =
            \\const std = @import("std");
            \\pub fn f(a: std.mem.Allocator) !void { _ = a; }
            \\
        ;
        var r = try runEp1MultiFile(a, &.{
            .{ .path = "pkg/src/a.zig", .src = caller_src },
            .{ .path = "pkg/src/b.zig", .src = callee_src },
        }, base_row);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("pkg/src/b.zig", r.findings.items[0].path);
        try std.testing.expectEqualStrings("f", r.findings.items[0].decl);
    }
}

test "EP-1 listing & ratchet: force edges, named-test rejection, test_support import check, exact-key ZC-STALE/ZC-SCOPE" {
    const a = std.testing.allocator;

    // 1. Listing accepted via `_ = x;`, `refAllDecls(y)`, `comptime { _ = @import("z.zig"); }`, and 2-hop chain.
    {
        const row: zc.Row = .{
            .id = "EP-1-test",
            .added_by = "#962",
            .scope = &.{"pkg/src/"},
            .rule = .{
                .error_path_coverage = .{
                    .package_name = "pkg",
                    .test_roots = &.{"pkg/src/root.zig"},
                    .uncovered = &.{},
                },
            },
        };
        var r = try runEp1MultiFile(a, &.{
            .{ .path = "pkg/src/root.zig", .src = "const std = @import(\"std\");\nconst x = @import(\"x.zig\");\nconst y = @import(\"y.zig\");\ntest { _ = x; std.testing.refAllDecls(y); }\ncomptime { _ = @import(\"z.zig\"); }\n" },
            .{ .path = "pkg/src/x.zig", .src = "test \"tx\" {}\n" },
            .{ .path = "pkg/src/y.zig", .src = "const w = @import(\"w.zig\");\ntest { _ = w; }\ntest \"ty\" {}\n" },
            .{ .path = "pkg/src/z.zig", .src = "test \"tz\" {}\n" },
            .{ .path = "pkg/src/w.zig", .src = "test \"tw\" {}\n" },
        }, row);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }

    // 2. Listing rejects named test block force edge, plain import only, and module-name import.
    {
        const row: zc.Row = .{
            .id = "EP-1-test",
            .added_by = "#962",
            .scope = &.{"pkg/src/"},
            .rule = .{
                .error_path_coverage = .{
                    .package_name = "pkg",
                    .test_roots = &.{"pkg/src/root.zig"},
                    .uncovered = &.{},
                },
            },
        };
        var r = try runEp1MultiFile(a, &.{
            .{ .path = "pkg/src/root.zig", .src = "const a_mod = @import(\"a.zig\");\nconst b_mod = @import(\"b.zig\");\nconst d_mod = @import(\"d.zig\");\nconst e_mod = @import(\"e.zig\");\nconst Hidden = struct { test { _ = d_mod; } };\ntest { if (false) { _ = e_mod; } }\ntest \"named\" { _ = a_mod; _ = @import(\"c_mod\"); }\ncomptime { _ = @import(\"c_mod\"); }\n" },
            .{ .path = "pkg/src/a.zig", .src = "test \"ta\" {}\n" },
            .{ .path = "pkg/src/b.zig", .src = "test \"tb\" {}\n" },
            .{ .path = "pkg/src/d.zig", .src = "test \"td\" {}\n" },
            .{ .path = "pkg/src/e.zig", .src = "test \"te\" {}\n" },
        }, row);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 4), r.findings.items.len);
    }

    // 3. Missing test_root -> ZC-SCOPE; production file importing test_support -> EP-1.
    {
        const row: zc.Row = .{
            .id = "EP-1-test",
            .added_by = "#962",
            .scope = &.{"pkg/src/"},
            .rule = .{
                .error_path_coverage = .{
                    .package_name = "pkg",
                    .test_roots = &.{ "pkg/src/root.zig", "pkg/src/missing.zig" },
                    .test_support = &.{"pkg/src/sup.zig"},
                    .uncovered = &.{},
                },
            },
        };
        var r = try runEp1MultiFile(a, &.{
            .{ .path = "pkg/src/root.zig", .src = "const sup = @import(\"sup.zig\");\npub fn ok() void { _ = sup; }\n" },
            .{ .path = "pkg/src/sup.zig", .src = "pub fn helper() void {}\n" },
        }, row);
        defer r.deinit(a);
        try std.testing.expect(hasFindingId(&r, "ZC-SCOPE"));
        try std.testing.expect(hasFindingId(&r, "EP-1-test"));
    }

    // 4. Ratchet: exact match (prefix `GraphResolver` does NOT match `GraphResolver.recordConflict`),
    //    covered entry -> ZC-STALE, deleted/de-triggered entry -> ZC-STALE, duplicate -> ZC-STALE,
    //    out-of-scope -> ZC-SCOPE.
    {
        const row: zc.Row = .{
            .id = "EP-1-test",
            .added_by = "#962",
            .scope = &.{"pkg/src/"},
            .rule = .{
                .error_path_coverage = .{
                    .package_name = "pkg",
                    .test_roots = &.{"pkg/src/a.zig"},
                    .uncovered = &.{
                        .{ .path = "pkg/src/a.zig", .decl = "GraphResolver" },
                        .{ .path = "pkg/src/a.zig", .decl = "coveredFn" },
                        .{ .path = "pkg/src/a.zig", .decl = "deletedFn" },
                        .{ .path = "pkg/src/a.zig", .decl = "deTriggeredFn" },
                        .{ .path = "pkg/src/a.zig", .decl = "uncovOk" },
                        .{ .path = "pkg/src/a.zig", .decl = "uncovOk" },
                        .{ .path = "other/src/x.zig", .decl = "badScope" },
                    },
                },
            },
        };
        const src =
            \\const std = @import("std");
            \\const gate = @import("qsgate");
            \\pub const GraphResolver = struct {
            \\    allocator: std.mem.Allocator,
            \\    pub fn recordConflict(self: *GraphResolver) !void { _ = self; }
            \\};
            \\pub fn coveredFn(a: std.mem.Allocator) !void { _ = a; }
            \\pub fn deTriggeredFn(a: anytype) !void { _ = a; }
            \\pub fn uncovOk(a: std.mem.Allocator) !void { _ = a; }
            \\test "error-path: coveredFn" { _ = try gate.run(coveredFn, .{}); }
            \\
        ;
        var r = try runEp1MultiFile(a, &.{.{ .path = "pkg/src/a.zig", .src = src }}, row);
        defer r.deinit(a);
        // Expected findings:
        // - ZC-SCOPE: other/src/x.zig (badScope)
        // - ZC-STALE: uncovOk duplicate
        // - ZC-STALE: coveredFn (now covered)
        // - EP-1-test: GraphResolver.recordConflict (prefix GraphResolver did not match)
        // - ZC-STALE: GraphResolver (no such unit), deletedFn (no such unit), deTriggeredFn (no such unit)
        var ep1_cnt: usize = 0;
        var stale_cnt: usize = 0;
        var scope_cnt: usize = 0;
        for (r.findings.items) |f| {
            if (std.mem.eql(u8, f.row_id, "EP-1-test")) ep1_cnt += 1;
            if (std.mem.eql(u8, f.row_id, "ZC-STALE")) stale_cnt += 1;
            if (std.mem.eql(u8, f.row_id, "ZC-SCOPE")) scope_cnt += 1;
        }
        try std.testing.expectEqual(@as(usize, 1), ep1_cnt);
        try std.testing.expectEqual(@as(usize, 5), stale_cnt);
        try std.testing.expectEqual(@as(usize, 1), scope_cnt);
    }
}

test "EP-1 live rows: shrink-only exact uncovered length pins" {
    const ep1_uncovered = @import("ep1_uncovered.zig");
    // Shrink-only exact pins for the six EP-1 package uncovered lists (#962).
    // Covering, deleting, or de-triggering a unit triggers ZC-STALE until its entry is removed
    // from `ep1_uncovered.zig` and the pin below is lowered by 1.
    try std.testing.expectEqual(@as(usize, 438), ep1_uncovered.quickpack.len);
    try std.testing.expectEqual(@as(usize, 31), ep1_uncovered.qsyaml.len);
    try std.testing.expectEqual(@as(usize, 120), ep1_uncovered.quickdevice.len);
    try std.testing.expectEqual(@as(usize, 55), ep1_uncovered.quickformats.len);
    try std.testing.expectEqual(@as(usize, 31), ep1_uncovered.groups_codegen.len);
    try std.testing.expectEqual(@as(usize, 68), ep1_uncovered.zigcheck.len);
}

test "MEM-P1 / MEM-P1a / MEM-P1b / OG-2b MappedBacking: bans retired P1 memory names and completion-thread Runtime refs (#1121)" {
    const a = std.testing.allocator;
    const mem_p1 = findLiveRow("MEM-P1") orelse return error.MissingMemP1Row;
    const mem_p1a = findLiveRow("MEM-P1a") orelse return error.MissingMemP1aRow;
    const mem_p1b = findLiveRow("MEM-P1b") orelse return error.MissingMemP1bRow;
    const og2b_row = findLiveRow("OG-2b") orelse return error.MissingOg2bRow;

    // 1. MEM-P1 refuses BufferHold, WrapEntry, BufferCharge, and markResident anywhere in src/ or packages/.
    const p1_rows = [_]zc.Row{mem_p1};
    const p1_reds = [_][]const u8{
        "pub const BufferHold = struct {};\n",
        "pub const WrapEntry = struct {};\n",
        "pub const BufferCharge = struct {};\n",
        "pub fn markResident() void {}\n",
    };
    for (p1_reds) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "src/buffer.zig", src, &p1_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1", rep.findings.items[0].row_id);
    }

    // 2. MEM-P1a refuses Reservation in memory/buffer/weights/root/ext/pool/arena/mlx, while
    //    leaving src/kv/ free for unrelated KV reservation types.
    const p1a_rows = [_]zc.Row{mem_p1a};
    {
        const bad_res = "pub const Reservation = struct { bytes: u64 };\n";
        try expectCleanParse(a, bad_res);
        var rep = try zc.checkSource(a, "src/device_facts.zig", bad_res, &p1a_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1a", rep.findings.items[0].row_id);

        var st = try zc.rules.RunState.init(a, &p1a_rows, NO_ALLOW);
        defer st.deinit(a);
        var rep_kv: zc.Report = .{};
        defer rep_kv.deinit(a);
        try zc.rules.checkBytes(a, "src/device_facts.zig", "pub const Lease = struct {};\n", &p1a_rows, NO_ALLOW, &st, &rep_kv);
        try zc.rules.checkBytes(a, "src/kv/ledger.zig", bad_res, &p1a_rows, NO_ALLOW, &st, &rep_kv);
        try st.finalize(a, &p1a_rows, NO_ALLOW, &rep_kv);
        try std.testing.expectEqual(@as(usize, 0), rep_kv.findings.items.len);
    }

    // 3. MEM-P1b forbids declaring `fn close` in src/weights.zig while allowing `file.close()` calls.
    const p1b_rows = [_]zc.Row{mem_p1b};
    {
        const bad_close = "pub const SafetensorsFile = struct { pub fn close(_: *@This()) void {} };\n";
        try expectCleanParse(a, bad_close);
        var rep = try zc.checkSource(a, "src/weights.zig", bad_close, &p1b_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P1b", rep.findings.items[0].row_id);

        const ok_call = "pub fn helper(file: anytype) void { file.close(); }\n";
        try expectCleanParse(a, ok_call);
        var rep_ok = try zc.checkSource(a, "src/weights.zig", ok_call, &p1b_rows, NO_ALLOW);
        defer rep_ok.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep_ok.findings.items.len);
    }

    // 4. OG-2b catches `Runtime` referenced inside `MappedBacking.release` (completion-thread drop).
    {
        const rows = [_]zc.Row{og2b_row};
        var st = try zc.rules.RunState.init(a, &rows, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        const ok_mlx =
            \\const Storage = union(enum) { empty: void };
            \\const ArrayBox = struct { x: u32 };
            \\const GraphResources = struct { x: u32 };
            \\
        ;
        const bad_buf =
            \\const GpuHold = struct { x: u32 };
            \\const MappedBacking = struct {
            \\    pub fn release(_: *@This()) void { _ = Runtime; }
            \\};
            \\
        ;
        try zc.rules.checkBytes(a, "src/mlx_compat/mlx.zig", ok_mlx, &rows, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/buffer.zig", bad_buf, &rows, NO_ALLOW, &st, &rep);
        try st.finalize(a, &rows, NO_ALLOW, &rep);
        try expectSingleFinding(&rep, "OG-2b", 3, 44, "MappedBacking.release");
    }

    // 5. MEM-P2 forbids retired Phase 2 GPU memory names outside tests.
    const mem_p2 = findLiveRow("MEM-P2") orelse return error.MissingRow;
    const p2_rows = [_]zc.Row{mem_p2};
    for ([_][]const u8{
        "pub fn f(b: anytype) void { _ = b.allocCovered; }\n",
        "pub fn f(a: anytype) bool { return a.takeResidencyDirty(); }\n",
        "pub fn f(a: anytype) bool { return a.evictFromResidency(); }\n",
        "pub fn f(s: anytype) void { _ = s.makeResident(); }\n",
        "pub fn f(s: anytype) void { _ = s.makeAllShardsResident(); }\n",
        "pub fn f(w: anytype) void { _ = w.wrapExternalResident; }\n",
    }) |bad_src| {
        try expectCleanParse(a, bad_src);
        var rep = try zc.checkSource(a, "src/foo.zig", bad_src, &p2_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P2", rep.findings.items[0].row_id);
    }

    // 6. MEM-P2a forbids `fallbackContext` outside its test-gated owner in src/lifecycle/hold.zig.
    const mem_p2a = findLiveRow("MEM-P2a") orelse return error.MissingRow;
    const p2a_rows = [_]zc.Row{mem_p2a};
    {
        var st = try zc.rules.RunState.init(a, &p2a_rows, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "src/lifecycle/hold.zig", "pub fn fallbackContext() usize { return 0; }\n", &p2a_rows, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/arena.zig", "pub fn f(h: anytype) usize { return h.fallbackContext(); }\n", &p2a_rows, NO_ALLOW, &st, &rep);
        try st.finalize(a, &p2a_rows, NO_ALLOW, &rep);
        try expectSingleFinding(&rep, "MEM-P2a", 1, 39, "f");
    }

    // 7. MEM-P2b forbids re-declaring bare fallback constructors in buffer/arena/weights/scheduler.zig.
    const mem_p2b = findLiveRow("MEM-P2b") orelse return error.MissingRow;
    const p2b_rows = [_]zc.Row{mem_p2b};
    for ([_]struct { path: []const u8, src: []const u8 }{
        .{ .path = "src/buffer.zig", .src = "pub const Buffer = struct { pub fn alloc() void {} };\n" },
        .{ .path = "src/buffer.zig", .src = "pub const Buffer = struct { pub fn allocDomain() void {} };\n" },
        .{ .path = "src/buffer.zig", .src = "pub const WrapCache = struct { pub fn initWithVTable() void {} };\n" },
        .{ .path = "src/arena.zig", .src = "pub const Arena = struct { pub fn init() void {} };\n" },
        .{ .path = "src/weights.zig", .src = "pub const AlignedWeightArena = struct { pub fn init() void {} };\n" },
        .{ .path = "src/ext/scheduler.zig", .src = "pub const DoubleBufferedScheduler = struct { pub fn init() void {} };\n" },
    }) |tc| {
        try expectCleanParse(a, tc.src);
        var rep = try zc.checkSource(a, tc.path, tc.src, &p2b_rows, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("MEM-P2b", rep.findings.items[0].row_id);
    }
}

test "OBJC-POOL-1/2/3: extern prefix gate, translate-c alias gate, and raw container confinement (#906)" {
    const a = std.testing.allocator;

    // 1. OBJC-POOL-1: prefix-matched extern_gate (include_tests = true).
    {
        const row = findLiveRow("OBJC-POOL-1") orelse return error.MissingObjcPool1Row;
        try std.testing.expect(row.include_tests);
        const single = [_]zc.Row{row};

        const red_cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "src/other.zig", .src = "extern \"c\" fn qs_buffer_alloc(dev: ?*anyopaque, len: usize) ?*anyopaque;\n" },
            .{ .path = "src/other.zig", .src = "test \"t\" {\n    const S = struct { extern \"c\" fn qs_buffer_alloc(dev: ?*anyopaque, len: usize) ?*anyopaque; };\n    _ = S;\n}\n" },
            .{ .path = "src/other.zig", .src = "pub fn f() *const anyopaque { return @extern(*const anyopaque, .{ .name = \"qs_buffer_alloc\" }); }\n" },
            .{ .path = "src/other.zig", .src = "test \"t\" { _ = @extern(*const anyopaque, .{ .name = \"qd_observe\" }); }\n" },
            .{ .path = "src/other.zig", .src = "extern \"c\" fn objc_autoreleasePoolPush() ?*anyopaque;\n" },
            .{ .path = "src/backend/metal.zig", .src = "extern \"c\" fn qs_buffer_alloc(dev: ?*anyopaque, len: usize) ?*anyopaque;\n" },
            .{ .path = "src/backend/metal.zig", .src = "pub const c_raw = struct { pub extern \"c\" fn qs_buffer_alloc(dev: ?*anyopaque, len: usize) ?*anyopaque; };\n" },
            .{ .path = "packages/quickdevice/src/observe.zig", .src = "pub const c_ffi = struct { pub extern \"c\" fn qd_observe(p: ?*anyopaque) c_int; };\n" },
            .{ .path = "packages/quickdevice/src/objc_pool.zig", .src = "const raw_pool = struct { pub extern \"c\" fn objc_autoreleasePoolPush() ?*anyopaque; };\n" },
            .{ .path = "src/other.zig", .src = "pub fn f(comptime n: []const u8) *const anyopaque { return @extern(*const anyopaque, .{ .name = n }); }\n" },
        };
        for (red_cases) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "OBJC-POOL-1"));
        }

        // Green cases: private owner containers and unrelated extern prefixes (ignored by OBJC-POOL-1).
        const green_metal =
            \\const c_raw = struct { pub extern "c" fn qs_buffer_alloc(dev: ?*anyopaque, len: usize) ?*anyopaque; };
            \\const c_raw_probes = struct { pub extern "c" fn qs_metal_probe() void; };
            \\
        ;
        const green_obs =
            \\const c_ffi = struct { pub extern "c" fn qd_observe(p: ?*anyopaque) c_int; };
            \\
        ;
        const green_pool =
            \\const raw_pool = struct { extern "c" fn objc_autoreleasePoolPush() ?*anyopaque; };
            \\
        ;
        const green_unrelated = "extern \"c\" fn qs_backend_probe() c_int;\n";
        for ([_][]const u8{ green_metal, green_obs, green_pool, green_unrelated }) |s| try expectCleanParse(a, s);

        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "src/backend/metal.zig", green_metal, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickdevice/src/observe.zig", green_obs, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickdevice/src/objc_pool.zig", green_pool, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/other.zig", green_unrelated, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 2. OBJC-POOL-2: translate-c qs_metal_c / qd_observe_c alias member gate (include_tests = true).
    {
        const row = findLiveRow("OBJC-POOL-2") orelse return error.MissingObjcPool2Row;
        try std.testing.expect(row.include_tests);
        const single = [_]zc.Row{row};

        const red_cases = [_][]const u8{
            "const qs_metal_c = @import(\"qs_metal_c\");\npub fn f(d: ?*anyopaque) ?*anyopaque { return qs_metal_c.qs_buffer_alloc(d, 16); }\n",
            "const qs_metal_c = @import(\"qs_metal_c\");\ntest \"t\" { _ = qs_metal_c.qs_buffer_alloc(null, 16); }\n",
            "const qs_metal_c = @import(\"qs_metal_c\");\npub const fp = qs_metal_c.qs_buffer_alloc;\n",
            "const qd_observe_c = @import(\"qd_observe_c\");\npub fn f(p: ?*anyopaque) c_int { return qd_observe_c.qd_observe(p); }\n",
            "pub fn f(d: ?*anyopaque) ?*anyopaque { return @import(\"qs_metal_c\").qs_buffer_alloc(d, 16); }\n",
            "const qs_metal_c = @import(\"qs_metal_c\");\npub fn f() void { _ = @field(qs_metal_c, \"qs_buffer_alloc\"); }\n",
            "const qs_metal_c = @import(\"qs_metal_c\");\npub fn f(comptime n: []const u8) void { _ = @field(qs_metal_c, n); }\n",
            "const qs_metal_c = @import(\"qs_metal_c\");\nconst m2 = qs_metal_c;\npub const X = m2.QS_METAL_RC_OK;\n",
            "pub const qs_metal_c = @import(\"qs_metal_c\");\n",
            "const qs_metal_c = @import(\"qs_metal_c\");\npub fn f() void { _ = qs_metal_c.QsFakeFn(); }\n",
        };
        for (red_cases) |src| {
            try expectCleanParse(a, src);
            var rep = try zc.checkSource(a, "src/backend/metal.zig", src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "OBJC-POOL-2"));
        }

        const green_src =
            \\const qs_metal_c = @import("qs_metal_c");
            \\const qd_observe_c = @import("qd_observe_c");
            \\const has_probe = @hasDecl(qs_metal_c, "qs_metal_set_residency_refresh_ms_override");
            \\const T1 = qs_metal_c.QsMetalReplayCmd;
            \\const T2 = qd_observe_c.QdObservation;
            \\const RC = qs_metal_c.QS_METAL_RC_OK;
            \\const N = @typeInfo(qs_metal_c).@"struct".decls.len;
            \\
        ;
        try expectCleanParse(a, green_src);
        var rep = try zc.checkSource(a, "src/backend/metal.zig", green_src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. OBJC-POOL-3: raw container identifiers confined to own decls and Caller instantiations.
    {
        const row = findLiveRow("OBJC-POOL-3") orelse return error.MissingObjcPool3Row;
        try std.testing.expect(row.include_tests);
        const single = [_]zc.Row{row};

        const red_cases = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "src/backend/metal.zig", .src = "const c_raw = struct {};\npub fn f() void { _ = c_raw.qs_buffer_alloc; }\n" },
            .{ .path = "src/backend/metal.zig", .src = "const c_raw = struct {};\ntest \"t\" { _ = c_raw.qs_buffer_alloc; }\n" },
            .{ .path = "src/backend/metal.zig", .src = "const c_raw_probes = struct {};\npub fn f() void { _ = c_raw_probes.qs_metal_probe; }\n" },
            .{ .path = "packages/quickdevice/src/observe.zig", .src = "const c_ffi = struct {};\npub fn f() void { _ = c_ffi.qd_observe; }\n" },
            .{ .path = "packages/quickdevice/src/observe.zig", .src = "const c_ffi = struct {};\ntest \"t\" { _ = c_ffi.qd_observe; }\n" },
        };
        for (red_cases) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "OBJC-POOL-3"));
        }

        const green_metal =
            \\const c_raw = struct {};
            \\const c_raw_probes = struct {};
            \\const C = objc_pool.Caller(c_raw, &.{});
            \\const CP = objc_pool.Caller(c_raw_probes, &.{});
            \\const CP_measure = objc_pool.Caller(c_raw_probes, &.{});
            \\const C_bench = objc_pool.Caller(c_raw, &.{});
            \\pub fn f() void { _ = C; _ = CP; _ = CP_measure; _ = C_bench; }
            \\
        ;
        const green_obs =
            \\const c_ffi = struct {};
            \\const C = objc_pool.Caller(c_ffi, &.{});
            \\pub fn f() void { _ = C; }
            \\
        ;
        try expectCleanParse(a, green_metal);
        try expectCleanParse(a, green_obs);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "src/backend/metal.zig", green_metal, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickdevice/src/observe.zig", green_obs, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}

test "LLM-REF-LEN-1: forbids raw multiplications in .len guards and for-range bounds in src/llm_ref.zig (#1140)" {
    const a = std.testing.allocator;
    const row = findLiveRow("LLM-REF-LEN-1") orelse return error.MissingLlmRefLen1Row;
    const single = [_]zc.Row{row};

    const red_cases = [_][]const u8{
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, r: usize, h: usize) bool { return x.len < r * h; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, r: usize, h: usize) bool { return r * h > x.len; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, a: usize, b: usize, c: usize) bool { return x.len < a * b * c; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, r: usize, h: usize) bool { return x.len < r *% h; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(t: usize, r: usize) void { for (0..t * r) |_| {} }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, r: usize, h: usize) bool { const need = r *% h; return x.len < need; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(x: []const u16, a: usize, b: usize) bool { const t = a * b; const need = t; return x.len < need; }\n",
        "fn checkedProduct(dims: []const usize) usize { return dims.len; }\npub fn f(t: usize, r: usize) void { const total = t * r; for (0..total) |_| {} }\n",
    };
    for (red_cases) |src| {
        try expectCleanParse(a, src);
        var rep = try zc.checkSource(a, "src/llm_ref.zig", src, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expect(hasFindingId(&rep, "LLM-REF-LEN-1"));
    }

    const green_src =
        \\fn checkedProduct(dims: []const usize) !usize {
        \\    var acc: usize = 1;
        \\    for (dims) |d| acc = try std.math.mul(usize, acc, d);
        \\    return acc;
        \\}
        \\pub fn f(x: []const u16, r: usize, h: usize, scale: f32) !f32 {
        \\    const need = try checkedProduct(&.{ r, h });
        \\    if (x.len < need) return error.InvalidShape;
        \\    var s: f32 = 1.0;
        \\    for (0..need) |i| {
        \\        s = s * scale + @as(f32, @floatFromInt(x[i]));
        \\    }
        \\    return s;
        \\}
        \\
    ;
    try expectCleanParse(a, green_src);
    var rep = try zc.checkSource(a, "src/llm_ref.zig", green_src, &single, NO_ALLOW);
    defer rep.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
}

test "T-REACH: test-reachability fixtures, package deps, and fail-closed root resolution (#469)" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Live row metadata check.
    const live_row = findLiveRow("T-REACH") orelse return error.MissingTReachRow;
    try std.testing.expect(live_row.include_tests);
    try std.testing.expectEqual(@as(usize, 1), live_row.scope.len);
    try std.testing.expectEqualStrings("", live_row.scope[0]);
    try std.testing.expectEqual(@as(usize, 1), live_row.owners.len);
    try std.testing.expectEqualStrings("build.zig", live_row.owners[0].path);
    try std.testing.expectEqualStrings("addQsTest", live_row.owners[0].decl.?);
    try std.testing.expectEqual(@as(usize, 4), live_row.allow.len);

    var base_row = live_row;
    base_row.allow = &.{};
    const single = [_]zc.Row{base_row};

    const helper_build_zig =
        \\const std = @import("std");
        \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
        \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
        \\}
        \\pub fn build(b: *std.Build) void {
        \\    const filters: []const []const u8 = &.{};
        \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
        \\    _ = addQsTest(b, "root-test", root_mod, filters);
        \\}
        \\
    ;

    const orphan_src =
        \\pub fn helper() usize { return 42; }
        \\test "orphan unit" {}
        \\
    ;

    // 2. Fixture 1 (Red): test-bearing file imported and used only in non-test fn (not referenced in test/comptime) -> T-REACH.
    {
        const root_unreferenced =
            \\const orphan = @import("orphan.zig");
            \\pub fn run() usize { return orphan.helper(); }
            \\test "root only" {}
            \\
        ;
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/root.zig", root_unreferenced, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("T-REACH", rep.findings.items[0].row_id);
        try std.testing.expectEqualStrings("src/orphan.zig", rep.findings.items[0].path);
        try std.testing.expectEqual(@as(u32, 2), rep.findings.items[0].line);
    }

    // 3. Fixture 2 (Green): `_ = orphan;`, `_ = @import("orphan.zig");`, `std.testing.refAllDecls(orphan);`, and `comptime { _ = @import("orphan.zig"); }` all pass.
    {
        const green_roots = [_][]const u8{
            "const orphan = @import(\"orphan.zig\");\ntest { _ = orphan; }\n",
            "test { _ = @import(\"orphan.zig\"); }\n",
            "const std = @import(\"std\");\nconst orphan = @import(\"orphan.zig\");\ntest { std.testing.refAllDecls(orphan); }\n",
            "comptime { _ = @import(\"orphan.zig\"); }\n",
        };
        for (green_roots) |rsrc| {
            var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st.deinit(a);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/root.zig", rsrc, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &single, NO_ALLOW, &st, &rep);
            try st.finalize(a, &single, NO_ALLOW, &rep);
            try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
        }
    }

    // 4. Fixture 3 (Red): module-name import does NOT reach across the module boundary, nor does `_ = orphan.helper;` or `if (false)`.
    {
        const non_reaching_roots = [_][]const u8{
            "const qs = @import(\"quicksilver\");\ntest { _ = qs; _ = qs.orphan; _ = @import(\"quicksilver\"); }\n",
            "const orphan = @import(\"orphan.zig\");\ntest { _ = orphan.helper; }\n",
            "const orphan = @import(\"orphan.zig\");\ntest { if (false) { _ = orphan; } }\n",
        };
        for (non_reaching_roots) |rsrc| {
            var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st.deinit(a);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/root.zig", rsrc, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &single, NO_ALLOW, &st, &rep);
            try st.finalize(a, &single, NO_ALLOW, &rep);
            try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
            try std.testing.expectEqualStrings("T-REACH", rep.findings.items[0].row_id);
            try std.testing.expectEqualStrings("src/orphan.zig", rep.findings.items[0].path);
        }
    }

    // 5. Fixture 4 (Red): unresolvable root module passed to addQsTest (dynamic fn or non-literal b.path) fails closed.
    {
        const bad_builds = [_][]const u8{
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\fn dynMod(b: *std.Build) *std.Build.Module { return b.createModule(.{ .root_source_file = b.path("src/root.zig") }); }
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    _ = addQsTest(b, "dyn", dynMod(b), filters);
            \\}
            \\
            ,
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const p = "src/root.zig";
            \\    const m = b.createModule(.{ .root_source_file = b.path(p) });
            \\    _ = addQsTest(b, "nonlit", m, filters);
            \\}
            \\
            ,
        };
        for (bad_builds) |bsrc| {
            var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st.deinit(a);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", bsrc, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/root.zig", "pub const ok = true;\n", &single, NO_ALLOW, &st, &rep);
            try st.finalize(a, &single, NO_ALLOW, &rep);
            try std.testing.expect(hasFindingId(&rep, "T-REACH"));
            try std.testing.expectEqualStrings("build.zig", rep.findings.items[0].path);
        }
    }

    // 6. Fixture 5 (Red): direct `b.addTest(...)` outside `addQsTest` (top-level or nested struct method) fails closed.
    {
        const bypass_builds = [_][]const u8{
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    _ = b.addTest(.{ .name = "bypass", .root_module = root_mod });
            \\}
            \\
            ,
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\const Hidden = struct {
            \\    fn add(b: *std.Build, m: *std.Build.Module) void {
            \\        _ = b.addTest(.{ .name = "hidden", .root_module = m });
            \\    }
            \\};
            \\pub fn build(b: *std.Build) void {
            \\    const root_mod = b.createModule(.{ .root_source_file = b.path("src/root.zig") });
            \\    Hidden.add(b, root_mod);
            \\}
            \\
            ,
        };
        for (bypass_builds) |bsrc| {
            var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
            defer st.deinit(a);
            var rep: zc.Report = .{};
            defer rep.deinit(a);
            try zc.rules.checkBytes(a, "build.zig", bsrc, &single, NO_ALLOW, &st, &rep);
            try zc.rules.checkBytes(a, "src/root.zig", "pub const ok = true;\n", &single, NO_ALLOW, &st, &rep);
            try st.finalize(a, &single, NO_ALLOW, &rep);
            try std.testing.expect(hasFindingId(&rep, "T-REACH"));
            try std.testing.expectEqualStrings("build.zig", rep.findings.items[0].path);
        }
    }

    // 7. Fixture 6 (Green): nested namespace struct (`backend.metal`) and transitive re-export (`ext.llm`).
    {
        const root_nested =
            \\pub const backend = struct {
            \\    pub const metal = @import("backend/metal.zig");
            \\};
            \\pub const ext = @import("ext/root.zig");
            \\test {
            \\    _ = backend.metal;
            \\    _ = ext.llm;
            \\}
            \\
        ;
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/root.zig", root_nested, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/backend/metal.zig", "test \"metal\" {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/ext/root.zig", "pub const llm = @import(\"llm.zig\");\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/ext/llm.zig", "test \"llm\" {}\n", &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 8. Fixture 7 (checkTree + build.zig.zon): dependency module passed to root addQsTest reaches
    // its package root, while a test registered ONLY in packages/mypkg/build.zig is flagged.
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.createDirPath(io, "src");
        try tmp.dir.createDirPath(io, "packages/mypkg/src");
        try tmp.dir.writeFile(io, .{
            .sub_path = "build.zig.zon",
            .data =
            \\.{
            \\    .name = .demo,
            \\    .version = "0.1.0",
            \\    .dependencies = .{
            \\        .mypkg = .{ .path = "packages/mypkg" },
            \\    },
            \\}
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "build.zig",
            .data =
            \\const std = @import("std");
            \\fn addQsTest(b: *std.Build, name: []const u8, root_module: *std.Build.Module, filters: []const []const u8) *std.Build.Step.Compile {
            \\    return b.addTest(.{ .name = name, .root_module = root_module, .filters = filters });
            \\}
            \\pub fn build(b: *std.Build) void {
            \\    const filters: []const []const u8 = &.{};
            \\    const dep = b.dependency("mypkg", .{});
            \\    _ = addQsTest(b, "mypkg-test", dep.module("mypkg_tests"), filters);
            \\}
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/mypkg/build.zig",
            .data =
            \\const std = @import("std");
            \\pub fn build(b: *std.Build) void {
            \\    _ = b.addModule("mypkg_tests", .{ .root_source_file = b.path("src/tests.zig") });
            \\    const pkg_only = b.createModule(.{ .root_source_file = b.path("src/pkg_only.zig") });
            \\    _ = b.addTest(.{ .name = "pkg-only", .root_module = pkg_only });
            \\}
            \\
            ,
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/mypkg/src/tests.zig",
            .data = "test \"wired\" {}\n",
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/mypkg/src/pkg_only.zig",
            .data = "test \"unwired\" {}\n",
        });

        const tree_path = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
        defer a.free(tree_path);

        var rep = try zc.checkTree(a, io, tree_path, &single, NO_ALLOW);
        defer rep.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), rep.findings.items.len);
        try std.testing.expectEqualStrings("T-REACH", rep.findings.items[0].row_id);
        try std.testing.expectEqualStrings("packages/mypkg/src/pkg_only.zig", rep.findings.items[0].path);
    }

    // 9. Fixture 8 (Shrink-only allow + ZC-STALE): allow suppresses unreached file, then triggers ZC-STALE once wired.
    {
        const allow_entries = [_]zc.Allow{
            .{
                .site = .{ .path = "src/orphan.zig" },
                .name = zc.tests_reached.UNREACHED_ALLOW_NAME,
                .count = 1,
                .reason = "temporary allowlist test",
                .remover = "unit test",
            },
        };
        var allow_row = base_row;
        allow_row.allow = &allow_entries;
        const with_allow = [_]zc.Row{allow_row};

        // Unreached -> allow consumed, 0 findings.
        var st1 = try zc.rules.RunState.init(a, &with_allow, NO_ALLOW);
        defer st1.deinit(a);
        var rep1: zc.Report = .{};
        defer rep1.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &with_allow, NO_ALLOW, &st1, &rep1);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"r\" {}\n", &with_allow, NO_ALLOW, &st1, &rep1);
        try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &with_allow, NO_ALLOW, &st1, &rep1);
        try st1.finalize(a, &with_allow, NO_ALLOW, &rep1);
        try std.testing.expectEqual(@as(usize, 0), rep1.findings.items.len);

        // Now wired -> allow unused -> ZC-STALE.
        var st2 = try zc.rules.RunState.init(a, &with_allow, NO_ALLOW);
        defer st2.deinit(a);
        var rep2: zc.Report = .{};
        defer rep2.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &with_allow, NO_ALLOW, &st2, &rep2);
        try zc.rules.checkBytes(a, "src/root.zig", "test { _ = @import(\"orphan.zig\"); }\n", &with_allow, NO_ALLOW, &st2, &rep2);
        try zc.rules.checkBytes(a, "src/orphan.zig", orphan_src, &with_allow, NO_ALLOW, &st2, &rep2);
        try st2.finalize(a, &with_allow, NO_ALLOW, &rep2);
        try std.testing.expect(hasFindingId(&rep2, "ZC-STALE"));
    }

    // 10. Fixture 9 (Fail closed when build.zig is missing).
    {
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"r\" {}\n", &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expect(hasFindingId(&rep, "T-REACH"));
    }

    // 11. Fixture 10 (Whole-repo scope catches unreached tests outside packages/**/src/ and under scripts/).
    {
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        try zc.rules.checkBytes(a, "build.zig", helper_build_zig, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "src/root.zig", "test \"r\" {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/x/header.zig", "test \"pkg header unreached\" {}\n", &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "scripts/tool.zig", "test \"script unreached\" {}\n", &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 2), rep.findings.items.len);
        try std.testing.expectEqualStrings("T-REACH", rep.findings.items[0].row_id);
        try std.testing.expectEqualStrings("packages/x/header.zig", rep.findings.items[0].path);
        try std.testing.expectEqualStrings("T-REACH", rep.findings.items[1].row_id);
        try std.testing.expectEqualStrings("scripts/tool.zig", rep.findings.items[1].path);
    }
}

test "LG-1/LG-2/LG-3: license-gate single caller, decider, and policy-reader confinement (#250)" {
    const a = std.testing.allocator;

    // 1. LG-1: publishLicenseGate confined to publish_gate.zig, main.zig:validatePublishPackage, main.zig:cmdLicenses.
    {
        const row = findLiveRow("LG-1") orelse return error.MissingLg1Row;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};

        const reds = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdInstall() void { _ = publishLicenseGate; }\n" },
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdScan() void { _ = publishLicenseGate; }\n" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .src = "pub fn run() void { _ = publishLicenseGate; }\n" },
        };
        for (reds) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "LG-1"));
        }

        const green_main =
            \\fn validatePublishPackage() void { _ = publishLicenseGate; }
            \\fn cmdLicenses() void { _ = publishLicenseGate; }
            \\test "t" { _ = publishLicenseGate; }
            \\
        ;
        const green_pg = "pub fn publishLicenseGate() void {}\n";
        try expectCleanParse(a, green_main);
        try expectCleanParse(a, green_pg);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickpack/src/main.zig", green_main, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickpack/src/publish_gate.zig", green_pg, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 2. LG-2: checkPackageTree, checkPackageLicense, coverEntry confined to license.zig and publish_gate.zig.
    {
        const row = findLiveRow("LG-2") orelse return error.MissingLg2Row;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};

        const reds = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickpack/src/fetcher.zig", .src = "pub fn run() void { _ = checkPackageTree; }\n" },
            .{ .path = "packages/quickpack/src/adapter.zig", .src = "pub fn run() void { _ = checkPackageLicense; }\n" },
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdScan() void { _ = coverEntry; }\n" },
        };
        for (reds) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "LG-2"));
        }

        const green_pg = "pub fn publishLicenseGate() void { _ = checkPackageTree; _ = coverEntry; }\n";
        const green_lic = "pub fn checkPackageLicense() void { _ = checkPackageTree; _ = coverEntry; }\n";
        const green_test = "test \"t\" { _ = checkPackageTree; _ = checkPackageLicense; _ = coverEntry; }\n";
        for ([_][]const u8{ green_pg, green_lic, green_test }) |s| try expectCleanParse(a, s);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickpack/src/publish_gate.zig", green_pg, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickpack/src/license.zig", green_lic, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickpack/src/tests.zig", green_test, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }

    // 3. LG-3: license_policy confined to manifest/license/publish_gate and main.zig:{validatePublishPackage,cmdLicenses}.
    {
        const row = findLiveRow("LG-3") orelse return error.MissingLg3Row;
        try std.testing.expect(!row.include_tests);
        const single = [_]zc.Row{row};

        const reds = [_]struct { path: []const u8, src: []const u8 }{
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdInstall(m: anytype) void { _ = m.license_policy; }\n" },
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdAdapt(m: anytype) void { _ = m.license_policy; }\n" },
            .{ .path = "packages/quickpack/src/main.zig", .src = "fn cmdScan(m: anytype) void { _ = m.license_policy; }\n" },
            .{ .path = "packages/quickpack/src/fetcher.zig", .src = "pub fn install(m: anytype) void { _ = m.license_policy; }\n" },
        };
        for (reds) |c| {
            try expectCleanParse(a, c.src);
            var rep = try zc.checkSource(a, c.path, c.src, &single, NO_ALLOW);
            defer rep.deinit(a);
            try std.testing.expect(hasFindingId(&rep, "LG-3"));
        }

        const green_main =
            \\fn validatePublishPackage(m: anytype) void { _ = m.license_policy; }
            \\fn cmdLicenses(m: anytype) void { _ = m.license_policy; }
            \\
        ;
        const green_m = "pub const Manifest = struct { license_policy: ?u8 = null };\n";
        try expectCleanParse(a, green_main);
        try expectCleanParse(a, green_m);
        var rep: zc.Report = .{};
        defer rep.deinit(a);
        var st = try zc.rules.RunState.init(a, &single, NO_ALLOW);
        defer st.deinit(a);
        try zc.rules.checkBytes(a, "packages/quickpack/src/main.zig", green_main, &single, NO_ALLOW, &st, &rep);
        try zc.rules.checkBytes(a, "packages/quickpack/src/manifest.zig", green_m, &single, NO_ALLOW, &st, &rep);
        try st.finalize(a, &single, NO_ALLOW, &rep);
        try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
    }
}

test {
    _ = @import("ep1.zig");
    _ = @import("root.zig");
    _ = @import("rules.zig");
    _ = @import("tests_reached.zig");
    _ = @import("walk.zig");
}
