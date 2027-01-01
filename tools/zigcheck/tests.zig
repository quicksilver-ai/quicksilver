// SPDX-License-Identifier: Apache-2.0
//! Unit and fixture tests for `tools/zigcheck/` (ZC1: walker, fail-closed IDs, `no_builtin`, row `C1`).


const std = @import("std");

const zc = @import("root.zig");

const zc_test_opts = @import("zc_test_opts");

pub const NO_ALLOW: []const zc.Allow = &.{};

pub fn expectSingleFinding(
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

pub fn expectCleanParse(allocator: std.mem.Allocator, src: []const u8) !void {
    const sz = try allocator.allocSentinel(u8, src.len, 0);
    defer allocator.free(sz);
    @memcpy(sz, src);
    var parsed = try std.zig.Ast.parse(allocator, sz, .{ .mode = .zig });
    defer parsed.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 0), parsed.errors.len);
}

/// The findings of row `id`, without those for its owners and exceptions that a single file does not have.
pub fn countFindings(report: *const zc.Report, id: []const u8) usize {
    var n: usize = 0;
    for (report.findings.items) |f| n += @intFromBool(std.mem.eql(u8, f.row_id, id));
    return n;
}

pub fn hasFindingId(report: *const zc.Report, want_id: []const u8) bool {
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
        var r = try zc.checkSource(a, "packages/quicksilver-core/backend/cuda.zig", s, empty_rows, NO_ALLOW);
        defer r.deinit(a);
        try expectSingleFinding(&r, "ZC-COMPUTED", 2, 12, "f");
    }
    // 2b: Variable inside @field triggers ZC-COMPUTED.
    {
        const s = "pub fn f(Error: type, comptime name: []const u8) anyerror!void {\n    return @field(Error, name);\n}\n";
        var r = try zc.checkSource(a, "packages/quicksilver-core/backend/cuda.zig", s, empty_rows, NO_ALLOW);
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
        var r = try zc.checkSource(a, "packages/quicksilver-core/backend/cuda.zig", s, empty_rows, NO_ALLOW);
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

    var r_test = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, &rows, NO_ALLOW);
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
            var r_clean = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, empty_rows, NO_ALLOW);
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
            var r_root_skip = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
            defer r_root_skip.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_root_skip.files_checked);
            try std.testing.expectEqual(@as(usize, 0), r_root_skip.findings.items.len);
        }
        try tmp.dir.createDirPath(io, "tree/sub/zig-out");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/zig-out/evil.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_nested = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
            defer r_nested.deinit(a);
            try expectSingleFinding(&r_nested, "C1", 1, 11, "c");
        }
        try tmp.dir.deleteTree(io, "tree/sub/zig-out");
        try tmp.dir.deleteTree(io, "tree/zig-out");

        // In a git checkout, ignored build output is not read at any depth, but new files and committed files inside
        // a build folder are, also when the name on disk differs in case.
        {
            var repo = std.testing.tmpDir(.{});
            defer repo.cleanup();
            const evil = "const c = @" ++ "cImport({});\n";
            const repo_path = try repo.dir.realPathFileAlloc(io, ".", a);
            defer a.free(repo_path);
            try repo.dir.writeFile(io, .{ .sub_path = ".gitignore", .data = "zig-out/\n.zig-cache/\n" });
            try repo.dir.createDirPath(io, "pkg/.zig-cache/o");
            try repo.dir.writeFile(io, .{ .sub_path = "pkg/.zig-cache/o/gen.zig", .data = evil });
            try repo.dir.symLink(io, "o", "pkg/.zig-cache/link", .{ .is_directory = true });
            try repo.dir.writeFile(io, .{ .sub_path = "pkg/clean.zig", .data = "pub const a: u32 = 1;\n" });
            const git = struct {
                fn run(test_io: std.Io, path: []const u8, args: []const []const u8) !void {
                    var argv: std.ArrayListUnmanaged([]const u8) = .empty;
                    defer argv.deinit(std.testing.allocator);
                    try argv.appendSlice(std.testing.allocator, &.{ "git", "-C", path });
                    try argv.appendSlice(std.testing.allocator, args);
                    const res = try std.process.run(std.testing.allocator, test_io, .{ .argv = argv.items });
                    defer std.testing.allocator.free(res.stdout);
                    defer std.testing.allocator.free(res.stderr);
                    try std.testing.expectEqual(@as(u8, 0), res.term.exited);
                }
            }.run;
            try git(io, repo_path, &.{ "init", "-q" });
            {
                var rep = try zc.checkTreeWithOptions(a, io, repo_path, .{ .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
                defer rep.deinit(a);
                try std.testing.expectEqual(@as(usize, 1), rep.files_checked);
                try std.testing.expectEqual(@as(usize, 0), rep.findings.items.len);
            }
            // New, untracked file.
            try repo.dir.writeFile(io, .{ .sub_path = "pkg/New.zig", .data = evil });
            {
                var rep = try zc.checkTreeWithOptions(a, io, repo_path, .{ .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
                defer rep.deinit(a);
                try expectSingleFinding(&rep, "C1", 1, 11, "c");
            }
            // Tracked under another case: still read.
            try git(io, repo_path, &.{ "add", "pkg/New.zig" });
            try repo.dir.deleteFile(io, "pkg/New.zig");
            try repo.dir.writeFile(io, .{ .sub_path = "pkg/NEW.zig", .data = evil });
            {
                var rep = try zc.checkTreeWithOptions(a, io, repo_path, .{ .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
                defer rep.deinit(a);
                try expectSingleFinding(&rep, "C1", 1, 11, "c");
            }
            try repo.dir.deleteFile(io, "pkg/NEW.zig");
            // Committed into an ignored folder, at the root and nested.
            for ([_][]const u8{ "zig-out", "pkg/zig-out" }) |dir_name| {
                const evil_path = try std.fmt.allocPrint(a, "{s}/evil.zig", .{dir_name});
                defer a.free(evil_path);
                try repo.dir.createDirPath(io, dir_name);
                try repo.dir.writeFile(io, .{ .sub_path = evil_path, .data = evil });
                try git(io, repo_path, &.{ "add", "-f", evil_path });
                var rep = try zc.checkTreeWithOptions(a, io, repo_path, .{ .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
                defer rep.deinit(a);
                try expectSingleFinding(&rep, "C1", 1, 11, "c");
                try repo.dir.deleteFile(io, evil_path);
            }
            // A checkout that git cannot read fails closed.
            try repo.dir.deleteTree(io, ".git");
            try repo.dir.writeFile(io, .{ .sub_path = ".git", .data = "gitdir: /nonexistent\n" });
            {
                var rep = try zc.checkTreeWithOptions(a, io, repo_path, .{ .whole_repo = false }, empty_rows, NO_ALLOW);
                defer rep.deinit(a);
                try std.testing.expect(hasFindingId(&rep, "ZC-READ"));
            }
        }

        // CI toolchain dir: `tree/zig-toolchain/lib/std.zig` is in scope `""` and triggers C1 WITHOUT
        // `extra_skip_root_dir`, passes WITH `extra_skip_root_dir = "zig-toolchain"`, and a nested
        // `tree/sub/zig-toolchain/evil.zig` still fails WITH `extra_skip_root_dir = "zig-toolchain"`.
        try tmp.dir.createDirPath(io, "tree/zig-toolchain/lib");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/zig-toolchain/lib/std.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_tc_noskip = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
            defer r_tc_noskip.deinit(a);
            try expectSingleFinding(&r_tc_noskip, "C1", 1, 11, "c");
        }
        {
            var r_tc = try zc.checkTreeWithOptions(a, io, tree_path, .{ .walk = .{ .extra_skip_root_dir = "zig-toolchain" }, .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
            defer r_tc.deinit(a);
            try std.testing.expectEqual(@as(usize, 1), r_tc.files_checked);
            try std.testing.expectEqual(@as(usize, 0), r_tc.findings.items.len);
        }
        try tmp.dir.createDirPath(io, "tree/sub/zig-toolchain");
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/zig-toolchain/evil.zig", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_tc_nested = try zc.checkTreeWithOptions(a, io, tree_path, .{ .walk = .{ .extra_skip_root_dir = "zig-toolchain" }, .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
            defer r_tc_nested.deinit(a);
            try expectSingleFinding(&r_tc_nested, "C1", 1, 11, "c");
        }
        try tmp.dir.deleteTree(io, "tree/sub/zig-toolchain");
        try tmp.dir.deleteTree(io, "tree/zig-toolchain");

        // F9 (case-insensitive APFS bypass): `sub/Evil.ZIG` MUST be walked and caught.
        try tmp.dir.writeFile(io, .{ .sub_path = "tree/sub/Evil.ZIG", .data = "const c = @" ++ "cImport({});\n" });
        {
            var r_upper = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, &whole_tree_cimport, NO_ALLOW);
            defer r_upper.deinit(a);
            try expectSingleFinding(&r_upper, "C1", 1, 11, "c");
        }
        try tmp.dir.deleteFile(io, "tree/sub/Evil.ZIG");

        // Add symlinked .zig file -> ZC-SYMLINK
        try tmp.dir.symLink(io, "sub/a.zig", "tree/link.zig", .{});
        {
            var r_zlink = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, empty_rows, NO_ALLOW);
            defer r_zlink.deinit(a);
            try std.testing.expect(hasFindingId(&r_zlink, "ZC-SYMLINK"));
        }
        try tmp.dir.deleteFile(io, "tree/link.zig");

        // Add symlinked directory -> ZC-SYMLINK
        try tmp.dir.symLink(io, "sub", "tree/dir_link", .{});
        {
            var r_dlink = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, empty_rows, NO_ALLOW);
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
                var r_unread = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, empty_rows, NO_ALLOW);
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
                var r_ldir = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, empty_rows, NO_ALLOW);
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
        var r_exact = try zc.checkTreeWithOptions(a, io, exact_path, .{ .whole_repo = false }, empty_rows, NO_ALLOW);
        defer r_exact.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r_exact.files_checked);
        try std.testing.expectEqual(@as(usize, 0), r_exact.findings.items.len);

        const over_path = try tmp.dir.realPathFileAlloc(io, "over", a);
        defer a.free(over_path);
        var r_over = try zc.checkTreeWithOptions(a, io, over_path, .{ .whole_repo = false }, empty_rows, NO_ALLOW);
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

// ── Test 16: `resolved_graph` multi-seed relative-`@import` alias-root closure (MG-1) ──

test "MG-1: resolved_graph multi-seed alias closure catches leaf alias_root3, direct/transitive/test-block aliases, and fails closed" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    try tmp.dir.createDirPath(io, "packages/quicksilver-core");
    try tmp.dir.createDirPath(io, "packages/quickgroup-llm");
    try tmp.dir.createDirPath(io, "packages/quickdraft/src");

    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/root.zig", .data = "pub const types = @import(\"types.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/types.zig", .data = "pub const DType = u8;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quickgroup-llm/root.zig", .data = "pub const llm_id = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quickdraft/src/root.zig", .data = "pub const qd = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/rms_reference.zig", .data = "pub const ref = 1;\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/gpu_tests.zig", .data = "const r = @import(\"rms_reference.zig\");\n" });
    // Alias roots to catch:
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/alias_root3.zig", .data = "const llm = @import(\"../quickgroup-llm/root.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/alias_direct.zig", .data = "const t = @import(\"types.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/mid.zig", .data = "pub const t = @import(\"types.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/alias_trans.zig", .data = "const m = @import(\"mid.zig\");\n" });
    try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/alias_test_only.zig", .data = "test \"sneaky\" { _ = @import(\"types.zig\"); }\n" });

    const root_abs = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(root_abs);

    const p_root = try std.fs.path.join(a, &.{ root_abs, "packages/quicksilver-core/root.zig" });
    defer a.free(p_root);
    const p_types = try std.fs.path.join(a, &.{ root_abs, "packages/quicksilver-core/types.zig" });
    defer a.free(p_types);
    const p_llm = try std.fs.path.join(a, &.{ root_abs, "packages/quickgroup-llm/root.zig" });
    defer a.free(p_llm);
    const p_qd = try std.fs.path.join(a, &.{ root_abs, "packages/quickdraft/src/root.zig" });
    defer a.free(p_qd);
    const p_gpu = try std.fs.path.join(a, &.{ root_abs, "packages/quicksilver-core/gpu_tests.zig" });
    defer a.free(p_gpu);
    const p_alias3 = try std.fs.path.join(a, &.{ root_abs, "packages/quicksilver-core/alias_root3.zig" });
    defer a.free(p_alias3);
    const p_direct = try std.fs.path.join(a, &.{ root_abs, "packages/quicksilver-core/alias_direct.zig" });
    defer a.free(p_direct);
    const p_trans = try std.fs.path.join(a, &.{ root_abs, "packages/quicksilver-core/alias_trans.zig" });
    defer a.free(p_trans);
    const p_test_only = try std.fs.path.join(a, &.{ root_abs, "packages/quicksilver-core/alias_test_only.zig" });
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

    // 2. alias_root3 (`@import("../quickgroup-llm/root.zig")`) fails MG-1.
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
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "packages/quickgroup-llm/root.zig") != null);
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

        const m_missing = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}/packages/quicksilver-core/nonexistent.zig\n", .{root_abs});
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
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/broken_syntax.zig", .data = "pub const x = ;;;\n" });
        const m_core_broken = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}/packages/quicksilver-core/broken_syntax.zig\n", .{root_abs});
        defer a.free(m_core_broken);
        var r_cb = try zc.resolved_graph.checkManifestBytes(a, io, "core_broken.tsv", m_core_broken);
        defer r_cb.deinit(a);
        try std.testing.expect(hasFindingId(&r_cb, "ZC-PARSE"));

        const m_noncore_broken = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/packages/quicksilver-core/root.zig\nNON_CORE_ROOT\t{s}/packages/quicksilver-core/broken_syntax.zig\n",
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
        const target_types = try std.fmt.allocPrint(a, "{s}/packages/quicksilver-core/types.zig", .{root_abs});
        defer a.free(target_types);
        try tmp.dir.symLink(io, target_types, "consumer/sym_to_types.zig", .{});
        try tmp.dir.writeFile(io, .{
            .sub_path = "consumer/via_sym.zig",
            .data = "pub const T = @import(\"sym_to_types.zig\");\n",
        });
        const m_sym = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/packages/quicksilver-core/root.zig\nNON_CORE_ROOT\t{s}/consumer/via_sym.zig\n",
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
        try tmp.dir.writeFile(io, .{ .sub_path = "packages/quicksilver-core/core_test_only_helper.zig", .data = "pub const h: u32 = 7;\n" });
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/quicksilver-core/root_with_test.zig",
            .data = "pub const types = @import(\"types.zig\");\ntest \"core test\" { _ = @import(\"core_test_only_helper.zig\"); }\n",
        });
        try tmp.dir.writeFile(io, .{
            .sub_path = "consumer/uses_test_helper.zig",
            .data = "pub const h = @import(\"../packages/quicksilver-core/core_test_only_helper.zig\");\n",
        });
        const m_nontest = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/packages/quicksilver-core/root_with_test.zig\nNON_CORE_ROOT\t{s}/consumer/uses_test_helper.zig\n",
            .{ root_abs, root_abs },
        );
        defer a.free(m_nontest);
        var r_nt = try zc.resolved_graph.checkManifestBytes(a, io, "nontest.tsv", m_nontest);
        defer r_nt.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r_nt.findings.items.len);

        // O: non-core candidate root importing a core file only inside `test {}` IS caught (uses `edges.all`).
        try tmp.dir.writeFile(io, .{
            .sub_path = "consumer/noncore_test_leaks_core.zig",
            .data = "pub const x: u32 = 1;\ntest \"leak\" { _ = @import(\"../packages/quicksilver-core/types.zig\"); }\n",
        });
        const m_nc_test = try std.fmt.allocPrint(
            a,
            "CORE_ROOT\t{s}/packages/quicksilver-core/root_with_test.zig\nNON_CORE_ROOT\t{s}/consumer/noncore_test_leaks_core.zig\n",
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
        try tmp.dir.createDirPath(io, "packages/quicksilver-core/unreadable_core_sub.zig");
        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/quicksilver-core/core_imports_dir.zig",
            .data = "pub const sub = @import(\"unreadable_core_sub.zig\");\n",
        });
        const m_core_dir = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}/packages/quicksilver-core/core_imports_dir.zig\n", .{root_abs});
        defer a.free(m_core_dir);
        var r_cdir = try zc.resolved_graph.checkManifestBytes(a, io, "core_dir.tsv", m_core_dir);
        defer r_cdir.deinit(a);
        try std.testing.expect(hasFindingId(&r_cdir, "ZC-READ"));

        try tmp.dir.writeFile(io, .{
            .sub_path = "packages/quicksilver-core/core_imports_missing.zig",
            .data = "pub const sub = @import(\"no_such_core_sub.zig\");\n",
        });
        const m_core_miss = try std.fmt.allocPrint(a, "CORE_ROOT\t{s}/packages/quicksilver-core/core_imports_missing.zig\n", .{root_abs});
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
            "CORE_ROOT\t{s}/packages/quicksilver-core/root.zig\nNON_CORE_ROOT\t{s}/consumer/nc_imports_dir.zig\n",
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
            "CORE_ROOT\t{s}/packages/quicksilver-core/root.zig\nNON_CORE_ROOT\t{s}/consumer/nc_imports_missing.zig\n",
            .{ root_abs, root_abs },
        );
        defer a.free(m_nc_miss);
        var r_ncmiss = try zc.resolved_graph.checkManifestBytes(a, io, "nc_miss.tsv", m_nc_miss);
        defer r_ncmiss.deinit(a);
        try std.testing.expect(hasFindingId(&r_ncmiss, "ZC-READ"));
    }
}

// ── Test 17: Live table invariants & `FS-1` raw filesystem primitive fixtures ──

pub fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0) return true;
    if (haystack.len < needle.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}

/// The row without its exceptions: a fixture has none of the files that they name.
pub fn findLiveRow(id: []const u8) ?zc.Row {
    for (zc.table.rows) |live| {
        var row = live;
        row.except = &.{};
        if (std.mem.eql(u8, row.id, id)) return row;
    }
    return null;
}

pub fn runFsRowFixture(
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

// ── Test 18d: `FS-N5` (`extern_gate` + D5 owner rows + B2) and `FS-N6` (`no_inline_asm`) ──

pub fn runExternGateFixture(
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
        .{ .path = "packages/quicksilver-core/backend/cuda_api.zig", .src = "pub const X = 0;\n" },
        .{ .path = "packages/quicksilver-core/backend/registry.zig", .src = "pub const X = 0;\n" },
        .{ .path = "packages/quicksilver-core/backend/backend.zig", .src = "pub const X = 0;\n" },
        .{ .path = "packages/quicksilver-core/backend/metal.zig", .src = "pub extern \"c\" fn qs_buffer_create() void;\n" },
        .{ .path = "packages/quickdevice/src/observe.zig", .src = "const c_ffi = struct { pub extern \"c\" fn qd_observe(p: ?*anyopaque) c_int; };\n" },
        .{ .path = "packages/quickdevice/src/objc_pool.zig", .src = "const raw_pool = struct { extern \"c\" fn objc_autoreleasePoolPush() ?*anyopaque; };\n" },
        .{ .path = "packages/quickmlx/src/linalg.zig", .src = "const accel = struct { extern \"c\" fn @\"spotrf$NEWLAPACK\"() void; };\n" },
        .{ .path = "packages/quickmlx/src/host_libm.zig", .src = "const sys = struct { extern \"c\" fn expf(x: f32) f32; };\n" },
        .{ .path = "packages/fsopen/src/plugin_boundary.zig", .src = "extern \"c\" fn dlopen(p: [*:0]const u8, f: c_int) ?*anyopaque;\n" },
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

// ── Test 18: ENV-Z (ENV-1a, ENV-1b, ENV-2, ENV-3, ENV-4) V6 fixtures against production table rows ──

pub fn findTableRow(comptime id: []const u8) zc.Row {
    return comptime blk: {
        for (zc.table.rows) |row| {
            if (std.mem.eql(u8, row.id, id)) break :blk row;
        }
        @compileError("missing table.zig row: " ++ id);
    };
}

pub fn checkWithEnvRows(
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

// ── Test 26: Rule EP-1 (error_path_coverage) trigger, binding, spread, listing, ratchet, and negative run ──

pub fn runEp1MultiFile(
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

test "live table invariants: unique row ids, sorted families, non-empty allow .name pins, and all rows/*.zig registered" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    // 1. Every row id is unique across the joined table.
    for (zc.table.rows, 0..) |row, i| {
        for (zc.table.rows[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, row.id, other.id));
        }
    }

    // 2. Every allow entry in `table.rows` and `table.computed_allow` must pin `.name` (E3).
    for (zc.table.rows) |row| {
        for (row.allow) |al| {
            try std.testing.expect(al.name != null and al.name.?.len > 0);
        }
    }
    for (zc.table.computed_allow) |al| {
        try std.testing.expect(al.name != null and al.name.?.len > 0);
    }

    // An exception names one Zig file, at least one name, and a reason.
    for (zc.table.rows) |row| {
        for (row.except) |e| {
            try std.testing.expect(std.mem.endsWith(u8, e.path, ".zig"));
            try std.testing.expect(e.names.len > 0 and e.reason.len > 0);
        }
    }

    // 3. Every `tools/zigcheck/rows/<family>.zig` file on disk is registered in `table.families`.
    if (zc_test_opts.repo_root) |repo_root| {
        const rows_dir_path = try std.fs.path.join(a, &.{ repo_root, "tools/zigcheck/rows" });
        defer a.free(rows_dir_path);
        var dir = try std.Io.Dir.openDirAbsolute(io, rows_dir_path, .{ .iterate = true });
        defer dir.close(io);
        var it = dir.iterate();
        var disk_count: usize = 0;
        while (try it.next(io)) |ent| {
            if (!std.mem.endsWith(u8, ent.name, ".zig")) continue;
            disk_count += 1;
            const stem = ent.name[0 .. ent.name.len - ".zig".len];
            var found = false;
            inline for (zc.table.families) |fam| {
                if (std.mem.eql(u8, fam.name, stem)) {
                    found = true;
                    break;
                }
            }
            try std.testing.expect(found);
        }
        try std.testing.expectEqual(zc.table.families.len, disk_count);
    }
}

test "pathInScope: an entry ending in / matches below it; any other entry matches itself or below, not a longer name" {
    const cases = [_]struct { path: []const u8, entry: []const u8, want: bool }{
        .{ .path = "src/a.zig", .entry = "", .want = true },
        .{ .path = "src/a.zig", .entry = "src/", .want = true },
        .{ .path = "src/x/a.zig", .entry = "src/", .want = true },
        .{ .path = "srcx/a.zig", .entry = "src/", .want = false },
        .{ .path = "src/foo.zig", .entry = "src/foo.zig", .want = true },
        .{ .path = "src/foo/a.zig", .entry = "src/foo", .want = true },
        .{ .path = "src/foobar.zig", .entry = "src/foo", .want = false },
        .{ .path = "packages/quickgroup-x/a.zig", .entry = "packages/quickgroup-", .want = false },
        .{ .path = "src/foo.zig", .entry = "src/foo.zig/", .want = false },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.want, zc.pathInScope(c.path, &.{c.entry}));
    }
    try std.testing.expect(!zc.pathInScope("src/a.zig", &.{}));
}

test "a path entry that matches no file is ZC-SCOPE, also beside one that matches" {
    const a = std.testing.allocator;
    const scoped: zc.Row = .{
        .id = "R-DEAD-SCOPE",
        .added_by = "test",
        .scope = &.{ "src/", "src/moved_away.zig" },
        .rule = .{ .no_builtin = &.{"@cImport"} },
    };
    const exempt: zc.Row = .{
        .id = "R-DEAD-EXEMPT",
        .added_by = "test",
        .scope = &.{""},
        .rule = .{ .extern_gate = .{ .exempt_prefixes = &.{ "src/live.zig", "src/gone.zig" } } },
    };
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tree/src");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/src/live.zig", .data = "pub const x: u32 = 1;\n" });
    const tree_path = try tmp.dir.realPathFileAlloc(io, "tree", a);
    defer a.free(tree_path);
    var r = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, &.{ scoped, exempt }, NO_ALLOW);
    defer r.deinit(a);
    var dead: [2][]const u8 = undefined;
    var n: usize = 0;
    for (r.findings.items) |f| {
        if (!std.mem.eql(u8, f.row_id, "ZC-SCOPE")) continue;
        try std.testing.expect(n < dead.len);
        dead[n] = f.path;
        n += 1;
    }
    try std.testing.expectEqual(@as(usize, 2), n);
    try std.testing.expectEqualStrings("src/moved_away.zig", dead[0]);
    try std.testing.expectEqualStrings("src/gone.zig", dead[1]);
}

test "a whole-repository run whose metal_units.zig moved reports MU-2 instead of skipping it" {
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, "tree/packages/quickgroup-catalog");
    try tmp.dir.writeFile(io, .{ .sub_path = "tree/packages/quickgroup-catalog/metal_units.zig", .data = "pub const units = .{};\n" });
    const tree_path = try tmp.dir.realPathFileAlloc(io, "tree", a);
    defer a.free(tree_path);

    const no_rows: []const zc.Row = &.{};
    var whole = try zc.checkTreeWithOptions(a, io, tree_path, .{}, no_rows, NO_ALLOW);
    defer whole.deinit(a);
    try std.testing.expect(hasFindingId(&whole, "MU-2"));

    var fixture = try zc.checkTreeWithOptions(a, io, tree_path, .{ .whole_repo = false }, no_rows, NO_ALLOW);
    defer fixture.deinit(a);
    try std.testing.expect(!hasFindingId(&fixture, "MU-2"));
}

test "an exception covers its names in its file, and nothing else" {
    const a = std.testing.allocator;
    const row: zc.Row = .{
        .id = "R-EXCEPT",
        .added_by = "test",
        .scope = &.{""},
        .except = &.{.{ .path = "tools/gen.zig", .names = &.{"alpha"}, .reason = "test" }},
        .rule = .{ .names_only_in_owners = .{ .names = &.{ .{ .exact = "alpha" }, .{ .exact = "beta" } } } },
    };

    // However often the name occurs.
    {
        var r = try zc.checkSource(a, "tools/gen.zig", "const x = q.alpha;\nconst y = q.alpha;\n", &.{row}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 0), r.findings.items.len);
    }
    // Another name in the same file.
    {
        var r = try zc.checkSource(a, "tools/gen.zig", "const x = q.alpha;\nconst y = q.beta;\n", &.{row}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("R-EXCEPT", r.findings.items[0].row_id);
        try std.testing.expectEqual(@as(u32, 2), r.findings.items[0].line);
    }
    // The same file name in another folder. The exception itself has no hit then.
    {
        var r = try zc.checkSource(a, "tools/moved/gen.zig", "const x = q.alpha;\n", &.{row}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 2), r.findings.items.len);
        try std.testing.expect(hasFindingId(&r, "R-EXCEPT"));
        try std.testing.expect(hasFindingId(&r, "ZC-STALE"));
    }
    // One name that is needed does not hide one that is not.
    {
        var two = row;
        two.except = &.{.{ .path = "tools/gen.zig", .names = &.{ "alpha", "beta" }, .reason = "test" }};
        var r = try zc.checkSource(a, "tools/gen.zig", "const x = q.alpha;\n", &.{two}, NO_ALLOW);
        defer r.deinit(a);
        try std.testing.expectEqual(@as(usize, 1), r.findings.items.len);
        try std.testing.expectEqualStrings("ZC-STALE", r.findings.items[0].row_id);
        try std.testing.expect(std.mem.indexOf(u8, r.findings.items[0].message, "'beta'") != null);
    }
}

test "MO-1 finds the process default in a file that may use only the field" {
    const a = std.testing.allocator;
    const live = for (zc.table.rows) |row| {
        if (std.mem.eql(u8, row.id, "MO-1")) break row;
    } else return error.MissingRow;
    const src = "const f = q.math_order;\nconst x = q.defaultOrder();\n";
    var r = try zc.checkSource(a, "packages/quickgroup-fusion/src/gen_table.zig", src, &.{live}, NO_ALLOW);
    defer r.deinit(a);
    var hits: usize = 0;
    for (r.findings.items) |f| {
        if (std.mem.eql(u8, f.row_id, "MO-1")) hits += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), hits);
}

/// A statement that breaks `rule`, or null for the kinds that name functions or tests of certain files.
fn plantedStatement(a: std.mem.Allocator, rule: zc.Rule) !?[]u8 {
    const p = std.fmt.allocPrint;
    return switch (rule) {
        .forbid_names_in_decls, .no_self_after_rmw, .error_path_coverage => null,
        .no_builtin => |names| try p(a, "_ = {s}(q);", .{names[0]}),
        .no_embed_suffixes => |suffixes| try p(a, "_ = @embedFile(\"a{s}\");", .{suffixes[0]}),
        .names_only_in_owners => |spec| if (spec.names.len == 0)
            try p(a, "_ = q.{s}(1);", .{spec.method_calls[0]})
        else switch (spec.names[0]) {
            .exact => |s| try p(a, "_ = q.{s}; }}\nfn {s}() void {{", .{ s, s }),
            .prefix => |s| try p(a, "_ = q.{s}x; }}\nfn {s}x() void {{", .{ s, s }),
            .camel_prefix => |s| try p(a, "_ = q.{s}Xx; }}\nfn {s}Xx() void {{", .{ s, s }),
            .suffix => |s| try p(a, "_ = q.@\"x{s}\"; }}\nfn @\"x{s}\"() void {{", .{ s, s }),
        },
        .align_only_names => |names| try p(a, "_ = q.{s} + 1;", .{names[0]}),
        .strings_only_in_owners => |strings| try p(a, "_ = \"{s}\";", .{strings[0]}),
        .strings_match_only_in_owners => |spec| if (spec.exact.len > 0)
            try p(a, "_ = \"{s}\";", .{spec.exact[0]})
        else if (spec.prefixes.len > 0)
            try p(a, "_ = \"{s}\";", .{spec.prefixes[0]})
        else if (spec.suffixes.len > 0)
            try p(a, "_ = \"{s}\";", .{spec.suffixes[0]})
        else
            try p(a, "_ = \"{s}\";", .{spec.contains[0]}),
        .no_binop_on_field => |spec| try p(a, "q.{s} += 1;", .{spec.fields[0]}),
        .untrusted_git_subcommands => |spec| try p(a, "q.run(.{s}, .{{ .git_args = &.{{\"push\"}} }});", .{spec.tool_rows[0]}),
        .receiver_aware_calls => |spec| try p(a, "_ = q.{s}(1);", .{spec.owner_module_methods[0]}),
        .literal_arg => |spec| try p(a, "_ = @import(\"{s}\").{s}(q, q, q, q, q);", .{ spec.import_module, spec.callees[0].name }),
        .std_path_gate => try p(a, "_ = @import(\"std\").fs.cwd();", .{}),
        .extern_gate => |spec| try p(a, "}}\nextern \"c\" fn {s}planted() void;\nfn g() void {{", .{
            if (spec.match_prefixes.len > 0) spec.match_prefixes[0] else "",
        }),
        .import_member_gate => |spec| try p(a, "_ = @import(\"{s}\").planted();", .{spec.import_modules[0]}),
        .no_inline_asm => try p(a, "asm volatile (\"nop\");", .{}),
        .no_error_dropping_handlers => try p(a, "q.f() catch {{}};", .{}),
        .no_method_on_call_result => |spec| try p(a, "_ = q.{s}().{s}(1);", .{ spec.factory_callees[0], spec.forbidden_methods[0] }),
        .no_ptr_field_access_on_abi_types => |spec| try p(a, "}}\nfn g(e: *const q.{s}) void {{ _ = e.x;", .{spec.abi_type_names[0]}),
        .no_raw_mul_in_len_guard => try p(a, "if (q.len < q.a * q.b) return;", .{}),
        .no_literal_launch_size => |spec| try p(a, "q.launchThreads(q, .{{ 1, 1, 1 }}, .{{ {d}, 1, 1 }});", .{spec.forbidden_value}),
        .no_call_with_arg => |spec| try p(a, "q.{s}(q, q, q.{s});", .{ spec.callees[0].name, spec.arg_names[0] }),
        .no_unrecorded_neg_one_return => try p(a, "_ = @import(\"../packages/quickmlx/src/mlx.zig\");", .{}),
        .no_offset_to_unsigned_index => try p(a, "_ = @as(usize, @intCast(q.offset));", .{}),
        .no_try_in_assigned_literal => try p(a, "q.x = .{{ .p = try q.d() }};", .{}),
    };
}

test "every live row checks a file in a new folder of its scope" {
    const a = std.testing.allocator;
    var missed: std.ArrayListUnmanaged(u8) = .empty;
    defer missed.deinit(a);
    var rows_checked: usize = 0;
    for (zc.table.rows) |row| {
        const stmt = try plantedStatement(a, row.rule) orelse continue;
        defer a.free(stmt);
        const src = try std.fmt.allocPrint(a, "pub fn f(q: anytype) !void {{ {s} }}\n", .{stmt});
        defer a.free(src);
        var folders: usize = 0;
        for (row.scope) |scope| {
            if (scope.len > 0 and scope[scope.len - 1] != '/') continue; // one file
            folders += 1;
            const path = try std.fmt.allocPrint(a, "{s}new_folder/a.zig", .{scope});
            defer a.free(path);
            var r = try zc.checkSource(a, path, src, &.{row}, NO_ALLOW);
            defer r.deinit(a);
            for (r.findings.items) |f| {
                if (std.mem.eql(u8, f.row_id, row.id) and std.mem.eql(u8, f.path, path)) break;
            } else try missed.print(a, "{s} in {s}: {s}", .{ row.id, path, src });
            if (hasFindingId(&r, "ZC-PARSE")) try missed.print(a, "does not parse: {s}: {s}", .{ row.id, src });
        }
        if (folders > 0) rows_checked += 1;
    }
    try std.testing.expectEqualStrings("", missed.items);
    try std.testing.expect(rows_checked >= 80);
}

test {
    _ = @import("ep1.zig");
    _ = @import("import_closure.zig");
    _ = @import("kernel_coverage.zig");
    _ = @import("mlx_attribution.zig");
    _ = @import("resolved_graph.zig");
    _ = @import("root.zig");
    _ = @import("roots.zig");
    _ = @import("rules.zig");
    _ = @import("table.zig");
    _ = @import("walk.zig");
    _ = @import("zon_paths.zig");
    _ = @import("vendored_json.zig");
}
