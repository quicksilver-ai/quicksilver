// SPDX-License-Identifier: Apache-2.0
//! Static `JSON-1-VENDOR` guard for the materialized vendored `mlx_serve_text` adapter (#1742).
//!
//! When `.quickpack/quicktok/.quickpack/libs/mlx_serve_text/src` is present on disk, verifies
//! that every non-test production `.zig` file routes JSON parsing through the single
//! depth-bounded owner `sdk/util/json_text.zig` — forbidding direct `std.json.parseFromSlice*`,
//! `std.json.parseFromTokenSource*`, `std.json.parseFromValue*`, `std.json.Value.jsonParse*`,
//! `std.json.Scanner`, `std.json.Reader`, `std.json` alias bindings, and duplicate
//! `checkNestingDepth` / `checkJsonNestingDepth` declarations outside `sdk/util/json_text.zig`.

const std = @import("std");
const Ast = std.zig.Ast;
const root = @import("root.zig");
const walk = @import("walk.zig");
const ast = @import("ast.zig");

pub const RULE_ID = "JSON-1-VENDOR";
pub const VENDORED_SUBPATH = ".quickpack/quicktok/.quickpack/libs/mlx_serve_text/src";
pub const OWNER_REL_PATH = "sdk/util/json_text.zig";

const FORBIDDEN_JSON_MEMBERS = [_][]const u8{
    "parseFromSlice",
    "parseFromSliceLeaky",
    "parseFromTokenSource",
    "parseFromTokenSourceLeaky",
    "parseFromValue",
    "parseFromValueLeaky",
    "Scanner",
    "Reader",
};

const FORBIDDEN_VALUE_MEMBERS = [_][]const u8{
    "jsonParse",
    "jsonParseFromValue",
};

fn isForbiddenJsonMember(name: []const u8) bool {
    for (FORBIDDEN_JSON_MEMBERS) |m| {
        if (std.mem.eql(u8, name, m)) return true;
    }
    return false;
}

fn isForbiddenValueMember(name: []const u8) bool {
    for (FORBIDDEN_VALUE_MEMBERS) |m| {
        if (std.mem.eql(u8, name, m)) return true;
    }
    return false;
}

fn isImportStd(tree: *const Ast, node: Ast.Node.Index) bool {
    switch (tree.nodeTag(node)) {
        .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
            const bname = tree.tokenSlice(tree.nodeMainToken(node));
            if (!std.mem.eql(u8, bname, "@import")) return false;
            var buf: [2]Ast.Node.Index = undefined;
            const params = tree.builtinCallParams(&buf, node) orelse return false;
            if (params.len != 1) return false;
            if (tree.nodeTag(params[0]) != .string_literal) return false;
            const lit = tree.tokenSlice(tree.nodeMainToken(params[0]));
            return std.mem.eql(u8, lit, "\"std\"");
        },
        else => return false,
    }
}

fn isStdRef(tree: *const Ast, node: Ast.Node.Index, std_aliases: []const []const u8) bool {
    var cur = node;
    while (tree.nodeTag(cur) == .grouped_expression) {
        cur = tree.nodeData(cur).node_and_token[0];
    }
    if (isImportStd(tree, cur)) return true;
    if (tree.nodeTag(cur) == .identifier) {
        const name = tree.tokenSlice(tree.nodeMainToken(cur));
        for (std_aliases) |alias| {
            if (std.mem.eql(u8, name, alias)) return true;
        }
    }
    return false;
}

fn isStdJsonExpr(tree: *const Ast, node: Ast.Node.Index, std_aliases: []const []const u8) bool {
    var cur = node;
    while (tree.nodeTag(cur) == .grouped_expression) {
        cur = tree.nodeData(cur).node_and_token[0];
    }
    if (tree.nodeTag(cur) != .field_access) return false;
    const lhs, const field_tok = tree.nodeData(cur).node_and_token;
    if (!std.mem.eql(u8, tree.tokenSlice(field_tok), "json")) return false;
    return isStdRef(tree, lhs, std_aliases);
}

fn isStdJsonValueExpr(tree: *const Ast, node: Ast.Node.Index, std_aliases: []const []const u8) bool {
    var cur = node;
    while (tree.nodeTag(cur) == .grouped_expression) {
        cur = tree.nodeData(cur).node_and_token[0];
    }
    if (tree.nodeTag(cur) != .field_access) return false;
    const lhs, const field_tok = tree.nodeData(cur).node_and_token;
    if (!std.mem.eql(u8, tree.tokenSlice(field_tok), "Value")) return false;
    return isStdJsonExpr(tree, lhs, std_aliases);
}

fn lineCol(source: []const u8, offset: usize) struct { line: u32, col: u32 } {
    var line: u32 = 1;
    var last_nl: usize = 0;
    const end = @min(offset, source.len);
    for (source[0..end], 0..) |c, i| {
        if (c == '\n') {
            line += 1;
            last_nl = i + 1;
        }
    }
    return .{ .line = line, .col = @intCast((end - last_nl) + 1) };
}

fn checkSourceBytes(
    allocator: std.mem.Allocator,
    display_path: []const u8,
    rel_path: []const u8,
    bytes: []const u8,
    report: *root.Report,
) !void {
    if (std.mem.eql(u8, rel_path, OWNER_REL_PATH)) return;

    if (!std.unicode.utf8ValidateSlice(bytes) or std.mem.indexOfScalar(u8, bytes, 0) != null) {
        try report.addFinding(allocator, display_path, 1, 1, "ZC-BYTES", "vendored .zig file is not valid NUL-free UTF-8", "");
        return;
    }

    const sentinel_buf = try allocator.allocSentinel(u8, bytes.len, 0);
    defer allocator.free(sentinel_buf);
    @memcpy(sentinel_buf, bytes);

    var tree = try Ast.parse(allocator, sentinel_buf, .{ .mode = .zig });
    defer tree.deinit(allocator);
    if (tree.errors.len > 0) {
        const loc = lineCol(bytes, tree.tokenStart(tree.errors[0].token));
        try report.addFinding(allocator, display_path, loc.line, loc.col, "ZC-PARSE", "syntax error in vendored mlx_serve_text .zig file", "");
        return;
    }

    var std_aliases: std.ArrayListUnmanaged([]const u8) = .empty;
    defer std_aliases.deinit(allocator);

    // Pass 1: collect top-level and local `const <alias> = @import("std")` bindings outside test blocks.
    const CollectCtx = struct {
        allocator: std.mem.Allocator,
        tree: *const Ast,
        aliases: *std.ArrayListUnmanaged([]const u8),
    };
    const CollectHooks = struct {
        pub fn enter(ctx: *CollectCtx, node: Ast.Node.Index) !bool {
            const t = ctx.tree;
            if (t.nodeTag(node) == .test_decl) return false;
            if (t.fullVarDecl(node)) |vd| {
                if (vd.ast.init_node.unwrap()) |init_n| {
                    if (isImportStd(t, init_n)) {
                        const name_tok = vd.ast.mut_token + 1;
                        if (t.tokenTag(name_tok) == .identifier) {
                            try ctx.aliases.append(ctx.allocator, t.tokenSlice(name_tok));
                        }
                    }
                }
            }
            return true;
        }
    };
    var cctx: CollectCtx = .{ .allocator = allocator, .tree = &tree, .aliases = &std_aliases };
    try ast.walk(allocator, &tree, &cctx, CollectHooks);

    // Pass 2: flag direct `std.json` parses/Scanner/Reader, `std.json` alias bindings,
    // `@field(std.json, ...)`, and duplicate depth-guard function declarations outside `test` blocks.
    const ScanCtx = struct {
        allocator: std.mem.Allocator,
        tree: *const Ast,
        display_path: []const u8,
        bytes: []const u8,
        std_aliases: []const []const u8,
        report: *root.Report,
    };
    const ScanHooks = struct {
        pub fn enter(ctx: *ScanCtx, node: Ast.Node.Index) !bool {
            const t = ctx.tree;
            if (t.nodeTag(node) == .test_decl) return false;

            switch (t.nodeTag(node)) {
                .field_access => {
                    const lhs, const field_tok = t.nodeData(node).node_and_token;
                    const member = t.tokenSlice(field_tok);
                    if (isStdJsonExpr(t, lhs, ctx.std_aliases) and isForbiddenJsonMember(member)) {
                        const loc = lineCol(ctx.bytes, t.tokenStart(field_tok));
                        const msg = try std.fmt.allocPrint(
                            ctx.allocator,
                            "direct `std.json.{s}` forbidden in vendored mlx_serve_text outside `{s}`",
                            .{ member, OWNER_REL_PATH },
                        );
                        defer ctx.allocator.free(msg);
                        try ctx.report.addFinding(ctx.allocator, ctx.display_path, loc.line, loc.col, RULE_ID, msg, "");
                    } else if (isStdJsonValueExpr(t, lhs, ctx.std_aliases) and isForbiddenValueMember(member)) {
                        const loc = lineCol(ctx.bytes, t.tokenStart(field_tok));
                        const msg = try std.fmt.allocPrint(
                            ctx.allocator,
                            "direct `std.json.Value.{s}` forbidden in vendored mlx_serve_text outside `{s}`",
                            .{ member, OWNER_REL_PATH },
                        );
                        defer ctx.allocator.free(msg);
                        try ctx.report.addFinding(ctx.allocator, ctx.display_path, loc.line, loc.col, RULE_ID, msg, "");
                    }
                },
                .builtin_call_two, .builtin_call_two_comma, .builtin_call, .builtin_call_comma => {
                    const btok = t.nodeMainToken(node);
                    if (std.mem.eql(u8, t.tokenSlice(btok), "@field")) {
                        var buf: [2]Ast.Node.Index = undefined;
                        if (t.builtinCallParams(&buf, node)) |params| {
                            if (params.len >= 1 and (isStdJsonExpr(t, params[0], ctx.std_aliases) or isStdJsonValueExpr(t, params[0], ctx.std_aliases))) {
                                const loc = lineCol(ctx.bytes, t.tokenStart(btok));
                                try ctx.report.addFinding(
                                    ctx.allocator,
                                    ctx.display_path,
                                    loc.line,
                                    loc.col,
                                    RULE_ID,
                                    "dynamic `@field(std.json, ...)` forbidden in vendored mlx_serve_text",
                                    "",
                                );
                            }
                        }
                    }
                },
                .fn_proto_simple, .fn_proto_multi, .fn_proto_one, .fn_proto => {
                    var buf: [1]Ast.Node.Index = undefined;
                    const fp = t.fullFnProto(&buf, node) orelse return true;
                    const name_tok = fp.name_token orelse return true;
                    const fname = t.tokenSlice(name_tok);
                    if (std.mem.eql(u8, fname, "checkNestingDepth") or std.mem.eql(u8, fname, "checkJsonNestingDepth")) {
                        const loc = lineCol(ctx.bytes, t.tokenStart(name_tok));
                        const msg = try std.fmt.allocPrint(
                            ctx.allocator,
                            "duplicate depth guard `{s}` forbidden in vendored mlx_serve_text outside `{s}`",
                            .{ fname, OWNER_REL_PATH },
                        );
                        defer ctx.allocator.free(msg);
                        try ctx.report.addFinding(ctx.allocator, ctx.display_path, loc.line, loc.col, RULE_ID, msg, "");
                    }
                },
                else => {
                    if (t.fullVarDecl(node)) |vd| {
                        if (vd.ast.init_node.unwrap()) |init_n| {
                            if (isStdJsonExpr(t, init_n, ctx.std_aliases)) {
                                const loc = lineCol(ctx.bytes, t.tokenStart(vd.ast.mut_token));
                                try ctx.report.addFinding(
                                    ctx.allocator,
                                    ctx.display_path,
                                    loc.line,
                                    loc.col,
                                    RULE_ID,
                                    "binding `std.json` as an alias is forbidden in vendored mlx_serve_text",
                                    "",
                                );
                            }
                        }
                    }
                },
            }
            return true;
        }
    };
    var sctx: ScanCtx = .{
        .allocator = allocator,
        .tree = &tree,
        .display_path = display_path,
        .bytes = bytes,
        .std_aliases = std_aliases.items,
        .report = report,
    };
    try ast.walk(allocator, &tree, &sctx, ScanHooks);
}

/// Checks a materialized vendored `mlx_serve_text/src` directory tree.
/// When `allow_missing` is true and `adapter_src_dir` does not exist, returns cleanly.
pub fn checkVendoredSrcDir(
    allocator: std.mem.Allocator,
    io: std.Io,
    adapter_src_dir: []const u8,
    display_prefix: []const u8,
    allow_missing: bool,
    report: *root.Report,
) !void {
    var files = try walk.collectZigFiles(allocator, io, adapter_src_dir, .{
        .allow_missing_root = allow_missing,
        .use_git_sources = false,
    }, report);
    defer {
        for (files.items) |*f| f.deinit(allocator);
        files.deinit(allocator);
    }
    if (files.items.len == 0) {
        if (!allow_missing and report.findings.items.len == 0) {
            try report.addFinding(
                allocator,
                display_prefix,
                1,
                1,
                RULE_ID,
                "materialized mlx_serve_text source directory is missing or contains no .zig files",
                "",
            );
        }
        return;
    }

    var saw_owner = false;
    for (files.items) |f| {
        if (std.mem.eql(u8, f.rel_path, OWNER_REL_PATH)) saw_owner = true;
        const display_path = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ display_prefix, f.rel_path });
        defer allocator.free(display_path);
        try checkSourceBytes(allocator, display_path, f.rel_path, f.bytes, report);
    }
    if (!saw_owner) {
        try report.addFinding(
            allocator,
            display_prefix,
            1,
            1,
            RULE_ID,
            "materialized mlx_serve_text is missing depth-bounded JSON owner `sdk/util/json_text.zig`",
            "",
        );
    }
}

/// Checks `.quickpack/quicktok/.quickpack/libs/mlx_serve_text/src` under `root_dir` when materialized.
pub fn checkMaterializedMlxServe(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    report: *root.Report,
) !void {
    const adapter_src = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_dir, VENDORED_SUBPATH });
    defer allocator.free(adapter_src);
    try checkVendoredSrcDir(allocator, io, adapter_src, VENDORED_SUBPATH, true, report);
}

/// Strict variant used after `scripts/quicktok/fetch-adapter.sh` in CI: fails closed if the
/// materialized `mlx_serve_text` source directory is missing or empty.
pub fn checkMaterializedMlxServeRequired(
    allocator: std.mem.Allocator,
    io: std.Io,
    root_dir: []const u8,
    report: *root.Report,
) !void {
    const adapter_src = try std.fmt.allocPrint(allocator, "{s}/{s}", .{ root_dir, VENDORED_SUBPATH });
    defer allocator.free(adapter_src);
    try checkVendoredSrcDir(allocator, io, adapter_src, VENDORED_SUBPATH, false, report);
}

test "JSON-1-VENDOR (#1742): catches direct std.json parses, aliases, and duplicate guards in vendored mlx_serve_text" {
    const a = std.testing.allocator;
    const io = std.testing.io;

    const bad_cases = [_][]const u8{
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, s: []const u8) !void { _ = try std.json.parseFromSlice(std.json.Value, al, s, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, s: []const u8) !void { _ = try std.json.parseFromSliceLeaky(std.json.Value, al, s, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, src: anytype) !void { _ = try std.json.parseFromTokenSource(std.json.Value, al, src, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, v: std.json.Value) !void { _ = try std.json.Value.jsonParseFromValue(al, v, .{}); }\n",
        "const std = @import(\"std\");\npub fn f(s: []const u8) void { var sc = std.json.Scanner.initCompleteInput(std.testing.allocator, s); sc.deinit(); }\n",
        "const std = @import(\"std\");\nconst j = std.json;\npub fn f(al: std.mem.Allocator, s: []const u8) !void { _ = try j.parseFromSlice(std.json.Value, al, s, .{}); }\n",
        "const std = @import(\"std\");\npub fn f() void { _ = @field(std.json, \"parseFromSlice\"); }\n",
        "pub fn checkNestingDepth(raw: []const u8, max: usize) bool { _ = raw; _ = max; return true; }\n",
    };

    for (bad_cases) |src| {
        var r_bad: root.Report = .{};
        defer r_bad.deinit(a);
        try checkSourceBytes(a, "vendor/host/chat/tools/bad.zig", "host/chat/tools/bad.zig", src, &r_bad);
        try std.testing.expect(r_bad.findings.items.len > 0);
        try std.testing.expectEqualStrings(RULE_ID, r_bad.findings.items[0].row_id);

        // Owner file is permitted.
        var r_owner: root.Report = .{};
        defer r_owner.deinit(a);
        try checkSourceBytes(a, "vendor/" ++ OWNER_REL_PATH, OWNER_REL_PATH, src, &r_owner);
        try std.testing.expectEqual(@as(usize, 0), r_owner.findings.items.len);

        // Production functions inside `*_test.zig` (e.g. `sdk/tokenizer/tokenizer_test.zig`'s
        // exported `hasByteLevel`) are scanned; only `.test_decl` blocks are skipped.
        var r_testfile: root.Report = .{};
        defer r_testfile.deinit(a);
        try checkSourceBytes(a, "vendor/sdk/tokenizer/tokenizer_test.zig", "sdk/tokenizer/tokenizer_test.zig", src, &r_testfile);
        try std.testing.expect(r_testfile.findings.items.len > 0);
        try std.testing.expectEqualStrings(RULE_ID, r_testfile.findings.items[0].row_id);
    }

    // Positive control: callers using json_text.parseFromSlice + std.json.Stringify + test-block parse pass.
    const ok_src =
        \\const std = @import("std");
        \\const json_text = @import("../../../sdk/util/json_text.zig");
        \\pub fn f(al: std.mem.Allocator, s: []const u8) ![]u8 {
        \\    var p = try json_text.parseFromSlice(std.json.Value, al, s, .{});
        \\    defer p.deinit();
        \\    return std.json.Stringify.valueAlloc(al, p.value, .{});
        \\}
        \\test "unit test may call std.json.parseFromSlice" {
        \\    var p = try std.json.parseFromSlice(std.json.Value, std.testing.allocator, "{}", .{});
        \\    defer p.deinit();
        \\}
        \\
    ;
    var r_ok: root.Report = .{};
    defer r_ok.deinit(a);
    try checkSourceBytes(a, "vendor/host/chat/tools/ok.zig", "host/chat/tools/ok.zig", ok_src, &r_ok);
    try std.testing.expectEqual(@as(usize, 0), r_ok.findings.items.len);

    // End-to-end directory walk: missing dir is clean; missing owner fails closed; clean tree passes.
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_root);

    var r_missing: root.Report = .{};
    defer r_missing.deinit(a);
    try checkMaterializedMlxServe(a, io, tmp_root, &r_missing);
    try std.testing.expectEqual(@as(usize, 0), r_missing.findings.items.len);

    // Required mode fails closed when the materialized adapter directory is missing or empty.
    var r_req_missing: root.Report = .{};
    defer r_req_missing.deinit(a);
    try checkMaterializedMlxServeRequired(a, io, tmp_root, &r_req_missing);
    try std.testing.expect(r_req_missing.findings.items.len > 0);

    try tmp.dir.createDirPath(io, VENDORED_SUBPATH);
    var r_req_empty: root.Report = .{};
    defer r_req_empty.deinit(a);
    try checkMaterializedMlxServeRequired(a, io, tmp_root, &r_req_empty);
    try std.testing.expectEqual(@as(usize, 1), r_req_empty.findings.items.len);
    try std.testing.expectEqualStrings(RULE_ID, r_req_empty.findings.items[0].row_id);

    try tmp.dir.createDirPath(io, VENDORED_SUBPATH ++ "/host/chat/tools");
    try tmp.dir.writeFile(io, .{ .sub_path = VENDORED_SUBPATH ++ "/host/chat/tools/ok.zig", .data = ok_src });

    var r_no_owner: root.Report = .{};
    defer r_no_owner.deinit(a);
    try checkMaterializedMlxServe(a, io, tmp_root, &r_no_owner);
    try std.testing.expectEqual(@as(usize, 1), r_no_owner.findings.items.len);
    try std.testing.expectEqualStrings(RULE_ID, r_no_owner.findings.items[0].row_id);

    try tmp.dir.createDirPath(io, VENDORED_SUBPATH ++ "/sdk/util");
    try tmp.dir.writeFile(io, .{ .sub_path = VENDORED_SUBPATH ++ "/" ++ OWNER_REL_PATH, .data = bad_cases[0] });

    var r_clean: root.Report = .{};
    defer r_clean.deinit(a);
    try checkMaterializedMlxServe(a, io, tmp_root, &r_clean);
    try std.testing.expectEqual(@as(usize, 0), r_clean.findings.items.len);

    var r_req_clean: root.Report = .{};
    defer r_req_clean.deinit(a);
    try checkMaterializedMlxServeRequired(a, io, tmp_root, &r_req_clean);
    try std.testing.expectEqual(@as(usize, 0), r_req_clean.findings.items.len);
}

test "error-path: checkVendoredSrcDir, checkMaterializedMlxServe, checkMaterializedMlxServeRequired" {
    const qsgate = @import("qsgate");
    const a = std.testing.allocator;
    const io = std.testing.io;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.createDirPath(io, VENDORED_SUBPATH ++ "/sdk/util");
    try tmp.dir.createDirPath(io, VENDORED_SUBPATH ++ "/host/chat/tools");
    try tmp.dir.writeFile(io, .{
        .sub_path = VENDORED_SUBPATH ++ "/" ++ OWNER_REL_PATH,
        .data = "const std = @import(\"std\");\npub fn ok() void {}\n",
    });
    try tmp.dir.writeFile(io, .{
        .sub_path = VENDORED_SUBPATH ++ "/host/chat/tools/bad.zig",
        .data = "const std = @import(\"std\");\npub fn f(al: std.mem.Allocator, s: []const u8) !void { _ = try std.json.parseFromSlice(std.json.Value, al, s, .{}); }\n",
    });
    const tmp_root = try tmp.dir.realPathFileAlloc(io, ".", a);
    defer a.free(tmp_root);
    const src_dir = try std.fmt.allocPrint(a, "{s}/{s}", .{ tmp_root, VENDORED_SUBPATH });
    defer a.free(src_dir);

    const runs = try qsgate.run(struct {
        fn runCheck(alloc: std.mem.Allocator, r: []const u8, sdir: []const u8, test_io: std.Io) !void {
            var rep1: root.Report = .{};
            defer rep1.deinit(alloc);
            try checkMaterializedMlxServe(alloc, test_io, r, &rep1);
            var rep2: root.Report = .{};
            defer rep2.deinit(alloc);
            try checkMaterializedMlxServeRequired(alloc, test_io, r, &rep2);
            var rep3: root.Report = .{};
            defer rep3.deinit(alloc);
            try checkVendoredSrcDir(alloc, test_io, sdir, VENDORED_SUBPATH, false, &rep3);
        }
    }.runCheck, .{ tmp_root, src_dir, io });
    try std.testing.expect(runs >= 5);
}
