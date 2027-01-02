// SPDX-License-Identifier: Apache-2.0

//! Tests for engine-declared options: `qsrv recipe help` (#1648) and the check before loading (#1656).

const std = @import("std");
const qd = @import("quickdevice");
const qe = @import("quickengine");
const qs = @import("quickserve");

const gpa = std.testing.allocator;

const SPECS = [_]qe.OptionSpec{
    .{ .name = "prefill_chunk", .kind = .integer, .default_json = "512", .min_int = 1, .help = "Prompt tokens per chunk." },
    .{ .name = "draft_model", .kind = .path, .default_json = "\"\"", .help = "Draft model folder." },
    .{ .name = "route", .kind = .choice, .choices = &.{ "auto", "hint8" }, .default_json = "\"auto\"", .applies_to = &.{ "hint8", "hint4l" }, .help = "Weight route." },
};

const DEFAULT_RECIPE =
    \\recipe:
    \\  schema: 2
    \\target:
    \\  endpoint: metal
    \\serve:
    \\  engine_options:
    \\    prefill_chunk: 4096
    \\    draft_model: base-draft
    \\
;

const APPLE10_RECIPE =
    \\recipe:
    \\  schema: 2
    \\  extends: default
    \\target:
    \\  endpoint: metal
    \\  gpu_family: apple10
    \\serve:
    \\  engine_options:
    \\    prefill_chunk: 18432
    \\
;

fn resolveWithFlag(engine_options_flag: ?[]const u8) !qs.recipes.ResolvedServe {
    const buffers = [_]qd.RecipeBuffer{
        .{ .path = "recipes/metal/default.yaml", .bytes = DEFAULT_RECIPE },
        .{ .path = "recipes/metal/apple10.yaml", .bytes = APPLE10_RECIPE },
    };
    var rset = try qd.loadRecipesWithBuffers(gpa, std.testing.io, &buffers, &.{}, "serve", null);
    defer rset.deinit(gpa);
    var device = try qd.testProfile(gpa, .{
        .name = "test-device",
        .vendor = qd.Vendor.apple,
        .arch = qd.Arch.arm64,
        .os = qd.Os.macos,
        .gpu_family = "apple10",
        .vram_gb = @as(u32, 64),
        .endpoints = @as([]const []const u8, &.{"metal"}),
    }, .host);
    defer device.deinit(gpa);
    return qs.recipes.resolveServeConfig(gpa, .{
        .device = &device,
        .backend = "metal",
        .set = &rset,
        .flags = .{ .engine_options_json = engine_options_flag },
    }, null);
}

fn parseSpecs(specs: []const qe.OptionSpec) !qe.OptionsSchema {
    const json = try qe.formatOptionsSchemaJsonAlloc(gpa, specs);
    defer gpa.free(json);
    var diag: qe.OptionsDiagnostic = .{};
    return qe.parseOptionsSchemaJson(gpa, json, &diag);
}

fn expectContains(haystack: []const u8, needle: []const u8) !void {
    errdefer std.debug.print("missing \"{s}\" in:\n{s}\n", .{ needle, haystack });
    try std.testing.expect(std.mem.indexOf(u8, haystack, needle) != null);
}

test "#1648: recipe help prints each declared option with its value and where the value comes from" {
    var schema = try parseSpecs(&SPECS);
    defer schema.deinit();
    var resolved = try resolveWithFlag("{\"route\":\"hint8\",\"extra\":42}");
    defer resolved.deinit(gpa);

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try qs.recipes.formatRecipeHelp(gpa, &out.writer, &resolved, .{ .listed = &schema }, false);
    try std.testing.expectEqualStrings(
        \\Recipe: metal/apple10
        \\
        \\Engine options (set in a recipe's serve.engine_options, or with --engine-options '{"name":value}')
        \\  prefill_chunk  integer  18432       from metal/apple10
        \\                 Prompt tokens per chunk.
        \\                 Default: 512 (min: 1)
        \\  draft_model    path     base-draft  from metal/default
        \\                 Draft model folder.
        \\                 Default: ""
        \\  route          choice   hint8       from --engine-options
        \\                 Weight route.
        \\                 Choices: auto, hint8 | Applies to: hint8, hint4l | Default: auto
        \\  extra          ?        42          from --engine-options (not in the option list)
        \\
    , out.written());

    out.clearRetainingCapacity();
    try qs.recipes.formatRecipeHelp(gpa, &out.writer, &resolved, .{ .listed = &schema }, true);
    try std.testing.expectEqualStrings("{\"recipe_name\":\"metal/apple10\",\"option_list\":\"listed\",\"options\":[" ++
        "{\"name\":\"prefill_chunk\",\"type\":\"integer\",\"value\":18432,\"source\":\"metal/apple10\",\"default\":512,\"min\":1,\"help\":\"Prompt tokens per chunk.\"}," ++
        "{\"name\":\"draft_model\",\"type\":\"path\",\"value\":\"base-draft\",\"source\":\"metal/default\",\"default\":\"\",\"help\":\"Draft model folder.\"}," ++
        "{\"name\":\"route\",\"type\":\"choice\",\"value\":\"hint8\",\"source\":\"flag\",\"default\":\"auto\",\"choices\":[\"auto\",\"hint8\"],\"applies_to\":[\"hint8\",\"hint4l\"],\"help\":\"Weight route.\"}" ++
        "],\"unlisted\":[{\"name\":\"extra\",\"value\":42,\"source\":\"flag\"}]}\n", out.written());
}

test "#1648: recipe help without a list says why and still prints the recipe's values" {
    var resolved = try resolveWithFlag(null);
    defer resolved.deinit(gpa);
    var newer: qe.OptionsSchema = .{ .arena = .init(gpa), .newer_format = true };
    defer newer.deinit();

    const cases = [_]struct { list: qs.recipes.EngineOptionList, state: []const u8, notice: []const u8 }{
        .{ .list = .none, .state = "\"none\"", .notice = "does not declare its options" },
        .{ .list = .{ .not_built = .project }, .state = "\"not_built\"", .notice = "is not built, so its options cannot be described. Build or install it first (`qpk build`)" },
        .{ .list = .{ .not_built = .user }, .state = "\"not_built\"", .notice = "first (`qpk install -g`)" },
        .{ .list = .load_failed, .state = "\"load_failed\"", .notice = "is missing or cannot be loaded" },
        .{ .list = .{ .listed = &newer }, .state = "\"newer_format\"", .notice = "newer format" },
    };
    for (cases) |c| {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        try qs.recipes.formatRecipeHelp(gpa, &out.writer, &resolved, c.list, false);
        try expectContains(out.written(), c.notice);
        try expectContains(out.written(), "  prefill_chunk  18432       from metal/apple10\n");

        out.clearRetainingCapacity();
        try qs.recipes.formatRecipeHelp(gpa, &out.writer, &resolved, c.list, true);
        try expectContains(out.written(), c.state);
    }
}

test "#1648: the command line accepts recipe help with the options of recipe show" {
    const cmd = try qs.cli.parseCommand(&.{ "recipe", "help", "--engine", "qwen4", "--recipe", "metal/apple10", "--json" });
    try std.testing.expect(cmd == .recipe_help and cmd.recipe_help.json);
    try std.testing.expectEqualStrings("qwen4", cmd.recipe_help.engine);
    try std.testing.expectEqualStrings("metal/apple10", cmd.recipe_help.recipe.?);
    try std.testing.expectError(error.UnknownSubcommand, qs.cli.parseCommand(&.{ "recipe", "hlep" }));
    try expectContains(qs.cli.USAGE, "qsrv recipe help");
}

test "#1656: a refused engine option names its recipe or flag" {
    var schema = try parseSpecs(&SPECS);
    defer schema.deinit();
    var notes: std.Io.Writer.Allocating = .init(gpa);
    defer notes.deinit();

    const cases = [_]struct { flag: ?[]const u8, want: ?[]const u8 }{
        .{ .flag = null, .want = null },
        .{ .flag = "{\"route\":\"hint8\"}", .want = null },
        .{ .flag = "{\"prefil_chunk\":1}", .want = "unknown engine option \"prefil_chunk\"; the engine accepts: prefill_chunk, draft_model, route (set in --engine-options)" },
        .{ .flag = "{\"prefill_chunk\":0}", .want = "engine option \"prefill_chunk\" must be an integer, at least 1, got 0 (set in --engine-options)" },
        .{ .flag = "{\"draft_model\":1}", .want = "engine option \"draft_model\" must be a path string, got 1 (set in --engine-options)" },
        .{ .flag = "{\"route\":\"x\"}", .want = "engine option \"route\" must be one of: auto, hint8, got \"x\" (set in --engine-options)" },
    };
    for (cases) |c| {
        var resolved = try resolveWithFlag(c.flag);
        defer resolved.deinit(gpa);
        var diag: qs.recipes.Diagnostic = .{};
        const result = qs.recipes.checkEngineOptions(gpa, &schema, &resolved, &notes.writer, &diag);
        if (c.want) |want| {
            try std.testing.expectError(error.InvalidEngineOptions, result);
            try std.testing.expectEqualStrings(want, diag.message());
        } else try result;
    }
    try std.testing.expectEqualStrings("", notes.written());

    var without_draft = try parseSpecs(SPECS[0..1]);
    defer without_draft.deinit();
    var resolved = try resolveWithFlag(null);
    defer resolved.deinit(gpa);
    var diag: qs.recipes.Diagnostic = .{};
    try std.testing.expectError(error.InvalidEngineOptions, qs.recipes.checkEngineOptions(gpa, &without_draft, &resolved, &notes.writer, &diag));
    try std.testing.expectEqualStrings("unknown engine option \"draft_model\"; the engine accepts: prefill_chunk (set in metal/default)", diag.message());
}

test "a refusal of the engine at open names where each setting in it was set" {
    var resolved = try resolveWithFlag("{\"route\":\"hint8\"}");
    defer resolved.deinit(gpa);
    const cases = [_]struct { why: []const u8, added: []const u8 }{
        .{ .why = "engine_options.prefill_chunk must be <= 4096", .added = " (engine_options.prefill_chunk is set in metal/apple10, recipes/metal/apple10.yaml)" },
        .{
            .why = "engine_options.draft_model needs engine_options.route = auto",
            .added = " (engine_options.draft_model is set in metal/default, recipes/metal/default.yaml; engine_options.route is set in --engine-options)",
        },
        // A default, a longer name, another word and an engine that names no option: the text stays.
        .{ .why = "serve.max_concurrent is too large", .added = "" },
        .{ .why = "engine_options.prefill_chunks is unknown", .added = "" },
        .{ .why = "the prefill_chunk does not fit", .added = "" },
        .{ .why = "", .added = "" },
    };
    for (cases) |c| {
        var out: std.Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        try qs.recipes.writeOpenRefusal(&out.writer, &resolved, c.why);
        try std.testing.expect(std.mem.startsWith(u8, out.written(), c.why));
        try std.testing.expectEqualStrings(c.added, out.written()[c.why.len..]);
    }

    for (resolved.traces) |*t| if (std.mem.eql(u8, t.key, "max_concurrent")) {
        const flag = try gpa.dupe(u8, "flag");
        gpa.free(t.source);
        t.source = flag;
    };
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try qs.recipes.writeOpenRefusal(&out.writer, &resolved, "serve.max_concurrent is too large");
    try expectContains(out.written(), " (max_concurrent is set in --max-concurrent)");
}

test "the start text lists the settings that are not a default, with their source" {
    var resolved = try resolveWithFlag("{\"route\":\"hint8\"}");
    defer resolved.deinit(gpa);
    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try qs.recipes.formatStartupLine(gpa, &out.writer, &resolved);
    try expectContains(out.written(), "qsrv: settings: engine_options.draft_model=\"base-draft\" (metal/default), " ++
        "engine_options.prefill_chunk=18432 (metal/apple10), engine_options.route=\"hint8\" (--engine-options); `qsrv recipe help` shows all options\n");
}

test "#1709: a long name or value does not hide where the option was set" {
    var schema = try parseSpecs(&SPECS);
    defer schema.deinit();
    var notes: std.Io.Writer.Allocating = .init(gpa);
    defer notes.deinit();
    const long: [2000]u8 = @splat('k');
    const cases = [_]struct { flag: []const u8, start: []const u8 }{
        .{ .flag = "{\"" ++ long[0..129] ++ "\":1}", .start = "unknown engine option \"kkk" },
        .{ .flag = "{\"" ++ long ++ "\":1}", .start = "unknown engine option \"kkk" },
        .{ .flag = "{\"route\":\"" ++ long ++ "\"}", .start = "engine option \"route\" must be one of: auto, hint8, got \"kkk" },
    };
    for (cases) |c| {
        var resolved = try resolveWithFlag(c.flag);
        defer resolved.deinit(gpa);
        var diag: qs.recipes.Diagnostic = .{};
        try std.testing.expectError(error.InvalidEngineOptions, qs.recipes.checkEngineOptions(gpa, &schema, &resolved, &notes.writer, &diag));
        errdefer std.debug.print("{s}\n", .{diag.message()});
        try std.testing.expect(std.mem.startsWith(u8, diag.message(), c.start));
        try std.testing.expect(std.mem.endsWith(u8, diag.message(), " (set in --engine-options)"));
    }
}

test "#1709: recipe help prints number bounds, escapes control characters and does not pad to a huge name" {
    const long_name: [3000]u8 = @splat('n');
    var schema = try parseSpecs(&.{
        .{ .name = "ratio", .kind = .number, .default_json = "1.5", .min_num = 0.5, .max_num = 2, .help = "A ratio." },
        .{ .name = "tag", .kind = .string, .default_json = "\"\u{9b}31m\"", .help = "Any text." },
        .{ .name = &long_name, .kind = .boolean, .default_json = "true", .help = "Long name." },
    });
    defer schema.deinit();
    var resolved = try resolveWithFlag("{\"tag\":\"a\u{2028}b\"}");
    defer resolved.deinit(gpa);

    var out: std.Io.Writer.Allocating = .init(gpa);
    defer out.deinit();
    try qs.recipes.formatRecipeHelp(gpa, &out.writer, &resolved, .{ .listed = &schema }, false);
    try expectContains(out.written(), "Default: 1.5 (min: 0.5) (max: 2)\n");
    try std.testing.expect(out.written().len < 2 * long_name.len);
    try expectContains(out.written(), " \"a\\u2028b\" ");
    try expectContains(out.written(), "Default: \"\\u009b31m\"\n");

    out.clearRetainingCapacity();
    try qs.recipes.formatRecipeHelp(gpa, &out.writer, &resolved, .{ .listed = &schema }, true);
    try expectContains(out.written(), "\"default\":1.5,\"min\":0.5,\"max\":2,");
}

test "#1656: a list or option type newer than qsrv is left to the engine, with a note" {
    var resolved = try resolveWithFlag(null);
    defer resolved.deinit(gpa);
    const cases = [_]struct { json: []const u8, note: []const u8 }{
        .{
            .json = "{\"schema\":2}",
            .note = "qsrv: note: the engine's option list has a newer format; the engine checks its options itself\n",
        },
        .{
            .json = "{\"schema\":1,\"options\":[{\"name\":\"prefill_chunk\",\"type\":\"size\",\"default\":\"1K\",\"help\":\"h\"}," ++
                "{\"name\":\"draft_model\",\"type\":\"path\",\"default\":\"\",\"help\":\"h\"}]}",
            .note = "qsrv: note: this qsrv does not know how to check engine option 'prefill_chunk'; the engine checks it\n",
        },
    };
    for (cases) |c| {
        var odiag: qe.OptionsDiagnostic = .{};
        var schema = try qe.parseOptionsSchemaJson(gpa, c.json, &odiag);
        defer schema.deinit();
        var notes: std.Io.Writer.Allocating = .init(gpa);
        defer notes.deinit();
        var diag: qs.recipes.Diagnostic = .{};
        try qs.recipes.checkEngineOptions(gpa, &schema, &resolved, &notes.writer, &diag);
        try std.testing.expectEqualStrings(c.note, notes.written());
    }
}

test "an engine built for a newer macOS is refused before dlopen, and the reason names both versions" {
    if (comptime @import("builtin").os.tag != .macos) return error.SkipZigTest;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "engine.c", .data = "int answer(void) { return 42; }\n" });
    const src_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/engine.c", .{&tmp.sub_path});
    defer gpa.free(src_path);
    for ([_]struct { min: []const u8, refused: bool }{
        .{ .min = "15.0", .refused = false },
        .{ .min = "99.1", .refused = true },
    }) |c| {
        const lib_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/libengine-{s}.dylib", .{ &tmp.sub_path, c.min });
        defer gpa.free(lib_path);
        const min_flag = try std.fmt.allocPrint(gpa, "-mmacosx-version-min={s}", .{c.min});
        defer gpa.free(min_flag);
        const res = try std.process.run(gpa, std.testing.io, .{ .argv = &.{ "cc", "-dynamiclib", min_flag, src_path, "-o", lib_path } });
        defer gpa.free(res.stdout);
        defer gpa.free(res.stderr);
        errdefer std.debug.print("{s}\n", .{res.stderr});
        try std.testing.expect(res.term == .exited and res.term.exited == 0);

        const library = qs.EngineLibrary.load(gpa, lib_path, null);
        if (c.refused) {
            try std.testing.expectError(error.HostOsTooOld, library);
            try expectContains(qs.EngineLibrary.lastLoadError(), "needs macOS 99.1 or newer (this machine runs macOS ");
        } else {
            _ = try library;
            try std.testing.expectEqualStrings("", qs.EngineLibrary.lastLoadError());

            // The same library, marked as built for iOS (platform 2), is refused before dlopen too.
            const bytes = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, lib_path, gpa, .limited(1024 * 1024));
            defer gpa.free(bytes);
            const build_version_macos = [_]u8{ 0x32, 0, 0, 0, 32, 0, 0, 0, 1, 0, 0, 0 };
            const at = std.mem.indexOf(u8, bytes, &build_version_macos) orelse return error.TestUnexpectedResult;
            bytes[at + 8] = 2;
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "libengine-ios.dylib", .data = bytes });
            const ios_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/libengine-ios.dylib", .{&tmp.sub_path});
            defer gpa.free(ios_path);
            try std.testing.expectError(error.EngineLoadFailed, qs.EngineLibrary.load(gpa, ios_path, null));
            try std.testing.expectEqualStrings("the library is built for another Apple platform, not for macOS", qs.EngineLibrary.lastLoadError());
        }
    }
}

test "#1656: the option list is read through the library handle that then opens the engine, and a broken one is refused" {
    const loadCompiled = struct {
        fn f(tmp: *std.testing.TmpDir, name: []const u8, c_src: []const u8) !qs.EngineLibrary {
            const src_name = try std.fmt.allocPrint(gpa, "{s}.c", .{name});
            defer gpa.free(src_name);
            try tmp.dir.writeFile(std.testing.io, .{ .sub_path = src_name, .data = c_src });
            const src_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/{s}", .{ &tmp.sub_path, src_name });
            defer gpa.free(src_path);
            const lib_path = try std.fmt.allocPrint(gpa, ".zig-cache/tmp/{s}/lib{s}.so", .{ &tmp.sub_path, name });
            defer gpa.free(lib_path);
            const res = try std.process.run(gpa, std.testing.io, .{ .argv = &.{ "cc", "-shared", "-fPIC", src_path, "-o", lib_path } });
            defer gpa.free(res.stdout);
            defer gpa.free(res.stderr);
            errdefer std.debug.print("{s}\n", .{res.stderr});
            try std.testing.expect(res.term == .exited and res.term.exited == 0);
            return qs.EngineLibrary.load(gpa, lib_path, null);
        }
    }.f;

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var diag: qe.OptionsDiagnostic = .{};

    // `open` refuses with "same library" only if it sees the counter that the list calls raised.
    var library = try loadCompiled(&tmp, "listed",
        \\#include <stdint.h>
        \\#include <stddef.h>
        \\#include <string.h>
        \\static int list_calls = 0;
        \\size_t qs_engine_options_schema_v1(uint8_t* out, size_t cap) {
        \\    static const char list[] = "{\"schema\":1,\"options\":[{\"name\":\"warm\",\"type\":\"boolean\",\"default\":true,\"help\":\"Warm up.\"}]}";
        \\    list_calls++;
        \\    if (out && cap >= sizeof(list) - 1) memcpy(out, list, sizeof(list) - 1);
        \\    return sizeof(list) - 1;
        \\}
        \\typedef struct { uint8_t code; uint8_t pad0[3]; uint8_t why[4097]; uint8_t pad1[3]; } Verdict;
        \\static void* refuse_open(const void* open, void* info, Verdict* out) {
        \\    (void)open; (void)info;
        \\    memset(out, 0, sizeof(*out));
        \\    out->code = 4;
        \\    strcpy((char*)out->why, list_calls == 2 ? "same library" : "another library");
        \\    return NULL;
        \\}
        \\static void unused(void) {}
        \\typedef struct { uint32_t size; uint32_t version; void* slots[19]; } Engine;
        \\int qs_engine_plugin_init_v2(Engine* out, uint32_t cap, uint32_t* written) {
        \\    if (cap < sizeof(*out)) return -1;
        \\    memset(out, 0, sizeof(*out));
        \\    out->size = sizeof(*out);
        \\    out->version = 2;
        \\    for (int i = 0; i < 9; i++) out->slots[i] = i == 6 ? NULL : (void*)unused;
        \\    out->slots[2] = (void*)refuse_open;
        \\    *written = sizeof(*out);
        \\    return 0;
        \\}
        \\
    );
    var schema = (try library.readOptionsSchema(gpa, &diag)).?;
    defer schema.deinit();
    try std.testing.expectEqual(@as(usize, 1), schema.options.len);
    try std.testing.expectEqual(qe.OptionKind.boolean, schema.find("warm").?.kind);
    var verdict: qe.Verdict = .{};
    try std.testing.expectError(error.EngineOpenFailed, qs.EngineHost.openLibrary(gpa, library, .{ .model_dir = "m" }, 0, &verdict, null, null));
    try std.testing.expectEqualStrings("same library", verdict.whySlice());

    var old = try loadCompiled(&tmp, "old", "int qs_engine_plugin_init_v2(void) { return -1; }\n");
    try std.testing.expect((try old.readOptionsSchema(gpa, &diag)) == null);

    var full = try loadCompiled(&tmp, "full",
        \\#include <string.h>
        \\size_t qs_engine_options_schema_v1(char* out, size_t cap) {
        \\    static const char list[] = "{\"schema\":1,\"options\":[]}";
        \\    if (out && cap == 65536) { memset(out, ' ', cap); memcpy(out, list, sizeof(list) - 1); }
        \\    return 65536;
        \\}
        \\
    );
    var full_schema = (try full.readOptionsSchema(gpa, &diag)).?;
    defer full_schema.deinit();
    try std.testing.expectEqual(@as(usize, 0), full_schema.options.len);

    const signature = "unsigned long qs_engine_options_schema_v1(char* out, unsigned long cap) { (void)out; (void)cap; ";
    const cases = [_]struct { name: []const u8, src: []const u8, want: []const u8 }{
        .{ .name = "data", .src = "char qs_engine_options_schema_v1[64] = \"{}\";\n", .want = "is not a function" },
        .{ .name = "zero", .src = signature ++ "return 0; }\n", .want = "returned 0 bytes" },
        .{ .name = "huge", .src = signature ++ "return 65537; }\n", .want = "returned 65537 bytes" },
        .{ .name = "grows", .src = signature ++ "return out ? 9 : 8; }\n", .want = "returned 8 bytes, then 9" },
        .{ .name = "garbage", .src = signature ++ "if (out) out[0] = '['; return 1; }\n", .want = "not valid JSON" },
    };
    for (cases) |c| {
        var broken = try loadCompiled(&tmp, c.name, c.src);
        try std.testing.expectError(error.InvalidOptionsSchema, broken.readOptionsSchema(gpa, &diag));
        try expectContains(diag.message(), c.want);
    }
}
